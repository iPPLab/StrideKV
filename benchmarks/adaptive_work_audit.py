"""Untimed work audit that preserves the adaptive graph execution path.

Install after graph preparation/warmup, set audit.step before each inference,
then perform the caller's ordinary final pending-work drain and CUDA synchronize
before audit.finish(). This helper never sets observer or adds stream waits.
GPU clones perturb scheduling/allocation, so audited windows are diagnostics,
not formal throughput samples. No model runner is installed by this module.
"""

import hashlib
import json
from types import MethodType

import torch


_MISSING = object()


def tensor_hash(value):
    return hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class _CorrectionProxy:
    def __init__(self, target, audit):
        self.target, self.audit = target, audit

    def __getattr__(self, name):
        return getattr(self.target, name)

    def __call__(self, layer, query, previous, corr, force=False):
        result = self.target(layer, query, previous, corr, force=force)
        mask, query_mask = result
        self.audit._record("mask", layer, kv_mask=mask.clone(), query_mask=query_mask.clone(),
                           first=previous is None, forced=force)
        return result


class WorkAudit:
    """Context manager for one diagnostic replay, with a caller-owned step.

    Example::

        with WorkAudit(cache) as audit:
            for step, token in enumerate(prefix):
                audit.step = step
                model.inference(token, model.get_ctx(token))
            cache.synchronize_pending()
            torch.cuda.synchronize()
            report = audit.finish()

    finish() checks that recorded streams are already idle, then performs CPU
    readback/hashing. It does not synchronize them on the caller's behalf.
    """

    def __init__(self, cache):
        self.cache = cache
        self.step = 0
        self.records = []
        self.streams = {}
        self.retained_cuda_bytes = 0
        self.active = False
        self.report = None

    def __enter__(self):
        cache = self.cache
        if self.active or getattr(cache, "_work_audit_owner", None) is not None:
            raise RuntimeError("WorkAudit contexts must not overlap")
        if cache.adaptive_impl != "device" or cache._device_check is None:
            raise ValueError("WorkAudit requires the adaptive device implementation")
        if cache.observer is not None:
            raise ValueError("WorkAudit must not run with an eager-forcing observer")
        for enabled, field in (("refresh_graph_enabled", "_refresh_graphs"),
                               ("selection_graph_enabled", "_selection_graphs")):
            if getattr(cache, enabled, False):
                graphs = getattr(cache, field, None)
                if graphs is None or graphs.build_info.get("status") != "ready":
                    raise ValueError("Build and warm up enabled graphs before installing WorkAudit")
        self.original_check = cache._device_check
        self.original_refresh = cache._refresh
        self.prior_refresh_attribute = cache.__dict__.get("_refresh", _MISSING)
        self.proxy = _CorrectionProxy(self.original_check, self)

        def refresh(instance, layer, selected, scratch, copy_stream, cos_sin, kind,
                    mask=None, invert=False):
            result = self.original_refresh(layer, selected, scratch, copy_stream,
                                           cos_sin, kind, mask=mask, invert=invert)
            self._record("speculation" if invert else "correction", layer,
                         kind=kind, invert=invert, counts=scratch["cnts"].clone(),
                         positions=instance.position_ids[layer].clone())
            return result

        cache._device_check = self.proxy
        cache._refresh = MethodType(refresh, cache)
        cache._work_audit_owner = self
        self.active = True
        return self

    def _record(self, phase, layer, **values):
        if not self.active or self.report is not None:
            raise RuntimeError("Cannot add work to an inactive or finished audit")
        if not isinstance(self.step, int) or isinstance(self.step, bool) or self.step < 0:
            raise ValueError("audit.step must be a nonnegative integer")
        stream = torch.cuda.current_stream(self.cache.device)
        self.streams[stream.cuda_stream] = stream
        self.retained_cuda_bytes += sum(value.numel()*value.element_size()
                                       for value in values.values() if torch.is_tensor(value))
        self.records.append({"step": self.step, "layer": layer, "phase": phase, **values})

    def finish(self):
        if self.report is not None:
            return self.report
        if not self.records:
            raise ValueError("WorkAudit captured no decode sites")
        if any(not stream.query() for stream in self.streams.values()):
            raise RuntimeError("Caller must finish pending work and synchronize CUDA before audit.finish()")
        cache = self.cache
        rows = []
        mask_sites = {}
        phase_bytes = {"correction": 0, "speculation": 0}
        for record in self.records:
            row = {name: record[name] for name in ("step", "layer", "phase")}
            if record["phase"] == "mask":
                mask, query_mask = record["kv_mask"].cpu(), record["query_mask"].cpu()
                row.update(kv_mask_sha256=tensor_hash(mask), query_mask_sha256=tensor_hash(query_mask),
                           correction_requests=int(mask.any(-1).sum()), correction_kv_heads=int(mask.sum()),
                           correction_query_heads=int(query_mask.sum()), first=record["first"], forced=record["forced"])
                mask_sites[(row["step"], row["layer"])] = row
            else:
                counts = record["counts"].cpu().reshape(cache.batch_size, cache.num_key_value_heads)
                positions = record["positions"].cpu()
                if bool(((counts < 0) | (counts > cache.select_sets)).any()):
                    raise AssertionError("Actual refresh hit counts are outside the sparse budget")
                misses = cache.select_sets - counts
                logical_bytes = int(misses.sum()) * cache.chunk_size * cache.head_dim * cache.v_cache_buffer.element_size()
                row.update(kind=record["kind"], invert=record["invert"],
                           counts_sha256=tensor_hash(counts), positions_sha256=tensor_hash(positions),
                           position_sets_sha256=tensor_hash(positions.sort(-1).values),
                           hit_chunks=int(counts.sum()), new_chunks=int(misses.sum()),
                           minimum_hit_chunks=int(counts.min()), maximum_hit_chunks=int(counts.max()),
                           requests_with_new_chunks=int((misses > 0).any(-1).sum()),
                           kv_heads_with_new_chunks=int((misses > 0).sum()),
                           logical_new_v_bytes=logical_bytes)
                phase_bytes[row["phase"]] += logical_bytes
            rows.append(row)
        sites = [(row["step"], row["layer"], row["phase"]) for row in rows]
        if len(set(sites)) != len(sites):
            raise AssertionError("Duplicate work-audit step/layer/phase; set audit.step uniquely per inference")
        for row in rows:
            if row["phase"] != "mask":
                mask = mask_sites.get((row["step"], row["layer"]))
                if mask is None:
                    raise AssertionError("Refresh site has no corresponding captured correction mask")
                row["kv_mask_sha256"] = mask["kv_mask_sha256"]
                row["query_mask_sha256"] = mask["query_mask_sha256"]
        rows.sort(key=lambda row: (row["step"], row["layer"], row["phase"]))
        canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        self.report = {
            "status": "completed", "format_version": 1, "work_sha256": hashlib.sha256(canonical).hexdigest(),
            "sites": rows, "site_count": len(rows), "mask_site_count": len(mask_sites),
            "refresh_site_count": len(rows)-len(mask_sites),
            "correction_requests": sum(row["correction_requests"] for row in mask_sites.values()),
            "correction_kv_heads": sum(row["correction_kv_heads"] for row in mask_sites.values()),
            "correction_query_heads": sum(row["correction_query_heads"] for row in mask_sites.values()),
            "logical_new_v_bytes": sum(phase_bytes.values()), "logical_new_v_bytes_by_phase": phase_bytes,
            "retained_cuda_bytes": self.retained_cuda_bytes, "observer_installed": False,
            "helper_added_stream_waits_or_synchronizations": False,
            "note": "Diagnostic GPU clones affect allocation/scheduling; exclude audited windows from formal throughput. Logical new V bytes=counted missing chunks*chunk_size*head_dim*dtype bytes, not measured PCIe traffic, D2D traffic, or total physical movement. work_sha256 compares actual per-site masks, counts and position order; position-set hashes also distinguish reordering from membership changes."}
        self.records.clear()
        return self.report

    def __exit__(self, exc_type, exc_value, traceback):
        cache = self.cache
        cache._device_check = self.original_check
        if self.prior_refresh_attribute is _MISSING:
            del cache.__dict__["_refresh"]
        else:
            cache._refresh = self.prior_refresh_attribute
        if getattr(cache, "_work_audit_owner", None) is self:
            del cache._work_audit_owner
        self.active = False
        return False
