"""Same-prefill numerical controls around the unchanged baseline profile loop.

Before the original warmup/capture, run two unobserved baseline replays and
restore the identical mutable prefill state. The captured replay must match
both local controls. Independent-process predictions remain a separate check.
The snapshot and reference passes are outside the captured timing interval;
snapshot memory is recorded and must not be counted as algorithm memory.
An optional capture_local_wall_time flag times the measured-step portion of
the existing reference passes, without adding another replay.
"""

import hashlib
import json
from pathlib import Path
import time
import traceback

import torch

from benchmarks import observations_profile as profile
from benchmarks import observations_profile_diagnostic as predictions
from benchmarks.observations_point import PrefillSnapshot
from benchmarks.observations_run import tensor_hash


def run(args):
    import models

    if args.method != "ShadowKV_CPU" or args.reference is None:
        raise ValueError("This control requires the original baseline and a frozen teacher")
    capture_local_wall_time = getattr(args, "capture_local_wall_time", False)
    if capture_local_wall_time and (args.warmup_steps < 0 or args.profile_steps < 1):
        raise ValueError("Local wall timing requires nonnegative warmup and positive measured steps")
    original_choose = models.choose_model_class
    snapshot = None
    state = {"status": "running", "stage": "model_and_prefill", "args": vars(args),
             "local_control_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    controls, metadata, h2d_restore = [], {}, []

    def save_failure(error):
        if args.output.exists():
            state.update(json.loads(args.output.read_text()))
        state.update(status="failed", error=repr(error), traceback=traceback.format_exc(),
                     local_control=metadata)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(state, indent=2, default=str)+"\n")

    def choose(key):
        constructor = original_choose(key)

        def construct(*positional, **keywords):
            model = constructor(*positional, **keywords)
            cache = model.kv_cache
            original_h2d = cache.H2D

            def h2d():
                nonlocal snapshot
                if snapshot is not None:
                    raise RuntimeError("Expected exactly one prefill H2D")
                original_h2d()
                reference = torch.load(args.reference, map_location="cpu")
                total_steps = args.warmup_steps + args.profile_steps
                if reference["tokens"].shape != (args.batch_size, total_steps+1):
                    raise ValueError("Local control teacher has an incompatible shape")
                teacher = reference["tokens"].to(model.device)
                snapshot = PrefillSnapshot(cache, args.output.with_suffix(".snapshot"))
                metadata.update(snapshot=dict(storage=snapshot.storage, bytes=snapshot.bytes,
                    gpu_bytes=snapshot.bytes if snapshot.storage == "gpu" else 0),
                    teacher_artifact_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                    teacher_tokens_sha256=tensor_hash(reference["tokens"]), passes=[])
                for repeat in range(2):
                    snapshot.restore(cache)
                    tokens = []
                    window_start = None
                    for step in range(total_steps):
                        if capture_local_wall_time and step == args.warmup_steps:
                            torch.cuda.synchronize()
                            window_start = time.perf_counter()
                        token = teacher[:, step:step+1]
                        logits = model.inference(token, model.get_ctx(token))[:, -1]
                        tokens.append(logits.argmax(-1))
                    torch.cuda.synchronize()
                    window_seconds = (time.perf_counter() - window_start
                                      if capture_local_wall_time else None)
                    tokens = torch.stack(tokens, dim=1).cpu()
                    controls.append(tokens)
                    metadata["passes"].append(dict(repeat=repeat,
                        token_sha256=tensor_hash(tokens),
                        window_token_sha256=tensor_hash(tokens[:, args.warmup_steps:]),
                        teacher_differences=(tokens != reference["tokens"][:, 1:]).nonzero().tolist()))
                    if capture_local_wall_time:
                        metadata["passes"][-1].update(window_seconds=window_seconds,
                            warmup_steps=args.warmup_steps, measured_steps=args.profile_steps)
                artifact = args.output.with_suffix(".local_reference.pt")
                artifact.parent.mkdir(parents=True, exist_ok=True)
                torch.save(dict(predictions=controls, teacher_tokens=reference["tokens"],
                                reference_path=str(args.reference)), artifact)
                metadata.update(artifact=str(artifact),
                    artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
                    reference_repeats_equal=torch.equal(controls[0], controls[1]))
                if not metadata["reference_repeats_equal"]:
                    raise AssertionError("The two same-prefill local baseline replays differ")
                snapshot.restore(cache)
                # The original profile harness now runs its own warmup/capture.

            cache.H2D = h2d
            h2d_restore.append((cache, original_h2d))
            return model

        return construct

    models.choose_model_class = choose
    try:
        predictions.run(args)
        result = json.loads(args.output.read_text())
        retained = torch.load(result["prediction_artifact"], map_location="cpu")["tokens"]
        expected = controls[0][:, args.warmup_steps:]
        differences = (retained != expected).nonzero().tolist()
        metadata.update(profile_matches_both_local_controls=not differences,
            profile_local_differences=[dict(request=i, measured_position=j,
                decode_step=args.warmup_steps+j, expected_token=int(expected[i,j]),
                observed_token=int(retained[i,j])) for i,j in differences])
        result.update(local_control=metadata,
            local_control_source_sha256=state["local_control_source_sha256"],
            local_control_note=__doc__)
        args.output.write_text(json.dumps(result, indent=2)+"\n")
        if differences:
            raise AssertionError("Captured output differs from the same-prefill local controls")
        print(json.dumps(dict(status="completed", local_control=metadata), indent=2), flush=True)
    except BaseException as error:
        save_failure(error)
        raise
    finally:
        models.choose_model_class = original_choose
        for cache, original_h2d in h2d_restore:
            cache.H2D = original_h2d
        if snapshot is not None:
            snapshot.close()


if __name__ == "__main__":
    run(profile.parse_args())
