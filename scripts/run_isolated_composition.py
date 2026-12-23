"""Run one fresh, sequential CUDA process per physical batch size.

The three policies (ShadowKV, ShadowKV-Adaptive, StrideKV s=2) share a prefill
bank only within a process. Each batch size B gets a fresh model load, prefill,
allocator, and CUDA-graph lifecycle. Existing output directories are preserved.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def capture(command):
    result = subprocess.run(command, capture_output=True, text=True)
    return {"command": command, "returncode": result.returncode,
            "stdout": result.stdout, "stderr": result.stderr}


def gpu_state():
    return capture(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,"
                    "memory.used,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,power.draw",
                    "--format=csv"])


def ensure_gpu_idle():
    result = capture(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
    if result["returncode"] or result["stdout"].strip():
        raise RuntimeError(f"Refusing concurrent GPU measurement: {result}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path,
                        default=Path("results/batch_composition_isolated"))
    parser.add_argument("--reference", type=Path,
                        default=Path("results/batch_composition/master.prefix.pt"))
    parser.add_argument("--model-path", default="weights/Llama-3-8B-Instruct-Gradient-1048k")
    parser.add_argument("--data-root", default="data/ruler/data")
    parser.add_argument("--cpus", default="", help="Optional CPU affinity mask passed to taskset -c")
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(args.output_root)
    if not args.reference.is_file():
        raise FileNotFoundError(args.reference)
    ensure_gpu_idle()
    args.output_root.mkdir(parents=True)
    manifest_path = args.output_root / "manifest.json"
    manifest = {
        "status": "running", "started_at": time.time(), "supervisor_pid": os.getpid(),
        "hostname": platform.node(), "python": sys.executable,
        "protocol": {
            "independent_process_unit": "one physical batch size",
            "batch_sizes": [1, 2, 4, 8, 16, 32],
            "independent_processes_per_batch": 1,
            "policies_paired_within_each_process": ["baseline", "adaptive", "fixed"],
            "compositions": ["replicated", "distinct"],
            "rounds_per_group_and_method": 1,
            "population_size": 32, "warmup_steps": 8, "measured_steps": 50,
            "correction_recording": False,
            "cross_batch_prefill_bitwise_identity_required": False,
            "within_batch_policy_prefill_and_reference_matched": True,
            "independent_trial_confidence_intervals": False,
            "B1_compositions": "same physical measurement, two labels",
        },
        "reference": str(args.reference),
        "reference_file_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "environment": {k: v for k, v in os.environ.items()
                        if k.startswith("STRIDEKV_") or k in ("CONDA_PREFIX", "CUDA_VISIBLE_DEVICES",
                            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "host": {"gpu": gpu_state(), "cpu": capture(["lscpu"]),
                 "numa": capture(["nvidia-smi", "topo", "-m"]),
                 "affinity": sorted(os.sched_getaffinity(0))},
        "jobs": [],
    }
    write_json(manifest_path, manifest)
    try:
        for batch in manifest["protocol"]["batch_sizes"]:
            ensure_gpu_idle()
            directory = args.output_root / f"B{batch}"
            prefix = ["taskset", "-c", args.cpus] if args.cpus else []
            command = [*prefix, sys.executable, "-u", "-m",
                       "benchmarks.batch_composition_sweep", "--output-dir", str(directory),
                       "--reference", str(args.reference), "--model-path", args.model_path,
                       "--data-root", args.data_root, "--batch-sizes", str(batch),
                       "--policies", "adaptive,fixed", "--compositions", "replicated", "distinct",
                       "--interleave-compositions", "--rounds", "1", "--fixed-stride", "2",
                       "--no-record-corrections", "--prompt-length", "15360", "--source-length", "15104",
                       "--budget", "2048", "--rank", "160", "--chunk-size", "8", "--corr", "0.8",
                       "--warmup-steps", "8", "--window-steps", "50", "--seed", "42"]
            job = {"batch_size": batch, "status": "running", "command": command,
                   "started_at": time.time(), "before_gpu": gpu_state(),
                   "campaign": str(directory / "campaign.json"),
                   "log": str(args.output_root / f"B{batch}.log")}
            manifest["jobs"].append(job)
            with Path(job["log"]).open("w") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                job["pid"] = process.pid
                write_json(manifest_path, manifest)
                print(json.dumps({"event": "process_started", "B": batch, "pid": process.pid}), flush=True)
                job["returncode"] = process.wait()
            job.update(finished_at=time.time(), after_gpu=gpu_state())
            if job["returncode"]:
                job["status"] = "failed"
                raise RuntimeError(f"B={batch} exited with {job['returncode']}; see {job['log']}")
            campaign = json.loads(Path(job["campaign"]).read_text())
            if (campaign["status"] != "completed" or campaign["pid"] != job["pid"]
                    or campaign["args"]["batch_sizes"] != [batch]):
                raise AssertionError(f"Incomplete or inconsistent B={batch} campaign")
            job.update(status="completed", conditions=campaign["conditions"],
                       campaign_sha256=hashlib.sha256(Path(job["campaign"]).read_bytes()).hexdigest())
            write_json(manifest_path, manifest)
            print(json.dumps({"event": "process_completed", "B": batch,
                              "elapsed_minutes": (job["finished_at"]-job["started_at"])/60}), flush=True)
        manifest.update(status="completed", finished_at=time.time())
    except BaseException as error:
        manifest.update(status="failed", error=repr(error), traceback=traceback.format_exc(),
                        finished_at=time.time())
        raise
    finally:
        write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
