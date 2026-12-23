"""Persistent, sequential, GPU-exclusive job runner with failure provenance.

The supervisor deliberately does not import torch. A cgroup OOM in a child
must leave a small surviving supervisor able to record the failing stage.
"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time


def memory_events():
    path = Path("/sys/fs/cgroup/memory.events")
    return {line.split()[0]: int(line.split()[1]) for line in path.read_text().splitlines()}


def read_result(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def environment_snapshot():
    fields = ("name", "driver_version", "memory.total", "pstate", "clocks.current.sm",
              "clocks.current.memory", "temperature.gpu", "power.draw", "power.limit")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu="+",".join(fields), "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=15)
    return dict(host=platform.node(), platform=platform.platform(), python=sys.version,
                gpu_fields=fields, gpu_snapshot=gpu.stdout.strip(), gpu_error=gpu.stderr.strip(),
                environment={k:os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_MAX_CONNECTIONS", "PYTORCH_CUDA_ALLOC_CONF")},
                cgroup_memory_limit=Path("/sys/fs/cgroup/memory.max").read_text().strip())


def execution_fingerprint():
    root = Path(__file__).resolve().parents[1]
    paths = [p for directory in ("models", "kernels")
             for p in (root / directory).rglob("*") if p.suffix in (".py", ".cu", ".h", ".cuh")]
    paths += [root / "benchmarks" / name for name in (
        "common.py", "observations_run.py", "observations_point.py",
        "observation_trace.py", "observations_profile.py", "observations_distribution.py")]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def run(plan_path, retry_failed=False, wait_lock=False):
    plan = json.loads(plan_path.read_text())
    root = Path(plan["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    log_root = root / "logs"
    log_root.mkdir(exist_ok=True)
    lock_path = Path("/tmp/stridekv-observations-gpu0.lock")
    lock = lock_path.open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait_lock else fcntl.LOCK_NB))
    lock.seek(0)
    lock.truncate()
    lock.write(str(os.getpid()))
    lock.flush()
    ids = [job["id"] for job in plan["jobs"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate job ids")
    state_path = root / "suite-state.json"
    state = {"plan": str(plan_path), "pid": os.getpid(), "started_at": time.time(),
             "status": "running", "jobs": {}}
    state_path.write_text(json.dumps(state, indent=2))
    try:
        for job in plan["jobs"]:
            output = Path(job["output"])
            previous = read_result(output)
            audit_path = output.with_suffix(".supervisor.json")
            previous_audit = read_result(audit_path)
            command = [*job.get("prefix", ["taskset", "-c", "0-15"]),
                       sys.executable, "-m", job["module"], *map(str, job.get("args", [])),
                       "--output", str(output)]
            fingerprint = execution_fingerprint()
            if previous.get("status") == "completed":
                if (previous_audit.get("source_sha256") != fingerprint
                        or previous_audit.get("command") != command):
                    raise RuntimeError(f"{job['id']} completed with another or unaudited source/configuration. "
                                       "Use a new output directory; existing evidence is preserved.")
                state["jobs"][job["id"]] = {"status": "skipped_completed", "output": str(output)}
                continue
            if previous_audit.get("returncode", 0) != 0 and not retry_failed:
                state["jobs"][job["id"]] = {"status": "skipped_previous_failure", "output": str(output)}
                if not job.get("allow_failure", False):
                    raise RuntimeError(f"{job['id']} previously failed; inspect before --retry-failed")
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            log = log_root / f"{job['id']}.log"
            audit = {"id": job["id"], "command": command, "output": str(output),
                     "source_sha256": fingerprint, "log": str(log), "started_at": time.time(),
                     "memory_before": memory_events(), "environment_before": environment_snapshot()}
            state["active_job"] = job["id"]
            state_path.write_text(json.dumps(state, indent=2))
            print(json.dumps({"event": "start", "id": job["id"], "command": command}), flush=True)
            with log.open("w") as stream:
                child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
                audit["child_pid"] = child.pid
                peak, timed_out = 0, False
                while child.poll() is None:
                    current = int(Path("/sys/fs/cgroup/memory.current").read_text())
                    peak = max(peak, current)
                    if time.time() - audit["started_at"] > job.get("timeout_seconds", 1800):
                        timed_out = True
                        os.killpg(child.pid, signal.SIGTERM)
                        try:
                            child.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
                        break
                    time.sleep(.5)
                code = child.wait()
            outcome = read_result(output)
            audit.update(returncode=code, timed_out=timed_out, finished_at=time.time(),
                         cgroup_peak_sampled_bytes=peak, memory_after=memory_events(),
                         environment_after=environment_snapshot(),
                         child_status=outcome.get("status"), child_stage=outcome.get("stage"))
            if audit["memory_after"].get("oom_kill", 0) > audit["memory_before"].get("oom_kill", 0):
                audit["failure_class"] = "cgroup_host_memory_oom"
            elif timed_out:
                audit["failure_class"] = "timeout"
            elif code:
                audit["failure_class"] = "cuda_oom" if "CUDA out of memory" in outcome.get("error", "") else "runtime_error"
            elif outcome.get("status") != "completed":
                audit["failure_class"] = "missing_completed_result"
            if audit.get("failure_class") and outcome.get("status") != "failed":
                outcome.update(status="failed", supervisor_failure_class=audit["failure_class"],
                               supervisor_returncode=code,
                               error=f"Child ended with {audit['failure_class']}; see {audit_path}")
                output.write_text(json.dumps(outcome, indent=2) + "\n")
            audit_path.write_text(json.dumps(audit, indent=2) + "\n")
            state["jobs"][job["id"]] = audit
            state_path.write_text(json.dumps(state, indent=2) + "\n")
            print(json.dumps({"event": "finished", "id": job["id"], "returncode": code,
                              "failure_class": audit.get("failure_class"),
                              "seconds": audit["finished_at"] - audit["started_at"]}), flush=True)
            if audit.get("failure_class") and not job.get("allow_failure", False):
                raise RuntimeError(f"Job {job['id']} failed; see {audit_path}")
        state.update(status="completed", active_job=None, finished_at=time.time())
    except BaseException as error:
        state.update(status="failed", error=repr(error), finished_at=time.time())
        raise
    finally:
        state_path.write_text(json.dumps(state, indent=2) + "\n")
        lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--wait-lock", action="store_true")
    args = parser.parse_args()
    run(args.plan, args.retry_failed, args.wait_lock)
