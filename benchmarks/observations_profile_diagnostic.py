"""Retain predicted token IDs after capture without changing the profile loop.

The original profiler already hashes this tensor after cudaProfilerStop. Hook
only that post-capture operation to preserve the actual tokens for diagnosis.
No model call, RNG draw or diagnostic GPU copy is inserted into the timed loop.
"""

import hashlib
import json
from pathlib import Path

import torch

from benchmarks import observations_profile as profile


def run(args):
    original = profile.tensor_hash
    captured = []
    artifact = args.output.with_suffix(".predictions.pt")

    def retain_hash(tokens):
        digest = original(tokens)
        if captured:
            raise RuntimeError("Expected one post-capture token hash")
        torch.save(dict(tokens=tokens.detach().cpu(), token_sha256=digest), artifact)
        captured.append(digest)
        return digest

    profile.tensor_hash = retain_hash
    try:
        profile.run(args)
    finally:
        profile.tensor_hash = original
    if len(captured) != 1:
        raise RuntimeError("The original runner did not export its post-capture predictions")
    result = json.loads(args.output.read_text())
    result["prediction_artifact"] = str(artifact)
    result["prediction_artifact_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    result["post_capture_diagnostic_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["post_capture_diagnostic_note"] = __doc__
    args.output.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    run(profile.parse_args())
