"""Optional fused cosine implementation; explicitly validate before use."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path


def load_extension(verbose=False):
    source = Path(__file__).with_suffix(".cu")
    default_build = Path(__file__).resolve().parents[1] / "build" / "observation_correction"
    build = Path(os.environ.get(
        "STRIDEKV_OBSERVATION_CORRECTION_BUILD_DIR",
        str(default_build),
    ))
    name = "shadowkv_observation_correction"
    library = build/(name+".so")
    manifest = build/"source_manifest.json"
    fingerprint = {"source":hashlib.sha256(source.read_bytes()).hexdigest(),
                   "flags":["-std=c++17","-fmad=false"]}
    if library.exists() and manifest.exists() and json.loads(manifest.read_text())==fingerprint:
        spec = importlib.util.spec_from_file_location(name,library)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    from torch.utils.cpp_extension import load
    build.mkdir(parents=True,exist_ok=True)
    module = load(name=name,sources=[str(source)],build_directory=str(build),
                  extra_cuda_cflags=fingerprint["flags"],verbose=verbose)
    manifest.write_text(json.dumps(fingerprint,indent=2)+"\n")
    return module


class FusedCorrection:
    def __init__(self,batch,heads,kv_heads,device):
        import torch
        self.native=load_extension()
        self.mask=torch.empty((batch,kv_heads),device=device,dtype=torch.bool)
        self.query_mask=torch.empty((batch,kv_heads,heads//kv_heads),device=device,dtype=torch.bool)
        self.scores=torch.empty_like(self.query_mask,dtype=torch.float32)
        self.flag_device=torch.empty(1,device=device,dtype=torch.int32)
        self.flag_host=torch.empty(1,device="cpu",pin_memory=True,dtype=torch.int32)

    def __call__(self,query,previous,corr):
        any_flag=self.native.correction_check(query,previous,self.mask,self.query_mask,self.scores,
                                              self.flag_device,self.flag_host,corr)
        return self.mask,self.query_mask,any_flag


if __name__=="__main__":
    print(load_extension(verbose=True).__file__)
