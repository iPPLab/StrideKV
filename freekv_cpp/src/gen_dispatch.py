import os
import sys
import argparse
import pathlib

root = pathlib.Path(__file__).resolve().parent
sys.path.append(str(root / "../../third_party/flashinfer/python"))

import generate_dispatch_inc


def write_if_different(path: pathlib.Path, content: str) -> None:
    if path.exists():
        with open(path, "r") as f:
            if f.read() == content:
                return
    with open(path, "w") as f:
        f.write(content)


prefix = "generated"
(root / prefix).mkdir(parents=True, exist_ok=True)

group_sizes = os.environ.get("FLASHINFER_GROUP_SIZES", "1,4,5,7,8").split(",")
head_dims = os.environ.get("FLASHINFER_HEAD_DIMS", "128").split(",")
kv_layouts = os.environ.get("FLASHINFER_KV_LAYOUTS", "0").split(",")
pos_encoding_modes = os.environ.get("FLASHINFER_POS_ENCODING_MODES", "0").split(",")
allow_fp16_qk_reduction_options = os.environ.get(
    "FLASHINFER_ALLOW_FP16_QK_REDUCTION_OPTIONS", "0"
).split(",")
mask_modes = os.environ.get("FLASHINFER_MASK_MODES", "1").split(",")
# dispatch.inc
path = root / prefix / "dispatch.inc"
content = generate_dispatch_inc.get_dispatch_inc_str(
    argparse.Namespace(
        head_dims=map(int, head_dims),
        logits_post_hooks=(0,),
        kv_layouts=map(int, kv_layouts),
        pos_encoding_modes=map(int, pos_encoding_modes),
        allow_fp16_qk_reductions=map(int, allow_fp16_qk_reduction_options),
        mask_modes=map(int, mask_modes),
    )
)
group_entries = "\n".join(
    f"  _DISPATCH_CASE({group}, case_var, __VA_ARGS__) \\" for group in group_sizes
)
group_dispatch = (
    "#define _DISPATCH_CASES_group_size(case_var, ...)         \\\n"
    f"{group_entries}\n"
    "// EOL\n\n"
)
content = content.replace(
    "#define _DISPATCH_CASES_logits_post_hook",
    group_dispatch + "#define _DISPATCH_CASES_logits_post_hook",
    1,
)
write_if_different(
    path,
    content,
)
