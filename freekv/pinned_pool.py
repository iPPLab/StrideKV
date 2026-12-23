"""Use exact-size mapped pinned host storage for FreeKV's KV pool groups.

PyTorch's caching pinned host allocator rounds large host allocations up to the
next power of two, which can exhaust host RAM for large-batch long-context
FreeKV runs (e.g., 60K context at B=48). Using ``cudaHostAllocMapped`` allocates
the exact requested byte size while preserving zero-copy GPU recall semantics.
Run only in an isolated benchmark process; mapped allocations remain live until
process exit.
"""

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
import math
from pathlib import Path


_CUDART = "libcudart.so.12"
_HOST_ALLOC_MAPPED = 2
_GIB = 1 << 30
_ALLOCATION_RESERVE_BYTES = 16 * _GIB


def read_meminfo() -> dict[str, int]:
    """Read Linux /proc/meminfo byte counts when available."""
    path = Path("/proc/meminfo")
    if not path.is_file():
        return {}
    info: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts or not parts[0].isdigit():
            continue
        value = int(parts[0])
        if len(parts) > 1 and parts[1].lower() == "kb":
            value *= 1024
        info[f"{key}_bytes"] = value
    return info


class _CudaRuntime:
    def __init__(self):
        self.library = ctypes.CDLL(_CUDART)
        self.library.cudaHostAlloc.argtypes = (
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint,
        )
        self.library.cudaHostAlloc.restype = ctypes.c_int
        self.library.cudaHostGetDevicePointer.argtypes = (
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint,
        )
        self.library.cudaHostGetDevicePointer.restype = ctypes.c_int
        self.library.cudaFreeHost.argtypes = (ctypes.c_void_p,)
        self.library.cudaFreeHost.restype = ctypes.c_int
        self.library.cudaGetErrorString.argtypes = (ctypes.c_int,)
        self.library.cudaGetErrorString.restype = ctypes.c_char_p

    def _check(self, code, operation):
        if code:
            message = self.library.cudaGetErrorString(code)
            raise RuntimeError(f"{operation} failed ({code}): {message!r}")

    def allocate(self, size):
        pointer = ctypes.c_void_p()
        self._check(
            self.library.cudaHostAlloc(ctypes.byref(pointer), size, _HOST_ALLOC_MAPPED),
            f"cudaHostAlloc of {size} bytes",
        )
        if not pointer.value:
            raise RuntimeError("cudaHostAlloc returned a null pointer")
        return pointer.value

    def map(self, pointer):
        mapped = ctypes.c_void_p()
        self._check(
            self.library.cudaHostGetDevicePointer(ctypes.byref(mapped), pointer, 0),
            "cudaHostGetDevicePointer",
        )
        if not mapped.value:
            raise RuntimeError("cudaHostGetDevicePointer returned a null pointer")
        return mapped.value

    def free(self, pointer):
        self._check(self.library.cudaFreeHost(pointer), "cudaFreeHost")


@dataclass
class MappedPools:
    allocations: list = field(default_factory=list)

    @property
    def allocation_sizes(self):
        return [entry["bytes"] for entry in self.allocations]


@contextmanager
def install_exact_mapped_pools():
    """Use exact-size mapped pinned host allocations during FreeKV initialization."""
    import torch
    from freekv import infer_state

    runtime = _CudaRuntime()
    original = infer_state.KvPool
    mapped = MappedPools()

    class ExactMappedKvPool(original):
        def __post_init__(self):
            shape = (self.n_max_pages, *self.page_shape)
            count = math.prod(shape)
            if count <= 0:
                raise ValueError("Mapped KV pool shape must describe a nonempty tensor")
            size = count * self.dtype.itemsize
            available = None
            if size >= _GIB:
                available = read_meminfo().get("MemAvailable_bytes")
                if available is None or available < size + _ALLOCATION_RESERVE_BYTES:
                    raise RuntimeError(
                        f"Cannot reserve {size} mapped host bytes and "
                        f"{_ALLOCATION_RESERVE_BYTES} bytes of headroom with MemAvailable={available}"
                    )
            pointer = runtime.allocate(size)
            try:
                runtime.map(pointer)
                host_view = (ctypes.c_ubyte * size).from_address(pointer)
                view = torch.frombuffer(host_view, dtype=self.dtype, count=count).view(shape)
                if (
                    view.data_ptr() != pointer
                    or view.device.type != "cpu"
                    or not view.is_contiguous()
                    or not view.is_pinned()
                ):
                    raise RuntimeError("FreeKV did not receive a contiguous mapped pinned CPU tensor")
                self._free_ids = set(range(self.n_max_pages))
            except BaseException:
                runtime.free(pointer)
                raise

            self.buffer = view
            self._mapped_host_pointer = pointer
            mapped.allocations.append({
                "bytes": size,
                "shape": list(shape),
                "pages": self.n_max_pages,
                "device": "cpu",
                "layout": self.layout,
                "pinned": True,
                "mapped": True,
                "mem_available_bytes_before_allocation": available,
                "allocator": "cudaHostAllocMapped",
            })

    def create_pool(n_max_pages, page_size, n_kv_heads, head_dim, dtype, device, *args, **kwargs):
        pool = ExactMappedKvPool if device.type == "cpu" else original
        return pool(n_max_pages, page_size, n_kv_heads, head_dim, dtype, device, *args, **kwargs)

    infer_state.KvPool = create_pool
    try:
        yield mapped
    finally:
        infer_state.KvPool = original


def verify_mapped_pool(device="cuda:0"):
    """Exercise native BF16 zero-copy HND recall with a tiny mapped pool."""
    import torch
    from freekv import infer_state, kernels

    gpu = torch.device(device)
    if torch.cuda.device_count() != 1 or gpu != torch.device("cuda:0"):
        raise RuntimeError("Mapped-pool preflight requires exactly one visible GPU")
    torch.cuda.set_device(gpu)
    dtype = torch.bfloat16
    page_size, heads, head_dim = 32, 8, 128
    cpu_pool = None
    try:
        with install_exact_mapped_pools() as mapped:
            cpu_pool = infer_state.KvPool(
                4, page_size, heads, head_dim, dtype, torch.device("cpu"), layout="HND"
            )
            gpu_pool = infer_state.KvPool(4, page_size, heads, head_dim, dtype, gpu)
        if len(mapped.allocations) != 1 or cpu_pool.n_free_pages != 4 or gpu_pool.n_free_pages != 4:
            raise RuntimeError("Mapped-pool preflight changed page allocator behavior")
        chosen = cpu_pool.alloc_page()
        cpu_pool.free_page(chosen)
        if cpu_pool.n_free_pages != 4:
            raise RuntimeError("Mapped-pool preflight could not return an allocated page")

        values = torch.arange(cpu_pool.buffer.numel(), dtype=torch.int32).remainder(127) + 1
        cpu_pool.buffer.copy_(values.reshape(cpu_pool.buffer.shape))
        gpu_pool.buffer.zero_()
        rids = torch.tensor([[[1, 2]] * heads], dtype=torch.int32, device=gpu)
        eids = torch.tensor([[[0, 1, 3]] * heads], dtype=torch.int32, device=gpu)
        cpu_c2p = torch.tensor([[3, 2, 1, 0]], dtype=torch.int32, device=gpu)
        stream = torch.cuda.Stream()
        selection, overwrite, completion1, completion2 = (torch.cuda.Event() for _ in range(4))
        for event in (selection, overwrite, completion1, completion2):
            event.record()
        kernels.recall_zero_copy_async(
            rids, eids, cpu_c2p, cpu_pool.buffer, gpu_pool.buffer, heads, 1, 1,
            stream.cuda_stream, selection.cuda_event, overwrite.cuda_event,
            completion1.cuda_event, completion2.cuda_event, torch.Tensor(),
        )
        torch.cuda.synchronize(gpu)
        expected = torch.zeros_like(gpu_pool.buffer, device="cpu")
        expected[1].copy_(cpu_pool.buffer[1].permute(1, 2, 0, 3))
        if not torch.equal(gpu_pool.buffer.cpu(), expected):
            raise RuntimeError("Native zero-copy recall read incorrect mapped BF16 values")
        return {"status": "passed", "native_zero_copy_recall": True, "allocation": mapped.allocations[0]}
    finally:
        if cpu_pool is not None:
            torch.cuda.synchronize(gpu)
            pointer = cpu_pool._mapped_host_pointer
            del cpu_pool
            _CudaRuntime().free(pointer)
