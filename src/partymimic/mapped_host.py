"""Expose CUDA-mapped page-locked host RAM as an ordinary, zero-copy CUDA tensor."""

import ctypes
from functools import cache
import math
import sys
import weakref

import numpy as np
import torch


@cache
def _driver():
    return ctypes.CDLL("libcuda.so.1")


def _check(result, name):
    if result:
        error = ctypes.c_char_p()
        _driver().cuGetErrorName(result, ctypes.byref(error))
        detail = error.value.decode() if error.value else str(result)
        raise RuntimeError(f"CUDA mapped host memory: {name} failed ({detail})")


def _release(pointer, device):
    if not sys.is_finalizing():
        # Consumers use the allocation through an external pointer, outside the CUDA caching allocator.
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)
            _check(_driver().cuMemFreeHost(pointer), "cuMemFreeHost")


class MappedHost:
    """Own exactly the requested host bytes. CUDA tensor views also retain this object."""

    def __init__(self, shape, dtype, device):
        shape = tuple(shape)
        np_dtype = torch.empty((), dtype=dtype).numpy().dtype
        self.nbytes = math.prod(shape) * np_dtype.itemsize
        if not self.nbytes:
            raise ValueError("cannot map an empty host allocation")
        host = ctypes.c_void_p()
        device_pointer = ctypes.c_uint64()
        with torch.cuda.device(device):
            torch.cuda.current_stream(device)
            # CU_MEMHOSTALLOC_DEVICEMAP; avoids power-of-two rounding by the PyTorch pinned allocator.
            _check(_driver().cuMemHostAlloc(ctypes.byref(host), ctypes.c_size_t(self.nbytes), ctypes.c_uint(2)),
                   f"cuMemHostAlloc({self.nbytes} bytes)")
            weakref.finalize(self, _release, host, device)
            _check(_driver().cuMemHostGetDevicePointer_v2(ctypes.byref(device_pointer), host, 0),
                   "cuMemHostGetDevicePointer")
            memory_type = ctypes.c_uint()
            # CU_POINTER_ATTRIBUTE_MEMORY_TYPE=2 and CU_MEMORYTYPE_HOST=1 in the CUDA Driver API.
            _check(_driver().cuPointerGetAttribute(ctypes.byref(memory_type), 2, device_pointer),
                   "cuPointerGetAttribute")
            if memory_type.value != 1:
                raise RuntimeError("CUDA pointer does not refer to physical host memory")
        data = (ctypes.c_ubyte * self.nbytes).from_address(host.value)
        self.cpu = torch.from_numpy(np.frombuffer(data, dtype=np_dtype).reshape(shape))
        self.__cuda_array_interface__ = {"version": 3, "shape": shape, "typestr": np_dtype.str,
                                         "data": (device_pointer.value, False)}

    def tensor(self, device):
        tensor = torch.as_tensor(self, device=device)
        if tensor.device.type != "cuda" or tensor.data_ptr() != self.__cuda_array_interface__["data"][0]:
            raise RuntimeError("PyTorch did not preserve the mapped CUDA pointer")
        return tensor
