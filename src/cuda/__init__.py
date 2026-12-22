"""GPU (CUDA) chunk2sparse and chunk2sparseCSC: the CPU classes' call API, decoding on the GPU.
Optional: importing this needs a CUDA GPU.  Two backends (`backend` says which is in use): cupy,
which compiles the kernels with NVRTC, and the driver backend, which needs only the NVIDIA driver
(the kernels are precompiled in bslz4_kernels.fatbin).  cupy is used when it imports, else the
driver backend; BSLZ4_CUDA_BACKEND=cupy or =driver chooses.  See _gpu.py for the differences.

Porting to other devices (design note): the builtin lz4 decoder is the only part tied to
NVIDIA's 32-lane warps.  Bitshuffle-zstd chunks and LZ4 chunks with non-8 kB blocks are decoded
on the GPU when the optional `slabitz` package is installed (`decoder="auto"`, or
`decoder="slabitz"` / `BSLZ4_DECODER=slabitz` to use it for 8 kB LZ4 too).  The CPU classes are
the test oracle for any such port."""

from __future__ import absolute_import, division, print_function

from ._gpu import backend, chunk2sparse, chunk2sparseCSC, device_count, device_name, release_shared

__all__ = [
    "backend", "chunk2sparse", "chunk2sparseCSC", "device_count", "device_name", "release_shared"
]
