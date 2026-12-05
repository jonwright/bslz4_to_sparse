"""The low-planes untranspose's fused transpose + collect (u8 blocks, and u16 or i16
blocks with the high byte-planes empty; i16 frames also hold -1 pixels, as a Pilatus writes
gaps, whose blocks take neoshuf): the plain sparse output and the sparse-route CSC
powder must equal numpy at every cut -- including cuts at and above 255, where
nothing in such a block passes -- for every usable lowplanes-* value, with the
mask applied per pixel and in the planes (and 'none' for an all-ones mask),
for sparse and dense-ish blocks, with masked pixels holding values, at the
default 8 kB blocks and at 32 kB (planes larger than the VSX zero buffer).
"""

from __future__ import absolute_import, division, print_function

from conftest import bitshuffle
import os
import sys

_path = os.environ.get("BSLZ4_TO_SPARSE_PATH")
if _path:
    sys.path.insert(0, _path)

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
hdf5plugin = pytest.importorskip("hdf5plugin")
sp = pytest.importorskip("scipy.sparse")

import bslz4_to_sparse as b
from bslz4_to_sparse import _pipeline

SHAPE = (101, 203)     # 20503 px: full blocks and a tail


def make(kind, rng):
    n = (4,) + SHAPE
    if kind == "very sparse":
        a = np.zeros(n, np.int64)
        flat = a.reshape(4, -1)
        for f in range(4):
            idx = rng.choice(flat.shape[1], 25, replace=False)
            flat[f, idx] = rng.randint(1, 256, idx.size)
    elif kind == "clustered":            # whole 64-pixel groups full, others empty
        a = np.zeros(n, np.int64)
        flat = a.reshape(4, -1)
        for f in range(4):
            for s in rng.choice(flat.shape[1] // 64, 20, replace=False):
                flat[f, s * 64:(s + 1) * 64] = rng.randint(0, 256, 64)
    elif kind == "dense <256":
        a = rng.randint(0, 256, n)
    elif kind == "max 255":
        a = np.where(rng.random_sample(n) < 0.02, 255, 0)
    return a.astype(np.uint16)


def as_dtype(frames, dtype):
    """The frames in dtype; i16: some pixels -1 (the blocks holding them fall back to neoshuf)."""
    out = frames.astype(dtype)
    if np.dtype(dtype).kind == "i":
        out[:, ::17, 150] = -1
    return out


DTYPES = [np.uint16, np.uint8, np.int16]


def chunks_of(frames, path, nelems=0):
    with h5py.File(str(path), "w") as f:
        ds = f.create_dataset("d", data=frames, chunks=(1,) + frames.shape[1:],
                              **bitshuffle(nelems=nelems, cname="lz4"))
        return [b.read_direct_chunk(ds, (i, 0, 0))[1] for i in range(len(frames))], b.detect_codec(ds)


def masks():
    rng = np.random.RandomState(3)
    m = (rng.random_sample(SHAPE) > 0.1).astype(np.uint8)
    m[:, 60:64] = 0
    return {"ones": np.ones(SHAPE, np.uint8), "holes": m}


LOWPLANES = [n for i, n in enumerate(_pipeline.NAMES["untranspose"])
             if n.startswith("lowplanes") and _pipeline.available("untranspose", i) == 1]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("nelems", [0, 16384])       # default blocks; 32 kB of u16, 16 kB of u8
@pytest.mark.parametrize("kind", ["very sparse", "clustered", "dense <256", "max 255"])
@pytest.mark.parametrize("mname", ["ones", "holes"])
def test_sparse(tmpdir, kind, mname, nelems, dtype):
    frames = as_dtype(make(kind, np.random.RandomState(17)), dtype)
    chunks, codec = chunks_of(frames, os.path.join(str(tmpdir), "s.h5"), nelems)
    mask = masks()[mname]
    mps = ("pixel", "planes") + (("none",) if mname == "ones" else ())
    for lp, mp in [(lp, mp) for lp in LOWPLANES for mp in mps]:
        integ = b.chunk2sparse(mask, dtype=dtype, codec=codec,
                               pipeline={"untranspose": lp, "mask": mp})
        for cut in (0, 1, 100, 254, 255, 256, 1000):
            npx, (vals, adr) = integ.multi(chunks, cut)
            for f in range(len(frames)):
                flat = frames[f].ravel()
                want = np.flatnonzero((flat > cut) & (mask.ravel() > 0))
                n = int(npx[f])
                tag = (kind, mname, nelems, np.dtype(dtype).name, lp, mp, cut, f)
                assert n == want.size, tag
                assert (adr[f, :n] == want).all(), tag
                assert (vals[f, :n] == flat[want]).all(), tag


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["very sparse", "clustered", "max 255"])
@pytest.mark.parametrize("mname", ["ones", "holes"])
def test_csc_sparse_route(tmpdir, kind, mname, dtype):
    frames = as_dtype(make(kind, np.random.RandomState(18)), dtype)
    chunks, codec = chunks_of(frames, os.path.join(str(tmpdir), "c.h5"))
    mask = masks()[mname]
    npix = SHAPE[0] * SHAPE[1]
    M = sp.random(120, npix, density=0.02, format="csc", random_state=9, dtype=np.float32)
    ref = np.array([M.dot(f.ravel().astype(np.float64) * mask.ravel()) for f in frames])
    for skip in LOWPLANES + ["neoshuf"]:
        # every block takes the sparse route
        integ = b.chunk2sparseCSC(mask, M, dtype=dtype, codec=codec,
                                  pipeline={"untranspose": skip, "route": "sparse"})
        for cut in (0, 7, 255):
            npx, (vals, adr), p = integ.multi(chunks, cut)
            assert np.allclose(p, ref, rtol=1e-9, atol=1e-9), (kind, mname, skip, cut)
            for f in range(len(frames)):
                flat = frames[f].ravel()
                want = np.flatnonzero((flat > cut) & (mask.ravel() > 0))
                n = int(npx[f])
                assert n == want.size and (adr[f, :n] == want).all(), (kind, mname, skip, cut, f)
                assert (vals[f, :n] == flat[want]).all()


def test_u8_auto_takes_lowplanes():
    """The automatic untranspose for u8 and i16 is a low-planes value, as for u16."""
    mask = np.ones(SHAPE, np.uint8)
    for dt in (np.uint8, np.uint16, np.int16):
        integ = b.chunk2sparse(mask, dtype=dt, codec=b.CODEC_LZ4)
        assert b.describe(integ.pipeline)["untranspose"] in LOWPLANES, np.dtype(dt).name


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["clustered", "dense <256", "max 255"])
def test_csc_dense_route(tmpdir, kind, dtype):
    """The dense route builds the pixel block from the low planes (u16; u8 blocks take neoshuf): the
    powder and the sparse output of every low-planes value equal numpy's."""
    frames = as_dtype(make(kind, np.random.RandomState(19)), dtype)
    chunks, codec = chunks_of(frames, os.path.join(str(tmpdir), "d.h5"))
    mask = masks()["holes"]
    npix = SHAPE[0] * SHAPE[1]
    M = sp.random(120, npix, density=0.02, format="csc", random_state=11, dtype=np.float32)
    ref = np.array([M.dot(f.ravel().astype(np.float64) * mask.ravel()) for f in frames])
    for lp in LOWPLANES + ["neoshuf"]:
        integ = b.chunk2sparseCSC(mask, M, dtype=dtype, codec=codec,
                                  pipeline={"untranspose": lp, "route": "dense"})
        for cut in (0, 9):
            npx, (vals, adr), p = integ.multi(chunks, cut)
            assert np.allclose(p, ref, rtol=1e-9, atol=1e-9), (kind, lp, cut)
            for f in range(len(frames)):
                flat = frames[f].ravel()
                want = np.flatnonzero((flat > cut) & (mask.ravel() > 0))
                n = int(npx[f])
                assert n == want.size and (adr[f, :n] == want).all(), (kind, lp, cut, f)
                assert (vals[f, :n] == flat[want]).all(), (kind, lp, cut, f)
