"""Tests for the optional `slabitz` GPU decoder hook in bslz4_to_sparse.cuda."""

from __future__ import absolute_import, division, print_function

import os
import struct
import sys

_path = os.environ.get("BSLZ4_TO_SPARSE_PATH")
if _path:
    sys.path.insert(0, _path)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from conftest import bitshuffle, zstd_writer_available  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

h5py = pytest.importorskip("h5py")
hdf5plugin = pytest.importorskip("hdf5plugin")
slabitz = pytest.importorskip("slabitz")

import bslz4_to_sparse as b  # noqa: E402

try:
    from bslz4_to_sparse import cuda as g

    if g.device_count() < 1:
        pytest.skip("no CUDA device", allow_module_level=True)
except Exception:  # noqa: BLE001
    pytest.skip("no CUDA device", allow_module_level=True)


def _to_device(host):
    if g.backend == "cupy":
        import cupy as cp

        return cp.asarray(host)
    from bslz4_to_sparse.cuda import _backend_drv as drv

    return drv.asarray(host)


def _example_path(name):
    d = os.environ.get("SLABITZ_EXAMPLES")
    if d:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return None


def _read_h5_chunks(path, nframes):
    with h5py.File(path, "r") as f:
        ds = None
        for k in ("data", "entry/data/data", "d"):
            if k in f:
                ds = f[k]
                break
        if ds is None:
            def _find(group):
                for key in group:
                    obj = group[key]
                    if isinstance(obj, h5py.Dataset) and obj.ndim == 3:
                        return obj
                    if isinstance(obj, h5py.Group):
                        found = _find(obj)
                        if found is not None:
                            return found
                return None

            ds = _find(f)
        assert ds is not None, "no 3D dataset found in %s" % path
        n = min(int(nframes), int(ds.shape[0]))
        chunks = [b.read_direct_chunk(ds, (i, 0, 0))[1] for i in range(n)]
        return chunks, np.dtype(ds.dtype), tuple(int(s) for s in ds.shape[1:])


def _make_chunks(frames, cname, nelems=0, tmpdir=None, name="tmp.h5"):
    path = os.path.join(str(tmpdir), name)
    with h5py.File(path, "w") as f:
        ds = f.create_dataset(
            "d",
            data=frames,
            chunks=(1,) + frames.shape[1:],
            **bitshuffle(nelems=nelems, cname=cname)
        )
        return [b.read_direct_chunk(ds, (i, 0, 0))[1] for i in range(len(frames))]


def _load_silicon_lz4(tmpdir, nframes=16):
    p = _example_path("silicon_lz4.h5")
    if p is not None:
        chunks, dtype, shape = _read_h5_chunks(p, nframes)
        mask = np.ones(shape, np.uint8)
        mp = _example_path("mask.h5")
        if mp is not None:
            with h5py.File(mp, "r") as mf:
                if "mask" in mf and mf["mask"].shape == shape:
                    mask = (mf["mask"][:] == 0).astype(np.uint8)
        return chunks, mask, dtype, shape, 20.0
    rng = np.random.RandomState(42)
    frames = rng.poisson(3.0, (nframes, 93, 217)).astype(np.uint16)
    mask = (rng.random_sample((93, 217)) > 0.05).astype(np.uint8)
    return _make_chunks(frames, "lz4", tmpdir=tmpdir), mask, np.uint16, (93, 217), 3.0


def _make_split_1d(npix, nbins, seed=7):
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.RandomState(seed)
    n = rng.randint(1, 4, npix)
    start = rng.randint(0, nbins - 3, npix)
    indptr = np.concatenate(([0], np.cumsum(n)))
    indices = np.concatenate([np.arange(start[i], start[i] + n[i]) for i in range(npix)])
    w = rng.random_sample(int(n.sum())) + 0.1
    w /= np.add.reduceat(w, indptr[:-1]).repeat(n)
    return sp.csc_matrix(
        (w.astype(np.float32), indices.astype(np.int32), indptr.astype(np.int32)),
        shape=(nbins, npix),
    )


def test_lz4_identical_builtin_vs_slabitz(tmpdir):
    """Acceptance 1: 8 kB-block LZ4 produces bit-identical results through builtin and slabitz."""
    chunks, mask, dtype, shape, cut = _load_silicon_lz4(tmpdir, nframes=16)
    n = len(chunks)

    c_bi = g.chunk2sparse(mask, dtype, b.CODEC_LZ4, decoder="builtin")
    c_sb = g.chunk2sparse(mask, dtype, b.CODEC_LZ4, decoder="slabitz")

    n0, (v0, i0) = c_bi.multi(chunks, cut)
    n1, (v1, i1) = c_sb.multi(chunks, cut)
    assert np.array_equal(n0, n1)
    total_nz = int(n0.sum())
    assert n > 0 and total_nz > 0
    print("\n[Acceptance 1] LZ4 frames=%d total_nonzeros=%d" % (n, total_nz))
    for f in range(n):
        k = int(n0[f])
        assert np.array_equal(v0[f, :k], v1[f, :k])
        assert np.array_equal(i0[f, :k], i1[f, :k])

    d0 = c_bi.decompress(chunks).get()
    d1 = c_sb.decompress(chunks).get()
    assert np.array_equal(d0, d1)

    lens = np.array([len(c) for c in chunks], np.int64)
    offs = np.concatenate(([0], np.cumsum(lens)[:-1]))
    d_buf = _to_device(np.frombuffer(b"".join(chunks), np.uint8))
    nd, (vd, id_) = c_sb.from_device(d_buf, offs, lens, cut)
    assert np.array_equal(n0, nd)
    for f in range(n):
        k = int(n0[f])
        assert np.array_equal(v0[f, :k], vd[f, :k])
        assert np.array_equal(i0[f, :k], id_[f, :k])


def test_zstd_matches_cpu(tmpdir):
    """Acceptance 2: bitshuffle-zstd through decoder='auto' matches the CPU path."""
    cases = []
    for fname, cut in (("silicon_u16_zstd2_256k.h5", 20.0), ("ceo2_u32_zstd2_256k.h5", 20.0)):
        p = _example_path(fname)
        if p is not None:
            chunks, dtype, shape = _read_h5_chunks(p, 8)
            cases.append((fname, chunks, np.ones(shape, np.uint8), dtype, cut))

    if zstd_writer_available():
        rng = np.random.RandomState(11)
        frames = rng.poisson(2.5, (6, 93, 217)).astype(np.uint16)
        chunks = _make_chunks(frames, "zstd", tmpdir=tmpdir, name="synth_zstd.h5")
        mask = (rng.random_sample((93, 217)) > 0.1).astype(np.uint8)
        cases.append(("synth_u16_zstd", chunks, mask, np.uint16, 2.0))

    if not cases:
        pytest.skip("no zstd example files and hdf5plugin cannot write zstd")

    total_frames = 0
    total_nz = 0
    for name, chunks, mask, dtype, cut in cases:
        cpu = b.chunk2sparse(mask, dtype, b.CODEC_ZSTD)
        gpu = g.chunk2sparse(mask, dtype, b.CODEC_ZSTD, decoder="auto")
        nc, (vc, ic) = cpu.multi(chunks, cut)
        ng, (vg, ig) = gpu.multi(chunks, cut)
        assert np.array_equal(nc, ng), name
        for f in range(len(chunks)):
            k = int(nc[f])
            assert np.array_equal(vc[f, :k], vg[f, :k]), (name, f)
            assert np.array_equal(ic[f, :k], ig[f, :k]), (name, f)
        total_frames += len(chunks)
        total_nz += int(nc.sum())

        # Also check auto-detected codec (codec=None) and dense decompress
        gpu_auto = g.chunk2sparse(mask, dtype, None)
        d_gpu = gpu_auto.decompress(chunks).get().reshape(len(chunks), -1)
        d_cpu = b.decompress(chunks, dtype).reshape(len(chunks), -1)
        assert np.array_equal(d_gpu, d_cpu), name

    assert total_frames > 0 and total_nz > 0
    print("\n[Acceptance 2] zstd cases=%d frames=%d total_nonzeros=%d" % (
        len(cases), total_frames, total_nz
    ))


def test_csc_integrate_both_decoders_and_zstd(tmpdir):
    """Acceptance 3: chunk2sparseCSC.integrate matches across builtin/slabitz on LZ4 and CPU on zstd."""
    chunks, mask, dtype, shape, cut = _load_silicon_lz4(tmpdir, nframes=8)
    M = _make_split_1d(mask.size, 128, seed=13)

    csc_bi = g.chunk2sparseCSC(mask, M, dtype, b.CODEC_LZ4, decoder="builtin")
    csc_sb = g.chunk2sparseCSC(mask, M, dtype, b.CODEC_LZ4, decoder="slabitz")

    p_bi = csc_bi.integrate(chunks).get()
    p_sb = csc_sb.integrate(chunks).get()
    assert np.array_equal(p_bi, p_sb)

    n0, (v0, i0), m_bi = csc_bi.multi(chunks, cut)
    n1, (v1, i1), m_sb = csc_sb.multi(chunks, cut)
    assert np.array_equal(n0, n1) and np.array_equal(m_bi, m_sb)
    assert np.allclose(p_bi, m_bi)

    lens = np.array([len(c) for c in chunks], np.int64)
    offs = np.concatenate(([0], np.cumsum(lens)[:-1]))
    d_buf = _to_device(np.frombuffer(b"".join(chunks), np.uint8))
    assert np.array_equal(p_bi, csc_sb.integrate_from_device(d_buf, offs, lens).get())
    print("\n[Acceptance 3] LZ4 integrate frames=%d bins=%d" % (len(chunks), M.shape[0]))

    p_z = _example_path("silicon_u16_zstd2_256k.h5")
    if p_z is not None:
        z_chunks, z_dtype, z_shape = _read_h5_chunks(p_z, 4)
        z_mask = np.ones(z_shape, np.uint8)
        z_M = _make_split_1d(z_mask.size, 128, seed=17)
        cpu_csc = b.chunk2sparseCSC(z_mask, z_M, z_dtype, b.CODEC_ZSTD)
        gpu_csc = g.chunk2sparseCSC(z_mask, z_M, z_dtype, b.CODEC_ZSTD, decoder="auto")
        _, _, p_cpu = cpu_csc.multi(z_chunks, cut)
        p_gpu = gpu_csc.integrate(z_chunks).get()
        assert np.allclose(p_gpu, p_cpu, rtol=1e-12, atol=1e-10)


def test_corrupt_zstd_chunk_skipped(tmpdir):
    """Acceptance 4: a corrupt zstd chunk flags d_err[i]!=0 and leaves neighbours intact."""
    if not zstd_writer_available():
        pytest.skip("hdf5plugin cannot write zstd")
    rng = np.random.RandomState(19)
    frames = rng.randint(10, 500, (4, 93, 217), dtype=np.uint16)
    chunks = _make_chunks(frames, "zstd", tmpdir=tmpdir, name="corrupt_zstd.h5")
    dtype, shape = np.uint16, (93, 217)

    mask = np.ones(shape, np.uint8)
    c = g.chunk2sparse(mask, dtype, b.CODEC_ZSTD, decoder="auto")
    want = b.decompress([chunks[0], chunks[2], chunks[3]], dtype).reshape(3, shape[0], shape[1])

    bad = bytearray(chunks[1])
    bad[16:20] = b"\x00\x00\x00\x00"
    mixed = [chunks[0], bytes(bad), chunks[2], chunks[3]]

    d_out = _to_device(np.zeros((4, shape[0], shape[1]), dtype))
    with pytest.raises(Exception, match=r"corrupt.*chunks \[1\]"):
        c.decompress(mixed, out=d_out)

    err = c.d_err[:4].get()
    assert err[0] == 0 and err[1] != 0 and err[2] == 0 and err[3] == 0
    got = d_out.get()
    assert np.array_equal(got[0], want[0])
    assert np.array_equal(got[2], want[1])
    assert np.array_equal(got[3], want[2])

    with pytest.raises(Exception, match=r"corrupt.*chunks \[1\]"):
        c.multi(mixed, 5.0)

    # Context survives and decodes valid chunks after an error
    assert np.array_equal(c.decompress([chunks[0], chunks[2], chunks[3]]).get(), want)

    p_si = _example_path("silicon_u16_zstd2_256k.h5")
    if p_si is not None:
        si_chunks, si_dt, si_shape = _read_h5_chunks(p_si, 4)
        si_want = b.decompress([si_chunks[0], si_chunks[2], si_chunks[3]], si_dt).reshape(
            3, si_shape[0], si_shape[1]
        )
        si_c = g.chunk2sparse(np.ones(si_shape, np.uint8), si_dt, b.CODEC_ZSTD, decoder="auto")
        for mode in ("magic", "len"):
            si_bad = bytearray(si_chunks[1])
            if mode == "magic":
                si_bad[16:20] = b"\x00\x00\x00\x00"
            else:
                si_bad[12:16] = struct.pack(">I", len(si_bad))
            si_mixed = [si_chunks[0], bytes(si_bad), si_chunks[2], si_chunks[3]]
            si_out = _to_device(np.zeros((4, si_shape[0], si_shape[1]), si_dt))
            with pytest.raises(Exception, match=r"corrupt.*chunks \[1\]"):
                si_c.decompress(si_mixed, out=si_out)
            si_err = si_c.d_err[:4].get()
            assert si_err[0] == 0 and si_err[1] != 0 and si_err[2] == 0 and si_err[3] == 0
            si_got = si_out.get()
            assert np.array_equal(si_got[0], si_want[0])
            assert np.array_equal(si_got[2], si_want[1])
            assert np.array_equal(si_got[3], si_want[2])


def test_non_default_lz4_block_size_and_env_override(tmpdir, monkeypatch):
    """Non-8 kB LZ4 uses slabitz in auto mode; BSLZ4_DECODER overrides default."""
    rng = np.random.RandomState(23)
    frames = rng.poisson(2.0, (4, 128, 128)).astype(np.uint16)
    mask = np.ones((128, 128), np.uint8)
    # nelems=8192 for uint16 -> 16384-byte blocks (not 8192)
    chunks = _make_chunks(frames, "lz4", nelems=8192, tmpdir=tmpdir, name="lz4_16k.h5")

    c_auto = g.chunk2sparse(mask, np.uint16, b.CODEC_LZ4, decoder="auto")
    n_gpu, (v_gpu, i_gpu) = c_auto.multi(chunks, 2.0)
    n_cpu, (v_cpu, i_cpu) = b.chunk2sparse(mask, np.uint16, b.CODEC_LZ4).multi(chunks, 2.0)
    assert np.array_equal(n_gpu, n_cpu)
    for f in range(len(chunks)):
        k = int(n_cpu[f])
        assert np.array_equal(v_gpu[f, :k], v_cpu[f, :k])
        assert np.array_equal(i_gpu[f, :k], i_cpu[f, :k])

    c_bi = g.chunk2sparse(mask, np.uint16, b.CODEC_LZ4, decoder="builtin")
    with pytest.raises(Exception, match="block size 16384"):
        c_bi.multi(chunks, 2.0)

    monkeypatch.setenv("BSLZ4_DECODER", "slabitz")
    c_env = g.chunk2sparse(mask, np.uint16, b.CODEC_LZ4)
    assert c_env.decoder == "slabitz" and c_env._use_slabitz
    c_explicit = g.chunk2sparse(mask, np.uint16, b.CODEC_LZ4, decoder="builtin")
    assert c_explicit.decoder == "builtin" and not c_explicit._use_slabitz


def _zstd_frames(tmpdir, name):
    if not zstd_writer_available():
        pytest.skip("hdf5plugin cannot write zstd")
    frames = np.random.RandomState(29).poisson(2.5, (6, 93, 217)).astype(np.uint16)
    return frames, _make_chunks(frames, "zstd", tmpdir=tmpdir, name=name)


def test_zstd_when_slabitz_decodes_again(tmpdir, monkeypatch):
    """A call whose scratch memory was too small is decoded in Codec.wait(), not on the stream."""
    frames, chunks = _zstd_frames(tmpdir, "again.h5")
    mask = np.ones(frames.shape[1:], np.uint8)
    monkeypatch.setenv("SLABITZ_FORCE_OVERFLOW", "2")  # every zstd call; read with the first one
    c = g.chunk2sparse(mask, np.uint16, b.CODEC_ZSTD)
    assert np.array_equal(c.decompress(chunks).get(), frames)
    ng, (vg, ig) = c.multi(chunks, 2.0)
    nc, (vc, ic) = b.chunk2sparse(mask, np.uint16, b.CODEC_ZSTD).multi(chunks, 2.0)
    assert np.array_equal(ng, nc) and nc.sum() > 0
    for f in range(len(chunks)):
        assert np.array_equal(vg[f, : nc[f]], vc[f, : nc[f]])
        assert np.array_equal(ig[f, : nc[f]], ic[f, : nc[f]])


def test_zstd_from_device_to_the_end_of_the_buffer(tmpdir):
    """slabitz reads 64 bytes past the last zstd chunk; the caller's buffer may end there."""
    frames, chunks = _zstd_frames(tmpdir, "end.h5")
    lens = np.array([len(x) for x in chunks], np.int64)
    offs = np.cumsum(lens) - lens
    buf = _to_device(np.frombuffer(b"".join(chunks), np.uint8))
    c = g.chunk2sparse(np.ones(frames.shape[1:], np.uint8), np.uint16, b.CODEC_ZSTD)
    assert np.array_equal(c.decompress_from_device(buf, offs, lens).get(), frames)
