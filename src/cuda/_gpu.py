"""GPU (CUDA, cupy) versions of chunk2sparse and chunk2sparseCSC, with the same call API as the CPU
classes:

    c = chunk2sparse(mask, dtype, codec)           c(chunk, cut) -> npixels, (values, indices)
    c = chunk2sparseCSC(mask, csc, dtype, codec)   c(chunk, cut) -> npixels, (values, indices),
                                                   powder
    c.multi(chunks, cut), c.from_buffer(base, offsets, lengths, cut), c.coo(chunk, cut)

Differences from the CPU classes:
  * builtin decoder: lz4 only, 8 kB blocks (the bitshuffle default); when the optional `slabitz`
    package is installed, `decoder="auto"` (default) also decodes bitshuffle-zstd chunks and LZ4
    chunks of any block size (and `decoder="slabitz"` / `BSLZ4_DECODER=slabitz` selects it for
    8 kB LZ4 too); pixels u8/u16/u32/i8/i16/i32/f32; `pipeline` is accepted and ignored;
  * `acc` chooses the accumulator of the matrix product: 'f64' (default: f32 weights, f64 sums as
    pyFAI), 'f32' (fast; relative error about 1e-6); a matrix from fixed_point_matrix is summed as
    'i64' (exact integer sums, returned as int64: divide by `powder_scale` for float);
  * `batch` = frames decoded together (the dense frames in GPU memory: batch x frame bytes).
    None: as many as fit in 3/4 of the device's L2 cache when that is at least 8 (the collect
    re-reads them from the cache), else 64; at most 64, and the frames and lists of a batch take
    at most 1/16 of the device memory (a guess, for small cards).  Measured on Eiger 4M u16
    frames, kernel time per frame: L40S (96 MB L2) best at 8; H200 (60 MB) and A100 (40 MB) best
    at 64, and 3 to 16 slower there.
    `group` = frames uploaded and unblocked together; None: every frame of the call, at most 256
    (at least `batch` when room allows), and fewer when their compressed chunks would take more than 1/16 of the
    device memory or of the host memory (the chunks are staged in both).  The block headers of a frame are walked by one GPU thread, so the walk costs about the same
    for 1 or 256 frames.
    `unblock` = 'gpu' (that walk, a kernel) or 'cpu' (bslz4_to_sparse.block_starts on the host,
    uploaded: for a small group, or a small GPU).
    The result arrays are numpy (as the CPU classes) and are
    overwritten by the next call.  decompress(chunks) and, for chunk2sparseCSC, integrate(chunks)
    keep their result on the GPU instead: in the caller's GPU array `out`, else a new device array
    each call (see their docstrings).
  * `device`: the GPU (None: the current one), made current in the calling thread.
  * where the chunks are and where the results go, by name:
        chunks in host memory          multi, from_buffer, __call__   -> lists on the host
                                       decompress, integrate          -> arrays on the GPU
        chunks already in GPU memory   from_device                    -> lists on the host
        (GPUDirect Storage, ...)       decompress_from_device,
                                       integrate_from_device          -> arrays on the GPU
  * the matrix is the one chunk2sparseCSC takes (scipy csc / pyFAI CSC engine, or
    fixed_point_matrix); normalise_matrix and the mask folding are bslz4_to_sparse._matrix's.  Per
    batch: decompress into dense frames in GPU memory, then the matrix product (CSR, one thread
    block per bin, no atomics) and the collect of the pixels above the cut, as separate kernels
    (bslz4_split.cu).

howmany / thresholds are the CPU classes' (see _toppix.py).  On the GPU, a frame's list is written
by the device when it holds at most `cap` = nbytes / (4 + bpp) pixels (indices + values never take
more than the raw frame) and, with a howmany, by top_pixels on the device.  A frame with more than
cap pixels above the cut, when all of them were asked for (howmany None or above cap), is not
sparse: its dense frame is copied back and listed on the host (slow, and counted in `last_host`).
GPU memory per object: the dense frames (batch x frame bytes) and batch x min(howmany, cap) listed
pixels; the matrix and the mask are shared by every object of the process.
"""

from __future__ import absolute_import, division, print_function

import hashlib
import os
import struct
import threading
import numpy as np

_choice = os.environ.get("BSLZ4_CUDA_BACKEND")  # "cupy", "driver", or unset: cupy if it imports
if _choice == "driver":  # precompiled fatbin, driver API, no cupy
    from . import _backend_drv as cu
elif _choice == "cupy":
    from . import _backend as cu
else:
    try:
        from . import _backend as cu
    except ImportError:
        from . import _backend_drv as cu
backend = "driver" if cu.__name__.endswith("_backend_drv") else "cupy"
from .. import _matrix, _toppix
from .._pipeline import CODEC_LZ4, CODEC_ZSTD

BLOCK = 8192
SLACK = 64  # bytes behind the chunks that slabitz may read (zstd)
HERE = os.path.dirname(os.path.abspath(__file__))
CTYPE = {
    "u1": "unsigned char",
    "i1": "signed char",
    "u2": "unsigned short",
    "i2": "short",
    "u4": "unsigned int",
    "i4": "int",
    "f4": "float",
}
ACC = {
    "f32": ("float", "float", np.float32),
    "f64": ("float", "double", np.float64),  # weight, accumulator
    "i64": ("unsigned int", "unsigned long long", np.int64),  # adds modulo 2**64, as the CPU
}
FRAMES_PER_READ = (
    2  # frames each (weight, index) read of csr1d is applied to (2 was best on a GTX 1060)
)
MAXTHR = _toppix.MAXTHR  # top_pixels thresholds (MAXTHR in bslz4_split.cu)
_mods = {}
_shared_dev = (
    {}
)  # (device, kind, digest) -> device arrays (read only), shared by all objects of the process
_shared_lock = threading.Lock()


def _digest(arrays):
    h = hashlib.blake2b(digest_size=20) if hasattr(hashlib, "blake2b") else hashlib.sha1()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(repr((a.dtype.str, a.shape)).encode())
        h.update(a.reshape(-1).view(np.uint8))
    return h.hexdigest()


def _slab_room(dev):
    """The bytes a group's slab of chunks may take: 1/16 of the memory of device `dev`, and of the
    host's (it is pinned there too) where the host tells its size."""
    room = cu.memory_bytes(dev)
    try:
        room = min(room, os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):  # no sysconf (Windows), or no such name
        pass
    return room // 16


def _shared(dev, kind, arrays):
    """Device copies of read-only host arrays (matrix, mask), uploaded once per process and
    device."""
    key = (dev, kind, _digest(arrays))
    with _shared_lock:
        if key not in _shared_dev:
            with cu.device(dev):
                _shared_dev[key] = tuple(cu.asarray(np.ascontiguousarray(a)) for a in arrays)
                cu.synchronize(dev)
        return _shared_dev[key]


def device_count():
    """The number of CUDA GPUs."""
    return cu.device_count()


def device_name(dev=0):
    """The name of CUDA GPU `dev`, e.g. "Tesla V100-SXM2-32GB"."""
    return cu.device_name(dev)


def release_shared():
    """Drop the shared matrices and masks (objects still alive keep their references)."""
    with _shared_lock:
        _shared_dev.clear()


def _ctype(dt):
    return CTYPE[dt.kind + str(dt.itemsize)]


def _csr_name(dt, acc, F):
    w, a, _ = ACC[acc]
    return "csr1d<%s, %s, %s, %d>" % (_ctype(dt), w, a, F)


def _module(dtype, acc=None):
    """The kernels for one pixel dtype (and accumulator, for the matrix product), compiled by
    NVRTC."""
    key = (dtype.str, acc)
    if key not in _mods:
        src = "".join(
            open(os.path.join(HERE, f)).read()
            for f in ("nvcomp_lz4.cuh", "shuffle_warp.cuh", "bslz4_split.cu")
        )
        names = ["count_above<%s>" % _ctype(dtype), "collect_write<%s>" % _ctype(dtype)]
        if acc is not None:
            names += [_csr_name(dtype, acc, F) for F in sorted({1, FRAMES_PER_READ})]
            names += ["permute_gather<%s>" % _ctype(dtype)]
        _mods[key] = cu.build_module(src, names)
    return _mods[key]


def _fixed_np(dt):
    return ACC[dt][2]


def _bytes(buf):
    """A flat uint8 view of any contiguous buffer (bytes, mmap, numpy array), no copy."""
    return buf.reshape(-1).view(np.uint8) if isinstance(buf, np.ndarray) else np.frombuffer(buf, np.uint8)


def _try_import_slabitz():
    try:
        import slabitz
        return slabitz
    except ImportError:
        return None


def _chunk_header(cmp):
    """(total bytes, block bytes) from the 12-byte bitshuffle header."""
    return struct.unpack_from(">QI", cmp)


_UNBLOCK_ERRORS = {  # err of the unblock and decompress kernels (bslz4_split.cu) and slabitz
    1: "a chunk is corrupt or truncated (a block lies outside it)",
    2: "a chunk is corrupt or truncated (its raw tail lies outside it)",
    3: "-106: a chunk is not a frame of the mask's size",
    4: "a chunk's blocks are not %d bytes, the only size the GPU decoder takes" % BLOCK,
    5: "a chunk is zstd: the GPU decoder does lz4 only",
    6: "a chunk is corrupt (an lz4 block does not decode to its size)",
    -5: "a chunk is corrupt or truncated (slabitz)",
    -6: "a chunk exceeds decoder limits (slabitz)",
    -7: "a chunk uses an unsupported zstd feature (slabitz)",
}


def _raise_bad_chunks(err, f0):
    """err: the unblock and decompress kernels' codes of frames f0 .. of the call"""
    if err.any():
        raise Exception("Error decoding batch: " + ". ".join(
            "%s; chunks %s" % (_UNBLOCK_ERRORS.get(int(e), "error %d" % e),
                               (np.flatnonzero(err == e) + f0).tolist())
            for e in np.unique(err[err != 0])))


class chunk2sparse(object):
    """Decode bitshuffle-lz4 (and, when `slabitz` is installed, bitshuffle-zstd) chunks of
    (ni, nj) frames into the pixels above a cut (and not masked).  No from_frames; last_host
    counts the frames that fell back to the host (see the module docstring).

    decoder: "auto" (default; or env BSLZ4_DECODER), "builtin", or "slabitz".
      "auto" uses builtin for 8 kB-block LZ4, and slabitz for zstd or other LZ4 block sizes."""

    def __init__(
        self,
        mask,
        dtype=np.uint16,
        codec=None,
        pipeline=None,
        batch=None,
        howmany=None,
        thresholds=None,
        group=None,
        unblock="gpu",
        device=None,
        decoder=None,
    ):
        self._dev = cu.device_id() if device is None else int(device)
        cu.use_device(self._dev)  # another library may have made its own context current
        if decoder is None:
            decoder = os.environ.get("BSLZ4_DECODER") or "auto"
        if decoder not in ("auto", "builtin", "slabitz"):
            raise ValueError("decoder must be 'auto', 'builtin', or 'slabitz'")
        self.decoder = decoder
        if decoder == "slabitz":
            import slabitz  # noqa: F401
        if codec is not None:
            if codec == CODEC_LZ4:
                pass
            elif codec == CODEC_ZSTD:
                if decoder == "builtin" or (decoder == "auto" and _try_import_slabitz() is None):
                    raise ValueError("the GPU decoder does lz4 only")
            else:
                raise ValueError("the GPU decoder does lz4 only")
        self._codec = codec
        self._codec_pending = codec is None
        self._block_bytes = None
        self._sbz_dec = None
        self._use_slabitz = (decoder == "slabitz") or (decoder == "auto" and codec == CODEC_ZSTD)
        self.dtype = np.dtype(dtype)
        if (
            self.dtype.itemsize not in (1, 2, 4)
            or self.dtype.kind not in "uif"
            or (self.dtype.kind == "f" and self.dtype.itemsize != 4)
        ):
            raise ValueError(
                "GPU pixel dtype %s not supported (u8,u16,u32,i8,i16,i32,f32)" % self.dtype
            )
        self.nfast = mask.shape[1]
        self.mask = np.ascontiguousarray(mask.ravel(), np.uint8)
        self.npix = mask.size
        self.bpp = self.dtype.itemsize
        self.kind = {"u": 0, "i": 1, "f": 2}[self.dtype.kind]
        self.nbytes = self.npix * self.bpp
        self.stride = (
            (self.nbytes + BLOCK - 1) // BLOCK * BLOCK
        )  # bytes per dense frame (16-byte aligned stores)
        self.stride_el = self.stride // self.bpp
        nfull = self.nbytes // BLOCK
        part = self.nbytes - nfull * BLOCK
        self.tocopy = part % (self.bpp * 8)
        self.nstored = nfull + ((part - self.tocopy) > 0)  # blocks with an lz4 stream
        self.ntot = nfull + (part > 0)  # blocks of pixels
        if batch is None:
            fit = int(0.75 * cu.l2_bytes(self._dev)) // self.stride
            room = cu.memory_bytes(self._dev) // (16 * 2 * self.stride)  # frames + lists
            batch = max(1, min(fit if fit >= 8 else 64, 64, room))
        self.batch = int(batch)
        self.group = None if group is None else int(group)
        self._room = _slab_room(self._dev)  # the most a slab of chunks takes, group None
        if self.batch < 1 or (self.group is not None and self.group < 1):
            raise ValueError("batch and group must be at least 1")
        if unblock not in ("gpu", "cpu"):
            raise ValueError("unblock must be 'gpu' or 'cpu'")
        self.unblock = unblock
        self.stream = cu.Stream()
        self.mod = _module(self.dtype, self._acc())
        self.k_unblock = self.mod.get_function("unblock")
        self.k_decompress = self.mod.get_function("decompress")
        self.k_count = self.mod.get_function("count_above<%s>" % _ctype(self.dtype))
        self.k_write = self.mod.get_function("collect_write<%s>" % _ctype(self.dtype))
        self.k_scan = self.mod.get_function("scan_counts")
        self.k_choose = self.mod.get_function("choose_level")
        self.k_images = self.mod.get_function("scan_images")
        (self.d_mask,) = _shared(self._dev, "mask", [self.mask])
        self.cap = self.nbytes // (
            4 + self.bpp
        )  # pixels a frame's list may hold: indices + values <= frame bytes
        self._cap = 0
        self._gcap = 0
        self._slab_cap = 0
        self._nframes = 0
        self.d_thr_i = cu.zeros(MAXTHR, np.int64)
        self.d_thr_f = cu.zeros(MAXTHR, np.float32)
        self.last_host = 0
        self.set_top_pixels(howmany, thresholds)

    def set_top_pixels(self, howmany=None, thresholds=None):
        """As the constructor's howmany and thresholds (_toppix): None for every pixel above the
        cut."""
        self.howmany, self.thresholds = _toppix.check(howmany, thresholds)
        # the device lists at most hm pixels per frame; thresholds only matter when it can honour
        # howmany
        self._fallback = self.howmany is None or self.howmany > self.cap
        self._hm = self.cap if self._fallback else self.howmany
        self._ndev_thr = (
            0 if self._fallback else (MAXTHR if self.thresholds is None else len(self.thresholds))
        )
        self._cap = 0  # the next call sizes the lists and the per-level counts again

    # -- the matrix subclass overrides these
    def _acc(self):
        return None

    # -- buffers
    def _ensure(self, nframes, slab_bytes, G, lists=True):
        G = min(G, nframes)
        B = min(self.batch, G)
        # the capacities are set once their buffers are made: a failed allocation (out of memory)
        # leaves them describing the buffers the object still has
        # one group: chunks (slabitz reads up to SLACK bytes past them) and block starts
        if self._gcap < G or self._slab_cap < slab_bytes + SLACK:
            g = max(self._gcap, G)
            slab_cap = max(self._slab_cap, int(slab_bytes * 1.25) + SLACK)
            self.h_slab = cu.pinned(slab_cap)
            self.d_slab = cu.empty(slab_cap, np.uint8)
            self.d_off = cu.empty(g, np.int64)
            self.d_end = cu.empty(g, np.int64)
            self.d_err = cu.empty(g, np.int32)
            self.d_starts = cu.empty((g, max(self.nstored, 1)), np.uint32)
            if self.unblock == "cpu":
                ns = g * max(self.nstored, 1)
                self.h_starts = np.frombuffer(cu.pinned(ns * 4), np.uint32, ns)
                self.h_err = np.frombuffer(cu.pinned(g * 4), np.int32, g)
            self._gcap, self._slab_cap = g, slab_cap
        if self._cap < B:  # one batch: dense frames, counts, lists
            n = max(self._cap, B)
            if getattr(self, "d_dense", None) is None or self.d_dense.size < n * self.stride:
                self.d_dense = cu.empty(n * self.stride, np.uint8)
            lv = self._ndev_thr + 1  # levels: the cut, then each threshold
            self.d_counts = cu.empty((lv * n, self.ntot), np.uint32)
            self.d_offs = cu.empty((lv * n, self.ntot), np.uint32)
            self.d_npxl = cu.empty(lv * n, np.int32)
            self.d_level = cu.empty(n, np.int32)
            self.d_npx = cu.empty(n, np.int32)
            self.d_imgoff = cu.empty(n, np.uint32)
            nl = max(n * self._hm, 1)  # lists of n frames: at most n * nbytes bytes
            self.d_outv = cu.empty(nl, self.dtype)
            self.d_outi = cu.empty(nl, np.uint32)
            self.h_outv = np.frombuffer(cu.pinned(nl * self.bpp), self.dtype, nl)
            self.h_outi = np.frombuffer(cu.pinned(nl * 4), np.uint32, nl)
            self._on_resize(n)
            self._cap = n
        if not lists:  # decompress / integrate: results stay on the device
            return
        if self._nframes < nframes:  # host results keep the largest size seen; views are returned
            self._values_buf = np.empty((nframes, self.npix), self.dtype)
            self._indices_buf = np.empty((nframes, self.npix), np.uint32)
            self._nframes = nframes
        self._values = self._values_buf[:nframes]
        self._indices = self._indices_buf[:nframes]

    def _on_resize(self, n):
        pass

    def _cut(self, cut):
        if self.kind == 2:
            return np.int64(0), np.float32(cut)
        c = np.floor(cut) if np.isfinite(cut) else (2.0**62 if cut > 0 else -(2.0**62))
        return np.int64(int(max(min(c, 2.0**62), -(2.0**62)))), np.float32(0)

    def _get_slabitz_decoder(self):
        import slabitz

        if self._sbz_dec is None:
            self._sbz_dec = slabitz.Decoder(device=self._dev)
        return slabitz, self._sbz_dec

    def _sbz_codec(self, sbz):
        if self._codec == CODEC_ZSTD:
            return sbz.ZSTD
        if self._codec == CODEC_LZ4:
            return sbz.LZ4
        raise ValueError("unsupported codec %r for slabitz" % (self._codec,))

    def _sbz_geom(self):
        return (self.bpp, self.nbytes, self._block_bytes or BLOCK)

    def _prepare_slabitz(self, slab, offs, lens):
        self._slab = slab
        self._slab_offs = np.asarray(offs, np.int64)
        self._slab_lens = np.asarray(lens, np.int64)
        self.stream.use()
        return len(self._slab_offs)

    # -- one group of up to `group` chunks: upload, walk the block headers
    def _upload(self, chunk_views):
        n = len(chunk_views)
        lens = np.array([len(v) for v in chunk_views], np.int64)
        ends = np.cumsum(lens)
        offs = ends - lens
        slab = np.frombuffer(self.h_slab, np.uint8, int(ends[-1]))
        for v, o, l in zip(chunk_views, offs, lens):
            slab[o : o + l] = v
        s = self.stream
        self.d_slab[: slab.size].set(slab, s)
        if self._use_slabitz:
            return self._prepare_slabitz(self.d_slab, offs, lens)
        if self.unblock == "cpu":
            self.d_off[:n].set(offs, s)
            self.d_end[:n].set(ends, s)
            s.use()
            self._slab = self.d_slab
            self._cpu_unblock(slab, offs, lens, n)
            return n
        return self._unblock(self.d_slab, offs, lens)

    def _unblock(self, slab, offs, lens):
        """the chunks at offs (lens bytes) of the device buffer slab: offsets to the device, then
        the kernel checks their headers and walks their block headers"""
        n = len(offs)
        s = self.stream
        self.d_off[:n].set(offs, s)
        self.d_end[:n].set(offs + lens, s)
        s.use()
        self._slab = slab
        self.k_unblock(
            ((n + 63) // 64,),
            (64,),
            (
                slab,
                self.d_off,
                self.d_end,
                self.d_starts,
                np.uint32(self.nstored),
                np.uint32(self.tocopy),
                np.uint32(n),
                np.uint32(self.nbytes),
                self.d_err,
            ),
        )
        return n

    def _cpu_unblock(self, slab, offs, lens, n):
        from .. import _block_starts, _decode_error, _offset_pointers

        ptrs, lens32, _ = _offset_pointers(slab, offs, lens)
        starts = self.h_starts[: n * self.nstored]
        err = self.h_err[:n]
        rc, st, status = _block_starts(ptrs, lens32, self.dtype, starts, err)
        if rc < 0 and rc != -107:  # -107: the bad chunks are flagged and skipped, as by the kernel
            raise _decode_error(rc)
        if st.shape[1] != self.nstored:
            raise Exception(
                "Error decoding batch: %d blocks per chunk, expected %d"
                % (st.shape[1], self.nstored)
            )
        np.not_equal(status, 0, out=err)  # -107 -> 1
        s = self.stream
        self.d_starts[:n].set(st, s)
        self.d_err[:n].set(err, s)

    # -- frames s0 .. s0 + n of the group (n <= batch): decompress, collect, matrix product
    def _decompress(self, s0, n, dense, stride):
        """frames s0 .. s0 + n of the group -> dense + f * stride bytes"""
        if self._use_slabitz:
            sbz, dec = self._get_slabitz_decoder()
            dec.decode_device(
                self._slab,
                self._slab_offs[s0 : s0 + n],
                self._slab_lens[s0 : s0 + n],
                dense,
                codec=self._sbz_codec(sbz),
                geom=self._sbz_geom(),
                stride=stride,
                err=self.d_err[s0 : s0 + n],
                stream=self.stream,
            )
            try:  # here slabitz decodes again what it skipped for want of scratch memory
                dec.wait()
            except (sbz.CorruptChunk, sbz.LimitError, sbz.Unsupported):
                pass  # d_err says which chunks: _raise_bad_chunks reports them
            return
        self.k_decompress(
            (n, (self.ntot + 1) // 2),
            (32, 2),
            (
                self._slab,
                self.d_off[s0:],
                self.d_starts[s0:],
                self.d_err[s0:],
                np.uint32(self.nstored),
                np.uint32(self.ntot),
                np.uint32(self.nbytes),
                np.uint32(self.bpp),
                dense,
                np.uint64(stride),
            ),
        )

    def _launch(self, s0, n, cut):
        s = self.stream
        self._s0 = s0
        d_err = self.d_err[s0:]
        grid = (n, (self.ntot + 1) // 2)
        self._decompress(s0, n, self.d_dense, self.stride)
        cut_i, cut_f = self._cut(cut)
        nthr = self._ndev_thr
        self._thr_call = (
            _toppix.default_thresholds(cut) if self.thresholds is None else self.thresholds
        )
        if nthr:
            ti, tf = zip(*[self._cut(t) for t in self._thr_call])
            self.d_thr_i[:nthr].set(np.array(ti, np.int64), s)
            self.d_thr_f[:nthr].set(np.array(tf, np.float32), s)
        common = (
            self.d_dense,
            np.uint64(self.stride_el),
            np.uint32(self.npix),
            np.uint32(self.ntot),
            d_err,
            self.d_mask,
            cut_i,
            cut_f,
            self.d_thr_i,
            self.d_thr_f,
        )
        self.k_count(grid, (32, 2), common + (np.int32(nthr), np.uint32(n), self.d_counts))
        rows = (nthr + 1) * n  # (level, image) rows; level k of image i is row k * n + i
        self.k_scan(
            (rows,), (256,), (self.d_counts, self.d_offs, self.d_npxl, np.uint32(self.ntot))
        )
        self.k_choose(
            ((n + 63) // 64,),
            (64,),
            (
                self.d_npxl,
                np.uint32(n),
                np.int32(nthr),
                np.uint32(self._hm),
                np.uint32(self._fallback),
                self.d_level,
                self.d_npx,
            ),
        )
        self.k_images((1,), (32,), (self.d_npx, self.d_imgoff, np.uint32(n)))
        self.k_write(
            grid,
            (32, 2),
            common
            + (
                np.uint32(n),
                self.d_counts,
                self.d_offs,
                self.d_level,
                self.d_imgoff,
                np.uint32(self._hm),
                self.d_outv,
                self.d_outi,
            ),
        )
        self._dot(n)  # last: the collect re-reads the dense frames while they may still be in L2
        return n

    def _dot(self, n):
        pass

    def _fetch(self, f0, n, npx_all):
        """results of the n frames just launched -> host arrays rows f0.."""
        self.stream.synchronize()
        _raise_bad_chunks(self.d_err[self._s0 : self._s0 + n].get(), f0)
        npx = self.d_npx[:n].get()
        level = self.d_level[:n].get()
        npxl = self.d_npxl[: (self._ndev_thr + 1) * n].get().reshape(self._ndev_thr + 1, n)
        self.last_nabove[f0 : f0 + n] = npxl[
            np.clip(level, 0, None), np.arange(n)
        ]  # pixels above the cut each frame ended at
        thr = np.array(self._thr_call if self._ndev_thr else [self._call_cut], np.float64)
        self.last_cut[f0 : f0 + n] = np.where(
            level > 0, thr[np.clip(level - 1, 0, len(thr) - 1)], self._call_cut
        )
        total = int(npx.sum())
        if total:
            self.d_outv[:total].get(out=self.h_outv[:total])
            self.d_outi[:total].get(out=self.h_outi[:total])
        pos = 0
        for j in range(n):
            k = int(npx[j])
            if k:
                self._values[f0 + j, :k] = self.h_outv[pos : pos + k]
                self._indices[f0 + j, :k] = self.h_outi[pos : pos + k]
                pos += k
        for j in np.flatnonzero(level < 0):  # not sparse: listed on the host from the dense frame
            self._host_list(f0, int(j))
            npx[j] = self._npx_host
        npx_all[f0 : f0 + n] = npx
        self._fetch_powder(f0, n)

    def _host_list(self, f0, j):
        dense = self.d_dense[j * self.stride : j * self.stride + self.nbytes].view(self.dtype).get()
        sel = np.flatnonzero((dense > np.float64(self._call_cut)) & (self.mask > 0)).astype(
            np.uint32
        )
        k = len(sel)
        self._values[f0 + j, :k] = dense[sel]
        self._indices[f0 + j, :k] = sel
        used = self._call_cut
        if self.howmany is not None:
            thr = (
                _toppix.default_thresholds(self._call_cut)
                if self.thresholds is None
                else self.thresholds
            )
            k, t, na = _toppix.top_pixels(
                self._values[f0 + j], self._indices[f0 + j], k, self.howmany, thr
            )
            used = used if t is None else t
        self.last_cut[f0 + j] = used
        self.last_nabove[f0 + j] = na if self.howmany is not None else k
        self.last_host += 1
        self._npx_host = k

    def _fetch_powder(self, f0, n):
        pass

    def _check(self, views):
        if self._codec_pending:  # the first chunk decides, as in the CPU classes
            from .. import _codec_of_chunk

            c = _codec_of_chunk(views[0])
            if c == CODEC_ZSTD:
                if self.decoder == "builtin" or (
                    self.decoder == "auto" and _try_import_slabitz() is None
                ):
                    raise ValueError("the GPU decoder does lz4 only")
            elif c != CODEC_LZ4:
                raise ValueError("the GPU decoder does lz4 only")
            self._codec = c
            self._codec_pending = False
        bs0 = None
        any_non_default = False
        for v in views:
            try:
                tot, bs = _chunk_header(v)
            except struct.error:
                raise Exception("Error decoding chunk: -106: a chunk shorter than its header")
            if tot != self.nbytes:
                raise Exception(
                    "Error decoding chunk: -106: the chunk is for %d bytes, expected %d"
                    % (tot, self.nbytes)
                )
            if bs0 is None:
                bs0 = bs or BLOCK
            if bs not in (0, BLOCK):  # 0: the default, 8192 bytes
                if self.decoder == "builtin" or (
                    self.decoder == "auto" and _try_import_slabitz() is None
                ):
                    raise Exception(
                        "Error decoding chunk: block size %d bytes; the GPU decoder takes %d"
                        % (bs, BLOCK)
                    )
                any_non_default = True
        self._block_bytes = bs0
        self._use_slabitz = (self.decoder == "slabitz") or (
            self.decoder == "auto" and (self._codec == CODEC_ZSTD or any_non_default)
        )

    def _run(self, views, cut):
        cu.use_device(self._dev)  # another library may have made its own context current
        return self._run_from(self._host_chunks(views), cut)

    def _run_from(self, source, cut):
        nf, slab_bytes, upload = source
        G = self._group(nf, slab_bytes)
        self._ensure(nf, slab_bytes(G), G)
        npx = np.zeros(nf, np.int32)
        self.last_cut = np.empty(nf, np.float64)  # the cut each frame used (top_pixels)
        self.last_nabove = np.empty(nf, np.int64)  # pixels above last_cut, before truncation
        self._call_cut = float(cut)
        self.last_host = 0  # frames listed on the host (not sparse)
        self._prepare_outputs(nf)
        for g0 in range(0, nf, G):
            ng = upload(g0, G)
            for s0 in range(0, ng, self.batch):
                n = self._launch(s0, min(self.batch, ng - s0), cut)
                self._fetch(g0 + s0, n, npx)
        return (npx, (self._values, self._indices)) + self._extra()

    def _prepare_outputs(self, nf):
        pass

    def _extra(self):
        return ()

    def _bad_chunks(self, f0, n):
        """waits for the stream; raises if a chunk of frames f0 .. f0 + n of the call was bad"""
        _raise_bad_chunks(self.d_err[:n].get(), f0)

    def _group(self, nf, slab_bytes):
        """The frames of a group: `group`, else the most, up to max(batch, min(nf, 256)), whose
        slab (slab_bytes(G) x 1.25, on the device and pinned on the host) takes at most 1/16 of
        the device memory and of the host memory; at least 1."""
        if self.group is not None:
            return self.group
        hi = max(self.batch, min(nf, 256))
        room = self._room
        if slab_bytes(hi) * 1.25 <= room:
            return hi
        lo = 1  # taken even if it does not fit: one frame per group is the least there is
        while hi - lo > 1:  # the largest G that fits, by bisection
            mid = (lo + hi) // 2
            if slab_bytes(mid) * 1.25 <= room:
                lo = mid
            else:
                hi = mid
        return lo

    # -- where the chunks come from: (frames, staging bytes for a group of G, upload(g0, G))
    def _host_chunks(self, views):
        if len(views) == 0:
            raise Exception("Error decoding batch: -105: no chunks were given")
        self._check(views)
        nf = len(views)

        def slab_bytes(G):
            return max(sum(len(v) for v in views[i : i + G]) for i in range(0, nf, G))

        return nf, slab_bytes, lambda g0, G: self._upload(views[g0 : g0 + G])

    def _device_chunks(self, buf, offsets, lengths):
        if self.unblock == "cpu" and not self._use_slabitz:
            raise ValueError("chunks in GPU memory need unblock='gpu'")
        slab = cu.device_bytes(buf, self._dev)
        cu.wait_default(self.stream)  # work on the default stream (torch's) may still write buf
        offs = np.asarray(offsets, np.int64).ravel()
        lens = np.asarray(lengths, np.int64).ravel()
        if len(offs) == 0:
            raise Exception("Error decoding batch: -105: no chunks were given")
        if len(offs) != len(lens) or (offs < 0).any() or (lens < 12).any() or (
            offs + lens > slab.size
        ).any():
            raise Exception(
                "Error decoding batch: -108: a chunk offset or size lies outside the buffer"
            )
        if self._use_slabitz:
            if self._codec is None or self._block_bytes is None:
                o0 = int(offs[0])
                n0 = min(int(lens[0]), 20)
                hdr = slab[o0 : o0 + n0].get()
                _, bs0 = _chunk_header(hdr[:12])
                self._block_bytes = bs0 or BLOCK
                if self._codec is None:
                    if n0 >= 20 and hdr[16:20].tobytes() == b"\x28\xb5\x2f\xfd":
                        self._codec = CODEC_ZSTD
                    else:
                        self._codec = CODEC_LZ4
            end = int((offs + lens).max())
            if self._codec == CODEC_ZSTD and end + SLACK > slab.size:
                padded = cu.empty(end + SLACK, np.uint8)
                self.stream.use()
                for o in range(0, end, 1 << 30):  # CUDA's 2D copies take rows below 2 GiB
                    n = min(1 << 30, end - o)
                    cu.copy_rows(padded[o : o + n], n, slab[o : o + n], n, n, 1)
                slab = padded
            return (
                len(offs),
                lambda G: 0,
                lambda g0, G: self._prepare_slabitz(slab, offs[g0 : g0 + G], lens[g0 : g0 + G]),
            )
        return (len(offs), lambda G: 0,
                lambda g0, G: self._unblock(slab, offs[g0 : g0 + G], lens[g0 : g0 + G]))

    def _groups(self, source):
        """(first frame, frames) of each group uploaded and unblocked, for decompress / integrate"""
        nf, slab_bytes, upload = source
        G = self._group(nf, slab_bytes)
        self._ensure(nf, slab_bytes(G), G, False)
        for g0 in range(0, nf, G):
            yield g0, upload(g0, G)

    def decompress(self, chunks, out=None):
        """Decode chunks (one frame each) into dense frames that stay on the GPU: (nframes, ni, nj)
        of the pixel dtype, complete when returned.  Every pixel as stored (no cut, no mask).

        out: the caller's GPU array to write and return (cupy, torch, numba, ours: any
        __cuda_array_interface__), on this object's GPU, C-contiguous, writeable, of the pixel
        dtype and at least nframes x ni x nj pixels; nothing is allocated for the result.  It is
        written as soon as the call starts: work queued on it must be finished, except on the
        legacy default stream (torch's and cupy's default), which is waited for, and on a version
        3 interface's stream (cupy's), which is waited for too.  Work on a torch.cuda.Stream:
        synchronize it first.

        Without out, a new array: a cupy array with the cupy backend; with the driver backend
        (bslz4_to_sparse.cuda.backend) an array that cupy, numba, pycuda and torch take through
        __cuda_array_interface__, and torch, jax, tensorflow and cupy through DLPack, without a
        copy.  Its memory goes back to a pool (cupy's, or the driver backend's) when the last
        reference to it, a view taken by another library included, is dropped: work queued on
        another stream that reads it must be finished by then.  With the driver backend, work
        queued on the legacy default stream (torch's and cupy's default) is waited for, and the
        array's record_stream(stream), as torch's Tensor.record_stream, names any other stream
        to wait for; torch.from_dlpack and cupy.from_dlpack record their current stream
        themselves (through __dlpack__)."""
        cu.use_device(self._dev)
        return self._decompress_from(
            self._host_chunks([_bytes(c) for c in chunks]), out
        )

    def decompress_from_device(self, buf, offsets, lengths, out=None):
        """As decompress, for chunks already in GPU memory (read there by GPUDirect Storage, say):
        chunk i is the lengths[i] bytes at byte offsets[i] of buf, any C-contiguous array of this
        object's GPU with __cuda_array_interface__ (cupy, torch, numba, jax, kvikio, ours); its
        stream (version 3) and the legacy default stream are waited for.  The chunks are read in
        place, never copied to the host: their headers are checked on the GPU."""
        cu.use_device(self._dev)
        return self._decompress_from(self._device_chunks(buf, offsets, lengths), out)

    def _result(self, out, shape, dtype):
        """(the array to return, a flat array of dtype viewing it for the kernels, its address):
        the caller's out, checked, else a new device array"""
        if out is None:
            self.stream.use()  # taken on the stream the kernels write it on
            out = cu.empty(shape, dtype)
        else:
            cai = getattr(out, "__cuda_array_interface__", None)
            if cai is None:
                raise TypeError("out must be a GPU array with __cuda_array_interface__")
            if np.dtype(cai["typestr"]) != dtype:
                raise ValueError("out has dtype %s, the results are %s" % (cai["typestr"], dtype))
            if cai["data"][1]:
                raise ValueError("out is read-only")
            cu.wait_default(self.stream)  # work on the default stream (torch's) may still use out
        flat = cu.device_bytes(out, self._dev, "out")  # waits for out's stream (version 3)
        need = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if flat.size < need:
            raise ValueError("out holds %d bytes, the results %d" % (flat.size, need))
        return out, flat[:need].view(dtype), int(out.__cuda_array_interface__["data"][0])

    def _decompress_from(self, source, out):
        out, dst, ptr = self._result(
            out, (source[0], self.npix // self.nfast, self.nfast), self.dtype
        )
        for g0, ng in self._groups(source):
            if self.nbytes % 16 == 0 and ptr % 16 == 0:  # straight into place (16-byte stores)
                self._decompress(0, ng, dst[g0 * self.npix :], self.nbytes)
            else:  # through the padded frames of a batch
                for s0 in range(0, ng, self.batch):
                    n = min(self.batch, ng - s0)
                    self._decompress(s0, n, self.d_dense, self.stride)
                    cu.copy_rows(dst[(g0 + s0) * self.npix :], self.nbytes, self.d_dense,
                                 self.stride, self.nbytes, n)
            self._bad_chunks(g0, ng)
        return out

    def multi(self, chunks, cut):
        """Decode a batch of chunks (one frame each): npixels[nframes], (values, indices) of shape
        (nframes, ni*nj)."""
        return self._run([_bytes(c) for c in chunks], cut)

    def from_buffer(self, base, offsets, lengths, cut):
        """As multi, for the chunks at byte offsets[i] (lengths[i]) inside the one buffer base."""
        b = _bytes(base)
        views = []
        for o, l in zip(offsets, lengths):
            o, l = int(o), int(l)
            if o < 0 or l < 12 or o + l > len(b):
                raise Exception(
                    "Error decoding batch: -108: a chunk offset or size lies outside the buffer"
                )
            views.append(b[o : o + l])
        return self._run(views, cut)

    def from_device(self, buf, offsets, lengths, cut):
        """As from_buffer, for chunks already in GPU memory: the buffer and its chunks as in
        decompress_from_device; the results come back to the host, as from multi."""
        cu.use_device(self._dev)
        return self._run_from(self._device_chunks(buf, offsets, lengths), cut)

    def __call__(self, buffer, cut):
        """Decode one chunk: npixels, (values, indices), and for an object with a matrix
        (chunk2sparseCSC) also the powder.  values and indices are full-frame-size views of this
        object's buffers, overwritten by the next call."""
        r = self.multi([buffer], cut)
        npx, (values, indices) = r[0], r[1]
        return (int(npx[0]), (values[0], indices[0])) + tuple(x[0] for x in r[2:])

    def coo(self, buffer, cut):
        """Decode one chunk to (npixels, row, col, values) as arrays of their own (safe to keep),
        and for an object with a matrix also the powder."""
        r = self.__call__(buffer, cut)
        npixels, (values, indices) = r[0], r[1]
        row, col = np.divmod(indices[:npixels].astype(np.int64), self.nfast)
        return (
            npixels,
            row.astype(np.uint16),
            col.astype(np.uint16),
            values[:npixels].copy(),
        ) + tuple(x.copy() for x in r[2:])


class chunk2sparseCSC(chunk2sparse):
    """As chunk2sparse, and every frame also goes through the sparse matrix product powder = csc @
    frame (mask folded into the matrix: masked pixels contribute nothing).

    csc: a scipy csc / pyFAI CSC engine, used as it is (float32 weights; acc 'f64' sums by default,
    or 'f32'), or the result of bslz4_to_sparse.fixed_point_matrix: the powder is then the int64
    sums of its integer weights (acc 'i64'), not converted to float: float powder = powder /
    powder_scale.  They are the CPU class's integers for the same matrix.  The matrix is not
    changed here."""

    def __init__(
        self,
        mask,
        csc,
        dtype=np.uint16,
        codec=None,
        pipeline=None,
        batch=None,
        acc=None,
        howmany=None,
        thresholds=None,
        group=None,
        unblock="gpu",
        device=None,
        decoder=None,
    ):
        import scipy.sparse as ss

        fixed = csc if isinstance(csc, _matrix.FixedPointMatrix) else None
        acc_given = acc is not None
        if fixed is not None:
            if acc not in (None, "i64"):
                raise ValueError("a fixed_point_matrix is summed with acc='i64'")
            acc = "i64"
        else:
            acc = acc or "f64"
            if acc == "i64":
                raise ValueError("acc='i64' needs a matrix from fixed_point_matrix")
        if acc not in ACC:
            raise ValueError("acc must be one of %s" % list(ACC))
        self.acc = acc
        super(chunk2sparseCSC, self).__init__(
            mask, dtype, codec, pipeline, batch, howmany, thresholds, group, unblock, device,
            decoder=decoder,
        )
        if self.kind == 2 and acc == "i64":
            raise ValueError("acc='i64' needs integer pixels")
        if fixed is not None:
            fixed.check(self.dtype, self.npix)
            nm = fixed.nm
        else:
            nm = _matrix._fold_mask(_matrix.normalise_matrix(csc, npix=self.npix), self.mask)
        self.nbins = nm.nbins
        # a permutation (FAZIT) with no acc asked for: its output is the pixels themselves, in the
        # pixel dtype, as the CPU class's automatic dot (csc-permute)
        self.permute = fixed is None and not acc_given and _matrix.analyse(nm)["permute"]
        self.out_dtype = self.dtype if self.permute else np.dtype(_fixed_np(acc))
        if self.permute:
            n = np.diff(nm.indptr)
            src = np.full(self.nbins, -1, np.int32)
            src[nm.indices[nm.indptr[:-1][n == 1]]] = np.flatnonzero(n == 1)
            (self.d_src,) = _shared(self._dev, "permute", [src])
            self.k_perm = self.mod.get_function("permute_gather<%s>" % _ctype(self.dtype))
            self.scale, self.acc = None, None  # no accumulator: the pixels are copied
            self.csr_info = dict(nnz=int(nm.indices.size), nbins=int(self.nbins), kernel="permute_gather")
            return
        M = ss.csc_matrix(
            (
                nm.data if fixed is None else fixed.data,
                nm.indices.astype(np.int64),
                nm.indptr.astype(np.int64),
            ),
            shape=nm.shape,
        )
        M.sort_indices()
        self.scale = None if fixed is None else fixed.scale
        data = M.data
        # the GPU wants rows = bins (CSR): one thread block per bin reads its entries, no atomics
        R = ss.csc_matrix((data, M.indices, M.indptr), shape=M.shape).tocsr()
        R.sort_indices()
        if R.nnz >= 2**31 or self.npix >= 2**31:
            raise ValueError("matrix too large for 32-bit CSR indices")
        self.d_coef, self.d_idx, self.d_ptr = _shared(
            self._dev,
            "csr-" + acc,
            [  # one copy per process and device
                R.data.astype(np.uint32 if acc == "i64" else np.float32),
                R.indices.astype(np.int32),
                R.indptr.astype(np.int32),
            ],
        )
        mean = R.nnz / max(self.nbins, 1)  # threads per bin: about 16 entries each, 32 .. 256
        self.wg = int(min(256, max(32, 2 ** int(np.ceil(np.log2(max(mean / 16, 1)))))))
        self.k_csr = {
            F: self.mod.get_function(_csr_name(self.dtype, acc, F))
            for F in sorted({1, FRAMES_PER_READ})
        }
        self.csr_info = dict(nnz=int(R.nnz), nbins=int(self.nbins), threads_per_bin=self.wg)
        self.gx = min(self.nbins, cu.max_grid_x(self._dev))  # csr1d loops over bins beyond it

    @property
    def powder_scale(self):
        """The integer (2**b) an integer powder is divided by to get float; None for float
        accumulators and for a permutation (its powder is the pixels)."""
        return self.scale

    def _acc(self):
        return self.acc

    def _on_resize(self, n):
        shape, dt = (n, max(self.nbins, 1)), self.out_dtype
        self.d_powder = cu.zeros(shape, dt)
        self.h_powder = np.frombuffer(
            cu.pinned(shape[0] * shape[1] * dt.itemsize), dt, shape[0] * shape[1]
        ).reshape(shape)

    def integrate(self, chunks, out=None):
        """The powder of each frame, kept on the GPU: (nframes, nbins), complete when returned:
        float64 (acc 'f64'), float32 ('f32'), or the int64 sums of a fixed_point_matrix (divide by
        powder_scale); for a permutation matrix (FAZIT) with no acc given, the pixels in bin order in
        the pixel dtype.  The same sums as the powder of multi, without a cut or lists of pixels:
        decompress, then the matrix product.  out, and the arrays returned without it, as for
        decompress (out of the dtype above, at least nframes x nbins).  jax without x64 takes
        int64 as int32, wrapping sums above 2**31 silently, and float64 as a rounded float32
        copy."""
        cu.use_device(self._dev)
        return self._integrate_from(
            self._host_chunks([_bytes(c) for c in chunks]), out
        )

    def integrate_from_device(self, buf, offsets, lengths, out=None):
        """As integrate, for chunks already in GPU memory: see decompress_from_device."""
        cu.use_device(self._dev)
        return self._integrate_from(self._device_chunks(buf, offsets, lengths), out)

    def _integrate_from(self, source, out):
        out, dst, _ = self._result(out, (source[0], self.nbins), self.out_dtype)
        for g0, ng in self._groups(source):
            for s0 in range(0, ng, self.batch):
                n = min(self.batch, ng - s0)
                self._decompress(s0, n, self.d_dense, self.stride)
                self._dot(n, dst[(g0 + s0) * self.nbins :])
            self._bad_chunks(g0, ng)
        return out

    def _dot(self, n, out=None):
        if self.nbins == 0:
            return
        if self.permute:
            nb = (self.nbins + 255) // 256
            self.k_perm(
                (min(nb, cu.max_grid_x(self._dev)), n),
                (256,),
                (
                    self.d_dense,
                    np.uint64(self.stride_el),
                    np.int32(n),
                    self.d_src,
                    np.int32(self.nbins),
                    self.d_powder if out is None else out,
                ),
            )
            return
        F = FRAMES_PER_READ if n >= FRAMES_PER_READ else 1
        self.k_csr[F](
            (self.gx, (n + F - 1) // F),
            (self.wg,),
            (
                self.d_dense,
                np.uint64(self.stride_el),
                np.int32(n),
                self.d_coef,
                self.d_idx,
                self.d_ptr,
                np.int32(self.nbins),
                self.d_powder if out is None else out,
            ),
        )

    def _prepare_outputs(self, nf):
        if getattr(self, "_powder_buf", None) is None or self._powder_buf.shape[0] < nf:
            self._powder_buf = np.empty(
                (nf, self.nbins),
                self.out_dtype if self.permute else (np.int64 if self.acc == "i64" else np.float64),
            )
        self._powder_out = self._powder_buf[:nf]

    def _fetch_powder(self, f0, n):
        h = self.h_powder[:n]
        self.d_powder[:n].get(out=h)  # into pinned memory: no allocation per batch
        self._powder_out[f0 : f0 + n] = h[:, : self.nbins]

    def _extra(self):
        return (self._powder_out,)
