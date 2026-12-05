#ifndef BSLZ4_PIPELINE_H
#define BSLZ4_PIPELINE_H
/*
 * The pipeline: one uint16 value per step, chosen per object (never global).
 *
 *   pipeline[BSLZ4_STEP_DECODE]       compressed block -> bit-planes
 *   pipeline[BSLZ4_STEP_MASK]         how the pixel mask is applied
 *   pipeline[BSLZ4_STEP_UNTRANSPOSE]  bit-planes -> pixel block (or, for the
 *                                     low-planes values, straight to the
 *                                     pixel list for u16 blocks < 256)
 *   pipeline[BSLZ4_STEP_COLLECT]      pixel block -> list of (index, value)
 *   pipeline[BSLZ4_STEP_ROUTE]        matrix objects: per block, dot over
 *                                     the block (dense) or the list (sparse)
 *   pipeline[BSLZ4_STEP_DOT]          matrix objects: the matrix layout
 *
 * Within each step 0 means "auto" (src/_pipeline.py resolves it before C
 * sees the array; C rejects a 0) and the values are numbered best first, by
 * measurement.  A value that needs an instruction
 * set is its own value (collect avx512cs, untranspose lowplanes-vbmi, ...)
 * and is rejected where the CPU or build lacks it -- never a silent
 * fallback.  The names and the checks are mirrored in src/_pipeline.py.
 * route and dot are 0 (unused) for a plain sparsify.
 */

#include <stddef.h>
#include <stdint.h>

#include "common.h"

enum {
    BSLZ4_STEP_DECODE = 0,
    BSLZ4_STEP_MASK = 1,
    BSLZ4_STEP_UNTRANSPOSE = 2,
    BSLZ4_STEP_COLLECT = 3,
    BSLZ4_STEP_ROUTE = 4,
    BSLZ4_STEP_DOT = 5,
    BSLZ4_NSTEPS = 6
};

/* decode: the codec is a property of the data (lz4 or zstd); for lz4 the
 * decoder is a choice */
enum {
    BSLZ4_DECODE_LZ4_BAND = 1,  /* zero-aware decoder below 8x and above 24x, stock in between */
    BSLZ4_DECODE_LZ4_ZERO = 2,  /* zero-aware decoder (src/steps/lz4zero.h) for every block */
    BSLZ4_DECODE_LZ4_STOCK = 3, /* LZ4_decompress_safe */
    BSLZ4_DECODE_ZSTD = 4,
    BSLZ4_DECODE_PIXELS =
        5, /* no decode: the "chunks" are uncompressed pixel frames (the back half only) */
    BSLZ4_DECODE_N = 6
};

enum {
    BSLZ4_MASK_PIXEL = 1,         /* tested per pixel when collecting */
    BSLZ4_MASK_PLANES = 2,        /* ANDed into the bit-planes after decode */
    BSLZ4_MASK_NONE = 3,          /* every pixel valid: no mask tests */
    BSLZ4_MASK_N = 4
};

/* untranspose: the low-planes values handle u8 blocks, and u16 blocks whose
 * high byte-planes are zero (every value < 256), with half the bit transpose,
 * fused with the collect where the block itself is not needed; other blocks
 * take neoshuf */
enum {
    BSLZ4_UNTRANSPOSE_LOWPLANES_VBMI = 1,   /* AVX-512 VBMI/VBMI2 + GFNI */
    BSLZ4_UNTRANSPOSE_LOWPLANES_AVX2 = 2,
    BSLZ4_UNTRANSPOSE_LOWPLANES_VSX = 3,    /* POWER8+ */
    BSLZ4_UNTRANSPOSE_LOWPLANES_C = 4,      /* portable C over neoshuf */
    BSLZ4_UNTRANSPOSE_NEOSHUF = 5,          /* neoshuf (dispatches itself); "kcb" is an alias */
    BSLZ4_UNTRANSPOSE_NEON = 6,             /* neoshuf's NEON tier */
    BSLZ4_UNTRANSPOSE_SCALAR = 7,           /* neoshuf's portable C tier */
    BSLZ4_UNTRANSPOSE_LOWPLANES_AVX512BW = 8,   /* AVX-512 F/BW only (no VBMI, GFNI) */
    BSLZ4_UNTRANSPOSE_N = 9
};
/* the low-planes values (values 1-4 and 8: appended, so the numbers of the others are kept) */
#define BSLZ4_IS_LOWPLANES(u) (((u) >= BSLZ4_UNTRANSPOSE_LOWPLANES_VBMI && (u) <= BSLZ4_UNTRANSPOSE_LOWPLANES_C) || \
                               (u) == BSLZ4_UNTRANSPOSE_LOWPLANES_AVX512BW)

/* collect: the SIMD values take u8/u16/u32, i8/i16/i32 (a signed compare) and f32 (a float compare) */

/* negatives="list" (signed integer pixels): OR'ed into the pipeline's collect value by Python and
 * into bslz4_work.collect by the driver -- the pixel list also holds every negative pixel (for
 * markers such as a Pilatus's -1/-2 that change per frame; the caller corrects the powder and
 * its normalisation from the list).  Not a step value: bslz4_resolve takes it off. */
#define BSLZ4_COLLECT_NEGATIVES 0x100
enum {
    BSLZ4_COLLECT_AVX512CS = 1,
    BSLZ4_COLLECT_AVX2CS = 2,
    BSLZ4_COLLECT_VSX = 3,
    BSLZ4_COLLECT_NEON = 4,
    BSLZ4_COLLECT_SSE2 = 5,
    BSLZ4_COLLECT_SCALAR = 6,
    BSLZ4_COLLECT_AVX512F = 7,    /* AVX-512 F/BW only (no VBMI2) */
    BSLZ4_COLLECT_N = 8
};

enum {
    BSLZ4_ROUTE_RATIO_RULE = 1,   /* sparse for blocks compressed more than BSLZ4_ROUTE_RATIO */
    BSLZ4_ROUTE_DENSE = 2,
    BSLZ4_ROUTE_SPARSE = 3,
    BSLZ4_ROUTE_BPP_RULE = 4,     /* sparse for blocks compressed below BSLZ4_ROUTE_BPP bits per pixel */
    BSLZ4_ROUTE_N = 5
};
#define BSLZ4_ROUTE_RATIO 8
#define BSLZ4_ROUTE_BPP 2
/* the bpp rule: compressed bits per pixel = 8 * nbytes * NB / blocksize */
#define BSLZ4_ROUTE_BPP_SPARSE(nbytes, NB, blocksize) \
    (8 * (size_t) (nbytes) * (NB) < BSLZ4_ROUTE_BPP * (size_t) (blocksize))

/* dot: each value names a layout of the matrix arrays (src/_matrix.py) */
enum {
    BSLZ4_DOT_CSC = 1,
    BSLZ4_DOT_PADDED = 2,
    BSLZ4_DOT_PADDED_AVX2 = 3,
    BSLZ4_DOT_CSC_RUN = 4,
    BSLZ4_DOT_CSC_NOSPLIT = 5,
    BSLZ4_DOT_BSBCSR = 6,
    BSLZ4_DOT_BSBCSR_NOSPLIT = 7,
    BSLZ4_DOT_CSC_PERMUTE = 8,
    BSLZ4_DOT_CSC_INT = 9,
    BSLZ4_DOT_CSC_RUN_INT = 10,
    BSLZ4_DOT_CSC_RUN_INT16 = 11,
    BSLZ4_DOT_CSC_NOSPLIT_INT = 12,
    BSLZ4_DOT_N = 13
};

/* the C entry each dot is reached through */
enum { BSLZ4_LAYOUT_CSC = 0, BSLZ4_LAYOUT_PADDED = 1, BSLZ4_LAYOUT_BSBCSR = 2 };

/* counters: one slot per value of each step (test instrumentation) */
#define BSLZ4_VALUE_SLOTS 16

typedef struct {
    const void *data;
    const uint32_t *indices;
    const uint32_t *indptr;
} bslz4_mat_csc;

typedef struct {
    const int32_t *base;
    const float *weights;             /* nrows x width, row-major, zero padded */
    const int32_t *pixels;            /* listed only, else NULL */
    const int32_t *rowmap;            /* listed only, else NULL */
    const int32_t *row_ptr;           /* nblocks+1 */
    size_t row_ptr_n;                 /* entries in row_ptr (checked >= nblocks+1) */
    int width;
    int listed;
    size_t block_elems;
} bslz4_mat_padded;

typedef struct {
    const uint32_t *blk_ptr;          /* nblocks+1 -> into bins/bin_ptr */
    size_t blk_ptr_n;                 /* entries in blk_ptr (checked >= nblocks+1) */
    const uint32_t *bins;             /* active bin id per (block) entry */
    const uint32_t *bin_ptr;          /* nactive+1 -> into idx/data */
    const uint16_t *idx;              /* in-block pixel index (uint16: block_elems <= 65536) */
    const float *data;                /* weights, as in the (mask-folded) CSC */
    bslz4_mat_csc csc;                /* for the sparse route */
    size_t block_elems;
} bslz4_mat_bsbcsr;

/* The resolved pipeline of one call: the step values (all non-zero but route
 * and dot of a plain sparsify) and the pixel type. */
typedef struct bslz4_pipe {
    uint16_t step[BSLZ4_NSTEPS];
    int dtype;                   /* pixel dtype index 0..9: u8 u16 u32 u64 i8 i16 i32 i64 f32 f64 */
    size_t elem_size;            /* sizeof(pixel dtype) */
    int list_negatives;          /* BSLZ4_COLLECT_NEGATIVES given (signed integer pixels only) */
} bslz4_pipe;

/* top_pixels inside the block loop (ImageD11's rules, see src/_toppix.py).  Each frame starts at
 * the call's cut (level -1); whenever its list reaches the limit (more than howmany at the cut,
 * howmany or more at a threshold) the frame moves to the next threshold and its list is filtered in
 * place, so a list never grows past howmany + one block.  The answer equals "all pixels above the
 * cut, then top_pixels", because a prefix that is over the limit stays over it.  thr[k] is the
 * effective threshold of level k, max(cut, floor(t_k)), non-decreasing.  After the call level[f] is
 * the level the frame ended at, nabove[f] its pixel count at that level before truncation to
 * howmany. */
typedef struct bslz4_top {
    int howmany;
    int nthr;
    const int64_t *thr;
    int32_t *level;
    int32_t *nabove;
} bslz4_top;

/* One block (or the tail) handed to the dtype-generic collect / dot kernels
 * (src/steps/kernels.cpp). */
typedef struct bslz4_work {
    int    dtype;                    /* pixel dtype index 0..9 */
    int    route;                    /* 0 = dense (dot over the block), 1 = sparse (over the list) */
    int    collect;                  /* BSLZ4_COLLECT_* */
    int    dot;                      /* BSLZ4_DOT_* */
    int    no_mask;                  /* skip all mask tests */
    size_t n;                        /* pixels in this block/tail */
    size_t i0;                       /* global pixel offset of block start */
    int64_t threshold;               /* the cut, integer pixel types (u64: the bit pattern) */
    double  cutf;                    /* the cut, f32/f64 pixels */
    const void   *BSLZ4_RESTRICT block;    /* decoded + untransposed block */
    const uint8_t *BSLZ4_RESTRICT mask;
    void          *BSLZ4_RESTRICT out_vals;/* sparse output values */
    uint32_t      *BSLZ4_RESTRICT out_adr;
    const void    *BSLZ4_RESTRICT mat;     /* layout descriptor, per dot */
    void          *BSLZ4_RESTRICT powder;  /* double*, int64_t* or the pixel type, per dot */
    int           nout;
    uint32_t      *BSLZ4_RESTRICT tidx;    /* sparse-route list scratch */
    void          *BSLZ4_RESTRICT tval;
    /* 1: the driver already listed this block's non-zero (unmasked) pixels
     * in tval/tidx (pre_nz entries) and `block` is not filled; only set for
     * the sparse route, which then reads just the list. */
    int           precompacted;
    int           pre_nz;
} bslz4_work;

#ifdef __cplusplus
extern "C" {
#endif

/* ---- registry (src/pipeline/registry.c) ---- */

/* 1 available, 0 known but this CPU/build lacks what it needs, -1 unknown
 * (0 included: auto is resolved in Python) */
int bslz4_step_available(int step, int value);

/* Check a pipeline for the dtype and entry point (layout; -1 for the plain
 * sparsify, which needs route and dot 0) and fill p.  Returns 0 or
 * BSLZ4_ERR_BAD_PIPELINE / BSLZ4_ERR_UNAVAILABLE / BSLZ4_ERR_DTYPE /
 * BSLZ4_ERR_BAD_LAYOUT. */
int bslz4_resolve(int dtype, const uint16_t *pipeline, int layout, bslz4_pipe *BSLZ4_RESTRICT p);

/* dot introspection: layout (BSLZ4_LAYOUT_*, -1 unknown); the powder element
 * size in bytes (8: double or int64; 0: the pixel dtype's size, for
 * csc-permute) */
int bslz4_dot_layout(int dot);
int bslz4_dot_out_size(int dot);

/* test instrumentation: blocks run per (step, value) */
void bslz4_reset_counters(void); /* zero them and start counting */
void bslz4_set_counters(int on); /* 0: stop counting (the default), 1: count */
int  bslz4_read_counters(uint64_t *BSLZ4_RESTRICT out, int n);   /* flattened [step][value] */

/* ---- dtype-generic kernels (src/steps/kernels.cpp) ---- */
int bslz4_sparse_dispatch(const bslz4_work *BSLZ4_RESTRICT w);
int bslz4_sparse_dot_dispatch(const bslz4_work *BSLZ4_RESTRICT w);

/* keep the entries of (vals, adr)[0..n) with value > thr (the collect's own comparison), in order;
 * returns the new n */
int bslz4_filter_gt_dispatch(int dtype, void *vals, uint32_t *adr, int n, int64_t thr);

/* ---- the frame/block loop (src/pipeline/driver.c) ---- */

/* dot step 0 (see bslz4_pipe): plain sparsify (mat, powder, nout unused); otherwise mat is the
 * layout descriptor for p->step[BSLZ4_STEP_DOT] */
int bslz4_driver_run(const int64_t *BSLZ4_RESTRICT compressed_ptrs,
                     const int32_t *BSLZ4_RESTRICT compressed_lengths, int nframes,
                     const uint8_t *BSLZ4_RESTRICT mask, int NIJ, void *BSLZ4_RESTRICT outpx,
                     uint32_t *BSLZ4_RESTRICT output_adr, int32_t *BSLZ4_RESTRICT npx_out,
                     const void *cut, size_t ncut, void *BSLZ4_RESTRICT powder, int nout,
                     const void *BSLZ4_RESTRICT mat, uint8_t *BSLZ4_RESTRICT workspace,
                     size_t workspace_len, int64_t *BSLZ4_RESTRICT cursors,
                     const bslz4_pipe *BSLZ4_RESTRICT p,
                     const bslz4_top *BSLZ4_RESTRICT top); /* NULL: every pixel above the cut */

/* The front half alone: decode the chunks (lz4 or zstd, `decode` = BSLZ4_DECODE_LZ4_STOCK or
 * BSLZ4_DECODE_ZSTD) into out, frame f at out + f * (the chunks' decoded size), and with unshuffle
 * != 0 also undo the bit shuffle (`untranspose` is the step value for it), giving the pixel bytes;
 * unshuffle == 0 leaves each block as the HDF5 filter's decompressor yields it, before the
 * unshuffle.  elem_size is the pixel size in bytes. */
int bslz4_driver_decompress(const int64_t *BSLZ4_RESTRICT compressed_ptrs,
                            const int32_t *BSLZ4_RESTRICT compressed_lengths, int nframes,
                            uint8_t *BSLZ4_RESTRICT out, size_t out_len,
                            uint8_t *BSLZ4_RESTRICT workspace, size_t workspace_len, int elem_size,
                            int decode, int untranspose, int unshuffle);

/* Where each compressed block of each chunk starts (the offset of its 4-byte size word), without
 * decoding: starts is nframes x nblocks (nblocks written to *nblocks_out), status[f] 0 or
 * BSLZ4_ERR_CORRUPT_CHUNK per chunk.  elem_size: the pixel size in bytes (it decides the tail). */
int bslz4_driver_block_starts(const int64_t *BSLZ4_RESTRICT compressed_ptrs,
                              const int32_t *BSLZ4_RESTRICT compressed_lengths, int nframes,
                              int elem_size, uint32_t *BSLZ4_RESTRICT starts, size_t nstarts,
                              int32_t *BSLZ4_RESTRICT status, int64_t *BSLZ4_RESTRICT nblocks_out);

#ifdef __cplusplus
}
#endif

/* A tiny inlined store (no call, no bounds check: callers pass a valid
 * (step, value)); the array lives in registry.c.  Deliberately a plain,
 * unsynchronised increment (an atomic one is a locked RMW per block): the
 * counters are test instrumentation and only exact while one decode runs at
 * a time; concurrent decodes may lose counts, never corrupt the output.
 *
 * They count only between bslz4_reset_counters() (or set_counters(1)) and
 * bslz4_set_counters(0), and are off in a fresh process.  While off the flag is read-only, so
 * decoding threads share no written cache line: with the counters always on, every block of every
 * thread wrote the same few lines and 32 threads ran much slower than 32 processes
 * (with the counters off, threads and processes were equal). */
extern uint64_t bslz4_counters[BSLZ4_NSTEPS][BSLZ4_VALUE_SLOTS];
extern int bslz4_counters_on;
static inline void bslz4_counters_bump(int step, int value) {
    if (BSLZ4_UNLIKELY(bslz4_counters_on)) bslz4_counters[(unsigned) step][(unsigned) value]++;
}

#endif /* BSLZ4_PIPELINE_H */
