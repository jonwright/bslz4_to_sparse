#ifndef BSLZ4_STEP_UNTRANSPOSE_H
#define BSLZ4_STEP_UNTRANSPOSE_H
/*
 * Step "untranspose": bit-planes -> pixel block, with neoshuf (the low-planes values, for u8
 * blocks and u16 blocks < 256, are lowplanes.h).
 *
 * Each backend exposes a function of the uniform signature
 *   int64_t (*)(void *BSLZ4_RESTRICT out, const void *BSLZ4_RESTRICT in, void *BSLZ4_RESTRICT scratch, size_t size, size_t elem_size)
 * where "size" is a number of elements (a multiple of 8) and "elem_size"
 * is the byte width of one element.  "scratch" must point at size*elem_size
 * writable bytes; it is a slice of the caller-owned workspace buffer.
 *
 * The value "neoshuf" ("kcb" is an alias, for the library it used before) calls neoshuf, which
 * does its own CPU dispatch (SSE2/AVX2/AVX-512 on x86, NEON on AArch64, VSX on POWER).  The
 * values "neon" and "scalar" call one of neoshuf's tiers directly.
 *
 * The values (the low-planes ones: src/steps/lowplanes.h, lowplanes_avx2.hpp).
 * Each low-planes value handles u8 blocks (eight bit-planes are all there is)
 * and u16 blocks whose high byte-planes are all zero (every value < 256),
 * with half the bit transpose and no byte transpose; any other block, or a
 * block size the kernel does not take, is untransposed with neoshuf.  They write
 * the pixel list directly, fused with the collect (the block is never
 * written), on the sparse route and in plain sparsify; the dense dot route
 * needs the pixel block, which only the VBMI and AVX2 values build from the
 * low planes of a u16 block (VSX, C, and every u8 block: neoshuf).
 *
 *   BSLZ4_UNTRANSPOSE_LOWPLANES_VBMI  needs AVX-512 F/BW/VL/VBMI/VBMI2, GFNI
 *                      and popcnt.  Bit transpose by gf2p8affineqb, 64 pixels
 *                      at a time, stored straight into u16 for the dense
 *                      route; the fused collect transposes only the 64-pixel
 *                      groups holding data in well-compressed blocks.
 *   BSLZ4_UNTRANSPOSE_LOWPLANES_AVX512BW  needs AVX-512 F/BW and popcnt only
 *                      (Skylake-SP, Cascade Lake: no VBMI or GFNI).  Bit
 *                      transpose by mask loads and masked adds (kcb's
 *                      avx512bw kernel), 64 pixels at a time; the fused
 *                      collect skips empty groups as the VBMI value does and
 *                      compresses as dwords; the u16 dense route block too.
 *   BSLZ4_UNTRANSPOSE_LOWPLANES_AVX2  needs AVX2 and popcnt.  Fused collect:
 *                      planes ORed into a bitmap of non-empty 64-pixel
 *                      groups, only those transposed (kcb's AVX2 kernel) and
 *                      compacted; ne % 256 == 0, any block size (worked in
 *                      tiles of BSLZ4_LOWPLANES_TILE pixels).
 *                      Dense route: neoshuf's u8 transpose, widened to u16.
 *   BSLZ4_UNTRANSPOSE_LOWPLANES_VSX  needs POWER8+ (vgbbd).  Fused collect:
 *                      per 64-pixel group two vec_perm rounds and vec_gb give
 *                      the pixel bytes; all-zero groups and words are
 *                      skipped.  The dense route takes neoshuf.
 *   BSLZ4_UNTRANSPOSE_LOWPLANES_C  portable C, always available: neoshuf's u8
 *                      transpose of the low planes, then a SWAR collect of
 *                      the pixels > cut.  The dense route takes neoshuf.
 *   BSLZ4_UNTRANSPOSE_NEOSHUF  neoshuf, any dtype and block: dispatches SSE2,
 *                      AVX2, AVX-512, NEON or VSX itself; the full bit and
 *                      byte transpose into the pixel block, collect separate.
 *   BSLZ4_UNTRANSPOSE_NEON  neoshuf's NEON tier; AArch64 only, any dtype, into
 *                      the pixel block (what "neoshuf" picks there).
 *   BSLZ4_UNTRANSPOSE_SCALAR  neoshuf's portable C tier; any CPU, any dtype,
 *                      into the pixel block.
 */

#include "../pipeline/common.h"
#include "../pipeline/pipeline.h"

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include "neoshuf.h"   /* neoshuf_decode_block: one entry point, its own CPU dispatch */

/* neoshuf's per-tier entry points: defined in neoshuf.c, declared only in its
 * src/neoshuf_internal.h. */
int neoshuf_tier_count(void);
const char *neoshuf_tier_name(int tier);
int neoshuf_decode_block_tier(int tier, char *out, const char *in, char *scratch,
                              size_t size, size_t elem_size);

/* neoshuf's tier `name` ("scalar", "neon"); -1 when this build has none.  Looked up per call: a
 * few short strcmp beside a block's transpose, and only for these forced values. */
static inline int64_t bslz4_untranspose_tier(const char *name, void *BSLZ4_RESTRICT out,
                                             const void *BSLZ4_RESTRICT in, void *BSLZ4_RESTRICT scratch,
                                             size_t size, size_t elem_size) {
    int t, n = neoshuf_tier_count();
    for (t = 0; t < n; t++)
        if (strcmp(neoshuf_tier_name(t), name) == 0)
            return neoshuf_decode_block_tier(t, (char *) out, (const char *) in, (char *) scratch,
                                             size, elem_size);
    return -1;
}

#if defined(__ARM_NEON) && defined(__aarch64__)
#define BSLZ4_HAVE_BACKEND_NEON  1
#else
#define BSLZ4_HAVE_BACKEND_NEON  0
#endif

/* The value "neoshuf", and the fallback of the low-planes values: neoshuf, which
 * dispatches SSE2/AVX2/AVX-512 (GFNI, VBMI) on x86, NEON on AArch64, VSX on POWER, else portable C.
 * Its VSX beats bitshuffle's SSE2 emulated on VSX, which this took for 2- and 4-byte pixels before
 * (POWER9, one core, bench_kernels: ceo2 u32 lz4 8k 85.6 vs 56.0 fps, zstd 256k 68.1 vs 49.3). */
static inline int64_t bslz4_untranspose_neoshuf(void *BSLZ4_RESTRICT out, const void *BSLZ4_RESTRICT in, void *BSLZ4_RESTRICT scratch,
                                             size_t size, size_t elem_size) {
    return neoshuf_decode_block((char *) out, (const char *) in, (char *) scratch, size, elem_size);
}

/* The backend for an untranspose value: neoshuf also for the low-planes values
 * (their blocks >= 256, and every block of another dtype). */
static inline int64_t bslz4_untranspose_backend(int value, void *BSLZ4_RESTRICT out,
                                                const void *BSLZ4_RESTRICT in, void *BSLZ4_RESTRICT scratch,
                                                size_t size, size_t elem_size) {
    switch (value) {
#if BSLZ4_HAVE_BACKEND_NEON
    case BSLZ4_UNTRANSPOSE_NEON:   return bslz4_untranspose_tier("neon", out, in, scratch, size, elem_size);
#endif
    case BSLZ4_UNTRANSPOSE_SCALAR: return bslz4_untranspose_tier("scalar", out, in, scratch, size, elem_size);
    default:                       return bslz4_untranspose_neoshuf(out, in, scratch, size, elem_size);
    }
}

#endif /* BSLZ4_STEP_UNTRANSPOSE_H */
