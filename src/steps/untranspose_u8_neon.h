#ifndef BSLZ4_STEP_UNTRANSPOSE_U8_NEON_H
#define BSLZ4_STEP_UNTRANSPOSE_U8_NEON_H
/*
 * Bit untranspose of 1-, 2-, 4-, and 8-byte elements on AArch64 NEON: eight
 * bit-planes of ne/8 bytes (plane b = bit b, pixel 8j+i at bit i of byte j) -> ne bytes.
 *
 * kcb has no NEON code, and bitshuffle's NEON untranspose does only the byte
 * transpose in NEON for one-byte elements (bshuf_shuffle_bit_eightelem_NEON
 * calls the scalar code when elem_size is odd).  Here 16 bytes of each plane
 * (128 pixels) are loaded, the 8x8 bit transpose is done lane-wise in two
 * masked-swap rounds (vbslq_u8) and a nibble-insert round (vsliq_n_u8/vsriq_n_u8),
 * and three zip rounds (vzip1q/vzip2q) interleave the eight result vectors into
 * pixel order.  No scratch for 1-byte elements; ne must be a multiple of 8.
 * bslz4_untrans_wide_neon does 2-, 4- and 8-byte elements with it, one byte at
 * a time, then interleaves the bytes.
 */
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

#define BSLZ4_U8_NEON_SWAP(a, b, d, m)                                          \
    do {                                                                          \
        uint8x16_t na_ = vbslq_u8((m), (a), vshlq_n_u8((b), d));                  \
        uint8x16_t nb_ = vbslq_u8((m), vshrq_n_u8((a), d), (b));                  \
        (a) = na_; (b) = nb_;                                                     \
    } while (0)

#define BSLZ4_U8_NEON_SWAP4(a, b)                                                 \
    do {                                                                          \
        uint8x16_t t_ = (a);                                                      \
        (a) = vsliq_n_u8((a), (b), 4);                                            \
        (b) = vsriq_n_u8((b), t_, 4);                                             \
    } while (0)

/* Interleave 8 byte-streams (v[k] lane l = byte 8*l + k) into contiguous bytes. */
static inline void bslz4_interleave_8_neon(uint8x16_t v[8]) {
    uint8x16_t a0 = vzip1q_u8(v[0], v[1]), a1 = vzip2q_u8(v[0], v[1]);
    uint8x16_t a2 = vzip1q_u8(v[2], v[3]), a3 = vzip2q_u8(v[2], v[3]);
    uint8x16_t a4 = vzip1q_u8(v[4], v[5]), a5 = vzip2q_u8(v[4], v[5]);
    uint8x16_t a6 = vzip1q_u8(v[6], v[7]), a7 = vzip2q_u8(v[6], v[7]);
    uint32x4_t b0 = vreinterpretq_u32_u16(vzip1q_u16(vreinterpretq_u16_u8(a0), vreinterpretq_u16_u8(a2)));
    uint32x4_t b1 = vreinterpretq_u32_u16(vzip2q_u16(vreinterpretq_u16_u8(a0), vreinterpretq_u16_u8(a2)));
    uint32x4_t b2 = vreinterpretq_u32_u16(vzip1q_u16(vreinterpretq_u16_u8(a4), vreinterpretq_u16_u8(a6)));
    uint32x4_t b3 = vreinterpretq_u32_u16(vzip2q_u16(vreinterpretq_u16_u8(a4), vreinterpretq_u16_u8(a6)));
    uint32x4_t b4 = vreinterpretq_u32_u16(vzip1q_u16(vreinterpretq_u16_u8(a1), vreinterpretq_u16_u8(a3)));
    uint32x4_t b5 = vreinterpretq_u32_u16(vzip2q_u16(vreinterpretq_u16_u8(a1), vreinterpretq_u16_u8(a3)));
    uint32x4_t b6 = vreinterpretq_u32_u16(vzip1q_u16(vreinterpretq_u16_u8(a5), vreinterpretq_u16_u8(a7)));
    uint32x4_t b7 = vreinterpretq_u32_u16(vzip2q_u16(vreinterpretq_u16_u8(a5), vreinterpretq_u16_u8(a7)));
    v[0] = vreinterpretq_u8_u32(vzip1q_u32(b0, b2)); v[1] = vreinterpretq_u8_u32(vzip2q_u32(b0, b2));
    v[2] = vreinterpretq_u8_u32(vzip1q_u32(b1, b3)); v[3] = vreinterpretq_u8_u32(vzip2q_u32(b1, b3));
    v[4] = vreinterpretq_u8_u32(vzip1q_u32(b4, b6)); v[5] = vreinterpretq_u8_u32(vzip2q_u32(b4, b6));
    v[6] = vreinterpretq_u8_u32(vzip1q_u32(b5, b7)); v[7] = vreinterpretq_u8_u32(vzip2q_u32(b5, b7));
}

static inline void bslz4_untrans_u8_neon_128(uint8_t *out, const uint8_t *in, size_t n8, size_t j) {
    uint8x16_t p[8];
    for (size_t b = 0; b < 8; b++) p[b] = vld1q_u8(in + b * n8 + j);
    const uint8x16_t m1 = vdupq_n_u8(0x55), m2 = vdupq_n_u8(0x33);
    /* rows = planes, columns = pixels: transpose so row i = pixel i */
    BSLZ4_U8_NEON_SWAP(p[0], p[1], 1, m1); BSLZ4_U8_NEON_SWAP(p[2], p[3], 1, m1);
    BSLZ4_U8_NEON_SWAP(p[4], p[5], 1, m1); BSLZ4_U8_NEON_SWAP(p[6], p[7], 1, m1);
    BSLZ4_U8_NEON_SWAP(p[0], p[2], 2, m2); BSLZ4_U8_NEON_SWAP(p[1], p[3], 2, m2);
    BSLZ4_U8_NEON_SWAP(p[4], p[6], 2, m2); BSLZ4_U8_NEON_SWAP(p[5], p[7], 2, m2);
    BSLZ4_U8_NEON_SWAP4(p[0], p[4]);       BSLZ4_U8_NEON_SWAP4(p[1], p[5]);
    BSLZ4_U8_NEON_SWAP4(p[2], p[6]);       BSLZ4_U8_NEON_SWAP4(p[3], p[7]);
    /* p[i] lane l = pixel 8(j+l)+i: interleave into pixel order */
    bslz4_interleave_8_neon(p);
    uint8_t *o = out + 8 * j;
    for (size_t k = 0; k < 8; k++) vst1q_u8(o + 16 * k, p[k]);
}

/* out must not overlap in.  Returns ne. */
static inline int64_t bslz4_untrans_u8_neon(uint8_t *out, const uint8_t *in, size_t ne) {
    const size_t n8 = ne / 8;
    size_t j = 0;
    if (n8 >= 16) {
        for (; j + 16 <= n8; j += 16) bslz4_untrans_u8_neon_128(out, in, n8, j);
        /* the last part group: one overlapping step (rewrites the same bytes) */
        if (j < n8) bslz4_untrans_u8_neon_128(out, in, n8, n8 - 16);
        return (int64_t) ne;
    }
    for (; j < n8; j++)
        for (int i = 0; i < 8; i++) {
            unsigned v = 0;
            for (int b = 0; b < 8; b++) v |= (unsigned) ((in[b * n8 + j] >> i) & 1) << b;
            out[8 * j + i] = (uint8_t) v;
        }
    return (int64_t) ne;
}

/* 2-, 4- and 8-byte elements.  The bit-planes of byte b of every element are rows 8b..8b+7,
 * i.e. a 1-byte block at in + b*size: each is untransposed into scratch + b*size, then the es
 * byte arrays are interleaved (vst2q/vst4q/bslz4_interleave_8_neon).  scratch: size*es bytes,
 * apart from out and in.  size must be a multiple of 8.  Returns size*es, or -1 for another
 * elem_size. */
static inline int64_t bslz4_untrans_wide_neon(uint8_t *out, const uint8_t *in, uint8_t *scratch,
                                              size_t size, size_t es) {
    size_t k = 0;
    if (es != 2 && es != 4 && es != 8) return -1;
    for (size_t b = 0; b < es; b++) bslz4_untrans_u8_neon(scratch + b * size, in + b * size, size);
    if (es == 2) {
        const uint8_t *s0 = scratch, *s1 = scratch + size;
        for (; k + 32 <= size; k += 32) {
            uint8x16x2_t a = {{vld1q_u8(s0 + k),      vld1q_u8(s1 + k)}};
            uint8x16x2_t b = {{vld1q_u8(s0 + k + 16), vld1q_u8(s1 + k + 16)}};
            vst2q_u8(out + 2 * k, a);
            vst2q_u8(out + 2 * k + 32, b);
        }
        for (; k + 16 <= size; k += 16) {
            uint8x16x2_t v = {{vld1q_u8(s0 + k), vld1q_u8(s1 + k)}};
            vst2q_u8(out + 2 * k, v);
        }
        for (; k < size; k++) { out[2 * k] = s0[k]; out[2 * k + 1] = s1[k]; }
    } else if (es == 4) {
        const uint8_t *s0 = scratch, *s1 = scratch + size, *s2 = scratch + 2 * size, *s3 = scratch + 3 * size;
        for (; k + 16 <= size; k += 16) {
            uint8x16x4_t v = {{vld1q_u8(s0 + k), vld1q_u8(s1 + k), vld1q_u8(s2 + k), vld1q_u8(s3 + k)}};
            vst4q_u8(out + 4 * k, v);
        }
        for (; k < size; k++) {
            out[4 * k] = s0[k]; out[4 * k + 1] = s1[k]; out[4 * k + 2] = s2[k]; out[4 * k + 3] = s3[k];
        }
    } else {
        for (; k + 16 <= size; k += 16) {
            uint8x16_t v[8];
            for (size_t b = 0; b < 8; b++) v[b] = vld1q_u8(scratch + b * size + k);
            bslz4_interleave_8_neon(v);
            for (size_t b = 0; b < 8; b++) vst1q_u8(out + 8 * k + 16 * b, v[b]);
        }
        for (; k < size; k++)
            for (size_t b = 0; b < 8; b++) out[8 * k + b] = scratch[b * size + k];
    }
    return (int64_t) (size * es);
}
#undef BSLZ4_U8_NEON_SWAP
#undef BSLZ4_U8_NEON_SWAP4
#endif
#endif
