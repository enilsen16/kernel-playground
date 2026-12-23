#include <arm_neon.h>
#include <stdint.h>

#ifndef N
#define N 1024
#endif
#ifndef BLOCK
#define BLOCK 32
#endif
enum { NN = N*N };
static float a[NN], b[NN], ref[NN];
static _Alignas(128) float left[NN], right[NN];

static void pack(void) {
    for (int i=0; i<N; ++i)
        for (int k=0; k<N; ++k) {
            int offset = (i/32)*32*N + k*32 + i%32;
            left[offset] = a[i*N+k];
            right[offset] = b[k*N+i];
        }
}

// One 4 x 16 output tile at a time. Explicit NEON, no BLAS dispatch.
static __attribute__((noinline)) void neon(float *out) {
    for (int j=0; j<N; j+=16)
        for (int i=0; i<N; i+=4) {
            float32x4_t sum[4][4] = {0};
            const float *x = right + (j/32)*32*N + j%32;
            for (int k=0; k<N; k++, x+=32) {
                float32x4x4_t row = vld1q_f32_x4(x);
                for (int r=0; r<4; r++)
                    for (int c=0; c<4; c++)
                        sum[r][c] = vfmaq_n_f32(sum[r][c], row.val[c], a[(i+r)*N+k]);
            }
            for (int r=0; r<4; r++)
                for (int c=0; c<4; c++)
                    vst1q_f32(out+(i+r)*N+j+4*c, sum[r][c]);
        }
}

// M1 AMX encoding per https://github.com/corsix/amx (fma.md and ldst.md).
// Use a fixed operand register so clang needn't recognize AMX mnemonics.
#define ISSUE(op, value) do { \
    register uint64_t arg __asm__("x9") = (uint64_t)(value); \
    __asm__ volatile(".word (0x201009 + (" #op " << 5))" :: "r"(arg) : "memory"); \
} while (0)

static __attribute__((noinline)) void amx(float *out) {
    __asm__ volatile("nop\nnop\nnop\n.word 0x201220" ::: "memory");
    for (int ib=0; ib<N; ib+=BLOCK)
        for (int jb=0; jb<N; jb+=BLOCK)
            for (int i=ib; i<ib+BLOCK && i<N; i+=32)
        for (int j=jb; j<jb+BLOCK && j<N; j+=32) {
            for (int k=0; k<N; k++) {
                ISSUE(0, (uintptr_t)(right+j*N+k*32) | (1ull<<62));
                ISSUE(1, (uintptr_t)(left+i*N+k*32) | (1ull<<62));
                // Four 16x16 outer products. Ignore the old Z value on the first step.
                uint64_t init = k==0 ? 1ull<<27 : 0;
                ISSUE(12, init);
                ISSUE(12, init | (1<<20) | (64<<10));
                ISSUE(12, init | (2<<20) | 64);
                ISSUE(12, init | (3<<20) | (64<<10) | 64);
            }
            for (int r=0; r<16; r++)
                for (int q=0; q<4; q++) {
                    float *dst = out+(i+r+16*(q/2))*N+j+16*(q%2);
                    ISSUE(5, (uintptr_t)dst | ((uint64_t)(4*r+q)<<56));
                }
        }
    __asm__ volatile("nop\nnop\nnop\n.word 0x201221" ::: "memory");
}
