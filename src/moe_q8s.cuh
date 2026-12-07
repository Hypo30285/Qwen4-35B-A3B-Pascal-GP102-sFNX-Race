// Routed MoE gate|up and down kernels for split Q8_0 weights (included by kernels.cu after moe_q6k.cuh).
// Each expert's matrix is packed in the exact same byte footprint as raw block_q8_0:
//   [int8_t q[nrows][ncols] | uint16_t d[nrows][ncols / 32]]
// giving 100% 128-byte coalesced int4 weight loads, 32-byte coalesced scale loads, weight reuse across all tokens
// in a job, exact 32-element integer block dots via __dp4a + warp shuffle, zero stack spills, and fused shared expert.
namespace {

constexpr int Q8GU_THREADS = 256, Q8GU_ROWS = Q8GU_THREADS / 32;   // 1 warp (32 lanes) per row, 8 rows per block
constexpr int Q8GU_NC = N / 512;                                   // 512 weights (32 lanes x 16 B) per step
static_assert(Q8GU_THREADS == Q8S_THREADS, "the shared expert's q8s blocks in the Q8S gate|up launch");
static_assert(N % 512 == 0, "Q8S gate|up: N must be a multiple of 512");

template <bool SPLIT>
__device__ __forceinline__ void q8gu_row(const int8_t* __restrict__ wq, const uint16_t* __restrict__ wd,
                                         int lane, int n, const int* ys, const int* outs,
                                         const block_q8_1* __restrict__ y, const int8_t* __restrict__ tq,
                                         const float* __restrict__ td, float* __restrict__ out,
                                         int row, int out_stride) {
    int4 wv[Q8GU_NC];
    float dw[Q8GU_NC];
#pragma unroll
    for (int k = 0; k < Q8GU_NC; ++k) {
        const int c = k * 512 + lane * 16;
        wv[k] = __ldg(reinterpret_cast<const int4*>(wq + c));
        dw[k] = __half2float(__ushort_as_half(__ldg(wd + (c >> 5))));
    }
    constexpr int NB = N / 32;
#pragma unroll 1
    for (int j = 0; j < n; ++j) {
        const int yrow = ys[j];
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < Q8GU_NC; ++k) {
            const int c = k * 512 + lane * 16;
            const int b = c >> 5;
            int4 av;
            float da;
            if constexpr (SPLIT) {
                av = *reinterpret_cast<const int4*>(tq + (size_t) yrow * N + c);
                da = td[(size_t) yrow * NB + b];
            } else {
                const block_q8_1* yb = y + (size_t) yrow * NB + b;
                const int* qs = reinterpret_cast<const int*>(yb->qs) + ((c >> 4) & 1) * 4;
                av = make_int4(qs[0], qs[1], qs[2], qs[3]);
                da = __low2float(yb->ds);
            }
            int s = __dp4a(wv[k].x, av.x, 0);
            s = __dp4a(wv[k].y, av.y, s);
            s = __dp4a(wv[k].z, av.z, s);
            s = __dp4a(wv[k].w, av.w, s);
            // Adjacent lanes (2b, 2b+1) hold the two 16-element halves of the same 32-element Q8 block.
            // Combine in int32 first so the block product matches vec_dot_q8_0_q8_1 exactly, then reduce even lanes.
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            acc = fmaf(dw[k] * da, (float) s, acc);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 16);
        acc += __shfl_xor_sync(0xffffffffu, acc, 8);
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        if (lane == 0) out[(size_t) outs[j] * out_stride + row] = acc;
    }
}

template <int TT, bool SPLIT>
__global__ void __launch_bounds__(Q8GU_THREADS) k_moe_gu_q8s(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                             const block_q8_1* __restrict__ y, const int8_t* __restrict__ tq,
                                                             const float* __restrict__ td, float* __restrict__ out,
                                                             const ShexpDown sd, int sd_rows) {
    if ((int) blockIdx.y < sd_rows) {
        shexp_down_blocks<TT>(sd, blockIdx.y * gridDim.x + blockIdx.x, sd_rows * gridDim.x);
        return;
    }
    const int ji = blockIdx.y - sd_rows;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * Q8GU_ROWS + warp;
    if (row >= w.nrows) return;
    const char* we = moe_expert(w, jb.w);
    const int8_t* wq = reinterpret_cast<const int8_t*>(we) + (size_t) row * N;
    const uint16_t* wd = reinterpret_cast<const uint16_t*>(we + (size_t) w.nrows * N) + (size_t) row * (N / 32);
    q8gu_row<SPLIT>(wq, wd, lane, jb.n, jb.y, jb.out, y, tq, td, out, row, w.nrows);
}

template <bool SPLIT>
__global__ void __launch_bounds__(Q8GU_THREADS) k_moe_gu_q8s_big(MoeW w, const BigJob* __restrict__ jobs,
                                                                 const int* __restrict__ njobs, const block_q8_1* __restrict__ y,
                                                                 const int8_t* __restrict__ tq, const float* __restrict__ td,
                                                                 float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    load_bigjob(jb, jobs + ji);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * Q8GU_ROWS + warp;
    if (row >= w.nrows) return;
    const char* we = moe_expert(w, jb.w);
    const int8_t* wq = reinterpret_cast<const int8_t*>(we) + (size_t) row * N;
    const uint16_t* wd = reinterpret_cast<const uint16_t*>(we + (size_t) w.nrows * N) + (size_t) row * (N / 32);
    q8gu_row<SPLIT>(wq, wd, lane, jb.n, jb.y, jb.out, y, tq, td, out, row, w.nrows);
}

template <bool SPLIT>
inline void gu_q8s_dispatch(int T, dim3 grid, cudaStream_t s, const MoeW& w, const Job* jobs, const int* njobs,
                            const block_q8_1* y, const int8_t* tq, const float* td, float* out,
                            const ShexpDown& sd, int sd_rows) {
#define FNX_GUQ8(t) k_moe_gu_q8s<t, SPLIT><<<grid, Q8GU_THREADS, 0, s>>>(w, jobs, njobs, y, tq, td, out, sd, sd_rows)
    switch (T) {
        case 1: FNX_GUQ8(1); break;
        case 2: FNX_GUQ8(2); break;
        case 3: FNX_GUQ8(3); break;
        case 4: FNX_GUQ8(4); break;
        case 5: FNX_GUQ8(5); break;
        case 6: FNX_GUQ8(6); break;
        case 7: FNX_GUQ8(7); break;
        case 8: FNX_GUQ8(8); break;
        case 9: FNX_GUQ8(9); break;
        case 10: FNX_GUQ8(10); break;
        case 11: FNX_GUQ8(11); break;
        case 12: FNX_GUQ8(12); break;
        case 13: FNX_GUQ8(13); break;
        case 14: FNX_GUQ8(14); break;
        case 15: FNX_GUQ8(15); break;
        case 16: FNX_GUQ8(16); break;
        default: throw std::runtime_error("moe gate|up q8s: T out of range");
    }
#undef FNX_GUQ8
}

inline void gu_q8s_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out,
                          cudaStream_t s, const ShexpDown& sd = ShexpDown{}) {
    if (w.ncols != N) throw std::runtime_error("moe gate|up q8s: ncols != N");
    int8_t* tq = nullptr;
    float* td = nullptr;
    twin_of(in, N, tq, td);
    const int gx = (w.nrows + Q8GU_ROWS - 1) / Q8GU_ROWS;
    const int sd_blocks = (sd.rows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
    const int sd_rows = sd.rows ? (sd_blocks + gx - 1) / gx : 0;
    const dim3 grid(gx, njobs_max + sd_rows);
    if (tq) gu_q8s_dispatch<true>(T, grid, s, w, jobs, njobs, (const block_q8_1*) in, tq, td, out, sd, sd_rows);
    else gu_q8s_dispatch<false>(T, grid, s, w, jobs, njobs, (const block_q8_1*) in, nullptr, nullptr, out, sd, sd_rows);
}

inline void gu_q8s_launch_big(const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, float* out,
                              cudaStream_t s) {
    if (w.ncols != N) throw std::runtime_error("moe gate|up q8s (big): ncols != N");
    int8_t* tq = nullptr;
    float* td = nullptr;
    twin_of(in, N, tq, td);
    const dim3 grid((w.nrows + Q8GU_ROWS - 1) / Q8GU_ROWS, njobs_cap);
    if (tq) k_moe_gu_q8s_big<true><<<grid, Q8GU_THREADS, 0, s>>>(w, jobs, njobs, (const block_q8_1*) in, tq, td, out);
    else k_moe_gu_q8s_big<false><<<grid, Q8GU_THREADS, 0, s>>>(w, jobs, njobs, (const block_q8_1*) in, nullptr, nullptr, out);
}

// ---------------------------------------------------------------- split-Q8S routed down projection
// Half-warp (16 lanes) per output row: 16 x int4 = 256 B = entire ffs=256 row in ONE coalesced load;
// two consecutive rows in a warp share one exact 32-byte sector of uint16_t scales.
// Each block processes Q8DN_PASSES * 16 = 32 output rows (gx = 64 blocks/job for nrows=2048),
// amortizing h = silu(gate)*up quantization in ~4.6 KiB SMEM with zero part[] SMEM and warp-shuffle reduction.
constexpr int Q8DN_THREADS = 256, Q8DN_LPR = 16, Q8DN_HW = Q8DN_THREADS / Q8DN_LPR;   // 16 half-warps per block
constexpr int Q8DN_PASSES = 2, Q8DN_ROWS = Q8DN_HW * Q8DN_PASSES;                     // 32 rows per block

// Optional pre-quantized split h buffer (one MoE runs at a time per card): 32 KiB + 4 KiB fits in L2.
__device__ __align__(16) int8_t g_moe_q8_hq[MAXT * TOPK * FF_CARD_MAX];
__device__ float g_moe_q8_hd[MAXT * TOPK * (FF_CARD_MAX / 32)];

__global__ void k_moe_h_q8s(const float* __restrict__ gu, int ffs, int npairs) {
    const int nb = ffs / 32;
    const int q = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (q >= npairs * nb) return;
    const int e = q / nb, b = q % nb;
    const float* g = gu + (size_t) e * 2 * ffs;
    const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
    const float amax = wmax(fabsf(xi));
    const float d = amax / 127.0f;
    g_moe_q8_hq[(size_t) e * ffs + b * 32 + lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    if (lane == 0) g_moe_q8_hd[(size_t) e * nb + b] = __half2float(__float2half(d));
}

// One half-warp (16 lanes) computes row `row` for `n` tokens against smem (hq, hd).
__device__ __forceinline__ void q8dn_row(const int8_t* __restrict__ we_q, const uint16_t* __restrict__ we_d,
                                         int ffs, int nb, int row, int nrows, int lane16, int n,
                                         const int8_t* __restrict__ hq, const float* __restrict__ hd,
                                         const int* outs, float* __restrict__ out) {
    if (row >= nrows) return;
    const int8_t* wq = we_q + (size_t) row * ffs;
    const uint16_t* wd = we_d + (size_t) row * nb;
    if (ffs == 256) {
        // Fast path (Qwen4-35B 2-card: ffs=256): entire weight row in 1 single int4 load per lane!
        const int4 wv = __ldg(reinterpret_cast<const int4*>(wq + lane16 * 16));
        const float dw = __half2float(__ushort_as_half(__ldg(wd + (lane16 >> 1))));
#pragma unroll 1
        for (int j = 0; j < n; ++j) {
            const int4 av = *reinterpret_cast<const int4*>(hq + j * 256 + lane16 * 16);
            const float da = hd[j * 8 + (lane16 >> 1)];
            int s = __dp4a(wv.x, av.x, 0);
            s = __dp4a(wv.y, av.y, s);
            s = __dp4a(wv.z, av.z, s);
            s = __dp4a(wv.w, av.w, s);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            float v = (dw * da) * (float) s;
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (lane16 == 0) out[(size_t) outs[j] * nrows + row] = v;
        }
    } else if (ffs < 256) {
        const bool active = lane16 * 16 < ffs;
        const int4 wv = active ? __ldg(reinterpret_cast<const int4*>(wq + lane16 * 16)) : make_int4(0, 0, 0, 0);
        const float dw = active ? __half2float(__ushort_as_half(__ldg(wd + (lane16 >> 1)))) : 0.f;
#pragma unroll 1
        for (int j = 0; j < n; ++j) {
            float v = 0.f;
            if (active) {
                const int4 av = *reinterpret_cast<const int4*>(hq + j * ffs + lane16 * 16);
                const float da = hd[j * nb + (lane16 >> 1)];
                int s = __dp4a(wv.x, av.x, 0);
                s = __dp4a(wv.y, av.y, s);
                s = __dp4a(wv.z, av.z, s);
                s = __dp4a(wv.w, av.w, s);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                v = (dw * da) * (float) s;
            } else {
                // Keep all 16 lanes participating in warp shuffles cleanly.
                (void) __shfl_xor_sync(0xffffffffu, 0, 1);
            }
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (lane16 == 0) out[(size_t) outs[j] * nrows + row] = v;
        }
    } else {
        // General path for ffs > 256 (e.g. Flash-Next 2-card ffs=320): 2 steps of 256 columns
#pragma unroll 1
        for (int j = 0; j < n; ++j) {
            float acc = 0.f;
            for (int c0 = 0; c0 < ffs; c0 += 256) {
                const int c = c0 + lane16 * 16;
                if (c < ffs) {
                    const int4 wv = __ldg(reinterpret_cast<const int4*>(wq + c));
                    const float dw = __half2float(__ushort_as_half(__ldg(wd + (c >> 5))));
                    const int4 av = *reinterpret_cast<const int4*>(hq + j * ffs + c);
                    const float da = hd[j * nb + (c >> 5)];
                    int s = __dp4a(wv.x, av.x, 0);
                    s = __dp4a(wv.y, av.y, s);
                    s = __dp4a(wv.z, av.z, s);
                    s = __dp4a(wv.w, av.w, s);
                    s += __shfl_xor_sync(0xffffffffu, s, 1);
                    acc = fmaf(dw * da, (float) s, acc);
                } else {
                    (void) __shfl_xor_sync(0xffffffffu, 0, 1);
                }
            }
            acc += __shfl_xor_sync(0xffffffffu, acc, 8);
            acc += __shfl_xor_sync(0xffffffffu, acc, 4);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            if (lane16 == 0) out[(size_t) outs[j] * nrows + row] = acc;
        }
    }
}

template <bool PRE>
__global__ void __launch_bounds__(Q8DN_THREADS) k_moe_down_q8s(MoeW w, const Job* __restrict__ jobs,
                                                               const int* __restrict__ njobs,
                                                               const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    __shared__ __align__(16) int8_t hq[MAXT * FF_CARD_MAX];
    __shared__ float hd[MAXT * (FF_CARD_MAX / 32)];
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int ffs = w.ncols, nb = ffs >> 5, n = jb.n;
    if constexpr (PRE) {
        const int v16 = ffs >> 4;
        for (int q = threadIdx.x; q < n * v16; q += Q8DN_THREADS) {
            const int j = q / v16, k = q % v16;
            reinterpret_cast<int4*>(hq + j * ffs)[k] =
                *reinterpret_cast<const int4*>(g_moe_q8_hq + (size_t) jb.y[j] * ffs + k * 16);
        }
        for (int q = threadIdx.x; q < n * nb; q += Q8DN_THREADS) {
            const int j = q / nb, b = q % nb;
            hd[j * nb + b] = g_moe_q8_hd[(size_t) jb.y[j] * nb + b];
        }
    } else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int q = warp; q < n * nb; q += Q8DN_THREADS >> 5) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi));
            const float d = amax / 127.0f;
            hq[j * ffs + b * 32 + lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hd[j * nb + b] = __half2float(__float2half(d));
        }
    }
    __syncthreads();
    const char* we = moe_expert(w, jb.w);
    const int8_t* we_q = reinterpret_cast<const int8_t*>(we);
    const uint16_t* we_d = reinterpret_cast<const uint16_t*>(we + (size_t) w.nrows * ffs);
    const int hw = threadIdx.x >> 4, lane16 = threadIdx.x & 15;
    const int row0 = blockIdx.x * Q8DN_ROWS + hw;
#pragma unroll
    for (int p = 0; p < Q8DN_PASSES; ++p) {
        q8dn_row(we_q, we_d, ffs, nb, row0 + p * Q8DN_HW, w.nrows, lane16, n, hq, hd, jb.out, out);
    }
}

__global__ void __launch_bounds__(Q8DN_THREADS) k_moe_down_q8s_big(MoeW w, const BigJob* __restrict__ jobs,
                                                                   const int* __restrict__ njobs,
                                                                   const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    __shared__ __align__(16) int8_t hq[MAXT * FF_CARD_MAX];
    __shared__ float hd[MAXT * (FF_CARD_MAX / 32)];
    load_bigjob(jb, jobs + ji);
    const int ffs = w.ncols, nb = ffs >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int hw = threadIdx.x >> 4, lane16 = threadIdx.x & 15;
    const int row0 = blockIdx.x * Q8DN_ROWS + hw;
    const char* we = moe_expert(w, jb.w);
    const int8_t* we_q = reinterpret_cast<const int8_t*>(we);
    const uint16_t* we_d = reinterpret_cast<const uint16_t*>(we + (size_t) w.nrows * ffs);
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int n = min(MAXT, jb.n - b0);
        for (int q = warp; q < n * nb; q += Q8DN_THREADS >> 5) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[b0 + j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi));
            const float d = amax / 127.0f;
            hq[j * ffs + b * 32 + lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hd[j * nb + b] = __half2float(__float2half(d));
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < Q8DN_PASSES; ++p) {
            q8dn_row(we_q, we_d, ffs, nb, row0 + p * Q8DN_HW, w.nrows, lane16, n, hq, hd, jb.out + b0, out);
        }
        __syncthreads();
    }
}

inline void dn_q8s_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max,
                          const float* gu, float* out, cudaStream_t s) {
    if (w.ncols % 32 || w.ncols > FF_CARD_MAX) throw std::runtime_error("moe down q8s: ffs out of range");
    static const int pre_thresh = (int) env_int("FNX_MOE_DN_PRE", 13);
    const dim3 grid((w.nrows + Q8DN_ROWS - 1) / Q8DN_ROWS, njobs_max);
    if (T >= pre_thresh) {
        if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe down q8s: more pairs than g_moe_q8_hq holds");
        const int nh = njobs_max * (w.ncols >> 5);
        k_moe_h_q8s<<<(nh + 7) / 8, 256, 0, s>>>(gu, w.ncols, njobs_max);
        k_moe_down_q8s<true><<<grid, Q8DN_THREADS, 0, s>>>(w, jobs, njobs, gu, out);
    } else {
        k_moe_down_q8s<false><<<grid, Q8DN_THREADS, 0, s>>>(w, jobs, njobs, gu, out);
    }
}

inline void dn_q8s_launch_big(const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap,
                              const float* gu, float* out, cudaStream_t s) {
    if (w.ncols % 32 || w.ncols > FF_CARD_MAX) throw std::runtime_error("moe down q8s (big): ffs out of range");
    const dim3 grid((w.nrows + Q8DN_ROWS - 1) / Q8DN_ROWS, njobs_cap);
    k_moe_down_q8s_big<<<grid, Q8DN_THREADS, 0, s>>>(w, jobs, njobs, gu, out);
}

}  // namespace
