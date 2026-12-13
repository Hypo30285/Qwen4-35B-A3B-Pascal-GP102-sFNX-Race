// Expert gate|up for Q4_K weights (included by kernels.cu after moe.cuh). A lane takes whole 64-value groups of a row
// (32 bytes of nibbles: low = sub-block 2g, high = 2g+1, plus the block's 16-byte header), three 16-byte loads per
// group; ggml's dot reads the same data in 2- and 4-byte pieces. Same arithmetic as vec_dot_q4_K_q8_1: per sub-block
// d8 * (sc * dot(q, a)) and d8 * (m * sum(a)) on the quantized activations, then d * . - dmin * .
namespace {

constexpr int Q4K_THREADS = 256, Q4K_LPR = 8, Q4K_ROWS = Q4K_THREADS / Q4K_LPR;

// byte k (0..11) of the 12 scale bytes held in the header words y, z, w
__device__ __forceinline__ unsigned q4k_sbyte(const uint4& h, int k) {
    const unsigned word = k < 4 ? h.y : k < 8 ? h.z : h.w;
    return (word >> (8 * (k & 3))) & 0xFFu;
}
// 6-bit scale and min of sub-block j (get_scale_min_k4)
__device__ __forceinline__ void q4k_scale_min(const uint4& h, int j, float& sc, float& m) {
    if (j < 4) {
        sc = (float) (q4k_sbyte(h, j) & 63);
        m = (float) (q4k_sbyte(h, j + 4) & 63);
    } else {
        sc = (float) ((q4k_sbyte(h, j + 4) & 0xF) | ((q4k_sbyte(h, j - 4) >> 6) << 4));
        m = (float) ((q4k_sbyte(h, j + 4) >> 4) | ((q4k_sbyte(h, j) >> 6) << 4));
    }
}

// rows of N columns: N / 64 groups, Q4K_GPL per lane
constexpr int Q4K_GPL = N / 64 / Q4K_LPR;
static_assert(N % (64 * Q4K_LPR) == 0, "groups per lane");

// the lane's groups [I0, I1): their weights loaded together, then each token's dots in group order
template <int I0, int I1>
__device__ __forceinline__ void q4k_groups(const char* wrow, int lane8, int n, const block_q8_1* y, const int* ys, int y_stride,
                                           float* tmp) {
    constexpr int G = I1 - I0;
    uint4 hdr[G], q0[G], q1[G];
#pragma unroll
    for (int ii = 0; ii < G; ++ii) {
        const int g = lane8 + (I0 + ii) * Q4K_LPR, b = g >> 2, jg = g & 3;
        const char* blk = wrow + (size_t) b * 144;
        hdr[ii] = __ldg(reinterpret_cast<const uint4*>(blk));
        q0[ii] = __ldg(reinterpret_cast<const uint4*>(blk + 16 + 32 * jg));
        q1[ii] = __ldg(reinterpret_cast<const uint4*>(blk + 32 + 32 * jg));
    }
#pragma unroll
    for (int ii = 0; ii < G; ++ii) {
        const int i = I0 + ii;
        const int g = lane8 + i * Q4K_LPR, b = g >> 2, jg = g & 3;
        const float d = __half2float(__ushort_as_half((uint16_t) (hdr[ii].x & 0xffff)));
        const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr[ii].x >> 16)));
        float sc0, m0, sc1, m1;
        q4k_scale_min(hdr[ii], 2 * jg, sc0, m0);
        q4k_scale_min(hdr[ii], 2 * jg + 1, sc1, m1);
        const unsigned qw[8] = {q0[ii].x, q0[ii].y, q0[ii].z, q0[ii].w, q1[ii].x, q1[ii].y, q1[ii].z, q1[ii].w};
        // rolled over the job's tokens: unrolled, the body repeats per token and the kernel no longer fits the
        // instruction cache it is fetched into cold at every launch
#pragma unroll 1
        for (int j = 0; j < n; ++j) {
            const block_q8_1* yb = y + (size_t) ys[j] * y_stride + b * 8 + jg * 2;
            // q8_1 blocks are 36 bytes with qs at offset 4: 4-byte loads
            const int* a0 = reinterpret_cast<const int*>(yb[0].qs);
            const int* a1 = reinterpret_cast<const int*>(yb[1].qs);
            int dl = 0, dh = 0, sl = 0, sh = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const unsigned q = qw[w];
                const int al = a0[w], ah = a1[w];
                dl = __dp4a((int) (q & 0x0F0F0F0Fu), al, dl);
                dh = __dp4a((int) ((q >> 4) & 0x0F0F0F0Fu), ah, dh);
                sl = __dp4a(0x01010101, al, sl);
                sh = __dp4a(0x01010101, ah, sh);
            }
            const float d8l = __low2float(yb[0].ds), d8h = __low2float(yb[1].ds);
            tmp[j] += d * (d8l * (sc0 * (float) dl) + d8h * (sc1 * (float) dh)) - dmin * (d8l * (m0 * (float) sl) + d8h * (m1 * (float) sh));
        }
    }
}

// the lane's groups in two passes, the second's loads after the first's dots (a compiler barrier between): all five
// held at once took the registers of 3 blocks an SM. Each token's sum takes the groups in the same order
template <int TT>
__device__ __forceinline__ void q4k_row(const char* wrow, int lane8, int n, const block_q8_1* y, const int* ys, int y_stride,
                                        float* tmp) {
    constexpr int SPLIT = (Q4K_GPL + 1) / 2;
    q4k_groups<0, SPLIT>(wrow, lane8, n, y, ys, y_stride, tmp);
    asm volatile("" ::: "memory");
    q4k_groups<SPLIT, Q4K_GPL>(wrow, lane8, n, y, ys, y_stride, tmp);
}

// sd.rows: the launch's first sd_rows rows of blocks make the shared expert's swiglu and down, a q8s block or two each
// (one row of 14 blocks doing ~23 each took the launch 34 -> 61 us); first, so they start first (TT: the window's rows)
template <int TT>
__global__ void __launch_bounds__(Q4K_THREADS) k_moe_gu_q4k(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                          const block_q8_1* __restrict__ y, float* __restrict__ out, const ShexpDown sd,
                                                          int sd_rows) {
    static_assert(Q4K_THREADS == Q8S_THREADS, "the shared expert's q8s blocks in the gate|up launch");
    if ((int) blockIdx.y < sd_rows) {
        shexp_down_blocks<TT>(sd, blockIdx.y * gridDim.x + blockIdx.x, sd_rows * gridDim.x);
        return;
    }
    const int ji = blockIdx.y - sd_rows;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int row = blockIdx.x * Q4K_ROWS + threadIdx.x / Q4K_LPR, lane8 = threadIdx.x % Q4K_LPR;
    const bool live = row < w.nrows;
    float tmp[TT] = {};
    if (live) q4k_row<TT>(moe_expert(w, jb.w) + (size_t) row * w.row_a, lane8, jb.n, y, jb.y, N / 32, tmp);
    job_store<Q4K_LPR, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
}

// k_moe_gu_q4k for BigJobs: the job's pairs MAXT at a time through the row (re-reads of the row hit the caches)
__global__ void __launch_bounds__(Q4K_THREADS) k_moe_gu_q4k_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                              const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    load_bigjob(jb, jobs + ji);
    const int row = blockIdx.x * Q4K_ROWS + threadIdx.x / Q4K_LPR, lane8 = threadIdx.x % Q4K_LPR;
    const bool live = row < w.nrows;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int nb = min(MAXT, jb.n - b0);
        float tmp[MAXT] = {};
        if (live) q4k_row<MAXT>(moe_expert(w, jb.w) + (size_t) row * w.row_a, lane8, nb, y, jb.y + b0, N / 32, tmp);
        job_store<Q4K_LPR>(tmp, nb, live, row, jb.out + b0, out, w.nrows);
    }
}

void gu_q4k_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out,
                   cudaStream_t s, const ShexpDown& sd = ShexpDown{}) {
    if (w.ncols != N || w.row_a != (size_t) N / 256 * 144) throw std::runtime_error("moe gate|up q4_K: row layout");
    const int gx = (w.nrows + Q4K_ROWS - 1) / Q4K_ROWS, sd_blocks = (sd.rows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
    const int sd_rows = sd.rows ? (sd_blocks + gx - 1) / gx : 0;
    const dim3 grid(gx, njobs_max + sd_rows);
    switch (T) {
        case 1: k_moe_gu_q4k<1><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 2: k_moe_gu_q4k<2><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 3: k_moe_gu_q4k<3><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 4: k_moe_gu_q4k<4><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 5: k_moe_gu_q4k<5><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 6: k_moe_gu_q4k<6><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 7: k_moe_gu_q4k<7><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 8: k_moe_gu_q4k<8><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 9: k_moe_gu_q4k<9><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 10: k_moe_gu_q4k<10><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 11: k_moe_gu_q4k<11><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 12: k_moe_gu_q4k<12><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 13: k_moe_gu_q4k<13><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 14: k_moe_gu_q4k<14><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 15: k_moe_gu_q4k<15><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        case 16: k_moe_gu_q4k<16><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
        default: throw std::runtime_error("moe gate|up q4_K: T out of range");
    }
}

// ---------------------------------------------------------------- Q4_K routed down projection (Pascal sm_61 __dp4a)
// 4 lanes per output row (one 64-value Q4_K group per lane: sub-blocks 2*lane4 and 2*lane4+1) -> 64 rows per block.
// On Qwen4-35B 2-card (ffs = 256), each row is exactly one 144-byte block_q4_K, loaded once into registers (3x uint4)
// and reused across all n tokens in the job against 16-byte aligned int8 activations + exact FP32 sub-block sums in SMEM.
constexpr int Q4DN_THREADS = 256, Q4DN_LPR = 4, Q4DN_ROWS = Q4DN_THREADS / Q4DN_LPR;   // 64 rows per block

__device__ __align__(16) int8_t g_moe_q4_hq[MAXT * TOPK * FF_CARD_MAX];
__device__ float g_moe_q4_hd[MAXT * TOPK * (FF_CARD_MAX / 32)];
__device__ float g_moe_q4_hs[MAXT * TOPK * (FF_CARD_MAX / 32)];

__global__ void k_moe_h_q4k(const float* __restrict__ gu, int ffs, int npairs) {
    const int nb = ffs >> 5;
    const int q = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (q >= npairs * nb) return;
    const int e = q / nb, b = q % nb;
    const float* g = gu + (size_t) e * 2 * ffs;
    const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
    const float amax = wmax(fabsf(xi)), sm = wsum(xi);
    const float d = amax / 127.0f;
    g_moe_q4_hq[(size_t) e * ffs + b * 32 + lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    if (lane == 0) {
        g_moe_q4_hd[(size_t) e * nb + b] = __half2float(__float2half(d));
        g_moe_q4_hs[(size_t) e * nb + b] = sm;
    }
}

__device__ __forceinline__ float q4dn_group_dot(const uint4& q0, const uint4& q1, float wd0, float wd1, float wm0, float wm1,
                                                const int8_t* __restrict__ hp, float d8l, float d8h, float sxl, float sxh) {
    const int4 al0 = *reinterpret_cast<const int4*>(hp);
    const int4 al1 = *reinterpret_cast<const int4*>(hp + 16);
    const int4 ah0 = *reinterpret_cast<const int4*>(hp + 32);
    const int4 ah1 = *reinterpret_cast<const int4*>(hp + 48);
    int dl = 0, dh = 0;
    dl = __dp4a((int) (q0.x & 0x0F0F0F0Fu), al0.x, dl);
    dl = __dp4a((int) (q0.y & 0x0F0F0F0Fu), al0.y, dl);
    dl = __dp4a((int) (q0.z & 0x0F0F0F0Fu), al0.z, dl);
    dl = __dp4a((int) (q0.w & 0x0F0F0F0Fu), al0.w, dl);
    dl = __dp4a((int) (q1.x & 0x0F0F0F0Fu), al1.x, dl);
    dl = __dp4a((int) (q1.y & 0x0F0F0F0Fu), al1.y, dl);
    dl = __dp4a((int) (q1.z & 0x0F0F0F0Fu), al1.z, dl);
    dl = __dp4a((int) (q1.w & 0x0F0F0F0Fu), al1.w, dl);
    dh = __dp4a((int) ((q0.x >> 4) & 0x0F0F0F0Fu), ah0.x, dh);
    dh = __dp4a((int) ((q0.y >> 4) & 0x0F0F0F0Fu), ah0.y, dh);
    dh = __dp4a((int) ((q0.z >> 4) & 0x0F0F0F0Fu), ah0.z, dh);
    dh = __dp4a((int) ((q0.w >> 4) & 0x0F0F0F0Fu), ah0.w, dh);
    dh = __dp4a((int) ((q1.x >> 4) & 0x0F0F0F0Fu), ah1.x, dh);
    dh = __dp4a((int) ((q1.y >> 4) & 0x0F0F0F0Fu), ah1.y, dh);
    dh = __dp4a((int) ((q1.z >> 4) & 0x0F0F0F0Fu), ah1.z, dh);
    dh = __dp4a((int) ((q1.w >> 4) & 0x0F0F0F0Fu), ah1.w, dh);
    return fmaf(wm0, sxl, fmaf(wm1, sxh, fmaf(wd0 * d8l, (float) dl, (wd1 * d8h) * (float) dh)));
}

__device__ __forceinline__ void q4dn_row(const char* __restrict__ we, size_t row_a, int ffs, int nb, int row, int nrows,
                                         int lane4, int n, const int8_t* __restrict__ hq, const float* __restrict__ hd,
                                         const float* __restrict__ hs, const int* outs, float* __restrict__ out) {
    const bool live = row < nrows;
    const char* wrow = live ? (we + (size_t) row * row_a) : nullptr;
    if (ffs == 256) {
        uint4 hdr{}, q0{}, q1{};
        float wd0 = 0.f, wd1 = 0.f, wm0 = 0.f, wm1 = 0.f;
        if (live) {
            hdr = __ldg(reinterpret_cast<const uint4*>(wrow));
            q0 = __ldg(reinterpret_cast<const uint4*>(wrow + 16 + 32 * lane4));
            q1 = __ldg(reinterpret_cast<const uint4*>(wrow + 32 + 32 * lane4));
            const float d = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu)));
            const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
            float sc0, m0, sc1, m1;
            q4k_scale_min(hdr, 2 * lane4, sc0, m0);
            q4k_scale_min(hdr, 2 * lane4 + 1, sc1, m1);
            wd0 = d * sc0;
            wd1 = d * sc1;
            wm0 = -(dmin * m0);
            wm1 = -(dmin * m1);
        }
#pragma unroll 1
        for (int j = 0; j < n; ++j) {
            float v = 0.f;
            if (live) {
                const int sb = j * 8 + 2 * lane4;
                v = q4dn_group_dot(q0, q1, wd0, wd1, wm0, wm1, hq + j * 256 + lane4 * 64,
                                   hd[sb], hd[sb + 1], hs[sb], hs[sb + 1]);
            }
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (live && lane4 == 0) out[(size_t) outs[j] * nrows + row] = v;
        }
    } else {
        const int nblk = ffs >> 8;
#pragma unroll 1
        for (int j = 0; j < n; ++j) {
            float acc = 0.f;
            if (live) {
                for (int b = 0; b < nblk; ++b) {
                    const char* blk = wrow + (size_t) b * 144;
                    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
                    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(blk + 16 + 32 * lane4));
                    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(blk + 32 + 32 * lane4));
                    const float d = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu)));
                    const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
                    float sc0, m0, sc1, m1;
                    q4k_scale_min(hdr, 2 * lane4, sc0, m0);
                    q4k_scale_min(hdr, 2 * lane4 + 1, sc1, m1);
                    const int sb = j * nb + b * 8 + 2 * lane4;
                    acc += q4dn_group_dot(q0, q1, d * sc0, d * sc1, -(dmin * m0), -(dmin * m1),
                                          hq + j * ffs + b * 256 + lane4 * 64,
                                          hd[sb], hd[sb + 1], hs[sb], hs[sb + 1]);
                }
            }
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            if (live && lane4 == 0) out[(size_t) outs[j] * nrows + row] = acc;
        }
    }
}

template <bool PRE>
__global__ void __launch_bounds__(Q4DN_THREADS) k_moe_down_q4k(MoeW w, const Job* __restrict__ jobs,
                                                               const int* __restrict__ njobs,
                                                               const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    __shared__ __align__(16) int8_t hq[MAXT * FF_CARD_MAX];
    __shared__ float hd[MAXT * (FF_CARD_MAX / 32)];
    __shared__ float hs[MAXT * (FF_CARD_MAX / 32)];
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int ffs = w.ncols, nb = ffs >> 5, n = jb.n;
    if constexpr (PRE) {
        const int v16 = ffs >> 4;
        for (int q = threadIdx.x; q < n * v16; q += Q4DN_THREADS) {
            const int j = q / v16, k = q % v16;
            reinterpret_cast<int4*>(hq + j * ffs)[k] =
                *reinterpret_cast<const int4*>(g_moe_q4_hq + (size_t) jb.y[j] * ffs + k * 16);
        }
        for (int q = threadIdx.x; q < n * nb; q += Q4DN_THREADS) {
            const int j = q / nb, b = q % nb;
            hd[j * nb + b] = g_moe_q4_hd[(size_t) jb.y[j] * nb + b];
            hs[j * nb + b] = g_moe_q4_hs[(size_t) jb.y[j] * nb + b];
        }
    } else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int q = warp; q < n * nb; q += Q4DN_THREADS >> 5) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j * ffs + b * 32 + lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) {
                hd[j * nb + b] = __half2float(__float2half(d));
                hs[j * nb + b] = sm;
            }
        }
    }
    __syncthreads();
    const char* we = moe_expert(w, jb.w);
    const int row = blockIdx.x * Q4DN_ROWS + (threadIdx.x >> 2);
    const int lane4 = threadIdx.x & 3;
    q4dn_row(we, w.row_a, ffs, nb, row, w.nrows, lane4, n, hq, hd, hs, jb.out, out);
}

__global__ void __launch_bounds__(Q4DN_THREADS) k_moe_down_q4k_big(MoeW w, const BigJob* __restrict__ jobs,
                                                                   const int* __restrict__ njobs,
                                                                   const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    __shared__ __align__(16) int8_t hq[MAXT * FF_CARD_MAX];
    __shared__ float hd[MAXT * (FF_CARD_MAX / 32)];
    __shared__ float hs[MAXT * (FF_CARD_MAX / 32)];
    load_bigjob(jb, jobs + ji);
    const int ffs = w.ncols, nb = ffs >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * Q4DN_ROWS + (threadIdx.x >> 2);
    const int lane4 = threadIdx.x & 3;
    const char* we = moe_expert(w, jb.w);
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int n = min(MAXT, jb.n - b0);
        for (int q = warp; q < n * nb; q += Q4DN_THREADS >> 5) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[b0 + j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j * ffs + b * 32 + lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) {
                hd[j * nb + b] = __half2float(__float2half(d));
                hs[j * nb + b] = sm;
            }
        }
        __syncthreads();
        q4dn_row(we, w.row_a, ffs, nb, row, w.nrows, lane4, n, hq, hd, hs, jb.out + b0, out);
        __syncthreads();
    }
}

inline void dn_q4k_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max,
                          const float* gu, float* out, cudaStream_t s) {
    if (w.ncols < 256 || (w.ncols % 256) != 0 || w.ncols > FF_CARD_MAX || w.row_a != (size_t) (w.ncols / 256) * 144)
        throw std::runtime_error("moe down q4_K: ffs must be a positive multiple of 256 within FF_CARD_MAX");
    static const int pre_thresh = (int) env_int("FNX_MOE_DN_PRE", 13);
    const dim3 grid((w.nrows + Q4DN_ROWS - 1) / Q4DN_ROWS, njobs_max);
    if (T >= pre_thresh) {
        if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe down q4_K: more pairs than g_moe_q4_hq holds");
        const int nh = njobs_max * (w.ncols >> 5);
        k_moe_h_q4k<<<(nh + 7) / 8, 256, 0, s>>>(gu, w.ncols, njobs_max);
        k_moe_down_q4k<true><<<grid, Q4DN_THREADS, 0, s>>>(w, jobs, njobs, gu, out);
    } else {
        k_moe_down_q4k<false><<<grid, Q4DN_THREADS, 0, s>>>(w, jobs, njobs, gu, out);
    }
}

inline void dn_q4k_launch_big(const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap,
                              const float* gu, float* out, cudaStream_t s) {
    if (w.ncols < 256 || (w.ncols % 256) != 0 || w.ncols > FF_CARD_MAX || w.row_a != (size_t) (w.ncols / 256) * 144)
        throw std::runtime_error("moe down q4_K (big): ffs must be a positive multiple of 256 within FF_CARD_MAX");
    const dim3 grid((w.nrows + Q4DN_ROWS - 1) / Q4DN_ROWS, njobs_cap);
    k_moe_down_q4k_big<<<grid, Q4DN_THREADS, 0, s>>>(w, jobs, njobs, gu, out);
}

}  // namespace
