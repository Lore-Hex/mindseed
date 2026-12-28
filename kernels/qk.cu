// SPDX-License-Identifier: Apache-2.0
// MS-50M: each CTA owns a token, each warp a 64-wide head, each lane
// one pair of coordinates separated by 32 in split-half RoPE.
using bf = unsigned short;

__device__ __forceinline__ float unpack(bf v) {
    return __uint_as_float(unsigned(v) << 16);
}

__device__ __forceinline__ bf pack(float v) {
    bf out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(v));
    return out;
}

__device__ __forceinline__ float mean64(float a, float b) {
    float sum = a + b;
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, d);
    return sum * (1.f / 64);
}

__device__ __forceinline__ void forward(
        const bf *x, const float *w, bf *out, float *inv,
        int row, int lane, float c, float s, float eps) {
    const int i = row * 64 + lane;
    const float a = unpack(x[i]), b = unpack(x[i + 32]);
    const float r = rsqrtf(mean64(a*a, b*b) + eps);
    if (!lane) inv[row] = r;
    // CUDA autocast runs RMSNorm and RoPE in FP32. Only SDPA rounds to BF16.
    const float u = a * r * w[lane];
    const float v = b * r * w[lane + 32];
    out[i] = pack(__fmul_rn(u, c) - __fmul_rn(v, s));
    out[i + 32] = pack(__fmul_rn(v, c) + __fmul_rn(u, s));
}

extern "C" __global__ __launch_bounds__(256)
void ms_qk_forward(const bf *q, const bf *k, const float *wq, const float *wk,
                   const float *cosine, const float *sine, bf *oq, bf *ok,
                   float *rq, float *rk, int length, float eps) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int pos = (blockIdx.x % length) * 32 + lane;
    const float c = cosine[pos], s = sine[pos];
    forward(q, wq, oq, rq, row, lane, c, s, eps);
    forward(k, wk, ok, rk, row, lane, c, s, eps);
}

__device__ __forceinline__ void backward(
        const bf *grad, const bf *x, const float *w, const float *inv, bf *dx,
        int row, int lane, float c, float s, float &dwa, float &dwb) {
    const int i = row * 64 + lane;
    const float a = unpack(grad[i]), b = unpack(grad[i + 32]);
    const float du = __fmul_rn(a, c) + __fmul_rn(b, s);
    const float dv = __fmul_rn(b, c) - __fmul_rn(a, s);
    const float r = inv[row];
    const float u = unpack(x[i]) * r, v = unpack(x[i + 32]) * r;
    dwa += du * u;
    dwb += dv * v;
    const float pu = du * w[lane], pv = dv * w[lane + 32];
    const float dot = mean64(pu * u, pv * v);
    dx[i] = pack(r * (pu - dot * u));
    dx[i + 32] = pack(r * (pv - dot * v));
}

extern "C" __global__ __launch_bounds__(256)
void ms_qk_backward(const bf *gq, const bf *gk, const bf *q, const bf *k,
                    const float *wq, const float *wk, const float *cosine,
                    const float *sine, const float *rq, const float *rk,
                    bf *dq, bf *dk, float *partials, int tokens, int length) {
    const int head = threadIdx.x / 32, lane = threadIdx.x % 32;
    float qa = 0, qb = 0, ka = 0, kb = 0;
    for (int token = blockIdx.x; token < tokens; token += gridDim.x) {
        const int row = token * 8 + head;
        const int pos = (token % length) * 32 + lane;
        const float c = cosine[pos], s = sine[pos];
        backward(gq, q, wq, rq, dq, row, lane, c, s, qa, qb);
        backward(gk, k, wk, rk, dk, row, lane, c, s, ka, kb);
    }
    // Fixed reduction order for shared head weights, no global atomics.
    __shared__ float buf[8][128];
    buf[head][lane] = qa;
    buf[head][lane + 32] = qb;
    buf[head][lane + 64] = ka;
    buf[head][lane + 96] = kb;
    __syncthreads();
    if (threadIdx.x < 128) {
        float total = 0;
        #pragma unroll
        for (int h = 0; h < 8; ++h) total += buf[h][threadIdx.x];
        partials[blockIdx.x * 128 + threadIdx.x] = total;
    }
}
