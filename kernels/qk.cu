// SPDX-License-Identifier: Apache-2.0
// Each CTA owns a token, each warp a 64-wide head, each lane
// one pair of coordinates separated by 32 in split-half RoPE.
#ifdef MS_100M
#define HEADS 12
#define ms_qk_forward ms_qk_forward12
#define ms_qk_backward ms_qk_backward12
#else
#define HEADS 8
#endif
using bf = unsigned short;

__device__ __forceinline__ float unpack(bf v) {
    return __uint_as_float(unsigned(v) << 16);
}

__device__ __forceinline__ bf pack(float v) {
    bf out; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(v)); return out;
}

__device__ __forceinline__ void mean64_pair(
        float qa, float qb, float ka, float kb, float &qm, float &km) {
    float qs = qa + qb, ks = ka + kb;
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        qs += __shfl_xor_sync(0xffffffffu, qs, d);
        ks += __shfl_xor_sync(0xffffffffu, ks, d);
    }
    qm = qs * (1.f / 64); km = ks * (1.f / 64);
}

extern "C" __global__ __launch_bounds__(HEADS * 32)
void ms_qk_forward(const bf *__restrict__ q, const bf *__restrict__ k,
                   const float *__restrict__ wq, const float *__restrict__ wk,
                   const float *__restrict__ cosine, const float *__restrict__ sine,
                   bf *__restrict__ oq, bf *__restrict__ ok,
                   float *__restrict__ rq, float *__restrict__ rk,
                   int length, float eps) {
    const int row = blockIdx.x * HEADS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int i = row * 64 + lane, pos = (blockIdx.x % length) * 32 + lane;
    const float c = cosine[pos], s = sine[pos];
    const float qa = unpack(q[i]), qb = unpack(q[i + 32]);
    const float ka = unpack(k[i]), kb = unpack(k[i + 32]);
    const float wqa = wq[lane], wqb = wq[lane + 32];
    const float wka = wk[lane], wkb = wk[lane + 32];
    float qm, km;
    mean64_pair(qa * qa, qb * qb, ka * ka, kb * kb, qm, km);
    const float rqv = rsqrtf(qm + eps), rkv = rsqrtf(km + eps);
    if (!lane) { rq[row] = rqv; rk[row] = rkv; }
    const float qu = qa * rqv * wqa, qv = qb * rqv * wqb;
    const float ku = ka * rkv * wka, kv = kb * rkv * wkb;
    oq[i] = pack(__fmul_rn(qu, c) - __fmul_rn(qv, s));
    oq[i + 32] = pack(__fmul_rn(qv, c) + __fmul_rn(qu, s));
    ok[i] = pack(__fmul_rn(ku, c) - __fmul_rn(kv, s));
    ok[i + 32] = pack(__fmul_rn(kv, c) + __fmul_rn(ku, s));
}

extern "C" __global__ __launch_bounds__(HEADS * 32)
void ms_qk_backward(const bf *__restrict__ gq, const bf *__restrict__ gk,
                    const bf *__restrict__ q, const bf *__restrict__ k,
                    const float *__restrict__ wq, const float *__restrict__ wk,
                    const float *__restrict__ cosine, const float *__restrict__ sine,
                    const float *__restrict__ rq, const float *__restrict__ rk,
                    bf *__restrict__ dq, bf *__restrict__ dk,
                    float *__restrict__ partials, int tokens, int length) {
    const int head = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float wqa = wq[lane], wqb = wq[lane + 32];
    const float wka = wk[lane], wkb = wk[lane + 32];
    float qa = 0, qb = 0, ka = 0, kb = 0;
    int tpos = (int)blockIdx.x % length;
    const int step = (int)gridDim.x % length;
    for (int token = blockIdx.x; token < tokens; token += gridDim.x) {
        const int row = token * HEADS + head, i = row * 64 + lane, pos = tpos * 32 + lane;
        const float c = cosine[pos], s = sine[pos];
        const float gqa = unpack(gq[i]), gqb = unpack(gq[i + 32]);
        const float gka = unpack(gk[i]), gkb = unpack(gk[i + 32]);
        const float qx0 = unpack(q[i]),  qx1 = unpack(q[i + 32]);
        const float kx0 = unpack(k[i]),  kx1 = unpack(k[i + 32]);
        const float rqv = rq[row], rkv = rk[row];
        const float qdu = __fmul_rn(gqa, c) + __fmul_rn(gqb, s);
        const float qdv = __fmul_rn(gqb, c) - __fmul_rn(gqa, s);
        const float kdu = __fmul_rn(gka, c) + __fmul_rn(gkb, s);
        const float kdv = __fmul_rn(gkb, c) - __fmul_rn(gka, s);
        const float qu = qx0 * rqv, qv = qx1 * rqv, ku = kx0 * rkv, kv = kx1 * rkv;
        qa += qdu * qu; qb += qdv * qv; ka += kdu * ku; kb += kdv * kv;
        const float qpu = qdu * wqa, qpv = qdv * wqb, kpu = kdu * wka, kpv = kdv * wkb;
        float qdot, kdot;
        mean64_pair(qpu * qu, qpv * qv, kpu * ku, kpv * kv, qdot, kdot);
        dq[i] = pack(rqv * (qpu - qdot * qu)); dq[i + 32] = pack(rqv * (qpv - qdot * qv));
        dk[i] = pack(rkv * (kpu - kdot * ku)); dk[i + 32] = pack(rkv * (kpv - kdot * kv));
        if ((tpos += step) >= length) tpos -= length;
    }
    __shared__ float buf[HEADS][128];
    buf[head][lane] = qa;      buf[head][lane + 32] = qb;
    buf[head][lane + 64] = ka; buf[head][lane + 96] = kb;
    __syncthreads();
    if (threadIdx.x < 128) {
        float total = 0;
        #pragma unroll
        for (int h = 0; h < HEADS; ++h) total += buf[h][threadIdx.x];
        partials[blockIdx.x * 128 + threadIdx.x] = total;
    }
}
