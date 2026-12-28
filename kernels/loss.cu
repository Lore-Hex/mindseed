// SPDX-License-Identifier: Apache-2.0
// One block per target. Reuse the BF16 logits as gradient storage; keep
// reductions in FP32. No header or libtorch ABI dependency at build time.
template<bool Max>
__device__ __forceinline__ float combine(float x, float y) {
    return Max ? fmaxf(x, y) : x + y;
}

template<bool Max>
__device__ __forceinline__ float reduce(float x) {
    __shared__ float partial[8];
    const int lane = threadIdx.x % 32;
    for (int d = 16; d; d /= 2)
        x = combine<Max>(x, __shfl_down_sync(0xffffffff, x, d));
    if (!lane) partial[threadIdx.x / 32] = x;
    __syncthreads();
    x = partial[lane % 8];
    for (int d = 4; d; d /= 2)
        x = combine<Max>(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}

extern "C" __global__ __launch_bounds__(256)
void ms_loss(unsigned short *logits, const long long *labels, float *loss, float scale) {
    const int row = blockIdx.x;
    const int target = int(labels[row]);
    unsigned short *base = logits + row * 8192;
    if (target < 0 || target >= 8192) {
        if (!threadIdx.x) loss[row] = target == -100 ? 0.f : __uint_as_float(0x7fc00000);
        for (int j = threadIdx.x; j < 8192; j += 256) base[j] = 0;
        return;
    }
#ifdef MS_VECTOR_IO
    // Four 128-bit transactions per thread in each direction. Each group of
    // 256 threads covers 2048 contiguous BF16 elements without a tail.
    const float correct = threadIdx.x ? 0.f : __uint_as_float(unsigned(base[target]) << 16);
    uint4 *packs = reinterpret_cast<uint4 *>(base) + threadIdx.x;
#else
    const float correct = __uint_as_float(unsigned(base[target]) << 16);
#endif
    float x[32];
    float peak = -3.402823466e38f;
#ifdef MS_VECTOR_IO
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint4 p = packs[i * 256];
        unsigned words[] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            x[8*i + 2*k] = __uint_as_float(words[k] << 16);
            x[8*i + 2*k + 1] = __uint_as_float(words[k] & 0xffff0000u);
        }
    }
#endif
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
#ifndef MS_VECTOR_IO
        x[i] = __uint_as_float(unsigned(base[threadIdx.x + i * 256]) << 16);
#endif
        peak = fmaxf(peak, x[i]);
    }
    peak = reduce<true>(peak);
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        x[i] = expf(x[i] - peak);
        sum += x[i];
    }
    sum = reduce<false>(sum);
    if (!threadIdx.x) loss[row] = logf(sum) + (peak - correct);
#ifdef MS_VECTOR_IO
    const float inv = 1.f / sum;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int offset = 8 * (threadIdx.x + i * 256);
        unsigned pairs[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int j = offset + 2*k;
            float a = (x[8*i + 2*k] * inv - float(j == target)) * scale;
            float b = (x[8*i + 2*k + 1] * inv - float(j + 1 == target)) * scale;
            // PTX puts the first operand in the upper half of the pair.
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pairs[k]) : "f"(b), "f"(a));
        }
        packs[i * 256] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
    }
#else
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int j = threadIdx.x + i * 256;
        float grad = (x[i] / sum - float(j == target)) * scale;
        unsigned bits = __float_as_uint(grad);
        base[j] = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
    }
#endif
}
