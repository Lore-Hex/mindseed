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
    const float correct = __uint_as_float(unsigned(base[target]) << 16);
    float x[32];
    float peak = -3.402823466e38f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        x[i] = __uint_as_float(unsigned(base[threadIdx.x + i * 256]) << 16);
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
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int j = threadIdx.x + i * 256;
        float grad = (x[i] / sum - float(j == target)) * scale;
        unsigned bits = __float_as_uint(grad);
        base[j] = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
    }
}
