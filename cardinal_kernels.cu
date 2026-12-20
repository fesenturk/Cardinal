// Decode the stored GGML quantization directly on the device. Accumulate in FP32.
typedef unsigned char byte;
__device__ float half_value(const byte *p) {
    float out;
    unsigned short h = p[0] | (p[1] << 8);
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}
template<int T> __device__ float unpack(const byte *row, int column) {
    constexpr int n = T == 7 || T == 8 ? 32 : 256;
    constexpr int bytes = T == 7 ? 24 : T == 8 ? 34 : T == 12 ? 144 : T == 13 ? 176 : 210;
    const byte *b = row + column / n * bytes;
    int j = column % n;
    if (T == 8) return half_value(b) * ((const signed char *)(b + 2))[j];
    if (T == 7) {
        int lo = (b[8 + j % 16] >> (4 * (j / 16))) & 15;
        int hi = (b[4 + j / 8] >> (j % 8)) & 1;
        return half_value(b) * (lo + 16 * hi) + half_value(b + 2);
    }
    if (T == 14) {
        int lo = (b[(j / 128) * 64 + j % 64] >> (4 * ((j / 64) % 2))) & 15;
        int hi = (b[128 + (j / 128) * 32 + j % 32] >> (2 * ((j / 32) % 4))) & 3;
        return half_value(b + 208) * ((const signed char *)(b + 192))[j / 16] * (lo + 16 * hi - 32);
    }
    int g = j / 32, k = g % 4;
    int scale = g < 4 ? (b[4+k] & 63) : ((b[12+k] & 15) | ((b[4+k] >> 2) & 48));
    int minv = g < 4 ? (b[8+k] & 63) : ((b[12+k] >> 4) | ((b[8+k] >> 2) & 48));
    int lo = (b[(T == 13 ? 48 : 16) + (j / 64) * 32 + j % 32] >> (4 * (g % 2))) & 15;
    if (T == 13) lo += 16 * ((b[16+j%32] >> g) & 1);
    return half_value(b) * scale * lo - half_value(b + 2) * minv;
}
template<int T> __device__ void dequant(const byte *packed, float *out, int rows, int cols, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) out[idx] = unpack<T>(packed + (long long)(idx / cols) * stride, idx % cols);
}
template<int T> __device__ float row_dot(const byte *packed, const float *x, int cols) {
    float sum = 0;
    if constexpr (T == 12 || T == 13 || T == 14) {
        // Each warp consumes a 256-weight K-quant block in eight coalesced reads.
        // The fixed group numbers let NVRTC reuse its scale and packed nibbles.
        constexpr int bytes = T == 12 ? 144 : T == 13 ? 176 : 210;
        const int lane = threadIdx.x & 31;
        int start = 0;
        for (; start + 256 <= cols; start += 256, packed += bytes) {
            #pragma unroll
            for (int group = 0; group < 8; ++group) {
                const int col = group * 32 + lane;
                sum = fmaf(unpack<T>(packed, col), x[start + col], sum);
            }
        }
        for (int col = lane; col < cols - start; col += 32)
            sum = fmaf(unpack<T>(packed, col), x[start + col], sum);
    } else {
        for (int col = threadIdx.x; col < cols; col += 32)
            sum = fmaf(unpack<T>(packed, col), x[col], sum);
    }
    for (int i = 16; i; i >>= 1) sum += __shfl_down_sync(0xffffffff, sum, i);
    return sum;
}
template<int T> __device__ void matvec(const byte *packed, const float *x, float *out,
                                       int rows, int cols, int stride, int batches) {
    int row = blockIdx.x * 4 + threadIdx.y, batch = blockIdx.y;
    if (row >= rows) return;
    float sum = row_dot<T>(packed + ((long long)batch * rows + row) * stride, x + (long long)batch * cols, cols);
    if (threadIdx.x == 0) out[batch * rows + row] = sum;
}
template<int T> __device__ void routed(const byte *packed, const float *x, const int *experts, float *out,
                                       int rows, int cols, int stride, int repeats) {
    int row = blockIdx.x * 4 + threadIdx.y, assignment = blockIdx.y;
    if (row >= rows) return;
    const byte *weights = packed + ((long long)experts[assignment] * rows + row) * stride;
    float sum = row_dot<T>(weights, x + (long long)(assignment / repeats) * cols, cols);
    if (threadIdx.x == 0) out[assignment * rows + row] = sum;
}
#define FUNCTIONS(T) extern "C" __global__ void deq##T(const byte *p,float *o,int r,int c,int s) { dequant<T>(p,o,r,c,s); } \
 extern "C" __global__ void mv##T(const byte *p,const float *x,float *o,int r,int c,int s,int b) { matvec<T>(p,x,o,r,c,s,b); }
FUNCTIONS(7)
FUNCTIONS(8)
FUNCTIONS(12)
FUNCTIONS(13)
FUNCTIONS(14)
#define ROUTED(T) extern "C" __global__ void routed##T(const byte *p,const float *x,const int *e,float *o,int r,int c,int s,int repeat){routed<T>(p,x,e,o,r,c,s,repeat);}
ROUTED(7)
ROUTED(8)
ROUTED(12)
ROUTED(13)
ROUTED(14)

// One thread owns a column of the 128-key recurrent matrix for the entire sequence.
// The calibrated cuBLAS dot on this layout uses two contiguous 64-term FP32 sums.
extern "C" __global__ void delta_scan_128(const float *query, const float *key, const float *value,
        const float *beta, const float *retention, const float *prior, float *last, float *history,
        int steps, int heads, int columns) {
    const int head = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= columns) return;
    float state[128];
    #pragma unroll
    for (int j = 0; j < 128; ++j)
        state[j] = prior[(head * 128 + j) * columns + col];
    for (int step = 0; step < steps; ++step) {
        const int h = step * heads + head;
        const float *k = key + h * 128;
        const float *q = query + h * 128;
        float pred_lo = 0.f, pred_hi = 0.f;
        #pragma unroll
        for (int j = 0; j < 64; ++j) {
            state[j] = __fmul_rn(state[j], retention[h]);
            state[j+64] = __fmul_rn(state[j+64], retention[h]);
            pred_lo = __fmaf_rn(k[j], state[j], pred_lo);
            pred_hi = __fmaf_rn(k[j+64], state[j+64], pred_hi);
        }
        // cuBLAS adds the zero output accumulator in its epilogue, including on underflow.
        const float prediction = __fadd_rn(__fadd_rn(pred_lo, pred_hi), 0.f);
        const float change = __fmul_rn(__fsub_rn(value[h * columns + col], prediction), beta[h]);
        float out_lo = 0.f, out_hi = 0.f;
        #pragma unroll
        for (int j = 0; j < 64; ++j) {
            state[j] = __fadd_rn(state[j], __fmul_rn(k[j], change));
            state[j+64] = __fadd_rn(state[j+64], __fmul_rn(k[j+64], change));
            out_lo = __fmaf_rn(q[j], state[j], out_lo);
            out_hi = __fmaf_rn(q[j+64], state[j+64], out_hi);
        }
        history[h * columns + col] = __fadd_rn(__fadd_rn(out_lo, out_hi), 0.f);
    }
    #pragma unroll
    for (int j = 0; j < 128; ++j)
        last[(head * 128 + j) * columns + col] = state[j];
}

__device__ void store_half(byte *p, float v) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    p[0]=h & 255; p[1]=h >> 8;
}
template<int T> __device__ void transport(byte *matrix, int blocks, float center,
                                         const float *cdf, const float *gain, int count) {
    constexpr int n = T == 7 || T == 8 ? 32 : 256;
    constexpr int size = T==7 ? 24 : T==8 ? 34 : T==12 ? 144 : T==13 ? 176 : 210;
    int i = blockIdx.x * 4 + threadIdx.y;
    if (i>=blocks) return;
    byte *p=matrix+(long long)i*size;
    float ss=0.f;
    for(int j=threadIdx.x;j<n;j+=32) {
        float w=unpack<T>(p,j); ss=fmaf(w,w,ss);
    }
    for(int k=16;k;k>>=1) ss+=__shfl_down_sync(0xffffffff,ss,k);
    if(threadIdx.x==0 && ss>0) {
        float value=logf(sqrtf(ss/n)/center);
        int lo=0,hi=count-1;
        while(hi-lo>1) { int m=(hi+lo)/2; if(cdf[m]<=value)lo=m;else hi=m; }
        float a=fminf(1.f,fmaxf(0.f,(value-cdf[lo])/fmaxf(1.e-8f,cdf[hi]-cdf[lo])));
        float factor=expf((1-a)*gain[lo]+a*gain[hi]);
        int d=T==14?208:0;
        store_half(p+d, half_value(p+d)*factor);
        if(T==7 || T==12 || T==13) store_half(p+2, half_value(p+2)*factor);
    }
}
#define TRANSPORT(T) extern "C" __global__ void transport##T(byte *p,int n,float m,const float *c,const float *g,int k){transport<T>(p,n,m,c,g,k);}
TRANSPORT(7)
TRANSPORT(8)
TRANSPORT(12)
TRANSPORT(13)
TRANSPORT(14)
