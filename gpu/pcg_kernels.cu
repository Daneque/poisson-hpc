#include "pcg_kernels.cuh"
#include <climits>
#include <cmath>
#include <chrono>

namespace poisson_gpu {
namespace {
constexpr int threads = 256;
constexpr int warps = threads / 32;
constexpr int max_blocks = 2048;

bool valid_shape(int nx, int ny) {
    return nx > 0 && ny > 0 && (1LL + nx + 1) * (1LL + ny + 1) <= INT_MAX;
}
int blocks_for(int n) {
    const int blocks = 1 + (n - 1) / threads;
    return blocks < max_blocks ? blocks : max_blocks;
}
__device__ int padded(int t, int nx) {
    return (t / nx + 1) * (nx + 2) + t % nx + 1;
}
template<int K>
__device__ void emit(Sums s, Sums* out) {
    for (int d = 16; d > 0; d >>= 1) {
        #pragma unroll
        for (int k = 0; k < K; ++k)
            s.v[k] += __shfl_down_sync(0xffffffffu, s.v[k], d);
    }
    if ((threadIdx.x & 31) == 0)
        out[blockIdx.x * warps + threadIdx.x / 32] = s;
}
__global__ void apply_kernel(int nx, int n, double ax, double ay,
    const double* diagonal, const double* p, double* q, Sums* out) {
    Sums s = {{0, 0, 0, 0}};
    int stride = nx + 2;
    for (long long t = blockIdx.x * blockDim.x + threadIdx.x; t < n;
         t += gridDim.x * blockDim.x) {
        int k = padded(static_cast<int>(t), nx);
        double value = diagonal[k] * p[k]
            - ax * (p[k-1] + p[k+1])
            - ay * (p[k-stride] + p[k+stride]);
        q[k] = value;
        s.v[0] += p[k] * value;
    }
    emit<1>(s, out);
}
__global__ void update_kernel(int nx, int n, double alpha, const double* x,
    const double* b, const double* inverse, const double* p, const double* q,
    double* r, double* z, double* trial, Sums* out) {
    Sums s = {{0, 0, 0, 0}};
    for (long long t = blockIdx.x * blockDim.x + threadIdx.x; t < n;
         t += gridDim.x * blockDim.x) {
        int k = padded(static_cast<int>(t), nx);
        double step = alpha * p[k];
        double xt = x[k] + step;
        double rt = r[k] - alpha * q[k];
        double zt = inverse[k] * rt;
        trial[k] = xt;
        r[k] = rt;
        z[k] = zt;
        s.v[0] += step * step;
        s.v[1] += rt * zt;
        double bx = b[k] * xt, rx = rt * xt;
        s.v[2] -= 0.5 * (bx + rx);
        s.v[3] += 0.5 * (fabs(bx) + fabs(rx));
    }
    emit<4>(s, out);
}
__global__ void recover_kernel(int nx, int n, const double* x,
    const double* b, const double* inverse, const double* q,
    double* r, double* z, double* p, Sums* out) {
    Sums s = {{0, 0, 0, 0}};
    for (long long t = blockIdx.x * blockDim.x + threadIdx.x; t < n;
         t += gridDim.x * blockDim.x) {
        int k = padded(static_cast<int>(t), nx);
        double rt = b[k] - q[k], zt = inverse[k] * rt;
        r[k] = rt; z[k] = zt; p[k] = zt;
        s.v[0] += rt * zt;
        s.v[1] += rt * rt;
        double bx = b[k] * x[k], rx = rt * x[k];
        s.v[2] -= 0.5 * (bx + rx);
        s.v[3] += 0.5 * (fabs(bx) + fabs(rx));
    }
    emit<4>(s, out);
}
__global__ void residual_kernel(int nx, int n, const double* b,
    const double* q, Sums* out) {
    Sums s = {{0, 0, 0, 0}};
    for (long long t = blockIdx.x * blockDim.x + threadIdx.x; t < n;
         t += gridDim.x * blockDim.x) {
        int k = padded(static_cast<int>(t), nx);
        double rt = b[k] - q[k];
        s.v[0] += rt * rt;
        s.v[1] += rt != 0.0 ? 1.0 : 0.0;
    }
    emit<2>(s, out);
}
__global__ void direction_kernel(int nx, int n, double beta,
    const double* z, double* p) {
    for (long long t = blockIdx.x * blockDim.x + threadIdx.x; t < n;
         t += gridDim.x * blockDim.x) {
        int k = padded(static_cast<int>(t), nx);
        p[k] = z[k] + beta * p[k];
    }
}
template<int K>
__global__ void reduce_kernel(const Sums* in, int n, Sums* out) {
    Sums s = {{0, 0, 0, 0}};
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < n;
         t += gridDim.x * blockDim.x) {
        #pragma unroll
        for (int k = 0; k < K; ++k) s.v[k] += in[t].v[k];
    }
    emit<K>(s, out);
}
template<int K>
__global__ void finish_kernel(const Sums* in, int n, Sums* out) {
    Sums s = {{0, 0, 0, 0}};
    for (int t = threadIdx.x; t < n; t += 32) {
        #pragma unroll
        for (int k = 0; k < K; ++k) s.v[k] += in[t].v[k];
    }
    for (int d = 16; d > 0; d >>= 1) {
        #pragma unroll
        for (int k = 0; k < K; ++k)
            s.v[k] += __shfl_down_sync(0xffffffffu, s.v[k], d);
    }
    if (threadIdx.x == 0) out[0] = s;
}
template<int K>
cudaError_t finish(int blocks, Workspace work, Sums* host) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if(work.timing) { e=cudaEventRecord(work.timing->after_main); if(e!=cudaSuccess)return e; }
    int n = blocks * warps;
    Sums* in = work.first;
    Sums* out = work.second;
    while (n > threads) {
        int b = blocks_for(n);
        reduce_kernel<K><<<b, threads>>>(in, n, out);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        n = b * warps;
        Sums* swap = in; in = out; out = swap;
    }
    finish_kernel<K><<<1, 32>>>(in, n, out);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if(!work.timing) return cudaMemcpy(host, out, sizeof(Sums), cudaMemcpyDeviceToHost);
    auto& t=*work.timing;
    e=cudaEventRecord(t.after_reduce); if(e!=cudaSuccess)return e;
    e=cudaEventSynchronize(t.after_reduce); if(e!=cudaSuccess)return e;
    float a=0, b=0;
    e=cudaEventElapsedTime(&a,t.start,t.after_main); if(e!=cudaSuccess)return e;
    e=cudaEventElapsedTime(&b,t.after_main,t.after_reduce); if(e!=cudaSuccess)return e;
    *t.main_seconds += 0.001*static_cast<double>(a);
    t.reduction_seconds += 0.001*static_cast<double>(b);
    const auto start=std::chrono::steady_clock::now();
    e=cudaMemcpy(host,out,sizeof(Sums),cudaMemcpyDeviceToHost);
    t.scalar_copy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return e;
}
}
int workspace_size(int nx, int ny) {
    return valid_shape(nx, ny) ? blocks_for(nx * ny) * warps : 0;
}
cudaError_t apply_dot(int nx, int ny, double ax, double ay,
    const double* diagonal, const double* p, double* q,
    Workspace work, Sums* host) {
    if (!valid_shape(nx, ny)) return cudaErrorInvalidValue;
    int n = nx * ny, b = blocks_for(n);
    if(work.timing) { const auto e=cudaEventRecord(work.timing->start); if(e!=cudaSuccess)return e; }
    apply_kernel<<<b, threads>>>(nx, n, ax, ay, diagonal, p, q, work.first);
    return finish<1>(b, work, host);
}
cudaError_t update(int nx, int ny, double alpha, const double* x,
    const double* b, const double* inverse, const double* p, const double* q,
    double* r, double* z, double* trial, Workspace work, Sums* host) {
    if (!valid_shape(nx, ny)) return cudaErrorInvalidValue;
    int n = nx * ny, blocks = blocks_for(n);
    if(work.timing) { const auto e=cudaEventRecord(work.timing->start); if(e!=cudaSuccess)return e; }
    update_kernel<<<blocks, threads>>>(nx, n, alpha, x, b, inverse, p, q, r, z,
        trial, work.first);
    return finish<4>(blocks, work, host);
}
cudaError_t recover(int nx, int ny, const double* x, const double* b,
    const double* inverse, const double* q, double* r, double* z, double* p,
    Workspace work, Sums* host) {
    if (!valid_shape(nx, ny)) return cudaErrorInvalidValue;
    int n = nx * ny, blocks = blocks_for(n);
    if(work.timing) { const auto e=cudaEventRecord(work.timing->start); if(e!=cudaSuccess)return e; }
    recover_kernel<<<blocks, threads>>>(nx, n, x, b, inverse, q, r, z, p, work.first);
    return finish<4>(blocks, work, host);
}
cudaError_t residual(int nx, int ny, const double* b, const double* q,
    Workspace work, Sums* host) {
    if (!valid_shape(nx, ny)) return cudaErrorInvalidValue;
    int n = nx * ny, blocks = blocks_for(n);
    if(work.timing) { const auto e=cudaEventRecord(work.timing->start); if(e!=cudaSuccess)return e; }
    residual_kernel<<<blocks, threads>>>(nx, n, b, q, work.first);
    return finish<2>(blocks, work, host);
}
cudaError_t direction(int nx, int ny, double beta, const double* z, double* p) {
    if (!valid_shape(nx, ny)) return cudaErrorInvalidValue;
    int n = nx * ny;
    direction_kernel<<<blocks_for(n), threads>>>(nx, n, beta, z, p);
    return cudaGetLastError();
}
}
