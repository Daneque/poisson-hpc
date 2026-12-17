#pragma once
#include <cuda_runtime.h>

namespace poisson_gpu {

struct Sums { double v[4]; };
struct KernelTiming {
    cudaEvent_t start, after_main, after_reduce;
    double* main_seconds;
    double reduction_seconds, scalar_copy_seconds;
};
struct Workspace {
    Sums* first;
    Sums* second;
    KernelTiming* timing;
    Workspace(Sums* a = nullptr, Sums* b = nullptr, KernelTiming* t = nullptr): first(a), second(b), timing(t) {}
};

int workspace_size(int nx, int ny);
cudaError_t apply_dot(int nx, int ny, double ax, double ay,
                      const double* diagonal, const double* p, double* q,
                      Workspace work, Sums* host);
cudaError_t update(int nx, int ny, double alpha, const double* x,
                   const double* b, const double* inverse, const double* p,
                   const double* q, double* r, double* z, double* trial,
                   Workspace work, Sums* host);
cudaError_t recover(int nx, int ny, const double* x, const double* b,
                    const double* inverse, const double* q, double* r,
                    double* z, double* p, Workspace work, Sums* host);
cudaError_t residual(int nx, int ny, const double* b, const double* q,
                     Workspace work, Sums* host);
cudaError_t direction(int nx, int ny, double beta, const double* z, double* p);
}
