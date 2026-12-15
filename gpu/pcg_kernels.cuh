#pragma once
#include <cuda_runtime.h>

namespace poisson_gpu {

struct Sums { double v[4]; };
struct Workspace {
    Sums* first;
    Sums* second;
};

// Each vector uses a one-cell halo, with stride nx+2.
int workspace_size(int nx, int ny);
cudaError_t apply_dot(int nx, int ny, double ax, double ay,
                      const double* diagonal, const double* p, double* q,
                      Workspace work, Sums* host);
cudaError_t update(int nx, int ny, double alpha, const double* x,
                   const double* b, const double* inverse, const double* p,
                   const double* q, double* r, double* z, double* trial,
                   Workspace work, Sums* host);
cudaError_t direction(int nx, int ny, double beta, const double* z, double* p);
}
