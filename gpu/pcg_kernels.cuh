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
// Rebuild r=b-Ax, z=D^-1 r and p=z. Sums: rho, ||r||^2, J, scale.
cudaError_t recover(int nx, int ny, const double* x, const double* b,
                    const double* inverse, const double* q, double* r,
                    double* z, double* p, Workspace work, Sums* host);
// Sums: ||b-Ax||^2 and the count of nonzero residual components.
cudaError_t residual(int nx, int ny, const double* b, const double* q,
                     Workspace work, Sums* host);
cudaError_t direction(int nx, int ny, double beta, const double* z, double* p);
}
