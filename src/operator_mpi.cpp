#include "operator_mpi.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace poisson {

MpiPoissonSystem::MpiPoissonSystem(const MpiDomain& domain,
                                   Rectangle bounds,
                                   const Variant7Geometry& geometry)
    : domain_(domain),
      epsilon_(0.0),
      inv_hx2_(0.0),
      inv_hy2_(0.0),
      diagonal_(domain.vector_size(), 0.0),
      inverse_diagonal_(domain.vector_size(), 0.0),
      rhs_(domain.vector_size(), 0.0) {

    if (!std::isfinite(bounds.x_min) || !std::isfinite(bounds.x_max) ||
        !std::isfinite(bounds.y_min) || !std::isfinite(bounds.y_max) ||
        bounds.x_min >= bounds.x_max || bounds.y_min >= bounds.y_max) {
        throw std::invalid_argument("Invalid MPI grid bounds");
    }

    const auto& partition = domain_.partition();
    const auto& block = domain_.block();
    const double hx = (bounds.x_max - bounds.x_min) / partition.m;
    const double hy = (bounds.y_max - bounds.y_min) / partition.n;
    const double area = hx * hy;
    const double h = std::max(hx, hy);
    epsilon_ = h * h;
    inv_hx2_ = 1.0 / (hx * hx);
    inv_hy2_ = 1.0 / (hy * hy);
    const double penalty = 1.0 / (epsilon_ * epsilon_);
    const double laplace_diagonal = 2.0 * (inv_hx2_ + inv_hy2_);
    const double sx = std::sin(0.5 * hx) / hx;
    const double sy = std::sin(0.5 * hy) / hy;
    const double sine_laplacian_factor = -4.0 * (sx * sx + sy * sy);

    if (!std::isfinite(area) || area <= 0.0 ||
        !std::isfinite(penalty) || !std::isfinite(laplace_diagonal) ||
        !std::isfinite(sine_laplacian_factor)) {
        throw std::invalid_argument("MPI grid spacing produces invalid coefficients");
    }

    const double half_hx = 0.5 * hx;
    const double half_hy = 0.5 * hy;

    for (int local_j = 1; local_j <= block.ny; ++local_j) {
        const int j = domain_.global_j(local_j);
        const double y = bounds.y_min + j * hy;
        for (int local_i = 1; local_i <= block.nx; ++local_i) {
            const int i = domain_.global_i(local_i);
            const double x = bounds.x_min + i * hx;
            const Rectangle cell{x - half_hx, x + half_hx,
                                 y - half_hy, y + half_hy};
            const double theta = std::clamp(
                geometry.intersection_area(cell) / area, 0.0, 1.0);
            const double d = laplace_diagonal + (1.0 - theta) * penalty;
            const std::size_t k = domain_.index(local_i, local_j);

            diagonal_[k] = d;
            inverse_diagonal_[k] = 1.0 / d;
            rhs_[k] = theta + sine_laplacian_factor * std::sin(x + y);
        }
    }
}

void MpiPoissonSystem::apply(std::vector<double>& input,
                             std::vector<double>& output) const {
    (void)apply_impl(input, output, false);
}

double MpiPoissonSystem::apply_and_dot(std::vector<double>& input,
                                       std::vector<double>& output) const {
    return apply_impl(input, output, true);
}

double MpiPoissonSystem::apply_impl(std::vector<double>& input,
                                    std::vector<double>& output,
                                    bool with_dot) const {
    if (input.size() != vector_size() || output.size() != vector_size()) {
        throw std::invalid_argument("MPI operator: incorrect local vector size");
    }
    if (&input == &output) {
        throw std::invalid_argument("MPI operator: in-place application is not supported");
    }

    domain_.exchange_halo(input);
    std::fill(output.begin(), output.end(), 0.0);

    const auto& block = domain_.block();
    const std::size_t stride = domain_.stride();
    double local_dot = 0.0;

    for (int local_j = 1; local_j <= block.ny; ++local_j) {
        const std::size_t row = static_cast<std::size_t>(local_j) * stride;
        for (int local_i = 1; local_i <= block.nx; ++local_i) {
            const std::size_t k = row + static_cast<std::size_t>(local_i);
            const double value = diagonal_[k] * input[k]
                - inv_hx2_ * (input[k - 1] + input[k + 1])
                - inv_hy2_ * (input[k - stride] + input[k + stride]);
            output[k] = value;
            if (with_dot) {
                local_dot += input[k] * value;
            }
        }
    }
    return local_dot;
}

}
