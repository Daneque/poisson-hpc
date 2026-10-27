
#include "operator.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace poisson {

PoissonSystem::PoissonSystem(const Grid& grid)
    : m_(grid.m()),
      n_(grid.n()),
      stride_(grid.stride()),
      vector_size_(grid.fractions().size()),
      epsilon_(0.0),
      inv_hx2_(1.0 / (grid.hx() * grid.hx())),
      inv_hy2_(1.0 / (grid.hy() * grid.hy())),
      diagonal_(vector_size_, 0.0),
      inverse_diagonal_(vector_size_, 0.0),
      rhs_(vector_size_, 0.0) {

    const double h = std::max(grid.hx(), grid.hy());
    epsilon_ = h * h;

    const double penalty = 1.0 / (epsilon_ * epsilon_);
    const double laplace_diagonal = 2.0 * (inv_hx2_ + inv_hy2_);

    // Exact eigenvalue of the discrete Laplacian on sin(x+y).
    // Using sin(h/2) avoids cancellation in cos(h)-1 for small h.
    const double sx = std::sin(0.5 * grid.hx()) / grid.hx();
    const double sy = std::sin(0.5 * grid.hy()) / grid.hy();

    const double sine_laplacian_factor =
        -4.0 * (sx * sx + sy * sy);

    if (!std::isfinite(penalty) ||
        !std::isfinite(laplace_diagonal) ||
        !std::isfinite(sine_laplacian_factor)) {

        throw std::invalid_argument(
            "Grid spacing produces invalid coefficients"
        );
    }

    const auto& fraction = grid.fractions();

    // Construct diagonal, inverse diagonal and right-hand side.
    for (int j = 1; j < n_; ++j) {
        const double yj = grid.y(j);
        const std::size_t row =
            static_cast<std::size_t>(j) * stride_;

        for (int i = 1; i < m_; ++i) {
            const std::size_t k =
                row + static_cast<std::size_t>(i);

            const double theta = fraction[k];
            const double q = (1.0 - theta) * penalty;
            const double d = laplace_diagonal + q;

            diagonal_[k] = d;
            inverse_diagonal_[k] = 1.0 / d;

            // F_ij = theta_ij because f(x,y) = 1.
            // For s = v-v0:
            // A*s = F + Delta_h(v0).
            rhs_[k] = theta +
                sine_laplacian_factor *
                std::sin(grid.x(i) + yj);
        }
    }
}

void PoissonSystem::apply_serial(
    const std::vector<double>& input,
    std::vector<double>& output
) const {

    if (input.size() != vector_size_ ||
        output.size() != vector_size_) {

        throw std::invalid_argument(
            "apply_serial: incorrect vector size"
        );
    }

    if (&input == &output) {
        throw std::invalid_argument(
            "apply_serial: in-place application is not supported"
        );
    }

    // Boundary values are not unknowns.
    // Keep output boundary exactly zero.

    // Bottom boundary.
    std::fill(
        output.begin(),
        output.begin() + stride_,
        0.0
    );

    // Top boundary.
    std::fill(
        output.end() - stride_,
        output.end(),
        0.0
    );

    // Left and right boundaries.
    for (int j = 1; j < n_; ++j) {
        const std::size_t row =
            static_cast<std::size_t>(j) * stride_;

        output[row] = 0.0;
        output[row + static_cast<std::size_t>(m_)] = 0.0;
    }

    // Apply matrix-free five-point stencil.
    // The input boundary must already be zero.
    for (int j = 1; j < n_; ++j) {
        const std::size_t row =
            static_cast<std::size_t>(j) * stride_;

        for (int i = 1; i < m_; ++i) {
            const std::size_t k =
                row + static_cast<std::size_t>(i);

            output[k] =
                  diagonal_[k] * input[k]
                - inv_hx2_ * (
                    input[k - 1] +
                    input[k + 1]
                )
                - inv_hy2_ * (
                    input[k - stride_] +
                    input[k + stride_]
                );
        }
    }
}


double PoissonSystem::apply_serial_and_dot(
    const std::vector<double>& input,
    std::vector<double>& output
) const {
    if (input.size() != vector_size_ || output.size() != vector_size_) {
        throw std::invalid_argument("apply_serial_and_dot: incorrect vector size");
    }
    if (&input == &output) {
        throw std::invalid_argument("apply_serial_and_dot: in-place application is not supported");
    }

    std::fill(output.begin(), output.begin() + stride_, 0.0);
    std::fill(output.end() - stride_, output.end(), 0.0);

    double curvature = 0.0;
    for (int j = 1; j < n_; ++j) {
        const std::size_t row = static_cast<std::size_t>(j) * stride_;
        output[row] = 0.0;
        output[row + static_cast<std::size_t>(m_)] = 0.0;
        for (int i = 1; i < m_; ++i) {
            const std::size_t k = row + static_cast<std::size_t>(i);
            const double value = diagonal_[k] * input[k]
                - inv_hx2_ * (input[k - 1] + input[k + 1])
                - inv_hy2_ * (input[k - stride_] + input[k + stride_]);
            output[k] = value;
            curvature += input[k] * value;
        }
    }
    return curvature;
}

}
