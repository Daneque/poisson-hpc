#include "pcg.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace poisson {
namespace {

// All algebraic operations deliberately ignore the boundary storage slots.
double dot_interior(const PoissonSystem& system,
                    const std::vector<double>& a,
                    const std::vector<double>& b) {
    double sum = 0.0;
    const std::size_t stride = system.stride();
    for (int j = 1; j < system.n(); ++j) {
        const std::size_t row = static_cast<std::size_t>(j) * stride;
        for (int i = 1; i < system.m(); ++i) {
            const std::size_t k = row + static_cast<std::size_t>(i);
            sum += a[k] * b[k];
        }
    }
    return sum;
}

// z = M^{-1} r, where M = diag(A); returns rho = r^T z.
double apply_jacobi(const PoissonSystem& system,
                    const std::vector<double>& r,
                    std::vector<double>& z) {
    const auto& inverse_diagonal = system.inverse_diagonal();
    const std::size_t stride = system.stride();
    double rho = 0.0;

    for (int j = 1; j < system.n(); ++j) {
        const std::size_t row = static_cast<std::size_t>(j) * stride;
        for (int i = 1; i < system.m(); ++i) {
            const std::size_t k = row + static_cast<std::size_t>(i);
            z[k] = inverse_diagonal[k] * r[k];
            rho += r[k] * z[k];
        }
    }
    if (rho < 0.0 || !std::isfinite(rho)) {
        throw std::runtime_error("PCG breakdown: invalid preconditioned residual");
    }
    return rho;
}

// Compute the TRUE (not recursively updated) residual and store it in r.
double recompute_residual(const PoissonSystem& system,
                          const std::vector<double>& rhs,
                          const std::vector<double>& x,
                          std::vector<double>& ax,
                          std::vector<double>& r) {
    system.apply_serial(x, ax);
    const std::size_t stride = system.stride();
    double squared_norm = 0.0;

    for (int j = 1; j < system.n(); ++j) {
        const std::size_t row = static_cast<std::size_t>(j) * stride;
        for (int i = 1; i < system.m(); ++i) {
            const std::size_t k = row + static_cast<std::size_t>(i);
            r[k] = rhs[k] - ax[k];
            squared_norm += r[k] * r[k];
        }
    }
    if (!std::isfinite(squared_norm)) {
        throw std::runtime_error("PCG breakdown: non-finite true residual");
    }
    return std::sqrt(squared_norm);
}

void validate_rhs(const PoissonSystem& system,
                  const std::vector<double>& rhs) {
    if (rhs.size() != system.vector_size()) {
        throw std::invalid_argument("PCG: incorrect right-hand-side size");
    }
    const std::size_t stride = system.stride();
    for (int j = 0; j <= system.n(); ++j) {
        const std::size_t row = static_cast<std::size_t>(j) * stride;
        for (int i = 0; i <= system.m(); ++i) {
            const double value = rhs[row + static_cast<std::size_t>(i)];
            if (!std::isfinite(value)) {
                throw std::invalid_argument("PCG: right-hand side contains NaN or infinity");
            }
            if ((i == 0 || i == system.m() || j == 0 || j == system.n()) && value != 0.0) {
                throw std::invalid_argument("PCG: right-hand side must be zero on the outer boundary");
            }
        }
    }
}

} // namespace

PCGResult solve_pcg_serial(const PoissonSystem& system,
                           const std::vector<double>& rhs,
                           const PCGOptions& options) {
    if (!(options.update_tolerance > 0.0) ||
        !std::isfinite(options.update_tolerance) ||
        options.max_iterations == 0) {
        throw std::invalid_argument("PCG: invalid tolerance or iteration limit");
    }
    validate_rhs(system, rhs);

    PCGResult result;
    result.solution.assign(system.vector_size(), 0.0);
    const std::size_t unknowns =
        static_cast<std::size_t>(system.m() - 1) * (system.n() - 1);
    result.iteration_limit = std::min(options.max_iterations, unknowns);
    const double cell_area = 1.0 /
        std::sqrt(system.inv_hx2() * system.inv_hy2());

    // Initial guess x = 0: r = rhs - A*x = rhs.
    std::vector<double> r(rhs);
    std::vector<double> z(system.vector_size(), 0.0);
    std::vector<double> p(system.vector_size(), 0.0);
    std::vector<double> q(system.vector_size(), 0.0);

    const double initial_squared_norm = dot_interior(system, r, r);
    if (!std::isfinite(initial_squared_norm)) {
        throw std::invalid_argument("PCG: non-finite right-hand-side norm");
    }
    const double initial_norm = std::sqrt(initial_squared_norm);
    result.initial_residual_norm = initial_norm;

    if (initial_norm == 0.0) {
        // A squared norm may underflow even for a nonzero RHS.
        if (std::any_of(rhs.begin(), rhs.end(), [](double v) { return v != 0.0; })) {
            throw std::runtime_error("PCG breakdown: initial residual norm underflow");
        }
        result.converged = true;
        result.stop_reason = StopReason::ExactSolution;
        return result;
    }

    double rho = apply_jacobi(system, r, z);
    if (rho == 0.0) {
        throw std::runtime_error("PCG breakdown: zero initial rho with nonzero RHS");
    }
    bool verify_exact = false;
    p = z;
    const std::size_t stride = system.stride();

    for (std::size_t iter = 0; iter < result.iteration_limit; ++iter) {
        const double curvature = system.apply_serial_and_dot(p, q);
        if (!(curvature > 0.0) || !std::isfinite(curvature)) {
            throw std::runtime_error("PCG breakdown: non-positive curvature");
        }
        const double alpha = rho / curvature;
        if (!(alpha > 0.0) || !std::isfinite(alpha)) {
            throw std::runtime_error("PCG breakdown: invalid step length");
        }

        // Update x and recursive residual r in one traversal.
        double update_squared_norm = 0.0;
        for (int j = 1; j < system.n(); ++j) {
            const std::size_t row = static_cast<std::size_t>(j) * stride;
            for (int i = 1; i < system.m(); ++i) {
                const std::size_t k = row + static_cast<std::size_t>(i);
                const double step = alpha * p[k];
                result.solution[k] += step;
                r[k] -= alpha * q[k];
                update_squared_norm += step * step;
            }
        }
        if (!std::isfinite(update_squared_norm)) {
            throw std::runtime_error("PCG breakdown: non-finite update norm");
        }
        result.iterations = iter + 1;
        result.final_update_norm_e = std::sqrt(cell_area * update_squared_norm);

        if (result.final_update_norm_e < options.update_tolerance) {
            result.converged = true;
            result.stop_reason = StopReason::UpdateTolerance;
            break;
        }

        const double rho_next = apply_jacobi(system, r, z);
        if (rho_next == 0.0) {
            // Do not divide by zero on the next step. Confirm at exit,
            // even if this was the last permitted iteration.
            verify_exact = true;
            break;
        }
        if (result.iterations >= result.iteration_limit) break;
        const double beta = rho_next / rho;
        if (!std::isfinite(beta) || beta < 0.0) {
            throw std::runtime_error("PCG breakdown: invalid beta");
        }
        for (int j = 1; j < system.n(); ++j) {
            const std::size_t row = static_cast<std::size_t>(j) * stride;
            for (int i = 1; i < system.m(); ++i) {
                const std::size_t k = row + static_cast<std::size_t>(i);
                p[k] = z[k] + beta * p[k];
            }
        }
        rho = rho_next;
    }

    // Reuse the usual exit diagnostic to confirm a candidate exact solution.
    // A nonzero residual whose squared norm underflows is not exact.
    result.final_residual_norm = recompute_residual(
        system, rhs, result.solution, q, r);
    result.relative_residual = result.final_residual_norm / initial_norm;
    if (verify_exact) {
        if (std::any_of(r.begin(), r.end(), [](double v) { return v != 0.0; })) {
            throw std::runtime_error("PCG breakdown: zero rho with nonzero true residual");
        }
        result.converged = true;
        result.stop_reason = StopReason::ExactSolution;
    }
    return result;
}

PCGResult solve_pcg_serial(const PoissonSystem& system,
                           const PCGOptions& options) {
    return solve_pcg_serial(system, system.rhs(), options);
}

} // namespace poisson
