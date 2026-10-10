
#include "pcg.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace poisson {
namespace {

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
    if (!(rho > 0.0) || !std::isfinite(rho)) {
        throw std::runtime_error("PCG breakdown: invalid preconditioned residual");
    }
    return rho;
}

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

}

PCGResult solve_pcg_serial(const PoissonSystem& system,
                           const std::vector<double>& rhs,
                           const PCGOptions& options) {
    if (!(options.relative_tolerance > 0.0) ||
        !std::isfinite(options.relative_tolerance) ||
        options.max_iterations == 0) {
        throw std::invalid_argument("PCG: invalid tolerance or iteration limit");
    }
    validate_rhs(system, rhs);

    PCGResult result;
    result.solution.assign(system.vector_size(), 0.0);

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
        // Zero rhs and zero initial guess give an exact solution.
        result.converged = true;
        return result;
    }

    double rho = apply_jacobi(system, r, z);
    p = z;
    const std::size_t stride = system.stride();

    for (std::size_t iter = 0; iter < options.max_iterations; ++iter) {
        system.apply_serial(p, q);
        const double curvature = dot_interior(system, p, q);
        if (!(curvature > 0.0) || !std::isfinite(curvature)) {
            throw std::runtime_error("PCG breakdown: non-positive curvature");
        }
        const double alpha = rho / curvature;
        if (!(alpha > 0.0) || !std::isfinite(alpha)) {
            throw std::runtime_error("PCG breakdown: invalid step length");
        }

        double residual_squared_norm = 0.0;
        for (int j = 1; j < system.n(); ++j) {
            const std::size_t row = static_cast<std::size_t>(j) * stride;
            for (int i = 1; i < system.m(); ++i) {
                const std::size_t k = row + static_cast<std::size_t>(i);
                result.solution[k] += alpha * p[k];
                r[k] -= alpha * q[k];
                residual_squared_norm += r[k] * r[k];
            }
        }
        if (!std::isfinite(residual_squared_norm)) {
            throw std::runtime_error("PCG breakdown: non-finite recursive residual");
        }
        result.iterations = iter + 1;

        if (std::sqrt(residual_squared_norm) / initial_norm <= options.relative_tolerance) {
            // Verify convergence against the true residual b - A*x.
            const double true_norm = recompute_residual(
                system, rhs, result.solution, q, r);
            result.final_residual_norm = true_norm;
            result.relative_residual = true_norm / initial_norm;
            if (result.relative_residual <= options.relative_tolerance) {
                result.converged = true;
                return result;
            }

            // Recursive residual drifted: restart with the true residual.
            // This preserves the validity of the next PCG search direction.
            rho = apply_jacobi(system, r, z);
            p = z;
            continue;
        }

        const double rho_next = apply_jacobi(system, r, z);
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

    // Iteration limit reached: report TRUE residual, not the recurrence estimate.
    result.final_residual_norm = recompute_residual(
        system, rhs, result.solution, q, r);
    result.relative_residual = result.final_residual_norm / initial_norm;
    result.converged = result.relative_residual <= options.relative_tolerance;
    return result;
}

PCGResult solve_pcg_serial(const PoissonSystem& system,
                           const PCGOptions& options) {
    return solve_pcg_serial(system, system.rhs(), options);
}

}
