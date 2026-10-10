#include "pcg_omp.hpp"
#include "operator_omp.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace poisson {
namespace {

double validate_rhs_and_norm(const PoissonSystem& system,
                             const std::vector<double>& rhs) {
    if (rhs.size() != system.vector_size()) {
        throw std::invalid_argument("OpenMP PCG: incorrect RHS size");
    }
    double squared_norm = 0.0;
    for (int j = 0; j <= system.n(); ++j) {
        const std::size_t row = static_cast<std::size_t>(j) * system.stride();
        for (int i = 0; i <= system.m(); ++i) {
            const double value = rhs[row + static_cast<std::size_t>(i)];
            if (!std::isfinite(value)) {
                throw std::invalid_argument("OpenMP PCG: RHS has non-finite values");
            }
            if (i == 0 || j == 0 || i == system.m() || j == system.n()) {
                if (value != 0.0) {
                    throw std::invalid_argument("OpenMP PCG: RHS boundary must be zero");
                }
            } else {
                squared_norm += value * value;
            }
        }
    }
    if (!std::isfinite(squared_norm)) {
        throw std::invalid_argument("OpenMP PCG: RHS norm overflow");
    }
    return std::sqrt(squared_norm);
}

} // namespace

PCGResult solve_pcg_omp(const PoissonSystem& system,
                        const std::vector<double>& rhs,
                        const PCGOptions& options) {
    if (!(options.relative_tolerance > 0.0) ||
        !std::isfinite(options.relative_tolerance) ||
        options.max_iterations == 0) {
        throw std::invalid_argument("OpenMP PCG: invalid options");
    }

    const double initial_norm = validate_rhs_and_norm(system, rhs);
    PCGResult result;
    result.solution.assign(system.vector_size(), 0.0);
    result.initial_residual_norm = initial_norm;

    if (initial_norm == 0.0) {
        result.converged = true;
        return result;
    }

    // All boundary positions are initialized to zero and never modified.
    // Input and output buffers remain separate for every stencil evaluation.
    std::vector<double> r(rhs);
    std::vector<double> z(system.vector_size(), 0.0);
    std::vector<double> p(system.vector_size(), 0.0);
    std::vector<double> q(system.vector_size(), 0.0);

    const auto& inv_diag = system.inverse_diagonal();
    const std::size_t stride = system.stride();

    double rho = 0.0;
    double next_rho = 0.0;
    double curvature = 0.0;
    double residual_squared = 0.0;
    double true_squared = 0.0;
    double alpha = 0.0;
    double beta = 0.0;

    bool stop = false;
    bool candidate = false;
    bool need_final_residual = false;
    int breakdown = 0;

    // Only ONE OpenMP team for the entire iterative solve.
    // Worksharing constructs have implicit barriers unless stated otherwise.
    #pragma omp parallel default(none) \
        shared(system, rhs, options, result, r, z, p, q, inv_diag, stride, \
               initial_norm, rho, next_rho, curvature, residual_squared, \
               true_squared, alpha, beta, stop, candidate, \
               need_final_residual, breakdown)
    {
        // Initialization: z = M^-1*r, p=z, rho=r^T*z (one fused pass).
        #pragma omp for schedule(static) reduction(+:rho)
        for (int j = 1; j < system.n(); ++j) {
            const std::size_t row = static_cast<std::size_t>(j) * stride;
            for (int i = 1; i < system.m(); ++i) {
                const std::size_t k = row + static_cast<std::size_t>(i);
                z[k] = inv_diag[k] * r[k];
                p[k] = z[k];
                rho += r[k] * z[k];
            }
        }
        #pragma omp single
        {
            if (!(rho > 0.0) || !std::isfinite(rho)) {
                breakdown = 1;
                stop = true;
            }
        }

        while (!stop) {
            #pragma omp single
            { curvature = 0.0; }

            // q=A*p and curvature=p^T*q in a SINGLE memory traversal.
            apply_operator_and_dot_omp_for(system, p, q, curvature);

            #pragma omp single
            {
                if (!(curvature > 0.0) || !std::isfinite(curvature)) {
                    breakdown = 2;
                    stop = true;
                } else {
                    alpha = rho / curvature;
                    if (!(alpha > 0.0) || !std::isfinite(alpha)) {
                        breakdown = 3;
                        stop = true;
                    }
                }
                residual_squared = 0.0;
            }
            if (stop) break;

            // Fuse x/r updates with recursive residual norm.
            #pragma omp for schedule(static) reduction(+:residual_squared)
            for (int j = 1; j < system.n(); ++j) {
                const std::size_t row = static_cast<std::size_t>(j) * stride;
                for (int i = 1; i < system.m(); ++i) {
                    const std::size_t k = row + static_cast<std::size_t>(i);
                    result.solution[k] += alpha * p[k];
                    r[k] -= alpha * q[k];
                    residual_squared += r[k] * r[k];
                }
            }
            #pragma omp single
            {
                ++result.iterations;
                if (!std::isfinite(residual_squared)) {
                    breakdown = 4;
                    stop = true;
                } else {
                    candidate = std::sqrt(residual_squared) / initial_norm
                                <= options.relative_tolerance;
                    if (!candidate && result.iterations >= options.max_iterations) {
                        stop = true;
                    }
                }
            }
            if (stop) break;

            if (candidate) {
                #pragma omp single
                { true_squared = 0.0; }

                // Verify against TRUE b-A*x; rebuild r if the recursive
                // residual has drifted.
                apply_operator_omp_for(system, result.solution, q);
                #pragma omp for schedule(static) reduction(+:true_squared)
                for (int j = 1; j < system.n(); ++j) {
                    const std::size_t row = static_cast<std::size_t>(j) * stride;
                    for (int i = 1; i < system.m(); ++i) {
                        const std::size_t k = row + static_cast<std::size_t>(i);
                        r[k] = rhs[k] - q[k];
                        true_squared += r[k] * r[k];
                    }
                }
                #pragma omp single
                {
                    if (!std::isfinite(true_squared)) {
                        breakdown = 5;
                        stop = true;
                    } else {
                        result.final_residual_norm = std::sqrt(true_squared);
                        result.relative_residual =
                            result.final_residual_norm / initial_norm;
                        if (result.relative_residual <= options.relative_tolerance) {
                            result.converged = true;
                            stop = true;
                        } else if (result.iterations >= options.max_iterations) {
                            stop = true;
                        }
                    }
                }
                if (stop) break;
            }

            #pragma omp single
            { next_rho = 0.0; }
            // z=M^-1*r and rho_next=r^T*z in one pass.
            #pragma omp for schedule(static) reduction(+:next_rho)
            for (int j = 1; j < system.n(); ++j) {
                const std::size_t row = static_cast<std::size_t>(j) * stride;
                for (int i = 1; i < system.m(); ++i) {
                    const std::size_t k = row + static_cast<std::size_t>(i);
                    z[k] = inv_diag[k] * r[k];
                    next_rho += r[k] * z[k];
                }
            }
            #pragma omp single
            {
                if (!(next_rho > 0.0) || !std::isfinite(next_rho)) {
                    breakdown = 6;
                    stop = true;
                } else {
                    // A true-residual correction triggers a CG restart;
                    // otherwise preserve conjugacy via beta.
                    beta = candidate ? 0.0 : (next_rho / rho);
                    if (!(beta >= 0.0) || !std::isfinite(beta)) {
                        breakdown = 7;
                        stop = true;
                    } else {
                        rho = next_rho;
                    }
                }
            }
            if (stop) break;

            #pragma omp for schedule(static)
            for (int j = 1; j < system.n(); ++j) {
                const std::size_t row = static_cast<std::size_t>(j) * stride;
                for (int i = 1; i < system.m(); ++i) {
                    const std::size_t k = row + static_cast<std::size_t>(i);
                    p[k] = z[k] + beta * p[k];
                }
            }
        }

        // Compute true residual once on the stopping path, without
        // opening another parallel region. On a successfully verified exit
        // the latest true norm is already stored in result.
        #pragma omp single
        {
            need_final_residual = (breakdown == 0 && !result.converged);
            true_squared = 0.0;
        }
        if (need_final_residual) {
            apply_operator_omp_for(system, result.solution, q);
            #pragma omp for schedule(static) reduction(+:true_squared)
            for (int j = 1; j < system.n(); ++j) {
                const std::size_t row = static_cast<std::size_t>(j) * stride;
                for (int i = 1; i < system.m(); ++i) {
                    const std::size_t k = row + static_cast<std::size_t>(i);
                    const double delta = rhs[k] - q[k];
                    true_squared += delta * delta;
                }
            }
            #pragma omp single
            {
                if (!std::isfinite(true_squared)) {
                    breakdown = 8;
                } else {
                    result.final_residual_norm = std::sqrt(true_squared);
                    result.relative_residual =
                        result.final_residual_norm / initial_norm;
                    result.converged =
                        result.relative_residual <= options.relative_tolerance;
                }
            }
        }
    } // single persistent parallel region

    // Throwing inside an OpenMP structured block would be unsafe.
    if (breakdown != 0) {
        throw std::runtime_error("OpenMP PCG breakdown at stage " +
                                 std::to_string(breakdown));
    }
    return result;
}

PCGResult solve_pcg_omp(const PoissonSystem& system,
                        const PCGOptions& options) {
    return solve_pcg_omp(system, system.rhs(), options);
}

} // namespace poisson
