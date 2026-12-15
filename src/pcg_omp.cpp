#include "pcg_omp.hpp"
#include "operator_omp.hpp"
#include "pcg_functional.hpp"

#include <algorithm>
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
    if (!(options.update_tolerance > 0.0) ||
        !std::isfinite(options.update_tolerance) ||
        options.max_iterations == 0 ||
        (options.test_reverse_step_at && !options.functional_control)) {
        throw std::invalid_argument("OpenMP PCG: invalid options");
    }

    const double initial_norm = validate_rhs_and_norm(system, rhs);
    PCGResult result;
    result.solution.assign(system.vector_size(), 0.0);
    result.initial_residual_norm = initial_norm;
    const std::size_t unknowns =
        static_cast<std::size_t>(system.m() - 1) * (system.n() - 1);
    result.iteration_limit = std::min(options.max_iterations, unknowns);
    const double cell_area =
        1.0 / std::sqrt(system.inv_hx2() * system.inv_hy2());

    if (initial_norm == 0.0) {
        if (std::any_of(rhs.begin(), rhs.end(), [](double v) { return v != 0.0; })) {
            throw std::runtime_error("OpenMP PCG breakdown: initial residual norm underflow");
        }
        result.converged = true;
        result.stop_reason = StopReason::ExactSolution;
        return result;
    }

    // Boundary positions are initialized to zero and remain zero.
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
    double update_squared = 0.0;
    double true_squared = 0.0;
    double alpha = 0.0;
    double beta = 0.0;

    const bool control = options.functional_control;
    const double growth_tolerance = detail::functional_relative_tolerance(unknowns);
    std::vector<double> candidate(control ? system.vector_size() : 0, 0.0);
    detail::FunctionalValue<double> previous{};
    double functional = 0.0, functional_scale = 0.0;
    bool rejected = false;
    bool stop = false;
    bool need_final_residual = false;
    bool verify_exact = false;
    int true_nonzero = 0;
    int breakdown = 0;

    // Only ONE OpenMP team for the entire iterative solve.
    // Worksharing constructs have implicit barriers unless stated otherwise.
    #pragma omp parallel default(none) \
        shared(system, rhs, options, result, r, z, p, q, inv_diag, stride, \
               initial_norm, cell_area, rho, next_rho, curvature, update_squared, \
               true_squared, alpha, beta, stop, \
               need_final_residual, verify_exact, true_nonzero, breakdown, control, candidate, \
               previous, functional, functional_scale, rejected, growth_tolerance)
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
                if (options.test_reverse_step_at == result.iterations + 1) alpha = -alpha;
                update_squared = 0.0;
                next_rho = 0.0;
                functional = functional_scale = 0.0;
                rejected = false;
            }
            if (stop) break;

            // Candidate buffer is swapped only after every thread completes the update.
            // Fuse the monitor and Jacobi with the existing update traversal.
            auto& trial = control ? candidate : result.solution;
            #pragma omp for schedule(static) reduction(+:update_squared,next_rho,functional,functional_scale)
            for (int j = 1; j < system.n(); ++j) {
                const std::size_t row = static_cast<std::size_t>(j) * stride;
                for (int i = 1; i < system.m(); ++i) {
                    const std::size_t k = row + static_cast<std::size_t>(i);
                    const double step = alpha * p[k];
                    trial[k] = result.solution[k] + step;
                    r[k] -= alpha * q[k];
                    update_squared += step * step;
                    z[k] = inv_diag[k] * r[k];
                    next_rho += r[k] * z[k];
                    if (control) detail::accumulate_recursive(rhs[k], r[k], trial[k],
                        functional, functional_scale);
                }
            }
            #pragma omp single
            {
                ++result.iterations;
                if (!std::isfinite(update_squared)) {
                    breakdown = 4;
                    stop = true;
                } else if (control) {
                    const detail::FunctionalValue<double> current{functional, functional_scale};
                    if (!detail::valid_functional(current)) {
                        breakdown = 10;
                        stop = true;
                    } else if (detail::significant_growth(previous, current, growth_tolerance)) {
                        ++result.functional_checks;
                        rejected = true;
                        ++result.functional_rejections;
                        if (result.iterations >= result.iteration_limit) stop = true;
                        rho = functional = functional_scale = 0.0;
                    }
                    if (!stop && !rejected) {
                        result.solution.swap(candidate);
                        previous = current;
                    }
                }
                if (!stop && !rejected) {
                    ++result.accepted_iterations;
                    result.final_update_norm_e = std::sqrt(cell_area * update_squared);
                    if (result.final_update_norm_e < options.update_tolerance) {
                        result.converged = true;
                        result.stop_reason = StopReason::UpdateTolerance;
                        stop = true;
                    }
                }
                if (!stop && !rejected) {
                    if (next_rho < 0.0 || !std::isfinite(next_rho)) {
                        breakdown = 6;
                        stop = true;
                    } else if (next_rho == 0.0) {
                        verify_exact = true;
                        stop = true;
                    } else if (result.iterations >= result.iteration_limit) {
                        stop = true;
                    } else {
                        beta = next_rho / rho;
                        if (!(beta >= 0.0) || !std::isfinite(beta)) {
                            breakdown = 7;
                            stop = true;
                        } else {
                            rho = next_rho;
                        }
                    }
                }
            }
            if (stop) break;
            if (rejected) {
                // Roll back by retaining the accepted buffer. Reset the residual,
                // Jacobi direction and monitor baseline in one parallel pass.
                apply_operator_omp_for(system, result.solution, q);
                #pragma omp for schedule(static) reduction(+:rho,functional,functional_scale)
                for (int j = 1; j < system.n(); ++j) {
                    const auto row = static_cast<std::size_t>(j)*stride;
                    for (int i = 1; i < system.m(); ++i) {
                        const auto k = row + static_cast<std::size_t>(i);
                        r[k] = rhs[k] - q[k];
                        z[k] = inv_diag[k] * r[k];
                        p[k] = z[k];
                        rho += r[k] * z[k];
                        detail::accumulate_recursive(rhs[k], r[k], result.solution[k],
                            functional, functional_scale);
                    }
                }
                #pragma omp single
                {
                    previous = {functional, functional_scale};
                    if (rho < 0.0 || !std::isfinite(rho) || !detail::valid_functional(previous)) {
                        breakdown = 10;
                        stop = true;
                    } else if (rho == 0.0) {
                        verify_exact = true;
                        stop = true;
                    } else {
                        ++result.functional_restarts;
                    }
                }
                continue;
            }

            #pragma omp for schedule(static)
            for (int j = 1; j < system.n(); ++j) {
                const std::size_t row = static_cast<std::size_t>(j) * stride;
                for (int i = 1; i < system.m(); ++i) {
                    const std::size_t k = row + static_cast<std::size_t>(i);
                    p[k] = z[k] + beta * p[k];
                }
            }
        }

        // Reuse the usual exit diagnostic to verify a zero-rho candidate.
        // All threads take the same branch; no exceptions inside the team.
        #pragma omp single
        {
            need_final_residual = (breakdown == 0);
            true_squared = 0.0;
        }
        if (need_final_residual) {
            apply_operator_omp_for(system, result.solution, q);
            #pragma omp for schedule(static) reduction(+:true_squared) reduction(|:true_nonzero)
            for (int j = 1; j < system.n(); ++j) {
                const std::size_t row = static_cast<std::size_t>(j) * stride;
                for (int i = 1; i < system.m(); ++i) {
                    const std::size_t k = row + static_cast<std::size_t>(i);
                    const double delta = rhs[k] - q[k];
                    true_squared += delta * delta;
                    true_nonzero |= (delta != 0.0);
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
                    if (verify_exact) {
                        if (true_nonzero) {
                            breakdown = 9;
                        } else {
                            result.converged = true;
                            result.stop_reason = StopReason::ExactSolution;
                        }
                    }
                }
            }
        }
    } // single persistent parallel region

    // Throwing inside an OpenMP structured block would be unsafe.
    if (breakdown == 9) {
        throw std::runtime_error("OpenMP PCG breakdown: zero rho with nonzero true residual");
    }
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
