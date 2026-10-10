
#include "geometry.hpp"
#include "grid.hpp"
#include "operator.hpp"
#include "pcg.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

int parse_grid_size(const char* text) {
    const std::string argument(text);
    std::size_t consumed = 0;
    const int value = std::stoi(argument, &consumed);

    if (consumed != argument.size() || value < 2) {
        throw std::invalid_argument(
            "Grid size must be an integer >= 2"
        );
    }

    return value;
}

}

int main(int argc, char* argv[]) {
    if (argc != 1 && argc != 3) {
        std::cerr << "Usage: " << argv[0] << " [M N]\n";
        return 2;
    }

    try {
        const int m = (argc == 3)
            ? parse_grid_size(argv[1]) : 20;

        const int n = (argc == 3)
            ? parse_grid_size(argv[2]) : 20;

#ifdef _OPENMP
        std::cout
            << "Build: OpenMP enabled (PCG is still serial)\n"
            << "OpenMP maximum threads: "
            << omp_get_max_threads() << '\n';
#else
        std::cout << "Build: serial\n";
#endif

        using Clock = std::chrono::steady_clock;

        const auto assembly_start = Clock::now();

        const poisson::Variant7Geometry geometry;

        const poisson::Rectangle bounds{
            -2.5, 2.5, -2.5, 1.5
        };

        const poisson::Grid grid(m, n, bounds, geometry);
        const poisson::PoissonSystem system(grid);

        const auto assembly_end = Clock::now();

        poisson::PCGOptions options;
        options.relative_tolerance = 1e-9;
        options.max_iterations = 10000;

        const auto solve_start = Clock::now();

        const poisson::PCGResult result =
            poisson::solve_pcg_serial(system, options);

        const auto solve_end = Clock::now();

        std::vector<double> v(
            system.vector_size(), 0.0
        );

        double min_v =
            std::numeric_limits<double>::infinity();

        double max_v =
            -std::numeric_limits<double>::infinity();

        std::size_t domain_nodes = 0;

        for (int j = 0; j <= n; ++j) {
            const double y = grid.y(j);

            for (int i = 0; i <= m; ++i) {
                const double x = grid.x(i);
                const auto k = grid.index(i, j);

                v[k] = result.solution[k] + std::sin(x + y);

                if (geometry.contains(x, y)) {
                    ++domain_nodes;
                    min_v = std::min(min_v, v[k]);
                    max_v = std::max(max_v, v[k]);
                }
            }
        }

        const double cell_area = grid.hx() * grid.hy();

        double estimated_area = 0.0;

        double min_diagonal =
            std::numeric_limits<double>::infinity();

        double max_diagonal = 0.0;

        std::size_t inside = 0;
        std::size_t boundary = 0;
        std::size_t outside = 0;

        for (int j = 1; j < n; ++j) {
            for (int i = 1; i < m; ++i) {
                const auto k = grid.index(i, j);
                const double theta = grid.fractions()[k];

                estimated_area += theta * cell_area;

                min_diagonal = std::min(
                    min_diagonal,
                    system.diagonal()[k]
                );

                max_diagonal = std::max(
                    max_diagonal,
                    system.diagonal()[k]
                );

                if (theta <= 1e-12) {
                    ++outside;
                } else if (theta >= 1.0 - 1e-12) {
                    ++inside;
                } else {
                    ++boundary;
                }
            }
        }


        const double assembly_seconds =
            std::chrono::duration<double>(
                assembly_end - assembly_start
            ).count();

        const double solve_seconds =
            std::chrono::duration<double>(
                solve_end - solve_start
            ).count();


        std::cout
            << std::fixed << std::setprecision(12)

            << "Grid: " << m << " x " << n
            << " intervals\n"

            << "Interior unknowns: "
            << static_cast<std::size_t>(m - 1) * (n - 1)
            << '\n'

            << "hx = " << grid.hx()
            << ", hy = " << grid.hy() << '\n'

            << "Cell fractions: inside=" << inside
            << ", boundary=" << boundary
            << ", outside=" << outside << '\n'

            << "Area (estimated): "
            << estimated_area << '\n'

            << "Area (exact):     7.000000000000\n"

            << "epsilon = h^2: "
            << system.epsilon() << '\n'

            << "Diagonal range: ["
            << min_diagonal << ", "
            << max_diagonal << "]\n"

            << "PCG tolerance: "
            << options.relative_tolerance << '\n'

            << "PCG iterations: "
            << result.iterations << '\n'

            << "Initial residual ||B||_2: "
            << result.initial_residual_norm << '\n'

            << "Final true residual ||B-As||_2: "
            << result.final_residual_norm << '\n'

            << "True relative residual: "
            << std::scientific
            << result.relative_residual
            << std::fixed << '\n'

            << "Converged: "
            << (result.converged ? "yes" : "no")
            << '\n'

            << "Assembly time (s): "
            << assembly_seconds << '\n'

            << "PCG solve time (s): "
            << solve_seconds << '\n';

        if (domain_nodes > 0) {
            std::cout
                << "v min in D (grid nodes): "
                << min_v << '\n'

                << "v max in D (grid nodes): "
                << max_v << '\n';
        }

        const int i0 = static_cast<int>(
            std::lround(
                (0.0 - bounds.x_min) / grid.hx()
            )
        );

        const int j0 = static_cast<int>(
            std::lround(
                (0.0 - bounds.y_min) / grid.hy()
            )
        );

        std::cout
            << "v near origin at ("
            << grid.x(i0) << ", "
            << grid.y(j0) << "): "
            << v[grid.index(i0, j0)] << '\n';

        if (!result.converged) {
            std::cerr
                << "Warning: PCG did not reach "
                << "the requested tolerance\n";
            return 3;
        }

        return 0;

    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
