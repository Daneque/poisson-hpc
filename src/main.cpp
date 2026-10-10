
#include "geometry.hpp"
#include "grid.hpp"
#include "operator.hpp"

#include <algorithm>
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

} // namespace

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
        int threads = 0;

        #pragma omp parallel
        {
            #pragma omp single
            threads = omp_get_num_threads();
        }

        std::cout << "OpenMP mode: "
                  << threads << " threads\n";
#else
        std::cout << "Serial mode: 1 thread\n";
#endif

        // Create geometry, grid and discrete system.
        const poisson::Variant7Geometry geometry;

        const poisson::Rectangle bounds{
            -2.5, 2.5, -2.5, 1.5
        };

        const poisson::Grid grid(m, n, bounds, geometry);
        const poisson::PoissonSystem system(grid);

        // Analyze grid and operator coefficients.
        const double cell_area = grid.hx() * grid.hy();

        double total_area = 0.0;
        double rhs_squared = 0.0;

        double min_diagonal =
            std::numeric_limits<double>::infinity();

        double max_diagonal = 0.0;

        std::size_t inside = 0;
        std::size_t boundary = 0;
        std::size_t outside = 0;

        for (int j = 1; j < n; ++j) {
            for (int i = 1; i < m; ++i) {
                const auto k = grid.index(i, j);

                const double fraction =
                    grid.fractions()[k];

                total_area += fraction * cell_area;

                rhs_squared +=
                    system.rhs()[k] * system.rhs()[k];

                min_diagonal = std::min(
                    min_diagonal, system.diagonal()[k]
                );

                max_diagonal = std::max(
                    max_diagonal, system.diagonal()[k]
                );

                if (fraction <= 1e-12) {
                    ++outside;
                } else if (fraction >= 1.0 - 1e-12) {
                    ++inside;
                } else {
                    ++boundary;
                }
            }
        }

        // Demonstrate one matrix-free operator application.
        // This is NOT a solution of the PDE yet.
        std::vector<double> probe(
            system.vector_size(), 0.0
        );

        std::vector<double> applied(
            system.vector_size(), 0.0
        );

        for (int j = 1; j < n; ++j) {
            for (int i = 1; i < m; ++i) {
                probe[grid.index(i, j)] =
                    std::sin(0.5 * grid.x(i)) *
                    std::cos(0.3 * grid.y(j));
            }
        }

        system.apply_serial(probe, applied);

        double applied_squared = 0.0;

        for (int j = 1; j < n; ++j) {
            for (int i = 1; i < m; ++i) {
                const double value =
                    applied[grid.index(i, j)];

                applied_squared += value * value;
            }
        }

        // Print diagnostics.
        std::cout
            << std::fixed << std::setprecision(12)
            << "Grid: " << m << " x " << n << " intervals\n"
            << "Inner nodes: "
            << static_cast<std::size_t>(m - 1) * (n - 1)
            << '\n'
            << "hx = " << grid.hx()
            << ", hy = " << grid.hy() << '\n'
            << "Node-centered control cells: inside="
            << inside
            << ", boundary=" << boundary
            << ", outside=" << outside << '\n'
            << "Area (estimated): " << total_area << '\n'
            << "Area (exact):     7.000000000000\n"
            << "epsilon = h^2:     " << system.epsilon() << '\n'
            << "Diagonal range:    [" << min_diagonal
            << ", " << max_diagonal << "]\n"
            << "||B||_E:           "
            << std::sqrt(cell_area * rhs_squared) << '\n'
            << "||A*probe||_E:     "
            << std::sqrt(cell_area * applied_squared) << '\n'
            << "Status: operator ready; PCG is not implemented yet\n";

        return 0;

    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
