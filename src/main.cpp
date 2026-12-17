#include "pcg_profile.hpp"
#include "geometry.hpp"
#include "grid.hpp"
#include "operator.hpp"
#include "pcg.hpp"
#ifndef _OPENMP
#include "functional_diagnostics.hpp"
#include <memory>
#endif
#ifdef _OPENMP
#include "pcg_omp.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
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

struct CLIOptions {
    int m = 20;
    int n = 20;
    bool save_solution = false;
    std::string solution_path;
    double tolerance = 1e-13;
    std::string functional_trace;
    std::string functional_mode = "full";
    bool functional_mode_set = false;
    bool functional_control = true;
};

int parse_grid_size(const std::string& text) {
    std::size_t consumed = 0;
    const int value = std::stoi(text, &consumed);
    if (consumed != text.size() || value < 2) {
        throw std::invalid_argument("Grid size must be an integer >= 2");
    }
    return value;
}

CLIOptions parse_cli(int argc, char* argv[]) {
    CLIOptions options;
    std::vector<std::string> positional;

    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--no-functional-control") {
            options.functional_control = false;
        } else if (arg == "--save-solution") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("--save-solution requires a file path");
            }
            options.save_solution = true;
            options.solution_path = argv[++i];
            if (options.solution_path.empty()) {
                throw std::invalid_argument("--save-solution path cannot be empty");
            }
        } else if (arg == "--tol" || arg == "--functional-trace" || arg == "--functional-mode") {
#ifdef _OPENMP
            throw std::invalid_argument("Functional experiments are serial-only");
#else
            if (i + 1 >= argc) throw std::invalid_argument(arg + " requires a value");
            const std::string value(argv[++i]);
            if (arg == "--tol") {
                std::size_t consumed = 0;
                options.tolerance = std::stod(value, &consumed);
                if (consumed != value.size() || !(options.tolerance > 0) || !std::isfinite(options.tolerance))
                    throw std::invalid_argument("--tol must be positive and finite");
            } else if (arg == "--functional-trace") {
                if (value.empty()) throw std::invalid_argument("Empty functional trace path");
                options.functional_trace = value;
            } else {
                options.functional_mode = value;
                options.functional_mode_set = true;
                (void)poisson::parse_functional_mode(value);
            }
#endif
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0] << " [M N] [--save-solution FILE] [--no-functional-control]"
#ifndef _OPENMP
                      << " [--tol DELTA] [--functional-trace FILE] [--functional-mode full|recursive|direct]"
#endif
                      << '\n';
            std::exit(0);
        } else {
            positional.push_back(arg);
        }
    }

    if (!positional.empty() && positional.size() != 2) {
        throw std::invalid_argument("Usage: [M N] [--save-solution FILE]");
    }
    if (positional.size() == 2) {
        options.m = parse_grid_size(positional[0]);
        options.n = parse_grid_size(positional[1]);
    }
    if (options.functional_mode_set && options.functional_trace.empty())
        throw std::invalid_argument("--functional-mode requires --functional-trace");
    if (!options.functional_trace.empty() && options.functional_trace == options.solution_path)
        throw std::invalid_argument("Functional trace and solution paths must differ");
    return options;
}

void write_solution_csv(const std::string& path,
                        const poisson::Grid& grid,
                        const poisson::Variant7Geometry& geometry,
                        const std::vector<double>& s,
                        const std::vector<double>& v) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open solution output file: " + path);
    }

    out << std::setprecision(17);
    out << "i,j,x,y,in_domain,theta,s,v\n";
    for (int j = 0; j <= grid.n(); ++j) {
        const double y = grid.y(j);
        for (int i = 0; i <= grid.m(); ++i) {
            const double x = grid.x(i);
            const auto k = grid.index(i, j);
            out << i << ',' << j << ',' << x << ',' << y << ','
                << (geometry.contains(x, y) ? 1 : 0) << ','
                << grid.fractions()[k] << ','
                << s[k] << ',' << v[k] << '\n';
        }
    }
}

}

static int run_program(int argc, char* argv[]) {
    try {
        const CLIOptions cli = parse_cli(argc, argv);
        const int m = cli.m;
        const int n = cli.n;

#ifdef _OPENMP
        std::cout << "Build: OpenMP PCG (persistent parallel region)\n"
                  << "OpenMP maximum threads: " << omp_get_max_threads() << '\n';
#else
        std::cout << "Build: serial\n";
#endif

        using Clock = std::chrono::steady_clock;
        const auto assembly_start = Clock::now();

        const poisson::Variant7Geometry geometry;
        const poisson::Rectangle bounds{-2.5, 2.5, -2.5, 1.5};
        const poisson::Grid grid(m, n, bounds, geometry);
        const poisson::PoissonSystem system(grid);

        const auto assembly_end = Clock::now();

        poisson::PCGOptions options;
        options.update_tolerance = cli.tolerance;
        options.max_iterations = 10000;
        options.functional_control = cli.functional_control;

#ifndef _OPENMP
        std::unique_ptr<poisson::FunctionalDiagnostics> diagnostics;
        poisson::PCGObserver observer;
        if (!cli.functional_trace.empty()) {
            diagnostics = std::make_unique<poisson::FunctionalDiagnostics>(
                system, poisson::parse_functional_mode(cli.functional_mode));
            observer = [&](std::size_t k, const auto& s, const auto& r, double update) {
                diagnostics->observe(k, s, r, update);
            };
        }
#endif
        poisson::profiling::Profile profile;
        const bool prof=poisson::profiling::enabled();
        poisson::profiling::Attach attach(prof?&profile:nullptr);
        const auto solve_start = Clock::now();
#ifdef _OPENMP
        const poisson::PCGResult result = poisson::solve_pcg_omp(system, options);
#else
        const poisson::PCGResult result = [&]() {
            try {
                return poisson::solve_pcg_serial(system, options, observer);
            } catch (...) {
                if (diagnostics) diagnostics->write_csv(cli.functional_trace);
                throw;
            }
        }();
#endif
        const auto solve_end = Clock::now();
        if(prof){poisson::profiling::print(profile.seconds.data());std::cout<<"Profile actual threads: "<<profile.threads<<'\n';}
#ifndef _OPENMP
        if (diagnostics) diagnostics->write_csv(cli.functional_trace);
#endif

        const auto diagnostics_start=Clock::now();
        std::vector<double> v(system.vector_size(), 0.0);
        double min_v = std::numeric_limits<double>::infinity();
        double max_v = -std::numeric_limits<double>::infinity();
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

        if (cli.save_solution) {
            write_solution_csv(cli.solution_path, grid, geometry, result.solution, v);
        }

        const double cell_area = grid.hx() * grid.hy();
        double estimated_area = 0.0;
        double min_diagonal = std::numeric_limits<double>::infinity();
        double max_diagonal = 0.0;
        std::size_t inside = 0, boundary = 0, outside = 0;

        for (int j = 1; j < n; ++j) {
            for (int i = 1; i < m; ++i) {
                const auto k = grid.index(i, j);
                const double theta = grid.fractions()[k];
                estimated_area += theta * cell_area;
                min_diagonal = std::min(min_diagonal, system.diagonal()[k]);
                max_diagonal = std::max(max_diagonal, system.diagonal()[k]);
                if (theta <= 1e-12) ++outside;
                else if (theta >= 1.0 - 1e-12) ++inside;
                else ++boundary;
            }
        }

        if(prof)std::cout<<"Profile diagnostics (s): "<<std::setprecision(12)<<std::chrono::duration<double>(Clock::now()-diagnostics_start).count()<<'\n';
        const double assembly_seconds =
            std::chrono::duration<double>(assembly_end - assembly_start).count();
        const double solve_seconds =
            std::chrono::duration<double>(solve_end - solve_start).count();

        std::cout << std::fixed << std::setprecision(12)
                  << "Grid: " << m << " x " << n << " intervals\n"
                  << "Interior unknowns: "
                  << static_cast<std::size_t>(m - 1) * (n - 1) << '\n'
                  << "hx = " << grid.hx() << ", hy = " << grid.hy() << '\n'
                  << "Cell fractions: inside=" << inside
                  << ", boundary=" << boundary
                  << ", outside=" << outside << '\n'
                  << "Area (estimated): " << estimated_area << '\n'
                  << "Area (exact):     7.000000000000\n"
                  << "epsilon = h^2: " << system.epsilon() << '\n'
                  << "Diagonal range: [" << min_diagonal << ", "
                  << max_diagonal << "]\n"
                  << "PCG tolerance: " << std::scientific << options.update_tolerance << '\n'
                  << "PCG stopping rule: update_norm_E" << '\n'
                  << "PCG iteration limit: " << result.iteration_limit << '\n'
                  << "PCG update norm E: " << result.final_update_norm_e << '\n'
                  << "PCG iterations: " << result.iterations << '\n'
                  << "Initial residual ||B||_2: "
                  << result.initial_residual_norm << '\n'
                  << "Final true residual ||B-As||_2: "
                  << result.final_residual_norm << '\n'
                  << "True relative residual: "
                  << std::scientific << result.relative_residual
                  << std::fixed << '\n'
                  << "Converged: " << (result.converged ? "yes" : "no") << '\n'
                  << "PCG stop reason: " << poisson::stop_reason_name(result.stop_reason) << '\n'
                  << "PCG functional control: " << (options.functional_control ? "on" : "off") << '\n'
                  << "PCG accepted iterations: " << result.accepted_iterations << '\n'
                  << "PCG functional checks: " << result.functional_checks << '\n'
                  << "PCG functional rejections: " << result.functional_rejections << '\n'
                  << "PCG functional restarts: " << result.functional_restarts << '\n'
                  << "Assembly time (s): " << assembly_seconds << '\n'
                  << "PCG solve time (s): " << solve_seconds << '\n';

        if (domain_nodes > 0) {
            std::cout << "v min in D (grid nodes): " << min_v << '\n'
                      << "v max in D (grid nodes): " << max_v << '\n';
        }

        const int i0 = static_cast<int>(std::lround((0.0 - bounds.x_min) / grid.hx()));
        const int j0 = static_cast<int>(std::lround((0.0 - bounds.y_min) / grid.hy()));
        std::cout << "v near origin at (" << grid.x(i0) << ", "
                  << grid.y(j0) << "): " << v[grid.index(i0, j0)] << '\n';
        if (cli.save_solution) {
            std::cout << "Solution output file: " << cli.solution_path << '\n';
        }

        if (!result.converged) {
            std::cerr << "Warning: PCG did not reach the requested tolerance\n";
            return 3;
        }
        return 0;

    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}

int main(int argc, char* argv[]) {
    const auto start=poisson::profiling::Clock::now();
    const int code=run_program(argc,argv);
    const auto end=poisson::profiling::Clock::now();
    std::cout<<"Profile rank 0 program_seconds="<<std::fixed<<std::setprecision(12)
        <<std::chrono::duration<double>(end-start).count()<<" mpi_init_seconds=0 mpi_finalize_seconds=0\n";
    return code;
}
