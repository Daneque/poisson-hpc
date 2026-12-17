#include <cstdio>
#include "geometry.hpp"
#include "grid.hpp"
#include "mpi_domain.hpp"
#include "mpi_solution.hpp"
#include "operator_mpi.hpp"
#include "pcg_gpu.hpp"
#include "pcg_profile.hpp"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct CLIOptions {
    int m = 20;
    int n = 20;
    bool help = false;
    bool save_solution = false;
    std::string solution_path;
    poisson::PCGOptions solver;
};

struct GridStats {
    long long inside = 0;
    long long boundary = 0;
    long long outside = 0;
    long long domain_nodes = 0;
    double estimated_area = 0.0;
    double min_diagonal = std::numeric_limits<double>::infinity();
    double max_diagonal = 0.0;
    double min_v = std::numeric_limits<double>::infinity();
    double max_v = -std::numeric_limits<double>::infinity();
    double probe_s = 0.0;
};

void check_mpi(int code, const char* operation) {
    if (code != MPI_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed");
    }
}

int parse_grid_size(const std::string& text) {
    std::size_t pos = 0;
    const int value = std::stoi(text, &pos);
    if (pos != text.size() || value < 2) {
        throw std::invalid_argument("Grid size must be an integer >= 2");
    }
    return value;
}

std::size_t parse_iteration_limit(const std::string& text) {
    if (text.empty() || text[0] == '-') {
        throw std::invalid_argument("Iteration limit must be a positive integer");
    }
    std::size_t pos = 0;
    const unsigned long long value = std::stoull(text, &pos);
    if (pos != text.size() || value == 0 ||
        value > static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max())) {
        throw std::invalid_argument("Iteration limit must be a positive integer");
    }
    return static_cast<std::size_t>(value);
}

double parse_tolerance(const std::string& text) {
    std::size_t pos = 0;
    const double value = std::stod(text, &pos);
    if (pos != text.size() || !(value > 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument("Tolerance must be finite and positive");
    }
    return value;
}

CLIOptions parse_cli(int argc, char* argv[]) {
    CLIOptions options;
    std::vector<std::string> positional;
    for (int k = 1; k < argc; ++k) {
        const std::string arg(argv[k]);
        if (arg == "--help" || arg == "-h") {
            options.help = true;
            return options;
        }
        if (arg == "--no-functional-control") {
            options.solver.functional_control = false;
        } else if (arg == "--save-solution" || arg == "--tolerance" ||
            arg == "--max-iterations") {
            if (k + 1 >= argc) {
                throw std::invalid_argument(arg + " requires an argument");
            }
            const std::string value(argv[++k]);
            if (arg == "--save-solution") {
                if (value.empty()) {
                    throw std::invalid_argument("Solution path cannot be empty");
                }
                options.save_solution = true;
                options.solution_path = value;
            } else if (arg == "--tolerance") {
                options.solver.update_tolerance = parse_tolerance(value);
            } else {
                options.solver.max_iterations = parse_iteration_limit(value);
            }
        } else if (!arg.empty() && arg[0] == '-') {
            throw std::invalid_argument("Unknown option: " + arg);
        } else {
            positional.push_back(arg);
        }
    }
    if (!positional.empty() && positional.size() != 2) {
        throw std::invalid_argument("Expected either no grid sizes or exactly M N");
    }
    if (positional.size() == 2) {
        options.m = parse_grid_size(positional[0]);
        options.n = parse_grid_size(positional[1]);
    }
    return options;
}

double reduce_double(MPI_Comm communicator, double local, MPI_Op operation) {
    double global = 0.0;
    check_mpi(MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, operation, communicator),
              "MPI_Allreduce diagnostics");
    return global;
}

long long reduce_count(MPI_Comm communicator, long long local) {
    long long global = 0;
    check_mpi(MPI_Allreduce(&local, &global, 1, MPI_LONG_LONG_INT, MPI_SUM, communicator),
              "MPI_Allreduce counts");
    return global;
}

GridStats calculate_local_stats(const poisson::MpiDomain& domain,
                                const poisson::MpiPoissonSystem& system,
                                const poisson::PCGResult& result,
                                poisson::Rectangle bounds,
                                const poisson::Variant7Geometry& geometry) {
    GridStats stats;
    const auto& partition = domain.partition();
    const auto& block = domain.block();
    const double hx = (bounds.x_max - bounds.x_min) / partition.m;
    const double hy = (bounds.y_max - bounds.y_min) / partition.n;
    const double area = hx * hy;
    const int origin_i = std::clamp(static_cast<int>(std::lround(-bounds.x_min / hx)),
                                    0, partition.m);
    const int origin_j = std::clamp(static_cast<int>(std::lround(-bounds.y_min / hy)),
                                    0, partition.n);

    for (int local_j = 1; local_j <= block.ny; ++local_j) {
        const int j = domain.global_j(local_j);
        const double y = bounds.y_min + j * hy;
        for (int local_i = 1; local_i <= block.nx; ++local_i) {
            const int i = domain.global_i(local_i);
            const double x = bounds.x_min + i * hx;
            const std::size_t k = domain.index(local_i, local_j);
            const poisson::Rectangle cell{x - 0.5 * hx, x + 0.5 * hx,
                                          y - 0.5 * hy, y + 0.5 * hy};
            const double theta = std::clamp(geometry.intersection_area(cell) / area,
                                            0.0, 1.0);
            stats.estimated_area += theta * area;
            if (theta <= 1e-12) {
                ++stats.outside;
            } else if (theta >= 1.0 - 1e-12) {
                ++stats.inside;
            } else {
                ++stats.boundary;
            }
            const double diagonal = system.diagonal()[k];
            stats.min_diagonal = std::min(stats.min_diagonal, diagonal);
            stats.max_diagonal = std::max(stats.max_diagonal, diagonal);
            if (geometry.contains(x, y)) {
                const double v = result.solution[k] + std::sin(x + y);
                ++stats.domain_nodes;
                stats.min_v = std::min(stats.min_v, v);
                stats.max_v = std::max(stats.max_v, v);
            }
            if (i == origin_i && j == origin_j) {
                stats.probe_s = result.solution[k];
            }
        }
    }
    return stats;
}

void write_solution_csv(const std::string& path,
                        const poisson::Grid& grid,
                        const poisson::Variant7Geometry& geometry,
                        const std::vector<double>& solution) {
    if (solution.size() != grid.stride() * static_cast<std::size_t>(grid.n() + 1)) {
        throw std::invalid_argument("Collected solution has incorrect dimensions");
    }
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Cannot open solution file: " + path);
    }
    out << std::setprecision(17);
    out << "i,j,x,y,in_domain,theta,s,v\n";
    for (int j = 0; j <= grid.n(); ++j) {
        const double y = grid.y(j);
        for (int i = 0; i <= grid.m(); ++i) {
            const double x = grid.x(i);
            const std::size_t k = grid.index(i, j);
            const double s = solution[k];
            out << i << ',' << j << ',' << x << ',' << y << ','
                << (geometry.contains(x, y) ? 1 : 0) << ','
                << grid.fractions()[k] << ',' << s << ','
                << s + std::sin(x + y) << '\n';
        }
    }
    if (!out) {
        throw std::runtime_error("Cannot finish writing solution file: " + path);
    }
}

int run(int argc, char* argv[], int rank) {
    const CLIOptions cli = parse_cli(argc, argv);
    if (cli.help) {
        if (rank == 0) {
            std::cout << "Usage: " << argv[0]
                      << " [M N] [--save-solution FILE] [--tolerance VALUE] [--no-functional-control]"
                      << " [--max-iterations COUNT]\n";
        }
        return 0;
    }

    const poisson::Variant7Geometry geometry;
    const poisson::Rectangle bounds{-2.5, 2.5, -2.5, 1.5};
    check_mpi(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier before assembly");
    const double assembly_start = MPI_Wtime();
    const poisson::MpiDomain domain(cli.m, cli.n);
    const poisson::MpiPoissonSystem system(domain, bounds, geometry);
    const double assembly_local = MPI_Wtime() - assembly_start;
    const double assembly_seconds = reduce_double(domain.communicator(), assembly_local, MPI_MAX);

    check_mpi(MPI_Barrier(domain.communicator()), "MPI_Barrier before PCG");
    const double solve_start = MPI_Wtime();
    poisson::GpuTimes gpu_times;
    const poisson::PCGResult result = poisson::solve_pcg_gpu(system, cli.solver, &gpu_times);
    const double solve_local = MPI_Wtime() - solve_start;
    const double solve_seconds = reduce_double(domain.communicator(), solve_local, MPI_MAX);

    const char* labels[] = {"init", "apply + scalar copy", "update + scalar copy", "direction",
                            "recover + scalar copy", "residual + scalar copy", "halo D2H", "halo H2D",
                            "halo MPI", "allreduce", "finish"};
    const double values[] = {gpu_times.init,gpu_times.apply,gpu_times.update,gpu_times.direction,
                             gpu_times.recover,gpu_times.residual,gpu_times.halo_d2h,gpu_times.halo_h2d,
                             gpu_times.halo_mpi,gpu_times.allreduce,gpu_times.finish};
    for (int i=0;i<11;++i) {
        double maximum=reduce_double(domain.communicator(),values[i],MPI_MAX);
        if(domain.rank()==0) std::cout << "GPU phase " << labels[i] << " (s): " << std::setprecision(12) << maximum << '\n';
    }
    if(poisson::profiling::enabled()) {
        const char* detail_labels[]={"apply kernel","update kernel","recover kernel","residual kernel","direction kernel","reduction kernels","scalar D2H","initial H2D","solution D2H","cleanup","initial recover inclusive","restart inclusive","final check inclusive"};
        const double detail_values[]={gpu_times.apply_kernel,gpu_times.update_kernel,gpu_times.recover_kernel,gpu_times.residual_kernel,gpu_times.direction_kernel,gpu_times.reduction_kernel,gpu_times.scalar_d2h,gpu_times.initial_h2d,gpu_times.solution_d2h,gpu_times.cleanup,gpu_times.initial_recover,gpu_times.restart_inclusive,gpu_times.final_check};
        for(int i=0;i<13;++i){double maximum=reduce_double(domain.communicator(),detail_values[i],MPI_MAX);if(domain.rank()==0)std::cout<<"GPU detail "<<detail_labels[i]<<" (s): "<<std::setprecision(12)<<maximum<<'\n';}
    }
    const double diagnostics_start=MPI_Wtime();
    const GridStats local = calculate_local_stats(domain, system, result, bounds, geometry);
    const long long inside = reduce_count(domain.communicator(), local.inside);
    const long long boundary = reduce_count(domain.communicator(), local.boundary);
    const long long outside = reduce_count(domain.communicator(), local.outside);
    const long long domain_nodes = reduce_count(domain.communicator(), local.domain_nodes);
    const double estimated_area = reduce_double(domain.communicator(), local.estimated_area, MPI_SUM);
    const double min_diagonal = reduce_double(domain.communicator(), local.min_diagonal, MPI_MIN);
    const double max_diagonal = reduce_double(domain.communicator(), local.max_diagonal, MPI_MAX);
    const double min_v = reduce_double(domain.communicator(), local.min_v, MPI_MIN);
    const double max_v = reduce_double(domain.communicator(), local.max_v, MPI_MAX);
    const double probe_s = reduce_double(domain.communicator(), local.probe_s, MPI_SUM);

    if(poisson::profiling::enabled()) {
        const double diagnostics_seconds=reduce_double(domain.communicator(),MPI_Wtime()-diagnostics_start,MPI_MAX);
        if(domain.rank()==0)std::cout<<"Profile diagnostics (s): "<<std::setprecision(12)<<diagnostics_seconds<<'\n';
    }
    if (cli.save_solution) {
        const std::vector<double> full = poisson::gather_mpi_solution(domain, result.solution);
        if (domain.rank() == 0) {
            const poisson::Grid grid(cli.m, cli.n, bounds, geometry);
            write_solution_csv(cli.solution_path, grid, geometry, full);
        }
    }

    if (domain.rank() == 0) {
        const double hx = (bounds.x_max - bounds.x_min) / cli.m;
        const double hy = (bounds.y_max - bounds.y_min) / cli.n;
        const int origin_i = std::clamp(static_cast<int>(std::lround(-bounds.x_min / hx)),
                                        0, cli.m);
        const int origin_j = std::clamp(static_cast<int>(std::lround(-bounds.y_min / hy)),
                                        0, cli.n);
        const double probe_x = bounds.x_min + origin_i * hx;
        const double probe_y = bounds.y_min + origin_j * hy;

        std::cout << std::fixed << std::setprecision(12)
                  << "Build: MPI+CUDA PCG\n"
                  << "MPI processes: " << domain.size() << '\n'
                  << "MPI partition: " << domain.partition().px << " x "
                  << domain.partition().py << '\n'
                  << "Grid: " << cli.m << " x " << cli.n << " intervals\n"
                  << "Interior unknowns: "
                  << static_cast<std::size_t>(cli.m - 1) * (cli.n - 1) << '\n'
                  << "hx = " << hx << ", hy = " << hy << '\n'
                  << "Cell fractions: inside=" << inside
                  << ", boundary=" << boundary
                  << ", outside=" << outside << '\n'
                  << "Area (estimated): " << estimated_area << '\n'
                  << "Area (exact):     7.000000000000\n"
                  << "epsilon = h^2: " << system.epsilon() << '\n'
                  << "Diagonal range: [" << min_diagonal << ", " << max_diagonal << "]\n"
                  << "PCG tolerance: " << std::scientific << cli.solver.update_tolerance << '\n'
                  << "PCG stopping rule: update_norm_E\n"
                  << "PCG iteration limit: " << result.iteration_limit << '\n'
                  << "PCG update norm E: " << result.final_update_norm_e << '\n'
                  << "PCG iterations: " << result.iterations << '\n'
                  << "Initial residual ||B||_2: " << result.initial_residual_norm << '\n'
                  << "Final true residual ||B-As||_2: " << result.final_residual_norm << '\n'
                  << "True relative residual: " << result.relative_residual << '\n'
                  << "Converged: " << (result.converged ? "yes" : "no") << '\n'
                  << "PCG stop reason: " << poisson::stop_reason_name(result.stop_reason) << '\n'
                  << "PCG functional control: " << (cli.solver.functional_control ? "on" : "off") << '\n'
                  << "PCG accepted iterations: " << result.accepted_iterations << '\n'
                  << "PCG functional checks: " << result.functional_checks << '\n'
                  << "PCG functional rejections: " << result.functional_rejections << '\n'
                  << "PCG functional restarts: " << result.functional_restarts << '\n'
                  << std::fixed
                  << "Assembly time (s): " << assembly_seconds << '\n'
                  << "PCG solve time (s): " << solve_seconds << '\n';
        if (domain_nodes > 0) {
            std::cout << "v min in D (grid nodes): " << min_v << '\n'
                      << "v max in D (grid nodes): " << max_v << '\n';
        }
        std::cout << "v near origin at (" << probe_x << ", " << probe_y << "): "
                  << probe_s + std::sin(probe_x + probe_y) << '\n';
        if (cli.save_solution) {
            std::cout << "Solution output file: " << cli.solution_path << '\n';
        }
        if (!result.converged) {
            std::cerr << "Warning: PCG did not reach the requested tolerance\n";
        }
    }
    return result.converged ? 0 : 3;
}

}

int main(int argc, char* argv[]) {
    using ProfileClock=poisson::profiling::Clock;
    const auto program_start=ProfileClock::now();
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        return 1;
    }
    const double mpi_init_seconds=std::chrono::duration<double>(ProfileClock::now()-program_start).count();
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int code = 0;
    try {
        code = run(argc, argv, rank);
    } catch (const std::exception& error) {
        std::cerr << "MPI rank " << rank << ": " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    const auto finalize_start=ProfileClock::now();
    if (MPI_Finalize() != MPI_SUCCESS) {
        return 1;
    }
    const auto program_end=ProfileClock::now();
    {
        char line[256];
        std::snprintf(line,sizeof(line),"Profile rank %d program_seconds=%.12f mpi_init_seconds=%.12f mpi_finalize_seconds=%.12f",rank,
            std::chrono::duration<double>(program_end-program_start).count(),mpi_init_seconds,
            std::chrono::duration<double>(program_end-finalize_start).count());
        std::cout << line << std::endl;
    }
    return code;
}
