#pragma once
#include "operator.hpp"
#include <cstddef>
#include <string>
#include <vector>

namespace poisson {
// This experiment is observational only; no restart or new stopping rule.
enum class FunctionalMode { Recursive, Direct, Full };
FunctionalMode parse_functional_mode(const std::string& value);

class FunctionalDiagnostics {
public:
    FunctionalDiagnostics(const PoissonSystem& system, FunctionalMode mode);
    void observe(std::size_t iteration, const std::vector<double>& s,
                 const std::vector<double>& r, double update_norm_e);
    void write_csv(const std::string& path) const;
private:
    struct Sample {
        std::size_t iteration = 0;
        double update_norm_e = 0;
        long double direct = 0, recursive = 0, reference = 0;
        long double direct_scale = 0, recursive_scale = 0, reference_scale = 0;
        long double gap = 0, true_residual = 0, recursive_residual = 0;
        double diagnostic_seconds = 0;
    };
    const PoissonSystem& system_;
    FunctionalMode mode_;
    std::vector<double> ax_;
    std::vector<Sample> samples_;
};
} // namespace poisson
