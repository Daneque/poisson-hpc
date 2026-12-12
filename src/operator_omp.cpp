#include "operator_omp.hpp"

#include <algorithm>
#include <cstddef>

namespace poisson {
namespace {

inline double stencil_value(const double* input, const double* diagonal,
                            std::size_t k, std::size_t stride,
                            double inv_hx2, double inv_hy2) noexcept {
    return diagonal[k] * input[k]
         - inv_hx2 * (input[k - 1] + input[k + 1])
         - inv_hy2 * (input[k - stride] + input[k + stride]);
}

} // namespace

void apply_operator_omp_for(const PoissonSystem& system,
                            const std::vector<double>& input,
                            std::vector<double>& output) {
    const std::size_t stride = system.stride();
    const double* const in = input.data();
    const double* const diagonal = system.diagonal().data();
    double* const out = output.data();
    const double cx = system.inv_hx2();
    const double cy = system.inv_hy2();

    #pragma omp for schedule(static)
    for (int j = 0; j <= system.n(); ++j) {
        const std::size_t row = static_cast<std::size_t>(j) * stride;
        if (j == 0 || j == system.n()) {
            std::fill_n(out + row, stride, 0.0);
            continue;
        }
        out[row] = 0.0;
        out[row + static_cast<std::size_t>(system.m())] = 0.0;
        for (int i = 1; i < system.m(); ++i) {
            const std::size_t k = row + static_cast<std::size_t>(i);
            out[k] = stencil_value(in, diagonal, k, stride, cx, cy);
        }
    }
}

void apply_operator_and_dot_omp_for(const PoissonSystem& system,
                                    const std::vector<double>& input,
                                    std::vector<double>& output,
                                    double& curvature) {
    const std::size_t stride = system.stride();
    const double* const in = input.data();
    const double* const diagonal = system.diagonal().data();
    double* const out = output.data();
    const double cx = system.inv_hx2();
    const double cy = system.inv_hy2();

    #pragma omp for schedule(static) reduction(+:curvature)
    for (int j = 0; j <= system.n(); ++j) {
        const std::size_t row = static_cast<std::size_t>(j) * stride;
        if (j == 0 || j == system.n()) {
            std::fill_n(out + row, stride, 0.0);
            continue;
        }
        out[row] = 0.0;
        out[row + static_cast<std::size_t>(system.m())] = 0.0;
        for (int i = 1; i < system.m(); ++i) {
            const std::size_t k = row + static_cast<std::size_t>(i);
            const double value = stencil_value(in, diagonal, k, stride, cx, cy);
            out[k] = value;
            curvature += in[k] * value;
        }
    }
}

} // namespace poisson
