#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace poisson::detail {

// Cheap monitor: sum in double in the existing update loop. The scale is
// deliberately separate from |J|, which can be small due to cancellation.
template <class Real> struct FunctionalValue {
    Real value = 0;
    Real scale = 0;
};
// Shared global-size tolerance, independent of rank/thread decomposition.
// A naive sum of N terms has a rounding error of order N*epsilon
// times the absolute sum. Use a conservative safety factor for the two
// evaluations and their comparison. This is not a bound on residual drift.
inline double functional_relative_tolerance(std::size_t unknowns) noexcept {
    return std::max(64.0, 8.0 * static_cast<double>(unknowns)) *
        std::numeric_limits<double>::epsilon();
}

template <class Real>
bool valid_functional(FunctionalValue<Real> f) noexcept {
    return std::isfinite(f.value) && std::isfinite(f.scale) && f.scale >= 0;
}
template <class Real>
bool significant_growth(FunctionalValue<Real> previous,
                        FunctionalValue<Real> trial, double relative_tolerance) noexcept {
    const Real scale = std::max({Real(1), previous.scale, trial.scale});
    const Real tolerance = Real(relative_tolerance) * scale;
    return trial.value - previous.value > tolerance;
}
inline void accumulate_recursive(double b, double r, double x,
                                 double& value, double& scale) noexcept {
    const double bx = b * x;
    const double rx = r * x;
    value -= 0.5 * (bx + rx);
    scale += 0.5 * (std::abs(bx) + std::abs(rx));
}

} // namespace poisson::detail
