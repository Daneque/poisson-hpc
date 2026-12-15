#include "functional_diagnostics.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>

namespace poisson {
namespace {
// Compensated long-double accumulation: reduces the summation error of the
// measurement itself. It is not a proof of exact arithmetic.
struct Sum {
    long double total = 0, correction = 0;
    void add(long double x) {
        const long double y = x - correction;
        const long double t = total + y;
        correction = (t - total) - y;
        total = t;
    }
};
}
FunctionalMode parse_functional_mode(const std::string& s) {
    if (s == "recursive") return FunctionalMode::Recursive;
    if (s == "direct") return FunctionalMode::Direct;
    if (s == "full") return FunctionalMode::Full;
    throw std::invalid_argument("--functional-mode must be recursive, direct or full");
}
FunctionalDiagnostics::FunctionalDiagnostics(const PoissonSystem& system, FunctionalMode mode)
    : system_(system), mode_(mode) {
    if (mode != FunctionalMode::Recursive) ax_.resize(system.vector_size());
}
void FunctionalDiagnostics::observe(std::size_t iteration, const std::vector<double>& s,
                                    const std::vector<double>& r, double update_norm_e) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const bool direct = mode_ != FunctionalMode::Recursive;
    const bool recursive = mode_ != FunctionalMode::Direct;
    const bool full = mode_ == FunctionalMode::Full;
    if (direct) system_.apply_serial(s, ax_);
    Sum jd, jr, jref, sd, sr, sref, gap, rt, rr;
    const auto& b = system_.rhs();
    const auto& d = system_.diagonal();
    const auto stride = system_.stride();
    const long double hx = system_.inv_hx2(), hy = system_.inv_hy2();
    for (int j = 1; j < system_.n(); ++j) {
        for (int i = 1; i < system_.m(); ++i) {
            const auto k = static_cast<std::size_t>(j) * stride + i;
            const long double x = s[k], bx = static_cast<long double>(b[k])*x;
            if (recursive) {
                const long double rx = static_cast<long double>(r[k])*x;
                jr.add(-0.5L*(bx+rx));
                sr.add(0.5L*(std::abs(bx)+std::abs(rx)));
            }
            if (direct) {
                const long double axx = 0.5L*static_cast<long double>(ax_[k])*x;
                jd.add(axx-bx);
                sd.add(std::abs(axx)+std::abs(bx));
            }
            if (full) {
                // Independent higher-precision evaluation of the SAME stored
                // discrete coefficients (not a different discretization).
                const long double a = static_cast<long double>(d[k])*x
                    - hx*(static_cast<long double>(s[k-1])+s[k+1])
                    - hy*(static_cast<long double>(s[k-stride])+s[k+stride]);
                const long double axx = 0.5L*a*x;
                jref.add(axx-bx);
                // Bound-like magnitude indicator includes stencil cancellation.
                sref.add(0.5L*std::abs(x)*(std::abs(static_cast<long double>(d[k])*x)
                    + hx*(std::abs(static_cast<long double>(s[k-1]))+std::abs(static_cast<long double>(s[k+1])))
                    + hy*(std::abs(static_cast<long double>(s[k-stride]))+std::abs(static_cast<long double>(s[k+stride]))))
                    + std::abs(bx));
                const double true_r = b[k]-ax_[k]; // same operator as solver exit
                const long double g = static_cast<long double>(r[k])-true_r;
                gap.add(g*g);
                rt.add(static_cast<long double>(true_r)*true_r);
                rr.add(static_cast<long double>(r[k])*r[k]);
            }
        }
    }
    Sample row;
    row.iteration = iteration; row.update_norm_e = update_norm_e;
    row.direct = jd.total; row.recursive = jr.total; row.reference = jref.total;
    row.direct_scale = sd.total; row.recursive_scale = sr.total; row.reference_scale = sref.total;
    row.gap = std::sqrt(gap.total); row.true_residual = std::sqrt(rt.total);
    row.recursive_residual = std::sqrt(rr.total);
    row.diagnostic_seconds = std::chrono::duration<double>(Clock::now()-start).count();
    samples_.push_back(row);
}
void FunctionalDiagnostics::write_csv(const std::string& path) const {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open functional trace: " + path);
    out << std::scientific << std::setprecision(std::numeric_limits<long double>::max_digits10);
    out << "iteration,update_norm_e,j_direct,j_recursive,j_reference,delta_j_direct,delta_j_recursive,delta_j_reference,"
           "scale_direct,scale_recursive,scale_reference,residual_gap_l2,true_residual_l2,recursive_residual_l2,diagnostic_seconds,reference_epsilon\n";
    const bool direct = mode_ != FunctionalMode::Recursive;
    const bool recursive = mode_ != FunctionalMode::Direct;
    const bool full = mode_ == FunctionalMode::Full;
    for (std::size_t i = 0; i < samples_.size(); ++i) {
        const auto& s = samples_[i];
        const auto& p = samples_[i ? i-1 : i];
        auto field = [&](bool enabled, long double value) { out << ','; if (enabled) out << value; };
        out << s.iteration << ',' << s.update_norm_e;
        field(direct,s.direct); field(recursive,s.recursive); field(full,s.reference);
        field(direct && i,s.direct-p.direct); field(recursive && i,s.recursive-p.recursive);
        field(full && i,s.reference-p.reference);
        field(direct,s.direct_scale); field(recursive,s.recursive_scale); field(full,s.reference_scale);
        field(full,s.gap); field(full,s.true_residual); field(full,s.recursive_residual);
        field(true,s.diagnostic_seconds);
        field(full,std::numeric_limits<long double>::epsilon());
        out << '\n';
    }
    out.close();
    if (!out) throw std::runtime_error("Failed to write functional trace: " + path);
}
} // namespace poisson
