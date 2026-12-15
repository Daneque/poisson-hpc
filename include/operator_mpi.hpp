#pragma once

#include "geometry.hpp"
#include "mpi_domain.hpp"

#include <cstddef>
#include <vector>

namespace poisson {

class MpiPoissonSystem {
public:
    MpiPoissonSystem(const MpiDomain& domain,
                     Rectangle bounds,
                     const Variant7Geometry& geometry);

    [[nodiscard]] const MpiDomain& domain() const noexcept { return domain_; }
    [[nodiscard]] std::size_t vector_size() const noexcept { return domain_.vector_size(); }
    [[nodiscard]] double epsilon() const noexcept { return epsilon_; }
    [[nodiscard]] double inv_hx2() const noexcept { return inv_hx2_; }
    [[nodiscard]] double inv_hy2() const noexcept { return inv_hy2_; }

    [[nodiscard]] const std::vector<double>& diagonal() const noexcept {
        return diagonal_;
    }
    [[nodiscard]] const std::vector<double>& inverse_diagonal() const noexcept {
        return inverse_diagonal_;
    }
    [[nodiscard]] const std::vector<double>& rhs() const noexcept {
        return rhs_;
    }

    void apply(std::vector<double>& input,
               std::vector<double>& output) const;

    [[nodiscard]] double apply_and_dot(std::vector<double>& input,
                                       std::vector<double>& output) const;

private:
    double apply_impl(std::vector<double>& input,
                      std::vector<double>& output,
                      bool with_dot) const;

    const MpiDomain& domain_;
    double epsilon_;
    double inv_hx2_;
    double inv_hy2_;
    std::vector<double> diagonal_;
    std::vector<double> inverse_diagonal_;
    std::vector<double> rhs_;
};

}
