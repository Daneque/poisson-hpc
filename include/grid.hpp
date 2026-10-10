
#pragma once

#include "geometry.hpp"

#include <cstddef>
#include <vector>

namespace poisson {

class Grid {
public:
    Grid(int m, int n, Rectangle bounds, const Variant7Geometry& geometry);

    [[nodiscard]] int m() const noexcept { return m_; }
    [[nodiscard]] int n() const noexcept { return n_; }

    [[nodiscard]] double hx() const noexcept { return hx_; }
    [[nodiscard]] double hy() const noexcept { return hy_; }

    [[nodiscard]] double x(int i) const noexcept {
        return bounds_.x_min + i * hx_;
    }

    [[nodiscard]] double y(int j) const noexcept {
        return bounds_.y_min + j * hy_;
    }

    [[nodiscard]] std::size_t stride() const noexcept {
        return static_cast<std::size_t>(m_ + 1);
    }

    [[nodiscard]] std::size_t index(int i, int j) const noexcept {
        return static_cast<std::size_t>(j) * stride()
             + static_cast<std::size_t>(i);
    }

    [[nodiscard]] const std::vector<double>& fractions() const noexcept {
        return fractions_;
    }

private:
    int m_, n_;

    Rectangle bounds_;

    double hx_, hy_;

    std::vector<double> fractions_;
};

}
