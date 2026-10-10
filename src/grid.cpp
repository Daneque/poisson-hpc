
#include "grid.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace poisson {

Grid::Grid(
    int m,
    int n,
    Rectangle bounds,
    const Variant7Geometry& geometry
)
    : m_(m), n_(n), bounds_(bounds), hx_(0.0), hy_(0.0) {

    if (m_ < 2 || n_ < 2 ||
        !std::isfinite(bounds_.x_min) ||
        !std::isfinite(bounds_.x_max) ||
        !std::isfinite(bounds_.y_min) ||
        !std::isfinite(bounds_.y_max) ||
        bounds_.x_min >= bounds_.x_max ||
        bounds_.y_min >= bounds_.y_max) {

        throw std::invalid_argument(
            "Invalid grid dimensions or bounds"
        );
    }

    hx_ = (bounds_.x_max - bounds_.x_min) / m_;
    hy_ = (bounds_.y_max - bounds_.y_min) / n_;

    const double cell_area = hx_ * hy_;

    if (!std::isfinite(cell_area) || cell_area <= 0.0) {
        throw std::invalid_argument(
            "Invalid grid spacing or cell area"
        );
    }

    fractions_.assign(
        static_cast<std::size_t>(m_ + 1) *
        static_cast<std::size_t>(n_ + 1),
        0.0
    );

    const double half_hx = 0.5 * hx_;
    const double half_hy = 0.5 * hy_;

    for (int j = 1; j < n_; ++j) {
        const double yj = y(j);

        for (int i = 1; i < m_; ++i) {
            const double xi = x(i);

            const Rectangle cell{
                xi - half_hx,
                xi + half_hx,
                yj - half_hy,
                yj + half_hy
            };

            const double area =
                geometry.intersection_area(cell);

            fractions_[index(i, j)] = std::clamp(
                area / cell_area,
                0.0,
                1.0
            );
        }
    }
}

}
