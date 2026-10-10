
#include "geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace poisson {
namespace {

struct Point {
    double x;
    double y;
};

struct HalfPlane {
    double a;
    double b;
    double c;
};

// A point is inside if a*x + b*y - c <= 0.
constexpr std::array<HalfPlane, 5> borders{{
    { 1.0,  1.0, 2.0},
    { 1.0, -1.0, 2.0},
    {-1.0,  1.0, 2.0},
    {-1.0, -1.0, 2.0},
    { 0.0,  1.0, 1.0}
}};

// Initially: 4 rectangle vertices.
// Each clipping half-plane can add at most 2 stored vertices.
// The bound also accounts for duplicate boundary vertices.
constexpr std::size_t kMaxVertices = 4 + 2 * borders.size();

using Polygon = std::array<Point, kMaxVertices>;

[[nodiscard]] double half_plane_value(
    const HalfPlane& plane,
    const Point& point
) noexcept {
    return plane.a * point.x +
           plane.b * point.y -
           plane.c;
}

}

bool Variant7Geometry::contains(
    double x,
    double y
) const noexcept {
    return std::abs(x) + std::abs(y) < 2.0 && y < 1.0;
}

double Variant7Geometry::intersection_area(
    const Rectangle& cell
) const {
    if (!std::isfinite(cell.x_min) ||
        !std::isfinite(cell.x_max) ||
        !std::isfinite(cell.y_min) ||
        !std::isfinite(cell.y_max) ||
        cell.x_min >= cell.x_max ||
        cell.y_min >= cell.y_max) {

        throw std::invalid_argument(
            "Cell must have finite coordinates and positive size"
        );
    }

    const double full_area =
        (cell.x_max - cell.x_min) *
        (cell.y_max - cell.y_min);

    // Initial polygon: four rectangle vertices.
    Polygon polygon{{
        {cell.x_min, cell.y_min},
        {cell.x_max, cell.y_min},
        {cell.x_max, cell.y_max},
        {cell.x_min, cell.y_max}
    }};

    std::size_t size = 4;

    bool fully_inside = true;

    for (const auto& border : borders) {
        bool strictly_outside = true;

        for (std::size_t k = 0; k < size; ++k) {
            const double d =
                half_plane_value(border, polygon[k]);

            if (d <= 0.0) {
                strictly_outside = false;
            }

            if (d > 0.0) {
                fully_inside = false;
            }
        }

        if (strictly_outside) {
            return 0.0;
        }
    }

    if (fully_inside) {
        return full_area;
    }

    for (const auto& border : borders) {
        Polygon clipped{};
        std::size_t clipped_size = 0;

        Point prev = polygon[size - 1];
        double d_prev = half_plane_value(border, prev);

        for (std::size_t k = 0; k < size; ++k) {
            const Point curr = polygon[k];
            const double d_curr = half_plane_value(border, curr);

            const bool prev_inside = d_prev <= 0.0;
            const bool curr_inside = d_curr <= 0.0;

            if (prev_inside != curr_inside) {
                const double t =
                    d_prev / (d_prev - d_curr);

                clipped[clipped_size++] = {
                    prev.x + t * (curr.x - prev.x),
                    prev.y + t * (curr.y - prev.y)
                };
            }

            if (curr_inside) {
                clipped[clipped_size++] = curr;
            }

            prev = curr;
            d_prev = d_curr;
        }

        if (clipped_size == 0) {
            return 0.0;
        }

        polygon = clipped;
        size = clipped_size;
    }


    double twice_area = 0.0;

    for (std::size_t k = 0; k < size; ++k) {
        const Point& a = polygon[k];
        const Point& b = polygon[(k + 1) % size];

        twice_area += a.x * b.y - b.x * a.y;
    }

    // Protect against small floating-point errors.
    return std::clamp(
        0.5 * std::abs(twice_area),
        0.0,
        full_area
    );
}

}
