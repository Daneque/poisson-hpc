#pragma once

namespace poisson {
    struct Rectangle {
        double x_min;
        double x_max;
        double y_min;
        double y_max;
    };

    class Variant7Geometry {
        public:
            [[nodiscard]] bool contains(double x, double y) const noexcept;
            [[nodiscard]] double intersection_area(const Rectangle& cell) const;
    };
}
