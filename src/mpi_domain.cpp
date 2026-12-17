#include "pcg_profile.hpp"
#include "mpi_domain.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace poisson {
namespace {

struct CellRange {
    int begin;
    int end;
};

CellRange split_cells(int total, int parts, int coord) {
    const int base = total / parts;
    const int extra = total % parts;
    const int begin = coord * base + std::min(coord, extra);
    return {begin, begin + base + (coord < extra ? 1 : 0)};
}

void check_mpi(int code, const char* operation) {
    if (code != MPI_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed");
    }
}

}

MpiPartition choose_mpi_partition(int m, int n, int processes) {
    if (m < 2 || n < 2 || processes < 1) {
        throw std::invalid_argument("Invalid grid or MPI process count");
    }

    bool found = false;
    bool best_two_dimensional = false;
    std::int64_t best_cost = std::numeric_limits<std::int64_t>::max();
    MpiPartition best{};

    for (int px = 1; px <= processes; ++px) {
        if (processes % px != 0) {
            continue;
        }
        const int py = processes / px;
        if (m / px < 2 || n / py < 2) {
            continue;
        }

        const std::int64_t min_x = static_cast<std::int64_t>(m / px) + 1;
        const std::int64_t max_x = min_x + (m % px != 0);
        const std::int64_t min_y = static_cast<std::int64_t>(n / py) + 1;
        const std::int64_t max_y = min_y + (n % py != 0);

        if (max_x > 2 * min_y || max_y > 2 * min_x) {
            continue;
        }

        const std::int64_t cost =
            static_cast<std::int64_t>(px - 1) * (n - 1) +
            static_cast<std::int64_t>(py - 1) * (m - 1);

        const bool two_dimensional = px > 1 && py > 1;
        if (!found ||
            (two_dimensional && !best_two_dimensional) ||
            (two_dimensional == best_two_dimensional && cost < best_cost)) {
            found = true;
            best_two_dimensional = two_dimensional;
            best_cost = cost;
            best = {m, n, px, py};
        }
    }

    if (!found) {
        throw std::invalid_argument("No MPI partition satisfies domain constraints");
    }
    return best;
}

MpiBlock make_mpi_block(const MpiPartition& partition,
                        int coord_x, int coord_y) {
    if (partition.m < 2 || partition.n < 2 ||
        partition.px < 1 || partition.py < 1 ||
        partition.m / partition.px < 2 ||
        partition.n / partition.py < 2 ||
        coord_x < 0 || coord_x >= partition.px ||
        coord_y < 0 || coord_y >= partition.py) {
        throw std::invalid_argument("Invalid MPI block coordinates or partition");
    }

    const CellRange x = split_cells(partition.m, partition.px, coord_x);
    const CellRange y = split_cells(partition.n, partition.py, coord_y);

    const int i_begin = x.begin + 1;
    const int i_end = std::min(x.end, partition.m - 1);
    const int j_begin = y.begin + 1;
    const int j_end = std::min(y.end, partition.n - 1);

    return {
        coord_x,
        coord_y,
        x.begin,
        x.end,
        y.begin,
        y.end,
        i_begin,
        i_end,
        j_begin,
        j_end,
        i_end - i_begin + 1,
        j_end - j_begin + 1,
        x.end - x.begin + 1,
        y.end - y.begin + 1
    };
}

MpiDomain::MpiDomain(int m, int n, MPI_Comm parent) {
    check_mpi(MPI_Comm_size(parent, &size_), "MPI_Comm_size");
    partition_ = choose_mpi_partition(m, n, size_);

    const int dimensions[2] = {partition_.py, partition_.px};
    const int periodic[2] = {0, 0};
    check_mpi(MPI_Cart_create(parent, 2, dimensions, periodic, 0, &cart_),
              "MPI_Cart_create");
    if (cart_ == MPI_COMM_NULL) {
        throw std::runtime_error("MPI_Cart_create returned a null communicator");
    }

    check_mpi(MPI_Comm_rank(cart_, &rank_), "MPI_Comm_rank");
    int coordinates[2] = {0, 0};
    check_mpi(MPI_Cart_coords(cart_, rank_, 2, coordinates), "MPI_Cart_coords");
    block_ = make_mpi_block(partition_, coordinates[1], coordinates[0]);

    check_mpi(MPI_Cart_shift(cart_, 1, 1, &left_, &right_), "MPI_Cart_shift X");
    check_mpi(MPI_Cart_shift(cart_, 0, 1, &bottom_, &top_), "MPI_Cart_shift Y");

    check_mpi(MPI_Type_vector(block_.ny, 1, block_.nx + 2,
                              MPI_DOUBLE, &column_type_), "MPI_Type_vector");
    check_mpi(MPI_Type_commit(&column_type_), "MPI_Type_commit");
}

MpiDomain::~MpiDomain() {
    if (column_type_ != MPI_DATATYPE_NULL) {
        MPI_Type_free(&column_type_);
    }
    if (cart_ != MPI_COMM_NULL) {
        MPI_Comm_free(&cart_);
    }
}

void MpiDomain::exchange_halo(std::vector<double>& values) const {
    profiling::Timer halo_timer(profiling::Halo);
    if (values.size() != vector_size()) {
        throw std::invalid_argument("Halo exchange: incorrect local vector size");
    }

    const int nx = block_.nx;
    const int ny = block_.ny;

    for (int j = 1; j <= ny; ++j) {
        if (left_ == MPI_PROC_NULL) {
            values[index(0, j)] = 0.0;
        }
        if (right_ == MPI_PROC_NULL) {
            values[index(nx + 1, j)] = 0.0;
        }
    }
    for (int i = 1; i <= nx; ++i) {
        if (bottom_ == MPI_PROC_NULL) {
            values[index(i, 0)] = 0.0;
        }
        if (top_ == MPI_PROC_NULL) {
            values[index(i, ny + 1)] = 0.0;
        }
    }

    values[index(0, 0)] = 0.0;
    values[index(nx + 1, 0)] = 0.0;
    values[index(0, ny + 1)] = 0.0;
    values[index(nx + 1, ny + 1)] = 0.0;

    check_mpi(MPI_Sendrecv(values.data() + index(1, 1), 1, column_type_, left_, 101,
                           values.data() + index(nx + 1, 1), 1, column_type_, right_, 101,
                           cart_, MPI_STATUS_IGNORE), "MPI_Sendrecv X-left");

    check_mpi(MPI_Sendrecv(values.data() + index(nx, 1), 1, column_type_, right_, 102,
                           values.data() + index(0, 1), 1, column_type_, left_, 102,
                           cart_, MPI_STATUS_IGNORE), "MPI_Sendrecv X-right");

    check_mpi(MPI_Sendrecv(values.data() + index(1, 1), nx, MPI_DOUBLE, bottom_, 103,
                           values.data() + index(1, ny + 1), nx, MPI_DOUBLE, top_, 103,
                           cart_, MPI_STATUS_IGNORE), "MPI_Sendrecv Y-bottom");

    check_mpi(MPI_Sendrecv(values.data() + index(1, ny), nx, MPI_DOUBLE, top_, 104,
                           values.data() + index(1, 0), nx, MPI_DOUBLE, bottom_, 104,
                           cart_, MPI_STATUS_IGNORE), "MPI_Sendrecv Y-top");
}

}
