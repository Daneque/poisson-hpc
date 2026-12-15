#pragma once

#include <mpi.h>

#include <cstddef>
#include <vector>

namespace poisson {

struct MpiPartition {
    int m;
    int n;
    int px;
    int py;
};

struct MpiBlock {
    int coord_x;
    int coord_y;
    int cell_i_begin;
    int cell_i_end;
    int cell_j_begin;
    int cell_j_end;
    int i_begin;
    int i_end;
    int j_begin;
    int j_end;
    int nx;
    int ny;
    int geometric_nx;
    int geometric_ny;
};

[[nodiscard]] MpiPartition choose_mpi_partition(int m, int n, int processes);
[[nodiscard]] MpiBlock make_mpi_block(const MpiPartition& partition,
                                      int coord_x, int coord_y);

class MpiDomain {
public:
    MpiDomain(int m, int n, MPI_Comm parent = MPI_COMM_WORLD);
    ~MpiDomain();

    MpiDomain(const MpiDomain&) = delete;
    MpiDomain& operator=(const MpiDomain&) = delete;
    MpiDomain(MpiDomain&&) = delete;
    MpiDomain& operator=(MpiDomain&&) = delete;

    [[nodiscard]] int rank() const noexcept { return rank_; }
    [[nodiscard]] int size() const noexcept { return size_; }
    [[nodiscard]] int left() const noexcept { return left_; }
    [[nodiscard]] int right() const noexcept { return right_; }
    [[nodiscard]] int bottom() const noexcept { return bottom_; }
    [[nodiscard]] int top() const noexcept { return top_; }
    [[nodiscard]] MPI_Comm communicator() const noexcept { return cart_; }
    [[nodiscard]] const MpiPartition& partition() const noexcept { return partition_; }
    [[nodiscard]] const MpiBlock& block() const noexcept { return block_; }

    [[nodiscard]] std::size_t stride() const noexcept {
        return static_cast<std::size_t>(block_.nx + 2);
    }
    [[nodiscard]] std::size_t vector_size() const noexcept {
        return stride() * static_cast<std::size_t>(block_.ny + 2);
    }
    [[nodiscard]] std::size_t index(int local_i, int local_j) const noexcept {
        return static_cast<std::size_t>(local_j) * stride()
             + static_cast<std::size_t>(local_i);
    }
    [[nodiscard]] int global_i(int local_i) const noexcept {
        return block_.i_begin + local_i - 1;
    }
    [[nodiscard]] int global_j(int local_j) const noexcept {
        return block_.j_begin + local_j - 1;
    }

    void exchange_halo(std::vector<double>& values) const;

private:
    MpiPartition partition_{};
    MpiBlock block_{};
    MPI_Comm cart_ = MPI_COMM_NULL;
    MPI_Datatype column_type_ = MPI_DATATYPE_NULL;
    int rank_ = -1;
    int size_ = 0;
    int left_ = MPI_PROC_NULL;
    int right_ = MPI_PROC_NULL;
    int bottom_ = MPI_PROC_NULL;
    int top_ = MPI_PROC_NULL;
};

}
