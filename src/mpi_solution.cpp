#include "mpi_solution.hpp"

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace poisson {
namespace {

void check_mpi(int code, const char* operation) {
    if (code != MPI_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed");
    }
}

}

std::vector<double> gather_mpi_solution(const MpiDomain& domain,
                                        const std::vector<double>& local_solution,
                                        int root) {
    const auto& block = domain.block();
    if (root < 0 || root >= domain.size() ||
        local_solution.size() != domain.vector_size()) {
        throw std::invalid_argument("MPI solution gather: invalid root or local vector");
    }

    const std::size_t local_size =
        static_cast<std::size_t>(block.nx) * static_cast<std::size_t>(block.ny);
    if (local_size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("MPI solution gather: local block exceeds MPI count range");
    }
    const int local_count = static_cast<int>(local_size);
    std::vector<double> packed(local_size);
    std::size_t position = 0;
    for (int j = 1; j <= block.ny; ++j) {
        for (int i = 1; i <= block.nx; ++i) {
            packed[position++] = local_solution[domain.index(i, j)];
        }
    }

    std::vector<int> counts;
    if (domain.rank() == root) {
        counts.resize(static_cast<std::size_t>(domain.size()));
    }
    check_mpi(MPI_Gather(&local_count, 1, MPI_INT,
                         domain.rank() == root ? counts.data() : nullptr,
                         1, MPI_INT, root, domain.communicator()), "MPI_Gather counts");

    std::vector<int> displacements;
    std::vector<double> received;
    if (domain.rank() == root) {
        displacements.resize(counts.size());
        std::size_t total = 0;
        for (std::size_t r = 0; r < counts.size(); ++r) {
            if (counts[r] < 0 || total > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                throw std::overflow_error("MPI solution gather: total count exceeds MPI range");
            }
            displacements[r] = static_cast<int>(total);
            total += static_cast<std::size_t>(counts[r]);
        }
        if (total > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error("MPI solution gather: total count exceeds MPI range");
        }
        received.resize(total);
    }

    check_mpi(MPI_Gatherv(packed.data(), local_count, MPI_DOUBLE,
                          domain.rank() == root ? received.data() : nullptr,
                          domain.rank() == root ? counts.data() : nullptr,
                          domain.rank() == root ? displacements.data() : nullptr,
                          MPI_DOUBLE, root, domain.communicator()), "MPI_Gatherv solution");

    if (domain.rank() != root) {
        return {};
    }

    const auto& partition = domain.partition();
    const std::size_t stride = static_cast<std::size_t>(partition.m + 1);
    std::vector<double> full(stride * static_cast<std::size_t>(partition.n + 1), 0.0);
    std::size_t assigned = 0;
    for (int rank = 0; rank < domain.size(); ++rank) {
        int coordinates[2] = {0, 0};
        check_mpi(MPI_Cart_coords(domain.communicator(), rank, 2, coordinates),
                  "MPI_Cart_coords in gather");
        const MpiBlock current = make_mpi_block(partition, coordinates[1], coordinates[0]);
        const std::size_t expected =
            static_cast<std::size_t>(current.nx) * static_cast<std::size_t>(current.ny);
        if (static_cast<std::size_t>(counts[static_cast<std::size_t>(rank)]) != expected) {
            throw std::runtime_error("MPI solution gather: inconsistent block sizes");
        }
        std::size_t offset = static_cast<std::size_t>(displacements[static_cast<std::size_t>(rank)]);
        for (int j = current.j_begin; j <= current.j_end; ++j) {
            for (int i = current.i_begin; i <= current.i_end; ++i) {
                full[static_cast<std::size_t>(j) * stride + static_cast<std::size_t>(i)] =
                    received[offset++];
                ++assigned;
            }
        }
    }
    if (assigned != static_cast<std::size_t>(partition.m - 1) *
                    static_cast<std::size_t>(partition.n - 1)) {
        throw std::runtime_error("MPI solution gather: incomplete interior grid");
    }
    return full;
}

}
