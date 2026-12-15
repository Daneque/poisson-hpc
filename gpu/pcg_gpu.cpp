#include "pcg_gpu.hpp"
#include "pcg_kernels.cuh"
#include "pcg_functional.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace poisson {
namespace {
using poisson_gpu::Sums;
void cuda_check(cudaError_t e, const char* op) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));
}
void mpi_check(int e) {
    if (e != MPI_SUCCESS) throw std::runtime_error("MPI operation failed");
}
#define CUDA(call) cuda_check((call), #call)
struct Timer {
    double& seconds;
    double start = MPI_Wtime();
    ~Timer() { seconds += MPI_Wtime()-start; }
};
template<class T> struct Device {
    T* ptr = nullptr;
    explicit Device(std::size_t n) { CUDA(cudaMalloc(reinterpret_cast<void**>(&ptr), n*sizeof(T))); }
    ~Device() { if (ptr) cudaFree(ptr); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
struct Pinned {
    double* ptr = nullptr;
    explicit Pinned(std::size_t n) { CUDA(cudaMallocHost(reinterpret_cast<void**>(&ptr),n*sizeof(double))); }
    ~Pinned() { if(ptr) cudaFreeHost(ptr); }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
};
void select_device(const MpiDomain& domain) {
    MPI_Comm local;
    mpi_check(MPI_Comm_split_type(domain.communicator(), MPI_COMM_TYPE_SHARED,
                                  domain.rank(), MPI_INFO_NULL, &local));
    int rank, size, count;
    mpi_check(MPI_Comm_rank(local,&rank));
    mpi_check(MPI_Comm_size(local,&size));
    mpi_check(MPI_Comm_free(&local));
    CUDA(cudaGetDeviceCount(&count));
    if (count < size) throw std::runtime_error("One visible GPU per local MPI rank is required");
    CUDA(cudaSetDevice(rank));
    char pci[32]; CUDA(cudaDeviceGetPCIBusId(pci,sizeof(pci),rank));
    std::cout << "GPU rank " << domain.rank() << " PCI " << pci << std::endl;
}
Sums reduce(const MpiDomain& domain, Sums local, int count, GpuTimes& times) {
    Timer timer{times.allreduce};
    Sums global{};
    mpi_check(MPI_Allreduce(local.v,global.v,count,MPI_DOUBLE,MPI_SUM,domain.communicator()));
    return global;
}
class Halo {
    const MpiDomain& d;
    int nx, ny;
    std::size_t pitch;
    Pinned send, recv;
public:
    explicit Halo(const MpiDomain& dom): d(dom), nx(d.block().nx), ny(d.block().ny),
        pitch(d.stride()*sizeof(double)), send(2ULL*(nx+ny)), recv(2ULL*(nx+ny)) {}
    void exchange(double* v, GpuTimes& times) {
        const int peer[4]={d.left(),d.right(),d.bottom(),d.top()};
        const int n[4]={ny,ny,nx,nx};
        const std::size_t offset[4]={0,static_cast<std::size_t>(ny),2ULL*ny,2ULL*ny+nx};
        const std::size_t from[4]={d.index(1,1),d.index(nx,1),d.index(1,1),d.index(1,ny)};
        const std::size_t to[4]={d.index(0,1),d.index(nx+1,1),d.index(1,0),d.index(1,ny+1)};
        {
            Timer timer{times.halo_d2h};
            for(int i=0;i<4;++i) if(peer[i]!=MPI_PROC_NULL) {
                if(i<2) CUDA(cudaMemcpy2D(send.ptr+offset[i],sizeof(double),v+from[i],pitch,
                                          sizeof(double),n[i],cudaMemcpyDeviceToHost));
                else CUDA(cudaMemcpy(send.ptr+offset[i],v+from[i],n[i]*sizeof(double),cudaMemcpyDeviceToHost));
            }
        }
        {
            Timer timer{times.halo_mpi};
            for(int i=0;i<4;++i) {
                const int opposite=i^1;
                if(peer[i]==MPI_PROC_NULL && peer[opposite]==MPI_PROC_NULL) continue;
                mpi_check(MPI_Sendrecv(send.ptr+offset[i],n[i],MPI_DOUBLE,peer[i],101+i,
                    recv.ptr+offset[opposite],n[opposite],MPI_DOUBLE,peer[opposite],101+i,
                    d.communicator(),MPI_STATUS_IGNORE));
            }
        }
        {
            Timer timer{times.halo_h2d};
            for(int i=0;i<4;++i) if(peer[i]!=MPI_PROC_NULL) {
                if(i<2) CUDA(cudaMemcpy2D(v+to[i],pitch,recv.ptr+offset[i],sizeof(double),
                                          sizeof(double),n[i],cudaMemcpyHostToDevice));
                else CUDA(cudaMemcpy(v+to[i],recv.ptr+offset[i],n[i]*sizeof(double),cudaMemcpyHostToDevice));
            }
        }
        // Exterior halos are initialized to zero and never updated.
    }
};
void check_norm(double x) {
    if (!std::isfinite(x) || x < 0) throw std::runtime_error("Invalid PCG norm");
}
void positive(double x) {
    if (!std::isfinite(x) || !(x > 0)) throw std::runtime_error("Invalid positive PCG scalar");
}
}
PCGResult solve_pcg_gpu(const MpiPoissonSystem& system, const std::vector<double>& rhs,
                        const PCGOptions& opts, GpuTimes* output) {
    const auto& d=system.domain();
    const int nx=d.block().nx, ny=d.block().ny;
    const int capacity=poisson_gpu::workspace_size(nx,ny);
    const auto count=d.vector_size(), bytes=count*sizeof(double);
    const auto unknowns=static_cast<std::size_t>(d.partition().m-1)*(d.partition().n-1);
    GpuTimes times;
    const double init_start=MPI_Wtime();
    bool invalid=capacity<=0 || rhs.size()!=count || !std::isfinite(opts.update_tolerance)
        || opts.update_tolerance<=0 || !opts.max_iterations
        || (opts.test_reverse_step_at && !opts.functional_control);
    if(rhs.size()==count) for(int j=1;j<=ny;++j) for(int i=1;i<=nx;++i)
        invalid=invalid || !std::isfinite(rhs[d.index(i,j)]);
    auto validation=reduce(d,Sums{{invalid?1.0:0.0,opts.functional_control?1.0:0.0,0,0}},2,times);
    if(validation.v[0] || (validation.v[1]!=0 && validation.v[1]!=d.size()))
        throw std::invalid_argument("Invalid GPU PCG options or RHS");
    select_device(d);
    PCGResult result;
    result.iteration_limit=std::min(opts.max_iterations,unknowns);
    const double area=1.0/std::sqrt(system.inv_hx2()*system.inv_hy2());
    const double growth=detail::functional_relative_tolerance(unknowns);
    double finish_start=0;
    {
    Device<double> b(count), diag(count), inv(count), x(count), trial(count), r(count), z(count), p(count), q(count);
    Device<Sums> first(capacity), second(capacity);
    poisson_gpu::Workspace work{first.ptr,second.ptr};
    Halo halo(d);
    for(double* v:{x.ptr,trial.ptr,r.ptr,z.ptr,p.ptr,q.ptr}) CUDA(cudaMemset(v,0,bytes));
    CUDA(cudaMemcpy(b.ptr,rhs.data(),bytes,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(diag.ptr,system.diagonal().data(),bytes,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(inv.ptr,system.inverse_diagonal().data(),bytes,cudaMemcpyHostToDevice));
    times.init += MPI_Wtime()-init_start;
    auto apply=[&](double* v) {
        halo.exchange(v,times);
        Sums local{};
        { Timer timer{times.apply}; CUDA(poisson_gpu::apply_dot(nx,ny,system.inv_hx2(),system.inv_hy2(),diag.ptr,v,q.ptr,work,&local)); }
        return local;
    };
    auto recover=[&]() {
        Sums local{};
        { Timer timer{times.recover}; CUDA(poisson_gpu::recover(nx,ny,x.ptr,b.ptr,inv.ptr,q.ptr,r.ptr,z.ptr,p.ptr,work,&local)); }
        return reduce(d,local,4,times);
    };
    auto residual=[&]() {
        Sums local{};
        { Timer timer{times.residual}; CUDA(poisson_gpu::residual(nx,ny,b.ptr,q.ptr,work,&local)); }
        return reduce(d,local,2,times);
    };
    auto state=recover();
    check_norm(state.v[1]);
    result.initial_residual_norm=std::sqrt(state.v[1]);
    double rho=state.v[0];
    detail::FunctionalValue<double> previous{};
    bool verify_exact=false;
    if(result.initial_residual_norm==0) {
        if(residual().v[1]!=0) throw std::runtime_error("Initial residual underflow");
        result.converged=true;
        result.stop_reason=StopReason::ExactSolution;
    } else {
        positive(rho);
        for(std::size_t iter=0;iter<result.iteration_limit;++iter) {
            double curvature=reduce(d,apply(p.ptr),1,times).v[0];
            positive(curvature);
            double alpha=rho/curvature;
            positive(alpha);
            if(opts.test_reverse_step_at==iter+1) alpha=-alpha;
            Sums local{};
            { Timer timer{times.update}; CUDA(poisson_gpu::update(nx,ny,alpha,x.ptr,b.ptr,inv.ptr,p.ptr,q.ptr,r.ptr,z.ptr,trial.ptr,work,&local)); }
            const auto next=reduce(d,local,opts.functional_control?4:2,times);
            check_norm(next.v[0]);
            result.iterations=iter+1;
            if(opts.functional_control) {
                const detail::FunctionalValue<double> current{next.v[2],next.v[3]};
                if(!detail::valid_functional(current)) throw std::runtime_error("Invalid PCG functional");
                if(detail::significant_growth(previous,current,growth)) {
                    ++result.functional_checks; ++result.functional_rejections;
                    if(result.iterations>=result.iteration_limit) break;
                    apply(x.ptr);
                    state=recover(); rho=state.v[0]; previous={state.v[2],state.v[3]};
                    check_norm(rho);
                    if(!detail::valid_functional(previous)) throw std::runtime_error("Invalid restart functional");
                    if(rho==0) { verify_exact=true; break; }
                    ++result.functional_restarts;
                    continue;
                }
                previous=current;
            }
            std::swap(x.ptr,trial.ptr);
            ++result.accepted_iterations;
            result.final_update_norm_e=std::sqrt(area*next.v[0]);
            if(result.final_update_norm_e<opts.update_tolerance) {
                result.converged=true; result.stop_reason=StopReason::UpdateTolerance; break;
            }
            check_norm(next.v[1]);
            if(next.v[1]==0) { verify_exact=true; break; }
            if(result.iterations>=result.iteration_limit) break;
            double beta=next.v[1]/rho;
            check_norm(beta);
            { Timer timer{times.direction}; CUDA(poisson_gpu::direction(nx,ny,beta,z.ptr,p.ptr)); CUDA(cudaDeviceSynchronize()); }
            rho=next.v[1];
        }
        apply(x.ptr);
        auto final=residual();
        check_norm(final.v[0]);
        result.final_residual_norm=std::sqrt(final.v[0]);
        result.relative_residual=result.final_residual_norm/result.initial_residual_norm;
        if(verify_exact) {
            if(final.v[1]!=0) throw std::runtime_error("Zero rho with nonzero true residual");
            result.converged=true; result.stop_reason=StopReason::ExactSolution;
        }
    }
    finish_start=MPI_Wtime();
    result.solution.resize(count);
    CUDA(cudaMemcpy(result.solution.data(),x.ptr,bytes,cudaMemcpyDeviceToHost));
    // Freeing the device buffers is part of solver completion.
    }
    times.finish += MPI_Wtime()-finish_start;
    if(output) *output=times;
    return result;
}
PCGResult solve_pcg_gpu(const MpiPoissonSystem& system,const PCGOptions& opts,GpuTimes* times) {
    return solve_pcg_gpu(system,system.rhs(),opts,times);
}
}
