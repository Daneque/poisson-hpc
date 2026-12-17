#include "pcg_profile.hpp"
#include "pcg_hybrid.hpp"
#include "pcg_functional.hpp"
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace poisson {
namespace {
template<class T>
void sum(const MpiDomain& domain, const T* local, T* global, int count, MPI_Datatype type) {
    profiling::Timer reduce_timer(profiling::Allreduce);
    if (MPI_Allreduce(local, global, count, type, MPI_SUM, domain.communicator()) != MPI_SUCCESS) {
        MPI_Abort(domain.communicator(), 1);
        std::abort();
    }
}
void validate(const MpiPoissonSystem& system, const std::vector<double>& rhs,
              const PCGOptions& options) {
    const auto& domain = system.domain();
    double invalid = (!(options.update_tolerance > 0.0) ||
        !std::isfinite(options.update_tolerance) || options.max_iterations == 0 ||
        (options.test_reverse_step_at && !options.functional_control) ||
        rhs.size() != system.vector_size()) ? 1.0 : 0.0;
    if (rhs.size() == system.vector_size()) {
        for (int j=1; j<=domain.block().ny; ++j)
            for (int i=1; i<=domain.block().nx; ++i)
                if (!std::isfinite(rhs[domain.index(i,j)])) invalid = 1.0;
    }
    const double local[2] = {invalid, options.functional_control ? 1.0 : 0.0};
    double global[2]{};
    sum(domain,local,global,2,MPI_DOUBLE);
    if (global[0] != 0.0) throw std::invalid_argument("Hybrid PCG: invalid options or RHS");
    if (global[1] != 0.0 && global[1] != domain.size())
        throw std::invalid_argument("Hybrid PCG: inconsistent functional control across ranks");
}

}

PCGResult solve_pcg_hybrid(const MpiPoissonSystem& system,
    const std::vector<double>& rhs, const PCGOptions& options, int* threads_used) {

    profiling::Timer setup_timer(profiling::Init);

    detail::require_funneled_main_thread();
    validate(system,rhs,options);
    const auto& domain = system.domain();
    const auto& block = domain.block();
    const auto stride = domain.stride();
    const auto& inverse = system.inverse_diagonal();
    const bool control = options.functional_control;
    const double cell_area = 1.0/std::sqrt(system.inv_hx2()*system.inv_hy2());
    PCGResult result;
    result.solution.assign(system.vector_size(),0.0);
    const auto& part = domain.partition();
    const std::size_t unknowns = static_cast<std::size_t>(part.m-1)*(part.n-1);
    result.iteration_limit = std::min(options.max_iterations, unknowns);
    const double growth_tolerance = detail::functional_relative_tolerance(unknowns);
    std::vector<double> r(rhs), z(system.vector_size(),0.0), p(system.vector_size(),0.0),
        q(system.vector_size(),0.0), candidate(control ? system.vector_size():0,0.0);
    detail::FunctionalValue<double> previous{};
    double initial_squared=0.0, local_rho=0.0, rho=0.0, curvature=0.0;
    double alpha=0.0,beta=0.0, update_squared=0.0, next_rho=0.0, functional=0.0, scale=0.0;
    double true_squared=0.0;
    int initial_nonzero=0, true_nonzero=0;
    bool stop=false, rejected=false, verify_exact=false, initially_exact=false;
    int breakdown=0;

    setup_timer.stop();
    #pragma omp parallel
    {
        #pragma omp master
        { if (threads_used) *threads_used = omp_get_num_threads(); }
        profiling::Timer init_timer(profiling::Init);
        profiling::record_threads(omp_get_num_threads());
        #pragma omp for schedule(static) reduction(+:initial_squared,local_rho) reduction(|:initial_nonzero)
        for (int j=1; j<=block.ny; ++j) {
            const auto row=static_cast<std::size_t>(j)*stride;
            for(int i=1;i<=block.nx;++i) {
                const auto k=row+static_cast<std::size_t>(i);
                initial_squared += r[k]*r[k];
                initial_nonzero |= (r[k] != 0.0);
                z[k]=inverse[k]*r[k];
                p[k]=z[k];
                local_rho += r[k]*z[k];
            }
        }
        #pragma omp master
        {
            const double local[3]={initial_squared,local_rho,static_cast<double>(initial_nonzero)};
            double global[3]{};
            sum(domain,local,global,3,MPI_DOUBLE);
            rho=global[1];
            if (!std::isfinite(global[0]) || global[0]<0.0) { breakdown=1; stop=true; }
            else {
                result.initial_residual_norm=std::sqrt(global[0]);
                if (global[0]==0.0) {
                    stop=true;
                    if (global[2]!=0.0) breakdown=2;
                    else { initially_exact=true; result.converged=true; result.stop_reason=StopReason::ExactSolution; }
                } else if (!(rho>0.0) || !std::isfinite(rho)) { breakdown=3; stop=true; }
            }
        }
        #pragma omp barrier
        init_timer.stop();
        while (!stop) {
            profiling::Timer apply_timer(profiling::Apply);
            apply_operator_and_dot_hybrid_for(system,p,q,curvature);
            apply_timer.stop();
            #pragma omp master
            {
                double global=0.0;
                sum(domain,&curvature,&global,1,MPI_DOUBLE);
                if (!(global>0.0) || !std::isfinite(global)) { breakdown=4; stop=true; }
                else {
                    alpha=rho/global;
                    if (!(alpha>0.0) || !std::isfinite(alpha)) { breakdown=5; stop=true; }
                }
                if (options.test_reverse_step_at==result.iterations+1) alpha=-alpha;
                update_squared=next_rho=functional=scale=0.0;
                rejected=false;
            }
            #pragma omp barrier
            if (stop) break;
            auto& trial=control?candidate:result.solution;
            profiling::Timer update_timer(profiling::Update);
            #pragma omp for schedule(static) reduction(+:update_squared,next_rho,functional,scale)
            for (int j=1;j<=block.ny;++j) {
                const auto row=static_cast<std::size_t>(j)*stride;
                for(int i=1;i<=block.nx;++i) {
                    const auto k=row+static_cast<std::size_t>(i);
                    const double step=alpha*p[k];
                    trial[k]=result.solution[k]+step;
                    r[k]-=alpha*q[k];
                    z[k]=inverse[k]*r[k];
                    update_squared+=step*step;
                    next_rho+=r[k]*z[k];
                    if(control) detail::accumulate_recursive(rhs[k],r[k],trial[k],functional,scale);
                }
            }
            update_timer.stop();
            #pragma omp master
            {
                const double local[4]={update_squared,next_rho,functional,scale};
                double global[4]{};
                sum(domain,local,global,control?4:2,MPI_DOUBLE);
                ++result.iterations;
                if (!std::isfinite(global[0]) || global[0]<0.0) { breakdown=6; stop=true; }
                if (!stop && control) {
                    const detail::FunctionalValue<double> current{global[2],global[3]};
                    if (!detail::valid_functional(current)) { breakdown=7; stop=true; }
                    else if (detail::significant_growth(previous,current,growth_tolerance)) {
                        ++result.functional_checks;
                        rejected=true;
                        ++result.functional_rejections;
                        if (result.iterations>=result.iteration_limit) stop=true;
                        local_rho=functional=scale=0.0;
                    }
                    if (!stop && !rejected) {
                        result.solution.swap(candidate);
                        previous=current;
                    }
                }
                if (!stop && !rejected) {
                    ++result.accepted_iterations;
                    result.final_update_norm_e=std::sqrt(cell_area*global[0]);
                    if (result.final_update_norm_e<options.update_tolerance) {
                        result.converged=true; result.stop_reason=StopReason::UpdateTolerance; stop=true;
                    } else if (global[1]<0.0 || !std::isfinite(global[1])) { breakdown=8; stop=true; }
                    else if (global[1]==0.0) { verify_exact=true; stop=true; }
                    else if (result.iterations>=result.iteration_limit) stop=true;
                    else {
                        beta=global[1]/rho;
                        if (beta<0.0 || !std::isfinite(beta)) { breakdown=9; stop=true; }
                        else rho=global[1];
                    }
                }
            }
            #pragma omp barrier
            if(stop) break;
            if(rejected) {

profiling::Timer restart_timer(profiling::Restart);

                apply_operator_hybrid_for(system,result.solution,q);
                #pragma omp for schedule(static) reduction(+:local_rho,functional,scale)
                for(int j=1;j<=block.ny;++j) {
                    const auto row=static_cast<std::size_t>(j)*stride;
                    for(int i=1;i<=block.nx;++i) {
                        const auto k=row+static_cast<std::size_t>(i);
                        r[k]=rhs[k]-q[k];
                        z[k]=inverse[k]*r[k];
                        p[k]=z[k];
                        local_rho+=r[k]*z[k];
                        detail::accumulate_recursive(rhs[k],r[k],result.solution[k],functional,scale);
                    }
                }
                #pragma omp master
                {
                    const double local[3]={local_rho,functional,scale};
                    double global[3]{};
                    sum(domain,local,global,3,MPI_DOUBLE);
                    rho=global[0]; previous={global[1],global[2]};
                    if(rho<0.0 || !std::isfinite(rho) || !detail::valid_functional(previous)) {
                        breakdown=10; stop=true;
                    } else if(rho==0.0) { verify_exact=true; stop=true; }
                    else ++result.functional_restarts;
                }
                #pragma omp barrier
                continue;
            }
            profiling::Timer dir_timer(profiling::Direction);
            #pragma omp for schedule(static)
            for(int j=1;j<=block.ny;++j) {
                const auto row=static_cast<std::size_t>(j)*stride;
                for(int i=1;i<=block.nx;++i) {
                    const auto k=row+static_cast<std::size_t>(i);
                    p[k]=z[k]+beta*p[k];
                }
            }
        }
        if (!breakdown && !initially_exact) {

profiling::Timer residual_timer(profiling::Residual);

            apply_operator_hybrid_for(system,result.solution,q);
            #pragma omp for schedule(static) reduction(+:true_squared) reduction(|:true_nonzero)
            for(int j=1;j<=block.ny;++j) {
                const auto row=static_cast<std::size_t>(j)*stride;
                for(int i=1;i<=block.nx;++i) {
                    const auto k=row+static_cast<std::size_t>(i);
                    const double delta=rhs[k]-q[k];
                    true_squared+=delta*delta;
                    true_nonzero|=(delta!=0.0);
                }
            }
            #pragma omp master
            {
                const double local[2]={true_squared,static_cast<double>(true_nonzero)};
                double global[2]{};
                sum(domain,local,global,2,MPI_DOUBLE);
                if(!std::isfinite(global[0]) || global[0]<0.0) breakdown=11;
                else {
                    result.final_residual_norm=std::sqrt(global[0]);
                    result.relative_residual=result.final_residual_norm/result.initial_residual_norm;
                    if(verify_exact) {
                        if(global[1]!=0.0) breakdown=12;
                        else { result.converged=true; result.stop_reason=StopReason::ExactSolution; }
                    }
                }
            }
        }
    }
    if (breakdown==12) throw std::runtime_error("Hybrid PCG breakdown: zero rho with nonzero true residual");
    if (breakdown) throw std::runtime_error("Hybrid PCG breakdown at stage "+std::to_string(breakdown));
    return result;
}
PCGResult solve_pcg_hybrid(const MpiPoissonSystem& system, const PCGOptions& options,
                          int* threads_used) {
    return solve_pcg_hybrid(system,system.rhs(),options,threads_used);
}
}
