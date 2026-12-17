#pragma once
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
namespace poisson { namespace profiling {
enum Stage { Init, Apply, Update, Direction, Restart, Residual, Halo, Allreduce, Count };
inline constexpr const char* names[Count]={"init","apply_inclusive","update_fused","direction","restart_inclusive","true_residual_inclusive","halo_inclusive","allreduce"};
using Clock=std::chrono::steady_clock;
struct Profile { std::array<double,Count> seconds{}; int threads=1; };
inline thread_local Profile* active=nullptr;
inline bool enabled(){const char* s=std::getenv("POISSON_PROFILE");return s && std::strcmp(s,"1")==0;}
inline void record_threads(int n){if(active)active->threads=n;}
struct Attach { Profile* prev; explicit Attach(Profile* p):prev(active){active=p;} ~Attach(){active=prev;} };
struct Timer { Profile* p; Stage stage; Clock::time_point start;
 explicit Timer(Stage s):p(active),stage(s){if(p)start=Clock::now();}
 void stop(){if(p){p->seconds[stage]+=std::chrono::duration<double>(Clock::now()-start).count();p=nullptr;}}
 ~Timer(){stop();} Timer(const Timer&)=delete; Timer& operator=(const Timer&)=delete;
};
inline void print(const double* v){auto flags=std::cout.flags(); auto precision=std::cout.precision();std::cout<<std::fixed<<std::setprecision(12);for(int i=0;i<Count;++i)std::cout<<"CPU phase "<<names[i]<<" (s): "<<v[i]<<'\n';std::cout.flags(flags);std::cout.precision(precision);}
} }
