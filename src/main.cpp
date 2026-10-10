
#include <iostream>

#ifdef _OPENMP
#include <omp.h>
#endif

int main() {
#ifdef _OPENMP
    int threads = 0;

    #pragma omp parallel
    {
        #pragma omp single
        {
            threads = omp_get_num_threads();
        }
    }

    std::cout << "OpenMP mode: "
              << threads << " threads\n";
#else
    std::cout << "Serial mode: 1 thread\n";
#endif

    return 0;
}
