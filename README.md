# Решение уравнения Пуассона

## Сборка

На «Полюсе» из корня проекта:

```bash
source /opt/rh/devtoolset-9/enable
module load OpenMPI/4.0.2
export OMPI_CXX="$(command -v g++)"

mkdir -p build/cpu
FLAGS="-O3 -DNDEBUG -std=c++17 -Iinclude"
CORE="src/geometry.cpp src/grid.cpp src/operator.cpp src/pcg.cpp"
MPI_CORE="src/mpi_domain.cpp src/operator_mpi.cpp src/mpi_solution.cpp"

g++ $FLAGS $CORE src/main.cpp src/functional_diagnostics.cpp -o build/cpu/poisson_serial
g++ $FLAGS -fopenmp $CORE src/operator_omp.cpp src/pcg_omp.cpp src/main.cpp -o build/cpu/poisson_omp
mpicxx $FLAGS $CORE $MPI_CORE src/pcg_mpi.cpp src/main_mpi.cpp -o build/cpu/poisson_mpi
mpicxx $FLAGS -fopenmp -DPOISSON_HYBRID=1 $CORE $MPI_CORE src/operator_hybrid.cpp src/pcg_hybrid.cpp src/main_mpi.cpp -o build/cpu/poisson_hybrid

make -C gpu ARCH=sm_60 HOST_COMP=mpicc
```

Для GPU с compute capability 3.5: `make -C gpu ARCH=sm_35 HOST_COMP=mpicc`.

При наличии CMake CPU-версии можно собрать командами:

```bash
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu -j4
```

## Запуск

На одном вычислительном узле, в пределах выделенных ресурсов LSF:

```bash
module load OpenMPI/4.0.2
export OMPI_MCA_btl=self,vader
export OMP_DYNAMIC=FALSE OMP_PROC_BIND=spread OMP_PLACES=cores
export OMP_NUM_THREADS=1
mpirun -np 1 --bind-to core ./build/cpu/poisson_serial 800 1200
OMP_NUM_THREADS=20 mpirun -np 1 --map-by slot:PE=20 --bind-to core ./build/cpu/poisson_omp 800 1200
mpirun -np 20 --bind-to core ./build/cpu/poisson_mpi 800 1200
OMP_NUM_THREADS=5 mpirun -np 4 --map-by slot:PE=5 --bind-to core ./build/cpu/poisson_hybrid 800 1200
OMP_NUM_THREADS=8 OMP_PLACES=threads mpirun -np 20 --bind-to core ./build/cpu/poisson_hybrid 800 1200
mpirun -np 1 --bind-to core ./gpu/poisson_gpu 800 1200
mpirun -np 2 --bind-to core ./gpu/poisson_gpu 800 1200
```

Режим 20 × 8 требует узла с SMT8; для MPI+CUDA выделяется по одному GPU на процесс. Для подробного профилирования установить `export POISSON_PROFILE=1`.
