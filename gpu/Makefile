ARCH = sm_60
HOST_COMP = mpicc
NVCC = nvcc
CUDA_HOME ?= /usr/local/cuda-10.2
CPU_CXX ?= /opt/rh/devtoolset-9/root/usr/bin/g++
MPICXX ?= mpicxx
CPU_ROOT ?= ..
NVFLAGS = -O3 -std=c++11 -arch=$(ARCH) -ccbin=$(HOST_COMP) -DOMPI_SKIP_MPICXX=1
CPPFLAGS_GPU = -I$(CPU_ROOT)/include -I$(CUDA_HOME)/include -DOMPI_SKIP_MPICXX=1
HOST_CXX = env OMPI_CXX=$(CPU_CXX) $(MPICXX)
HOST_FLAGS = -O3 -DNDEBUG -std=c++17
CUDA_LIBS = -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart
BUILD = build/$(ARCH)
CPU_FILES = geometry grid mpi_domain operator_mpi mpi_solution
CPU_OBJS = $(addprefix $(BUILD)/,$(addsuffix .o,$(CPU_FILES)))
GPU_OBJS = $(BUILD)/pcg_gpu.o $(BUILD)/pcg_kernels.o

all: test_kernels poisson_gpu test_solver

$(BUILD):
	mkdir -p $@

$(BUILD)/pcg_kernels.o: pcg_kernels.cu pcg_kernels.cuh | $(BUILD)
	env OMPI_CC=/usr/bin/gcc $(NVCC) $(NVFLAGS) -c $< -o $@

$(BUILD)/%.o: $(CPU_ROOT)/src/%.cpp | $(BUILD)
	$(HOST_CXX) $(HOST_FLAGS) $(CPPFLAGS_GPU) -MMD -MP -c $< -o $@

$(BUILD)/%.o: %.cpp | $(BUILD)
	$(HOST_CXX) $(HOST_FLAGS) $(CPPFLAGS_GPU) -MMD -MP -c $< -o $@

test_kernels: test_kernels.cu pcg_kernels.cu pcg_kernels.cuh
	env OMPI_CC=/usr/bin/gcc $(NVCC) $(NVFLAGS) test_kernels.cu pcg_kernels.cu -o $@ -lstdc++

poisson_gpu: $(BUILD)/main_gpu.o $(CPU_OBJS) $(GPU_OBJS)
	$(HOST_CXX) $^ $(CUDA_LIBS) -o $@

test_solver: $(BUILD)/test_solver.o $(BUILD)/pcg_mpi.o $(CPU_OBJS) $(GPU_OBJS)
	$(HOST_CXX) $^ $(CUDA_LIBS) -o $@

-include $(wildcard $(BUILD)/*.d)

clean:
	rm -rf build test_kernels poisson_gpu test_solver

.PHONY: all clean
