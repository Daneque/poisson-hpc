ARCH = sm_60
HOST_COMP = mpicc
NVCC = nvcc
NVFLAGS = -O3 -std=c++11 -arch=$(ARCH) -ccbin=$(HOST_COMP) -DOMPI_SKIP_MPICXX=1

all: test_kernels

test_kernels: test_kernels.cu pcg_kernels.cu pcg_kernels.cuh
	$(NVCC) $(NVFLAGS) test_kernels.cu pcg_kernels.cu -o $@ -lstdc++

clean:
	rm -f test_kernels

.PHONY: all clean
