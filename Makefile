NVCC ?= nvcc
ARCH ?= sm_87
CXX ?= g++
.PHONY: all clean cpu-check
all: partition p2_original
partition: src/partition.cu src/cpu.hpp baseline/fnn_cuda.cu
	$(NVCC) -std=c++17 -O3 -lineinfo -arch=$(ARCH) -Xcompiler=-fopenmp,-pthread -o $@ $<
p2_original: baseline/fnn_cuda.cu
	$(NVCC) -std=c++17 -O3 -arch=$(ARCH) -o $@ $<
cpu_check: src/cpu_check.cpp src/cpu.hpp
	$(CXX) -std=c++17 -O3 -fopenmp -o $@ $<
cpu-check: cpu_check
	for h in 64 128 256; do ./cpu_check models/h$$h.bin || exit 1; done
clean:
	rm -f partition p2_original cpu_check
