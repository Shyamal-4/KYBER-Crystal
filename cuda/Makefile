# ML-KEM CUDA -- build & test.   `make help` lists the targets.
CXX      ?= g++
CXXFLAGS ?= -std=c++14 -O2 -Wall -Wextra -Wno-unused-function -Iinclude
NVCC     ?= nvcc
# Default GPU architectures: Turing(75, first with INT8 WMMA on consumer), Ampere(80/86). Override: make CUDA_ARCHS="89 90"
CUDA_ARCHS ?= 75 80 86
GENCODE  := $(foreach a,$(CUDA_ARCHS),-gencode arch=compute_$(a),code=sm_$(a)) -gencode arch=compute_$(lastword $(CUDA_ARCHS)),code=compute_$(lastword $(CUDA_ARCHS))
NVFLAGS  ?= -std=c++17 -O3 -lineinfo -Xcompiler -Wno-unused-function -Iinclude $(GENCODE)
B        := build

help:
	@echo "CPU (no GPU needed):"
	@echo "  make test-cpu        ML-KEM-768 known-answer + behaviour tests (both NTT back-ends)"
	@echo "  make test-cpu-all    same for ML-KEM-512/768/1024"
	@echo "  make test-asan       768 tests under AddressSanitizer + UBSan"
	@echo "  make test-cuda-emu   run the REAL kernel sources + tests/test_cuda.cu on a CPU emulation of CUDA"
	@echo "  make timing          dudect-style timing check of decaps (CPU build)"
	@echo "  make lib-cpu         build/libmlkem_cpu.so  (C interface, used by the Python package)"
	@echo "  make test-python     Python binding tests against the NIST vectors (CPU library)"
	@echo "GPU (needs CUDA toolkit + NVIDIA GPU):"
	@echo "  make cuda            build libkyber_cuda objects, demo, GPU tests"
	@echo "  make test-cuda       run GPU tests (compares GPU output with CPU reference)"
	@echo "  make bench           throughput benchmark, ALU vs Tensor-Core NTT"
	@echo "  make lib-gpu         build/libmlkem_gpu.so  (Python: backend='gpu')"
	@echo "  make timing-gpu      dudect-style timing test of GPU decapsulation (valid/tampered/warp-mixed)"
	@echo "  make check-sass      static check of the compiled GPU code for data-dependent branches in secret code"
	@echo "  make check-cuda      compile only (no GPU needed) -- syntax/ptxas check"

$(B):
	mkdir -p $(B)

# ----------------------------------------------------------------- CPU tests
$(B)/test_cpu_%: tests/test_cpu.cpp include/*.h | $(B)
	$(CXX) $(CXXFLAGS) -DKYBER_K=$* $< -o $@

test-cpu: $(B)/test_cpu_3
	./$(B)/test_cpu_3 tests/kat/mlkem768.txt tests/kat/ntt_vectors.txt

test-cpu-all: $(B)/test_cpu_2 $(B)/test_cpu_3 $(B)/test_cpu_4
	./$(B)/test_cpu_2 tests/kat/mlkem512.txt  tests/kat/ntt_vectors.txt
	./$(B)/test_cpu_3 tests/kat/mlkem768.txt  tests/kat/ntt_vectors.txt
	./$(B)/test_cpu_4 tests/kat/mlkem1024.txt tests/kat/ntt_vectors.txt

test-asan: tests/test_cpu.cpp include/*.h | $(B)
	$(CXX) $(CXXFLAGS) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -DKYBER_K=3 $< -o $(B)/test_asan
	./$(B)/test_asan tests/kat/mlkem768.txt tests/kat/ntt_vectors.txt

timing: tests/timing_ct.cpp include/*.h | $(B)
	$(CXX) $(CXXFLAGS) -O2 -DKYBER_K=3 $< -o $(B)/timing_ct
	./$(B)/timing_ct

# --- run the CUDA kernels (unmodified) on CPU threads: no GPU required -----
test-cuda-emu: src/kyber_kernels.cu tests/test_cuda.cu include/*.h tests/emu/cuda_runtime.h | $(B)
	$(CXX) -std=c++17 -O2 -g -pthread -Wall -Wno-unused-function -DKY_CUDA_EMU -Itests/emu -Iinclude -Itests \
	  -x c++ src/kyber_kernels.cu tests/test_cuda.cu -o $(B)/test_cuda_emu
	./$(B)/test_cuda_emu

# ----------------------------------------------------------------------- GPU
CUDA_OBJS := $(B)/kyber_kernels.o
$(B)/kyber_kernels.o: src/kyber_kernels.cu include/*.h | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(B)/test_cuda: tests/test_cuda.cu $(CUDA_OBJS) include/*.h
	$(NVCC) $(NVFLAGS) $< $(CUDA_OBJS) -o $@
$(B)/timing_gpu: tests/timing_gpu.cu $(CUDA_OBJS) include/*.h
	$(NVCC) $(NVFLAGS) $< $(CUDA_OBJS) -o $@
$(B)/demo: examples/demo.cu $(CUDA_OBJS)
	$(NVCC) $(NVFLAGS) $< $(CUDA_OBJS) -o $@
$(B)/bench: examples/bench.cu $(CUDA_OBJS)
	$(NVCC) $(NVFLAGS) $< $(CUDA_OBJS) -o $@

timing-gpu: $(B)/timing_gpu
	./$(B)/timing_gpu 4000 256

# Static check of the compiled GPU code: conditional branches that depend on loaded data inside secret-handling functions.
SASS_ARCH ?= $(firstword $(CUDA_ARCHS))
check-sass: | $(B)
	$(NVCC) -std=c++17 -O3 -lineinfo -Iinclude -arch=sm_$(SASS_ARCH) -cubin src/kyber_kernels.cu -o $(B)/kyber_kernels.cubin
	nvdisasm -g -c $(B)/kyber_kernels.cubin > $(B)/kyber_kernels.dis
	python3 tools/check_sass.py $(B)/kyber_kernels.dis

test-sass-checker:
	python3 tools/test_check_sass.py $(firstword $(CUDA_ARCHS))

# Same timing program on the CPU emulation of CUDA: only proves the program runs (emulated timing is meaningless).
timing-gpu-emu: src/kyber_kernels.cu tests/timing_gpu.cu include/*.h tests/emu/cuda_runtime.h | $(B)
	$(CXX) -std=c++17 -O2 -pthread -Wno-unused-function -DKY_CUDA_EMU -Itests/emu -Iinclude -x c++ \
	  src/kyber_kernels.cu tests/timing_gpu.cu -o $(B)/timing_gpu_emu
	./$(B)/timing_gpu_emu 30 8

cuda: $(B)/test_cuda $(B)/demo $(B)/bench
test-cuda: $(B)/test_cuda
	./$(B)/test_cuda
bench: $(B)/bench
	./$(B)/bench

# Compile + ptxas only; works on machines without a GPU.
check-cuda: | $(B)
	$(NVCC) $(NVFLAGS) -c src/kyber_kernels.cu -o $(B)/kyber_kernels.o
	$(NVCC) $(NVFLAGS) -c tests/test_cuda.cu -o $(B)/test_cuda.o
	$(NVCC) $(NVFLAGS) -c examples/demo.cu -o $(B)/demo.o
	$(NVCC) $(NVFLAGS) -c examples/bench.cu -o $(B)/bench.o
	@echo "CUDA sources compile OK"

# ------------------------------------------------- shared libraries (Python)
LIBEXT := $(if $(filter Windows_NT,$(OS)),dll,$(if $(filter Darwin,$(shell uname -s)),dylib,so))
$(B)/libmlkem_cpu.$(LIBEXT): src/capi_cpu.cpp include/*.h | $(B)
	$(CXX) -std=c++14 -O3 -fPIC -shared -pthread -Wall -Wextra -Wno-unused-function -fvisibility=hidden -Iinclude $< -o $@
lib-cpu: $(B)/libmlkem_cpu.$(LIBEXT)

# GPU library: needs nvcc. -fPIC for the host half of the objects.
$(B)/libmlkem_gpu.$(LIBEXT): src/kyber_kernels.cu src/capi_gpu.cpp include/*.h | $(B)
	$(NVCC) $(NVFLAGS) -Xcompiler -fPIC,-fvisibility=hidden -shared src/kyber_kernels.cu src/capi_gpu.cpp -o $@
lib-gpu: $(B)/libmlkem_gpu.$(LIBEXT)

# Same GPU sources on the CPU emulation of CUDA -> lets the Python binding be tested without a GPU (slow).
$(B)/libmlkem_gpu_emu.$(LIBEXT): src/kyber_kernels.cu src/capi_gpu.cpp include/*.h tests/emu/cuda_runtime.h | $(B)
	$(CXX) -std=c++17 -O2 -fPIC -shared -pthread -Wno-unused-function -DKY_CUDA_EMU -Itests/emu -Iinclude \
	  -x c++ src/kyber_kernels.cu src/capi_gpu.cpp -o $@
lib-gpu-emu: $(B)/libmlkem_gpu_emu.$(LIBEXT)

lib: lib-cpu lib-gpu
test-python: lib-cpu
	python3 -m unittest discover -s python/tests -v

clean:
	rm -rf $(B)
.PHONY: test-sass-checker timing-gpu check-sass timing-gpu-emu lib lib-cpu lib-gpu lib-gpu-emu test-python help test-cuda-emu test-cpu test-cpu-all test-asan timing cuda test-cuda bench check-cuda clean
