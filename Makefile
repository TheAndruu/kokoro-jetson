NVCC ?= /usr/local/cuda/bin/nvcc
all: build/libkokoro.so
build/libkokoro.so: src/engine.cu
	mkdir -p build && $(NVCC) -O3 -use_fast_math -std=c++17 -arch=sm_87 -shared -Xcompiler -fPIC -o $@ $<
# Memory check helper, used by check/*.py
build/libfloor.so: check/floor.cu
	mkdir -p build && $(NVCC) -O3 -arch=sm_87 -shared -Xcompiler -fPIC -o $@ $<
.PHONY: all
