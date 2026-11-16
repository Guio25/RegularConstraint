
# Makefile - build CPU e CUDA
ARG1 ?= 50
ARG2 ?= 10
ARG3 ?= 40
ARG4 ?= 30
ARG5 ?= 20
ARG6 ?= 1
CC      ?= gcc
NVCC    ?= nvcc

CFLAGS  ?= -O2 -g -std=c11 -Wall -Wextra -Wpedantic
CFLAGS  += -MMD -MP

NVCCFLAGS ?= -O2 -g 
NVCCFLAGS += -arch=sm_52

CPPFLAGS += -D_POSIX_C_SOURCE=200809L -Iinclude

LDFLAGS ?=
LDLIBS  ?=

# Selezione modalità di compilazione
USE_CUDA ?= 0

ifeq ($(USE_CUDA),1)

BUILD_DIR := build/cuda
BIN_DIR   := bin/cuda

CPPFLAGS += -DUSE_CUDA

GPU_OBJ := $(BUILD_DIR)/regular_gpu_v0.o

LINKER := $(NVCC)
LINKFLAGS := $(NVCCFLAGS)

else

BUILD_DIR := build/cpu
BIN_DIR   := bin

GPU_OBJ :=
LINKER := $(CC)
LINKFLAGS :=

endif

# AddressSanitizer + UBSan
ifdef SAN
CFLAGS  += -fsanitize=address,undefined -fno-omit-frame-pointer -O1
LDFLAGS += -fsanitize=address,undefined
endif

# Sorgenti CPU
LIB_SRC = src/common.c src/rng.c src/dfa.c src/domains.c src/brute.c \
          src/regular_recompute.c src/regular_incremental.c \
          src/regular_impls.c src/stateset.c

LIB_OBJ = $(LIB_SRC:src/%.c=$(BUILD_DIR)/%.o)

ALL_OBJ = $(GPU_OBJ)

# Target principali
all: $(BIN_DIR)/bench $(BIN_DIR)/test_regular

# Linking benchmark
$(BIN_DIR)/bench: $(BUILD_DIR)/bench.o $(LIB_OBJ) $(ALL_OBJ) | $(BIN_DIR)
	$(LINKER) $(LINKFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

# Linking test
$(BIN_DIR)/test_regular: $(BUILD_DIR)/test_regular.o $(LIB_OBJ) $(ALL_OBJ) | $(BIN_DIR)
	$(LINKER) $(LINKFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

# Compilazione sorgenti C
$(BUILD_DIR)/%.o: src/%.c | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: tests/%.c | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

# Compilazione CUDA
ifeq ($(USE_CUDA),1)

$(GPU_OBJ): src/gpu/regular_gpu_v0.cu $(wildcard include/*.h) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(CPPFLAGS) -c $< -o $@

endif

# Directory
$(BUILD_DIR) $(BIN_DIR):
	mkdir -p $@

# Esecuzione test
test: $(BIN_DIR)/test_regular
	./$<

# Benchmark
bench: $(BIN_DIR)/bench
	./$< $(ARG1) $(ARG2) $(ARG3) $(ARG4) $(ARG5) $(ARG6)
# Build CUDA
gpu:
	$(MAKE) USE_CUDA=1 all

# Test CUDA
gpu-test:
	$(MAKE) USE_CUDA=1 test

# Benchmark CUDA
gpu-bench:
	$(MAKE) USE_CUDA=1 bench ARG1=$(ARG1) ARG2=$(ARG2) ARG3=$(ARG3) ARG4=$(ARG4) ARG5=$(ARG5) ARG6=$(ARG6)
# Pulizia
clean:
	rm -rf build bin

-include $(wildcard build/cpu/*.d build/cuda/*.d)

.PHONY: all test bench gpu gpu-test gpu-bench clean
