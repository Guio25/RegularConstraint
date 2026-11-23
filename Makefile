# Makefile - build CPU e CUDA
SHELL := /bin/bash

TEST_DEBUG ?= 0

CC   ?= gcc
NVCC ?= nvcc

CFLAGS ?= -O2 -g -std=c11 -Wall -Wextra -Wpedantic
CFLAGS += -MMD -MP
CFLAGS += -DTEST_DEBUG=$(TEST_DEBUG)

NVCCFLAGS ?= -O2 -g

CPPFLAGS += -D_POSIX_C_SOURCE=200809L -DTEST_DEBUG=$(TEST_DEBUG) -Iinclude

LDFLAGS ?=
LDLIBS  ?=

# Argomenti default: [n] [m] [Q] [density] [reps] [assegnamenti] [seed]
ARG1 ?= 50
ARG2 ?= 10
ARG3 ?= 40
ARG4 ?= 0.30
ARG5 ?= 10
ARG6 ?= 20
ARG7 ?= 1

# Sequenza di configurazioni n,m,Q (da facile a difficile)
BENCH_CONFIGS := \
	20,10,256 \
	40,20,1024 \
	64,32,2048 \
	96,48,4096 \
	128,64,6000 \
	96,64,16384 \
	128,64,32768 \
	128,64,65536 \
	128,64,131072 \
	128,100,131072 \
#	128,64,262144


BENCH_OUT ?= bench_results.csv

# Selezione modalità di compilazione
USE_CUDA ?= 0

ifeq ($(USE_CUDA),1)

BUILD_DIR := build/cuda
BIN_DIR   := bin/cuda

CPPFLAGS += -DUSE_CUDA

# Rileva automaticamente tutti i sorgenti GPU in src/gpu/
GPU_SRC := $(wildcard src/gpu/*.cu)
GPU_OBJ := $(patsubst src/gpu/%.cu,$(BUILD_DIR)/%.o,$(GPU_SRC))

LINKER    := $(NVCC)
LINKFLAGS := $(NVCCFLAGS)

else

BUILD_DIR := build/cpu
BIN_DIR   := bin

GPU_OBJ   :=
LINKER    := $(CC)
LINKFLAGS :=

# AddressSanitizer + UBSan (solo su build CPU; nvcc non supporta -fsanitize)
ifdef SAN
CFLAGS  += -fsanitize=address,undefined -fno-omit-frame-pointer -O1
LDFLAGS += -fsanitize=address,undefined
endif

endif

# Sorgenti CPU
LIB_SRC := \
	src/common.c \
	src/rng.c \
	src/dfa.c \
	src/domains.c \
	src/brute.c \
	src/regular_serial.c \
	src/regular_impls.c \
	src/stateset.c

LIB_OBJ := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(LIB_SRC))
ALL_OBJ := $(GPU_OBJ)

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

# Compilazione sorgenti CUDA (qualsiasi file .cu in src/gpu/)
ifeq ($(USE_CUDA),1)

$(BUILD_DIR)/%.o: src/gpu/%.cu $(wildcard include/*.h include/*.cuh) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(CPPFLAGS) -c $< -o $@

endif

# Directory
$(BUILD_DIR) $(BIN_DIR):
	mkdir -p $@

# Esecuzione test
test:
	rm -f build/cpu/test_regular.o
	$(MAKE) TEST_DEBUG=0 test-run

test-debug:
	rm -f build/cpu/test_regular.o
	$(MAKE) TEST_DEBUG=1 test-run

test-run: $(BIN_DIR)/test_regular
	./$<

# Benchmark singolo
bench: $(BIN_DIR)/bench
	./$< $(ARG1) $(ARG2) $(ARG3) $(ARG4) $(ARG5) $(ARG6) $(ARG7)

# Suite completa su tutte le configurazioni (salva anche su $(BENCH_OUT))
bench-all: $(BIN_DIR)/bench
	@rm -f $(BENCH_OUT)
	@first=1; \
	for cfg in $(BENCH_CONFIGS); do \
		IFS=',' read -r n m Q <<< "$$cfg"; \
		echo "=== Running n=$$n m=$$m Q=$$Q density=$(ARG4) reps=$(ARG5) K=$(ARG6) seed=$(ARG7) ===" >&2; \
		if [ $$first -eq 1 ]; then \
			./$< $$n $$m $$Q $(ARG4) $(ARG5) $(ARG6) $(ARG7) | tee -a $(BENCH_OUT); \
			first=0; \
		else \
			./$< $$n $$m $$Q $(ARG4) $(ARG5) $(ARG6) $(ARG7) | tail -n +2 | tee -a $(BENCH_OUT); \
		fi; \
	done

# Build CUDA
gpu:
	$(MAKE) USE_CUDA=1 all

# Test CUDA
gpu-test:
	rm -f build/cuda/test_regular.o
	$(MAKE) USE_CUDA=1 TEST_DEBUG=0 test-run

gpu-test-debug:
	rm -f build/cuda/test_regular.o
	$(MAKE) USE_CUDA=1 TEST_DEBUG=1 test-run

# Benchmark CUDA singolo
gpu-bench:
	$(MAKE) USE_CUDA=1 bench \
		ARG1=$(ARG1) ARG2=$(ARG2) ARG3=$(ARG3) \
		ARG4=$(ARG4) ARG5=$(ARG5) ARG6=$(ARG6) ARG7=$(ARG7)

# Suite completa CUDA su tutte le configurazioni
gpu-bench-all:
	$(MAKE) USE_CUDA=1 bench-all \
		ARG4=$(ARG4) ARG5=$(ARG5) ARG6=$(ARG6) ARG7=$(ARG7) BENCH_OUT=$(BENCH_OUT)

# Pulizia
clean:
	rm -rf build bin

# Dipendenze automatiche
-include $(wildcard build/cpu/*.d build/cuda/*.d)

.PHONY: all test test-debug test-run bench bench-all gpu gpu-test gpu-test-debug gpu-bench gpu-bench-all clean