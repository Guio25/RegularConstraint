# Makefile - parte CPU (C11). La parte GPU si aggiungera' in src/gpu/*.cu (vedi README).
CC      ?= gcc
CFLAGS  ?= -O2 -g -std=c11 -Wall -Wextra -Wpedantic
CFLAGS  += -D_POSIX_C_SOURCE=200809L -Iinclude -MMD -MP

ifdef SAN                      # make SAN=1  -> AddressSanitizer + UBSan
CFLAGS  += -fsanitize=address,undefined -fno-omit-frame-pointer -O1
LDFLAGS += -fsanitize=address,undefined
endif

LIB_SRC = src/common.c src/rng.c src/dfa.c src/domains.c src/brute.c \
          src/regular_recompute.c src/regular_incremental.c src/regular_impls.c \
		  src/stateset.c
LIB_OBJ = $(LIB_SRC:src/%.c=build/%.o)

all: bin/bench bin/test_regular

bin/test_regular: build/test_regular.o $(LIB_OBJ) | bin
	$(CC) $(LDFLAGS) -o $@ $^
bin/bench: build/bench.o $(LIB_OBJ) | bin
	$(CC) $(LDFLAGS) -o $@ $^

build/%.o: src/%.c | build
	$(CC) $(CFLAGS) -c $< -o $@
build/%.o: tests/%.c | build
	$(CC) $(CFLAGS) -c $< -o $@

bin build:
	mkdir -p $@

test: bin/test_regular
	./bin/test_regular
bench: bin/bench
	./bin/bench 50 10 40 30 20 1

clean:
	rm -rf build bin

-include $(wildcard build/*.d)
.PHONY: all test bench clean
