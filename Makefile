CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -Wno-unknown-pragmas -fno-math-errno
LDFLAGS ?= -lm
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
LDFLAGS += -ldl
endif
CORE_SRC = core/ark_math.c core/ark_stream.c core/ark_train.c core/ark_gpu.c core/main.c
CORE_HDR = core/ark_core.h

# Probe native ISA, OpenMP and AVX2. PORTABLE=1 keeps cross-builds safe.
PORTABLE ?= 0
ifeq ($(PORTABLE),1)
NATIVEFLAGS :=
else ifneq ($(CROSS_COMPILE),)
NATIVEFLAGS :=
else
NATIVEFLAGS := $(shell printf 'int main(void){return 0;}\n' | $(CC) -march=native -x c - -o /dev/null 2>/dev/null && echo -march=native)
endif
OMPFLAGS := $(shell printf 'int main(void){return 0;}\n' | $(CC) -fopenmp -x c - -o /dev/null 2>/dev/null && echo -fopenmp)
SIMDFLAGS := $(shell printf 'int main(void){return 0;}\n' | $(CC) -mavx2 -x c - -o /dev/null 2>/dev/null && echo -mavx2)
CFLAGS += $(NATIVEFLAGS) $(OMPFLAGS) $(SIMDFLAGS)

.PHONY: all core run test clean

all: core

core: bin/arkforge-core

bin/arkforge-core: $(CORE_SRC) $(CORE_HDR)
	@mkdir -p bin
	$(CC) $(CFLAGS) -o $@ $(CORE_SRC) $(LDFLAGS)

run: bin/arkforge-core
	python3 server/app.py --port 8420

test: bin/arkforge-core
	python3 tests/smoke_test.py
	python3 tests/test_v180.py
	python3 tests/test_v181.py

clean:
	rm -f bin/arkforge-core
