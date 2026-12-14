CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -Wno-unknown-pragmas -fno-math-errno
LDFLAGS ?= -lm
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
LDFLAGS += -ldl
endif
CORE_SRC = core/ark_math.c core/ark_stream.c core/ark_train.c core/ark_gpu.c core/main.c
CORE_HDR = core/ark_core.h

# Probe optional OpenMP and AVX2 so the same Makefile also works on ARM/Termux.
OMPFLAGS := $(shell printf 'int main(void){return 0;}\n' | $(CC) -fopenmp -x c - -o /dev/null 2>/dev/null && echo -fopenmp)
SIMDFLAGS := $(shell printf 'int main(void){return 0;}\n' | $(CC) -mavx2 -x c - -o /dev/null 2>/dev/null && echo -mavx2)
CFLAGS += $(OMPFLAGS) $(SIMDFLAGS)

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

clean:
	rm -f bin/arkforge-core
