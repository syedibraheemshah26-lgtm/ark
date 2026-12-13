CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -fno-math-errno
LDFLAGS ?= -lm
CORE_SRC = core/ark_math.c core/ark_stream.c core/ark_train.c core/main.c
CORE_HDR = core/ark_core.h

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
