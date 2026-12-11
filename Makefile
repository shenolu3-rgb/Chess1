# Single-file chess engine.
#
#   make            build ./engine            (-O3, portable: SSE2 is baseline on x86-64)
#   make NATIVE=1   build with -march=native  (fastest on this machine, not portable)
#   make syzygy     build with Syzygy tablebase support (needs Fathom: tbprobe.c/.h, tbchess.c, ...)
#   make test       run the built-in verification modes
#   make probe      build ./evalprobe (static eval vs known material)
#
# NOTE (-O2): the vectorised NNUE updates are written with explicit SSE2/NEON intrinsics, so the
# engine is fast at any optimisation level. Before that change a plain -O2 build was ~2.5x slower
# than -O3, because GCC/Clang refused to auto-vectorise the accumulator loops (they may alias).
# Keep -O3 (or at least -O2 -ftree-vectorize) if you edit those loops.
#
# NOTE (Windows): the search uses ~0.9 MB of stack in the worst case (MAXPLY=128). MSVC's std::thread
# defaults to a 1 MB stack, so also link with /STACK:8388608.

CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -pthread -Wall -Wextra
LDFLAGS  ?=
NATIVE   ?= 0
BINARY   ?= engine
NET      ?= renegade-net-36.bin

ifeq ($(NATIVE),1)
  CXXFLAGS += -march=native
endif

all: $(BINARY)

$(BINARY): chess_engine_nnue.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

syzygy: chess_engine_nnue.cpp
	$(CXX) $(CXXFLAGS) -DUSE_SYZYGY -o $(BINARY) $< $(LDFLAGS)

# Static-eval probe: prints the raw evaluation of positions with known material (tools/evalprobe.cpp).
probe: tools/evalprobe.cpp chess_engine_nnue.cpp
	$(CXX) -O2 -std=c++17 -pthread -o evalprobe tools/evalprobe.cpp

# The bench node counts are the regression gate: they must not change when only speed is touched.
test: $(BINARY)
	./$(BINARY) nnuecheck $(NET) 2
	./$(BINARY) nnuelazy $(NET)
	./$(BINARY) bench 12

clean:
	rm -f $(BINARY) evalprobe
evalprobe-clean:
	rm -f evalprobe

.PHONY: all syzygy test clean probe
