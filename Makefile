# GCC/Clang or MinGW-w64. Fathom includes tbchess.c; do not link it separately.
# Release defaults to -O3 -DNDEBUG. Use DEBUG=1 for -O0 -g with assertions, or
# ASSERTS=1 to keep -O3 with assertions. PROFILE=1 enables sf19profile; LTO=1 enables
# link-time optimization (-flto). Run make clean when switching configurations.
BUILD_MAKEFILE := $(firstword $(MAKEFILE_LIST))
FATHOM := third_party/fathom
ARCH ?= -march=native
DEBUG ?= 0
ASSERTS ?= $(DEBUG)
PROFILE ?= 0
LTO ?= 0
ifeq ($(PROFILE),1)
PROFILE_FLAGS := -DSF19_PROFILE
endif
ifeq ($(LTO),1)
LTO_FLAGS := -flto
endif
ifeq ($(DEBUG),1)
CFLAGS ?= -O0 -g
CXXFLAGS ?= -O0 -g
else
CFLAGS ?= -O3
CXXFLAGS ?= -O3
endif
ifeq ($(ASSERTS),1)
ASSERT_FLAGS := -UNDEBUG
else
ASSERT_FLAGS := -DNDEBUG
endif
TBFLAGS := -I$(FATHOM) -DTB_NO_HELPER_API
ifeq ($(OS),Windows_NT)
EXE := .exe
endif

engine$(EXE): chess_engine_nnueSF.cpp tbprobe.o $(BUILD_MAKEFILE)
	$(CXX) $(CXXFLAGS) $(ARCH) $(LTO_FLAGS) -std=c++17 -pthread $(TBFLAGS) $(ASSERT_FLAGS) $(PROFILE_FLAGS) -DUSE_SYZYGY chess_engine_nnueSF.cpp tbprobe.o -o $@

tbprobe.o: $(FATHOM)/tbprobe.c $(FATHOM)/tbchess.c $(FATHOM)/tbprobe.h $(FATHOM)/tbconfig.h $(FATHOM)/stdendian.h $(BUILD_MAKEFILE)
	$(CC) $(CFLAGS) $(ARCH) $(LTO_FLAGS) -std=gnu11 -pthread $(TBFLAGS) $(ASSERT_FLAGS) -c $< -o $@

# --- Profile-guided optimization (PGO) experiment ---------------------------
# `make pgo` builds an instrumented binary, trains it on the bench workload,
# then rebuilds with the collected profile as `engine_pgo`. PGO only changes
# code layout/inlining decisions: bench node counts must stay EXACTLY the
# same as the non-PGO build (bench 6 = 26078, bench 10 = 520859 here).
# GCC and Clang (including Termux's clang drivers) use different profile
# flows, detected from the compiler's --version banner:
#   GCC:   -fprofile-generate / -fprofile-use
#   Clang: -fprofile-instr-generate, LLVM_PROFILE_FILE at run time, merged
#          with llvm-profdata into a .profdata for -fprofile-instr-use.
PGO_DIR ?= build/pgo
PGO_ABS := $(abspath $(PGO_DIR))
CXX_IS_CLANG := $(shell $(CXX) --version 2>/dev/null | head -n 1 | grep -ci clang)
ifeq ($(CXX_IS_CLANG),1)
PGO_GENFLAGS := -fprofile-instr-generate
PGO_USEFLAGS := -fprofile-instr-use=$(PGO_ABS)/merged.profdata -Wno-profile-instr-out-of-date -Wno-profile-instr-unprofiled
PGO_RUN_ENV := LLVM_PROFILE_FILE=$(PGO_ABS)/%p.profraw
PGO_MERGE := llvm-profdata merge -o $(PGO_ABS)/merged.profdata $(PGO_ABS)/*.profraw
else
PGO_GENFLAGS := -fprofile-generate=$(PGO_ABS)/gen
PGO_USEFLAGS := -fprofile-use=$(PGO_ABS)/gen -fprofile-correction
PGO_RUN_ENV :=
PGO_MERGE := @true
endif

# Compile and link are separate steps with a SHARED object path in both
# phases: with a one-step compile+link, GCC derives the .gcda name from the
# output binary name (engine_pgo_gen-*.gcda vs engine_pgo-*.gcda) and the
# use-phase build silently finds no profile. Same .o path => same .gcda.
PGO_OBJ := $(PGO_DIR)/chess_engine_nnueSF.o

# Phase 1: build the instrumented binary.
.PHONY: pgo-gen
pgo-gen: tbprobe.o $(BUILD_MAKEFILE)
	@mkdir -p $(PGO_DIR)
	$(CXX) $(CXXFLAGS) $(ARCH) $(LTO_FLAGS) -std=c++17 -pthread $(TBFLAGS) $(ASSERT_FLAGS) $(PROFILE_FLAGS) -DUSE_SYZYGY $(PGO_GENFLAGS) -c chess_engine_nnueSF.cpp -o $(PGO_OBJ)
	$(CXX) $(LTO_FLAGS) -pthread $(PGO_GENFLAGS) $(PGO_OBJ) tbprobe.o -o engine_pgo_gen$(EXE)

# Phase 2: train. Stale profile data is cleared first so it cannot
# contaminate the build. Workload: bench 10 + bench 6 (the 8-position suite
# at full search depth). UCI searches over a pipe are deliberately not used:
# this engine reads stdin while searching, so a piped `quit` would truncate
# the search almost immediately. `engine_pgo` depends on this phony target,
# so every `make pgo` retrains and rebuilds from scratch (takes seconds).
.PHONY: pgo-train
pgo-train: pgo-gen
	@rm -rf $(PGO_DIR)/gen
	@rm -f $(PGO_DIR)/*.profraw
	@mkdir -p $(PGO_DIR)/gen
	$(PGO_RUN_ENV) ./engine_pgo_gen$(EXE) bench 10
	$(PGO_RUN_ENV) ./engine_pgo_gen$(EXE) bench 6

# Phase 3: rebuild with the profile (object path identical to phase 1).
engine_pgo$(EXE): tbprobe.o $(BUILD_MAKEFILE) pgo-train
	$(PGO_MERGE)
	@mkdir -p $(PGO_DIR)
	$(CXX) $(CXXFLAGS) $(ARCH) $(LTO_FLAGS) -std=c++17 -pthread $(TBFLAGS) $(ASSERT_FLAGS) $(PROFILE_FLAGS) -DUSE_SYZYGY $(PGO_USEFLAGS) -c chess_engine_nnueSF.cpp -o $(PGO_OBJ)
	$(CXX) $(LTO_FLAGS) -pthread $(PGO_USEFLAGS) $(PGO_OBJ) tbprobe.o -o $@

.PHONY: pgo
pgo: engine_pgo$(EXE)
	@echo "Built $@ -- REQUIRED CHECK: bench 6 / bench 10 node counts must match the non-PGO build exactly."

.PHONY: clean
clean:
	$(RM) engine engine.exe engine_pgo engine_pgo.exe engine_pgo_gen engine_pgo_gen.exe tbprobe.o
	$(RM) -r $(PGO_DIR)
