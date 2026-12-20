# GCC/Clang or MinGW-w64. Fathom includes tbchess.c; do not link it separately.
# Release defaults to -O3 -DNDEBUG. Use DEBUG=1 for -O0 -g with assertions, or
# ASSERTS=1 to keep -O3 with assertions. PROFILE=1 enables sf19profile; run make clean
# when switching configurations.
BUILD_MAKEFILE := $(firstword $(MAKEFILE_LIST))
FATHOM ?= $(if $(wildcard fathom/tbprobe.c),fathom,third_party/fathom)
ARCH ?= -march=native
DEBUG ?= 0
ASSERTS ?= $(DEBUG)
PROFILE ?= 0
ifeq ($(PROFILE),1)
PROFILE_FLAGS := -DSF19_PROFILE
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
	$(CXX) $(CXXFLAGS) $(ARCH) -std=c++17 -pthread $(TBFLAGS) $(ASSERT_FLAGS) $(PROFILE_FLAGS) -DUSE_SYZYGY chess_engine_nnueSF.cpp tbprobe.o -o $@

tbprobe.o: $(FATHOM)/tbprobe.c $(FATHOM)/tbchess.c $(FATHOM)/tbprobe.h $(FATHOM)/tbconfig.h $(FATHOM)/stdendian.h $(BUILD_MAKEFILE)
	$(CC) $(CFLAGS) $(ARCH) -std=gnu11 -pthread $(TBFLAGS) $(ASSERT_FLAGS) -c $< -o $@

.PHONY: clean
clean:
	$(RM) engine engine.exe tbprobe.o
