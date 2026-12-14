# GCC/Clang or MinGW-w64. Fathom includes tbchess.c; do not link it separately.
#
# Fathom is expected in a flat fathom/ next to this Makefile (that is the layout the tablet uses:
# `make -f fathom/Makefile CC=clang CXX=clang++ FATHOM=fathom ARCH=""`). If yours lives elsewhere,
# say so:  make FATHOM=third_party/fathom   or   make FATHOM=/path/to/Fathom/src
FATHOM ?= fathom
ARCH ?= -march=native
CFLAGS ?= -O3
CXXFLAGS ?= -O3
TBFLAGS := -I$(FATHOM) -DTB_NO_HELPER_API
ifeq ($(OS),Windows_NT)
EXE := .exe
endif

engine$(EXE): chess_engine_nnueSF.cpp tbprobe.o
	$(CXX) $(CXXFLAGS) $(ARCH) -std=c++17 -pthread $(TBFLAGS) -DUSE_SYZYGY $^ -o $@

tbprobe.o: $(FATHOM)/tbprobe.c $(FATHOM)/tbchess.c $(FATHOM)/tbprobe.h $(FATHOM)/tbconfig.h $(FATHOM)/stdendian.h
	$(CC) $(CFLAGS) $(ARCH) -std=gnu11 -pthread $(TBFLAGS) -c $< -o $@

.PHONY: clean
clean:
	$(RM) engine engine.exe tbprobe.o
