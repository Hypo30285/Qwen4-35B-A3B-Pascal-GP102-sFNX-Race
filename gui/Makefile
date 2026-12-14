# ============================================================================
# Optional Native Linux GTK3 GUI (sfnx-gui) for sFNX Pascal GP102 Race Edition
# Default Host ISA: Intel Ivy Bridge (Xeon E5 v2) & newer
#   - AVX1 + SSE4.2 + F16C ONLY (NO AVX2, FMA3, BMI2, or AVX-512)
# Zero libgtk-3-dev headers required (links directly to system libgtk-3.so.0).
# ============================================================================

CXX             := g++
HOST_ISA        ?= -march=ivybridge -mtune=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma
CXXFLAGS        := -std=c++17 -O3 -s -Wall -Wextra -Werror $(HOST_ISA)

GTK3_LIBDIR     := $(firstword $(wildcard /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib))
GTK3_LIBS       := $(GTK3_LIBDIR)/libgtk-3.so.0 \
                   $(GTK3_LIBDIR)/libgdk-3.so.0 \
                   $(GTK3_LIBDIR)/libgobject-2.0.so.0 \
                   $(GTK3_LIBDIR)/libglib-2.0.so.0 \
                   -lpthread

PREFIX          ?= $(HOME)/.local
RACE_GUI_BIN    := ../bin/sfnx-gui

.PHONY: all race-gui install test test-live isa-check clean

all: race-gui

race-gui: $(RACE_GUI_BIN)

$(RACE_GUI_BIN): sfnx_gui.cpp mini_json.hpp
	mkdir -p ../bin
	$(CXX) $(CXXFLAGS) sfnx_gui.cpp $(GTK3_LIBS) -o $(RACE_GUI_BIN).tmp
	mv -f $(RACE_GUI_BIN).tmp $(RACE_GUI_BIN)

install: $(RACE_GUI_BIN)
	mkdir -p $(PREFIX)/bin
	install -m 0755 $(RACE_GUI_BIN) $(PREFIX)/bin/sfnx-gui

test: $(RACE_GUI_BIN)
	$(RACE_GUI_BIN) --self-test

test-live: $(RACE_GUI_BIN)
	$(RACE_GUI_BIN) --self-test-live

isa-check: $(RACE_GUI_BIN)
	@cnt=$$(objdump -d "$(RACE_GUI_BIN)" | grep -E '\b(vfmadd|vfmsub|vfnmadd|vfnmsub|vpermd|vpermq|vpgather|vpblendd|vpbroadcast|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|vmovdqu64|vpaddd.*zmm)\b' | wc -l); \
	echo "$(RACE_GUI_BIN): banned_isa=$$cnt"; \
	test "$$cnt" -eq 0

clean:
	rm -f $(RACE_GUI_BIN)
