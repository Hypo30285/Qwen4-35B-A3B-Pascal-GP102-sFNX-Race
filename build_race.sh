#!/usr/bin/env bash
# build_race.sh — Portable Linux build script for Qwen4-35B-A3B Pascal GP102 sFNX Race Edition
#
# Defaults:
#   ARCH=61           NVIDIA Pascal GP102 (Quadro P6000, Tesla P40, GTX 1080 Ti, Titan Xp)
#   FNX_MODEL=qwen4_35b
#   FNX_NCARD=2       Multi-GPU Tensor Parallelism: 2, 4, or 8 GPUs for qwen4_35b
#   HOST_ISA          Intel Ivy Bridge (Xeon E5 v2) & newer: AVX1 + SSE4.2 + F16C only
#                     (ZERO AVX2, FMA3, BMI2, or AVX-512 instructions)
#
# Usage:
#   ./build_race.sh                        # Headless 2-GPU Pascal GP102 Race engine (no GTK3)
#   ./build_race.sh --with-gui             # Engine + optional native Linux GTK3 GUI (bin/sfnx-gui)
#   FNX_NCARD=4 ./build_race.sh            # 4-GPU GP102 build (e.g. 4x P6000, 4x P40, 4x 1080 Ti)
#   FNX_NCARD=8 ./build_race.sh            # 8-GPU GP102 build
#   ARCH=86 FNX_NCARD=2 ./build_race.sh    # Override CUDA arch (70/80/86/89/90/100/120)
set -euo pipefail
cd "$(dirname "$0")"

WITH_GUI=0
EXTRA_TARGETS=()
for arg in "$@"; do
    case "$arg" in
        --with-gui) WITH_GUI=1 ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *) EXTRA_TARGETS+=("$arg") ;;
    esac
done

ARCH="${ARCH:-61}"
FNX_MODEL="${FNX_MODEL:-qwen4_35b}"
FNX_NCARD="${FNX_NCARD:-2}"
JOBS="${JOBS:-$(nproc)}"
HOST_ISA="${HOST_ISA:--march=ivybridge -mtune=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma}"

if [ -z "${CUDA:-}" ]; then
    if [ -x /usr/local/cuda/bin/nvcc ]; then
        CUDA=/usr/local/cuda
    elif [ -x /usr/local/cuda-12.9/bin/nvcc ]; then
        CUDA=/usr/local/cuda-12.9
    elif [ -x /usr/local/cuda-12.8/bin/nvcc ]; then
        CUDA=/usr/local/cuda-12.8
    elif command -v nvcc >/dev/null 2>&1; then
        CUDA="$(dirname "$(dirname "$(command -v nvcc)")")"
    else
        echo "ERROR: nvcc not found. Set CUDA=/path/to/cuda-12.x (Pascal sm_61 requires CUDA 12.x)." >&2
        exit 1
    fi
fi

TARGETS=("${EXTRA_TARGETS[@]}")
if [ "${#TARGETS[@]}" -eq 0 ]; then
    TARGETS=(bin/sfnx bin/fnx_run bin/dflash2_unit_test bin/card_check_test)
fi

echo "[sfnx-race] ARCH=sm_${ARCH} FNX_MODEL=${FNX_MODEL} FNX_NCARD=${FNX_NCARD} CUDA=${CUDA} JOBS=${JOBS}"
echo "[sfnx-race] HOST_ISA=${HOST_ISA}"

make -j"$JOBS" \
    ARCH="$ARCH" \
    FNX_MODEL="$FNX_MODEL" \
    FNX_NCARD="$FNX_NCARD" \
    CUDA="$CUDA" \
    HOST_ISA="$HOST_ISA" \
    "${TARGETS[@]}"

if [ "$WITH_GUI" -eq 1 ]; then
    echo "[sfnx-race] Building optional native Linux GTK3 GUI (bin/sfnx-gui)..."
    make -C gui HOST_ISA="$HOST_ISA" race-gui
fi

echo "[sfnx-race] Done."
