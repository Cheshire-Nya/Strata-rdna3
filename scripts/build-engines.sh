#!/usr/bin/env bash
# Idempotent builder for Strata-rdna3 dual-geometry engines (flash_next + q4_lite)
# and the standalone Qwen4 CPU vision encoder (tools/vision).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DO_FLASH=0
DO_Q4LITE=0
DO_VISION=0
RECONFIGURE=0
DRY_RUN=0
HIP_ARCH="gfx1100"
ROCM_ROOT="${ROCM_PATH:-}"
ROCWMMA_INC="${STRATA_ROCWMMA_INCLUDE_DIR:-}"
GGML_DIR="${STRATA_GGML_DIR:-}"
JOBS="$(nproc)"

usage() {
  cat << 'USAGE'
Usage: scripts/build-engines.sh [OPTIONS]

Targets (pick one or more):
  --flash                 Build flash_next engine into build-hip/strata
  --q4lite                Build q4_lite engine into build-q4lite/strata
  --vision                Build Qwen4 CPU vision encoder into build-vision/bin/strata-vision
  --all                   Build all three targets

Options:
  --rocm-root <dir>       ROCm SDK root (default: auto-detect .venv _rocm_sdk_devel or $ROCM_PATH)
  --rocwmma-inc <dir>     Path to rocWMMA/library/include (optional if already cached)
  --ggml-dir <dir>        Shared llama.cpp checkout for -DSTRATA_GGML_DIR (auto-reuses _deps if found)
  --hip-arch <arch>       HIP architecture (default: gfx1100)
  --jobs <N>              Parallel build jobs (default: nproc)
  --reconfigure           Force re-running cmake configure even if CMakeCache.txt exists
  --dry-run               Print commands without executing
  -h, --help              Show this help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --flash) DO_FLASH=1; shift ;;
    --q4lite) DO_Q4LITE=1; shift ;;
    --vision) DO_VISION=1; shift ;;
    --all) DO_FLASH=1; DO_Q4LITE=1; DO_VISION=1; shift ;;
    --rocm-root) ROCM_ROOT="$2"; shift 2 ;;
    --rocwmma-inc) ROCWMMA_INC="$2"; shift 2 ;;
    --ggml-dir) GGML_DIR="$2"; shift 2 ;;
    --hip-arch) HIP_ARCH="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --reconfigure) RECONFIGURE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ $DO_FLASH -eq 0 && $DO_Q4LITE -eq 0 && $DO_VISION -eq 0 ]]; then
  usage
  exit 1
fi

run_cmd() {
  if [[ $DRY_RUN -eq 1 ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

detect_rocm_root() {
  if [[ -n "$ROCM_ROOT" && -d "$ROCM_ROOT" ]]; then
    return 0
  fi
  local candidate
  for candidate in \
    "$REPO_ROOT"/.venv/lib/python*/site-packages/_rocm_sdk_devel \
    /opt/rocm; do
    if [[ -d "$candidate" ]]; then
      ROCM_ROOT="$candidate"
      return 0
    fi
  done
  echo "ERROR: Could not detect ROCm SDK root. Pass --rocm-root <dir>." >&2
  exit 1
}

detect_ggml_dir() {
  if [[ -n "$GGML_DIR" ]]; then
    return 0
  fi
  local candidate
  for candidate in \
    "$REPO_ROOT/build-hip/_deps/strata_llamacpp-src" \
    "$REPO_ROOT/build-q4lite/_deps/strata_llamacpp-src" \
    "$REPO_ROOT/third_party/llama.cpp"; do
    if [[ -f "$candidate/ggml/CMakeLists.txt" ]]; then
      GGML_DIR="$candidate"
      echo "==> Reusing shared llama.cpp source: $GGML_DIR"
      return 0
    fi
  done
}

build_hip_engine() {
  local bdir="$1"
  local geom="$2"
  local extra_native="$3"

  detect_rocm_root
  detect_ggml_dir

  export HIP_PLATFORM=amd
  export HIP_COMPILER=clang
  export HIP_RUNTIME=rocclr
  export ROCM_PATH="$ROCM_ROOT"
  export HIP_PATH="$ROCM_ROOT"
  export PATH="$ROCM_ROOT/bin:$ROCM_ROOT/llvm/bin:$PATH"

  local need_cfg=0
  if [[ $RECONFIGURE -eq 1 || ! -f "$bdir/CMakeCache.txt" ]]; then
    need_cfg=1
  else
    local cached_geom
    cached_geom="$(grep -E '^STRATA_GEOMETRY:STRING=' "$bdir/CMakeCache.txt" | cut -d= -f2 || true)"
    if [[ "$cached_geom" != "$geom" ]]; then
      echo "ERROR: $bdir/CMakeCache.txt has STRATA_GEOMETRY=$cached_geom (expected $geom)." >&2
      echo "       Pass --reconfigure or use a clean build directory." >&2
      exit 1
    fi
  fi

  if [[ $need_cfg -eq 1 ]]; then
    local cfg_args=(
      cmake -S . -B "$bdir" -G Ninja
      -DCMAKE_BUILD_TYPE=Release
      -DSTRATA_GEOMETRY="$geom"
      -DSTRATA_ENABLE_HIP=ON
      -DSTRATA_PREFILL_MMQ=ON
      -DSTRATA_MMQ_KQUANTS=ON
      -DCMAKE_HIP_ARCHITECTURES="$HIP_ARCH"
      -DCMAKE_HIP_COMPILER="$ROCM_ROOT/llvm/bin/clang++"
      -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_ROOT"
      "-DCMAKE_HIP_FLAGS=--rocm-path=$ROCM_ROOT --rocm-device-lib-path=$ROCM_ROOT/lib/llvm/amdgcn/bitcode"
      -DCMAKE_PREFIX_PATH="$ROCM_ROOT"
    )
    if [[ "$extra_native" == "ON" ]]; then
      cfg_args+=(-DSTRATA_NATIVE_EXPERTS=ON)
    fi
    if [[ -n "$ROCWMMA_INC" ]]; then
      cfg_args+=(-DSTRATA_ROCWMMA_INCLUDE_DIR="$ROCWMMA_INC")
    fi
    if [[ -n "$GGML_DIR" ]]; then
      cfg_args+=(-DSTRATA_GGML_DIR="$GGML_DIR")
    fi
    echo "==> Configuring $bdir (geometry=$geom)"
    run_cmd "${cfg_args[@]}"
  else
    echo "==> Reusing existing CMake cache in $bdir (geometry=$geom)"
  fi

  echo "==> Building $bdir/strata"
  run_cmd cmake --build "$bdir" --target strata -j "$JOBS"
}

build_vision() {
  local bdir="build-vision"
  if [[ $RECONFIGURE -eq 1 || ! -f "$bdir/CMakeCache.txt" ]]; then
    echo "==> Configuring $bdir (CPU own-tower strata-vision)"
    run_cmd cmake -S tools/vision -B "$bdir" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_PORTABLE=OFF
  else
    echo "==> Reusing existing CMake cache in $bdir"
  fi
  echo "==> Building $bdir/bin/strata-vision"
  run_cmd cmake --build "$bdir" --target strata-vision -j "$JOBS"
}

if [[ $DO_FLASH -eq 1 ]]; then
  build_hip_engine "build-hip" "flash_next" "OFF"
fi

if [[ $DO_Q4LITE -eq 1 ]]; then
  build_hip_engine "build-q4lite" "q4_lite" "ON"
fi

if [[ $DO_VISION -eq 1 ]]; then
  build_vision
fi

echo "==> Done."
