# 单源码双引擎部署指南（`flash_next` + `q4_lite`）

本文档说明如何在**同一份 `Strata-rdna3` 源码树**下，干净维护并构建两套模型引擎与独立视觉编码器，避免多 worktree 路径漂移与重复拉取依赖。

## 1. 为什么必须是两个独立 build 目录

`CMakeLists.txt` 第 12 行引入 `cmake/strata_geometry.cmake`，它在声明任何 CMake target 之前通过全局 `include_directories(BEFORE "${CMAKE_BINARY_DIR}/strata_geometry")` 注入唯一的 `strata/core/geometry_selected.hpp`。所有 CUDA/HIP kernel 对 `kCompiledGeometry`（`include/strata/core/geometry.hpp`）做编译期 `constexpr` 与 `static_assert` 绑定：

- **没有运行时 `--geometry` 开关**：加载 GGUF 时若模型维度与二进制编译期 `kCompiledGeometry` 不符，引擎会直接以 `strata::geometry_unsupported` 拒绝启动。
- **单个 build 目录无法同时产出两种 geometry**：一份源码 + 两个独立子目录（`.gitignore` 默认忽略 `build*/`）即官方预期设计。

| 模型 | 构建目录 | `STRATA_GEOMETRY` | 推荐量化 | 视觉编码器（独立构建） |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.8-Flash-Next** | `build-hip` | `flash_next`（默认） | SC117 GSQ-RCO `IQ3_XXS` / `IQ3_S` / `UD-IQ4_XS` / `UD-Q4_K_XL` | `strata-vision-hip`（旧版 mtmd） |
| **Qwen4-35B-A3B** | `build-q4lite` | `q4_lite` | `UD-Q4_K_M` / `Q8_0` | `build-vision/bin/strata-vision`（own-tower CPU） |

> 注意：SC117 剪枝版 `IQ3_XXS` 必须使用 `build-hip`（`flash_next`），在 `q4_lite` 上会触发专家 FF 推导不匹配报错；Qwen4 的 `UD-Q4_K_M` 与 `Q8_0` 则必须使用 `build-q4lite`。两套视觉编码器同样各自独立，勿混用。

## 2. 推荐目录结构（单一源码树）

```text
Strata-rdna3/
├── build-hip/          # flash_next 引擎（Qwen3.8-Flash-Next）
├── build-q4lite/       # q4_lite 引擎（Qwen4-35B-A3B，支持 Q4_K_M & Q8_0）
├── build-vision/       # Qwen4 own-tower CPU 视觉编码器（build-vision/bin/strata-vision）
├── docs/qwen38/        # Qwen3.8 调优配置存档
└── docs/qwen4/         # Qwen4 调优与视觉配置存档
```

## 3. 共享 `llama.cpp` 依赖（免重复 FetchContent / 支持离线重配）

默认情况下，每个 build 目录首次 configure 都会通过 `FetchContent` 各自拉取一份 `ggml-org/llama.cpp`（固定提交 `3cf03257f`）到 `<build>/_deps/strata_llamacpp-src`。

`CMakeLists.txt` 原生支持 **`-DSTRATA_GGML_DIR=<路径>`**：只要传入任意已拉取好的 `llama.cpp` 源码目录（例如 `build-hip/_deps/strata_llamacpp-src` 或仓库外固定目录），CMake 会直接复用本地 `ggml`，**完全跳过联网 FetchContent**。

## 4. 使用 `scripts/build-engines.sh` 一键/增量构建

仓库提供了幂等、可重入的构建脚本 `scripts/build-engines.sh`：

- 若目标 build 目录已存在且 `STRATA_GEOMETRY` 匹配，直接执行增量编译，不删 `CMakeCache.txt`；
- 自动探测已存在的 `_deps/strata_llamacpp-src` 并通过 `-DSTRATA_GGML_DIR` 复用；
- 自动探测 `.venv` 中的 ROCm SDK（也可手动指定 `--rocm-root` 和 `--rocwmma-inc`）。

```bash
# 仅增量重编 q4_lite 引擎（最常用：合并上游更新后）
./scripts/build-engines.sh --q4lite

# 仅编 flash_next 引擎
./scripts/build-engines.sh --flash

# 仅编 Qwen4 CPU 视觉编码器（不占显存，9950X 原生 AVX-512）
./scripts/build-engines.sh --vision

# 一次性全部构建（并显式指定共享 llama.cpp 目录与 rocWMMA 路径）
./scripts/build-engines.sh --all \
  --ggml-dir /path/to/llama.cpp \
  --rocwmma-inc /path/to/rocWMMA/library/include

# 仅预览将执行的命令（不实际修改任何文件）
./scripts/build-engines.sh --all --dry-run
```

## 5. 手动构建命令参考（gfx1100 / RX 7900 XTX）

```bash
R=<rocm_sdk_root>  # 例如 .venv/lib/python3.13/site-packages/_rocm_sdk_devel
export HIP_PLATFORM=amd HIP_COMPILER=clang HIP_RUNTIME=rocclr ROCM_PATH=$R HIP_PATH=$R PATH=$R/bin:$R/llvm/bin:$PATH

# 1) flash_next 引擎 -> build-hip/strata
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_PREFILL_MMQ=ON -DSTRATA_MMQ_KQUANTS=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=$R \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$R --rocm-device-lib-path=$R/lib/llvm/amdgcn/bitcode" \
  -DSTRATA_ROCWMMA_INCLUDE_DIR=<rocWMMA>/library/include -DCMAKE_PREFIX_PATH=$R
cmake --build build-hip --target strata -j $(nproc)

# 2) q4_lite 引擎 -> build-q4lite/strata（复用 build-hip 的 llama.cpp 源码）
cmake -S . -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON -DSTRATA_PREFILL_MMQ=ON \
  -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_GGML_DIR="$PWD/build-hip/_deps/strata_llamacpp-src" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=$R \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$R --rocm-device-lib-path=$R/lib/llvm/amdgcn/bitcode" \
  -DSTRATA_ROCWMMA_INCLUDE_DIR=<rocWMMA>/library/include -DCMAKE_PREFIX_PATH=$R
cmake --build build-q4lite --target strata -j $(nproc)

# 3) Qwen4 CPU 视觉编码器 -> build-vision/bin/strata-vision
cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF
cmake --build build-vision --target strata-vision -j $(nproc)
```

## 6. 迁移与常见坑

- **禁止 `cp -a` 搬迁已编译的 build 目录**：`CMakeCache.txt` 和 Ninja 规则内含绝对路径，复制改路径会触发全量重编或报找不到 `hip/hip_runtime.h`。
- **已有旧 worktree 的无痛收尾**：已编译出的 ELF 二进制通过 `RUNPATH` 引用原地不动的 `.venv` ROCm 库，可直接通过符号链接把既有 `build-hip` 映射进唯一生产代码目录（零重编、零联网、可秒回退）：
  ```bash
  ln -s /旧worktree路径/build-hip ./build-hip
  ```
- **不要漏传 `CMAKE_PREFIX_PATH=$R`**：缺少该参数会导致找不到 `libhsa-runtime64`，引擎静默退化到 `STRATA_NO_HSA`（`STRATA_REFILL_SDMA=1` 失效）。
