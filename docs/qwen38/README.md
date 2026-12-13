# Qwen3.8-Flash-Next IQ3_XXS — 最优配置存档

本目录保存我们实测调优后的 Qwen3.8-Flash-Next（SC117 GSQ-RCO abliterated）生产配置，
供灾难重部署直接复用，**不用再花时间重新测调优**。与 `docs/qwen4/` 对照：

| 模型 | 引擎构建 | 量化 | 上下文 | 视觉 |
|---|---|---|---|---|
| Qwen3.8 Flash Next | `build-hip` | IQ3_XXS（GSQ-RCO 剪枝） | 512K (`rope yarn ×2`) | strata-vision-hip |
| Qwen4 35B-A3B | `build-q4lite` | UD-Q4_K_M | 512K | strata-vision (own-tower) |

## 为什么要两个引擎构建（不能合成一个）

- Flash 用的是 **SC117 的 GSQ-RCO 剪枝版 IQ3_XXS**。新 `build-q4lite` 引擎对这条剪枝特例路径的
  专家几何 FF 推导有 bug（`native_experts.txt: layer 0 blob is 1868800 B but its formats make 1196032`），
  所以 Flash **必须**用 `build-hip`。源码注释也承认剪枝版是特例路径。
- 注意：这**不是** "新版不支持 i-quant"——官方 README 的 Flash-Next 段验证过 IQ3_S / UD-IQ4_XS /
  UD-Q4_K_XL。真要单引擎，得换**非剪枝**的 Flash-Next 权重（但会失去 SC117 的 abliteration 去审查效果）。
- Qwen4 段官方只测 Q4_K_M，i-quant 专家 `which this engine has no GPU kernels for` —— 必须用 Q4_K_M。

## 关键调优参数（`strata-qwen38-best.json`）

- `--max-context 524288` + `--rope-scaling yarn --rope-scale 2`
- `--kv int8`、`--vram-reserve-mib 1024`、`--prefill auto:16384`
- `--spec 4 --spec-min-p 0.7`（投机解码）、`--expert-cache auto` + `expert-profile.bin`
- `--layer-split 24 --pipeline-windows 2`、`--ple-io mmap`、`--mmap-experts --resident-cpu-experts`
- `env` 里约 50 个 `STRATA_*` 开关是逐项 A/B 测出来的（prefill MMQ/GDN/route、KV host DMA、
  DP prefill、MTP stage0 等），**不要轻易删**。

## 重部署步骤

1. 按你机器改 JSON 里所有 `/home/xixi` 路径：`exe` / `cwd` / pack / native / expert-profile /
   tokenizer / mmproj / env 的 `LD_LIBRARY_PATH` 与 tuning 文件。
2. 用 `build-hip` 引擎（`STRATA_GEOMETRY` 默认、Hip 后端）：
   ```bash
   cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF
   cmake --build build-hip --target strata -j $(nproc)
   ```
3. pack 要用**本模型 GGUF** 重新 `tools/iq_pack.py`（不要沿用官方 pack，**不加** `--compat-bf16`）。
4. 放进 `Strata-config/`，通过 hub 的「模型切换」按钮切到 Qwen3.8（会写 `active/profile` +
   `active/codedir` 并重启），确认 `/health` `images:true`、512K、loaded。
5. 视觉编码器 `strata-vision-hip`（mmproj BF16）随 Qwen3.8 走，勿与 Qwen4 的 own-tower 混用。

_存档时间：2026-12-14。数据来自大主机 xixi-x870e 生产 profile。_
