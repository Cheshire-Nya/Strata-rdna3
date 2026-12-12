# Qwen4-35B-A3B Vision (`strata-vision` own-tower)

This fork includes the standalone C++17 own-tower `strata-vision` encoder ported from upstream `Niko1221/Strata` (`terminal/tools/vision`), replacing the older `llama.cpp` `mtmd` reader that fails on the `qwen4` pre-tokenizer.

`Strata-rdna3`'s engine (`--vision`, `SVE1`, `kImagePad = 248056`, Qwen4 3D M-RoPE) and `serve/server.py` already speak the same protocol (`READY <n_embd> own`, `ENC`/`OK`/`QUIT`), so no engine-side changes are required.

## 1. Build `strata-vision` (CPU, recommended)

Runs resident in host RAM (~916 MB RSS) using runtime-dispatched AVX2/AVX-512 kernels without taking VRAM away from KV cache or expert slots:

```bash
cmake -S tools/vision -B build-vision -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_PORTABLE=OFF
cmake --build build-vision --target strata-vision -j $(nproc)
```

Optional HIP GPU build (`gfx1100`):

```bash
cmake -S tools/vision -B build-vision-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_HIP=ON \
  -DSTRATA_VISION_HIP_ARCHS=gfx1100
cmake --build build-vision-hip --target strata-vision-hip -j $(nproc)
```

## 2. Smoke-test the encoder

```bash
build-vision/bin/strata-vision --mmproj /models/qwen4-35b-a3b/mmproj-BF16.gguf --threads 16
# Expect: READY <n_embd> own
# Type QUIT and press Enter to exit
```

## 3. Run with `serve/server.py`

Use `docs/qwen4/strata-qwen4-best-tp-vision.json` (dual RX 7900 XTX) or `docs/qwen4/strata-qwen4-best-1gpu-vision.json` (single RX 7900 XTX), editing the model/mmproj paths and `threads` for your machine. When `"vision"` is present in the run config, `serve/server.py` automatically appends `--vision` to the engine arguments and `/health` reports `"images": true`.

Notes:
- Use the Qwen4-35B-A3B `mmproj-BF16.gguf` (`qwen3vl_merger`, no deepstack layers).
- On dual-GPU TP configs, image prefill turns automatically fall back from `tp_prefill` to the standard prefill path; text-only turns and decode are unaffected.
