# Qwen4-35B-A3B UD-Q4_K_M — 大主机（xixi-x870e）生产最优配置存档

本目录的 `strata-qwen4-x870e-best.json` 保存大主机 `xixi-x870e`（Ryzen 9 9950X / 59 GiB RAM / 双 RX 7900 XTX）实测调优后的生产配置，与 `docs/qwen38/` 保持一致的存档结构。

## 关键调优改动（2026-12-15）

1. **投机解码切换为 DFlash2**：从单层 MoE MTP（`--spec 3`，占 1,923 MiB 显存）切换到 `incoai/Qwen4-35B-A3B-DFlash2` Q8_0 pack（`--spec 8 --draft-conf 0.35`，`block-input` taps，仅占 **550 MiB** 显存）。
   - 释放 ~1.37 GiB 显存后，CUDA1 的 `prompt pool` 从 1,673/2,560 提升至 **2,560/2,560（双卡 100% 满驻留）**，且整段 **512K 上下文全常驻 VRAM**（此前 372K 以上需回退 host 流式 K/V）。
2. **`GPU_MAX_HW_QUEUES=8` + `kfdq.cpp` 队列停放修复**：修复 TP prefill ~30% 队列争抢掉速；同时 `kfdq.cpp` 将每卡超出 8 槽位的空闲计算队列停放到 `<= 8`，双卡待机功耗保持 **~13W + 17W（0% 占用）**。
3. **`STRATA_PREFILL_STREAM_MIN=1` 与 `STRATA_PREFILL_EQUAL=1`**：已同步合入 `arch_defaults.cpp`（2-GPU `q4_lite` Tier B），修复 65–480 token 增量续写误入慢速 `staged` 路径的问题。
4. **显存与系统内核稳定性**：
   - `--vram-reserve-mib 512`（解决长上下文逼近显存上限触发 `#2065` 告警）与 `STRATA_NO_ARENA_THP=1`；
   - 保持 `--max-context 524288`（适配本机 59 GiB 物理内存）；
   - 系统级配置 `/etc/sysctl.d/99-strata.conf` 设置 `vm.compaction_proactiveness=0`。
5. **引擎源码无损优化**：`tp_state_move` 常驻 K/V 与 indexer 增量跳过（`STRATA_TP_RES_SKIP=1`）、`SuffixDrafter::sync_prefix` 增量前缀复用。

## 实测 A/B 对比（双 RX 7900 XTX，`temperature=0`，`enable_thinking=false`）

| 场景 | 优化前（MTP `--spec 3`, 默认 4 队列） | 优化后（DFlash2 `--spec 8`, 8 队列 + 源码优化） | 变化 / 校验 |
|---|---|---|---|
| 代码生成（短上下文） | Decode **298.6 tok/s** | Decode **347.4 tok/s** | **+16.3%**，逐字一致 |
| 34K 长上下文冷 Prefill + Decode | 3,442 ms (9,939 t/s) / **294.3 tok/s** | 3,354 ms (10,199 t/s) / **472.5 tok/s** | Decode **+60.6%**，逐字一致 |
| 34K 短续写（+19~21 tok） | Prefill **72.8 ms** / Decode **262.6 tok/s** | Prefill **37.7 ms** / Decode **366.7 tok/s** | TTFT **1.93× 提速**，Decode **+39.6%**，逐字一致 |
| 34K 中等续写（+352 tok） | Prefill **257.1 ms** / Decode **194.2 tok/s** | Prefill **134.9 ms** / Decode **270.0 tok/s** | TTFT **1.91× 提速**，Decode **+39.0%** |
| 128K 长上下文冷 Prefill | （此前 84K–364K 仅 6,748–7,612 t/s） | **11,597 ms (11,114 tok/s)**（含图捕获） | **~+46% ~ +65%** |
| 129K 短续写（+19 tok） | （此前 364K 仅 11 tok 耗时 359 ms） | **38.2 ms** / Decode **339.8 tok/s** | TP 切换开销降至 **O(1) ~9.5 ms** |
| 待机双卡功耗 | `GPU_MAX_HW_QUEUES=8` 修复前 223W | **13–19W / 卡（0% 占用）** | 节省 ~190W 待机功耗 |

## DFlash2 权重准备（重部署参考）

```bash
# 从 HuggingFace 拉取 incoai/Qwen4-35B-A3B-DFlash2 并打包 Q8_0
python tools/dflash2_pack.py model.safetensors config.json qwen4-35b-a3b-dflash2-q8_0.pack
# 生成完整 248,320 恒等词表映射
python -c 'import struct; open("draft_vocab_full.bin","wb").write(struct.pack("<248320i", *range(248320)))'
```

_存档时间：2026-12-15。数据来自大主机 xixi-x870e 实测。_
