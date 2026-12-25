# GPU推論の性能

## 測定条件

`cmd/gpu-infer-bench` を用い、デバイス常駐のFP32 / `NoGrad` 推論（view実体化・割当・`gpu.Synchronizer` 完了待機・`ReleaseGraph` を含む）を計測した。初期化・重み転送・初回forward・ホスト読み戻しは中央値に含めない。全反復後にCPU出力と照合し（`atol=1e-4`、`rtol=1e-4`、コサイン類似度0.999以上）メモリリークがないことを確認している。

- 環境：Windows/amd64、Go 1.27.0（`CGO_ENABLED=0`）、Intel Core i5-12400（12論理コア、`GOMAXPROCS=12`）、NVIDIA GeForce RTX 3060 Ti、Vulkan 1.4.341、DirectML Feature Level 6.4
- コマンド：`go run ./cmd/gpu-infer-bench -warmup 2 -iters 7`
- ワークロード（batch=1、seq=64、model=768、FFN=3072、heads=12、Encoder=12層）
  - `gemm`：`[768,768] @ [768,768]`
  - `projection`：`[64,768] @ [768,768]`
  - `ffn`：`[1,64,768]` → Linear(3072) → bias + erf式GELU → Linear(768) + bias
  - `encoder`：time-major Conv1d（kernel=3, stride=1, padding=1）→ 12層 pre-norm `TransformerEncoderLayer`

## 実測値

単位はms。倍率は同一workloadのCPU中央値に対する比。

| workload | CPU median / p95 | Vulkan median / p95 | Vulkan倍率 | DirectML median / p95 | DirectML倍率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| gemm | 2.304 / 4.119 | 0.333 / 0.566 | 6.91x | 0.246 / 0.359 | 9.37x |
| projection | 0.214 / 0.287 | 0.118 / 0.277 | 1.82x | 0.221 / 0.874 | 0.97x |
| ffn | 5.659 / 7.660 | 0.619 / 1.551 | 9.14x | 0.461 / 0.658 | 12.27x |
| encoder | 47.012 / 55.702 | 8.239 / 9.011 | 5.71x | 6.637 / 7.892 | 7.08x |

EncoderのCPU対比最大絶対誤差はVulkan `7.63e-6`、DirectML `9.54e-6`（コサイン類似度 1.0）。

## 測定の前提

- 常駐データのsteady stateに対する測定であり、ホスト転送込みの速度や他のGPU・形状での性能は保証しない。
- Linux実GPU計算およびAMD / Intel GPUは未検証。
