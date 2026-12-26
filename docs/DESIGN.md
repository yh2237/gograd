# 設計と計測値

## テンソル・グラフ・メモリ管理

- `Tensor` は `Shape`・`Strides`・`DType`・`Device` と共有 `tensorStorage` を持つ。rank 4以下の形状・ストライドおよび2個以下の親ノード・version配列は `Tensor` 構造体内にインライン保持し、小演算グラフでのヒープ割当を抑える。推論向けのネイティブ半精度ストレージ `HalfTensor` はCPU / CUDAともに2バイト/要素で保持する。CPUは固定サイズバケットの `sync.Pool` 付きGoスライス、CUDAはサイズクラス別デバイスプール、Vulkan / DirectML推論は `gpu.Buffer` を使用する。
- ストレージはlease参照カウント、グラフは子ノード依存カウントで管理する。`Close` は公開ハンドルのみ終了し、依存グラフが残る間はストレージを保持する。
- 勾配記録中は親ノード・VJPクロージャ・ストレージversionを保存し、`Backward` でトポロジカル逆順に伝播する。`NoGrad` 時は補助バッファを即時解放する。
- 推論専用デバイス（Vulkan / DirectML）は `ReleaseGraph` 用の親リンクのみ保持し、導関数・学習処理は拒否する（詳細は [GPUバックエンド](GPU_BACKENDS.md)）。

## バックエンド実装

- CPU：amd64ではAVX2/FMAの6×16 SGEMMマイクロカーネルを実行時選択（`GOGRAD_SGEMM_4X16=0` で4×8）、arm64ではNEON 4×8マイクロカーネル・NEON skinny NN/NT・4×4 NEON転置Bパッキング（`tensor/sgemm_arm64.s`）、その他アーキテクチャでは純Goを使用する。細長行列（`m <= 4`）には `kc=64` タイル化と列並列化を備えたB非パック専用経路を用い、行タイル数がワーカー数より少ない小バッチ行列では行・列の2次元分割とロックフリーの静的ワーカー割り当てを行う。amd64の転置Bパネルのパッキングは8×8インレジスタAVX2転置（`packTransB16AVX`）で高速化し、リーフ重みにはストレージのversionに連動した2-hit遅延 `PackedB` キャッシュを備える。要素演算（`Max`/`Min` を含む）・単項数学演算（`Exp`/`Log`/`Log1p`/`Expm1`/`Sin`/`Cos`/`Softplus`/`Erf`/`Sqrt`/`Abs`）・活性化（`GELU`〔exact・approx〕/`ReLU`/`LeakyReLU`/`ELU`/`Sigmoid`/`SiLU`/`Tanh`/`Clamp`/`Dropout`、および単一ノード融合の `Mish`/`Hardswish`/`Hardsigmoid`、主要カーネルは2×アンロールおよび `//go:noescape` 指定）・reduction（順伝播の合計、大出力の並列縮約、逆伝播の加算展開を含む）・`Softmax`/`LogSoftmax`・`CrossEntropy`（行最大値およびlabel smoothing逆伝播を含む）・`MSELoss`/`L1Loss`/`SmoothL1Loss`/`BCEWithLogitsLoss`・`LayerNorm`/`RMSNormLast`/`GroupNorm`（順伝播・逆伝播ともAVX2化）/`InstanceNorm`/`BatchNorm`（NCHW連続ブロック、評価逆伝播の不要統計省略）・`Adam`/`AdamW`/`SGD`（momentum・decay・Nesterov対応）/`RMSprop`/`ClipGradNorm`・8×8インレジスタ転置・4行同時INT8内積（`dotInt8F32x4AVX` / `dotInt8F32o4AVX`）・グループ単位INT4内積（`dotInt4GroupsF32o4AVX` / `dotInt4GroupsF32x4AVX`）をamd64ではAVX2/FMA、arm64では主要演算をNEON（`autograd/cpu_neon_arm64.s`）でベクトル化し、CPU版 `ScaledDotProductAttention` / `ScaledDotProductAttentionCausal`（通常はscale・mask・softmax 1パス融合、`flash` 指定または長系列 `auto` では順・逆伝播でパック済みKタイルを再利用しCausal時は上三角タイルをスキップするSGEMMベースのオンラインsoftmaxタイル化）・`GRU`/`LSTM`（層・セルとも全タイムステップ一括入力投影SGEMM＋直接BPTT融合）・`Linear`/`MultiheadAttention` のバイアス加算・`BiasGELU`・`BiasResidual`・`GeGLU`・`SwiGLUProjection` を融合する。`RotaryHalf` の `(theta, half)` 単位で伸長する基底三角関数テーブルキャッシュ、`KVCache` のプール済み容量倍増バッファ追記、`Gather`/`ScatterAdd` の連続スライス一括処理、`ArgMax`/`ArgMin`/`TopK`/`ArgSort` のCPUゼロコピー読み取り、`Pool2d` と `Interpolate` の計算プランキャッシュ、グラフ走査の `visitEpoch` 世代カウンタ化、`parallelBatches` の静的分割、N次元ブロードキャストと行ストライドビューの連続内側ストライド高速化、並列化（`Conv1d`/`Conv1dGEMMStride`〔`k=1, s=1, p=0` ゼロコピー経路付き〕/`ConvTranspose1d`〔SGEMM＋col2im/im2col〕/`Conv2d`〔1×1 pointwise高速経路付き〕/`ConvTranspose2d`〔SGEMM＋col2im/im2col〕/`Pool2d`/`Interpolate`/`BatchNorm`/`CrossEntropy`/`LayerNorm`/`RMSNormLast`/`GroupNorm`/`InstanceNorm`/`MultiheadAttention`/`QuantizedLinear`/`QuantizedLinear4`）、中間勾配の `sync.Pool` 再利用を行う。
- CUDA
  - Windows/amd64およびLinux/amd64（`internal/linuxdl` の24引数SysV ABI動的ローダー経由）でcgoなしに動作する。行列積はcuBLAS（`transB` 直接指定、strided-batched GEMM、ブロードキャスト重み勾配の平坦化、スレッド/デバイス単位のhandle・streamキャッシュ）を使用する。ホスト・デバイス間およびデバイス間転送は `cudaMemcpyAsync` でカレントstream順に実行する。BF16有効時はGEMMオペランドに2D BF16シャドウキャッシュ（`cuda.CaptureID()` でCUDAグラフ記録中も安全に更新）を使い、累積・master weight・勾配・optimizer stateはFP32で保持する。
  - rank 6までのview・broadcast・reduction・要素演算（連続整列時の `float4` ベクトル化）・活性化（`SiLU`/`LeakyReLU`/`ELU` 融合）・正規化（`RMSNormLast` 融合、`GroupNorm` 2D共有メモリ集約逆伝播）・索引演算（`IndexSelect`/`Gather`/`Scatter`/`ScatterAdd`/`ScatterAddIndex`）・`CumSum`・`AdaptiveMaxPool2d`・`SmoothL1Loss`・`CrossEntropy`（label smoothing対応）・`Dropout`・`CustomOp`・`Adam`/`AdamW`/`SGD`/`RMSprop`/`ClipGradValue`・`KVCache` の容量倍増インプレース追記・`QuantizedLinear`/`QuantizedLinear4`（warp集約INT8/INT4 GEMVおよびタイルGEMM）・`HalfTensor`/`HalfLinear` 等はNVRTCカーネル（またはホスト連携）で実装し、`gpu.Get("cuda")` の推論アダプタも `ViewBackend` / `ViewBinaryOpBackend` / `ViewMatMuler` / `ReduceBackend` / `VisionBackend` / `BatchNormBackend` を含む全拡張インターフェースを実装する。`DeviceCache` は単一デバイス向けにロックフリーのatomic参照経路を持ち、キャッシュヒット時のOSスレッド固定とカーネル名スライス割当を省く。CUDA Graph版 `AdamW` はバイアス補正係数をステップ更新時に事前計算する。`MultiheadAttention` のself-attentionはQKV一括投影とhead分割/統合カーネルを使用し、初回勾配書き込み時は `beta=0` 経路で事前のゼロ埋めを省略する。
  - Attention：実体化経路（cuBLAS + 融合mask/scale/softmax〔マスク1回読み取り・Causal対応〕）と、2Dレジスタタイル化したFP32オンラインsoftmaxのFlashAttention経路（head次元128まで、Causal時は上三角タイルをスキップ、Backwardは `__expf` とタイル再計算）を持つ。`auto` は実体化スコアscratchの見積もりが1 GiB以上の場合にFlashAttentionを選択する。
  - Conv2d / ConvTranspose2d / Pooling / BatchNorm：Conv2dは1バッチ・1グループ単位の空間タイルim2col + GEMM（予算4 MiB、出力位置最大512、Backwardでタイル再計算、bias勾配はチャネル当たり256スレッドの共有メモリ集約）。ConvTranspose2dはcuBLAS + col2im/im2col + ブロック単位bias集約。Poolingはウィンドウ幾何共通化・CUDAはatomic scatter。BatchNormはfloat64累積の統計計算とデバイス上カウンタ更新でCUDAグラフ再生に対応する。
  - CUDAメモリプール：デバイス・stream・サイズクラス別（256 B / 4 KiB / 64 KiB / 1 MiB刻み）、既定上限2 GiB。`cudaMalloc` 失敗時はキャッシュ解放後に1回再試行する。
- Vulkan / DirectML：遅延コマンドバッチ記録（最大512 op）と完了後回収（`pendingRelease`）を採用する。両バックエンドともネイティブの1ディスパッチ `Embedding` シェーダおよびオンラインsoftmax `Attention` シェーダ（Causalタイルスキップ・4Dストライドマスク対応、value次元512まで）を備える。Vulkanはバッキング `VkBuffer` 単位の読み書きハザード追跡によりRAW/WAW/WAR依存がある箇所にのみコンピュートバリアを挿入する。DirectMLは単一の拡張可能shader-visible descriptor heap、再利用 `IDMLBindingTable`、プール済みフラッシュ作業領域、インライン入力バインディング、最大128件の演算子キャッシュ、およびWindowsイベントを用いたフェンス完了待機（`SetEventOnCompletion` + `WaitForSingleObject`）を用いる。`SiLU`/`LeakyReLU`/`ELU`・`RMSNormLast` を1ディスパッチで実行する。

## 計測値

環境：Windows/amd64、Go 1.27.0（`CGO_ENABLED=0`）、Intel Core i5-12400（12論理コア）、NVIDIA GeForce RTX 3060 Ti。

### Transformer 1学習ステップ（`cmd/transformer-bench`）

4層、model 256、heads 4、FFN 1024、batch 16、系列長256（forward + backward + 勾配クリップ + AdamW）。

| 実行条件 | ステップ時間 |
| --- | ---: |
| CPU FP32 | 431.9–470.3 ms |
| CUDA FP32 eager | 18.2 ms |
| CUDA FP32 graph replay | 26.7 ms |
| CUDA BF16 eager | 12.6–14.6 ms |
| CUDA BF16 graph replay | 15.2 ms |

### CUDA Attention（`cmd/attention-bench`）

batch 1、heads 4、head次元64、CUDA event計測。

| 系列長 | 実体化 forward / step | Flash forward / step | 実体化ピーク増分 | Flashピーク増分 |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 0.077 / 0.215 ms | 0.071 / 0.250 ms | 3.50 MiB | 1.01 MiB |
| 1024 | 0.373 / 1.069 ms | 0.524 / 2.884 ms | 50.00 MiB | 4.03 MiB |
| 4096 | 5.515 / 15.315 ms | 7.446 / 28.576 ms | 776.00 MiB | 16.12 MiB |

### CPU・CUDAマイクロベンチマーク（`go test -bench`）

同環境（Intel Core i5-12400、NVIDIA GeForce RTX 3060 Ti、`CGO_ENABLED=0`）での比較。

| ベンチマーク | 改善前 / 比較基準 | 改善後 / 計測値 | 倍率 / 削減 |
| --- | ---: | ---: | ---: |
| `BenchmarkAuditCrossEntropyCPU` | 915.2 µs | 81.0 µs | 11.3× |
| `BenchmarkCPUBinaryRankFour/broadcast` | 1,395.1 µs | 129.7–146.2 µs | 9.5–10.8× |
| `BenchmarkCPUSoftmax/log_softmax/attention` | 25.80 ms | 6.83 ms | 3.8× |
| `BenchmarkCPUSoftmax/log_softmax/small` | 5.99 µs | 1.58 µs | 3.8× |
| `BenchmarkTransformerTrainingStepCPU` | 38.51 ms (66.57 MB/op) | 28.46 ms (11.83 MB/op) | 1.35×（割当 -82%） |
| `BenchmarkSGEMMSkinny/m4/NN/set` | 1,313.1 µs (6.39 GFLOP/s) | 189.9 µs (44.18 GFLOP/s) | 6.9× |
| `BenchmarkSGEMMSkinny/m4/NN/add` | 1,865.4 µs (4.50 GFLOP/s) | 234.4 µs (35.79 GFLOP/s) | 8.0× |
| `BenchmarkCausalAttention` CPU flash（seq 512, d=64, 4 heads） | Full 5.01 ms | Causal 1.89 ms | 2.65× |
| `BenchmarkCausalAttention` CUDA flash（seq 1024, d=64, 2×4 heads） | Full 0.929 ms | Causal 0.498 ms | 1.86× |
| `BenchmarkAutoregressiveDecodeCUDA`（batch 32） | Recompute 18.59 ms | In-place KVCache 10.24 ms | 1.82× |
| `BenchmarkQuantizedLinearCUDA`（1024×1024、`m=1`） | — | Q8 23.9 µs / Q4(g32) 21.3 µs | — |

同環境での融合RNN・融合活性化・単項数学AVX2の計測値（RNNは `batch=8, seq=64, in=128, hidden=128`、要素演算は `n=65,536`）。

| ベンチマーク | 計測値 | 割当 |
| --- | ---: | ---: |
| `BenchmarkGRUForwardCPU` / `BenchmarkGRUTrainStepCPU` | 1.67 ms / 5.01 ms | 40.9 KB (326) / 621.4 KB (743) |
| `BenchmarkLSTMForwardCPU` / `BenchmarkLSTMTrainStepCPU` | 3.25 ms / 6.29 ms | 115.1 KB (2,580) / 909.0 KB (4,494) |
| `BenchmarkHardsigmoidCPU/forward` / `BenchmarkHardswishCPU/forward` | 8.18 µs / 10.72 µs | 790 B (8) / 784 B (8) |
| `BenchmarkMishCPU/forward` / `BenchmarkBCEWithLogitsCPU/forward` | 40.17 µs / 451.84 µs | 815 B (8) / 1,435 B (11) |
| `BenchmarkCPUUnaryMathAVX`（`Cos` / `Sin` / `Erf` / `Expm1` / `Softplus` / `Log1p` / `Log` forward） | 33.2 / 35.9 / 44.7 / 48.7 / 54.4 / 77.1 / 121 µs | — |

Linux/amd64（Go 1.27.0、`CGO_ENABLED=0`、Intel Core i7-5500U、4論理コア）での `ConvTranspose2d` SGEMM化と量子化線形層の計測。

| ベンチマーク | 改善前 / 比較基準 | 改善後 / 計測値 | 倍率 |
| --- | ---: | ---: | ---: |
| `BenchmarkConvTranspose2dCPU/b4_c32to32_k4_s2_hw16/forward` | 51.74 ms | 3.12 ms | 16.6× |
| `BenchmarkConvTranspose2dCPU/b4_c32to32_k4_s2_hw16/forward+backward` | 124.91 ms | 8.77 ms | 14.2× |
| `BenchmarkConvTranspose2dCPU/b4_c64to32_k3_s1_hw14/forward` | 27.65 ms | 1.55 ms | 17.9× |
| `BenchmarkConvTranspose2dCPU/b4_c64to32_k3_s1_hw14/forward+backward` | 88.35 ms | 4.22 ms | 20.9× |
| `BenchmarkQuantizedComparison`（1024×1024、`m=1`） | F32 591.1 µs | Q8 303.4 µs / Q4(g32) 546.8 µs | 1.95× / 1.08× |

Vulkan / DirectMLの推論計測は [GPU推論の性能](GPU_BACKEND_PERFORMANCE.md) を参照してください。
