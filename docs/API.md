# APIリファレンス

CPU / CUDAの学習・推論および共通ユーティリティのAPI仕様です。Vulkan / DirectML固有の対応範囲と制約は [GPUバックエンド](GPU_BACKENDS.md) を参照してください。

## パッケージ別API一覧

| パッケージ | 主なAPI | 用途 |
| --- | --- | --- |
| `tensor` | `Device`（`CPU`, `CUDA`, `Vulkan`, `DirectML`） | デバイス指定 |
| `autograd` | `New`, `Zeros`, `Ones`, `Full`, `ZerosLike`, `OnesLike`, `Arange`, `Linspace`, `Eye`, `Randn`, `OneHot`, `CausalMask`, `MakeKeyPaddingMask`, `IntTensor`（`NewInt64`/`NewInt32`/`ArangeInt`）, `BoolTensor`（`NewBool`/`Eq`/`Ne`/`Gt`/`Lt`/`Ge`/`Le`）, `HalfTensor`（`NewFloat16`/`NewBFloat16`/`ToFloat16`/`ToBFloat16`/`ToFloat32`）, `ToHost`, `CopyFrom`, `Detach`, `Backward`, `BackwardWithOptions`, `BackwardWithGrad`, `BackwardWithGradOptions`, `Checkpoint`, `CustomOp`, `GradCheck`, `ReleaseGraph`, `Close` | テンソル生成・整数/真偽/半精度テンソル・転送・逆伝播（VJP）・チェックポイント・カスタム演算・勾配検証・寿命管理 |
| `autograd` | `Add`, `Sub`, `Mul`, `Div`, `Max`, `Min`, `Neg`, `AddScalar`, `SubScalar`, `MulScalar`, `DivScalar`, `PowScalar`, `Exp`, `Log`, `Sqrt`, `Sigmoid`, `Tanh`, `Sin`, `Cos`, `Softplus`, `Erf`, `Log1p`, `Expm1`, `Abs`, `ReLU`, `GELU`, `SiLU`, `LeakyReLU`, `ELU`, `Mish`, `Hardswish`, `Hardsigmoid`, `Clamp`, `Where`, `WhereTensor`, `MaskedFill`, `MaskedFillTensor` | 要素演算・活性化・マスク・broadcast |
| `autograd` | `Reshape`, `Unsqueeze`, `Squeeze`, `SqueezeAxis`, `Flatten`, `Transpose`, `Permute`, `Slice`, `Split`, `Chunk`, `Unbind`, `Expand`, `BroadcastTo`, `Repeat`, `Flip`, `Roll`, `Diag`, `Outer`, `Triu`, `Tril`, `Pad1d`, `Pad1dWithMode`, `Pad2d`, `Pad2dWithMode`, `PixelShuffle`, `Contiguous`, `Concat`, `Stack`, `IndexSelect`, `IndexSelectTensor`, `Gather`, `GatherTensor`, `Scatter`, `ScatterAdd`, `ScatterAddIndex`, `Sum`, `SumAll`, `SumKeepDim`, `Mean`, `MeanAll`, `MeanKeepDim`, `Prod`, `LogSumExp`, `MaxAxis`, `MinAxis`, `Var`, `Std`, `Norm`, `CumSum`, `TopK`, `ArgMax`, `ArgMaxTensor`, `ArgMin`, `ArgMinTensor`, `ArgSort`, `MatMul`, `Linear` | 形状・分割・インデックス・view・reduction・行列積・線形変換 |
| `autograd` | `Embedding`, `EmbeddingWithPadding`, `EmbeddingTensor`, `Softmax`, `LogSoftmax`, `Dropout`, `ScaledDotProductAttention`, `ScaledDotProductAttentionCausal`, `CrossEntropy`, `CrossEntropyTensor`, `CrossEntropyWithLabelSmoothing`, `CrossEntropyWithOptions` | Transformer・分類演算 |
| `autograd` | `Conv1d`, `Conv1dGEMM`, `Conv1dGEMMStride`, `Conv1dWithOptions`, `ConvTranspose1d`, `Conv2d`, `ConvTranspose2d`, `MaxPool1d`, `AvgPool1d`, `AdaptiveAvgPool1d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `AdaptiveMaxPool2d`, `Interpolate1d`, `Interpolate2d`, `BatchNorm`, `LayerNorm`, `GroupNorm`, `GroupNormWithOptions`, `InstanceNorm`, `RMSNorm`, `RMSNormLast` | 畳み込み・pooling・補間・正規化 |
| `autograd` | `RotaryHalf`, `GeGLU`, `SwiGLUProjection` | RoPE・GLU |
| `autograd` | `LinearLayer`（`NewLinearLayerWithOptions`）, `HalfLinear`, `QuantizedLinear`, `QuantizedLinear4`, `EmbeddingLayer`, `Conv1dLayer`（`NewConv1dLayerWithOptions`）, `Conv2dLayer`, `ConvTranspose2dLayer`, `MaxPool2dLayer`, `AvgPool2dLayer`, `AdaptiveAvgPool2dLayer`, `BatchNormLayer`, `LayerNormLayer`, `GroupNormLayer`, `InstanceNormLayer`, `RMSNormLayer`, `DropoutLayer`（`ForwardAuto`/`AsTensorLayer`）, `ReLULayer`, `GELULayer`, `SiLULayer`, `SigmoidLayer`, `TanhLayer`, `LeakyReLULayer`, `ELULayer`, `FlattenLayer`, `GRUCell`, `GRU`, `LSTMCell`, `LSTM`, `MultiheadAttention`, `TransformerEncoderLayer`, `Sequential`, `ModuleList`, `ModuleDict` | 層・モジュール・コンテナ |
| `autograd` | `MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`, `BCEWithLogitsLoss`, `NLLLoss`, `NLLLossWithOptions`, `KLDivLoss`, `KLDivLossWithOptions`, `CosineSimilarity` | 損失関数・類似度 |
| `autograd` | `NewExecutionContext`, `Bind`, `BindModule`, `NoGrad`, `Autocast`, `SetOptions`, `SetCUDA`, `WithCUDA`, `NewCUDAContext`, `NewCUDAContextOn`, `RunBranches` | 実行コンテキスト・CUDA制御 |
| `autograd` | `Module`, `StateDict`, `LoadStateDict`, `SaveSafeTensors`, `SaveSafeTensorsMetadata`, `SaveSafeTensorsDType`, `SaveSafeTensorsHalf`, `LoadSafeTensors`, `LoadSafeTensorsWithOptions`, `LoadSafeTensorsHalf`, `OpenSafeTensorFile`, `LoadSafeTensorsStream`, `OpenShardedSafeTensors`, `LoadShardedSafeTensors` | state管理・safetensors I/O |
| `autograd` | `Optimizer`, `CheckpointOptimizer`, `LRScheduler`, `NewAdam`, `NewAdamW`, `NewAdamWWithOptions`, `NewAdamWGroups`, `NewSGD`, `NewSGDGroups`, `NewRMSprop`, `InitZeros`, `InitOnes`, `InitConstant`, `InitUniform`, `InitNormal`, `InitXavierUniform`, `InitXavierNormal`, `InitKaimingUniform`, `InitKaimingNormal`, `PartitionParameters`, `ClipGradNorm`, `ClipGradValue`, `NewOneCycle`, `NewOneCycleLR`, `NewCosineAnnealingLR`, `NewCosineAnnealingWarmRestarts`, `NewStepLR`, `NewMultiStepLR`, `NewExponentialLR`, `NewLinearLR`, `NewSequentialLR`, `NewReduceLROnPlateau`, `GradAccumulator`, `TrainingLoop`, `SaveTrainingCheckpoint`, `LoadTrainingCheckpoint` | 最適化・初期化・スケジューラ・学習ループ・checkpoint |
| `cuda` | `SetCurrentStream`, `CurrentStream`, `WithStream`, `NewEvent`, `Capture`, `MemoryStats`, `ResetAllocationPeak`, `SetPoolCacheLimit`, `ReleasePool` | stream / event / graph / プール制御 |
| `data` | `Dataset`, `SliceDataset`, `NewSubset`, `RandomSplit`, `NewIndexSampler`, `NewLoader`, `Stack`, `PadSequences`, `OpenIDX`, `TransformDataset`, `ParseNumericCSV`, `FitStandardizer`, `ReadWAV`, `WriteWAV` | ホストデータ処理・augmentation・prefetch |
| `metrics` | `Mean`, `Accuracy`, `TopKAccuracy`, `Regression`, `ConfusionMatrix` | ホスト評価指標 |
| `torchpth` | `Read` | PyTorch zip checkpointのFP32読み込み |

## 実行コンテキストとCUDA管理

- `ExecutionContext` は勾配記録・`ExecutionOptions`・CUDAデバイス/stream設定をスコープ分離する。異なる明示的コンテキスト間の演算はpanicする（未bindの定数は参加可能）。
- モデル構築後はforward前に `BindModule` を呼ぶ。既存グラフや別コンテキストの割当に対するbindはエラー。
- `NoGrad` と `Autocast` はコンテキスト全体に作用し、入れ子・panic時に元の状態を復元する。
- `ExecutionOptions` の既定値は `BF16Autocast: false, AttentionAlgorithm: "auto"`。`AttentionAlgorithm` は `"materialized"` / `"flash"` / `"auto"`（空文字は `"auto"`、不正値はエラー）。
  - `auto` はCUDA上で実体化スコアscratchが1 GiB以上かつhead次元128以下の場合のみtiled（flash）経路を選択する。
  - BF16はCUDA GEMMのオペランドとシャドウにのみ使用し、累積・勾配・master weight・optimizer state・Conv2d・flash attentionはFP32。
- パッケージ直下の `New` / `Zeros` / `NoGrad` / `AttentionAlgorithm` は未bindテンソル向けのグローバル既定スコープを使用する。並行workerは独立した `ExecutionContext` とモデルstateを持つこと。
- CUDAのデバイス・stream・capture状態はOSスレッド単位で管理される。CUDA処理中は `NewCUDAContext` / `NewCUDAContextOn` でOSスレッドを固定する。`SetCUDA` の設定は `WithCUDA` で一時適用される。
- `RunBranches` は各分岐を別streamへenqueueし、カレントstreamへeventで合流させる。`Capture` は明示的stream上でのみ実行でき、同一スレッドでの入れ子は拒否される。
- CUDAメモリプールは既定上限2 GiB（`SetPoolCacheLimit` / `ReleasePool` / `MemoryStats` で管理）。使用中およびCUDAグラフ予約中の割当は解放しない。

## ストレージとグラフの寿命

| 操作 | 仕様 |
| --- | --- |
| `Close` | ハンドルの公開利用を終了（冪等）。依存中のviewやグラフが参照する割当は内部保持される |
| `ReleaseGraph` | 中間ノードと内部の一時末端を回収する（呼び出し側所有の入力・パラメータは `Close` が必要） |
| `RetainData` | `ReleaseGraph` / `Backward` 後も値と割当を保持（履歴は保持しない。不要時に `Close`） |
| `RetainGrad` | 中間テンソルの勾配を保持（不要時に `Close`） |
| `Detach` | 独立ストレージへコピーして履歴を切断 |
| `Backward` / `BackwardWithOptions` | 既定では履歴を消費し未使用CUDA中間値を回収する。`RetainGraph: true` で再実行可能 |

- `CopyFrom` とeager optimizer更新はストレージのversionを進める。`Backward` は勾配書き込み前に保存した入力・出力のversionを検証する（`Data` スライスへの直接書き込みや外部CUDA書き込み・グラフ再生は追跡対象外）。
- `Data` と `Buffer()` は借用参照。`Tensor` と `IndexBuffer` はポインタで扱い値コピーしない。

## 演算仕様

### 要素演算・形状・Transformer演算

- `Max` / `Min` は同値時に勾配を右辺へ送る。`Clamp` は境界を含めて勾配を通す。`Sqrt` の0での微分は無限大。
- `Softplus` は `max(x,0)+log1p(exp(-|x|))`、`Log1p` / `Expm1` は0近傍の桁落ちを回避する。
- `Reshape`（および `IntTensor.Reshape`）は最大1つの `-1` 軸を自動推論する。`Unsqueeze` と `Permute` は負軸指定に対応する。`Flatten(a, start, end)` は両端を含む（負軸可、スカラーは `[1]`）。
- `MatMul(a, b)` は2次元以上のバッチブロードキャストに加え、1次元同士の内積（スカラー出力）および1次元と多次元の積に対応する。`Linear(x, w, b)` は任意の前置次元に対して `x @ w^T + b`（`b` はnil可）を計算する。
- `SumKeepDim` / `MeanKeepDim`、`Prod`、`LogSumExp`、`MaxAxis` / `MinAxis`、`Roll`、`Diag`、`Outer`、`Unbind`、`BroadcastTo`、`Triu` / `Tril`、`Pad1dWithMode` / `Pad2dWithMode`（`PadConstant` / `PadReflect` / `PadReplicate`）、`OneHot`、`Scatter` / `ScatterAdd` / `ScatterAddIndex`、`CumSum`、`ArgSort` を提供する（`ConvTranspose2d`、`CumSum`、`Scatter` / `ScatterAddIndex`、`AdaptiveMaxPool2d`、`ClipGradValue`、`CustomOp` を含め全公開微分演算がCPU / CUDA両対応）。
- 縮約する軸の長さが 0 なら、`Sum` は出力を 0、`Mean` は `NaN` で埋める。長さ 0 の軸が縮約後も残る場合、出力は空になる。
- `Dropout` は `seed` と要素indexのhashでマスクを生成する（PyTorch乱数列とは異なる）。
- `ScaledDotProductAttentionCausal(q, k, v)` はマスクテンソルを割当てずに `j <= i + (nk - nq)` のCausalアテンションを計算し、CPU / CUDA FlashAttentionおよびVulkan / DirectMLネイティブシェーダで上三角タイルをスキップする。
- `RotaryHalf(x, theta)` / `RotaryHalfWithOffset(x, theta, offset)`：`[batch,heads,seq,headDim]`（偶数 `headDim`、正の `theta`、非負 `offset`）に半回転RoPEを適用（CPU/CUDA/Vulkan/DirectML 1ディスパッチ融合）。
- `GRUCell` / `GRU` / `LSTMCell` / `LSTM`：PyTorch互換のゲート順（GRU: `r,z,n`、LSTM: `i,f,g,o`）とパラメータ名を使い、多層・双方向・任意ドロップアウトに対応する。
- `GroupedQueryAttention` / `KVCache` / `TransformerDecoderLayer` / `SampleToken`：MHA・GQA・MQA、RoPE＋増分KVキャッシュデコード（CPU / CUDAともに容量倍増バッファへのインプレース追記）、Pre-Norm Llama型デコーダブロック、greedy/top-K/top-Pサンプリングを提供。
- `HalfTensor` / `HalfLinear`（`NewFloat16` / `NewBFloat16` / `NewHalfLinear` / `SaveSafeTensorsHalf` / `LoadSafeTensorsHalf`）：CPU / CUDAで2バイト/要素のFP16・BF16ストレージを保持し、FP32展開なしで重み保存・読み込みおよび推論（CUDA BF16はcuBLAS直接実行）を行う。
- `QuantizedLinear` / `QuantizeRowInt8`（行単位対称INT8）および `QuantizedLinear4` / `QuantizeGroupInt4`（グループ単位対称INT4、既定 `groupSize=32`）：CPU（AVX2 / NEON）およびCUDA（`ToCUDA` / デバイス保持）の量子化推論と、`SaveFile` / `LoadQuantizedLinear` / `LoadQuantizedLinear4` / `QuantizeLinearLayersInt8` / `QuantizeLinearLayersInt4` を提供。
- `Conv1dWithOptions(x, w, b, opts)`：既定で `[N, C, L]`（`ChannelsLast: true` で `[N, L, C]`）、任意のstride / padding / dilation / groups、nilバイアスに対応する。`NewConv1dLayerWithOptions` と `NewLinearLayerWithOptions` はバイアス省略（`Bias: false`）に対応する。
- `GroupNormWithOptions(x, w, b, groups, opts)`：rank 2以上の `[N, C, ...]`（`ChannelsLast: true` で `[N, ..., C]`）および任意 `w` / `b`（nil可）に対応する。
- `ConvTranspose1d` / `Interpolate1d` / `Interpolate2d` / `KLDivLoss` / `CosineSimilarity`：CPU/CUDA対応の転置畳み込み・リサイズ（nearest/linear/bilinear）・KLダイバージェンス・コサイン類似度。
- `Jacobian(fn, x)` / `HVP(fn, x, v, eps)` / `JVP(fn, x, v, eps)`：逆伝播ヤコビアン・ヘシアン-ベクトル積・ヤコビアン-ベクトル積。
- `GeGLU(x)`：最終軸を2分割し `GELU(前半, false) * 後半`。
- `SwiGLUProjection(x, w1, w2, w3)`：`SiLU(x*w1^T) * (x*w3^T)` に `w2^T` を掛ける（重みは `[out,in]`）。
- `RMSNorm(x, weight, eps)` / `RMSNormLast(x, weight, eps)`：最終軸をRMS正規化し、チャネル重みを掛ける（`RMSNorm` は `weight == nil` にも対応）。

### Conv2d / Pooling / BatchNorm

- Conv2d：NCHW入力、重み `[out,in/groups,kH,kW]`、任意bias `[out]` のcross-correlation。`Stride` / `Dilation` の全0は `[1,1]`、`Groups` の0は `1`、`Padding` は各軸非負の対称パディング。出力長は `floor((in + 2*pad - dil*(k-1) - 1)/stride) + 1`。
- MaxPool2d / AvgPool2d / AdaptiveAvgPool2d：NCHW入力。`Stride` の全0は `KernelSize`、`Dilation` の全0は `[1,1]`、`Padding <= kernel/2`。
  - `MaxPool2d`：パディングは `-Inf` 扱い。同値はrow-major先頭、NaNは末尾を選択。
  - `AvgPool2d`：既定でパディングを除数に含む（`ExcludePad: true` で有効要素のみ、`DivisorOverride > 0` で除数上書き、`CeilMode` の超過位置は常に除外）。
  - `AdaptiveAvgPool2d`：各binは `[floor(pos*in/out), ceil((pos+1)*in/out))`。
- BatchNorm：rank 2〜6（既定チャネル軸1、`ChannelsLast: true` で最終軸）。`Eps` の0は `1e-5`、`Momentum` は `[0,1]`。
  - 学習時はチャネルあたり2サンプル以上が必要（出力は偏り分散、running更新は不偏分散）。`weight` / `bias` は各々任意、`runningMean` / `runningVar` は両方nilまたは連続・勾配不要の `[channels]`（評価時は必須、入力・stateとalias不可）。
  - `BatchNormLayerOptions` の既定はaffine有効・running有効・`Eps=1e-5`・`Momentum=0.1`（`Momentum` はポインタ型でnilが `0.1`、`&0` が凍結）。`CumulativeMomentum` は `1/num_batches_tracked` を使用。`num_batches_tracked` はFP32保持のため整数精度は `2^24` まで。
  - `Train` / `Module.Train` は統計更新とDropoutを制御し、`NoGrad` は勾配記録のみを制御する。

### 損失関数

- `MSELoss`、`L1Loss`、`SmoothL1Loss`（`|d|<1` で `0.5*d^2`、以外で `|d|-0.5`）、`HuberLoss`（`delta > 0`、`|d|<delta` で `0.5*d^2`、以外で `delta*(|d|-0.5*delta)`）、`BCEWithLogitsLoss`（`max(x,0)-x*y+log(1+exp(-|x|))`、targetは `[0,1]`、`LossOptions.PosWeight` による正例重み付け対応）は既定でスカラーを返す。
- `LossOptions.Reduction` は `ReductionMean`（既定）、`ReductionSum`、`ReductionNone`（入力と同形状の要素ごとの損失）から選ぶ。`Weight` は要素ごとの損失にブロードキャストして掛ける。重み付きの MSE・L1・Smooth L1・Huber の平均は、ブロードキャスト後の重みの合計で割る。重みなしの平均と BCE の平均は要素数で割る。
- `NLLLoss(logProbs, targets, ignoreIndex)` は2次元 `[N, C]` の対数確率を受け取り、`ignoreIndex` 以外の平均負の対数尤度を返す（全件無視時は0）。`NLLLossWithOptions` は任意の前置次元 `[..., C]`・クラス重み `Weight`・`Reduction`・`IgnoreIndex` に対応する。`KLDivLossWithOptions` は `LogTarget` と `Reduction` を指定できる。

## Optimizer・勾配蓄積・学習再開

- `Optimizer` は `Step` / `ZeroGrad` / `LearningRate` / `SetLearningRate` / `Close` を定義する。`CheckpointOptimizer` は `adam` / `adamw` / `sgd` / `rmsprop` タグ付きスナップショットを提供する。
- Adam：`NewAdam` はCPU / CUDA両対応で、coupled L2 weight decay と `AMSGrad` オプション、`Beta1` / `Beta2` / `Eps` を指定できる。
- AdamW：decoupled weight decay、FP32モーメント、単一ステップカウンタ。`NewAdamWWithOptions` では `Beta1`・`Beta2`・`Eps`・`WeightDecay` をまとめて指定できる。
- SGD：coupled weight decay、`Momentum`、`Dampening`、`Nesterov`（`Momentum > 0 && Dampening == 0` 必須）、`Maximize`（生勾配のみ反転）。初回momentumはdampeningなし。勾配nilのパラメータは更新スキップ、0勾配は更新対象。
- RMSprop：`NewRMSprop` はCPU / CUDA両対応で、`Alpha`（既定 `0.99`）・`Eps`（既定 `1e-8`）・`WeightDecay`・`Momentum`・`Centered`・`Maximize` を指定できる。勾配nilのパラメータは更新をスキップする。
- パラメータグループ：`NewSGDGroups` / `NewAdamWGroups` は全パラメータを重複なく1回ずつ含む `ParameterGroupSpec{Name, Params, LRScale, WeightDecay}` を受け取る（`LRScale == 0` は基準学習率1倍、`NewSGDGroups` では `options.WeightDecay == 0` 必須）。
- CUDAグラフ連携：`PrepareGraph` / `GraphStepCount` / `SyncGraphStepCount` を使用する。`ZeroGrad` はCUDAグラフ用勾配バッファを解放せず0埋めする。state保存前・eager復帰時はステップ数を同期し、構成変更時は古いグラフを破棄する。
- `GradAccumulator.Backward` は `1/groups` を初期勾配として逆伝播する。端数のグループにも同じ係数を使い、逆伝播後も損失の値は読み取れる。
- `ClipGradNorm` はCPUではクリップ前ノルム、CUDAではホスト同期を避けるため `NaN` を返す（CUDA上のノルム取得は `GradientNormToHost`）。
- `EMA`（`NewEMA` / `Update` / `Apply` / `State` / `LoadState`）：モデル重みの指数移動平均を管理し、評価時の一時適用・復元を提供する。
- `LRScheduler`：`OneCycleLR`（`NewOneCycleLR`）・`CosineAnnealingLR`（線形warmup対応）・`CosineAnnealingWarmRestarts`・`StepLR`・`MultiStepLR`・`ExponentialLR`・`LinearLR`・`SequentialLR` に加え、評価指標に応じて学習率を下げる `ReduceLROnPlateau` を提供する。
- `TrainingLoop` はグループの先頭で `ZeroGrad` を呼ぶ。グループが完了すると `Optimizer.Step` を1回呼び、`Schedule` が設定されていれば `Schedule.Step` も1回呼ぶ。新しいエポックにバッチがなければエラーを返す。
- バッチ取得や `Step` がキャンセルされたときは、未完了の勾配を破棄する。`Step` のキャンセル時にチェックポイントを保存するには `Sampler` が必要。未完了のグループをやり直す場合、`TrainingLoop` は `Save` にグループ先頭のサンプラー状態を渡す。`Save` はその状態をチェックポイントに記録する。running統計と外部乱数状態は呼び出し側が管理する。
- `LoadSafeTensorsWithOptions(path, LoadSafeTensorsOptions{Strict: false})` は一致するキーの形状を検証して読み込み、不足キー（`MissingKeys`）と余剰キー（`UnexpectedKeys`）を返す。`SaveSafeTensorsDType` は `F32` / `F16` / `BF16` での書き出しに対応し、`OpenShardedSafeTensors` / `LoadShardedSafeTensors` は `model.safetensors.index.json` 形式の複数シャードを読み込む。
- `SaveTrainingCheckpoint` / `SaveTrainingCheckpointWithExtras` はモデル、オプティマイザー、OneCycle、任意の `EMA` / `LRScheduler` 状態・メタデータを `gograd-training-1` 形式のsafetensorsに書き、一時ファイルで保存先を置き換える（SafeTensors読み込みは `F32` / `F16` / `BF16` に対応）。`LoadTrainingCheckpoint` / `LoadTrainingCheckpointWithExtras` は復元前に状態を検証し、`optimizer_kind` がなければ AdamW として扱う。学習・評価モード、dropoutのシード、データの同一性は呼び出し側が管理する。

## ホストデータ処理・評価指標・ユーティリティ

- `data`
  - `IndexSampler` はseed付きPCGでshuffleし、`Peek` / `Advance` / `State` / `LoadState` を提供する。
  - `Loader` は `Dataset.Get`・collate・キャンセル確認がすべて成功した後にのみカーソルを進める（失敗時は再試行可能、callbackのEOFは `UnexpectedEOF`）。`Workers > 0` で `Dataset.Get` のみを並列化し、`Prefetch` 上限内でsampler順へ整列して返す（collateは `Next` 呼び出しスレッドで直列実行）。`State` は先読み分を破棄して配達済み位置のみ保存し、`Workers` / `Prefetch` を変更して再開可能。
  - `PadSequences` は末尾次元一致の系列を最大長または指定 `Length`（切り詰めは `Truncate: true`）まで埋め、`Lengths` と `[batch,time]` のbool `Mask` を返す。
  - `TransformDataset` の組み込み変換（`RandomHorizontalFlipFloat32` / `RandomVerticalFlipFloat32` / `AddGaussianNoiseFloat32`）は `(seed, index)` のみから乱数を生成するためworker数・読み込み順に依存しない。
  - `ParseNumericCSV`（有限値検証・行番号付きエラー）、`FitStandardizer`（float64累積、定数特徴量のscale=1）、`OpenIDX`（raw / gzip自動判別、uint8保持、`[0,1]` float32出力）、`ReadWAV` / `WriteWAV`（非圧縮PCM 8/16/24/32-bit、IEEE float 32/64-bit、`WAVE_FORMAT_EXTENSIBLE`）。
- `metrics`：ゼロ値から利用可能（並行書き込み不可）。`Mean`、`Accuracy`（同点は小クラス優先、`ignoreIndex` 除外）、`TopKAccuracy`（境界同点は正解）、`Regression`（MSE / RMSE / MAE / R2、float64累積）、`ConfusionMatrix`（初回更新でクラス数固定、`MacroF1` はsupport > 0クラス平均）。非有限値・形状不一致は状態を変更せずエラー。
- `torchpth`：`torchpth.Read` はFloat / Half / BFloat16をfloat32へ変換して読み込む（他dtypeはエラー）。
