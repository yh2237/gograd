# Linux版GPUローダー（amd64）

## 共通動的ローダー（`internal/linuxdl`）

- `vulkan` と `cuda` は共通パッケージ `internal/linuxdl`（最大24引数の `linux/amd64` SysV ABIトランポリンと `dlopen` / `dlsym` ラッパー）を共有する。
- `CGO_ENABLED=0`・外部依存ゼロでビルドでき、`vulkan` と `cuda` を同一バイナリにリンクしてもランタイムフックが重複しない。ただし実行時に `libc` / `libdl` / `libpthread` が必要であり完全静的リンクにはならない（glibc検証済み、musl未検証）。

## Vulkan

- 対象は `linux/amd64` のFP32推論専用実装（Vulkan 1.1以上の計算GPUが必要、`llvmpipe` / `lavapipe` 等のCPU実装は自動除外）。`linux/arm64` やAndroidはスタブ（`Available() == false`）。
- 演算・メモリ管理・同期・埋め込みSPIR-VシェーダはWindows版と共通。
- 初回利用時に `dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL)` と `vkGetInstanceProcAddr` で解決する（`./libvulkan.so` やバージョンなし `.so` への独自フォールバックは行わない）。

## CUDA

- 対象は `linux/amd64` の学習・推論実装（`linux/arm64` やAndroidはスタブ）。メモリプール・stream・event・CUDAグラフ・NVRTCカーネル・cuBLAS処理はWindows版と共通。
- 初回利用時に `libcudart.so.{13,12,11.0}` / `libcudart.so`、`libcublas.so.{13,12,11}` / `libcublas.so`、`libnvrtc.so.{13,12,11.2}` / `libnvrtc.so`、`libcuda.so.1` / `libcuda.so` を順に探索して解決する。

## 利用不可時の挙動と検証範囲

- ローダー・ドライバ・要件を満たすGPUがない場合、`Available() == false`（Vulkanの `Err()` は `gpu.ErrUnavailable`）を返す。
- GPU非搭載環境では実機テストを自動スキップする。Vulkanでスキップを禁止する場合は `GOGRAD_REQUIRE_VULKAN=1` を指定する。
- WSL2 Debian（glibc）でローダー・24引数SysV ABI・エラー処理・`vulkan` と `cuda` の同時リンク・`llvmpipe` 自動除外を確認済み。Linux実GPU上での計算・精度・性能は未検証。
