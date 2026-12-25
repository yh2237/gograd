package tensor

// The assembly microkernel is selected only when both the CPU and OS support
// AVX state, and the CPU exposes AVX2 and FMA. All other CPUs use kernel4x4.
func hasAVX2FMA() bool
func kernel4x8AVX(c, a, b *float32, stride, k int, add bool)
func kernel6x16AVX(c, a, b *float32, stride, k int, add bool)
func kernelSkinnyNTAVX(c, a, b *float32, n, ncols, k, m int, add bool)
func kernelSkinnyNNAVX(c, a, b *float32, n, ncols, k, astride, m int, add bool)
func packTransB16AVX(dst, src *float32, k int)

var useAVX2FMA = hasAVX2FMA()
