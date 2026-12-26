//go:build !amd64 && !arm64

package tensor

var useAVX2FMA = false

func kernel4x8AVX(c, a, b *float32, stride, k int, add bool)  { panic("tensor: AVX2 unavailable") }
func kernel6x16AVX(c, a, b *float32, stride, k int, add bool) { panic("tensor: AVX2 unavailable") }
func kernelSkinnyNTAVX(c, a, b *float32, n, ncols, k, m int, add bool) {
	panic("tensor: AVX2 unavailable")
}
func kernelSkinnyNNAVX(c, a, b *float32, n, ncols, k, astride, m int, add bool) {
	panic("tensor: AVX2 unavailable")
}
func packTransB16AVX(dst, src *float32, k int) { panic("tensor: AVX2 unavailable") }
