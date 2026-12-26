//go:build arm64

package tensor

import "unsafe"

func kernel4x8AVX(c, a, b *float32, stride, k int, add bool)
func kernelSkinnyNTAVX(c, a, b *float32, n, ncols, k, m int, add bool)
func kernelSkinnyNNAVX(c, a, b *float32, n, ncols, k, astride, m int, add bool)
func packTransB8NEON(dst, src *float32, k int)

var useAVX2FMA = true

func init() {
	use4x16 = false
	packTransB8 = packTransB8NEON
}

// 6x16 is never selected on arm64; this keeps tests that toggle use4x16 working.
func kernel6x16AVX(c, a, b *float32, stride, k int, add bool) {
	var acc [6][16]float32
	cs := unsafe.Slice(c, 6*stride)
	if add {
		for r := 0; r < 6; r++ {
			copy(acc[r][:], cs[r*stride:r*stride+16])
		}
	}
	ap := unsafe.Slice(a, 6*k)
	bp := unsafe.Slice(b, 16*k)
	for d := 0; d < k; d++ {
		av := ap[d*6 : d*6+6]
		bv := bp[d*16 : d*16+16]
		for r := 0; r < 6; r++ {
			for q := 0; q < 16; q++ {
				acc[r][q] += av[r] * bv[q]
			}
		}
	}
	for r := 0; r < 6; r++ {
		copy(cs[r*stride:r*stride+16], acc[r][:])
	}
}

func packTransB16AVX(dst, src *float32, k int) {
	dp := unsafe.Slice(dst, k*16)
	sp := unsafe.Slice(src, k*16)
	for q := 0; q < 16; q++ {
		row := sp[q*k : q*k+k]
		for d, v := range row {
			dp[d*16+q] = v
		}
	}
}
