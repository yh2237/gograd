package tensor

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"strings"
	"testing"
)

func TestSGEMMWorkerScheduling(t *testing.T) {
	avx, wide := useAVX2FMA, use4x16
	defer func() { useAVX2FMA, use4x16 = avx, wide }()
	backends := []struct {
		name      string
		avx, wide bool
	}{{name: "go"}}
	if avx {
		// The AVX kernels only exist when the CPU and the OS support them.
		backends = append(backends, struct {
			name      string
			avx, wide bool
		}{name: "avx4x8", avx: true}, struct {
			name      string
			avx, wide bool
		}{name: "avx4x16", avx: true, wide: true})
	}
	for _, backend := range backends {
		t.Run(backend.name, func(t *testing.T) {
			useAVX2FMA, use4x16 = backend.avx, backend.wide
			for _, shape := range [][3]int{{1, 1, 1}, {7, 5, 3}, {129, 17, 319}} {
				m, n, k := shape[0], shape[1], shape[2]
				a, b := make([]float32, m*k), make([]float32, k*n)
				for i := range a {
					a[i] = float32(i%17-8) * .01
				}
				for i := range b {
					b[i] = float32(i%13-6) * .02
				}
				at, bt := make([]float32, len(a)), make([]float32, len(b))
				for i := 0; i < m; i++ {
					for d := 0; d < k; d++ {
						at[d*m+i] = a[i*k+d]
					}
				}
				for d := 0; d < k; d++ {
					for j := 0; j < n; j++ {
						bt[j*k+d] = b[d*n+j]
					}
				}
				want, got := make([]float32, m*n), make([]float32, m*n)
				naive(want, a, b, m, n, k)
				check := func() {
					t.Helper()
					for i, v := range got {
						if math.IsNaN(float64(v)) || math.Abs(float64(v-want[i])) > 1e-4 {
							t.Fatalf("shape %v entry %d: %g != %g", shape, i, v, want[i])
						}
					}
				}
				// A worker count of one runs the serial path, a larger one
				// fills every tile.
				for _, workers := range []int{1, 6} {
					for _, tc := range []struct {
						a, b   []float32
						ta, tb bool
					}{{a, b, false, false}, {at, b, true, false}, {a, bt, false, true}, {at, bt, true, true}} {
						SGEMMOpWorkers(got, tc.a, tc.b, m, n, k, tc.ta, tc.tb, workers)
						check()
					}
					for _, transposed := range []bool{false, true} {
						source := b
						if transposed {
							source = bt
						}
						SGEMMPacked(got, a, PackB(source, n, k, transposed), m, workers)
						check()
					}
				}
			}
		})
	}
}

func naive(c, a, b []float32, m, n, k int) {
	clear(c)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			for d := 0; d < k; d++ {
				c[i*n+j] += a[i*k+d] * b[d*n+j]
			}
		}
	}
}
func TestSGEMMEdges(t *testing.T) {
	for _, shape := range [][3]int{{0, 7, 3}, {7, 0, 3}, {7, 9, 0}, {1, 1, 1}, {5, 7, 3}, {33, 11, 257}, {67, 17, 319}} {
		m, n, k := shape[0], shape[1], shape[2]
		a, bb, got, want := make([]float32, m*k), make([]float32, k*n), make([]float32, m*n), make([]float32, m*n)
		for i := range a {
			a[i] = float32(i%17-8) * .01
		}
		for i := range bb {
			bb[i] = float32(i%13-6) * .02
		}
		for i := range got {
			got[i] = 1
		}
		naive(want, a, bb, m, n, k)
		SGEMM(got, a, bb, m, n, k)
		for i := range got {
			d := got[i] - want[i]
			if d < -.0001 || d > .0001 {
				t.Fatalf("shape %v entry %d: %g != %g", shape, i, got[i], want[i])
			}
		}
	}
}

func TestSGEMMSmallAliasedOutput(t *testing.T) {
	a := [4]float32{1, 2, 3, 4}
	b := [4]float32{2, 1, 4, 3}
	want := [4]float32{10, 7, 22, 15}
	for _, aliasA := range []bool{true, false} {
		left, right := a, b
		out := right[:]
		if aliasA {
			out = left[:]
		}
		SGEMM(out, left[:], right[:], 2, 2, 2)
		if [4]float32(out) != want {
			t.Fatalf("alias A %t: got %v, want %v", aliasA, out, want)
		}
	}
}

func BenchmarkSGEMM(b *testing.B) {
	m, n, k := 3200, 128, 640
	a := make([]float32, m*k)
	bb := make([]float32, k*n)
	c := make([]float32, m*n)
	for i := range a {
		a[i] = float32(i%17) * .01
	}
	for i := range bb {
		bb[i] = float32(i%13) * .01
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		SGEMM(c, a, bb, m, n, k)
	}
}
func BenchmarkNaiveSGEMM(b *testing.B) {
	m, n, k := 3200, 128, 640
	a := make([]float32, m*k)
	bb := make([]float32, k*n)
	c := make([]float32, m*n)
	for i := range a {
		a[i] = float32(i%17) * .01
	}
	for i := range bb {
		bb[i] = float32(i%13) * .01
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		naive(c, a, bb, m, n, k)
	}
}

// Shapes from cmd/nn-conv-train at batch=32, time=100. The linear weight
// gradients currently use a direct accumulation loop rather than SGEMM.
func BenchmarkSGEMMTrainingShapes(b *testing.B) {
	shapes := []struct {
		name    string
		m, n, k int
	}{
		{"h128k5/conv_forward", 3200, 128, 640},
		{"h128k5/conv_grad_input", 3200, 640, 128},
		{"h128k5/conv_grad_weight", 640, 128, 3200},
		{"h128k5/input_forward", 3200, 128, 74},
		{"h128k5/input_grad_input", 3200, 74, 128},
		{"h128k5/output_forward", 3200, 72, 128},
		{"h128k5/output_grad_input", 3200, 128, 72},
		{"h64k3/conv_forward", 3200, 64, 192},
		{"h64k3/conv_grad_input", 3200, 192, 64},
		{"h64k3/conv_grad_weight", 192, 64, 3200},
		{"h64k3/input_forward", 3200, 64, 74},
		{"h64k3/input_grad_input", 3200, 74, 64},
		{"h64k3/output_forward", 3200, 72, 64},
		{"h64k3/output_grad_input", 3200, 64, 72},
	}
	for _, shape := range shapes {
		transA := strings.HasSuffix(shape.name, "conv_grad_weight")
		transB := strings.HasSuffix(shape.name, "forward")
		mode := "NN"
		if transA {
			mode = "TN"
		} else if transB {
			mode = "NT"
		}
		b.Run(fmt.Sprintf("%s/%s/M%d_N%d_K%d", shape.name, mode, shape.m, shape.n, shape.k), func(b *testing.B) {
			a := make([]float32, shape.m*shape.k)
			bb := make([]float32, shape.k*shape.n)
			c := make([]float32, shape.m*shape.n)
			for i := range a {
				a[i] = float32(i%17-8) * .01
			}
			for i := range bb {
				bb[i] = float32(i%13-6) * .02
			}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				SGEMMOp(c, a, bb, shape.m, shape.n, shape.k, transA, transB)
			}
			b.ReportMetric(2*float64(shape.m)*float64(shape.n)*float64(shape.k)/b.Elapsed().Seconds()/1e9*float64(b.N), "GFLOP/s")
		})
	}
}

// BenchmarkSGEMMTransformerShapes covers the GEMMs of a batch-8, sequence-64,
// model-256, FFN-1024 encoder layer.
func BenchmarkSGEMMTransformerShapes(b *testing.B) {
	shapes := []struct {
		name    string
		m, n, k int
	}{
		{"qkv_forward", 512, 768, 256},
		{"qkv_grad_weight", 256, 768, 512},
		{"out_proj_forward", 512, 256, 256},
		{"ffn1_forward", 512, 1024, 256},
		{"ffn2_forward", 512, 256, 1024},
		{"attention_qk", 64, 64, 64},
	}
	for _, shape := range shapes {
		transA := strings.HasSuffix(shape.name, "grad_weight")
		transB := strings.HasSuffix(shape.name, "forward")
		mode := "NN"
		if transA {
			mode = "TN"
		} else if transB {
			mode = "NT"
		}
		b.Run(fmt.Sprintf("%s/%s/M%d_N%d_K%d", shape.name, mode, shape.m, shape.n, shape.k), func(b *testing.B) {
			a := make([]float32, shape.m*shape.k)
			bb := make([]float32, shape.k*shape.n)
			c := make([]float32, shape.m*shape.n)
			for i := range a {
				a[i] = float32(i%17-8) * .01
			}
			for i := range bb {
				bb[i] = float32(i%13-6) * .02
			}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				SGEMMOp(c, a, bb, shape.m, shape.n, shape.k, transA, transB)
			}
			b.ReportMetric(2*float64(shape.m)*float64(shape.n)*float64(shape.k)/b.Elapsed().Seconds()/1e9*float64(b.N), "GFLOP/s")
		})
	}
}

// A randomized comparison against the naive triple loop exercises the tiling,
// packing and microkernel paths together, including both transpose flags.
func TestSGEMMRandomized(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	for trial := 0; trial < 80; trial++ {
		m, n, k := rng.Intn(70)+1, rng.Intn(70)+1, rng.Intn(300)+1
		transA, transB := rng.Intn(2) == 0, rng.Intn(2) == 0
		aSize, bSize := m*k, k*n
		if transA {
			aSize = k * m
		}
		if transB {
			bSize = n * k
		}
		a, bb := make([]float32, aSize), make([]float32, bSize)
		for i := range a {
			a[i] = float32(rng.Intn(2001)-1000) / 1000
		}
		for i := range bb {
			bb[i] = float32(rng.Intn(2001)-1000) / 1000
		}
		got := make([]float32, m*n)
		SGEMMOp(got, a, bb, m, n, k, transA, transB)
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				var sum float64
				for d := 0; d < k; d++ {
					av, bv := a[i*k+d], bb[d*n+j]
					if transA {
						av = a[d*m+i]
					}
					if transB {
						bv = bb[j*k+d]
					}
					sum += float64(av) * float64(bv)
				}
				want := float32(sum)
				diff := got[i*n+j] - want
				limit := float32(1e-4) * (1 + float32(math.Abs(float64(want))))
				if diff < -limit || diff > limit {
					t.Fatalf("trial %d m=%d n=%d k=%d transA=%v transB=%v entry %d: %g != %g",
						trial, m, n, k, transA, transB, i*n+j, got[i*n+j], want)
				}
			}
		}
	}
}

func TestSGEMMPoolBuckets(t *testing.T) {
	for _, n := range []int{0, 1, 64, 65, 80, 128, 129, 4096, maxSGEMMPoolSize} {
		buf := sgemmBuffer(n)
		if len(buf) != n {
			t.Fatalf("sgemmBuffer(%d): len=%d", n, len(buf))
		}
		if n > 0 {
			idx, size := sgemmPoolBucket(n)
			if idx < 0 || idx >= len(sgemmPools) || size < n || cap(buf) != size {
				t.Fatalf("bucket(%d) = (%d, %d), cap=%d", n, idx, size, cap(buf))
			}
		}
		releaseSGEMMBuffer(buf)
	}
	releaseSGEMMBuffer(make([]float32, 37))
}

func TestSGEMMSkinny(t *testing.T) {
	avx := useAVX2FMA
	defer func() { useAVX2FMA = avx }()
	backends := []struct {
		name string
		avx  bool
	}{{name: "go"}}
	if avx {
		backends = append(backends, struct {
			name string
			avx  bool
		}{name: "avx", avx: true})
	}
	shapes := [][3]int{
		{1, 1, 1}, {1, 7, 5}, {1, 63, 17}, {1, 65, 33}, {1, 129, 257},
		{2, 17, 31}, {2, 64, 9}, {3, 7, 257}, {3, 15, 33}, {3, 65, 65},
		{4, 1, 1}, {4, 8, 8}, {4, 9, 17}, {4, 17, 33}, {4, 64, 65},
		{4, 65, 257}, {4, 127, 63},
	}
	for _, backend := range backends {
		t.Run(backend.name, func(t *testing.T) {
			useAVX2FMA = backend.avx
			for _, shape := range shapes {
				m, n, k := shape[0], shape[1], shape[2]
				a := make([]float32, m*k)
				bn := make([]float32, k*n)
				bt := make([]float32, n*k)
				for i := range a {
					a[i] = float32(i%17-8) * .01
				}
				for i := range bn {
					bn[i] = float32(i%13-6) * .02
				}
				for d := 0; d < k; d++ {
					for j := 0; j < n; j++ {
						bt[j*k+d] = bn[d*n+j]
					}
				}
				want := make([]float32, m*n)
				naive(want, a, bn, m, n, k)
				for _, transB := range []bool{false, true} {
					bb := bn
					if transB {
						bb = bt
					}
					for _, add := range []bool{false, true} {
						got := make([]float32, m*n)
						for i := range got {
							got[i] = float32(i%11-5) * .1
						}
						initial := append([]float32(nil), got...)
						sgemmOpWorkers(got, a, bb, m, n, k, false, transB, add, 1, nil)
						for i, v := range got {
							expected := want[i]
							if add {
								expected += initial[i]
							}
							limit := float32(1e-4) * (1 + float32(math.Abs(float64(expected))))
							if math.IsNaN(float64(v)) || math.Abs(float64(v-expected)) > float64(limit) {
								t.Fatalf("shape %v transB=%v add=%v entry %d: %g != %g",
									shape, transB, add, i, v, expected)
							}
						}
					}
				}
			}
		})
	}
}

func TestSGEMMPackedWorkers(t *testing.T) {
	avx, wide := useAVX2FMA, use4x16
	defer func() { useAVX2FMA, use4x16 = avx, wide }()
	backends := []struct {
		name      string
		avx, wide bool
	}{{name: "go"}}
	if avx {
		backends = append(backends,
			struct {
				name      string
				avx, wide bool
			}{name: "avx4x8", avx: true},
			struct {
				name      string
				avx, wide bool
			}{name: "avx4x16", avx: true, wide: true},
		)
	}
	shapes := [][3]int{{1, 1, 1}, {4, 7, 5}, {7, 17, 33}, {33, 65, 129}, {5, 129, 17}, {17, 5, 3}}
	for _, backend := range backends {
		t.Run(backend.name, func(t *testing.T) {
			useAVX2FMA, use4x16 = backend.avx, backend.wide
			for _, shape := range shapes {
				m, n, k := shape[0], shape[1], shape[2]
				a := make([]float32, m*k)
				at := make([]float32, m*k)
				b := make([]float32, k*n)
				bt := make([]float32, k*n)
				for i := range a {
					a[i] = float32(i%17-8) * .01
				}
				for i := range b {
					b[i] = float32(i%13-6) * .02
				}
				for i := 0; i < m; i++ {
					for d := 0; d < k; d++ {
						at[d*m+i] = a[i*k+d]
					}
				}
				for d := 0; d < k; d++ {
					for j := 0; j < n; j++ {
						bt[j*k+d] = b[d*n+j]
					}
				}
				for _, transA := range []bool{false, true} {
					left := a
					if transA {
						left = at
					}
					for _, transB := range []bool{false, true} {
						source := b
						if transB {
							source = bt
						}
						packed := PackB(source, n, k, transB)
						want := make([]float32, m*n)
						SGEMMOpWorkers(want, left, source, m, n, k, transA, transB, 1)
						for _, add := range []bool{false, true} {
							for _, workers := range []int{1, 4} {
								got := make([]float32, m*n)
								for i := range got {
									got[i] = float32(i%7-3) * .05
								}
								initial := append([]float32(nil), got...)
								SGEMMPackedWorkers(transA, m, n, k, left, *packed, got, add, workers)
								for i, v := range got {
									expected := want[i]
									if add {
										expected += initial[i]
									}
									limit := float32(1e-4) * (1 + float32(math.Abs(float64(expected))))
									if math.IsNaN(float64(v)) || math.Abs(float64(v-expected)) > float64(limit) {
										t.Fatalf("shape %v transA=%v transB=%v add=%v workers=%d entry %d: %g != %g",
											shape, transA, transB, add, workers, i, v, expected)
									}
								}
							}
						}
					}
				}
			}
		})
	}
}

func TestSGEMMPackedValidation(t *testing.T) {
	expectPanic := func(name string, f func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Fatalf("%s: expected panic", name)
			}
		}()
		f()
	}
	expectPanic("nil packed", func() {
		SGEMMPacked(make([]float32, 4), make([]float32, 4), nil, 2, 1)
	})
	expectPanic("negative dims", func() {
		PackB(nil, -1, 2, false)
	})
	b := make([]float32, 12)
	packed := PackB(b, 3, 4, false)
	expectPanic("mismatched n", func() {
		SGEMMPackedWorkers(false, 2, 4, 4, make([]float32, 8), *packed, make([]float32, 8), false, 1)
	})
	expectPanic("mismatched k", func() {
		SGEMMPackedWorkers(false, 2, 3, 5, make([]float32, 10), *packed, make([]float32, 6), false, 1)
	})
	expectPanic("mismatched a", func() {
		SGEMMPackedWorkers(false, 2, 3, 4, make([]float32, 7), *packed, make([]float32, 6), false, 1)
	})
	expectPanic("mismatched c", func() {
		SGEMMPackedWorkers(false, 2, 3, 4, make([]float32, 8), *packed, make([]float32, 5), false, 1)
	})
	avx, wide := useAVX2FMA, use4x16
	defer func() { useAVX2FMA, use4x16 = avx, wide }()
	if avx {
		useAVX2FMA, use4x16 = true, true
		widePacked := PackB(b, 3, 4, false)
		useAVX2FMA, use4x16 = true, false
		expectPanic("stale nr", func() {
			SGEMMPackedWorkers(false, 2, 3, 4, make([]float32, 8), *widePacked, make([]float32, 6), false, 1)
		})
	}
}

func BenchmarkSGEMMSkinny(b *testing.B) {
	const n, k = 1023, 1025
	for _, m := range []int{1, 2, 3, 4} {
		for _, transB := range []bool{false, true} {
			for _, add := range []bool{false, true} {
				mode := "NN"
				if transB {
					mode = "NT"
				}
				addName := "set"
				if add {
					addName = "add"
				}
				b.Run(fmt.Sprintf("m%d/%s/%s", m, mode, addName), func(b *testing.B) {
					a := make([]float32, m*k)
					bb := make([]float32, k*n)
					c := make([]float32, m*n)
					for i := range a {
						a[i] = float32(i%17-8) * .01
					}
					for i := range bb {
						bb[i] = float32(i%13-6) * .02
					}
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						sgemmOpWorkers(c, a, bb, m, n, k, false, transB, add, 1, nil)
					}
					b.ReportMetric(2*float64(m)*float64(n)*float64(k)/b.Elapsed().Seconds()/1e9*float64(b.N), "GFLOP/s")
				})
			}
		}
	}
}

func TestSGEMMZeroKAdd(t *testing.T) {
	packed := PackB(nil, 4, 0, false)
	c := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	SGEMMPackedWorkers(false, 2, 4, 0, nil, *packed, c, true, 1)
	for i, v := range c {
		if v != float32(i+1) {
			t.Fatalf("k=0 add: entry %d = %g", i, v)
		}
	}
	SGEMMPackedWorkers(false, 2, 4, 0, nil, *packed, c, false, 1)
	for i, v := range c {
		if v != 0 {
			t.Fatalf("k=0 set: entry %d = %g", i, v)
		}
	}
}

func checkSGEMMShape(t *testing.T, m, n, k int, transA, transB, add bool, workers int) {
	t.Helper()
	a := make([]float32, m*k)
	bn := make([]float32, k*n)
	for i := range a {
		a[i] = float32(i%17-8) * .01
	}
	for i := range bn {
		bn[i] = float32(i%13-6) * .02
	}
	left, right := a, bn
	if transA {
		left = make([]float32, k*m)
		for i := 0; i < m; i++ {
			for d := 0; d < k; d++ {
				left[d*m+i] = a[i*k+d]
			}
		}
	}
	if transB {
		right = make([]float32, n*k)
		for d := 0; d < k; d++ {
			for j := 0; j < n; j++ {
				right[j*k+d] = bn[d*n+j]
			}
		}
	}
	got := make([]float32, m*n)
	initial := make([]float32, m*n)
	if add {
		for i := range got {
			got[i] = float32(i%11-5) * .1
			initial[i] = got[i]
		}
	}
	sgemmOpWorkers(got, left, right, m, n, k, transA, transB, add, workers, nil)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var sum float32
			for d := 0; d < k; d++ {
				sum += a[i*k+d] * bn[d*n+j]
			}
			want := sum
			if add {
				want += initial[i*n+j]
			}
			v := got[i*n+j]
			limit := float32(1e-4) * (1 + float32(math.Abs(float64(want))))
			if math.IsNaN(float64(v)) || math.Abs(float64(v-want)) > float64(limit) {
				t.Fatalf("m=%d n=%d k=%d transA=%v transB=%v add=%v workers=%d entry %d: %g != %g",
					m, n, k, transA, transB, add, workers, i*n+j, v, want)
			}
		}
	}
}

func TestSGEMMOddEdges(t *testing.T) {
	avx, wide := useAVX2FMA, use4x16
	defer func() { useAVX2FMA, use4x16 = avx, wide }()
	backends := []struct {
		name      string
		avx, wide bool
	}{{name: "go"}}
	if avx {
		backends = append(backends,
			struct {
				name      string
				avx, wide bool
			}{name: "avx4x8", avx: true},
			struct {
				name      string
				avx, wide bool
			}{name: "avx4x16", avx: true, wide: true},
		)
	}
	for _, backend := range backends {
		t.Run(backend.name, func(t *testing.T) {
			useAVX2FMA, use4x16 = backend.avx, backend.wide
			run := func(m, n, k int) {
				for _, transA := range []bool{false, true} {
					for _, transB := range []bool{false, true} {
						for _, add := range []bool{false, true} {
							checkSGEMMShape(t, m, n, k, transA, transB, add, 1)
						}
					}
				}
			}
			for m := 1; m <= 37; m++ {
				run(m, (m*13)%65+1, (m*7)%35+1)
			}
			for n := 1; n <= 65; n++ {
				run((n*11)%37+1, n, (n*5)%35+1)
			}
			for k := 1; k <= 35; k++ {
				run((k*17)%37+1, (k*9)%65+1, k)
			}
		})
	}
}

func TestSGEMMParallelSmallM(t *testing.T) {
	avx, wide := useAVX2FMA, use4x16
	defer func() { useAVX2FMA, use4x16 = avx, wide }()
	backends := []struct {
		name      string
		avx, wide bool
	}{{name: "go"}}
	if avx {
		backends = append(backends,
			struct {
				name      string
				avx, wide bool
			}{name: "avx4x8", avx: true},
			struct {
				name      string
				avx, wide bool
			}{name: "avx4x16", avx: true, wide: true},
		)
	}
	shapes := [][3]int{
		{1, 257, 257}, {2, 257, 257}, {3, 257, 257}, {4, 257, 257},
		{5, 257, 129}, {8, 257, 65}, {16, 1024, 16},
		{19, 257, 65}, {37, 129, 65}, {64, 129, 33},
	}
	for _, backend := range backends {
		t.Run(backend.name, func(t *testing.T) {
			useAVX2FMA, use4x16 = backend.avx, backend.wide
			for _, shape := range shapes {
				m, n, k := shape[0], shape[1], shape[2]
				for _, transA := range []bool{false, true} {
					for _, transB := range []bool{false, true} {
						for _, add := range []bool{false, true} {
							checkSGEMMShape(t, m, n, k, transA, transB, add, 12)
						}
					}
				}
			}
		})
	}
}

func TestPackBTransB(t *testing.T) {
	avx, wide := useAVX2FMA, use4x16
	defer func() { useAVX2FMA, use4x16 = avx, wide }()
	backends := []struct {
		name      string
		avx, wide bool
	}{{name: "go"}}
	if avx {
		backends = append(backends,
			struct {
				name      string
				avx, wide bool
			}{name: "avx4x8", avx: true},
			struct {
				name      string
				avx, wide bool
			}{name: "avx4x16", avx: true, wide: true},
		)
	}
	ns := []int{1, 7, 8, 15, 16, 17, 23, 31, 32, 33, 47, 48, 49, 64, 65}
	for _, backend := range backends {
		t.Run(backend.name, func(t *testing.T) {
			useAVX2FMA, use4x16 = backend.avx, backend.wide
			_, nr := sgemmTile()
			for k := 1; k <= 35; k++ {
				for _, n := range ns {
					b := make([]float32, n*k)
					for i := range b {
						b[i] = float32(i%131-65) * .03125
					}
					for _, transB := range []bool{false, true} {
						packed := PackB(b, n, k, transB)
						groups := (n + nr - 1) / nr
						if packed.n != n || packed.k != k || packed.nr != nr || len(packed.data) != groups*k*nr {
							t.Fatalf("n=%d k=%d transB=%v: metadata mismatch", n, k, transB)
						}
						for group := 0; group < groups; group++ {
							column := group * nr
							width := min(n-column, nr)
							panel := packed.data[group*k*nr : (group+1)*k*nr]
							for depth := 0; depth < k; depth++ {
								for q := 0; q < width; q++ {
									var want float32
									if transB {
										want = b[(column+q)*k+depth]
									} else {
										want = b[depth*n+column+q]
									}
									if got := panel[depth*nr+q]; got != want {
										t.Fatalf("n=%d k=%d transB=%v group=%d depth=%d q=%d: %g != %g",
											n, k, transB, group, depth, q, got, want)
									}
								}
							}
						}
					}
				}
			}
		})
	}
}

func TestSGEMM4x16EnvFallback(t *testing.T) {
	if os.Getenv("GOGRAD_SGEMM_4X16_CHILD") == "1" {
		if use4x16 {
			t.Fatal("GOGRAD_SGEMM_4X16=0 did not disable the 4x16 path")
		}
		mr, nr := sgemmTile()
		if useAVX2FMA {
			if mr != 4 || nr != 8 {
				t.Fatalf("fallback tile = (%d,%d), want (4,8)", mr, nr)
			}
		} else if mr != 4 || nr != 4 {
			t.Fatalf("fallback tile = (%d,%d), want (4,4)", mr, nr)
		}
		checkSGEMMShape(t, 8, 33, 17, false, true, false, 4)
		checkSGEMMShape(t, 4, 31, 23, false, false, true, 4)
		return
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestSGEMM4x16EnvFallback$")
	cmd.Env = append(os.Environ(), "GOGRAD_SGEMM_4X16=0", "GOGRAD_SGEMM_4X16_CHILD=1")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("fallback child failed: %v\n%s", err, out)
	}
}

func BenchmarkSGEMMSmallM(b *testing.B) {
	shapes := []struct {
		name    string
		m, n, k int
	}{
		{"m8", 8, 1024, 1024},
		{"m16", 16, 1024, 1024},
	}
	for _, shape := range shapes {
		for _, transB := range []bool{false, true} {
			mode := "NN"
			if transB {
				mode = "NT"
			}
			b.Run(fmt.Sprintf("%s/%s/N%d_K%d", shape.name, mode, shape.n, shape.k), func(b *testing.B) {
				a := make([]float32, shape.m*shape.k)
				bb := make([]float32, shape.k*shape.n)
				c := make([]float32, shape.m*shape.n)
				for i := range a {
					a[i] = float32(i%17-8) * .01
				}
				for i := range bb {
					bb[i] = float32(i%13-6) * .02
				}
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					SGEMMOp(c, a, bb, shape.m, shape.n, shape.k, false, transB)
				}
				b.ReportMetric(2*float64(shape.m)*float64(shape.n)*float64(shape.k)/b.Elapsed().Seconds()/1e9*float64(b.N), "GFLOP/s")
			})
		}
	}
}

func BenchmarkSGEMMPackBTransB(b *testing.B) {
	shapes := []struct {
		name string
		n, k int
	}{
		{"N768_K256", 768, 256},
		{"N1024_K512", 1024, 512},
	}
	for _, shape := range shapes {
		b.Run(shape.name, func(b *testing.B) {
			bb := make([]float32, shape.n*shape.k)
			for i := range bb {
				bb[i] = float32(i%13-6) * .02
			}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_ = PackB(bb, shape.n, shape.k, true)
			}
		})
	}
}
