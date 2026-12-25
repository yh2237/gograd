package autograd

import (
	"slices"
	"testing"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

func expectLinalgPanic(t *testing.T, fn func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic")
		}
	}()
	fn()
}

func TestTriuTrilForwardBackward(t *testing.T) {
	data := []float32{
		1, 2, 3, 4,
		5, 6, 7, 8,
		9, 10, 11, 12,
		13, 14, 15, 16,
		17, 18, 19, 20,
		21, 22, 23, 24,
	}
	shape := []int{2, 3, 4}
	weights := make([]float32, len(data))
	for i := range weights {
		weights[i] = float32(i + 1)
	}
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		for _, diagonal := range []int{-2, -1, 0, 1, 2} {
			for _, upper := range []bool{true, false} {
				x := conv2dTestTensor(t, data, shape, device, true)
				var y *Tensor
				if upper {
					y = Triu(x, diagonal)
				} else {
					y = Tril(x, diagonal)
				}
				if !slices.Equal(y.Shape, shape) {
					t.Fatalf("shape = %v, want %v", y.Shape, shape)
				}
				want := make([]float32, len(data))
				mask := make([]bool, len(data))
				for b := 0; b < 2; b++ {
					for r := 0; r < 3; r++ {
						for c := 0; c < 4; c++ {
							idx := (b*3+r)*4 + c
							keep := c-r <= diagonal
							if upper {
								keep = c-r >= diagonal
							}
							if keep {
								want[idx] = data[idx]
								mask[idx] = true
							}
						}
					}
				}
				conv2dClose(t, "triangular forward", conv2dHost(t, y, false), want, 0, 0)

				w := conv2dTestTensor(t, weights, shape, device, false)
				loss := SumAll(Mul(y, w))
				if err := loss.Backward(); err != nil {
					t.Fatal(err)
				}
				wantGrad := make([]float32, len(data))
				for i, keep := range mask {
					if keep {
						wantGrad[i] = weights[i]
					}
				}
				conv2dClose(t, "triangular backward", conv2dHost(t, x, true), wantGrad, 1e-6, 1e-6)
				loss.ReleaseGraph()
			}
		}
	})
}

func TestTriuTrilNonContiguousAndGradCheck(t *testing.T) {
	data := []float32{1, 2, 3, 4, 5, 6}
	x := Must(data, []int{2, 3}, true)
	defer x.Close()
	view := Transpose(x, 0, 1)
	y := Triu(view, 0)
	conv2dClose(t, "Triu non-contiguous", conv2dHost(t, y, false), []float32{1, 4, 0, 5, 0, 0}, 0, 0)
	w := Must([]float32{1, 2, 3, 4, 5, 6}, []int{3, 2}, false)
	defer w.Close()
	loss := SumAll(Mul(y, w))
	if err := loss.Backward(); err != nil {
		t.Fatal(err)
	}
	conv2dClose(t, "Triu non-contiguous backward", conv2dHost(t, x, true), []float32{1, 0, 0, 2, 4, 0}, 1e-6, 1e-6)
	loss.ReleaseGraph()

	for _, diagonal := range []int{-1, 0, 1} {
		if err := GradCheck(func(in ...*Tensor) *Tensor {
			return SumAll(Triu(in[0], diagonal))
		}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
			t.Fatalf("Triu diagonal=%d GradCheck: %v", diagonal, err)
		}
		if err := GradCheck(func(in ...*Tensor) *Tensor {
			return SumAll(Tril(in[0], diagonal))
		}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
			t.Fatalf("Tril diagonal=%d GradCheck: %v", diagonal, err)
		}
	}
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return SumAll(Triu(Transpose(in[0], 0, 1), 0))
	}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("Triu non-contiguous GradCheck: %v", err)
	}
}

func TestTriuTrilValidation(t *testing.T) {
	scalar := Must([]float32{1}, nil, true)
	defer scalar.Close()
	vector := Must([]float32{1, 2, 3}, []int{3}, true)
	defer vector.Close()
	for _, fn := range []func(){
		func() { Triu(scalar, 0) },
		func() { Tril(scalar, 0) },
		func() { Triu(vector, 0) },
		func() { Tril(vector, 0) },
	} {
		expectLinalgPanic(t, fn)
	}
}

func TestOneHot(t *testing.T) {
	indices := []int{0, 2, 1, 3, 0, 2}
	shape := []int{2, 3}
	numClasses := 4
	wantShape := []int{2, 3, 4}
	want := make([]float32, len(indices)*numClasses)
	for i, idx := range indices {
		want[i*numClasses+idx] = 1
	}
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		out, err := OneHot(indices, shape, numClasses, device)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(out.Close)
		if out.RequiresGrad {
			t.Fatal("OneHot result must not require grad")
		}
		if !slices.Equal(out.Shape, wantShape) {
			t.Fatalf("OneHot shape = %v, want %v", out.Shape, wantShape)
		}
		conv2dClose(t, "OneHot", conv2dHost(t, out, false), want, 0, 0)
	})

	scalarOut, err := OneHot([]int{1}, nil, 3, tensor.CPU)
	if err != nil {
		t.Fatal(err)
	}
	defer scalarOut.Close()
	if !slices.Equal(scalarOut.Shape, []int{3}) {
		t.Fatalf("OneHot scalar shape = %v, want [3]", scalarOut.Shape)
	}
	conv2dClose(t, "OneHot scalar", conv2dHost(t, scalarOut, false), []float32{0, 1, 0}, 0, 0)
}

func TestOneHotErrors(t *testing.T) {
	cases := []struct {
		name       string
		indices    []int
		shape      []int
		numClasses int
	}{
		{"zero classes", []int{0}, []int{1}, 0},
		{"negative classes", []int{0}, []int{1}, -1},
		{"length mismatch", []int{0, 1}, []int{2, 2}, 3},
		{"index too large", []int{3}, []int{1}, 3},
		{"negative index", []int{-1}, []int{1}, 3},
		{"negative shape", []int{}, []int{-1}, 3},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if out, err := OneHot(tc.indices, tc.shape, tc.numClasses, tensor.CPU); err == nil {
				out.Close()
				t.Fatal("expected error")
			}
		})
	}
}

func TestScatterForwardBackward(t *testing.T) {
	aData := []float32{1, 2, 3, 4, 5, 6}
	weights := []float32{1, 2, 3, 4, 5, 6}
	cases := []struct {
		name       string
		aShape     []int
		axis       int
		indexShape []int
		indices    []int
		srcData    []float32
		wantOut    []float32
		wantGA     []float32
		wantGSrc   []float32
	}{
		{
			name: "axis1 duplicates", aShape: []int{2, 3}, axis: 1,
			indexShape: []int{2, 2}, indices: []int{2, 0, 1, 1}, srcData: []float32{10, 20, 30, 40},
			wantOut: []float32{20, 2, 10, 4, 40, 6},
			wantGA:  []float32{0, 2, 0, 4, 0, 6}, wantGSrc: []float32{3, 1, 0, 5},
		},
		{
			name: "axis negative one", aShape: []int{2, 3}, axis: -1,
			indexShape: []int{2, 2}, indices: []int{2, 0, 1, 1}, srcData: []float32{10, 20, 30, 40},
			wantOut: []float32{20, 2, 10, 4, 40, 6},
			wantGA:  []float32{0, 2, 0, 4, 0, 6}, wantGSrc: []float32{3, 1, 0, 5},
		},
		{
			name: "axis0 subset", aShape: []int{2, 3}, axis: 0,
			indexShape: []int{1, 3}, indices: []int{1, 1, 0}, srcData: []float32{10, 20, 30},
			wantOut: []float32{1, 2, 30, 10, 20, 6},
			wantGA:  []float32{1, 2, 0, 0, 0, 6}, wantGSrc: []float32{4, 5, 3},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := Must(aData, tc.aShape, true)
			defer x.Close()
			src := Must(tc.srcData, tc.indexShape, true)
			defer src.Close()
			y := Scatter(x, tc.axis, tc.indices, tc.indexShape, src)
			conv2dClose(t, "Scatter forward", conv2dHost(t, y, false), tc.wantOut, 0, 0)

			w := Must(weights, tc.aShape, false)
			defer w.Close()
			loss := SumAll(Mul(y, w))
			if err := loss.Backward(); err != nil {
				t.Fatal(err)
			}
			conv2dClose(t, "Scatter grad input", conv2dHost(t, x, true), tc.wantGA, 1e-6, 1e-6)
			conv2dClose(t, "Scatter grad src", conv2dHost(t, src, true), tc.wantGSrc, 1e-6, 1e-6)
			loss.ReleaseGraph()
		})
	}
}

func TestScatterGradCheck(t *testing.T) {
	x := Must([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, true)
	defer x.Close()
	src := Must([]float32{10, 20, 30, 40}, []int{2, 2}, true)
	defer src.Close()
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return SumAll(Scatter(in[0], 1, []int{2, 0, 1, 1}, []int{2, 2}, in[1]))
	}, []*Tensor{x, src}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("Scatter GradCheck: %v", err)
	}
}

func TestScatterAddForwardBackward(t *testing.T) {
	aData := []float32{1, 2, 3, 4, 5, 6}
	weights := []float32{1, 2, 3, 4, 5, 6}
	cases := []struct {
		name       string
		aShape     []int
		axis       int
		indexShape []int
		indices    []int
		srcData    []float32
		wantOut    []float32
		wantGA     []float32
		wantGSrc   []float32
	}{
		{
			name: "axis1 duplicates", aShape: []int{2, 3}, axis: 1,
			indexShape: []int{2, 2}, indices: []int{2, 0, 1, 1}, srcData: []float32{10, 20, 30, 40},
			wantOut: []float32{21, 2, 13, 4, 75, 6},
			wantGA:  []float32{1, 2, 3, 4, 5, 6}, wantGSrc: []float32{3, 1, 5, 5},
		},
		{
			name: "axis0 subset", aShape: []int{2, 3}, axis: 0,
			indexShape: []int{1, 3}, indices: []int{1, 1, 0}, srcData: []float32{10, 20, 30},
			wantOut: []float32{1, 2, 33, 14, 25, 6},
			wantGA:  []float32{1, 2, 3, 4, 5, 6}, wantGSrc: []float32{4, 5, 3},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := Must(aData, tc.aShape, true)
			defer x.Close()
			src := Must(tc.srcData, tc.indexShape, true)
			defer src.Close()
			y := ScatterAddIndex(x, tc.axis, tc.indices, tc.indexShape, src)
			conv2dClose(t, "ScatterAdd forward", conv2dHost(t, y, false), tc.wantOut, 0, 0)

			w := Must(weights, tc.aShape, false)
			defer w.Close()
			loss := SumAll(Mul(y, w))
			if err := loss.Backward(); err != nil {
				t.Fatal(err)
			}
			conv2dClose(t, "ScatterAdd grad input", conv2dHost(t, x, true), tc.wantGA, 1e-6, 1e-6)
			conv2dClose(t, "ScatterAdd grad src", conv2dHost(t, src, true), tc.wantGSrc, 1e-6, 1e-6)
			loss.ReleaseGraph()
		})
	}
}

func TestScatterAddGradCheck(t *testing.T) {
	x := Must([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, true)
	defer x.Close()
	src := Must([]float32{10, 20, 30, 40}, []int{2, 2}, true)
	defer src.Close()
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return SumAll(ScatterAddIndex(in[0], 1, []int{2, 0, 1, 1}, []int{2, 2}, in[1]))
	}, []*Tensor{x, src}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("ScatterAdd GradCheck: %v", err)
	}
}

func TestScatterValidation(t *testing.T) {
	x := Must([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, true)
	defer x.Close()
	src := Must([]float32{10, 20, 30, 40}, []int{2, 2}, true)
	defer src.Close()
	badSrc := Must([]float32{10, 20}, []int{2, 1}, true)
	defer badSrc.Close()
	wideSrc := Must([]float32{10, 20, 30}, []int{3, 1}, true)
	defer wideSrc.Close()

	ops := []struct {
		name string
		fn   func(int, []int, []int, *Tensor) *Tensor
	}{
		{"Scatter", func(axis int, indices []int, indexShape []int, src *Tensor) *Tensor {
			return Scatter(x, axis, indices, indexShape, src)
		}},
		{"ScatterAddIndex", func(axis int, indices []int, indexShape []int, src *Tensor) *Tensor {
			return ScatterAddIndex(x, axis, indices, indexShape, src)
		}},
	}
	for _, op := range ops {
		t.Run(op.name, func(t *testing.T) {
			expectLinalgPanic(t, func() { op.fn(2, []int{0, 0, 0, 0}, []int{2, 2}, src) })
			expectLinalgPanic(t, func() { op.fn(-3, []int{0, 0, 0, 0}, []int{2, 2}, src) })
			expectLinalgPanic(t, func() { op.fn(1, []int{0, 0}, []int{2}, src) })
			expectLinalgPanic(t, func() { op.fn(1, []int{0, 0}, []int{2, 2}, badSrc) })
			expectLinalgPanic(t, func() { op.fn(1, []int{0, 0}, []int{2, 2}, src) })
			expectLinalgPanic(t, func() { op.fn(1, []int{0, 0, 0}, []int{3, 1}, wideSrc) })
			expectLinalgPanic(t, func() { op.fn(1, []int{2, -1, 0, 1}, []int{2, 2}, src) })
			expectLinalgPanic(t, func() { op.fn(1, []int{2, 3, 0, 1}, []int{2, 2}, src) })
		})
	}
}

func TestScatterCUDAUnsupported(t *testing.T) {
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	x, err := New([]float32{1, 2, 3, 4}, []int{2, 2}, tensor.CUDA, true)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	src, err := New([]float32{10, 20}, []int{2, 1}, tensor.CUDA, true)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	expectLinalgPanic(t, func() { Scatter(x, 1, []int{0, 1}, []int{2, 1}, src) })
	expectLinalgPanic(t, func() { ScatterAddIndex(x, 1, []int{0, 1}, []int{2, 1}, src) })
}

func TestArgSort(t *testing.T) {
	data := []float32{3, 1, 3, 2, 2, 0}
	shape := []int{2, 3}
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		x := conv2dTestTensor(t, data, shape, device, false)
		if got := ArgSort(x, 1, false); !slices.Equal(got, []int{1, 0, 2, 2, 0, 1}) {
			t.Fatalf("ArgSort axis=1 asc = %v", got)
		}
		if got := ArgSort(x, -1, false); !slices.Equal(got, []int{1, 0, 2, 2, 0, 1}) {
			t.Fatalf("ArgSort axis=-1 asc = %v", got)
		}
		if got := ArgSort(x, 1, true); !slices.Equal(got, []int{0, 2, 1, 0, 1, 2}) {
			t.Fatalf("ArgSort axis=1 desc = %v", got)
		}
		if got := ArgSort(x, 0, false); !slices.Equal(got, []int{1, 0, 1, 0, 1, 0}) {
			t.Fatalf("ArgSort axis=0 asc = %v", got)
		}
		if got := ArgSort(x, 0, true); !slices.Equal(got, []int{0, 1, 0, 1, 0, 1}) {
			t.Fatalf("ArgSort axis=0 desc = %v", got)
		}
	})

	x := Must(data, shape, false)
	defer x.Close()
	scalar := Must([]float32{1}, nil, false)
	defer scalar.Close()
	expectLinalgPanic(t, func() { ArgSort(scalar, 0, false) })
	expectLinalgPanic(t, func() { ArgSort(x, 2, false) })
	expectLinalgPanic(t, func() { ArgSort(x, -3, false) })
}

func TestArgSortEmptyAndDescendingRank3(t *testing.T) {
	empty := Must([]float32{}, []int{0, 3}, false)
	defer empty.Close()
	if got := ArgSort(empty, 0, false); len(got) != 0 {
		t.Fatalf("ArgSort empty axis0 = %v", got)
	}
	if got := ArgSort(empty, 1, true); len(got) != 0 {
		t.Fatalf("ArgSort empty axis1 = %v", got)
	}
	x := Must([]float32{2, 1, 4, 3, 1, 2, 3, 4}, []int{2, 2, 2}, false)
	defer x.Close()
	got := ArgSort(x, 1, false)
	want := []int{0, 0, 1, 1, 0, 0, 1, 1}
	if !slices.Equal(got, want) {
		t.Fatalf("ArgSort rank3 = %v, want %v", got, want)
	}
}
