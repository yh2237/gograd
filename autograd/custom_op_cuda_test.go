package autograd

import (
	"fmt"
	"math"
	"testing"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

func customOpTestValues(n int, phase float64) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(math.Sin(float64(i)*.37+phase)) * .3
	}
	return v
}

func customOpMulFwd(inputs []*Tensor) ([]float32, []int) {
	a, b := inputs[0], inputs[1]
	out := make([]float32, a.Numel())
	for i := range out {
		out[i] = 2*a.Data[i] + a.Data[i]*b.Data[i]
	}
	return out, append([]int(nil), a.Shape...)
}

func customOpMulBwd(g []float32, inputs []*Tensor) [][]float32 {
	a, b := inputs[0], inputs[1]
	da := make([]float32, len(g))
	db := make([]float32, len(g))
	for i := range g {
		da[i] = g[i] * (2 + b.Data[i])
		db[i] = g[i] * a.Data[i]
	}
	return [][]float32{da, db}
}

func TestCustomOpCUDAParity(t *testing.T) {
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		aVals := []float32{1, 2, 3, 4, 5, 6}
		bVals := []float32{-.5, 1.5, -2, .25, .75, -1}
		upVals := []float32{.2, -.3, .4, -.5, .6, -.7}
		a := conv2dTestTensor(t, aVals, []int{2, 3}, device, true)
		b := conv2dTestTensor(t, bVals, []int{2, 3}, device, true)
		up := conv2dTestTensor(t, upVals, []int{2, 3}, device, false)
		y := CustomOp([]*Tensor{a, b}, customOpMulFwd, customOpMulBwd)
		if device == tensor.CUDA && (y.Buffer() == nil || y.Data != nil) {
			t.Fatal("CustomOp did not return a CUDA tensor")
		}
		wantY := make([]float32, len(aVals))
		wantDA := make([]float32, len(aVals))
		wantDB := make([]float32, len(aVals))
		for i := range aVals {
			wantY[i] = 2*aVals[i] + aVals[i]*bVals[i]
			wantDA[i] = upVals[i] * (2 + bVals[i])
			wantDB[i] = upVals[i] * aVals[i]
		}
		conv2dClose(t, "forward", conv2dHost(t, y, false), wantY, 1e-6, 1e-6)
		loss := weightedSum(y, up)
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		conv2dClose(t, "da", conv2dHost(t, a, true), wantDA, 1e-6, 1e-6)
		conv2dClose(t, "db", conv2dHost(t, b, true), wantDB, 1e-6, 1e-6)
		loss.ReleaseGraph()
		if a.children.Load() != 0 || b.children.Load() != 0 {
			t.Fatal("CustomOp graph edges leaked")
		}
	})
}

func TestCustomOpCUDANilBackward(t *testing.T) {
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		aVals := []float32{1, 2, 3, 4}
		bVals := []float32{-.5, 1.5, -2, .25}
		upVals := []float32{.2, -.3, .4, -.5}
		up := conv2dTestTensor(t, upVals, []int{2, 2}, device, false)

		a := conv2dTestTensor(t, aVals, []int{2, 2}, device, true)
		b := conv2dTestTensor(t, bVals, []int{2, 2}, device, true)
		y := CustomOp([]*Tensor{a, b}, customOpMulFwd, func(g []float32, inputs []*Tensor) [][]float32 {
			want := make([]float32, len(g))
			for i := range g {
				want[i] = g[i] * inputs[0].Data[i]
			}
			return [][]float32{nil, want}
		})
		loss := weightedSum(y, up)
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		if got := conv2dHost(t, a, true); len(got) != 0 {
			t.Fatalf("nil gradient entry propagated: %v", got)
		}
		wantDB := make([]float32, len(aVals))
		for i := range wantDB {
			wantDB[i] = upVals[i] * aVals[i]
		}
		conv2dClose(t, "db", conv2dHost(t, b, true), wantDB, 1e-6, 1e-6)
		loss.ReleaseGraph()

		c := conv2dTestTensor(t, aVals, []int{2, 2}, device, true)
		d := conv2dTestTensor(t, bVals, []int{2, 2}, device, true)
		loss2 := weightedSum(CustomOp([]*Tensor{c, d}, customOpMulFwd, nil), up)
		if err := loss2.Backward(); err != nil {
			t.Fatal(err)
		}
		if len(conv2dHost(t, c, true)) != 0 || len(conv2dHost(t, d, true)) != 0 {
			t.Fatal("nil backward propagated gradients")
		}
		loss2.ReleaseGraph()
	})
}

func TestCustomOpCUDANoGrad(t *testing.T) {
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		aVals := []float32{1, 2, 3, 4}
		bVals := []float32{-.5, 1.5, -2, .25}
		a := conv2dTestTensor(t, aVals, []int{2, 2}, device, true)
		b := conv2dTestTensor(t, bVals, []int{2, 2}, device, true)
		before := cuda.MemoryStats().LiveBytes
		for i := 0; i < 5; i++ {
			backwardCalls := 0
			NoGrad(func() {
				y := CustomOp([]*Tensor{a, b}, customOpMulFwd, func(g []float32, inputs []*Tensor) [][]float32 {
					backwardCalls++
					return customOpMulBwd(g, inputs)
				})
				if y.RequiresGrad {
					t.Fatal("NoGrad CustomOp recorded a graph")
				}
				want := make([]float32, len(aVals))
				for j := range want {
					want[j] = 2*aVals[j] + aVals[j]*bVals[j]
				}
				conv2dClose(t, "NoGrad forward", conv2dHost(t, y, false), want, 1e-6, 1e-6)
				y.ReleaseGraph()
			})
			if backwardCalls != 0 {
				t.Fatal("NoGrad CustomOp ran backward")
			}
		}
		if device == tensor.CUDA && cuda.MemoryStats().LiveBytes != before {
			t.Fatal("NoGrad CustomOp leaked CUDA memory")
		}
	})
}

func TestCustomOpCUDANonContiguousInput(t *testing.T) {
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		baseVals := []float32{1, 2, 3, 4, 5, 6}
		base := conv2dTestTensor(t, baseVals, []int{3, 2}, device, true)
		view := Transpose(base, 0, 1)
		if view.IsContiguous() {
			t.Fatal("expected non-contiguous input view")
		}
		bVals := []float32{-.5, 1.5, -2, .25, .75, -1}
		b := conv2dTestTensor(t, bVals, []int{2, 3}, device, true)
		upVals := []float32{.2, -.3, .4, -.5, .6, -.7}
		up := conv2dTestTensor(t, upVals, []int{2, 3}, device, false)
		y := CustomOp([]*Tensor{view, b}, customOpMulFwd, customOpMulBwd)
		aVals := []float32{1, 3, 5, 2, 4, 6}
		wantY := make([]float32, len(aVals))
		wantDA := make([]float32, len(aVals))
		wantDB := make([]float32, len(aVals))
		for i := range aVals {
			wantY[i] = 2*aVals[i] + aVals[i]*bVals[i]
			wantDA[i] = upVals[i] * (2 + bVals[i])
			wantDB[i] = upVals[i] * aVals[i]
		}
		conv2dClose(t, "forward", conv2dHost(t, y, false), wantY, 1e-6, 1e-6)
		loss := weightedSum(y, up)
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		loss.ReleaseGraph()
		wantBase := make([]float32, len(baseVals))
		for j := 0; j < 2; j++ {
			for k := 0; k < 3; k++ {
				wantBase[k*2+j] = wantDA[j*3+k]
			}
		}
		conv2dClose(t, "base grad", conv2dHost(t, base, true), wantBase, 1e-6, 1e-6)
		conv2dClose(t, "db", conv2dHost(t, b, true), wantDB, 1e-6, 1e-6)
		if view.children.Load() != 0 || b.children.Load() != 0 {
			t.Fatal("non-contiguous CustomOp graph edges leaked")
		}
	})
}

func TestCustomOpCUDAMemoryLeak(t *testing.T) {
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()

	aVals := customOpTestValues(24, .2)
	bVals := customOpTestValues(24, 1.3)
	upVals := customOpTestValues(24, 2.1)
	a := conv2dTestTensor(t, aVals, []int{2, 3, 4}, tensor.CUDA, true)
	b := conv2dTestTensor(t, bVals, []int{2, 3, 4}, tensor.CUDA, true)
	up := conv2dTestTensor(t, upVals, []int{2, 3, 4}, tensor.CUDA, false)
	run := func() {
		y := CustomOp([]*Tensor{a, b}, customOpMulFwd, customOpMulBwd)
		loss := weightedSum(y, up)
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		loss.ReleaseGraph()
		a.ZeroGrad()
		b.ZeroGrad()
		if a.children.Load() != 0 || b.children.Load() != 0 {
			t.Fatal("CustomOp graph edges leaked")
		}
	}
	run()
	before := cuda.MemoryStats().LiveBytes
	for i := 0; i < 20; i++ {
		run()
	}
	for i := 0; i < 10; i++ {
		NoGrad(func() {
			y := CustomOp([]*Tensor{a, b}, customOpMulFwd, customOpMulBwd)
			y.ReleaseGraph()
		})
	}
	if after := cuda.MemoryStats().LiveBytes; after != before {
		t.Fatalf("CustomOp live CUDA memory leaked: %d -> %d", before, after)
	}

	base := conv2dTestTensor(t, customOpTestValues(6, .4), []int{3, 2}, tensor.CUDA, true)
	b2 := conv2dTestTensor(t, customOpTestValues(6, 1.7), []int{2, 3}, tensor.CUDA, true)
	up2 := conv2dTestTensor(t, customOpTestValues(6, 2.3), []int{2, 3}, tensor.CUDA, false)
	runView := func() {
		view := Transpose(base, 0, 1)
		y := CustomOp([]*Tensor{view, b2}, customOpMulFwd, customOpMulBwd)
		loss := weightedSum(y, up2)
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		loss.ReleaseGraph()
		base.ZeroGrad()
		b2.ZeroGrad()
		if view.children.Load() != 0 || b2.children.Load() != 0 {
			t.Fatal("non-contiguous CustomOp graph edges leaked")
		}
	}
	runView()
	beforeView := cuda.MemoryStats().LiveBytes
	for i := 0; i < 20; i++ {
		runView()
	}
	if after := cuda.MemoryStats().LiveBytes; after != beforeView {
		t.Fatalf("non-contiguous CustomOp live CUDA memory leaked: %d -> %d", beforeView, after)
	}
}

func TestConv1dGEMMConsolidatedParity(t *testing.T) {
	for _, api := range []string{"Conv1d", "Conv1dGEMM"} {
		t.Run(api, func(t *testing.T) {
			sinTestDevices(t, func(t *testing.T, device tensor.Device) {
				const batch, length, ci, co = 2, 7, 3, 4
				xv := customOpTestValues(batch*length*ci, .1)
				up := customOpTestValues(batch*length*co, .6)
				for _, kernel := range []int{1, 3, 5} {
					for _, dilation := range []int{1, 2, 4} {
						for _, withBias := range []bool{false, true} {
							t.Run(fmt.Sprintf("k%d_d%d_bias%t", kernel, dilation, withBias), func(t *testing.T) {
								wv := customOpTestValues(co*ci*kernel, float64(kernel)*.3)
								bv := make([]float32, co)
								if withBias {
									bv = customOpTestValues(co, .9)
								}
								padding := (kernel / 2) * dilation
								wantY, wantX, wantW, wantB := naiveConv1d(xv, wv, bv, up, batch, length, ci, co, kernel, 1, padding, dilation)
								x := conv2dTestTensor(t, xv, []int{batch, length, ci}, device, true)
								w := conv2dTestTensor(t, wv, []int{co, ci, kernel}, device, true)
								var b *Tensor
								if withBias {
									b = conv2dTestTensor(t, bv, []int{co}, device, true)
								}
								var y *Tensor
								if api == "Conv1d" {
									y = Conv1d(x, w, b, dilation)
								} else {
									y = Conv1dGEMM(x, w, b, dilation)
								}
								if y.Shape[1] != length {
									t.Fatalf("output length %d want %d", y.Shape[1], length)
								}
								returned := conv2dHost(t, y, false)
								upT := conv2dTestTensor(t, up, y.Shape, device, false)
								loss := weightedSum(y, upT)
								if err := loss.Backward(); err != nil {
									t.Fatal(err)
								}
								conv2dClose(t, "forward", returned, wantY, 2e-5, 2e-5)
								conv2dClose(t, "dx", conv2dHost(t, x, true), wantX, 3e-5, 3e-5)
								conv2dClose(t, "dw", conv2dHost(t, w, true), wantW, 3e-5, 3e-5)
								if withBias {
									conv2dClose(t, "db", conv2dHost(t, b, true), wantB, 3e-5, 3e-5)
								}
								loss.ReleaseGraph()
							})
						}
					}
				}
			})
		})
	}
}

func TestConv1dGEMMRejectsEvenKernel(t *testing.T) {
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		x := conv2dTestTensor(t, make([]float32, 12), []int{1, 4, 3}, device, false)
		w := conv2dTestTensor(t, make([]float32, 12), []int{2, 3, 2}, device, false)
		panicked := false
		func() {
			defer func() { panicked = recover() != nil }()
			Conv1dGEMM(x, w, nil, 1)
		}()
		if !panicked {
			t.Fatal("Conv1dGEMM accepted an even kernel")
		}
	})
}
