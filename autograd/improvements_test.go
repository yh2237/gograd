package autograd

import (
	"math"
	"slices"
	"testing"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/directml"
	"github.com/yh2237/gograd/tensor"
	"github.com/yh2237/gograd/vulkan"
)

func TestBackwardWithGradVJP(t *testing.T) {
	x := Must([]float32{2, -3, 4, 5}, []int{2, 2}, true)
	defer x.Close()
	y := Mul(x, x) // [4, 9, 16, 25], dy/dx = 2x
	defer y.ReleaseGraph()

	grad := Must([]float32{1, 2, 3, 4}, []int{2, 2}, false)
	defer grad.Close()
	if err := y.BackwardWithGrad(grad); err != nil {
		t.Fatalf("BackwardWithGrad failed: %v", err)
	}
	want := []float32{4, -12, 24, 40}
	for i, w := range want {
		if math.Abs(float64(x.Grad[i]-w)) > 1e-5 {
			t.Fatalf("x.Grad[%d] = %v, want %v", i, x.Grad[i], w)
		}
	}
}

func TestBackwardWithGradErrors(t *testing.T) {
	x := Must([]float32{1, 2}, []int{2}, true)
	defer x.Close()
	y := Mul(x, x)
	defer y.ReleaseGraph()

	if err := y.BackwardWithGrad(nil); err == nil {
		t.Fatal("expected error for nil grad")
	}
	badShape := Must([]float32{1, 2, 3}, []int{3}, false)
	defer badShape.Close()
	if err := y.BackwardWithGrad(badShape); err == nil {
		t.Fatal("expected error for mismatched grad shape")
	}
}

func TestCustomOpAndGradCheck(t *testing.T) {
	// f(x, y) = sum(x^3 + 2*x*y)
	x := Must([]float32{0.5, -1.2, 2.0, 0.3}, []int{2, 2}, true)
	y := Must([]float32{-0.7, 1.5, -0.4, 0.8}, []int{2, 2}, true)
	defer x.Close()
	defer y.Close()

	fn := func(in ...*Tensor) *Tensor {
		z := CustomOp(
			in,
			func(xs []*Tensor) ([]float32, []int) {
				a, b := xs[0].Data, xs[1].Data
				out := make([]float32, len(a))
				for i := range a {
					out[i] = a[i]*a[i]*a[i] + 2*a[i]*b[i]
				}
				return out, append([]int(nil), xs[0].Shape...)
			},
			func(g []float32, xs []*Tensor) [][]float32 {
				a, b := xs[0].Data, xs[1].Data
				da := make([]float32, len(a))
				db := make([]float32, len(b))
				for i := range a {
					da[i] = g[i] * (3*a[i]*a[i] + 2*b[i])
					db[i] = g[i] * (2 * a[i])
				}
				return [][]float32{da, db}
			},
		)
		return Sum(z, 0, 1)
	}
	if err := GradCheck(fn, []*Tensor{x, y}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("CustomOp GradCheck failed: %v", err)
	}
}

func TestExtendedActivationsGradCheck(t *testing.T) {
	// Include >= 8 elements to exercise AVX2 + scalar tail paths.
	data := []float32{-2.5, -1.2, -0.5, -0.1, 0.2, 0.7, 1.3, 2.1, -0.8, 1.6, 0.4}
	cases := []struct {
		name string
		fn   func(*Tensor) *Tensor
	}{
		{"Neg", Neg},
		{"SiLU", SiLU},
		{"LeakyReLU", func(x *Tensor) *Tensor { return LeakyReLU(x, 0.2) }},
		{"ELU", func(x *Tensor) *Tensor { return ELU(x, 1.5) }},
		{"Exp", Exp},
		{"Sigmoid", Sigmoid},
		{"Tanh", Tanh},
		{"ReLU", ReLU},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := Must(data, []int{len(data)}, true)
			defer x.Close()
			err := GradCheck(func(in ...*Tensor) *Tensor {
				return Sum(tc.fn(in[0]), 0)
			}, []*Tensor{x}, 1e-3, 1e-2, 1e-2)
			if err != nil {
				t.Fatalf("%s GradCheck failed: %v", tc.name, err)
			}
		})
	}
}

func TestVarStdWhereMaskedFillGradCheck(t *testing.T) {
	x := Must([]float32{1.2, -0.5, 0.8, 2.3, -1.1, 0.4, 1.7, -0.9}, []int{2, 4}, true)
	y := Must([]float32{0.3, 1.1, -0.6, 0.2, 0.9, -1.4, 0.5, 0.7}, []int{2, 4}, true)
	defer x.Close()
	defer y.Close()

	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return Sum(Var(in[0], true, 1), 0)
	}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("Var GradCheck failed: %v", err)
	}
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return Sum(Std(in[0], false, 1e-5, 1), 0)
	}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("Std GradCheck failed: %v", err)
	}
	cond := []bool{true, false, true, false, false, true, true, false}
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return Sum(Where(cond, in[0], in[1]), 0, 1)
	}, []*Tensor{x, y}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("Where GradCheck failed: %v", err)
	}
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return Sum(MaskedFill(in[0], cond, -9.0), 0, 1)
	}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("MaskedFill GradCheck failed: %v", err)
	}
}

func TestFactoriesArgReduceSplitChunk(t *testing.T) {
	ones, err := Ones([]int{2, 3}, tensor.CPU, false)
	if err != nil {
		t.Fatal(err)
	}
	defer ones.Close()
	for _, v := range ones.Data {
		if v != 1 {
			t.Fatalf("Ones element = %v, want 1", v)
		}
	}

	ar, err := Arange(1, 5, 1.5, tensor.CPU)
	if err != nil {
		t.Fatal(err)
	}
	defer ar.Close()
	if !slices.Equal(ar.Data, []float32{1, 2.5, 4}) {
		t.Fatalf("Arange = %v, want [1 2.5 4]", ar.Data)
	}

	ls, err := Linspace(0, 1, 5, tensor.CPU)
	if err != nil {
		t.Fatal(err)
	}
	defer ls.Close()
	if len(ls.Data) != 5 || ls.Data[0] != 0 || ls.Data[4] != 1 {
		t.Fatalf("Linspace = %v", ls.Data)
	}

	eye, err := Eye(3, tensor.CPU)
	if err != nil {
		t.Fatal(err)
	}
	defer eye.Close()
	if !slices.Equal(eye.Data, []float32{1, 0, 0, 0, 1, 0, 0, 0, 1}) {
		t.Fatalf("Eye(3) = %v", eye.Data)
	}

	rn, err := Randn([]int{4, 4}, tensor.CPU, false, 42)
	if err != nil {
		t.Fatal(err)
	}
	defer rn.Close()
	if rn.Numel() != 16 {
		t.Fatalf("Randn numel = %d, want 16", rn.Numel())
	}

	cm, err := CausalMask(3, tensor.CPU)
	if err != nil {
		t.Fatal(err)
	}
	defer cm.Close()
	if cm.Data[0] != 0 || cm.Data[1] >= 0 || cm.Data[3] != 0 || cm.Data[4] != 0 || cm.Data[5] >= 0 {
		t.Fatalf("CausalMask(3) = %v", cm.Data)
	}

	m := Must([]float32{1, 5, 3, 9, 2, 4}, []int{2, 3}, false)
	defer m.Close()
	maxIdx, maxShape := ArgMax(m, 1)
	if !slices.Equal(maxIdx, []int{1, 0}) || !slices.Equal(maxShape, []int{2}) {
		t.Fatalf("ArgMax = %v %v", maxIdx, maxShape)
	}
	minIdx, _ := ArgMin(m, 1)
	if !slices.Equal(minIdx, []int{0, 1}) {
		t.Fatalf("ArgMin = %v", minIdx)
	}

	parts := Split(m, []int{1, 2}, 1)
	if len(parts) != 2 || !slices.Equal(parts[0].Shape, []int{2, 1}) || !slices.Equal(parts[1].Shape, []int{2, 2}) {
		t.Fatalf("Split shapes mismatch")
	}
	for _, p := range parts {
		p.ReleaseGraph()
	}
	chunks := Chunk(m, 2, 1)
	if len(chunks) != 2 || !slices.Equal(chunks[0].Shape, []int{2, 2}) || !slices.Equal(chunks[1].Shape, []int{2, 1}) {
		t.Fatalf("Chunk shapes mismatch")
	}
	for _, c := range chunks {
		c.ReleaseGraph()
	}
}

func TestLRSchedulers(t *testing.T) {
	p := Must([]float32{1, 2}, []int{2}, true)
	defer p.Close()
	opt := NewAdamW([]Parameter{{Name: "p", Value: p}}, 0.1, 0)

	var sched LRScheduler = NewCosineAnnealingLR(0.1, 0.01, 10, 2)
	if math.Abs(sched.LR()-0.05) > 1e-6 {
		t.Fatalf("warmup step 0 LR = %v, want 0.05", sched.LR())
	}
	sched.Step(opt)
	if math.Abs(float64(opt.LearningRate())-0.1) > 1e-6 {
		t.Fatalf("warmup step 1 LR = %v, want 0.1", opt.LearningRate())
	}
	for i := 0; i < 9; i++ {
		sched.Step(opt)
	}
	if math.Abs(float64(opt.LearningRate())-0.01) > 1e-5 {
		t.Fatalf("final cosine LR = %v, want 0.01", opt.LearningRate())
	}

	step := NewStepLR(0.1, 0.5, 2)
	step.Step(opt)
	step.Step(opt)
	if math.Abs(float64(opt.LearningRate())-0.05) > 1e-6 {
		t.Fatalf("StepLR after 2 steps = %v, want 0.05", opt.LearningRate())
	}

	exp := NewExponentialLR(0.1, 0.9)
	exp.Step(opt)
	if math.Abs(float64(opt.LearningRate())-0.09) > 1e-6 {
		t.Fatalf("ExponentialLR after 1 step = %v, want 0.09", opt.LearningRate())
	}
}

func TestCUDACopyFromVersionTracking(t *testing.T) {
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()

	x, err := New([]float32{2, 3}, []int{2}, tensor.CUDA, true)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	loss := Sum(Mul(x, x), 0)
	defer loss.ReleaseGraph()

	if err := x.CopyFrom([]float32{4, 5}); err != nil {
		t.Fatal(err)
	}
	if err := loss.Backward(); err == nil {
		t.Fatal("expected Backward error after in-place CopyFrom on CUDA tensor")
	}
}

func TestCUDAFusedOpsParity(t *testing.T) {
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}

	data := []float32{-2.3, -0.7, 0.0, 0.4, 1.5, -1.1, 0.8, 2.2}
	shape := []int{2, 4}
	wData := []float32{0.9, 1.2, 0.7, 1.4}

	check := func(name string, run func(x, w *Tensor) *Tensor) {
		t.Run(name, func(t *testing.T) {
			ctx, err := NewCUDAContext()
			if err != nil {
				t.Fatal(err)
			}
			defer ctx.Close()
			xc, _ := New(data, shape, tensor.CPU, true)
			wc, _ := New(wData, []int{4}, tensor.CPU, true)
			defer xc.Close()
			defer wc.Close()
			yc := run(xc, wc)
			wantY, _ := yc.ToHost()
			lc := Sum(yc, 0, 1)
			if err := lc.Backward(); err != nil {
				t.Fatal(err)
			}
			wantDX, _ := xc.GradToHost()
			wantDW, _ := wc.GradToHost()
			lc.ReleaseGraph()

			xg, _ := New(data, shape, tensor.CUDA, true)
			wg, _ := New(wData, []int{4}, tensor.CUDA, true)
			defer xg.Close()
			defer wg.Close()
			yg := run(xg, wg)
			gotY, err := yg.ToHost()
			if err != nil {
				t.Fatal(err)
			}
			lg := Sum(yg, 0, 1)
			if err := lg.Backward(); err != nil {
				t.Fatal(err)
			}
			gotDX, _ := xg.GradToHost()
			gotDW, _ := wg.GradToHost()
			lg.ReleaseGraph()

			for i := range wantY {
				if math.Abs(float64(gotY[i]-wantY[i])) > 1e-4 {
					t.Fatalf("%s out[%d]: got %v, want %v", name, i, gotY[i], wantY[i])
				}
				if math.Abs(float64(gotDX[i]-wantDX[i])) > 1e-4 {
					t.Fatalf("%s dx[%d]: got %v, want %v", name, i, gotDX[i], wantDX[i])
				}
			}
			if wantDW != nil && gotDW != nil {
				for i := range wantDW {
					if math.Abs(float64(gotDW[i]-wantDW[i])) > 1e-4 {
						t.Fatalf("%s dw[%d]: got %v, want %v", name, i, gotDW[i], wantDW[i])
					}
				}
			}
		})
	}
	check("RMSNormLast", func(x, w *Tensor) *Tensor { return RMSNormLast(x, w, 1e-5) })
	check("SiLU", func(x, _ *Tensor) *Tensor { return SiLU(x) })
	check("LeakyReLU", func(x, _ *Tensor) *Tensor { return LeakyReLU(x, 0.2) })
	check("ELU", func(x, _ *Tensor) *Tensor { return ELU(x, 1.3) })
}

func TestInferenceExtendedOpsParity(t *testing.T) {
	devices := []struct {
		name      string
		device    tensor.Device
		available bool
	}{
		{"vulkan", tensor.Vulkan, vulkan.Available()},
		{"directml", tensor.DirectML, directml.Available()},
	}
	data := []float32{-3.0, -1.2, -0.4, 0.0, 0.3, 1.1, 2.5, -0.7}
	other := []float32{0.5, -0.2, 1.4, 2.0, -1.5, 0.8, -0.9, 1.2}
	cond := []bool{true, false, true, false, false, true, true, false}
	shape := []int{2, 4}

	ops := []struct {
		name string
		fn   func(x, y *Tensor) *Tensor
	}{
		{"Neg", func(x, _ *Tensor) *Tensor { return Neg(x) }},
		{"SiLU", func(x, _ *Tensor) *Tensor { return SiLU(x) }},
		{"LeakyReLU", func(x, _ *Tensor) *Tensor { return LeakyReLU(x, 0.2) }},
		{"ELU", func(x, _ *Tensor) *Tensor { return ELU(x, 1.3) }},
		{"Var", func(x, _ *Tensor) *Tensor { return Var(x, true, 1) }},
		{"Std", func(x, _ *Tensor) *Tensor { return Std(x, false, 1e-5, 1) }},
		{"Where", func(x, y *Tensor) *Tensor { return Where(cond, x, y) }},
		{"MaskedFill", func(x, _ *Tensor) *Tensor { return MaskedFill(x, cond, -5.0) }},
		{"RMSNormLast", func(x, _ *Tensor) *Tensor {
			w, err := New([]float32{0.8, 1.3, 0.6, 1.1}, []int{4}, x.Device, false)
			if err != nil {
				panic(err)
			}
			w.ephemeral = true
			return RMSNormLast(x, w, 1e-5)
		}},
	}

	for _, dev := range devices {
		t.Run(dev.name, func(t *testing.T) {
			if !dev.available {
				t.Skipf("%s unavailable", dev.name)
			}
			for _, op := range ops {
				t.Run(op.name, func(t *testing.T) {
					xc, _ := New(data, shape, tensor.CPU, false)
					yc, _ := New(other, shape, tensor.CPU, false)
					defer xc.Close()
					defer yc.Close()
					oc := op.fn(xc, yc)
					want, err := oc.ToHost()
					oc.ReleaseGraph()
					if err != nil {
						t.Fatal(err)
					}

					xg, err := New(data, shape, dev.device, false)
					if err != nil {
						t.Fatal(err)
					}
					yg, err := New(other, shape, dev.device, false)
					if err != nil {
						xg.Close()
						t.Fatal(err)
					}
					defer xg.Close()
					defer yg.Close()
					og := op.fn(xg, yg)
					got, err := og.ToHost()
					og.ReleaseGraph()
					if err != nil {
						t.Fatal(err)
					}
					if len(got) != len(want) {
						t.Fatalf("len=%d want %d", len(got), len(want))
					}
					for i := range want {
						if math.Abs(float64(got[i]-want[i])) > 1e-4 {
							t.Fatalf("%s/%s[%d]: got %v, want %v", dev.name, op.name, i, got[i], want[i])
						}
					}
				})
			}
		})
	}
}

func BenchmarkOptimizedOpsCPU(b *testing.B) {
	b.Run("Conv1d_b8_t128_c64_k5", func(b *testing.B) {
		x, _ := Randn([]int{8, 128, 64}, tensor.CPU, true, 1)
		w, _ := Randn([]int{64, 64, 5}, tensor.CPU, true, 2)
		bias, _ := Zeros([]int{64}, tensor.CPU, true)
		defer x.Close()
		defer w.Close()
		defer bias.Close()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			x.ZeroGrad()
			w.ZeroGrad()
			bias.ZeroGrad()
			y := Conv1d(x, w, bias, 1)
			loss := Sum(y, 0, 1, 2)
			_ = loss.Backward()
			loss.ReleaseGraph()
		}
	})
	b.Run("Conv2d_3x3_b8_c32_hw28", func(b *testing.B) {
		x, _ := Randn([]int{8, 32, 28, 28}, tensor.CPU, true, 1)
		w, _ := Randn([]int{32, 32, 3, 3}, tensor.CPU, true, 2)
		bias, _ := Zeros([]int{32}, tensor.CPU, true)
		defer x.Close()
		defer w.Close()
		defer bias.Close()
		opt := Conv2dOptions{Padding: [2]int{1, 1}}
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			x.ZeroGrad()
			w.ZeroGrad()
			bias.ZeroGrad()
			y := Conv2d(x, w, bias, opt)
			loss := Sum(y, 0, 1, 2, 3)
			_ = loss.Backward()
			loss.ReleaseGraph()
		}
	})
	b.Run("Conv2d_1x1_b8_c64_hw28", func(b *testing.B) {
		x, _ := Randn([]int{8, 64, 28, 28}, tensor.CPU, true, 1)
		w, _ := Randn([]int{64, 64, 1, 1}, tensor.CPU, true, 2)
		bias, _ := Zeros([]int{64}, tensor.CPU, true)
		defer x.Close()
		defer w.Close()
		defer bias.Close()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			x.ZeroGrad()
			w.ZeroGrad()
			bias.ZeroGrad()
			y := Conv2d(x, w, bias, Conv2dOptions{})
			loss := Sum(y, 0, 1, 2, 3)
			_ = loss.Backward()
			loss.ReleaseGraph()
		}
	})
	b.Run("BatchNorm_b16_c64_hw28", func(b *testing.B) {
		x, _ := Randn([]int{16, 64, 28, 28}, tensor.CPU, true, 1)
		w, _ := Ones([]int{64}, tensor.CPU, true)
		bias, _ := Zeros([]int{64}, tensor.CPU, true)
		rm, _ := Zeros([]int{64}, tensor.CPU, false)
		rv, _ := Ones([]int{64}, tensor.CPU, false)
		defer x.Close()
		defer w.Close()
		defer bias.Close()
		defer rm.Close()
		defer rv.Close()
		opt := BatchNormOptions{Training: true, Eps: 1e-5, Momentum: 0.1}
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			x.ZeroGrad()
			w.ZeroGrad()
			bias.ZeroGrad()
			y := BatchNorm(x, w, bias, rm, rv, opt)
			loss := Sum(y, 0, 1, 2, 3)
			_ = loss.Backward()
			loss.ReleaseGraph()
		}
	})
	b.Run("RMSNormLast_b8_t256_d256", func(b *testing.B) {
		x, _ := Randn([]int{8, 256, 256}, tensor.CPU, true, 1)
		w, _ := Ones([]int{256}, tensor.CPU, true)
		defer x.Close()
		defer w.Close()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			x.ZeroGrad()
			w.ZeroGrad()
			y := RMSNormLast(x, w, 1e-5)
			loss := Sum(y, 0, 1, 2)
			_ = loss.Backward()
			loss.ReleaseGraph()
		}
	})
	b.Run("Embedding_v32000_d256_t128", func(b *testing.B) {
		w, _ := Randn([]int{32000, 256}, tensor.CPU, true, 1)
		defer w.Close()
		ids := make([]int, 128)
		for i := range ids {
			ids[i] = (i * 97) % 32000
		}
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			w.ZeroGrad()
			y := Embedding(w, ids, []int{4, 32})
			loss := Sum(y, 0, 1, 2)
			_ = loss.Backward()
			loss.ReleaseGraph()
		}
	})
}
