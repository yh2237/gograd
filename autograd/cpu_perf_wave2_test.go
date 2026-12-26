package autograd

import (
	"fmt"
	"math"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

var w2Lengths = []int{0, 1, 7, 8, 15, 16, 17, 1025}

func w2Close(t *testing.T, name string, got, want []float32, atol, rtol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d != %d", name, len(got), len(want))
	}
	for i := range want {
		g, w := float64(got[i]), float64(want[i])
		if math.IsNaN(w) {
			if !math.IsNaN(g) {
				t.Fatalf("%s[%d] = %g, want NaN", name, i, got[i])
			}
			continue
		}
		if math.IsNaN(g) || math.Abs(g-w) > atol+rtol*math.Abs(w) {
			t.Fatalf("%s[%d] = %g, want %g (diff %g)", name, i, got[i], want[i], math.Abs(g-w))
		}
	}
}

func w2Logits(n int) []float32 {
	base := []float32{
		-1e30, -1000, -100, -88, -87.5, -50, -20, -10, -3, -1, -1e-6,
		0, 1e-6, 1, 3, 10, 20, 50, 87, 88, 100, 1000, 1e30,
	}
	out := make([]float32, n)
	for i := range out {
		out[i] = base[i%len(base)]
	}
	return out
}

func w2Targets(n int) []float32 {
	base := []float32{0, 1, .25, .75, .5, 0, 1, .9, .1, .5}
	out := make([]float32, n)
	for i := range out {
		out[i] = base[i%len(base)]
	}
	return out
}

func w2Weights(n int) []float32 {
	base := []float32{1, 2, 0, .5, 3, 1}
	out := make([]float32, n)
	for i := range out {
		out[i] = base[i%len(base)]
	}
	return out
}

func w2ActVals(n int) []float32 {
	base := []float32{
		-100, -4, -3.000001, -3, -2.5, -1, -.1, 0,
		.1, 1, 2.5, 3, 3.000001, 4, 100,
	}
	out := make([]float32, n)
	for i := range out {
		out[i] = base[i%len(base)]
	}
	return out
}

func w2GradVals(n int) []float32 {
	base := []float32{.5, -.25, 1.5, .75, -1, 2, -.5, 1}
	out := make([]float32, n)
	for i := range out {
		out[i] = base[i%len(base)]
	}
	return out
}

func w2RefBCE(x, y float64) float64 {
	return math.Max(x, 0) - x*y + math.Log1p(math.Exp(-math.Abs(x)))
}

func w2RefSigmoid(x float64) float64 {
	return 1 / (1 + math.Exp(-x))
}

func w2RefSoftplus(x float64) float64 {
	return math.Max(x, 0) + math.Log1p(math.Exp(-math.Abs(x)))
}

func w2RefMish(x float64) float64 {
	return x * math.Tanh(w2RefSoftplus(x))
}

func w2RefMishGrad(x float64) float64 {
	sp := w2RefSoftplus(x)
	th := math.Tanh(sp)
	s := w2RefSigmoid(x)
	return th + x*s*(1-th*th)
}

type w2Activation struct {
	name string
	fn   func(*Tensor) *Tensor
	ref  func(float64) float64
	grad func(float64) float64
	fwd  func(dst, src *float32, n int)
	bwd  func(dst, src, grad *float32, n int)
}

var w2Activations = []w2Activation{
	{
		name: "hardsigmoid",
		fn:   Hardsigmoid,
		ref: func(x float64) float64 {
			return math.Min(math.Max(x+3, 0), 6) / 6
		},
		grad: func(x float64) float64 {
			if x+3 >= 0 && x+3 <= 6 {
				return 1.0 / 6.0
			}
			return 0
		},
		fwd: hardSigmoidFwdAVX,
		bwd: hardSigmoidBwdAVX,
	},
	{
		name: "hardswish",
		fn:   Hardswish,
		ref: func(x float64) float64 {
			return x * math.Min(math.Max(x+3, 0), 6) / 6
		},
		grad: func(x float64) float64 {
			m := math.Min(math.Max(x+3, 0), 6)
			if x+3 >= 0 && x+3 <= 6 {
				m += x
			}
			return m / 6
		},
		fwd: hardSwishFwdAVX,
		bwd: hardSwishBwdAVX,
	},
	{
		name: "mish",
		fn:   Mish,
		ref:  w2RefMish,
		grad: w2RefMishGrad,
		fwd:  mishFwdAVX,
		bwd:  mishBwdAVX,
	},
}

func TestCPUPerfWave2BCEKernelsAVX(t *testing.T) {
	if !useCPUAVX2 {
		t.Skip("AVX2 unavailable")
	}
	for _, n := range w2Lengths {
		logits, target := w2Logits(n), w2Targets(n)
		k := n &^ 7
		var pl, pt *float32
		z := make([]float32, 8)
		if n > 0 {
			pl, pt = &logits[0], &target[0]
		} else {
			pl, pt = &z[0], &z[0]
		}
		out := make([]float32, n)
		sentinel := float32(12345)
		for i := range out {
			out[i] = sentinel
		}
		var po *float32 = &z[0]
		if n > 0 {
			po = &out[0]
		}
		bceLogitsFwdElemAVX(po, pl, pt, n)
		for i := 0; i < k; i++ {
			want := float32(w2RefBCE(float64(logits[i]), float64(target[i])))
			w2Close(t, fmt.Sprintf("bce elem n=%d i=%d", n, i), out[i:i+1], []float32{want}, 2e-6, 1e-6)
		}
		for i := k; i < n; i++ {
			if out[i] != sentinel {
				t.Fatalf("bce elem n=%d touched tail index %d", n, i)
			}
		}

		sum := bceLogitsFwdAVX(pl, pt, n)
		var wantSum float64
		for i := 0; i < k; i++ {
			wantSum += w2RefBCE(float64(logits[i]), float64(target[i]))
		}
		if math.Abs(float64(sum)-wantSum) > 5e-4*math.Max(1, math.Abs(wantSum)) {
			t.Fatalf("bce fwd sum n=%d got %g want %g", n, sum, wantSum)
		}

		dt := make([]float32, n)
		for i := range dt {
			dt[i] = float32(i%5) * .25
		}
		dt0 := append([]float32(nil), dt...)
		var pdt *float32 = &z[0]
		if n > 0 {
			pdt = &dt[0]
		}
		const negScale = float32(-.375)
		bceLogitsBwdDtAVX(pdt, pl, n, negScale)
		for i := 0; i < k; i++ {
			want := dt0[i] + negScale*logits[i]
			w2Close(t, fmt.Sprintf("bce dt n=%d i=%d", n, i), dt[i:i+1], []float32{want}, 1e-6, 1e-6)
			if dt[i] != want && math.Abs(float64(dt[i]-want)) > 1e-6+1e-6*math.Abs(float64(want)) {
				t.Fatalf("bce dt n=%d i=%d got %g want %g", n, i, dt[i], want)
			}
		}
		for i := k; i < n; i++ {
			if dt[i] != dt0[i] {
				t.Fatalf("bce dt n=%d touched tail index %d", n, i)
			}
		}
	}
	// Dense sweep over the exp/log1p domain.
	const denseN = 1024
	denseLogits := make([]float32, denseN)
	denseTarget := make([]float32, denseN)
	denseOut := make([]float32, denseN)
	for i := 0; i < denseN; i++ {
		denseLogits[i] = -80 + float32(i)*0.16
		denseTarget[i] = float32(i%11) / 10
	}
	bceLogitsFwdElemAVX(&denseOut[0], &denseLogits[0], &denseTarget[0], denseN)
	for i := 0; i < denseN; i++ {
		want := float32(w2RefBCE(float64(denseLogits[i]), float64(denseTarget[i])))
		if math.Abs(float64(denseOut[i]-want)) > 1e-6+2e-6*math.Abs(float64(want)) {
			t.Fatalf("dense bce[%d] x=%g y=%g got %g want %g", i, denseLogits[i], denseTarget[i], denseOut[i], want)
		}
	}
}

func TestCPUPerfWave2BCEAVXScalarParity(t *testing.T) {
	if !useCPUAVX2 {
		t.Skip("SIMD unavailable")
	}
	prev := useCPUAVX2
	defer func() { useCPUAVX2 = prev }()
	for _, n := range w2Lengths {
		logits, target, weights := w2Logits(n), w2Targets(n), w2Weights(n)
		for _, red := range []struct {
			name string
			r    Reduction
		}{{"mean", ReductionMean}, {"sum", ReductionSum}, {"none", ReductionNone}} {
			for _, weighted := range []bool{false, true} {
				run := func(avx bool) ([]float32, []float32, []float32, []float32) {
					useCPUAVX2 = avx
					x, _ := New(append([]float32(nil), logits...), []int{n}, tensor.CPU, true)
					y, _ := New(append([]float32(nil), target...), []int{n}, tensor.CPU, true)
					var w *Tensor
					if weighted {
						w, _ = New(append([]float32(nil), weights...), []int{n}, tensor.CPU, true)
					}
					defer x.Close()
					defer y.Close()
					if w != nil {
						defer w.Close()
					}
					loss := BCEWithLogitsLoss(x, y, LossOptions{Reduction: red.r, Weight: w})
					defer loss.ReleaseGraph()
					if red.r == ReductionNone {
						ones := Must(make([]float32, n), []int{n}, false)
						for i := range ones.Data {
							ones.Data[i] = 1
						}
						defer ones.Close()
						if err := loss.BackwardWithGrad(ones); err != nil {
							t.Fatal(err)
						}
					} else if err := loss.Backward(); err != nil {
						t.Fatal(err)
					}
					host, err := loss.ToHost()
					if err != nil {
						t.Fatal(err)
					}
					var dw []float32
					if w != nil {
						dw = append([]float32(nil), w.Grad...)
					}
					return host, append([]float32(nil), x.Grad...), append([]float32(nil), y.Grad...), dw
				}
				valA, dxA, dtA, dwA := run(true)
				valS, dxS, dtS, dwS := run(false)
				name := fmt.Sprintf("%s/n=%d/avx-scalar", red.name, n)
				if weighted {
					name += "/weighted"
				}
				w2Close(t, name+" value", valA, valS, 5e-4, 5e-4)
				w2Close(t, name+" dx", dxA, dxS, 5e-4, 5e-4)
				w2Close(t, name+" dt", dtA, dtS, 5e-4, 5e-4)
				if weighted {
					w2Close(t, name+" dw", dwA, dwS, 5e-4, 5e-4)
				}
			}
		}
	}
}

func TestCPUPerfWave2BCEParityCPU(t *testing.T) {
	refGradBCE := func(x, y, w, scale float64) (float64, float64, float64) {
		v := w2RefBCE(x, y)
		dx := (w2RefSigmoid(x) - y) * w * scale
		dt := -x * w * scale
		dw := v * scale
		return dx, dt, dw
	}
	for _, n := range w2Lengths {
		logits, target, weights := w2Logits(n), w2Targets(n), w2Weights(n)
		for _, red := range []struct {
			name string
			r    Reduction
		}{{"mean", ReductionMean}, {"sum", ReductionSum}, {"none", ReductionNone}} {
			for _, weighted := range []bool{false, true} {
				name := fmt.Sprintf("%s/n=%d", red.name, n)
				if weighted {
					name += "/weighted"
				}
				t.Run(name, func(t *testing.T) {
					x, err := New(append([]float32(nil), logits...), []int{n}, tensor.CPU, true)
					if err != nil {
						t.Fatal(err)
					}
					defer x.Close()
					y, err := New(append([]float32(nil), target...), []int{n}, tensor.CPU, true)
					if err != nil {
						t.Fatal(err)
					}
					defer y.Close()
					var wt *Tensor
					if weighted {
						wt, err = New(append([]float32(nil), weights...), []int{n}, tensor.CPU, true)
						if err != nil {
							t.Fatal(err)
						}
						defer wt.Close()
					}
					opts := LossOptions{Reduction: red.r, Weight: wt}
					loss := BCEWithLogitsLoss(x, y, opts)
					defer loss.ReleaseGraph()

					scale := 1.0
					if red.r == ReductionMean && n != 0 {
						scale = 1 / float64(n)
					}
					var wantVal []float32
					if red.r == ReductionNone {
						wantVal = make([]float32, n)
						for i := 0; i < n; i++ {
							w := 1.0
							if weighted {
								w = float64(weights[i])
							}
							wantVal[i] = float32(w2RefBCE(float64(logits[i]), float64(target[i])) * w)
						}
						onesVals := make([]float32, n)
						for i := range onesVals {
							onesVals[i] = 1
						}
						ones, err := New(onesVals, []int{n}, tensor.CPU, false)
						if err != nil {
							t.Fatal(err)
						}
						err = loss.BackwardWithGrad(ones)
						ones.Close()
						if err != nil {
							t.Fatal(err)
						}
					} else {
						var total float64
						for i := 0; i < n; i++ {
							w := 1.0
							if weighted {
								w = float64(weights[i])
							}
							total += w2RefBCE(float64(logits[i]), float64(target[i])) * w
						}
						if red.r == ReductionMean {
							total /= float64(n)
						}
						wantVal = []float32{float32(total)}
						if err := loss.Backward(); err != nil {
							t.Fatal(err)
						}
					}
					host, err := loss.ToHost()
					if err != nil {
						t.Fatal(err)
					}
					if red.r == ReductionNone && len(host) != n {
						t.Fatalf("loss len %d want %d", len(host), n)
					}
					w2Close(t, "loss", host, wantVal, 5e-5, 2e-5)
					wantDX, wantDT, wantDW := make([]float32, n), make([]float32, n), make([]float32, n)
					for i := 0; i < n; i++ {
						w := 1.0
						if weighted {
							w = float64(weights[i])
						}
						dx, dt, dw := refGradBCE(float64(logits[i]), float64(target[i]), w, scale)
						wantDX[i], wantDT[i], wantDW[i] = float32(dx), float32(dt), float32(dw)
					}
					w2Close(t, "dx", append([]float32(nil), x.Grad...), wantDX, 5e-5, 2e-5)
					w2Close(t, "dt", append([]float32(nil), y.Grad...), wantDT, 5e-5, 2e-5)
					if weighted {
						w2Close(t, "dw", append([]float32(nil), wt.Grad...), wantDW, 5e-5, 2e-5)
					}
				})
			}
		}
	}
}

func TestCPUPerfWave2BCEBroadcastAndExtremes(t *testing.T) {
	// Extreme logits keep finite outputs and gradients without overflow.
	x, err := New(w2Logits(31), []int{31}, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	y, err := New(w2Targets(31), []int{31}, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	defer y.Close()
	loss := BCEWithLogitsLoss(x, y, LossOptions{Reduction: ReductionSum})
	if err := loss.Backward(); err != nil {
		t.Fatal(err)
	}
	value, err := loss.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	if math.IsNaN(float64(value[0])) || math.IsInf(float64(value[0]), 0) {
		t.Fatalf("extreme BCE sum = %v, want finite", value[0])
	}
	for i, g := range x.Grad {
		if math.IsNaN(float64(g)) {
			t.Fatalf("extreme dx[%d] is NaN", i)
		}
	}
	for i, g := range y.Grad {
		if math.IsNaN(float64(g)) {
			t.Fatalf("extreme dt[%d] is NaN", i)
		}
	}
	loss.ReleaseGraph()

	// Broadcast logits/weights with the generic graph path.
	xl, _ := New([]float32{1}, []int{1}, tensor.CPU, true)
	yl, _ := New([]float32{0, 0, .25, .75}, []int{2, 2}, tensor.CPU, true)
	wl, _ := New([]float32{2}, []int{1}, tensor.CPU, true)
	defer xl.Close()
	defer yl.Close()
	defer wl.Close()
	bl := BCEWithLogitsLoss(xl, yl, LossOptions{Weight: wl})
	defer bl.ReleaseGraph()
	if err := bl.Backward(); err != nil {
		t.Fatal(err)
	}
	dxWant := float32(2 * (w2RefSigmoid(1) - .25))
	w2Close(t, "broadcast dx", xl.Grad, []float32{dxWant}, 1e-5, 1e-5)
	w2Close(t, "broadcast dt", yl.Grad, []float32{-.5, -.5, -.5, -.5}, 1e-5, 1e-5)
	dwWant := float32(w2RefBCE(1, .25))
	w2Close(t, "broadcast dw", wl.Grad, []float32{dwWant}, 1e-5, 1e-5)
}

func TestCPUPerfWave2ActivationKernelsAVX(t *testing.T) {
	if !useCPUAVX2 {
		t.Skip("AVX2 unavailable")
	}
	for _, n := range w2Lengths {
		vals := w2ActVals(n)
		grads := w2GradVals(n)
		k := n &^ 7
		var pv, pg *float32
		z := make([]float32, 8)
		if n > 0 {
			pv, pg = &vals[0], &grads[0]
		} else {
			pv, pg = &z[0], &z[0]
		}
		for _, act := range w2Activations {
			out := make([]float32, n)
			sentinel := float32(999)
			for i := range out {
				out[i] = sentinel
			}
			var po *float32 = &z[0]
			if n > 0 {
				po = &out[0]
			}
			act.fwd(po, pv, n)
			for i := 0; i < k; i++ {
				want := float32(act.ref(float64(vals[i])))
				w2Close(t, fmt.Sprintf("%s fwd n=%d i=%d", act.name, n, i), out[i:i+1], []float32{want}, 5e-5, 2e-5)
			}
			for i := k; i < n; i++ {
				if out[i] != sentinel {
					t.Fatalf("%s fwd n=%d touched tail %d", act.name, n, i)
				}
			}
			dx := make([]float32, n)
			for i := range dx {
				dx[i] = float32(i%7) * .125
			}
			dx0 := append([]float32(nil), dx...)
			var pd *float32 = &z[0]
			if n > 0 {
				pd = &dx[0]
			}
			act.bwd(pd, pv, pg, n)
			for i := 0; i < k; i++ {
				want := dx0[i] + grads[i]*float32(act.grad(float64(vals[i])))
				w2Close(t, fmt.Sprintf("%s bwd n=%d i=%d", act.name, n, i), dx[i:i+1], []float32{want}, 5e-5, 2e-5)
			}
			for i := k; i < n; i++ {
				if dx[i] != dx0[i] {
					t.Fatalf("%s bwd n=%d touched tail %d", act.name, n, i)
				}
			}
		}
	}
}

func TestCPUPerfWave2ActivationAPIParity(t *testing.T) {
	if !useCPUAVX2 {
		t.Skip("SIMD unavailable")
	}
	prev := useCPUAVX2
	defer func() { useCPUAVX2 = prev }()
	for _, n := range w2Lengths {
		vals := w2ActVals(n)
		grads := w2GradVals(n)
		for _, act := range w2Activations {
			t.Run(fmt.Sprintf("%s/n=%d", act.name, n), func(t *testing.T) {
				var gotAvx, gradAvx []float32
				var gotScalar, gradScalar []float32
				for pass, avx := range []bool{true, false} {
					useCPUAVX2 = avx
					x, err := New(append([]float32(nil), vals...), []int{n}, tensor.CPU, true)
					if err != nil {
						t.Fatal(err)
					}
					y := act.fn(x)
					if n > 0 && len(y.parents) != 1 {
						t.Fatalf("%s recorded %d parents, want fused single parent", act.name, len(y.parents))
					}
					got := append([]float32(nil), y.Data...)
					if n > 0 {
						y.backward(grads)
					}
					dx := append([]float32(nil), x.Grad...)
					y.ReleaseGraph()
					x.Close()
					if pass == 0 {
						gotAvx, gradAvx = got, dx
					} else {
						gotScalar, gradScalar = got, dx
					}
				}
				wantVal := make([]float32, n)
				wantGrad := make([]float32, n)
				for i := 0; i < n; i++ {
					wantVal[i] = float32(act.ref(float64(vals[i])))
					wantGrad[i] = grads[i] * float32(act.grad(float64(vals[i])))
				}
				w2Close(t, "avx value", gotAvx, wantVal, 5e-5, 2e-5)
				w2Close(t, "scalar value", gotScalar, wantVal, 5e-5, 2e-5)
				w2Close(t, "avx grad", gradAvx, wantGrad, 5e-5, 2e-5)
				w2Close(t, "scalar grad", gradScalar, wantGrad, 5e-5, 2e-5)
				w2Close(t, "avx/scalar value", gotAvx, gotScalar, 2e-5, 2e-5)
				w2Close(t, "avx/scalar grad", gradAvx, gradScalar, 2e-5, 2e-5)
			})
		}
	}
}

func TestCPUPerfWave2GradChecks(t *testing.T) {
	actVals := []float32{-4, -2.5, -1, -.2, 0, .3, 1.2, 2.7, 5}
	for _, act := range w2Activations {
		t.Run(act.name+"/GradCheck", func(t *testing.T) {
			x := Must(append([]float32(nil), actVals...), []int{len(actVals)}, true)
			defer x.Close()
			if err := GradCheck(func(in ...*Tensor) *Tensor {
				return Sum(act.fn(in[0]), 0)
			}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
				t.Fatalf("%s GradCheck: %v", act.name, err)
			}
		})
	}
	bceLogits := []float32{-3, -1.5, -.4, 0, .4, 1.5, 3}
	bceTarget := []float32{.1, .8, .3, .6, .2, .9, .4}
	for _, red := range []struct {
		name string
		r    Reduction
	}{{"mean", ReductionMean}, {"sum", ReductionSum}, {"none", ReductionNone}} {
		t.Run("bce/"+red.name+"/GradCheck", func(t *testing.T) {
			x := Must(append([]float32(nil), bceLogits...), []int{len(bceLogits)}, true)
			y := Must(append([]float32(nil), bceTarget...), []int{len(bceTarget)}, true)
			defer x.Close()
			defer y.Close()
			if err := GradCheck(func(in ...*Tensor) *Tensor {
				loss := BCEWithLogitsLoss(in[0], in[1], LossOptions{Reduction: red.r})
				if red.r == ReductionNone {
					return Sum(loss, 0)
				}
				return loss
			}, []*Tensor{x, y}, 1e-3, 1e-2, 1e-2); err != nil {
				t.Fatalf("bce %s GradCheck: %v", red.name, err)
			}
		})
	}
}

func w2BenchVals(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		x := float32(i%31-15) * 0.25
		switch i % 7 {
		case 1:
			x = -3
		case 2:
			x = 3
		case 3:
			x = 100
		}
		out[i] = x
	}
	return out
}

func BenchmarkBCEWithLogitsCPU(b *testing.B) {
	n := 1 << 16
	x, err := New(w2BenchVals(n), []int{n}, tensor.CPU, true)
	if err != nil {
		b.Fatal(err)
	}
	defer x.Close()
	y, err := New(w2Targets(n), []int{n}, tensor.CPU, true)
	if err != nil {
		b.Fatal(err)
	}
	defer y.Close()
	b.Run("forward", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			loss := BCEWithLogitsLoss(x, y, LossOptions{})
			_ = loss.Data[0]
			loss.ReleaseGraph()
		}
	})
	b.Run("forward+backward", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			x.ZeroGrad()
			y.ZeroGrad()
			loss := BCEWithLogitsLoss(x, y, LossOptions{})
			if err := loss.Backward(); err != nil {
				b.Fatal(err)
			}
			loss.ReleaseGraph()
		}
	})
}

func benchmarkWave2Activation(b *testing.B, act w2Activation) {
	n := 1 << 16
	vals := make([]float32, n)
	for i := range vals {
		vals[i] = float32(i%97-48) / 16
	}
	grad := make([]float32, n)
	for i := range grad {
		grad[i] = float32(i%13-6) / 8
	}
	b.Run("forward", func(b *testing.B) {
		x, err := New(append([]float32(nil), vals...), []int{n}, tensor.CPU, true)
		if err != nil {
			b.Fatal(err)
		}
		defer x.Close()
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			y := act.fn(x)
			_ = y.Data[0]
			y.ReleaseGraph()
		}
	})
	b.Run("forward+backward", func(b *testing.B) {
		x, err := New(append([]float32(nil), vals...), []int{n}, tensor.CPU, true)
		if err != nil {
			b.Fatal(err)
		}
		defer x.Close()
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			x.ZeroGrad()
			y := act.fn(x)
			y.backward(grad)
			y.ReleaseGraph()
		}
	})
}

func BenchmarkMishCPU(b *testing.B) { benchmarkWave2Activation(b, w2Activations[2]) }

func BenchmarkHardswishCPU(b *testing.B) { benchmarkWave2Activation(b, w2Activations[1]) }

func BenchmarkHardsigmoidCPU(b *testing.B) { benchmarkWave2Activation(b, w2Activations[0]) }
