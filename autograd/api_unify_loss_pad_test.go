package autograd

import (
	"math"
	"slices"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func bcePosWeightReference(x, y, p float64) float64 {
	return (1-y)*x + (1+(p-1)*y)*(math.Log1p(math.Exp(-math.Abs(x)))+math.Max(-x, 0))
}

func TestBCEPosWeightForwardBackward(t *testing.T) {
	logitsData := []float32{-2.5, -0.4, 0.7, 3.2, -1.1, 0.2}
	targetData := []float32{0.2, 0.9, 0.0, 1.0, 0.5, 0.3}
	posData := []float32{1.5, 0.5, 2.0}
	weightData := []float32{1, 2, 0.5, 1.5, 1, 0.5}
	const N = 6
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		cases := []struct {
			name      string
			shape     []int
			tShape    []int
			reduction Reduction
			weighted  bool
			none      bool
		}{
			{"mean", []int{2, 3}, []int{2, 3}, ReductionMean, false, false},
			{"sum", []int{2, 3}, []int{2, 3}, ReductionSum, false, false},
			{"none", []int{2, 3}, []int{2, 3}, ReductionNone, false, true},
			{"weighted none", []int{2, 3}, []int{2, 3}, ReductionNone, true, true},
			{"weighted mean", []int{2, 3}, []int{2, 3}, ReductionMean, true, false},
			{"broadcast target mean", []int{2, 3}, []int{1, 3}, ReductionMean, false, false},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				x := conv2dTestTensor(t, logitsData, tc.shape, device, false)
				yData := targetData
				if len(tc.tShape) == 2 && tc.tShape[0] == 1 {
					yData = targetData[:3]
				}
				y := conv2dTestTensor(t, yData, tc.tShape, device, false)
				p := conv2dTestTensor(t, posData, []int{3}, device, false)
				opts := LossOptions{Reduction: tc.reduction, PosWeight: p}
				if tc.weighted {
					opts.Weight = conv2dTestTensor(t, weightData, []int{2, 3}, device, false)
				}
				loss := BCEWithLogitsLoss(x, y, opts)
				defer loss.ReleaseGraph()
				want := make([]float32, N)
				var total float64
				for i := 0; i < N; i++ {
					w := 1.0
					if tc.weighted {
						w = float64(weightData[i])
					}
					v := w * bcePosWeightReference(
						float64(logitsData[i]),
						float64(yData[i%len(yData)]),
						float64(posData[i%3]),
					)
					want[i] = float32(v)
					total += v
				}
				var wantOut []float32
				var wantShape []int
				switch tc.reduction {
				case ReductionNone:
					wantOut = want
					wantShape = tc.shape
				case ReductionSum:
					wantOut = []float32{float32(total)}
					wantShape = []int{}
				case ReductionMean:
					wantOut = []float32{float32(total / N)}
					wantShape = []int{}
				}
				if !slices.Equal(loss.Shape, wantShape) {
					t.Fatalf("shape %v want %v", loss.Shape, wantShape)
				}
				conv2dClose(t, tc.name, conv2dHost(t, loss, false), wantOut, 2e-5, 2e-5)
			})
		}

		t.Run("pos weight one matches default", func(t *testing.T) {
			x := conv2dTestTensor(t, logitsData, []int{2, 3}, device, false)
			y := conv2dTestTensor(t, targetData, []int{2, 3}, device, false)
			ones := conv2dTestTensor(t, []float32{1, 1, 1}, []int{3}, device, false)
			got := BCEWithLogitsLoss(x, y, LossOptions{PosWeight: ones})
			defer got.ReleaseGraph()
			base := BCEWithLogitsLoss(x, y, LossOptions{})
			defer base.ReleaseGraph()
			conv2dClose(t, "p=1", conv2dHost(t, got, false), conv2dHost(t, base, false), 1e-5, 1e-5)
		})

		t.Run("backward", func(t *testing.T) {
			x := conv2dTestTensor(t, logitsData, []int{2, 3}, device, true)
			y := conv2dTestTensor(t, targetData, []int{2, 3}, device, true)
			p := conv2dTestTensor(t, posData, []int{3}, device, true)
			w := conv2dTestTensor(t, weightData, []int{2, 3}, device, false)
			loss := BCEWithLogitsLoss(x, y, LossOptions{PosWeight: p, Weight: w})
			if err := loss.Backward(); err != nil {
				t.Fatal(err)
			}
			defer loss.ReleaseGraph()
			wantDX := make([]float32, N)
			wantDY := make([]float32, N)
			wantDP := make([]float32, 3)
			for i := 0; i < N; i++ {
				xf, yf, pf := float64(logitsData[i]), float64(targetData[i]), float64(posData[i%3])
				stable := math.Log1p(math.Exp(-math.Abs(xf))) + math.Max(-xf, 0)
				sig := 1 / (1 + math.Exp(-xf))
				logWeight := 1 + (pf-1)*yf
				scale := float64(weightData[i]) / N
				wantDX[i] = float32(scale * ((1 - yf) + logWeight*(sig-1)))
				wantDY[i] = float32(scale * (-xf + (pf-1)*stable))
				wantDP[i%3] += float32(scale * yf * stable)
			}
			conv2dClose(t, "dx", conv2dHost(t, x, true), wantDX, 5e-5, 5e-5)
			conv2dClose(t, "dy", conv2dHost(t, y, true), wantDY, 5e-5, 5e-5)
			conv2dClose(t, "dp", conv2dHost(t, p, true), wantDP, 5e-5, 5e-5)
		})
	})
}

func TestBCEPosWeightGradCheck(t *testing.T) {
	for _, reduction := range []Reduction{ReductionMean, ReductionSum, ReductionNone} {
		name := reduction.String()
		t.Run(name, func(t *testing.T) {
			logits := Must([]float32{-0.8, 0.6, 1.4, -1.2}, []int{2, 2}, true)
			defer logits.Close()
			target := Must([]float32{0.1, 0.8, 0.3, 0.95}, []int{2, 2}, true)
			defer target.Close()
			posWeight := Must([]float32{1.7, 0.4}, []int{2}, true)
			defer posWeight.Close()
			err := GradCheck(func(in ...*Tensor) *Tensor {
				loss := BCEWithLogitsLoss(in[0], in[1], LossOptions{Reduction: reduction, PosWeight: in[2]})
				if reduction == ReductionNone {
					return Sum(loss, 0, 1)
				}
				return loss
			}, []*Tensor{logits, target, posWeight}, 1e-3, 1e-2, 1e-2)
			if err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestBCEPosWeightRejectedByOtherLosses(t *testing.T) {
	pred := conv2dTestTensor(t, []float32{1, 2}, []int{2}, tensor.CPU, true)
	target := conv2dTestTensor(t, []float32{0, 1}, []int{2}, tensor.CPU, false)
	pos := conv2dTestTensor(t, []float32{2}, []int{1}, tensor.CPU, false)
	expectPanic := func(name string, fn func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Fatalf("%s accepted PosWeight", name)
			}
		}()
		fn()
	}
	opts := LossOptions{PosWeight: pos}
	expectPanic("mse", func() { MSELoss(pred, target, opts) })
	expectPanic("l1", func() { L1Loss(pred, target, opts) })
	expectPanic("smooth l1", func() { SmoothL1Loss(pred, target, opts) })
	expectPanic("huber", func() { HuberLoss(pred, target, 1, opts) })
}

func nllOptionsReference(data []float32, classes int, targets []int, weights []float32, opts NLLLossOptions) []float32 {
	batch := len(targets)
	losses := make([]float32, batch)
	var total, denom float64
	for i, target := range targets {
		if opts.HasIgnoreIndex && target == opts.IgnoreIndex {
			continue
		}
		w := 1.0
		if weights != nil {
			w = float64(weights[target])
		}
		v := -w * float64(data[i*classes+target])
		losses[i] = float32(v)
		total += v
		denom += w
	}
	switch opts.Reduction {
	case ReductionNone:
		return losses
	case ReductionSum:
		return []float32{float32(total)}
	case ReductionMean:
		if denom == 0 {
			return []float32{0}
		}
		return []float32{float32(total / denom)}
	}
	return nil
}

func TestNLLLossWithOptionsForwardBackward(t *testing.T) {
	data := []float32{
		-1.0, -2.0, -0.5,
		-0.3, -1.2, -2.0,
		-0.4, -0.8, -1.5,
		-2.0, -0.2, -0.9,
	}
	classes := 3
	shape := []int{2, 2, 3}
	targets := []int{0, 2, -100, 1}
	weights := []float32{0.5, 1.5, 2}
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		for _, tc := range []struct {
			name    string
			opts    NLLLossOptions
			wShape  []int
			outShap []int
		}{
			{"mean", NLLLossOptions{Reduction: ReductionMean, IgnoreIndex: -100, HasIgnoreIndex: true}, nil, []int{}},
			{"sum", NLLLossOptions{Reduction: ReductionSum, IgnoreIndex: -100, HasIgnoreIndex: true}, nil, []int{}},
			{"none", NLLLossOptions{Reduction: ReductionNone, IgnoreIndex: -100, HasIgnoreIndex: true}, nil, []int{2, 2}},
			{"weighted mean", NLLLossOptions{Reduction: ReductionMean, Weight: nil, IgnoreIndex: -100, HasIgnoreIndex: true}, []int{3}, []int{}},
			{"weighted sum", NLLLossOptions{Reduction: ReductionSum, IgnoreIndex: -100, HasIgnoreIndex: true}, []int{3}, []int{}},
			{"weighted none", NLLLossOptions{Reduction: ReductionNone, IgnoreIndex: -100, HasIgnoreIndex: true}, []int{3}, []int{2, 2}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				lp := conv2dTestTensor(t, data, shape, device, false)
				if tc.wShape != nil {
					tc.opts.Weight = conv2dTestTensor(t, weights, tc.wShape, device, false)
				}
				loss := NLLLossWithOptions(lp, targets, tc.opts)
				defer loss.ReleaseGraph()
				if !slices.Equal(loss.Shape, tc.outShap) {
					t.Fatalf("shape %v want %v", loss.Shape, tc.outShap)
				}
				ws := weights
				if tc.wShape == nil {
					ws = nil
				}
				conv2dClose(t, tc.name, conv2dHost(t, loss, false), nllOptionsReference(data, classes, targets, ws, tc.opts), 1e-5, 1e-5)
			})
		}

		t.Run("ignore convention", func(t *testing.T) {
			lp := conv2dTestTensor(t, data[:6], []int{2, 3}, device, false)
			tg := []int{0, 2}
			off := NLLLossWithOptions(lp, tg, NLLLossOptions{IgnoreIndex: 0, HasIgnoreIndex: false})
			defer off.ReleaseGraph()
			conv2dClose(t, "ignore disabled", conv2dHost(t, off, false), nllOptionsReference(data[:6], 3, tg, nil, NLLLossOptions{IgnoreIndex: 0, HasIgnoreIndex: false}), 1e-5, 1e-5)
			on := NLLLossWithOptions(lp, tg, NLLLossOptions{IgnoreIndex: 0, HasIgnoreIndex: true})
			defer on.ReleaseGraph()
			conv2dClose(t, "ignore enabled", conv2dHost(t, on, false), nllOptionsReference(data[:6], 3, tg, nil, NLLLossOptions{IgnoreIndex: 0, HasIgnoreIndex: true}), 1e-5, 1e-5)
		})

		t.Run("weighted backward", func(t *testing.T) {
			lp := conv2dTestTensor(t, data, shape, device, true)
			w := conv2dTestTensor(t, weights, []int{3}, device, false)
			opts := NLLLossOptions{Reduction: ReductionMean, Weight: w, IgnoreIndex: -100, HasIgnoreIndex: true}
			loss := NLLLossWithOptions(lp, targets, opts)
			if err := loss.Backward(); err != nil {
				t.Fatal(err)
			}
			defer loss.ReleaseGraph()
			denom := float32(weights[0] + weights[2] + weights[1])
			want := make([]float32, len(data))
			for i, target := range targets {
				if target == -100 {
					continue
				}
				want[i*classes+target] = -weights[target] / denom
			}
			conv2dClose(t, "gradient", conv2dHost(t, lp, true), want, 1e-5, 1e-5)
		})

		t.Run("all ignored", func(t *testing.T) {
			lp := conv2dTestTensor(t, data[:6], []int{2, 3}, device, true)
			loss := NLLLossWithOptions(lp, []int{-100, -100}, NLLLossOptions{IgnoreIndex: -100, HasIgnoreIndex: true, Reduction: ReductionMean})
			defer loss.ReleaseGraph()
			conv2dClose(t, "all ignored", conv2dHost(t, loss, false), []float32{0}, 0, 0)
			if err := loss.Backward(); err != nil {
				t.Fatal(err)
			}
			conv2dClose(t, "all ignored grad", conv2dHost(t, lp, true), make([]float32, 6), 0, 0)
		})
	})
}

func TestNLLLossWithOptionsGradCheck(t *testing.T) {
	targets := []int{0, -100, 2}
	cases := []struct {
		name   string
		opts   NLLLossOptions
		weight bool
	}{
		{"mean", NLLLossOptions{IgnoreIndex: -100, HasIgnoreIndex: true}, false},
		{"sum", NLLLossOptions{IgnoreIndex: -100, HasIgnoreIndex: true, Reduction: ReductionSum}, false},
		{"none", NLLLossOptions{IgnoreIndex: -100, HasIgnoreIndex: true, Reduction: ReductionNone}, false},
		{"weighted mean", NLLLossOptions{IgnoreIndex: -100, HasIgnoreIndex: true}, true},
		{"weighted none", NLLLossOptions{IgnoreIndex: -100, HasIgnoreIndex: true, Reduction: ReductionNone}, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			lp := conv2dTestTensor(t,
				[]float32{-1.2, -0.5, -0.3, -1.0, -0.7, -2.1, -0.4, -0.9, -0.1},
				[]int{3, 3}, tensor.CPU, true)
			inputs := []*Tensor{lp}
			if tc.weight {
				w := conv2dTestTensor(t, []float32{0.5, 1.5, 2}, []int{3}, tensor.CPU, true)
				inputs = append(inputs, w)
			}
			err := GradCheck(func(in ...*Tensor) *Tensor {
				opts := tc.opts
				if tc.weight {
					opts.Weight = in[1]
				}
				loss := NLLLossWithOptions(in[0], targets, opts)
				if opts.Reduction == ReductionNone {
					return Sum(loss, 0)
				}
				return loss
			}, inputs, 1e-3, 1e-2, 1e-2)
			if err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestNLLLossWithOptionsValidation(t *testing.T) {
	rank1 := conv2dTestTensor(t, []float32{1, 2, 3}, []int{3}, tensor.CPU, false)
	lp := conv2dTestTensor(t, []float32{-1, -2, -3, -4, -5, -6}, []int{2, 3}, tensor.CPU, false)
	badWeight := conv2dTestTensor(t, []float32{1, 2, 3, 4}, []int{4}, tensor.CPU, false)
	expectPanic := func(name string, fn func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Fatalf("%s did not panic", name)
			}
		}()
		fn()
	}
	expectPanic("rank", func() { NLLLossWithOptions(rank1, []int{0}, NLLLossOptions{}) })
	expectPanic("targets", func() { NLLLossWithOptions(lp, []int{0}, NLLLossOptions{}) })
	expectPanic("out of range", func() { NLLLossWithOptions(lp, []int{0, 3}, NLLLossOptions{}) })
	expectPanic("weight", func() { NLLLossWithOptions(lp, []int{0, 1}, NLLLossOptions{Weight: badWeight}) })
	expectPanic("reduction", func() { NLLLossWithOptions(lp, []int{0, 1}, NLLLossOptions{Reduction: Reduction(9)}) })
}

func klDivReference(logProbs, targets []float32, logTarget bool, reduction Reduction) []float32 {
	out := make([]float32, len(logProbs))
	var total float64
	for i := range logProbs {
		lp, tg := float64(logProbs[i]), float64(targets[i])
		var v float64
		if logTarget {
			v = math.Exp(tg) * (tg - lp)
		} else if tg == 0 {
			v = 0
		} else {
			v = tg * (math.Log(tg) - lp)
		}
		out[i] = float32(v)
		total += v
	}
	switch reduction {
	case ReductionNone:
		return out
	case ReductionSum:
		return []float32{float32(total)}
	case ReductionMean:
		return []float32{float32(total / float64(len(out)))}
	}
	return nil
}

func TestKLDivLossWithOptionsForwardBackward(t *testing.T) {
	logProbsData := []float32{-1.2, -0.5, -2.0, -0.8, -1.0, -1.5}
	targetsData := []float32{0.3, 0.0, 0.2, 0.6, 0.0, 0.4}
	logTargetData := []float32{0.2, -1.0, 0.7, 1.5, -0.3, 0.1}
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		for _, logTarget := range []bool{false, true} {
			tgData := targetsData
			if logTarget {
				tgData = logTargetData
			}
			for _, reduction := range []Reduction{ReductionMean, ReductionSum, ReductionNone} {
				name := reduction.String()
				if logTarget {
					name += "/log_target"
				}
				t.Run(name, func(t *testing.T) {
					lp := conv2dTestTensor(t, logProbsData, []int{2, 3}, device, false)
					tg := conv2dTestTensor(t, tgData, []int{2, 3}, device, false)
					loss := KLDivLossWithOptions(lp, tg, KLDivLossOptions{Reduction: reduction, LogTarget: logTarget})
					defer loss.ReleaseGraph()
					wantShape := []int{}
					if reduction == ReductionNone {
						wantShape = []int{2, 3}
					}
					if !slices.Equal(loss.Shape, wantShape) {
						t.Fatalf("shape %v want %v", loss.Shape, wantShape)
					}
					conv2dClose(t, name, conv2dHost(t, loss, false), klDivReference(logProbsData, tgData, logTarget, reduction), 1e-5, 1e-5)
				})
			}

			t.Run("rank3 "+map[bool]string{false: "prob", true: "log"}[logTarget], func(t *testing.T) {
				lp := conv2dTestTensor(t, append(append([]float32(nil), logProbsData...), logProbsData...), []int{2, 2, 3}, device, false)
				tg := conv2dTestTensor(t, append(append([]float32(nil), tgData...), tgData...), []int{2, 2, 3}, device, false)
				loss := KLDivLossWithOptions(lp, tg, KLDivLossOptions{Reduction: ReductionNone, LogTarget: logTarget})
				defer loss.ReleaseGraph()
				if !slices.Equal(loss.Shape, []int{2, 2, 3}) {
					t.Fatalf("shape %v want [2 2 3]", loss.Shape)
				}
			})

			t.Run("backward "+map[bool]string{false: "prob", true: "log"}[logTarget], func(t *testing.T) {
				lp := conv2dTestTensor(t, logProbsData, []int{2, 3}, device, true)
				tg := conv2dTestTensor(t, tgData, []int{2, 3}, device, false)
				loss := KLDivLossWithOptions(lp, tg, KLDivLossOptions{Reduction: ReductionMean, LogTarget: logTarget})
				if err := loss.Backward(); err != nil {
					t.Fatal(err)
				}
				defer loss.ReleaseGraph()
				want := make([]float32, len(logProbsData))
				for i, target := range tgData {
					var d float64
					if logTarget {
						d = -math.Exp(float64(target))
					} else {
						d = -float64(target)
					}
					want[i] = float32(d / float64(len(logProbsData)))
				}
				conv2dClose(t, "gradient", conv2dHost(t, lp, true), want, 1e-5, 1e-5)
			})
		}

		t.Run("batchmean unchanged", func(t *testing.T) {
			lp := conv2dTestTensor(t, logProbsData, []int{2, 3}, device, false)
			tg := conv2dTestTensor(t, targetsData, []int{2, 3}, device, false)
			loss := KLDivLoss(lp, tg)
			defer loss.ReleaseGraph()
			ref := klDivReference(logProbsData, targetsData, false, ReductionSum)[0]
			conv2dClose(t, "batchmean", conv2dHost(t, loss, false), []float32{ref / 2}, 1e-5, 1e-5)
		})
	})
}

func TestKLDivLossWithOptionsGradCheck(t *testing.T) {
	cases := []struct {
		name        string
		targets     []float32
		logTarget   bool
		reduction   Reduction
		targetsGrad bool
	}{
		{"prob mean", []float32{0.2, 0.5, 0.3, 0.6, 0.1, 0.3}, false, ReductionMean, false},
		{"prob sum", []float32{0.2, 0.5, 0.3, 0.6, 0.1, 0.3}, false, ReductionSum, true},
		{"prob none", []float32{0.2, 0.5, 0.3, 0.6, 0.1, 0.3}, false, ReductionNone, false},
		{"log mean", []float32{0.2, -1.0, 0.7, 1.5, -0.3, 0.1}, true, ReductionMean, false},
		{"log none", []float32{0.2, -1.0, 0.7, 1.5, -0.3, 0.1}, true, ReductionNone, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			lp := conv2dTestTensor(t, []float32{-1.2, -0.5, -2.0, -0.8, -1.0, -1.5}, []int{2, 3}, tensor.CPU, true)
			tg := conv2dTestTensor(t, tc.targets, []int{2, 3}, tensor.CPU, tc.targetsGrad)
			inputs := []*Tensor{lp}
			if tc.targetsGrad {
				inputs = append(inputs, tg)
			}
			err := GradCheck(func(in ...*Tensor) *Tensor {
				target := tg
				if tc.targetsGrad {
					target = in[1]
				}
				loss := KLDivLossWithOptions(in[0], target, KLDivLossOptions{Reduction: tc.reduction, LogTarget: tc.logTarget})
				if tc.reduction == ReductionNone {
					return Sum(loss, 0, 1)
				}
				return loss
			}, inputs, 1e-3, 1e-2, 1e-2)
			if err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestKLDivLossWithOptionsValidation(t *testing.T) {
	lp := conv2dTestTensor(t, []float32{-1, -2, -3, -4}, []int{2, 2}, tensor.CPU, false)
	bad := conv2dTestTensor(t, []float32{1, 2, 3}, []int{3}, tensor.CPU, false)
	scalar := conv2dTestTensor(t, []float32{1}, []int{}, tensor.CPU, false)
	expectPanic := func(name string, fn func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Fatalf("%s did not panic", name)
			}
		}()
		fn()
	}
	expectPanic("shape", func() { KLDivLossWithOptions(lp, bad, KLDivLossOptions{}) })
	expectPanic("scalar", func() { KLDivLossWithOptions(scalar, scalar, KLDivLossOptions{}) })
	expectPanic("reduction", func() { KLDivLossWithOptions(lp, lp, KLDivLossOptions{Reduction: Reduction(9)}) })
}

func TestPad1dWithModeForwardBackward(t *testing.T) {
	data := []float32{1, 2, 3, 4, 5, 6}
	shape := []int{2, 3}
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		cases := []struct {
			name        string
			mode        PadMode
			left, right int
			value       float32
			want        []float32
		}{
			{"constant", PadConstant, 1, 2, -1, []float32{-1, 1, 2, 3, -1, -1, -1, 4, 5, 6, -1, -1}},
			{"reflect", PadReflect, 1, 2, 0, []float32{2, 1, 2, 3, 2, 1, 5, 4, 5, 6, 5, 4}},
			{"replicate", PadReplicate, 2, 1, 0, []float32{1, 1, 1, 2, 3, 3, 4, 4, 4, 5, 6, 6}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				x := conv2dTestTensor(t, data, shape, device, true)
				y := Pad1dWithMode(x, tc.left, tc.right, tc.mode, tc.value)
				defer y.ReleaseGraph()
				wantWidth := 3 + tc.left + tc.right
				if !slices.Equal(y.Shape, []int{2, wantWidth}) {
					t.Fatalf("shape %v want [2 %d]", y.Shape, wantWidth)
				}
				conv2dClose(t, tc.name, conv2dHost(t, y, false), tc.want, 0, 0)
				weights := make([]float32, len(tc.want))
				for i := range weights {
					weights[i] = float32(i + 1)
				}
				w := conv2dTestTensor(t, weights, y.Shape, device, false)
				loss := SumAll(Mul(y, w))
				if err := loss.Backward(); err != nil {
					t.Fatal(err)
				}
				grad := conv2dHost(t, x, true)
				// Each output column contributes its weight to the source column it reads.
				wantGrad := make([]float32, len(data))
				for row := 0; row < 2; row++ {
					for outCol := 0; outCol < wantWidth; outCol++ {
						var src int
						switch tc.mode {
						case PadConstant:
							if outCol < tc.left || outCol >= tc.left+3 {
								continue
							}
							src = outCol - tc.left
						case PadReflect:
							src = reflectPadIndices(3, tc.left, tc.right)[outCol]
						case PadReplicate:
							src = replicatePadIndices(3, tc.left, tc.right)[outCol]
						}
						wantGrad[row*3+src] += weights[row*wantWidth+outCol]
					}
				}
				conv2dClose(t, tc.name+" grad", grad, wantGrad, 1e-5, 1e-5)
				loss.ReleaseGraph()
			})
		}
	})
}

func TestPad1dWithModeGradCheck(t *testing.T) {
	x := Must([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, true)
	defer x.Close()
	for _, tc := range []struct {
		name string
		mode PadMode
	}{
		{"constant", PadConstant},
		{"reflect", PadReflect},
		{"replicate", PadReplicate},
	} {
		err := GradCheck(func(in ...*Tensor) *Tensor {
			return SumAll(Pad1dWithMode(in[0], 2, 1, tc.mode, -1))
		}, []*Tensor{x}, 1e-3, 1e-2, 1e-2)
		if err != nil {
			t.Fatalf("%s GradCheck: %v", tc.name, err)
		}
	}
}

type pad2dModeCase struct {
	name                     string
	mode                     PadMode
	left, right, top, bottom int
	value                    float32
	want                     []float32
}

func TestPad2dWithModeForwardBackward(t *testing.T) {
	data := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	shape := []int{3, 4}
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		cases := []pad2dModeCase{
			{
				"constant", PadConstant, 1, 1, 1, 1, -1,
				[]float32{
					-1, -1, -1, -1, -1, -1,
					-1, 1, 2, 3, 4, -1,
					-1, 5, 6, 7, 8, -1,
					-1, 9, 10, 11, 12, -1,
					-1, -1, -1, -1, -1, -1,
				},
			},
			{
				"reflect", PadReflect, 1, 2, 1, 1, 0,
				[]float32{
					6, 5, 6, 7, 8, 7, 6,
					2, 1, 2, 3, 4, 3, 2,
					6, 5, 6, 7, 8, 7, 6,
					10, 9, 10, 11, 12, 11, 10,
					6, 5, 6, 7, 8, 7, 6,
				},
			},
			{
				"replicate", PadReplicate, 1, 1, 1, 2, 0,
				[]float32{
					1, 1, 2, 3, 4, 4,
					1, 1, 2, 3, 4, 4,
					5, 5, 6, 7, 8, 8,
					9, 9, 10, 11, 12, 12,
					9, 9, 10, 11, 12, 12,
					9, 9, 10, 11, 12, 12,
				},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				x := conv2dTestTensor(t, data, shape, device, true)
				y := Pad2dWithMode(x, tc.left, tc.right, tc.top, tc.bottom, tc.mode, tc.value)
				defer y.ReleaseGraph()
				h, w := 3+tc.top+tc.bottom, 4+tc.left+tc.right
				if !slices.Equal(y.Shape, []int{h, w}) {
					t.Fatalf("shape %v want [%d %d]", y.Shape, h, w)
				}
				conv2dClose(t, tc.name, conv2dHost(t, y, false), tc.want, 0, 0)
				weights := make([]float32, len(tc.want))
				for i := range weights {
					weights[i] = float32(i + 1)
				}
				wt := conv2dTestTensor(t, weights, y.Shape, device, false)
				loss := SumAll(Mul(y, wt))
				if err := loss.Backward(); err != nil {
					t.Fatal(err)
				}
				wantGrad := make([]float32, len(data))
				rowIdx, colIdx := padIndicesForTest(h, w, tc)
				for r := 0; r < h; r++ {
					for c := 0; c < w; c++ {
						sr, sc := rowIdx[r], colIdx[c]
						if sr < 0 || sc < 0 {
							continue
						}
						wantGrad[sr*4+sc] += weights[r*w+c]
					}
				}
				conv2dClose(t, tc.name+" grad", conv2dHost(t, x, true), wantGrad, 1e-5, 1e-5)
				loss.ReleaseGraph()
			})
		}
	})
}

func padIndicesForTest(h, w int, tc pad2dModeCase) ([]int, []int) {
	rows, cols := make([]int, h), make([]int, w)
	switch tc.mode {
	case PadConstant:
		for r := range rows {
			if r < tc.top || r >= tc.top+3 {
				rows[r] = -1
			} else {
				rows[r] = r - tc.top
			}
		}
		for c := range cols {
			if c < tc.left || c >= tc.left+4 {
				cols[c] = -1
			} else {
				cols[c] = c - tc.left
			}
		}
	case PadReflect:
		rows = reflectPadIndices(3, tc.top, tc.bottom)
		cols = reflectPadIndices(4, tc.left, tc.right)
	case PadReplicate:
		rows = replicatePadIndices(3, tc.top, tc.bottom)
		cols = replicatePadIndices(4, tc.left, tc.right)
	}
	return rows, cols
}

func TestPad2dWithModeGradCheck(t *testing.T) {
	x := Must([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, true)
	defer x.Close()
	for _, tc := range []struct {
		name string
		mode PadMode
	}{
		{"constant", PadConstant},
		{"reflect", PadReflect},
		{"replicate", PadReplicate},
	} {
		err := GradCheck(func(in ...*Tensor) *Tensor {
			return SumAll(Pad2dWithMode(in[0], 1, 1, 1, 0, tc.mode, -1))
		}, []*Tensor{x}, 1e-3, 1e-2, 1e-2)
		if err != nil {
			t.Fatalf("%s GradCheck: %v", tc.name, err)
		}
	}
}

func TestPadWithModeValidation(t *testing.T) {
	x := conv2dTestTensor(t, []float32{1, 2, 3, 4, 5, 6}, []int{2, 3}, tensor.CPU, true)
	rank1 := conv2dTestTensor(t, []float32{1, 2, 3}, []int{3}, tensor.CPU, true)
	expectPanic := func(name string, fn func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Fatalf("%s did not panic", name)
			}
		}()
		fn()
	}
	expectPanic("pad1d mode", func() { Pad1dWithMode(x, 1, 1, PadMode(7), 0) })
	expectPanic("pad1d reflect left", func() { Pad1dWithMode(x, 3, 0, PadReflect, 0) })
	expectPanic("pad1d reflect right", func() { Pad1dWithMode(x, 0, 3, PadReflect, 0) })
	expectPanic("pad1d negative", func() { Pad1dWithMode(x, -1, 0, PadReplicate, 0) })
	expectPanic("pad2d rank", func() { Pad2dWithMode(rank1, 1, 1, 1, 1, PadConstant, 0) })
	expectPanic("pad2d mode", func() { Pad2dWithMode(x, 1, 1, 1, 1, PadMode(7), 0) })
	expectPanic("pad2d reflect", func() { Pad2dWithMode(x, 0, 0, 2, 0, PadReflect, 0) })
	expectPanic("pad2d negative", func() { Pad2dWithMode(x, 1, 1, -1, 1, PadReplicate, 0) })
}
