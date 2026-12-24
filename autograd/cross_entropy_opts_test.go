package autograd

import (
	"math"
	"slices"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func ceOptsReference(data []float32, classes int, targets []int, opts CrossEntropyOptions) []float32 {
	batch := len(targets)
	losses := make([]float32, batch)
	var denom float64
	for i := 0; i < batch; i++ {
		if opts.HasIgnoreIndex && targets[i] == opts.IgnoreIndex {
			continue
		}
		id := targets[i]
		base := i * classes
		mx := math.Inf(-1)
		for k := 0; k < classes; k++ {
			if v := float64(data[base+k]); v > mx {
				mx = v
			}
		}
		var sum float64
		for k := 0; k < classes; k++ {
			sum += math.Exp(float64(data[base+k]) - mx)
		}
		lse := mx + math.Log(sum)
		var uniform float64
		for k := 0; k < classes; k++ {
			uniform += lse - float64(data[base+k])
		}
		uniform /= float64(classes)
		nll := lse - float64(data[base+id])
		loss := (1-float64(opts.LabelSmoothing))*nll + float64(opts.LabelSmoothing)*uniform
		w := 1.0
		if opts.Weight != nil {
			w = float64(opts.Weight.Data[id])
		}
		losses[i] = float32(w * loss)
		denom += w
	}
	switch opts.Reduction {
	case ReductionNone:
		return losses
	case ReductionSum:
		var total float64
		for _, v := range losses {
			total += float64(v)
		}
		return []float32{float32(total)}
	case ReductionMean:
		if denom == 0 {
			return []float32{0}
		}
		var total float64
		for _, v := range losses {
			total += float64(v)
		}
		return []float32{float32(total / denom)}
	}
	return nil
}

func TestCrossEntropyWithOptionsStandard(t *testing.T) {
	logitsData := []float32{1.2, -0.5, 0.3, -1.0, 0.7, 2.1}
	targets := []int{0, 2}
	shape := []int{2, 3}
	logits := conv2dTestTensor(t, logitsData, shape, tensor.CPU, true)
	got := CrossEntropyWithOptions(logits, targets, CrossEntropyOptions{})
	defer got.ReleaseGraph()
	refLogits := conv2dTestTensor(t, logitsData, shape, tensor.CPU, true)
	want := CrossEntropy(refLogits, targets, -100)
	defer want.ReleaseGraph()

	if !slices.Equal(got.Shape, []int{}) {
		t.Fatalf("shape %v want scalar", got.Shape)
	}
	conv2dClose(t, "loss", conv2dHost(t, got, false), conv2dHost(t, want, false), 1e-5, 1e-5)
	conv2dClose(t, "reference", conv2dHost(t, got, false), ceOptsReference(logitsData, 3, targets, CrossEntropyOptions{}), 1e-5, 1e-5)
	if err := got.Backward(); err != nil {
		t.Fatal(err)
	}
	if err := want.Backward(); err != nil {
		t.Fatal(err)
	}
	conv2dClose(t, "gradient", conv2dHost(t, logits, true), conv2dHost(t, refLogits, true), 1e-5, 1e-5)
}

func TestCrossEntropyWithOptionsWeightsAndReductions(t *testing.T) {
	logitsData := []float32{1.2, -0.5, 0.3, -1.0, 0.7, 2.1}
	targets := []int{0, 2}
	shape := []int{2, 3}
	weights := conv2dTestTensor(t, []float32{1, 2, 3}, []int{3}, tensor.CPU, false)

	cases := []struct {
		name      string
		reduction LossReduction
		wantShape []int
	}{
		{"mean", ReductionMean, []int{}},
		{"sum", ReductionSum, []int{}},
		{"none", ReductionNone, []int{2}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			logits := conv2dTestTensor(t, logitsData, shape, tensor.CPU, false)
			opts := CrossEntropyOptions{Weight: weights, Reduction: tc.reduction}
			loss := CrossEntropyWithOptions(logits, targets, opts)
			defer loss.ReleaseGraph()
			if !slices.Equal(loss.Shape, tc.wantShape) {
				t.Fatalf("shape %v want %v", loss.Shape, tc.wantShape)
			}
			want := ceOptsReference(logitsData, 3, targets, opts)
			conv2dClose(t, tc.name, conv2dHost(t, loss, false), want, 1e-5, 1e-5)
		})
	}

	t.Run("rank3 none", func(t *testing.T) {
		data := append(append([]float32(nil), logitsData...), logitsData...)
		logits := conv2dTestTensor(t, data, []int{2, 2, 3}, tensor.CPU, false)
		opts := CrossEntropyOptions{Weight: weights, Reduction: ReductionNone}
		loss := CrossEntropyWithOptions(logits, []int{0, 2, 1, 0}, opts)
		defer loss.ReleaseGraph()
		if !slices.Equal(loss.Shape, []int{2, 2}) {
			t.Fatalf("shape %v want [2 2]", loss.Shape)
		}
		want := ceOptsReference(data, 3, []int{0, 2, 1, 0}, opts)
		conv2dClose(t, "rank3 none", conv2dHost(t, loss, false), want, 1e-5, 1e-5)
	})
}

func TestCrossEntropyWithOptionsLabelSmoothing(t *testing.T) {
	logitsData := []float32{1.2, -0.5, 0.3, -1.0, 0.7, 2.1}
	targets := []int{0, 2}
	shape := []int{2, 3}
	opts := CrossEntropyOptions{LabelSmoothing: 0.1}
	logits := conv2dTestTensor(t, logitsData, shape, tensor.CPU, true)
	got := CrossEntropyWithOptions(logits, targets, opts)
	defer got.ReleaseGraph()
	refLogits := conv2dTestTensor(t, logitsData, shape, tensor.CPU, true)
	want := CrossEntropyWithLabelSmoothing(refLogits, targets, -100, 0.1)
	defer want.ReleaseGraph()

	conv2dClose(t, "loss", conv2dHost(t, got, false), conv2dHost(t, want, false), 1e-5, 1e-5)
	conv2dClose(t, "reference", conv2dHost(t, got, false), ceOptsReference(logitsData, 3, targets, opts), 1e-5, 1e-5)
	if err := got.Backward(); err != nil {
		t.Fatal(err)
	}
	if err := want.Backward(); err != nil {
		t.Fatal(err)
	}
	conv2dClose(t, "gradient", conv2dHost(t, logits, true), conv2dHost(t, refLogits, true), 1e-5, 1e-5)
}

func TestCrossEntropyWithOptionsHasIgnoreIndex(t *testing.T) {
	logitsData := []float32{0.4, -1.2, 0.9, 1.5, 0.1, -0.3, -0.6, 0.8, 1.1}
	shape := []int{3, 3}
	targets := []int{0, 2, 0}

	t.Run("class zero is valid when ignore disabled", func(t *testing.T) {
		logits := conv2dTestTensor(t, logitsData, shape, tensor.CPU, false)
		opts := CrossEntropyOptions{IgnoreIndex: 0, HasIgnoreIndex: false}
		loss := CrossEntropyWithOptions(logits, targets, opts)
		defer loss.ReleaseGraph()
		want := ceOptsReference(logitsData, 3, targets, opts)
		conv2dClose(t, "loss", conv2dHost(t, loss, false), want, 1e-5, 1e-5)
		pad := conv2dTestTensor(t, logitsData, shape, tensor.CPU, false)
		base := CrossEntropy(pad, targets, -100)
		defer base.ReleaseGraph()
		conv2dClose(t, "base", conv2dHost(t, loss, false), conv2dHost(t, base, false), 1e-5, 1e-5)
	})

	t.Run("class zero is ignored when enabled", func(t *testing.T) {
		logits := conv2dTestTensor(t, logitsData, shape, tensor.CPU, false)
		opts := CrossEntropyOptions{IgnoreIndex: 0, HasIgnoreIndex: true}
		loss := CrossEntropyWithOptions(logits, targets, opts)
		defer loss.ReleaseGraph()
		want := ceOptsReference(logitsData, 3, targets, opts)
		conv2dClose(t, "loss", conv2dHost(t, loss, false), want, 1e-5, 1e-5)
		single := conv2dTestTensor(t, logitsData, shape, tensor.CPU, false)
		only := CrossEntropy(single, []int{-100, 2, -100}, -100)
		defer only.ReleaseGraph()
		conv2dClose(t, "single", conv2dHost(t, loss, false), conv2dHost(t, only, false), 1e-5, 1e-5)
	})

	t.Run("negative sentinel", func(t *testing.T) {
		logits := conv2dTestTensor(t, logitsData, shape, tensor.CPU, false)
		igTargets := []int{-100, 2, -100}
		opts := CrossEntropyOptions{IgnoreIndex: -100, HasIgnoreIndex: true}
		loss := CrossEntropyWithOptions(logits, igTargets, opts)
		defer loss.ReleaseGraph()
		want := ceOptsReference(logitsData, 3, igTargets, opts)
		conv2dClose(t, "loss", conv2dHost(t, loss, false), want, 1e-5, 1e-5)
	})
}

func TestCrossEntropyWithOptionsAllIgnored(t *testing.T) {
	logitsData := []float32{1.2, -0.5, 0.3, -1.0, 0.7, 2.1}
	shape := []int{2, 3}
	targets := []int{-100, -100}
	weights := conv2dTestTensor(t, []float32{1, 2, 3}, []int{3}, tensor.CPU, false)
	cases := []struct {
		name      string
		opts      CrossEntropyOptions
		wantShape []int
	}{
		{"mean", CrossEntropyOptions{IgnoreIndex: -100, HasIgnoreIndex: true}, []int{}},
		{"sum", CrossEntropyOptions{IgnoreIndex: -100, HasIgnoreIndex: true, Reduction: ReductionSum}, []int{}},
		{"none", CrossEntropyOptions{IgnoreIndex: -100, HasIgnoreIndex: true, Reduction: ReductionNone}, []int{2}},
		{"weighted mean", CrossEntropyOptions{IgnoreIndex: -100, HasIgnoreIndex: true, Weight: weights}, []int{}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			logits := conv2dTestTensor(t, logitsData, shape, tensor.CPU, true)
			loss := CrossEntropyWithOptions(logits, targets, tc.opts)
			defer loss.ReleaseGraph()
			if !slices.Equal(loss.Shape, tc.wantShape) {
				t.Fatalf("shape %v want %v", loss.Shape, tc.wantShape)
			}
			want := make([]float32, numel(tc.wantShape))
			conv2dClose(t, "loss", conv2dHost(t, loss, false), want, 0, 0)
			if tc.opts.Reduction == ReductionNone {
				up := conv2dTestTensor(t, make([]float32, numel(tc.wantShape)), tc.wantShape, tensor.CPU, false)
				for i := range up.Data {
					up.Data[i] = 1
				}
				if err := loss.BackwardWithGrad(up); err != nil {
					t.Fatal(err)
				}
			} else if err := loss.Backward(); err != nil {
				t.Fatal(err)
			}
			grad := conv2dHost(t, logits, true)
			conv2dClose(t, "gradient", grad, make([]float32, logits.Numel()), 0, 0)
		})
	}
}

func TestCrossEntropyWithOptionsGradCheck(t *testing.T) {
	targets := []int{0, -100, 2}
	weight := conv2dTestTensor(t, []float32{0.5, 1.5, 2}, []int{3}, tensor.CPU, false)
	cases := []struct {
		name string
		opts CrossEntropyOptions
	}{
		{"mean", CrossEntropyOptions{IgnoreIndex: -100, HasIgnoreIndex: true}},
		{"mean weighted", CrossEntropyOptions{IgnoreIndex: -100, HasIgnoreIndex: true, Weight: weight}},
		{"mean weighted smoothing", CrossEntropyOptions{IgnoreIndex: -100, HasIgnoreIndex: true, Weight: weight, LabelSmoothing: 0.2}},
		{"none", CrossEntropyOptions{IgnoreIndex: -100, HasIgnoreIndex: true, Reduction: ReductionNone}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			input := conv2dTestTensor(t, []float32{1.2, -0.5, 0.3, -1.0, 0.7, 2.1, -0.4, 0.9, 0.1}, []int{3, 3}, tensor.CPU, true)
			err := GradCheck(func(inputs ...*Tensor) *Tensor {
				out := CrossEntropyWithOptions(inputs[0], targets, tc.opts)
				if tc.opts.Reduction == ReductionNone {
					return Sum(out, 0)
				}
				return out
			}, []*Tensor{input}, 1e-3, 1e-2, 1e-2)
			if err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestMakeKeyPaddingMask(t *testing.T) {
	check := func(t *testing.T, valid []bool, radius int, want []float32) {
		t.Helper()
		mask, err := MakeKeyPaddingMask(valid, radius, tensor.CPU)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(mask.Close)
		seq := len(valid)
		if !slices.Equal(mask.Shape, []int{1, 1, seq, seq}) {
			t.Fatalf("shape %v want [1 1 %d %d]", mask.Shape, seq, seq)
		}
		conv2dClose(t, "mask", conv2dHost(t, mask, false), want, 0, 0)
	}

	t.Run("full attention", func(t *testing.T) {
		check(t, []bool{true, true, true}, -1, []float32{
			0, 0, 0,
			0, 0, 0,
			0, 0, 0,
		})
	})

	t.Run("window mask", func(t *testing.T) {
		neg := float32(-1e9)
		check(t, []bool{true, true, true}, 1, []float32{
			0, 0, neg,
			0, 0, 0,
			neg, 0, 0,
		})
	})

	t.Run("padding only", func(t *testing.T) {
		neg := float32(-1e9)
		check(t, []bool{true, false, true}, -1, []float32{
			0, neg, 0,
			0, neg, 0,
			0, neg, 0,
		})
	})

	t.Run("padding and window", func(t *testing.T) {
		neg := float32(-1e9)
		check(t, []bool{true, true, false, true}, 1, []float32{
			0, 0, neg, neg,
			0, 0, neg, neg,
			neg, 0, neg, 0,
			neg, neg, neg, 0,
		})
	})

	t.Run("empty", func(t *testing.T) {
		if _, err := MakeKeyPaddingMask(nil, -1, tensor.CPU); err == nil {
			t.Fatal("expected error for empty valid")
		}
	})
}
