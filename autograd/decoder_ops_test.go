package autograd

import (
	"math"
	"math/rand"
	"testing"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

func TestTransformerDecoderLayerAndSampling(t *testing.T) {
	dec, err := NewTransformerDecoderLayer(16, 4, 2, 32, tensor.CPU)
	if err != nil {
		t.Fatal(err)
	}
	inData := make([]float32, 1*4*16)
	for i := range inData {
		inData[i] = float32((i%9)-4) * 0.1
	}
	x, err := New(inData, []int{1, 4, 16}, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	mask, err := CausalMask(4, tensor.CPU)
	if err != nil {
		t.Fatal(err)
	}
	defer mask.Close()

	fullOut := dec.Forward(x, mask, nil)
	want, _ := fullOut.ToHost()
	loss := Sum(fullOut, 0, 1, 2)
	if err := loss.Backward(); err != nil {
		t.Fatal(err)
	}
	if x.Grad == nil {
		t.Fatal("missing decoder input grad")
	}
	loss.ReleaseGraph()

	cache := &KVCache{}
	defer cache.Close()
	var stepVals []float32
	NoGrad(func() {
		for pos := 0; pos < 4; pos++ {
			tok, _ := New(inData[pos*16:(pos+1)*16], []int{1, 1, 16}, tensor.CPU, false)
			out := dec.Forward(tok, nil, cache)
			v, _ := out.ToHost()
			stepVals = append(stepVals, v...)
			out.ReleaseGraph()
			tok.Close()
		}
	})
	for i := range want {
		if math.Abs(float64(stepVals[i]-want[i])) > 1e-4 {
			t.Fatalf("decoder KVCache mismatch at %d: got %g want %g", i, stepVals[i], want[i])
		}
	}

	logits := []float32{-1.0, 3.5, 0.2, 2.0}
	if got := SampleToken(logits, 0, 0, 0, nil); got != 1 {
		t.Fatalf("greedy SampleToken=%d want 1", got)
	}
	rng := rand.New(rand.NewSource(123))
	for i := 0; i < 20; i++ {
		tok := SampleToken(logits, 0.8, 2, 0.9, rng)
		if tok != 1 && tok != 3 {
			t.Fatalf("topK=2 sampled %d outside {1,3}", tok)
		}
	}
}

func TestConvTranspose1dInterpolateAndExtraLosses(t *testing.T) {
	xData := []float32{0.5, -0.3, 0.8, 0.2, -0.4, 0.7, 0.1, -0.6, 0.9, -0.2, 0.3, 0.4}
	wData := []float32{0.2, -0.1, 0.4, -0.3, 0.5, 0.1, -0.2, 0.3, 0.6, -0.4, 0.2, -0.5, 0.1, 0.3, -0.2, 0.4, -0.1, 0.2}
	bData := []float32{0.1, -0.2, 0.3}

	xc, _ := New(xData, []int{2, 3, 2}, tensor.CPU, true)
	wc, _ := New(wData, []int{2, 3, 3}, tensor.CPU, true)
	bc, _ := New(bData, []int{3}, tensor.CPU, true)
	defer xc.Close()
	defer wc.Close()
	defer bc.Close()
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return Sum(Mul(ConvTranspose1d(in[0], in[1], in[2], 2, 1, 1), ConvTranspose1d(in[0], in[1], in[2], 2, 1, 1)), 0, 1, 2)
	}, []*Tensor{xc, wc, bc}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("ConvTranspose1d GradCheck: %v", err)
	}

	ix1, _ := New(xData, []int{2, 2, 3}, tensor.CPU, true)
	defer ix1.Close()
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		y := Interpolate1d(in[0], 5, "linear", false)
		return Sum(Mul(y, y), 0, 1, 2)
	}, []*Tensor{ix1}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("Interpolate1d GradCheck: %v", err)
	}

	ix2, _ := New(xData, []int{1, 3, 2, 2}, tensor.CPU, true)
	defer ix2.Close()
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		y := Interpolate2d(in[0], 4, 3, "bilinear", true)
		return Sum(Mul(y, y), 0, 1, 2, 3)
	}, []*Tensor{ix2}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("Interpolate2d GradCheck: %v", err)
	}

	// KLDivLoss & CosineSimilarity
	lp, _ := New([]float32{-1.2, -0.5, -2.0, -0.8, -1.0, -1.5}, []int{2, 3}, tensor.CPU, true)
	tp, _ := New([]float32{0.3, 0.5, 0.2, 0.6, 0.3, 0.1}, []int{2, 3}, tensor.CPU, false)
	defer lp.Close()
	defer tp.Close()
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return KLDivLoss(in[0], tp)
	}, []*Tensor{lp}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("KLDivLoss GradCheck: %v", err)
	}

	ca, _ := New([]float32{1, 2, 3, -1, 0.5, 2}, []int{2, 3}, tensor.CPU, true)
	cb, _ := New([]float32{2, 1, -1, 0.5, 1.5, -0.5}, []int{2, 3}, tensor.CPU, true)
	defer ca.Close()
	defer cb.Close()
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return Sum(CosineSimilarity(in[0], in[1], 1, 1e-8), 0)
	}, []*Tensor{ca, cb}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("CosineSimilarity GradCheck: %v", err)
	}

	if !cuda.Available() {
		return
	}
	t.Run("cuda_parity", func(t *testing.T) {
		ctx, err := NewCUDAContext()
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.Close()

		checkPair := func(name string, run func(dev tensor.Device) ([]float32, []float32)) {
			wy, wg := run(tensor.CPU)
			gy, gg := run(tensor.CUDA)
			for i := range wy {
				if math.Abs(float64(gy[i]-wy[i])) > 1e-4 {
					t.Fatalf("%s out[%d]=%g want %g", name, i, gy[i], wy[i])
				}
			}
			for i := range wg {
				if math.Abs(float64(gg[i]-wg[i])) > 1e-4 {
					t.Fatalf("%s grad[%d]=%g want %g", name, i, gg[i], wg[i])
				}
			}
		}

		checkPair("ConvTranspose1d", func(dev tensor.Device) ([]float32, []float32) {
			x, _ := New(xData, []int{2, 3, 2}, dev, true)
			w, _ := New(wData, []int{2, 3, 3}, dev, true)
			b, _ := New(bData, []int{3}, dev, true)
			defer x.Close()
			defer w.Close()
			defer b.Close()
			y := ConvTranspose1d(x, w, b, 2, 1, 1)
			yv, _ := y.ToHost()
			l := Sum(y, 0, 1, 2)
			_ = l.Backward()
			gx, _ := x.GradToHost()
			l.ReleaseGraph()
			return yv, gx
		})

		checkPair("Interpolate1d", func(dev tensor.Device) ([]float32, []float32) {
			x, _ := New(xData, []int{2, 2, 3}, dev, true)
			defer x.Close()
			y := Interpolate1d(x, 5, "linear", false)
			yv, _ := y.ToHost()
			l := Sum(y, 0, 1, 2)
			_ = l.Backward()
			gx, _ := x.GradToHost()
			l.ReleaseGraph()
			return yv, gx
		})

		checkPair("Interpolate2d", func(dev tensor.Device) ([]float32, []float32) {
			x, _ := New(xData, []int{1, 3, 2, 2}, dev, true)
			defer x.Close()
			y := Interpolate2d(x, 4, 3, "bilinear", true)
			yv, _ := y.ToHost()
			l := Sum(y, 0, 1, 2, 3)
			_ = l.Backward()
			gx, _ := x.GradToHost()
			l.ReleaseGraph()
			return yv, gx
		})
	})
}
