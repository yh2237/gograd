package autograd

import (
	"math"
	"testing"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

func TestCheckpointCPUAndCUDA(t *testing.T) {
	run := func(t *testing.T, dev tensor.Device) {
		xData := []float32{0.5, -1.2, 0.8, 1.4, -0.3, 0.9}
		wData := []float32{0.4, -0.6, 0.7, 0.2, -0.5, 0.8}
		block := func(in ...*Tensor) *Tensor {
			h := SiLU(Add(Mul(in[0], in[1]), in[0]))
			return Tanh(Mul(h, in[1]))
		}

		xRef, err := New(xData, []int{2, 3}, dev, true)
		if err != nil {
			t.Fatal(err)
		}
		wRef, err := New(wData, []int{2, 3}, dev, true)
		if err != nil {
			xRef.Close()
			t.Fatal(err)
		}
		defer xRef.Close()
		defer wRef.Close()
		yRef := block(xRef, wRef)
		wantOut, err := yRef.ToHost()
		if err != nil {
			t.Fatal(err)
		}
		lRef := Sum(yRef, 0, 1)
		if err := lRef.Backward(); err != nil {
			t.Fatal(err)
		}
		wantDX, _ := xRef.GradToHost()
		wantDW, _ := wRef.GradToHost()
		lRef.ReleaseGraph()

		xCk, _ := New(xData, []int{2, 3}, dev, true)
		wCk, _ := New(wData, []int{2, 3}, dev, true)
		defer xCk.Close()
		defer wCk.Close()
		yCk := Checkpoint(block, xCk, wCk)
		gotOut, err := yCk.ToHost()
		if err != nil {
			t.Fatal(err)
		}
		lCk := Sum(yCk, 0, 1)
		if err := lCk.Backward(); err != nil {
			t.Fatal(err)
		}
		gotDX, _ := xCk.GradToHost()
		gotDW, _ := wCk.GradToHost()
		lCk.ReleaseGraph()

		for i := range wantOut {
			if math.Abs(float64(gotOut[i]-wantOut[i])) > 1e-5 {
				t.Fatalf("out[%d]: got %v, want %v", i, gotOut[i], wantOut[i])
			}
			if math.Abs(float64(gotDX[i]-wantDX[i])) > 1e-5 {
				t.Fatalf("dx[%d]: got %v, want %v", i, gotDX[i], wantDX[i])
			}
			if math.Abs(float64(gotDW[i]-wantDW[i])) > 1e-5 {
				t.Fatalf("dw[%d]: got %v, want %v", i, gotDW[i], wantDW[i])
			}
		}
	}

	t.Run("cpu", func(t *testing.T) { run(t, tensor.CPU) })
	t.Run("cuda", func(t *testing.T) {
		if !cuda.Available() {
			t.Skip("CUDA unavailable")
		}
		ctx, err := NewCUDAContext()
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.Close()
		run(t, tensor.CUDA)
	})
}

func TestIndexingOpsGradCheckAndCUDA(t *testing.T) {
	xData := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	x := Must(xData, []int{2, 3, 2}, true)
	defer x.Close()

	// IndexSelect with repeated index along axis 1.
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return Sum(IndexSelect(in[0], 1, []int{2, 0, 2}), 0, 1, 2)
	}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("IndexSelect GradCheck: %v", err)
	}

	// Gather along axis 1 with shape [2, 2, 2].
	gatherIdx := []int{2, 0, 1, 2, 0, 1, 2, 0}
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return Sum(Gather(in[0], 1, gatherIdx, []int{2, 2, 2}), 0, 1, 2)
	}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("Gather GradCheck: %v", err)
	}

	// ScatterAdd along axis 1 with overlapping destination indices.
	src := Must([]float32{0.5, -0.3, 1.2, 0.7, -0.8, 0.4, 0.9, -0.2}, []int{2, 2, 2}, true)
	defer src.Close()
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return Sum(ScatterAdd(in[0], 1, gatherIdx, in[1]), 0, 1, 2)
	}, []*Tensor{x, src}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("ScatterAdd GradCheck: %v", err)
	}

	if !cuda.Available() {
		return
	}

	checkCUDA := func(name string, run func(dev tensor.Device) ([]float32, []float32)) {
		t.Run("cuda_"+name, func(t *testing.T) {
			ctx, err := NewCUDAContext()
			if err != nil {
				t.Fatal(err)
			}
			defer ctx.Close()
			wantY, wantG := run(tensor.CPU)
			gotY, gotG := run(tensor.CUDA)
			for i := range wantY {
				if math.Abs(float64(gotY[i]-wantY[i])) > 1e-4 {
					t.Fatalf("%s out[%d]=%v want %v", name, i, gotY[i], wantY[i])
				}
			}
			for i := range wantG {
				if math.Abs(float64(gotG[i]-wantG[i])) > 1e-4 {
					t.Fatalf("%s grad[%d]=%v want %v", name, i, gotG[i], wantG[i])
				}
			}
		})
	}
	checkCUDA("IndexSelect", func(dev tensor.Device) ([]float32, []float32) {
		a, _ := New(xData, []int{2, 3, 2}, dev, true)
		defer a.Close()
		y := IndexSelect(a, 1, []int{2, 0, 2})
		yv, _ := y.ToHost()
		l := Sum(y, 0, 1, 2)
		_ = l.Backward()
		gv, _ := a.GradToHost()
		l.ReleaseGraph()
		return yv, gv
	})
	checkCUDA("Gather", func(dev tensor.Device) ([]float32, []float32) {
		a, _ := New(xData, []int{2, 3, 2}, dev, true)
		defer a.Close()
		y := Gather(a, 1, gatherIdx, []int{2, 2, 2})
		yv, _ := y.ToHost()
		l := Sum(y, 0, 1, 2)
		_ = l.Backward()
		gv, _ := a.GradToHost()
		l.ReleaseGraph()
		return yv, gv
	})
	checkCUDA("ScatterAdd", func(dev tensor.Device) ([]float32, []float32) {
		a, _ := New(xData, []int{2, 3, 2}, dev, true)
		s, _ := New([]float32{0.5, -0.3, 1.2, 0.7, -0.8, 0.4, 0.9, -0.2}, []int{2, 2, 2}, dev, true)
		defer a.Close()
		defer s.Close()
		y := ScatterAdd(a, 1, gatherIdx, s)
		yv, _ := y.ToHost()
		l := Sum(y, 0, 1, 2)
		_ = l.Backward()
		gv, _ := s.GradToHost()
		l.ReleaseGraph()
		return yv, gv
	})
}

func TestCrossEntropyLabelSmoothingGradCheckAndCUDA(t *testing.T) {
	logitsData := []float32{
		1.2, -0.5, 0.3, 0.8, -1.1, 0.4, 2.0, -0.2, 0.1,
		-0.4, 0.9, 1.5, -0.7, 0.2, 0.6, -1.3, 0.5, 0.3,
		0.2, 0.1, -0.8, 1.1, 0.4, -0.3, 0.7, 1.4, -0.5,
	}
	targets := []int{6, -100, 3}
	x := Must(logitsData, []int{3, 9}, true)
	defer x.Close()

	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return CrossEntropyWithLabelSmoothing(in[0], targets, -100, 0.15)
	}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("CrossEntropyWithLabelSmoothing GradCheck: %v", err)
	}

	if !cuda.Available() {
		return
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()

	xc, _ := New(logitsData, []int{3, 9}, tensor.CPU, true)
	defer xc.Close()
	lc := CrossEntropyWithLabelSmoothing(xc, targets, -100, 0.15)
	wantL, _ := lc.ToHost()
	_ = lc.Backward()
	wantG, _ := xc.GradToHost()
	lc.ReleaseGraph()

	xg, _ := New(logitsData, []int{3, 9}, tensor.CUDA, true)
	defer xg.Close()
	lg := CrossEntropyWithLabelSmoothing(xg, targets, -100, 0.15)
	gotL, _ := lg.ToHost()
	_ = lg.Backward()
	gotG, _ := xg.GradToHost()
	lg.ReleaseGraph()

	if math.Abs(float64(gotL[0]-wantL[0])) > 1e-4 {
		t.Fatalf("loss: got %v, want %v", gotL[0], wantL[0])
	}
	for i := range wantG {
		if math.Abs(float64(gotG[i]-wantG[i])) > 1e-4 {
			t.Fatalf("grad[%d]: got %v, want %v", i, gotG[i], wantG[i])
		}
	}
}
