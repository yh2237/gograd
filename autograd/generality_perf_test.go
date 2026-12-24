package autograd

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func mustCPU(v *Tensor, err error) *Tensor {
	if err != nil {
		panic(err)
	}
	return v
}

func TestSqueezeAxisAndAllReduce(t *testing.T) {
	x := mustCPU(New([]float32{1, 2, 3, 4}, []int{1, 2, 1, 2}, tensor.CPU, true))
	defer x.Close()

	s0 := SqueezeAxis(x, 0)
	if !slices.Equal(s0.Shape, []int{2, 1, 2}) {
		t.Fatalf("SqueezeAxis(0) shape = %v", s0.Shape)
	}
	sNeg := SqueezeAxis(s0, -2)
	if !slices.Equal(sNeg.Shape, []int{2, 2}) {
		t.Fatalf("SqueezeAxis(-2) shape = %v", sNeg.Shape)
	}
	sNoop := SqueezeAxis(sNeg, 1)
	if !slices.Equal(sNoop.Shape, []int{2, 2}) {
		t.Fatalf("SqueezeAxis(non-1) shape = %v", sNoop.Shape)
	}

	sum := SumAll(sNoop)
	defer sum.ReleaseGraph()
	if len(sum.Shape) != 0 || math.Abs(float64(sum.Data[0]-10)) > 1e-6 {
		t.Fatalf("SumAll = %v (shape %v)", sum.Data, sum.Shape)
	}
	if err := sum.Backward(); err != nil {
		t.Fatal(err)
	}
	for i, g := range x.Grad {
		if math.Abs(float64(g-1)) > 1e-6 {
			t.Fatalf("SumAll grad[%d] = %v", i, g)
		}
	}

	x2 := mustCPU(New([]float32{2, 4, 6, 8}, []int{2, 2}, tensor.CPU, true))
	defer x2.Close()
	m := MeanAll(x2)
	defer m.ReleaseGraph()
	if len(m.Shape) != 0 || math.Abs(float64(m.Data[0]-5)) > 1e-6 {
		t.Fatalf("MeanAll = %v", m.Data)
	}
	if err := m.Backward(); err != nil {
		t.Fatal(err)
	}
	for i, g := range x2.Grad {
		if math.Abs(float64(g-0.25)) > 1e-6 {
			t.Fatalf("MeanAll grad[%d] = %v", i, g)
		}
	}
}

func TestBiasGELUAndBiasResidualCPU(t *testing.T) {
	rows, cols := 5, 19
	xData := make([]float32, rows*cols)
	bData := make([]float32, cols)
	rData := make([]float32, rows*cols)
	for i := range xData {
		xData[i] = float32((i%11)-5) * 0.25
		rData[i] = float32((i%7)-3) * 0.3
	}
	for j := range bData {
		bData[j] = float32((j%5)-2) * 0.2
	}

	x1 := mustCPU(New(xData, []int{rows, cols}, tensor.CPU, true))
	b1 := mustCPU(New(bData, []int{cols}, tensor.CPU, true))
	defer x1.Close()
	defer b1.Close()
	y1 := BiasGELU(x1, b1)
	l1 := SumAll(Mul(y1, y1))
	defer l1.ReleaseGraph()
	if err := l1.Backward(); err != nil {
		t.Fatal(err)
	}

	x2 := mustCPU(New(xData, []int{rows, cols}, tensor.CPU, true))
	b2 := mustCPU(New(bData, []int{cols}, tensor.CPU, true))
	defer x2.Close()
	defer b2.Close()
	y2 := GELU(Add(x2, b2), false)
	l2 := SumAll(Mul(y2, y2))
	defer l2.ReleaseGraph()
	if err := l2.Backward(); err != nil {
		t.Fatal(err)
	}

	for i := range y1.Data {
		if math.Abs(float64(y1.Data[i]-y2.Data[i])) > 1e-4 {
			t.Fatalf("BiasGELU fwd[%d]: got %v want %v", i, y1.Data[i], y2.Data[i])
		}
		if math.Abs(float64(x1.Grad[i]-x2.Grad[i])) > 1e-4 {
			t.Fatalf("BiasGELU dx[%d]: got %v want %v", i, x1.Grad[i], x2.Grad[i])
		}
	}
	for j := range b1.Grad {
		if math.Abs(float64(b1.Grad[j]-b2.Grad[j])) > 1e-4 {
			t.Fatalf("BiasGELU db[%d]: got %v want %v", j, b1.Grad[j], b2.Grad[j])
		}
	}

	xr1 := mustCPU(New(xData, []int{rows, cols}, tensor.CPU, true))
	br1 := mustCPU(New(bData, []int{cols}, tensor.CPU, true))
	rr1 := mustCPU(New(rData, []int{rows, cols}, tensor.CPU, true))
	defer xr1.Close()
	defer br1.Close()
	defer rr1.Close()
	yr1 := BiasResidual(xr1, br1, rr1)
	lr1 := SumAll(Mul(yr1, yr1))
	defer lr1.ReleaseGraph()
	if err := lr1.Backward(); err != nil {
		t.Fatal(err)
	}

	xr2 := mustCPU(New(xData, []int{rows, cols}, tensor.CPU, true))
	br2 := mustCPU(New(bData, []int{cols}, tensor.CPU, true))
	rr2 := mustCPU(New(rData, []int{rows, cols}, tensor.CPU, true))
	defer xr2.Close()
	defer br2.Close()
	defer rr2.Close()
	yr2 := Add(Add(xr2, br2), rr2)
	lr2 := SumAll(Mul(yr2, yr2))
	defer lr2.ReleaseGraph()
	if err := lr2.Backward(); err != nil {
		t.Fatal(err)
	}

	for i := range yr1.Data {
		if math.Abs(float64(yr1.Data[i]-yr2.Data[i])) > 1e-5 {
			t.Fatalf("BiasResidual fwd[%d]: got %v want %v", i, yr1.Data[i], yr2.Data[i])
		}
		if math.Abs(float64(xr1.Grad[i]-xr2.Grad[i])) > 1e-5 {
			t.Fatalf("BiasResidual dx[%d]: got %v want %v", i, xr1.Grad[i], xr2.Grad[i])
		}
		if math.Abs(float64(rr1.Grad[i]-rr2.Grad[i])) > 1e-5 {
			t.Fatalf("BiasResidual dr[%d]: got %v want %v", i, rr1.Grad[i], rr2.Grad[i])
		}
	}
	for j := range br1.Grad {
		if math.Abs(float64(br1.Grad[j]-br2.Grad[j])) > 1e-5 {
			t.Fatalf("BiasResidual db[%d]: got %v want %v", j, br1.Grad[j], br2.Grad[j])
		}
	}
}

func TestLoadSafeTensorsNonStrictAndAdamWOptions(t *testing.T) {
	w1 := mustCPU(New([]float32{1, 2, 3, 4}, []int{2, 2}, tensor.CPU, true))
	extra := mustCPU(New([]float32{9, 8}, []int{2}, tensor.CPU, true))
	defer w1.Close()
	defer extra.Close()
	src := &Module{Parameters: []Parameter{{Name: "w1", Value: w1}, {Name: "extra", Value: extra}}}

	path := filepath.Join(t.TempDir(), "partial.safetensors")
	if err := src.SaveSafeTensors(path); err != nil {
		t.Fatal(err)
	}

	dw1 := mustCPU(Zeros([]int{2, 2}, tensor.CPU, true))
	missing := mustCPU(Ones([]int{3}, tensor.CPU, true))
	defer dw1.Close()
	defer missing.Close()
	dst := &Module{Parameters: []Parameter{{Name: "w1", Value: dw1}, {Name: "missing", Value: missing}}}

	if err := dst.LoadSafeTensors(path); err == nil {
		t.Fatal("strict LoadSafeTensors should fail on mismatched keys")
	}
	res, err := dst.LoadSafeTensorsWithOptions(path, LoadSafeTensorsOptions{Strict: false})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(res.MissingKeys, []string{"missing"}) {
		t.Fatalf("MissingKeys = %v", res.MissingKeys)
	}
	if !slices.Equal(res.UnexpectedKeys, []string{"extra"}) {
		t.Fatalf("UnexpectedKeys = %v", res.UnexpectedKeys)
	}
	if !slices.Equal(dw1.Data, []float32{1, 2, 3, 4}) {
		t.Fatalf("w1 data = %v", dw1.Data)
	}

	opt := NewAdamWWithOptions(dst.NamedParameters(), AdamWOptions{
		LR:          1e-2,
		Beta1:       0.8,
		Beta2:       0.95,
		Eps:         1e-6,
		WeightDecay: 0.05,
	})
	defer opt.Close()
	if opt.LR != 1e-2 || opt.Beta1 != 0.8 || opt.Beta2 != 0.95 || opt.Eps != 1e-6 {
		t.Fatalf("unexpected AdamW options: %+v", opt)
	}
}
