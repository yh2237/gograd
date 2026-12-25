package autograd

import (
	"math"
	"reflect"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func dtypePanics(t *testing.T, fn func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic")
		}
	}()
	fn()
}

func TestDTypeConstants(t *testing.T) {
	if Float32 != "float32" || Float64 != "float64" || Int32 != "int32" || Int64 != "int64" || Bool != "bool" {
		t.Fatalf("unexpected dtypes: %q %q %q %q %q", Float32, Float64, Int32, Int64, Bool)
	}
}

func TestIntTensorOps(t *testing.T) {
	src := []int64{1, 2, 3, 4, 5, 6}
	x, err := NewInt64(src, []int{2, 3})
	if err != nil {
		t.Fatal(err)
	}
	src[0] = 99
	if x.DType != Int64 || x.Numel() != 6 || !reflect.DeepEqual(x.Shape, []int{2, 3}) || !reflect.DeepEqual(x.Strides, []int{3, 1}) {
		t.Fatalf("unexpected int tensor metadata: dtype=%s numel=%d shape=%v strides=%v", x.DType, x.Numel(), x.Shape, x.Strides)
	}
	if want := []int{1, 2, 3, 4, 5, 6}; !reflect.DeepEqual(x.ToInts(), want) {
		t.Fatalf("ToInts=%v want %v", x.ToInts(), want)
	}

	x32, err := NewInt32([]int32{-2, 0, 7}, []int{3})
	if err != nil {
		t.Fatal(err)
	}
	if x32.DType != Int32 || !reflect.DeepEqual(x32.Data, []int64{-2, 0, 7}) || !reflect.DeepEqual(x32.ToInts(), []int{-2, 0, 7}) {
		t.Fatalf("unexpected int32 tensor: dtype=%s data=%v", x32.DType, x32.Data)
	}

	for _, tc := range []struct {
		name  string
		start int64
		end   int64
		step  int64
		want  []int64
	}{
		{"positive", 0, 5, 2, []int64{0, 2, 4}},
		{"negative", 5, 0, -2, []int64{5, 3, 1}},
		{"emptyPositive", 0, 5, -1, nil},
		{"emptyNegative", 5, 0, 2, nil},
		{"unit", 1, 5, 1, []int64{1, 2, 3, 4}},
	} {
		got, err := ArangeInt(tc.start, tc.end, tc.step)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if got.DType != Int64 || !reflect.DeepEqual(got.Data, tc.want) || !reflect.DeepEqual(got.Shape, []int{len(tc.want)}) {
			t.Fatalf("%s: data=%v shape=%v dtype=%s", tc.name, got.Data, got.Shape, got.DType)
		}
	}
	if _, err := ArangeInt(0, 5, 0); err == nil {
		t.Fatal("expected zero step error")
	}

	r, err := x.Reshape(3, 2)
	if err != nil {
		t.Fatal(err)
	}
	if r.DType != Int64 || !reflect.DeepEqual(r.Shape, []int{3, 2}) || !reflect.DeepEqual(r.Strides, []int{2, 1}) || !reflect.DeepEqual(r.Data, x.Data) {
		t.Fatalf("unexpected reshape: %+v", r)
	}
	r32, err := x32.Reshape(3)
	if err != nil {
		t.Fatal(err)
	}
	if r32.DType != Int32 || !reflect.DeepEqual(r32.Data, x32.Data) {
		t.Fatalf("reshape lost dtype: %+v", r32)
	}
	if _, err := x.Reshape(4); err == nil {
		t.Fatal("expected reshape size error")
	}
	if got, err := x.Reshape(-1, 2); err != nil {
		t.Fatal(err)
	} else if !reflect.DeepEqual(got.Shape, []int{3, 2}) {
		t.Fatalf("Reshape(-1, 2) shape = %v, want [3 2]", got.Shape)
	}
	if _, err := x.Reshape(-1, -1); err == nil {
		t.Fatal("expected multiple -1 reshape error")
	}
	if _, err := x.Reshape(-2, 2); err == nil {
		t.Fatal("expected reshape negative shape error")
	}
	if _, err := NewInt64([]int64{1, 2}, []int{3}); err == nil {
		t.Fatal("expected shape/data mismatch error")
	}
	if _, err := NewInt32([]int32{1, 2}, []int{-1, 2}); err == nil {
		t.Fatal("expected negative shape error")
	}

	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		f, err := x.ToFloat32(device)
		if err != nil {
			t.Fatal(err)
		}
		defer f.ReleaseGraph()
		if f.DType != Float32 || f.Device != device || !reflect.DeepEqual(f.Shape, x.Shape) {
			t.Fatalf("unexpected float tensor: dtype=%s device=%s shape=%v", f.DType, f.Device, f.Shape)
		}
		got := conv2dHost(t, f, false)
		want := []float32{1, 2, 3, 4, 5, 6}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("ToFloat32=%v want %v", got, want)
		}
	})
}

func TestBoolTensorOps(t *testing.T) {
	a, err := NewBool([]bool{true, false, true, true}, []int{2, 2})
	if err != nil {
		t.Fatal(err)
	}
	b, err := NewBool([]bool{true, true, false, true}, []int{2, 2})
	if err != nil {
		t.Fatal(err)
	}
	if a.DType != Bool || a.Numel() != 4 || !reflect.DeepEqual(a.Shape, []int{2, 2}) || !reflect.DeepEqual(a.Strides, []int{2, 1}) {
		t.Fatalf("unexpected bool metadata: %+v", a)
	}
	if got, want := a.Not().Data, []bool{false, true, false, false}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Not=%v want %v", got, want)
	}
	if got, want := a.And(b).Data, []bool{true, false, false, true}; !reflect.DeepEqual(got, want) {
		t.Fatalf("And=%v want %v", got, want)
	}
	if got, want := a.Or(b).Data, []bool{true, true, true, true}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Or=%v want %v", got, want)
	}
	if !a.Any() || a.All() {
		t.Fatalf("Any=%v All=%v", a.Any(), a.All())
	}
	if got, want := a.Not().Not().Data, a.Data; !reflect.DeepEqual(got, want) {
		t.Fatalf("double Not=%v want %v", got, want)
	}
	empty, err := NewBool(nil, []int{0})
	if err != nil {
		t.Fatal(err)
	}
	if empty.Any() || !empty.All() {
		t.Fatalf("empty Any=%v All=%v", empty.Any(), empty.All())
	}
	other, err := NewBool([]bool{true}, []int{1})
	if err != nil {
		t.Fatal(err)
	}
	dtypePanics(t, func() { a.And(other) })
	dtypePanics(t, func() { a.Or(other) })
	if _, err := NewBool([]bool{true}, []int{2}); err == nil {
		t.Fatal("expected shape/data mismatch error")
	}
	if _, err := NewBool([]bool{true}, []int{-1}); err == nil {
		t.Fatal("expected negative shape error")
	}

	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		f, err := a.ToFloat32(device)
		if err != nil {
			t.Fatal(err)
		}
		defer f.ReleaseGraph()
		if f.DType != Float32 || f.Device != device || !reflect.DeepEqual(f.Shape, a.Shape) {
			t.Fatalf("unexpected float tensor: dtype=%s device=%s shape=%v", f.DType, f.Device, f.Shape)
		}
		got := conv2dHost(t, f, false)
		want := []float32{1, 0, 1, 1}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("ToFloat32=%v want %v", got, want)
		}
	})
}

func TestCompareTensorOps(t *testing.T) {
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		av := []float32{1, 2, 3, 4, 5}
		bv := []float32{1, 3, 2, 4, 6}
		a := conv2dTestTensor(t, av, []int{len(av)}, device, false)
		b := conv2dTestTensor(t, bv, []int{len(bv)}, device, false)
		cases := []struct {
			name string
			got  *BoolTensor
			want []bool
		}{
			{"Eq", Eq(a, b), []bool{true, false, false, true, false}},
			{"Gt", Gt(a, b), []bool{false, false, true, false, false}},
			{"Lt", Lt(a, b), []bool{false, true, false, false, true}},
			{"Ge", Ge(a, b), []bool{true, false, true, true, false}},
			{"Le", Le(a, b), []bool{true, true, false, true, true}},
			{"Ne", Ne(a, b), []bool{false, true, true, false, true}},
		}
		for _, tc := range cases {
			if tc.got.DType != Bool || !reflect.DeepEqual(tc.got.Shape, a.Shape) {
				t.Fatalf("%s metadata: dtype=%s shape=%v", tc.name, tc.got.DType, tc.got.Shape)
			}
			if !reflect.DeepEqual(tc.got.Data, tc.want) {
				t.Fatalf("%s=%v want %v", tc.name, tc.got.Data, tc.want)
			}
		}
		short := conv2dTestTensor(t, []float32{1, 2, 3}, []int{3}, device, false)
		dtypePanics(t, func() { Eq(a, short) })

		x := conv2dTestTensor(t, []float32{-1, 0, 1, 2}, []int{4}, device, true)
		y := conv2dTestTensor(t, []float32{10, 20, 30, 40}, []int{4}, device, true)
		threshold := conv2dTestTensor(t, []float32{0, 0, 0, 1.5}, []int{4}, device, false)
		cond := Gt(x, threshold)
		out := WhereTensor(cond, x, y)
		got := conv2dHost(t, out, false)
		if want := []float32{10, 20, 1, 2}; !reflect.DeepEqual(got, want) {
			t.Fatalf("WhereTensor=%v want %v", got, want)
		}
		loss := SumAll(out)
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		gx, gy := conv2dHost(t, x, true), conv2dHost(t, y, true)
		if want := []float32{0, 0, 1, 1}; !reflect.DeepEqual(gx, want) {
			t.Fatalf("WhereTensor grad x=%v want %v", gx, want)
		}
		if want := []float32{1, 1, 0, 0}; !reflect.DeepEqual(gy, want) {
			t.Fatalf("WhereTensor grad y=%v want %v", gy, want)
		}
		loss.ReleaseGraph()

		z := conv2dTestTensor(t, []float32{1, 2, 3, 4}, []int{4}, device, true)
		mask := compareTensor(z, threshold, func(p, q float32) bool { return p < 3 })
		filled := MaskedFillTensor(z, mask, -1)
		gotFill := conv2dHost(t, filled, false)
		if want := []float32{-1, -1, 3, 4}; !reflect.DeepEqual(gotFill, want) {
			t.Fatalf("MaskedFillTensor=%v want %v", gotFill, want)
		}
		lossFill := SumAll(filled)
		if err := lossFill.Backward(); err != nil {
			t.Fatal(err)
		}
		gz := conv2dHost(t, z, true)
		if want := []float32{0, 0, 1, 1}; !reflect.DeepEqual(gz, want) {
			t.Fatalf("MaskedFillTensor grad=%v want %v", gz, want)
		}
		lossFill.ReleaseGraph()
	})
}

func TestTensorIndexArgAndGather(t *testing.T) {
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		a := conv2dTestTensor(t, []float32{1, 5, 3, 2, 0, 4}, []int{2, 3}, device, false)
		amax := ArgMaxTensor(a, 1)
		amin := ArgMinTensor(a, -1)
		if amax.DType != Int64 || !reflect.DeepEqual(amax.Shape, []int{2}) || !reflect.DeepEqual(amax.Data, []int64{1, 2}) {
			t.Fatalf("ArgMaxTensor=%+v", amax)
		}
		if amin.DType != Int64 || !reflect.DeepEqual(amin.Shape, []int{2}) || !reflect.DeepEqual(amin.Data, []int64{0, 1}) {
			t.Fatalf("ArgMinTensor=%+v", amin)
		}

		g, err := NewInt64([]int64{2, 0, 1, 1}, []int{2, 2})
		if err != nil {
			t.Fatal(err)
		}
		x := conv2dTestTensor(t, []float32{0, 1, 2, 3, 4, 5}, []int{2, 3}, device, true)
		gathered := GatherTensor(x, 1, g)
		if !reflect.DeepEqual(gathered.Shape, []int{2, 2}) {
			t.Fatalf("GatherTensor shape=%v", gathered.Shape)
		}
		got := conv2dHost(t, gathered, false)
		if want := []float32{2, 0, 4, 4}; !reflect.DeepEqual(got, want) {
			t.Fatalf("GatherTensor=%v want %v", got, want)
		}
		loss := SumAll(gathered)
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		gx := conv2dHost(t, x, true)
		if want := []float32{1, 0, 1, 0, 2, 0}; !reflect.DeepEqual(gx, want) {
			t.Fatalf("GatherTensor grad=%v want %v", gx, want)
		}
		loss.ReleaseGraph()

		idx, err := NewInt64([]int64{2, 0, 2}, []int{3})
		if err != nil {
			t.Fatal(err)
		}
		y := conv2dTestTensor(t, []float32{1, 2, 3, 4, 5, 6}, []int{3, 2}, device, true)
		selected := IndexSelectTensor(y, 0, idx)
		gotSel := conv2dHost(t, selected, false)
		if want := []float32{5, 6, 1, 2, 5, 6}; !reflect.DeepEqual(gotSel, want) {
			t.Fatalf("IndexSelectTensor=%v want %v", gotSel, want)
		}
		lossSel := SumAll(selected)
		if err := lossSel.Backward(); err != nil {
			t.Fatal(err)
		}
		gy := conv2dHost(t, y, true)
		if want := []float32{1, 1, 0, 0, 2, 2}; !reflect.DeepEqual(gy, want) {
			t.Fatalf("IndexSelectTensor grad=%v want %v", gy, want)
		}
		lossSel.ReleaseGraph()

		w := conv2dTestTensor(t, []float32{1, 2, 3, 4, 5, 6}, []int{3, 2}, device, true)
		chained := IndexSelectTensor(w, 0, amax)
		gotChain := conv2dHost(t, chained, false)
		if want := []float32{3, 4, 5, 6}; !reflect.DeepEqual(gotChain, want) {
			t.Fatalf("argmax->IndexSelect=%v want %v", gotChain, want)
		}
		lossChain := SumAll(chained)
		if err := lossChain.Backward(); err != nil {
			t.Fatal(err)
		}
		gw := conv2dHost(t, w, true)
		if want := []float32{0, 0, 1, 1, 1, 1}; !reflect.DeepEqual(gw, want) {
			t.Fatalf("argmax->IndexSelect grad=%v want %v", gw, want)
		}
		lossChain.ReleaseGraph()
	})
}

func TestTensorIndexEmbeddingAndCrossEntropy(t *testing.T) {
	sinTestDevices(t, func(t *testing.T, device tensor.Device) {
		weights := make([]float32, 12)
		for i := range weights {
			weights[i] = float32(10 + i)
		}
		w := conv2dTestTensor(t, weights, []int{4, 3}, device, true)
		ids, err := NewInt64([]int64{2, 0, 2}, []int{3})
		if err != nil {
			t.Fatal(err)
		}
		embedded := EmbeddingTensor(w, ids)
		if !reflect.DeepEqual(embedded.Shape, []int{3, 3}) {
			t.Fatalf("EmbeddingTensor shape=%v", embedded.Shape)
		}
		got := conv2dHost(t, embedded, false)
		want := []float32{16, 17, 18, 10, 11, 12, 16, 17, 18}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("EmbeddingTensor=%v want %v", got, want)
		}
		loss := SumAll(embedded)
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		gw := conv2dHost(t, w, true)
		wantGrad := []float32{1, 1, 1, 0, 0, 0, 2, 2, 2, 0, 0, 0}
		if !reflect.DeepEqual(gw, wantGrad) {
			t.Fatalf("EmbeddingTensor grad=%v want %v", gw, wantGrad)
		}
		loss.ReleaseGraph()

		logits := conv2dTestTensor(t, []float32{1, 2, 3, 1, 0, 0}, []int{2, 3}, device, true)
		targets, err := NewInt64([]int64{2, 0}, []int{2})
		if err != nil {
			t.Fatal(err)
		}
		ce := CrossEntropyTensor(logits, targets, -100)
		gotLoss := conv2dHost(t, ce, false)
		l0 := math.Log(math.Exp(-2) + math.Exp(-1) + 1)
		l1 := math.Log(1 + 2/math.E)
		wantLoss := float32((l0 + l1) / 2)
		if math.Abs(float64(gotLoss[0]-wantLoss)) > 1e-5 {
			t.Fatalf("CrossEntropyTensor=%g want %g", gotLoss[0], wantLoss)
		}
		if err := ce.Backward(); err != nil {
			t.Fatal(err)
		}
		gl := conv2dHost(t, logits, true)
		s0 := math.Exp(-2) + math.Exp(-1) + 1
		s1 := 1 + 2/math.E
		wantGradL := []float32{
			float32(math.Exp(-2) / s0 / 2), float32(math.Exp(-1) / s0 / 2), float32((1/s0 - 1) / 2),
			float32((1/s1 - 1) / 2), float32(math.Exp(-1) / s1 / 2), float32(math.Exp(-1) / s1 / 2),
		}
		for i := range wantGradL {
			if math.Abs(float64(gl[i]-wantGradL[i])) > 1e-5 {
				t.Fatalf("CrossEntropyTensor grad[%d]=%g want %g (all %v)", i, gl[i], wantGradL[i], gl)
			}
		}
		ce.ReleaseGraph()

		logits2 := conv2dTestTensor(t, []float32{1, 2, 3, 1, 0, 0}, []int{2, 3}, device, true)
		ceIgnored := CrossEntropyTensor(logits2, targets, 2)
		gotIgnored := conv2dHost(t, ceIgnored, false)
		wantIgnored := float32(math.Log(1 + 2/math.E))
		if math.Abs(float64(gotIgnored[0]-wantIgnored)) > 1e-5 {
			t.Fatalf("ignored CrossEntropyTensor=%g want %g", gotIgnored[0], wantIgnored)
		}
		if err := ceIgnored.Backward(); err != nil {
			t.Fatal(err)
		}
		gl2 := conv2dHost(t, logits2, true)
		for i := 0; i < 3; i++ {
			if gl2[i] != 0 {
				t.Fatalf("ignored row grad[%d]=%g want 0", i, gl2[i])
			}
		}
		wantRow := []float32{float32(1/s1 - 1), float32(math.Exp(-1) / s1), float32(math.Exp(-1) / s1)}
		for i := 0; i < 3; i++ {
			if math.Abs(float64(gl2[3+i]-wantRow[i])) > 1e-5 {
				t.Fatalf("kept row grad[%d]=%g want %g", i, gl2[3+i], wantRow[i])
			}
		}
		ceIgnored.ReleaseGraph()
	})
}
