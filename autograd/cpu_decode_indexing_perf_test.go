package autograd

import (
	"math"
	"slices"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func perfClose(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s length %d != %d", name, len(got), len(want))
	}
	for i, v := range got {
		if diff := math.Abs(float64(v - want[i])); diff > tol {
			t.Fatalf("%s[%d]=%.9g want %.9g (diff %.9g > %.9g)", name, i, v, want[i], diff, tol)
		}
	}
}

func ropeReference(xData []float32, shape []int, theta float64, offset int) []float32 {
	b, h, seq, dim := shape[0], shape[1], shape[2], shape[3]
	half := dim / 2
	invFreq := make([]float64, half)
	for d := 0; d < half; d++ {
		invFreq[d] = 1 / math.Pow(theta, float64(2*d)/float64(dim))
	}
	out := make([]float32, len(xData))
	for bi := 0; bi < b; bi++ {
		for hi := 0; hi < h; hi++ {
			for pos := 0; pos < seq; pos++ {
				base := ((bi*h+hi)*seq + pos) * dim
				for d := 0; d < half; d++ {
					s, c := math.Sincos(float64(pos+offset) * invFreq[d])
					c32, s32 := float32(c), float32(s)
					x0, x1 := xData[base+d], xData[base+half+d]
					out[base+d] = x0*c32 - x1*s32
					out[base+half+d] = x1*c32 + x0*s32
				}
			}
		}
	}
	return out
}

func TestCPUDecodeIndexingPerfRoPEIncrementalOffsets(t *testing.T) {
	const half = 8
	dim := 2 * half
	xData := make([]float32, 1*2*1*dim)
	for i := range xData {
		xData[i] = float32(math.Sin(float64(i)*0.37)) * 0.8
	}
	x, err := New(xData, []int{1, 2, 1, dim}, tensor.CPU, false)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()

	for _, theta := range []float64{10000, 160000} {
		for offset := 0; offset <= 128; offset++ {
			y := RotaryHalfWithOffset(x, theta, offset)
			got, err := y.ToHost()
			if err != nil {
				t.Fatal(err)
			}
			perfClose(t, "rope incremental", got, ropeReference(xData, x.Shape, theta, offset), 1e-5)
			y.ReleaseGraph()
		}
	}

	seqData := make([]float32, 1*2*130*dim)
	for i := range seqData {
		seqData[i] = float32(math.Cos(float64(i)*0.19)) * 0.6
	}
	xSeq, err := New(seqData, []int{1, 2, 130, dim}, tensor.CPU, false)
	if err != nil {
		t.Fatal(err)
	}
	defer xSeq.Close()
	ySeq := RotaryHalfWithOffset(xSeq, 10000, 0)
	gotSeq, err := ySeq.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	perfClose(t, "rope long seq", gotSeq, ropeReference(seqData, xSeq.Shape, 10000, 0), 1e-5)
	ySeq.ReleaseGraph()

	fallbackOffset := maxRopePositions + 7
	yFallback := RotaryHalfWithOffset(x, 10000, fallbackOffset)
	gotFallback, err := yFallback.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	perfClose(t, "rope fallback offset", gotFallback, ropeReference(xData, x.Shape, 10000, fallbackOffset), 1e-5)
	yFallback.ReleaseGraph()

	fbData := []float32{
		0.3, -0.7, 1.1, 0.2, -0.4, 0.9, -0.5, 0.8, 0.1, -0.6, 0.4, 0.7, -0.2, 0.5, -0.9, 0.6,
		0.3, -0.7, 1.1, 0.2, -0.4, 0.9, -0.5, 0.8, 0.1, -0.6, 0.4, 0.7, -0.2, 0.5, -0.9, 0.6,
	}
	fb, err := New(fbData, []int{1, 1, 2, dim}, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	defer fb.Close()
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return SumAll(RotaryHalfWithOffset(in[0], 10000, fallbackOffset))
	}, []*Tensor{fb}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("RoPE fallback GradCheck: %v", err)
	}
}

func TestCPUDecodeIndexingPerfGQACacheGrow(t *testing.T) {
	const batch, kvHeads, headDim = 2, 2, 3
	const steps = 33
	cache := &KVCache{}
	defer cache.Close()
	tokenData := make([][]float32, steps)
	for step := 0; step < steps; step++ {
		kData := make([]float32, batch*kvHeads*headDim)
		vData := make([]float32, batch*kvHeads*headDim)
		for i := range kData {
			kData[i] = float32(math.Sin(float64(step*17+i))) * 0.5
			vData[i] = float32(math.Cos(float64(step*11+i))) * 0.4
		}
		k, err := New(kData, []int{batch, kvHeads, 1, headDim}, tensor.CPU, false)
		if err != nil {
			t.Fatal(err)
		}
		v, err := New(vData, []int{batch, kvHeads, 1, headDim}, tensor.CPU, false)
		if err != nil {
			t.Fatal(err)
		}
		ck, cv := cache.Append(k, v)
		if !slices.Equal(ck.Shape, []int{batch, kvHeads, step + 1, headDim}) ||
			!slices.Equal(cv.Shape, []int{batch, kvHeads, step + 1, headDim}) {
			t.Fatalf("step %d: shapes K=%v V=%v", step, ck.Shape, cv.Shape)
		}
		gotK, err := ck.ToHost()
		if err != nil {
			t.Fatal(err)
		}
		gotV, err := cv.ToHost()
		if err != nil {
			t.Fatal(err)
		}
		n := batch * kvHeads * (step + 1) * headDim
		wantK := make([]float32, n)
		wantV := make([]float32, n)
		tokenData[step] = append(append([]float32(nil), kData...), vData...)
		for bh := 0; bh < batch*kvHeads; bh++ {
			for pos := 0; pos <= step; pos++ {
				dst := (bh*(step+1) + pos) * headDim
				td := tokenData[pos]
				copy(wantK[dst:dst+headDim], td[bh*headDim:(bh+1)*headDim])
				vOff := batch * kvHeads * headDim
				copy(wantV[dst:dst+headDim], td[vOff+bh*headDim:vOff+(bh+1)*headDim])
			}
		}
		if !slices.Equal(gotK, wantK) || !slices.Equal(gotV, wantV) {
			t.Fatalf("step %d: KV cache content mismatch", step)
		}
		k.Close()
		v.Close()
	}

	single := &KVCache{}
	defer single.Close()
	for step := 0; step < 5; step++ {
		data := make([]float32, headDim)
		for i := range data {
			data[i] = float32(step+i) * 0.25
		}
		k, err := New(data, []int{1, 1, 1, headDim}, tensor.CPU, false)
		if err != nil {
			t.Fatal(err)
		}
		v, err := New(data, []int{1, 1, 1, headDim}, tensor.CPU, false)
		if err != nil {
			t.Fatal(err)
		}
		ck, cv := single.Append(k, v)
		if !ck.IsContiguous() || !cv.IsContiguous() {
			t.Fatalf("step %d: b=h=1 cache view not contiguous (K strides=%v V strides=%v)", step, ck.Strides, cv.Strides)
		}
		k.Close()
		v.Close()
	}

	gqa, err := NewGroupedQueryAttention(16, 4, 2, tensor.CPU)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		for _, l := range []*LinearLayer{gqa.QProj, gqa.KProj, gqa.VProj, gqa.OutProj} {
			l.Weight.Close()
			l.Bias.Close()
		}
	}()
	gqa.UseRoPE = true
	const seq = 17
	inData := make([]float32, seq*16)
	for i := range inData {
		inData[i] = float32(math.Sin(float64(i)*0.23)) * 0.3
	}
	fullIn, err := New(inData, []int{1, seq, 16}, tensor.CPU, false)
	if err != nil {
		t.Fatal(err)
	}
	defer fullIn.Close()
	mask, err := CausalMask(seq, tensor.CPU)
	if err != nil {
		t.Fatal(err)
	}
	defer mask.Close()
	fullOut := gqa.Forward(fullIn, mask, nil)
	wantFull, err := fullOut.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	fullOut.ReleaseGraph()

	decodeCache := &KVCache{}
	var stepOut []float32
	NoGrad(func() {
		for pos := 0; pos < seq; pos++ {
			tok, err := New(inData[pos*16:(pos+1)*16], []int{1, 1, 16}, tensor.CPU, false)
			if err != nil {
				t.Fatal(err)
			}
			out := gqa.Forward(tok, nil, decodeCache)
			vals, err := out.ToHost()
			if err != nil {
				t.Fatal(err)
			}
			stepOut = append(stepOut, vals...)
			out.ReleaseGraph()
			tok.Close()
		}
	})
	decodeCache.Close()
	if decodeCache.SeqLen() != 0 {
		t.Fatalf("cache SeqLen after Close = %d", decodeCache.SeqLen())
	}
	if len(stepOut) != len(wantFull) {
		t.Fatalf("decode len %d != full len %d", len(stepOut), len(wantFull))
	}
	perfClose(t, "gqa decode parity", stepOut, wantFull, 1e-4)
}

func TestCPUDecodeIndexingPerfGatherScatterInner(t *testing.T) {
	const outer, dim, inner, k = 2, 3, 8, 2
	shape := []int{outer, dim, inner}
	indexShape := []int{outer, k, inner}
	n := outer * k * inner
	xData := make([]float32, outer*dim*inner)
	for i := range xData {
		xData[i] = float32(i+1) * 0.125
	}
	srcData := make([]float32, n)
	for i := range srcData {
		srcData[i] = float32((i%9)-4) * 0.2
	}
	indices := make([]int, n)
	for o := 0; o < outer; o++ {
		for p := 0; p < k; p++ {
			base := (o*k + p) * inner
			switch {
			case o == 0 && p == 0:
				for in := 0; in < inner; in++ {
					indices[base+in] = 2
				}
			case o == 1 && p == 0:
				for in := 0; in < inner; in++ {
					if in < inner/2 {
						indices[base+in] = 1
					} else {
						indices[base+in] = 0
					}
				}
			default:
				for in := 0; in < inner; in++ {
					indices[base+in] = (o + p + in) % dim
				}
			}
		}
	}

	wantGather := make([]float32, n)
	wantScatter := append([]float32(nil), xData...)
	for o := 0; o < outer; o++ {
		for p := 0; p < k; p++ {
			for in := 0; in < inner; in++ {
				pos := (o*k+p)*inner + in
				id := indices[pos]
				wantGather[pos] = xData[(o*dim+id)*inner+in]
				wantScatter[(o*dim+id)*inner+in] += srcData[pos]
			}
		}
	}

	x, err := New(xData, shape, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	src, err := New(srcData, indexShape, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()

	yGather := Gather(x, 1, indices, indexShape)
	gotGather, err := yGather.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	perfClose(t, "gather inner forward", gotGather, wantGather, 1e-6)
	yGather.ReleaseGraph()

	yScatter := ScatterAdd(x, 1, indices, src)
	gotScatter, err := yScatter.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	perfClose(t, "scatter inner forward", gotScatter, wantScatter, 1e-6)
	yScatter.ReleaseGraph()

	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return SumAll(Gather(in[0], 1, indices, indexShape))
	}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("Gather inner GradCheck: %v", err)
	}
	if err := GradCheck(func(in ...*Tensor) *Tensor {
		return SumAll(ScatterAdd(in[0], 1, indices, in[1]))
	}, []*Tensor{x, src}, 1e-3, 1e-2, 1e-2); err != nil {
		t.Fatalf("ScatterAdd inner GradCheck: %v", err)
	}
}

func TestCPUDecodeIndexingPerfArgOpsParity(t *testing.T) {
	baseData := make([]float32, 3*4*5)
	for i := range baseData {
		baseData[i] = float32(math.Sin(float64(i)*1.37)) + float32(i%7)*0.003
	}
	base, err := New(baseData, []int{3, 4, 5}, tensor.CPU, false)
	if err != nil {
		t.Fatal(err)
	}
	defer base.Close()
	view := Transpose(base, 0, 2)
	if view.IsContiguous() {
		t.Fatal("transposed view unexpectedly contiguous")
	}
	viewData := make([]float32, 5*4*3)
	for i := 0; i < 5; i++ {
		for j := 0; j < 4; j++ {
			for k := 0; k < 3; k++ {
				viewData[(i*4+j)*3+k] = baseData[(k*4+j)*5+i]
			}
		}
	}
	contig, err := New(viewData, []int{5, 4, 3}, tensor.CPU, false)
	if err != nil {
		t.Fatal(err)
	}
	defer contig.Close()

	for _, axis := range []int{0, 1, 2, -1} {
		gi, gs := ArgMax(view, axis)
		wi, ws := ArgMax(contig, axis)
		if !slices.Equal(gi, wi) || !slices.Equal(gs, ws) {
			t.Fatalf("ArgMax axis %d mismatch: got %v %v want %v %v", axis, gi, gs, wi, ws)
		}
		gi, gs = ArgMin(view, axis)
		wi, ws = ArgMin(contig, axis)
		if !slices.Equal(gi, wi) || !slices.Equal(gs, ws) {
			t.Fatalf("ArgMin axis %d mismatch: got %v %v want %v %v", axis, gi, gs, wi, ws)
		}
		for _, largest := range []bool{true, false} {
			vy, vi := TopK(view, 2, axis, largest)
			wy, wi := TopK(contig, 2, axis, largest)
			if !slices.Equal(vi, wi) || !slices.Equal(vy.Shape, wy.Shape) {
				t.Fatalf("TopK axis %d largest=%v metadata mismatch", axis, largest)
			}
			vh, err := vy.ToHost()
			if err != nil {
				t.Fatal(err)
			}
			wh, err := wy.ToHost()
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(vh, wh) {
				t.Fatalf("TopK axis %d largest=%v values mismatch: got %v want %v", axis, largest, vh, wh)
			}
			vy.Close()
			wy.Close()
		}
		for _, desc := range []bool{false, true} {
			vi := ArgSort(view, axis, desc)
			wi := ArgSort(contig, axis, desc)
			if !slices.Equal(vi, wi) {
				t.Fatalf("ArgSort axis %d desc=%v mismatch: got %v want %v", axis, desc, vi, wi)
			}
		}
	}

	after, err := view.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(after, viewData) {
		t.Fatal("non-contiguous view corrupted after arg ops")
	}
}

func runWeightedPerf(t *testing.T, data []float32, shape []int, fn func(*Tensor) *Tensor) ([]float32, []float32) {
	t.Helper()
	x, err := New(data, shape, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	y := fn(x)
	yv, err := y.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	wData := make([]float32, y.Numel())
	for i := range wData {
		wData[i] = float32(math.Sin(float64(i)*0.71)) * 0.25
	}
	w, err := New(wData, y.Shape, tensor.CPU, false)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	loss := SumAll(Mul(y, w))
	if err := loss.Backward(); err != nil {
		t.Fatal(err)
	}
	gv, err := x.GradToHost()
	if err != nil {
		t.Fatal(err)
	}
	loss.ReleaseGraph()
	return yv, gv
}

func TestCPUDecodeIndexingPerfPoolInterpRepeat(t *testing.T) {
	xData := make([]float32, 2*2*7*8)
	for i := range xData {
		xData[i] = float32(math.Sin(float64(i)*0.31)) * 0.6
	}
	poolCases := []struct {
		name string
		fn   func(*Tensor) *Tensor
	}{
		{"max", func(x *Tensor) *Tensor {
			return MaxPool2d(x, MaxPool2dOptions{
				KernelSize: [2]int{3, 2}, Stride: [2]int{2, 1},
				Padding: [2]int{1, 1}, Dilation: [2]int{1, 2},
			})
		}},
		{"avg", func(x *Tensor) *Tensor {
			return AvgPool2d(x, AvgPool2dOptions{
				KernelSize: [2]int{3, 2}, Stride: [2]int{2, 1},
				Padding: [2]int{1, 1}, CeilMode: true, ExcludePad: true,
			})
		}},
		{"adaptive", func(x *Tensor) *Tensor { return AdaptiveAvgPool2d(x, [2]int{3, 4}) }},
	}
	for _, tc := range poolCases {
		t.Run("pool_"+tc.name, func(t *testing.T) {
			y1, g1 := runWeightedPerf(t, xData, []int{2, 2, 7, 8}, tc.fn)
			y2, g2 := runWeightedPerf(t, xData, []int{2, 2, 7, 8}, tc.fn)
			perfClose(t, "pool repeat out", y2, y1, 1e-6)
			perfClose(t, "pool repeat grad", g2, g1, 1e-6)
		})
	}

	x2Data := make([]float32, 1*2*4*5)
	for i := range x2Data {
		x2Data[i] = float32(math.Sin(float64(i)*0.43)) * 0.5
	}
	interpCases := []struct {
		name string
		fn   func(*Tensor) *Tensor
	}{
		{"bilinear_align", func(x *Tensor) *Tensor { return Interpolate2d(x, 7, 9, "bilinear", true) }},
		{"bilinear", func(x *Tensor) *Tensor { return Interpolate2d(x, 6, 8, "bilinear", false) }},
		{"nearest", func(x *Tensor) *Tensor { return Interpolate2d(x, 5, 7, "nearest", false) }},
	}
	for _, tc := range interpCases {
		t.Run("interp2d_"+tc.name, func(t *testing.T) {
			y1, g1 := runWeightedPerf(t, x2Data, []int{1, 2, 4, 5}, tc.fn)
			y2, g2 := runWeightedPerf(t, x2Data, []int{1, 2, 4, 5}, tc.fn)
			perfClose(t, "interp2d repeat out", y2, y1, 1e-6)
			perfClose(t, "interp2d repeat grad", g2, g1, 1e-6)
		})
	}

	x1Data := make([]float32, 2*3*6)
	for i := range x1Data {
		x1Data[i] = float32(math.Cos(float64(i)*0.29)) * 0.5
	}
	for _, tc := range []struct {
		name string
		fn   func(*Tensor) *Tensor
	}{
		{"linear", func(x *Tensor) *Tensor { return Interpolate1d(x, 9, "linear", false) }},
		{"nearest_align", func(x *Tensor) *Tensor { return Interpolate1d(x, 5, "nearest", true) }},
	} {
		t.Run("interp1d_"+tc.name, func(t *testing.T) {
			y1, g1 := runWeightedPerf(t, x1Data, []int{2, 3, 6}, tc.fn)
			y2, g2 := runWeightedPerf(t, x1Data, []int{2, 3, 6}, tc.fn)
			perfClose(t, "interp1d repeat out", y2, y1, 1e-6)
			perfClose(t, "interp1d repeat grad", g2, g1, 1e-6)
		})
	}
}

func TestCPUDecodeIndexingPerfLargeReduce(t *testing.T) {
	const d0, d1, d2 = 4, 20000, 4
	n := d0 * d1 * d2
	data := make([]float32, n)
	for i := range data {
		data[i] = float32(math.Sin(float64(i)*0.001)) + float32(i%13)*0.01
	}
	outNumel := d1 * d2
	refSum := make([]float32, outNumel)
	for a0 := 0; a0 < d0; a0++ {
		base := a0 * outNumel
		for i := 0; i < outNumel; i++ {
			refSum[i] += data[base+i]
		}
	}
	refMean := make([]float32, outNumel)
	for i := range refMean {
		refMean[i] = refSum[i] / float32(d0)
	}

	for _, mean := range []bool{false, true} {
		x, err := New(data, []int{d0, d1, d2}, tensor.CPU, true)
		if err != nil {
			t.Fatal(err)
		}
		var y *Tensor
		if mean {
			y = Mean(x, 0)
		} else {
			y = Sum(x, 0)
		}
		if !slices.Equal(y.Shape, []int{d1, d2}) {
			t.Fatalf("reduce shape=%v", y.Shape)
		}
		got, err := y.ToHost()
		if err != nil {
			t.Fatal(err)
		}
		want := refSum
		if mean {
			want = refMean
		}
		perfClose(t, "large reduce forward", got, want, 1e-5)
		loss := SumAll(y)
		if err := loss.Backward(); err != nil {
			t.Fatal(err)
		}
		wantGrad := float32(1)
		if mean {
			wantGrad = 1.0 / float32(d0)
		}
		if len(x.Grad) != n {
			t.Fatalf("large reduce grad len=%d want %d", len(x.Grad), n)
		}
		for i, g := range x.Grad {
			if math.Abs(float64(g-wantGrad)) > 1e-6 {
				t.Fatalf("large reduce mean=%v grad[%d]=%g want %g", mean, i, g, wantGrad)
			}
		}
		loss.ReleaseGraph()
		x.Close()
	}
}

func BenchmarkRoPEDecodeCPU(b *testing.B) {
	const half = 32
	dim := 2 * half
	data := make([]float32, 1*8*1*dim)
	for i := range data {
		data[i] = float32(math.Sin(float64(i) * 0.2))
	}
	x, err := New(data, []int{1, 8, 1, dim}, tensor.CPU, false)
	if err != nil {
		b.Fatal(err)
	}
	defer x.Close()
	warm := RotaryHalfWithOffset(x, 10000, 1023)
	warm.ReleaseGraph()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		y := RotaryHalfWithOffset(x, 10000, i%1024)
		y.ReleaseGraph()
	}
}

func BenchmarkGatherCPU(b *testing.B) {
	const outer, k, dim, inner = 16, 32, 128, 64
	aData := make([]float32, outer*dim*inner)
	for i := range aData {
		aData[i] = float32(i%17) * 0.1
	}
	a, err := New(aData, []int{outer, dim, inner}, tensor.CPU, false)
	if err != nil {
		b.Fatal(err)
	}
	defer a.Close()
	indices := make([]int, outer*k*inner)
	for o := 0; o < outer; o++ {
		for p := 0; p < k; p++ {
			id := (o*3 + p) % dim
			for in := 0; in < inner; in++ {
				indices[(o*k+p)*inner+in] = id
			}
		}
	}
	indexShape := []int{outer, k, inner}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		y := Gather(a, 1, indices, indexShape)
		y.ReleaseGraph()
	}
}

func BenchmarkArgMaxCPU(b *testing.B) {
	data := make([]float32, 64*4096)
	for i := range data {
		data[i] = float32(math.Sin(float64(i) * 0.013))
	}
	a, err := New(data, []int{64, 4096}, tensor.CPU, false)
	if err != nil {
		b.Fatal(err)
	}
	defer a.Close()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		ArgMax(a, 1)
	}
}

func BenchmarkInterpolate2dCPU(b *testing.B) {
	data := make([]float32, 1*8*32*32)
	for i := range data {
		data[i] = float32(math.Sin(float64(i) * 0.03))
	}
	x, err := New(data, []int{1, 8, 32, 32}, tensor.CPU, false)
	if err != nil {
		b.Fatal(err)
	}
	defer x.Close()
	warm := Interpolate2d(x, 64, 64, "bilinear", false)
	warm.ReleaseGraph()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		y := Interpolate2d(x, 64, 64, "bilinear", false)
		y.ReleaseGraph()
	}
}

func BenchmarkLargeReduceCPU(b *testing.B) {
	const d0, d1, d2 = 4, 20000, 4
	data := make([]float32, d0*d1*d2)
	for i := range data {
		data[i] = float32(math.Sin(float64(i)*0.001)) + float32(i%13)*0.01
	}
	x, err := New(data, []int{d0, d1, d2}, tensor.CPU, false)
	if err != nil {
		b.Fatal(err)
	}
	defer x.Close()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		y := Sum(x, 0)
		y.ReleaseGraph()
	}
}
