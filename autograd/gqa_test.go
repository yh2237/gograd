package autograd

import (
	"math"
	"slices"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func TestKVCacheAppendCPUAndReset(t *testing.T) {
	const (
		batch   = 2
		kvHeads = 3
		headDim = 4
		steps   = 9
	)
	cache := &KVCache{}
	makeStep := func(step int) (*Tensor, *Tensor) {
		kData := make([]float32, batch*kvHeads*1*headDim)
		vData := make([]float32, batch*kvHeads*1*headDim)
		for i := range kData {
			kData[i] = float32(step*100+i) * 0.01
			vData[i] = -float32(step*100+i) * 0.02
		}
		k, err := New(kData, []int{batch, kvHeads, 1, headDim}, tensor.CPU, false)
		if err != nil {
			t.Fatal(err)
		}
		v, err := New(vData, []int{batch, kvHeads, 1, headDim}, tensor.CPU, false)
		if err != nil {
			t.Fatal(err)
		}
		return k, v
	}
	wantK := make([]float32, batch*kvHeads*steps*headDim)
	wantV := make([]float32, batch*kvHeads*steps*headDim)
	for step := 0; step < steps; step++ {
		k, v := makeStep(step)
		if step%2 == 1 {
			k = Transpose(Transpose(k, 0, 1), 0, 1)
			v = Transpose(Transpose(v, 0, 1), 0, 1)
		}
		ck, cv := cache.Append(k, v)
		if got := cache.SeqLen(); got != step+1 {
			t.Fatalf("step %d: SeqLen=%d want %d", step, got, step+1)
		}
		if !slices.Equal(ck.Shape, []int{batch, kvHeads, step + 1, headDim}) ||
			!slices.Equal(cv.Shape, []int{batch, kvHeads, step + 1, headDim}) {
			t.Fatalf("step %d: shapes K=%v V=%v", step, ck.Shape, cv.Shape)
		}
		for bh := 0; bh < batch*kvHeads; bh++ {
			for d := 0; d < headDim; d++ {
				pos := (bh*steps + step) * headDim
				wantK[pos+d] = float32(step*100+(bh*headDim+d)) * 0.01
				wantV[pos+d] = -float32(step*100+(bh*headDim+d)) * 0.02
			}
		}
		gotK, err := ck.ToHost()
		if err != nil {
			t.Fatal(err)
		}
		gotV, err := cv.ToHost()
		if err != nil {
			t.Fatal(err)
		}
		for bh := 0; bh < batch*kvHeads; bh++ {
			for pos := 0; pos <= step; pos++ {
				for d := 0; d < headDim; d++ {
					gi := ((bh*(step+1))+pos)*headDim + d
					wi := (bh*steps+pos)*headDim + d
					if gotK[gi] != wantK[wi] || gotV[gi] != wantV[wi] {
						t.Fatalf("step %d bh=%d pos=%d d=%d: K=%g want %g V=%g want %g",
							step, bh, pos, d, gotK[gi], wantK[wi], gotV[gi], wantV[wi])
					}
				}
			}
		}
	}

	cache.Reset()
	if cache.SeqLen() != 0 || cache.K != nil || cache.V != nil || cache.kStore != nil || cache.vStore != nil {
		t.Fatalf("Reset left state: SeqLen=%d K=%v V=%v", cache.SeqLen(), cache.K, cache.V)
	}
	k, v := makeStep(42)
	ck, cv := cache.Append(k, v)
	gotK, err := ck.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	gotV, err := cv.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	for i := range gotK {
		wantK := float32(42*100+i) * 0.01
		wantV := -float32(42*100+i) * 0.02
		if gotK[i] != wantK || gotV[i] != wantV {
			t.Fatalf("post-reset [%d]: K=%g V=%g want K=%g V=%g", i, gotK[i], gotV[i], wantK, wantV)
		}
	}
	k.Close()
	v.Close()
	cache.Close()
	cache.Close()
	if cache.SeqLen() != 0 {
		t.Fatalf("Close left SeqLen=%d", cache.SeqLen())
	}
}

func TestKVCacheAppendGradFallback(t *testing.T) {
	cache := &KVCache{}
	kData := []float32{1, 2, 3, 4}
	vData := []float32{5, 6, 7, 8}
	k1, _ := New(kData[:2], []int{1, 1, 1, 2}, tensor.CPU, true)
	v1, _ := New(vData[:2], []int{1, 1, 1, 2}, tensor.CPU, true)
	defer k1.Close()
	defer v1.Close()
	ck, _ := cache.Append(k1, v1)
	if ck.RequiresGrad {
		t.Fatal("cached tensor recorded gradients")
	}
	k2, _ := New(kData[2:], []int{1, 1, 1, 2}, tensor.CPU, true)
	v2, _ := New(vData[2:], []int{1, 1, 1, 2}, tensor.CPU, true)
	defer k2.Close()
	defer v2.Close()
	ck, cv := cache.Append(k2, v2)
	defer cache.Close()
	gotK, err := ck.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	gotV, err := cv.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(gotK, []float32{1, 2, 3, 4}) || !slices.Equal(gotV, []float32{5, 6, 7, 8}) {
		t.Fatalf("grad fallback K=%v V=%v", gotK, gotV)
	}
	if cache.SeqLen() != 2 || ck.RequiresGrad || cv.RequiresGrad {
		t.Fatalf("grad fallback SeqLen=%d KReq=%v VReq=%v", cache.SeqLen(), ck.RequiresGrad, cv.RequiresGrad)
	}
}

func TestKVCacheAppendMatchesConcatStepByStep(t *testing.T) {
	const batch, kvHeads, headDim = 2, 2, 3
	for _, steps := range []int{1, 2, 5, 17} {
		fast := &KVCache{}
		var concatK, concatV *Tensor
		for step := 0; step < steps; step++ {
			kData := make([]float32, batch*kvHeads*headDim)
			vData := make([]float32, batch*kvHeads*headDim)
			for i := range kData {
				kData[i] = float32(math.Sin(float64(step*13+i))) * 0.5
				vData[i] = float32(math.Cos(float64(step*7+i))) * 0.5
			}
			k, _ := New(kData, []int{batch, kvHeads, 1, headDim}, tensor.CPU, false)
			v, _ := New(vData, []int{batch, kvHeads, 1, headDim}, tensor.CPU, false)
			if concatK == nil {
				concatK, concatV = k.Detach(), v.Detach()
			} else {
				NoGrad(func() {
					nextK := Concat(2, concatK, k)
					nextV := Concat(2, concatV, v)
					oldK, oldV := concatK, concatV
					concatK, concatV = nextK.Detach(), nextV.Detach()
					nextK.Close()
					nextV.Close()
					oldK.Close()
					oldV.Close()
				})
			}
			ck, cv := fast.Append(k, v)
			gotK, _ := ck.ToHost()
			gotV, _ := cv.ToHost()
			wantK, _ := concatK.ToHost()
			wantV, _ := concatV.ToHost()
			if !slices.Equal(gotK, wantK) || !slices.Equal(gotV, wantV) {
				t.Fatalf("steps=%d step=%d mismatch", steps, step)
			}
			k.Close()
			v.Close()
		}
		fast.Close()
		concatK.Close()
		concatV.Close()
	}
}

func BenchmarkKVCacheAppendCPU(b *testing.B) {
	const batch, kvHeads, headDim, seq = 1, 4, 32, 128
	kData := make([]float32, batch*kvHeads*headDim)
	vData := make([]float32, batch*kvHeads*headDim)
	for i := range kData {
		kData[i] = float32(i%7) * 0.1
		vData[i] = float32(i%5) * 0.1
	}
	k, _ := New(kData, []int{batch, kvHeads, 1, headDim}, tensor.CPU, false)
	v, _ := New(vData, []int{batch, kvHeads, 1, headDim}, tensor.CPU, false)
	defer k.Close()
	defer v.Close()
	cache := &KVCache{}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		cache.Reset()
		for pos := 0; pos < seq; pos++ {
			cache.Append(k, v)
		}
	}
	cache.Close()
}
