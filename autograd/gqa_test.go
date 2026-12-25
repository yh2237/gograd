package autograd

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/yh2237/gograd/cuda"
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

func TestKVCacheAppendCUDACapacityParity(t *testing.T) {
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	before := cuda.MemoryStats().LiveBytes

	configs := []struct{ batch, kvHeads, headDim int }{
		{1, 1, 4}, {1, 2, 5}, {2, 1, 3}, {2, 2, 4},
	}
	t.Run("single_token_1_to_40", func(t *testing.T) {
		for _, cfg := range configs {
			t.Run(fmt.Sprintf("b%d_h%d_d%d", cfg.batch, cfg.kvHeads, cfg.headDim), func(t *testing.T) {
				ctx, err := NewCUDAContext()
				if err != nil {
					t.Fatal(err)
				}
				defer ctx.Close()
				chunks := make([]int, 40)
				for i := range chunks {
					chunks[i] = 1
				}
				runKVCacheAppendParity(t, cfg.batch, cfg.kvHeads, cfg.headDim, chunks, true)
			})
		}
	})
	t.Run("multi_token_chunks", func(t *testing.T) {
		for _, cfg := range configs {
			t.Run(fmt.Sprintf("b%d_h%d_d%d", cfg.batch, cfg.kvHeads, cfg.headDim), func(t *testing.T) {
				ctx, err := NewCUDAContext()
				if err != nil {
					t.Fatal(err)
				}
				defer ctx.Close()
				runKVCacheAppendParity(t, cfg.batch, cfg.kvHeads, cfg.headDim, []int{3, 1, 14, 5, 17}, true)
			})
		}
	})
	if after := cuda.MemoryStats().LiveBytes; after != before {
		t.Fatalf("CUDA KV cache leak: live bytes %d -> %d", before, after)
	}
}

func runKVCacheAppendParity(t *testing.T, batch, kvHeads, headDim int, chunks []int, transposeOdd bool) {
	t.Helper()
	cpuCache := &KVCache{}
	gpuCache := &KVCache{}
	defer cpuCache.Close()
	defer gpuCache.Close()
	pos := 0
	for ci, add := range chunks {
		shape := []int{batch, kvHeads, add, headDim}
		n := numel(shape)
		kData := make([]float32, n)
		vData := make([]float32, n)
		for i := range kData {
			seed := float64((ci+1)*37 + pos*11 + batch*3 + kvHeads*5)
			kData[i] = float32(math.Sin(seed+float64(i)*0.13)) * 0.5
			vData[i] = float32(math.Cos(seed+float64(i)*0.07)) * 0.5
		}
		kc, _ := New(kData, shape, tensor.CPU, false)
		vc, _ := New(vData, shape, tensor.CPU, false)
		kg, _ := New(kData, shape, tensor.CUDA, false)
		vg, _ := New(vData, shape, tensor.CUDA, false)
		baseK, baseV := kg, vg
		if transposeOdd && ci%2 == 1 {
			kg = Transpose(Transpose(kg, 0, 1), 0, 1)
			vg = Transpose(Transpose(vg, 0, 1), 0, 1)
		}
		refK, refV := cpuCache.Append(kc, vc)
		gotK, gotV := gpuCache.Append(kg, vg)
		if got := gpuCache.SeqLen(); got != pos+add {
			t.Fatalf("chunk %d: SeqLen=%d want %d", ci, got, pos+add)
		}
		wantShape := []int{batch, kvHeads, pos + add, headDim}
		if !slices.Equal(gotK.Shape, wantShape) || !slices.Equal(gotV.Shape, wantShape) {
			t.Fatalf("chunk %d: shapes K=%v V=%v want %v", ci, gotK.Shape, gotV.Shape, wantShape)
		}
		gotKH, err := gotK.ToHost()
		if err != nil {
			t.Fatal(err)
		}
		gotVH, err := gotV.ToHost()
		if err != nil {
			t.Fatal(err)
		}
		refKH, err := refK.ToHost()
		if err != nil {
			t.Fatal(err)
		}
		refVH, err := refV.ToHost()
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(gotKH, refKH) || !slices.Equal(gotVH, refVH) {
			for i := range refKH {
				if gotKH[i] != refKH[i] || gotVH[i] != refVH[i] {
					t.Fatalf("chunk %d index %d: K=%g want %g V=%g want %g", ci, i, gotKH[i], refKH[i], gotVH[i], refVH[i])
				}
			}
			t.Fatalf("chunk %d mismatch", ci)
		}
		if transposeOdd && ci%2 == 1 {
			kg.ReleaseGraph()
			kg.Close()
			vg.ReleaseGraph()
			vg.Close()
		}
		baseK.Close()
		baseV.Close()
		kc.Close()
		vc.Close()
		pos += add
	}
	if gpuCache.kStore == nil || gpuCache.kStore.Shape[2] < 16 {
		t.Fatalf("expected capacity-doubling store, got %v", gpuCache.kStore)
	}
}

func TestGQAKVCacheDecodeCUDA(t *testing.T) {
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	before := cuda.MemoryStats().LiveBytes
	const tol = 3e-3
	for _, tc := range []struct{ batch, heads, kvHeads, seq int }{
		{1, 4, 2, 24},
		{2, 2, 2, 20},
	} {
		t.Run(fmt.Sprintf("b%d_h%d_kv%d", tc.batch, tc.heads, tc.kvHeads), func(t *testing.T) {
			ctx, err := NewCUDAContext()
			if err != nil {
				t.Fatal(err)
			}
			defer ctx.Close()
			modelDim := tc.heads * 4
			cpuGQA, err := NewGroupedQueryAttention(modelDim, tc.heads, tc.kvHeads, tensor.CPU)
			if err != nil {
				t.Fatal(err)
			}
			gpuGQA, err := NewGroupedQueryAttention(modelDim, tc.heads, tc.kvHeads, tensor.CUDA)
			if err != nil {
				t.Fatal(err)
			}
			cpuGQA.UseRoPE = true
			gpuGQA.UseRoPE = true
			defer func() {
				closeParameters(cpuGQA.NamedParameters())
				closeParameters(gpuGQA.NamedParameters())
			}()
			data := make([]float32, tc.batch*tc.seq*modelDim)
			for i := range data {
				data[i] = float32(math.Sin(float64(i)*0.17)) * 0.3
			}
			fullCPU, _ := New(data, []int{tc.batch, tc.seq, modelDim}, tensor.CPU, false)
			fullGPU, _ := New(data, []int{tc.batch, tc.seq, modelDim}, tensor.CUDA, false)
			maskCPU, _ := CausalMask(tc.seq, tensor.CPU)
			maskGPU, _ := CausalMask(tc.seq, tensor.CUDA)
			defer func() {
				fullCPU.Close()
				fullGPU.Close()
				maskCPU.Close()
				maskGPU.Close()
			}()
			var wantCPU, wantCUDA []float32
			NoGrad(func() {
				out := cpuGQA.Forward(fullCPU, maskCPU, nil)
				wantCPU, err = out.ToHost()
				out.ReleaseGraph()
				if err != nil {
					t.Fatal(err)
				}
				out = gpuGQA.Forward(fullGPU, maskGPU, nil)
				wantCUDA, err = out.ToHost()
				out.ReleaseGraph()
				if err != nil {
					t.Fatal(err)
				}
			})
			for i := range wantCPU {
				if math.Abs(float64(wantCUDA[i]-wantCPU[i])) > tol+tol*math.Abs(float64(wantCPU[i])) {
					t.Fatalf("full forward CUDA[%d]=%g CPU=%g", i, wantCUDA[i], wantCPU[i])
				}
			}
			cache := &KVCache{}
			got := make([]float32, len(wantCPU))
			NoGrad(func() {
				for pos := 0; pos < tc.seq; pos++ {
					tokData := make([]float32, tc.batch*modelDim)
					for b := 0; b < tc.batch; b++ {
						src := (b*tc.seq + pos) * modelDim
						copy(tokData[b*modelDim:(b+1)*modelDim], data[src:src+modelDim])
					}
					tok, e := New(tokData, []int{tc.batch, 1, modelDim}, tensor.CUDA, false)
					if e != nil {
						t.Fatal(e)
					}
					out := gpuGQA.Forward(tok, nil, cache)
					values, e := out.ToHost()
					out.ReleaseGraph()
					tok.Close()
					if e != nil {
						t.Fatal(e)
					}
					for b := 0; b < tc.batch; b++ {
						dst := (b*tc.seq + pos) * modelDim
						copy(got[dst:dst+modelDim], values[b*modelDim:(b+1)*modelDim])
					}
				}
			})
			if cache.SeqLen() != tc.seq {
				cache.Close()
				t.Fatalf("cache SeqLen=%d want %d", cache.SeqLen(), tc.seq)
			}
			cache.Close()
			for i := range got {
				if math.Abs(float64(got[i]-wantCUDA[i])) > tol+tol*math.Abs(float64(wantCUDA[i])) {
					t.Fatalf("cached CUDA[%d]=%g full CUDA=%g", i, got[i], wantCUDA[i])
				}
				if math.Abs(float64(got[i]-wantCPU[i])) > tol+tol*math.Abs(float64(wantCPU[i])) {
					t.Fatalf("cached CUDA[%d]=%g CPU=%g", i, got[i], wantCPU[i])
				}
			}
		})
	}
	if after := cuda.MemoryStats().LiveBytes; after != before {
		t.Fatalf("CUDA GQA decode leak: live bytes %d -> %d", before, after)
	}
}

func BenchmarkAutoregressiveDecodeCUDA(b *testing.B) {
	if !cuda.Available() {
		b.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		b.Fatal(err)
	}
	defer ctx.Close()
	const modelDim, numHeads, numKVHeads, ffnDim = 128, 4, 2, 256
	const prefill, steps = 128, 15
	layer, err := NewTransformerDecoderLayer(modelDim, numHeads, numKVHeads, ffnDim, tensor.CUDA)
	if err != nil {
		b.Fatal(err)
	}
	defer closeParameters(layer.NamedParameters())
	rng := rand.New(rand.NewSource(42))
	for _, batch := range []int{1, 32} {
		totalLen := prefill + 1 + steps
		host := make([]float32, batch*totalLen*modelDim)
		for i := range host {
			host[i] = float32(rng.NormFloat64()) * 0.1
		}
		tokAt := func(pos int) []float32 {
			out := make([]float32, batch*modelDim)
			for bi := 0; bi < batch; bi++ {
				src := (bi*totalLen + pos) * modelDim
				copy(out[bi*modelDim:(bi+1)*modelDim], host[src:src+modelDim])
			}
			return out
		}
		prefillData := make([]float32, batch*prefill*modelDim)
		for bi := 0; bi < batch; bi++ {
			src := bi * totalLen * modelDim
			copy(prefillData[bi*prefill*modelDim:(bi+1)*prefill*modelDim], host[src:src+prefill*modelDim])
		}
		prompt, _ := New(prefillData, []int{batch, prefill, modelDim}, tensor.CUDA, false)
		prefillMask, _ := CausalMask(prefill, tensor.CUDA)
		warmTokData := tokAt(prefill)
		warmTok, _ := New(warmTokData, []int{batch, 1, modelDim}, tensor.CUDA, false)
		decodeToks := make([]*Tensor, steps)
		for j := 0; j < steps; j++ {
			decodeToks[j], _ = New(tokAt(prefill+1+j), []int{batch, 1, modelDim}, tensor.CUDA, false)
		}
		fullInputs := make([]*Tensor, steps)
		fullMasks := make([]*Tensor, steps)
		for j := 0; j < steps; j++ {
			l := prefill + 1 + j + 1
			seqData := make([]float32, batch*l*modelDim)
			for bi := 0; bi < batch; bi++ {
				src := bi * totalLen * modelDim
				copy(seqData[bi*l*modelDim:(bi+1)*l*modelDim], host[src:src+l*modelDim])
			}
			fullInputs[j], _ = New(seqData, []int{batch, l, modelDim}, tensor.CUDA, false)
			fullMasks[j], _ = CausalMask(l, tensor.CUDA)
		}
		b.Run(fmt.Sprintf("cached/batch%d", batch), func(b *testing.B) {
			ctx, err := NewCUDAContext()
			if err != nil {
				b.Fatal(err)
			}
			defer ctx.Close()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				b.StopTimer()
				cache := &KVCache{}
				NoGrad(func() {
					y := layer.Forward(prompt, prefillMask, cache)
					y.ReleaseGraph()
					y = layer.Forward(warmTok, nil, cache)
					y.ReleaseGraph()
				})
				if err := cuda.Synchronize(); err != nil {
					b.Fatal(err)
				}
				b.StartTimer()
				NoGrad(func() {
					for j := 0; j < steps; j++ {
						y := layer.Forward(decodeToks[j], nil, cache)
						y.ReleaseGraph()
					}
				})
				if err := cuda.Synchronize(); err != nil {
					b.Fatal(err)
				}
				b.StopTimer()
				cache.Close()
			}
			b.StopTimer()
		})
		b.Run(fmt.Sprintf("recompute/batch%d", batch), func(b *testing.B) {
			ctx, err := NewCUDAContext()
			if err != nil {
				b.Fatal(err)
			}
			defer ctx.Close()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				NoGrad(func() {
					for j := 0; j < steps; j++ {
						y := layer.Forward(fullInputs[j], fullMasks[j], nil)
						y.ReleaseGraph()
					}
				})
				if err := cuda.Synchronize(); err != nil {
					b.Fatal(err)
				}
			}
		})
		prompt.Close()
		prefillMask.Close()
		warmTok.Close()
		for j := 0; j < steps; j++ {
			decodeToks[j].Close()
			fullInputs[j].Close()
			fullMasks[j].Close()
		}
	}
}
