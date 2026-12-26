package directml

import (
	"errors"
	"math"
	"testing"

	"github.com/yh2237/gograd/gpu"
)

var (
	_ gpu.EmbeddingBackend = (*Backend)(nil)
	_ gpu.AttentionBackend = (*Backend)(nil)
)

func TestEmbedding(t *testing.T) {
	b := testBackend(t)
	const vocab, width = 19, 67
	tableData := make([]float32, vocab*width)
	for i := range tableData {
		tableData[i] = float32(i%53-26) / 8
	}
	table := upload(t, b, tableData)
	cases := []struct {
		name    string
		ids     []int
		shape   []int
		padding int
	}{
		{"normal", []int{0, 1, 5, 18}, []int{4}, -1},
		{"repeated", []int{3, 3, 7, 3, 0, 3, 18, 18}, []int{2, 4}, -1},
		{"padding", []int{5, 2, 5, 9, 2}, []int{5}, 2},
		{"padding_negative", []int{4, 4, 1}, []int{3}, -1},
		{"empty", nil, []int{0}, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			n := len(tc.ids) * width
			out := alloc(t, b, n)
			if err := b.Embedding(out, table, tc.ids, vocab, width, tc.padding); err != nil {
				t.Fatal(err)
			}
			if n == 0 {
				return
			}
			want := make([]float32, n)
			for i, id := range tc.ids {
				copy(want[i*width:(i+1)*width], tableData[id*width:(id+1)*width])
			}
			check(t, b, out, want)
		})
	}
	out := alloc(t, b, width)
	for _, err := range []error{
		b.Embedding(out, table, []int{vocab}, vocab, width, -1),
		b.Embedding(out, table, []int{-1}, vocab, width, -1),
		b.Embedding(out, table, []int{0}, vocab, width, vocab),
		b.Embedding(out, table, []int{0}, vocab, width, -2),
		b.Embedding(out, table, []int{0}, 0, width, -1),
	} {
		if !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatal(err)
		}
	}
	before := b.MemoryStats()
	leakTable, err := b.Upload(tableData)
	if err != nil {
		t.Fatal(err)
	}
	leakOut, err := b.Alloc(4 * width)
	if err != nil {
		t.Fatal(err)
	}
	if err := b.Embedding(leakOut, leakTable, []int{1, 2, 3, 4}, vocab, width, 0); err != nil {
		t.Fatal(err)
	}
	if _, err := b.Download(leakOut, 4*width); err != nil {
		t.Fatal(err)
	}
	leakOut.Close()
	leakTable.Close()
	after := b.MemoryStats()
	if after.LiveBuffers != before.LiveBuffers || after.LiveBytes != before.LiveBytes {
		t.Fatalf("embedding leaked buffers: %+v -> %+v", before, after)
	}
}

func attentionValues(n, seed int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(math.Sin(float64(i+seed)*0.37)*0.5 + math.Cos(float64(i+seed)*0.11)*0.2)
	}
	return v
}

func attentionReference(q, k, v []float32, o gpu.AttentionOptions, maskData []float32) []float32 {
	want := make([]float32, o.Batch*o.Heads*o.Queries*o.ValueDim)
	for batch := 0; batch < o.Batch; batch++ {
		for head := 0; head < o.Heads; head++ {
			for query := 0; query < o.Queries; query++ {
				maxKey := o.Keys
				if o.Causal {
					end := query + (o.Keys - o.Queries) + 1
					if end < 0 {
						end = 0
					}
					if end > o.Keys {
						end = o.Keys
					}
					maxKey = end
				}
				scores := make([]float64, maxKey)
				maxScore := math.Inf(-1)
				qBase := ((batch*o.Heads+head)*o.Queries + query) * o.HeadDim
				for key := 0; key < maxKey; key++ {
					kBase := ((batch*o.Heads+head)*o.Keys + key) * o.HeadDim
					var dot float64
					for d := 0; d < o.HeadDim; d++ {
						dot += float64(q[qBase+d]) * float64(k[kBase+d])
					}
					score := dot * float64(o.Scale)
					if o.HasMask {
						idx := o.MaskOffset + batch*o.MaskStride[0] + head*o.MaskStride[1] + query*o.MaskStride[2] + key*o.MaskStride[3]
						score += float64(maskData[idx])
					}
					scores[key] = score
					if score > maxScore {
						maxScore = score
					}
				}
				outBase := ((batch*o.Heads+head)*o.Queries + query) * o.ValueDim
				if math.IsInf(maxScore, -1) {
					for c := 0; c < o.ValueDim; c++ {
						want[outBase+c] = float32(math.NaN())
					}
					continue
				}
				weights := make([]float64, maxKey)
				var sum float64
				for key := 0; key < maxKey; key++ {
					if !math.IsInf(scores[key], -1) {
						weights[key] = math.Exp(scores[key] - maxScore)
					}
					sum += weights[key]
				}
				for c := 0; c < o.ValueDim; c++ {
					var acc float64
					for key := 0; key < maxKey; key++ {
						if weights[key] == 0 {
							continue
						}
						vIdx := ((batch*o.Heads+head)*o.Keys+key)*o.ValueDim + c
						acc += weights[key] * float64(v[vIdx])
					}
					want[outBase+c] = float32(acc / sum)
				}
			}
		}
	}
	return want
}

func checkAttention(t *testing.T, b *Backend, o gpu.AttentionOptions, qData, kData, vData, maskData []float32) {
	t.Helper()
	outN := o.Batch * o.Heads * o.Queries * o.ValueDim
	out := alloc(t, b, outN)
	q, k, v := upload(t, b, qData), upload(t, b, kData), upload(t, b, vData)
	var mask *gpu.Buffer
	if o.HasMask {
		mask = upload(t, b, maskData)
	}
	if err := b.ScaledDotProductAttention(out, q, k, v, mask, o); err != nil {
		t.Fatal(err)
	}
	got, err := b.Download(out, outN)
	if err != nil {
		t.Fatal(err)
	}
	want := attentionReference(qData, kData, vData, o, maskData)
	for i, g := range got {
		w := want[i]
		if math.IsNaN(float64(w)) {
			if !math.IsNaN(float64(g)) {
				t.Fatalf("[%d] = %g, want NaN", i, g)
			}
			continue
		}
		if math.IsNaN(float64(g)) || math.Abs(float64(g-w)) > 2e-4+2e-4*math.Abs(float64(w)) {
			t.Fatalf("[%d] = %g, want %g", i, g, w)
		}
	}
}

func TestAttention(t *testing.T) {
	b := testBackend(t)
	run := func(t *testing.T, o gpu.AttentionOptions, maskData []float32) {
		t.Helper()
		q := attentionValues(o.Batch*o.Heads*o.Queries*o.HeadDim, 1)
		k := attentionValues(o.Batch*o.Heads*o.Keys*o.HeadDim, 2)
		v := attentionValues(o.Batch*o.Heads*o.Keys*o.ValueDim, 3)
		checkAttention(t, b, o, q, k, v, maskData)
	}
	base := func(batch, heads, queries, keys, headDim, valueDim int) gpu.AttentionOptions {
		return gpu.AttentionOptions{
			Batch: batch, Heads: heads, Queries: queries, Keys: keys,
			HeadDim: headDim, ValueDim: valueDim,
			Scale: float32(1 / math.Sqrt(float64(headDim))),
		}
	}
	t.Run("full_d32", func(t *testing.T) {
		run(t, base(2, 2, 5, 5, 32, 32), nil)
	})
	t.Run("causal_d64", func(t *testing.T) {
		o := base(1, 2, 7, 7, 64, 64)
		o.Causal = true
		run(t, o, nil)
	})
	t.Run("decode_nq_lt_nk", func(t *testing.T) {
		o := base(2, 2, 3, 11, 32, 32)
		o.Causal = true
		run(t, o, nil)
	})
	t.Run("full_head128_vdiff", func(t *testing.T) {
		run(t, base(1, 2, 4, 6, 128, 80), nil)
	})
	t.Run("value_dim_512", func(t *testing.T) {
		run(t, base(1, 1, 2, 3, 32, 512), nil)
	})
	t.Run("mask_2d_broadcast", func(t *testing.T) {
		o := base(2, 2, 5, 5, 32, 32)
		o.HasMask = true
		o.MaskStride = [4]int{0, 0, 5, 1}
		mask := make([]float32, 5*5)
		for i := 0; i < 5; i++ {
			for j := i + 1; j < 5; j++ {
				mask[i*5+j] = float32(math.Inf(-1))
			}
		}
		run(t, o, mask)
	})
	t.Run("mask_batch_broadcast", func(t *testing.T) {
		o := base(2, 2, 4, 6, 64, 48)
		o.HasMask = true
		o.MaskStride = [4]int{6, 0, 0, 1}
		mask := make([]float32, 2*6)
		for batch := 0; batch < 2; batch++ {
			mask[batch*6+1] = float32(math.Inf(-1))
			mask[batch*6+4] = float32(math.Inf(-1))
			mask[batch*6+5] = float32(math.Inf(-1))
		}
		run(t, o, mask)
	})
	t.Run("mask_offset", func(t *testing.T) {
		o := base(1, 2, 3, 4, 64, 64)
		o.HasMask = true
		o.MaskStride = [4]int{0, 0, 4, 1}
		o.MaskOffset = 7
		mask := make([]float32, 7+3*4)
		for i := 0; i < 12; i++ {
			mask[7+i] = float32(i%5) * 0.25
		}
		run(t, o, mask)
	})
	t.Run("mask_transposed", func(t *testing.T) {
		o := base(1, 1, 4, 5, 32, 32)
		o.HasMask = true
		o.MaskStride = [4]int{0, 0, 1, 4}
		mask := make([]float32, 5*4)
		for query := 0; query < 4; query++ {
			for key := 0; key < 5; key++ {
				mask[key*4+query] = float32(query+key) * 0.1
			}
		}
		run(t, o, mask)
	})
	t.Run("validation", func(t *testing.T) {
		out := alloc(t, b, 1)
		bad := []struct {
			o    gpu.AttentionOptions
			want error
		}{
			{base(1, 1, 1, 1, 1, 513), gpu.ErrUnsupported},
			{base(0, 1, 1, 1, 1, 1), gpu.ErrInvalidArgument},
			{base(1, 1, 2, 1, 1, 1), gpu.ErrInvalidArgument},
			{func() gpu.AttentionOptions { o := base(1, 1, 1, 1, 1, 1); o.HasMask = true; return o }(), gpu.ErrInvalidArgument},
		}
		bad[2].o.Causal = true
		for _, tc := range bad {
			if err := b.ScaledDotProductAttention(out, nil, nil, nil, nil, tc.o); !errors.Is(err, tc.want) {
				t.Fatalf("got %v, want %v", err, tc.want)
			}
		}
	})
	t.Run("leak", func(t *testing.T) {
		o := base(1, 2, 4, 4, 32, 32)
		qData := attentionValues(o.Batch*o.Heads*o.Queries*o.HeadDim, 4)
		kData := attentionValues(o.Batch*o.Heads*o.Keys*o.HeadDim, 5)
		vData := attentionValues(o.Batch*o.Heads*o.Keys*o.ValueDim, 6)
		before := b.MemoryStats()
		q, err := b.Upload(qData)
		if err != nil {
			t.Fatal(err)
		}
		k, err := b.Upload(kData)
		if err != nil {
			t.Fatal(err)
		}
		v, err := b.Upload(vData)
		if err != nil {
			t.Fatal(err)
		}
		out, err := b.Alloc(o.Batch * o.Heads * o.Queries * o.ValueDim)
		if err != nil {
			t.Fatal(err)
		}
		if err := b.ScaledDotProductAttention(out, q, k, v, nil, o); err != nil {
			t.Fatal(err)
		}
		if _, err := b.Download(out, o.Batch*o.Heads*o.Queries*o.ValueDim); err != nil {
			t.Fatal(err)
		}
		out.Close()
		q.Close()
		k.Close()
		v.Close()
		after := b.MemoryStats()
		if after.LiveBuffers != before.LiveBuffers || after.LiveBytes != before.LiveBytes {
			t.Fatalf("attention leaked buffers: %+v -> %+v", before, after)
		}
	})
}
