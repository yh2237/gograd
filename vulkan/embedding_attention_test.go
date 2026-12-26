package vulkan

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/yh2237/gograd/gpu"
)

var _ gpu.EmbeddingBackend = (*Backend)(nil)
var _ gpu.AttentionBackend = (*Backend)(nil)

func cpuEmbeddingRef(table []float32, ids []int, width, paddingIdx int) []float32 {
	out := make([]float32, len(ids)*width)
	for i, id := range ids {
		if id == paddingIdx {
			continue
		}
		copy(out[i*width:(i+1)*width], table[id*width:(id+1)*width])
	}
	return out
}

func randomVector(rng *rand.Rand, n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = (rng.Float32()*2 - 1) * 0.75
	}
	return v
}

func cpuAttentionRef(q, k, v, mask []float32, o gpu.AttentionOptions) []float32 {
	out := make([]float32, o.Batch*o.Heads*o.Queries*o.ValueDim)
	for b := 0; b < o.Batch; b++ {
		for h := 0; h < o.Heads; h++ {
			bh := b*o.Heads + h
			for qi := 0; qi < o.Queries; qi++ {
				maxKey := o.Keys
				if o.Causal {
					maxKey = min(o.Keys, qi+(o.Keys-o.Queries)+1)
				}
				scores := make([]float64, maxKey)
				mx := math.Inf(-1)
				for ki := 0; ki < maxKey; ki++ {
					var dot float64
					qBase := ((bh*o.Queries + qi) * o.HeadDim)
					kBase := ((bh*o.Keys + ki) * o.HeadDim)
					for d := 0; d < o.HeadDim; d++ {
						dot += float64(q[qBase+d]) * float64(k[kBase+d])
					}
					score := dot * float64(o.Scale)
					if o.HasMask {
						mi := o.MaskOffset + b*o.MaskStride[0] + h*o.MaskStride[1] + qi*o.MaskStride[2] + ki*o.MaskStride[3]
						score += float64(mask[mi])
					}
					scores[ki] = score
					if score > mx {
						mx = score
					}
				}
				if math.IsInf(mx, -1) {
					continue
				}
				acc := make([]float64, o.ValueDim)
				var denom float64
				for ki := 0; ki < maxKey; ki++ {
					if math.IsInf(scores[ki], -1) {
						continue
					}
					w := math.Exp(scores[ki] - mx)
					denom += w
					vBase := ((bh*o.Keys + ki) * o.ValueDim)
					for d := 0; d < o.ValueDim; d++ {
						acc[d] += w * float64(v[vBase+d])
					}
				}
				if denom == 0 {
					continue
				}
				outBase := ((bh*o.Queries + qi) * o.ValueDim)
				for d := 0; d < o.ValueDim; d++ {
					out[outBase+d] = float32(acc[d] / denom)
				}
			}
		}
	}
	return out
}

func TestVulkanEmbedding(t *testing.T) {
	b := testBackend(t)
	rng := rand.New(rand.NewPCG(17, 29))
	cases := []struct {
		name       string
		vocab      int
		width      int
		paddingIdx int
		ids        []int
	}{
		{"normal", 7, 5, -1, []int{0, 3, 6, 1}},
		{"repeated", 4, 3, -1, []int{2, 2, 0, 2}},
		{"padding", 5, 4, 2, []int{0, 2, 4, 2}},
		{"large", 2048, 129, 17, []int{0, 1, 2047, 1024, 17, 2047}},
		{"empty", 3, 4, -1, nil},
		{"zeroWidth", 3, 0, -1, []int{1, 2}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			table := randomVector(rng, tc.vocab*tc.width)
			if tc.vocab > tc.paddingIdx && tc.paddingIdx >= 0 {
				for j := 0; j < tc.width; j++ {
					table[tc.paddingIdx*tc.width+j] = 123.5
				}
			}
			want := cpuEmbeddingRef(table, tc.ids, tc.width, tc.paddingIdx)
			tableBuf := testUpload(t, b, table)
			out := testAlloc(t, b, len(want))
			if err := b.Embedding(out, tableBuf, tc.ids, tc.vocab, tc.width, tc.paddingIdx); err != nil {
				t.Fatal(err)
			}
			got, err := b.Download(out, len(want))
			if err != nil {
				t.Fatal(err)
			}
			assertClose(t, tc.name, got, want, 0, 0)
		})
	}

	table := testUpload(t, b, randomVector(rng, 5*4))
	out := testAlloc(t, b, 8)
	for _, err := range []error{
		b.Embedding(out, table, []int{-1}, 5, 4, -1),
		b.Embedding(out, table, []int{5}, 5, 4, -1),
		b.Embedding(out, table, []int{0}, 5, 4, 5),
		b.Embedding(out, table, []int{0, 1, 2}, 5, 4, -1),
		b.Embedding(out, table, []int{0}, 4, 4, -1),
		b.Embedding(table, table, []int{0, 1}, 5, 4, -1),
	} {
		if !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("got %v, want ErrInvalidArgument", err)
		}
	}
	if !b.Available() {
		t.Fatal("validation disabled healthy device")
	}
	out.Close()
	table.Close()
	b.ReleasePool()
	if s := b.MemoryStats(); s.LiveBuffers != 0 || s.LiveBytes != 0 || s.ReservedBytes != 0 {
		t.Fatalf("embedding leaked memory: %+v", s)
	}
}

func TestVulkanAttention(t *testing.T) {
	b := testBackend(t)
	rng := rand.New(rand.NewPCG(41, 97))
	cases := []struct {
		name      string
		batch     int
		heads     int
		queries   int
		keys      int
		headDim   int
		valueDim  int
		causal    bool
		maskKind  string
		offset    int
		maskedKey int
		allMasked bool
	}{
		{name: "full32", batch: 2, heads: 2, queries: 4, keys: 4, headDim: 32, valueDim: 32},
		{name: "full64_48", batch: 1, heads: 3, queries: 3, keys: 5, headDim: 64, valueDim: 48},
		{name: "full128_96", batch: 2, heads: 1, queries: 2, keys: 7, headDim: 128, valueDim: 96},
		{name: "causal_square", batch: 2, heads: 2, queries: 5, keys: 5, headDim: 64, valueDim: 64, causal: true},
		{name: "causal_decode", batch: 2, heads: 2, queries: 1, keys: 6, headDim: 32, valueDim: 40, causal: true},
		{name: "causal_offset", batch: 1, heads: 2, queries: 3, keys: 5, headDim: 64, valueDim: 64, causal: true},
		{name: "mask_qk", batch: 2, heads: 2, queries: 3, keys: 5, headDim: 32, valueDim: 32, maskKind: "qk", maskedKey: -1},
		{name: "mask_bqk", batch: 2, heads: 2, queries: 3, keys: 5, headDim: 64, valueDim: 48, maskKind: "bqk", offset: 3, maskedKey: -1},
		{name: "mask_bhqk", batch: 2, heads: 2, queries: 3, keys: 4, headDim: 128, valueDim: 80, maskKind: "bhqk", offset: 1, maskedKey: -1},
		{name: "mask_keypad", batch: 1, heads: 2, queries: 2, keys: 5, headDim: 32, valueDim: 32, maskKind: "qk", maskedKey: 4},
		{name: "mask_causal", batch: 1, heads: 2, queries: 3, keys: 5, headDim: 64, valueDim: 64, causal: true, maskKind: "bqk", maskedKey: -1},
		{name: "mask_all", batch: 1, heads: 1, queries: 2, keys: 3, headDim: 32, valueDim: 16, maskKind: "qk", allMasked: true, maskedKey: -1},
		{name: "value512", batch: 1, heads: 1, queries: 2, keys: 3, headDim: 32, valueDim: 512},
		{name: "zero_keys", batch: 1, heads: 2, queries: 2, keys: 0, headDim: 32, valueDim: 16},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			q := randomVector(rng, tc.batch*tc.heads*tc.queries*tc.headDim)
			k := randomVector(rng, tc.batch*tc.heads*tc.keys*tc.headDim)
			v := randomVector(rng, tc.batch*tc.heads*tc.keys*tc.valueDim)
			options := gpu.AttentionOptions{
				Batch: tc.batch, Heads: tc.heads, Queries: tc.queries, Keys: tc.keys,
				HeadDim: tc.headDim, ValueDim: tc.valueDim,
				Scale:  float32(1 / math.Sqrt(float64(tc.headDim))),
				Causal: tc.causal,
			}
			var mask []float32
			if tc.maskKind != "" {
				options.HasMask = true
				options.MaskOffset = tc.offset
				full := randomVector(rng, tc.batch*tc.heads*tc.queries*tc.keys)
				for i := range full {
					full[i] *= 0.5
				}
				if tc.maskedKey >= 0 {
					for bb := 0; bb < tc.batch; bb++ {
						for hh := 0; hh < tc.heads; hh++ {
							for qi := 0; qi < tc.queries; qi++ {
								idx := ((bb*tc.heads+hh)*tc.queries+qi)*tc.keys + tc.maskedKey
								full[idx] = float32(math.Inf(-1))
							}
						}
					}
				}
				if tc.allMasked {
					for bb := 0; bb < tc.batch; bb++ {
						for hh := 0; hh < tc.heads; hh++ {
							qi := tc.queries - 1
							for ki := 0; ki < tc.keys; ki++ {
								full[((bb*tc.heads+hh)*tc.queries+qi)*tc.keys+ki] = float32(math.Inf(-1))
							}
						}
					}
				}
				var shape [4]int
				var strides [4]int
				switch tc.maskKind {
				case "qk":
					shape = [4]int{1, 1, tc.queries, tc.keys}
					strides = [4]int{0, 0, tc.keys, 1}
				case "bqk":
					shape = [4]int{tc.batch, 1, tc.queries, tc.keys}
					strides = [4]int{tc.queries * tc.keys, 0, tc.keys, 1}
				case "bhqk":
					shape = [4]int{tc.batch, tc.heads, tc.queries, tc.keys}
					strides = [4]int{tc.heads * tc.queries * tc.keys, tc.queries * tc.keys, tc.keys, 1}
				default:
					t.Fatalf("unknown mask kind %q", tc.maskKind)
				}
				options.MaskStride = strides
				mask = make([]float32, tc.offset+shape[0]*shape[1]*shape[2]*shape[3])
				for i := 0; i < tc.offset; i++ {
					mask[i] = 999
				}
				pos := tc.offset
				for bb := 0; bb < shape[0]; bb++ {
					for hh := 0; hh < shape[1]; hh++ {
						for qi := 0; qi < shape[2]; qi++ {
							for ki := 0; ki < shape[3]; ki++ {
								src := ((bb*tc.heads+hh)*tc.queries+qi)*tc.keys + ki
								if shape[1] == 1 {
									src = ((bb*tc.heads+0)*tc.queries+qi)*tc.keys + ki
								}
								mask[pos] = full[src]
								pos++
							}
						}
					}
				}
			}
			want := cpuAttentionRef(q, k, v, mask, options)
			qBuf := testUpload(t, b, q)
			kBuf := testUpload(t, b, k)
			vBuf := testUpload(t, b, v)
			var maskBuf *gpu.Buffer
			if mask != nil {
				maskBuf = testUpload(t, b, mask)
			}
			out := testAlloc(t, b, len(want))
			if err := b.ScaledDotProductAttention(out, qBuf, kBuf, vBuf, maskBuf, options); err != nil {
				t.Fatal(err)
			}
			got, err := b.Download(out, len(want))
			if err != nil {
				t.Fatal(err)
			}
			assertClose(t, tc.name, got, want, 1e-4, 2e-4)
		})
	}
	b.ReleasePool()
	if s := b.MemoryStats(); s.LiveBuffers != 0 || s.LiveBytes != 0 || s.ReservedBytes != 0 {
		t.Fatalf("attention leaked memory: %+v", s)
	}
}

func TestVulkanAttentionValidation(t *testing.T) {
	b := testBackend(t)
	q := testUpload(t, b, make([]float32, 2*4))
	k := testUpload(t, b, make([]float32, 2*4))
	v := testUpload(t, b, make([]float32, 2*4))
	out := testAlloc(t, b, 2*4)
	mask := testUpload(t, b, make([]float32, 4))
	base := gpu.AttentionOptions{Batch: 1, Heads: 1, Queries: 2, Keys: 2, HeadDim: 4, ValueDim: 4, Scale: 1}
	wide := base
	wide.ValueDim = 513
	causal := base
	causal.Causal = true
	causal.Queries = 3
	missingMask := base
	missingMask.HasMask = true
	badStride := base
	badStride.HasMask = true
	badStride.MaskStride = [4]int{0, 0, 2, -1}
	badSpan := base
	badSpan.HasMask = true
	badSpan.MaskStride = [4]int{0, 0, 4, 1}
	for _, tc := range []struct {
		name string
		out  *gpu.Buffer
		opts gpu.AttentionOptions
		want error
	}{
		{"valueDim", out, wide, gpu.ErrUnsupported},
		{"causalQueries", out, causal, gpu.ErrInvalidArgument},
		{"negativeDim", out, gpu.AttentionOptions{Batch: -1}, gpu.ErrInvalidArgument},
		{"badStride", out, badStride, gpu.ErrInvalidArgument},
		{"badSpan", out, badSpan, gpu.ErrInvalidArgument},
		{"alias", q, base, gpu.ErrInvalidArgument},
		{"length", testAlloc(t, b, 3), base, gpu.ErrInvalidArgument},
	} {
		if err := b.ScaledDotProductAttention(tc.out, q, k, v, mask, tc.opts); !errors.Is(err, tc.want) {
			t.Fatalf("%s: got %v, want %v", tc.name, err, tc.want)
		}
	}
	if err := b.ScaledDotProductAttention(out, q, k, v, nil, missingMask); !errors.Is(err, gpu.ErrInvalidArgument) {
		t.Fatalf("missingMask: got %v, want ErrInvalidArgument", err)
	}
	if !b.Available() {
		t.Fatal("validation disabled healthy device")
	}
	if err := b.ScaledDotProductAttention(out, q, k, v, nil, base); err != nil {
		t.Fatalf("backend poisoned after validation: %v", err)
	}
}

func BenchmarkVulkanEmbedding(b *testing.B) {
	backend := NewBackend()
	if !backend.Available() {
		backend.Close()
		b.Skip("vulkan unavailable")
	}
	defer backend.Close()
	rng := rand.New(rand.NewPCG(5, 7))
	const vocab, width, count = 4096, 256, 512
	table, err := backend.Upload(randomVector(rng, vocab*width))
	if err != nil {
		b.Fatal(err)
	}
	defer table.Close()
	out, err := backend.Alloc(count * width)
	if err != nil {
		b.Fatal(err)
	}
	defer out.Close()
	ids := make([]int, count)
	for i := range ids {
		ids[i] = rng.IntN(vocab)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := backend.Embedding(out, table, ids, vocab, width, -1); err != nil {
			b.Fatal(err)
		}
	}
	if err := backend.Synchronize(); err != nil {
		b.Fatal(err)
	}
}

func BenchmarkVulkanAttention(b *testing.B) {
	backend := NewBackend()
	if !backend.Available() {
		backend.Close()
		b.Skip("vulkan unavailable")
	}
	defer backend.Close()
	rng := rand.New(rand.NewPCG(11, 13))
	const batch, heads, seq, dim = 1, 4, 64, 64
	q, err := backend.Upload(randomVector(rng, batch*heads*seq*dim))
	if err != nil {
		b.Fatal(err)
	}
	defer q.Close()
	k, err := backend.Upload(randomVector(rng, batch*heads*seq*dim))
	if err != nil {
		b.Fatal(err)
	}
	defer k.Close()
	v, err := backend.Upload(randomVector(rng, batch*heads*seq*dim))
	if err != nil {
		b.Fatal(err)
	}
	defer v.Close()
	out, err := backend.Alloc(batch * heads * seq * dim)
	if err != nil {
		b.Fatal(err)
	}
	defer out.Close()
	mask, err := backend.Upload(make([]float32, seq*seq))
	if err != nil {
		b.Fatal(err)
	}
	defer mask.Close()
	base := gpu.AttentionOptions{Batch: batch, Heads: heads, Queries: seq, Keys: seq, HeadDim: dim, ValueDim: dim, Scale: 1 / 8}
	masked := base
	masked.HasMask = true
	masked.MaskStride = [4]int{0, 0, seq, 1}
	causal := base
	causal.Causal = true
	for _, tc := range []struct {
		name string
		opts gpu.AttentionOptions
		m    *gpu.Buffer
	}{
		{"full", base, nil},
		{"causal", causal, nil},
		{"mask", masked, mask},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := backend.ScaledDotProductAttention(out, q, k, v, tc.m, tc.opts); err != nil {
					b.Fatal(err)
				}
			}
			if err := backend.Synchronize(); err != nil {
				b.Fatal(err)
			}
		})
	}
}
