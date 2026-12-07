package autograd

import (
	"fmt"
	"math"
	"math/rand"
	"sort"

	"github.com/yh2237/gograd/tensor"
)

// TransformerDecoderLayer implements a Pre-Norm Llama-style decoder block:
// RMSNorm -> GroupedQueryAttention (RoPE + optional KVCache) -> Residual ->
// RMSNorm -> SwiGLU -> Residual.
type TransformerDecoderLayer struct {
	Module
	ModelDim int
	FFNDim   int
	Eps      float32
	AttnNorm *Tensor
	FFNNorm  *Tensor
	Attn     *GroupedQueryAttention
	W1       *Tensor // [ffnDim, modelDim]
	W2       *Tensor // [modelDim, ffnDim]
	W3       *Tensor // [ffnDim, modelDim]
}

func NewTransformerDecoderLayer(modelDim, numHeads, numKVHeads, ffnDim int, device tensor.Device) (*TransformerDecoderLayer, error) {
	if modelDim <= 0 || ffnDim <= 0 {
		return nil, fmt.Errorf("autograd: invalid TransformerDecoderLayer dims")
	}
	attn, err := NewGroupedQueryAttention(modelDim, numHeads, numKVHeads, device)
	if err != nil {
		return nil, err
	}
	attn.UseRoPE = true
	ones := make([]float32, modelDim)
	for i := range ones {
		ones[i] = 1
	}
	attnNorm, err := New(ones, []int{modelDim}, device, true)
	if err != nil {
		return nil, err
	}
	ffnNorm, err := New(ones, []int{modelDim}, device, true)
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewSource(7))
	initW := func(outDim, inDim int) (*Tensor, error) {
		scale := float32(1 / math.Sqrt(float64(inDim)))
		vals := make([]float32, outDim*inDim)
		for i := range vals {
			vals[i] = float32(rng.NormFloat64()) * scale
		}
		return New(vals, []int{outDim, inDim}, device, true)
	}
	w1, err := initW(ffnDim, modelDim)
	if err != nil {
		return nil, err
	}
	w2, err := initW(modelDim, ffnDim)
	if err != nil {
		return nil, err
	}
	w3, err := initW(ffnDim, modelDim)
	if err != nil {
		return nil, err
	}
	l := &TransformerDecoderLayer{
		ModelDim: modelDim,
		FFNDim:   ffnDim,
		Eps:      1e-5,
		AttnNorm: attnNorm,
		FFNNorm:  ffnNorm,
		Attn:     attn,
		W1:       w1,
		W2:       w2,
		W3:       w3,
	}
	l.Parameters = []Parameter{
		{Name: "attn_norm.weight", Value: attnNorm},
		{Name: "ffn_norm.weight", Value: ffnNorm},
		{Name: "ffn.w1", Value: w1},
		{Name: "ffn.w2", Value: w2},
		{Name: "ffn.w3", Value: w3},
	}
	l.Children = []NamedModule{
		{Name: "attn", Module: &attn.Module},
	}
	return l, nil
}

func (l *TransformerDecoderLayer) Forward(x, mask *Tensor, cache *KVCache) *Tensor {
	h := Add(x, l.Attn.Forward(RMSNormLast(x, l.AttnNorm, l.Eps), mask, cache))
	return Add(h, SwiGLUProjection(RMSNormLast(h, l.FFNNorm, l.Eps), l.W1, l.W2, l.W3))
}

// SampleToken selects a token index from unnormalized logits using greedy
// decoding (temperature <= 0) or temperature + top-K + top-P (nucleus) sampling.
func SampleToken(logits []float32, temperature float32, topK int, topP float32, rng *rand.Rand) int {
	if len(logits) == 0 {
		panic("autograd: SampleToken requires non-empty logits")
	}
	if temperature <= 0 {
		best := 0
		for i := 1; i < len(logits); i++ {
			if logits[i] > logits[best] {
				best = i
			}
		}
		return best
	}
	type candidate struct {
		idx   int
		logit float32
		prob  float64
	}
	cands := make([]candidate, len(logits))
	invT := 1.0 / float64(temperature)
	maxL := float64(logits[0]) * invT
	for i, v := range logits {
		scaled := float64(v) * invT
		if scaled > maxL {
			maxL = scaled
		}
		cands[i] = candidate{idx: i, logit: float32(scaled)}
	}
	sort.Slice(cands, func(i, j int) bool { return cands[i].logit > cands[j].logit })
	if topK > 0 && topK < len(cands) {
		cands = cands[:topK]
	}
	var sum float64
	for i := range cands {
		p := math.Exp(float64(cands[i].logit) - maxL)
		cands[i].prob = p
		sum += p
	}
	for i := range cands {
		cands[i].prob /= sum
	}
	if topP > 0 && topP < 1 {
		var cum float64
		cut := len(cands)
		for i := range cands {
			cum += cands[i].prob
			if cum >= float64(topP) {
				cut = i + 1
				break
			}
		}
		cands = cands[:cut]
		sum = 0
		for i := range cands {
			sum += cands[i].prob
		}
		for i := range cands {
			cands[i].prob /= sum
		}
	}
	var u float64
	if rng != nil {
		u = rng.Float64()
	} else {
		u = rand.Float64()
	}
	var acc float64
	for _, c := range cands {
		acc += c.prob
		if u <= acc {
			return c.idx
		}
	}
	return cands[len(cands)-1].idx
}
