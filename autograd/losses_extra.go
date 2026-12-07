package autograd

import "math"

// KLDivLoss computes batchmean KL divergence between log-probabilities (input)
// and target probabilities (target >= 0): sum(target * (log(target) - input)) / batch.
func KLDivLoss(logProbs, targetProbs *Tensor) *Tensor {
	dispatchBackend("kl_div_loss", logProbs.Device)
	same(logProbs, targetProbs)
	if len(logProbs.Shape) == 0 || len(logProbs.Shape) != len(targetProbs.Shape) {
		panic("autograd: KLDivLoss shape mismatch")
	}
	for i := range logProbs.Shape {
		if logProbs.Shape[i] != targetProbs.Shape[i] {
			panic("autograd: KLDivLoss shape mismatch")
		}
	}
	safeTarget := Clamp(targetProbs, 1e-30, float32(math.MaxFloat32))
	term := Mul(targetProbs, Sub(Log(safeTarget), logProbs))
	axes := make([]int, len(logProbs.Shape))
	for i := range axes {
		axes[i] = i
	}
	return DivScalar(Sum(term, axes...), float32(logProbs.Shape[0]))
}

// CosineSimilarity computes cosine similarity between a and b along axis.
func CosineSimilarity(a, b *Tensor, axis int, eps float32) *Tensor {
	dispatchBackend("cosine_similarity", a.Device)
	same(a, b)
	if len(a.Shape) != len(b.Shape) || len(a.Shape) == 0 {
		panic("autograd: CosineSimilarity shape mismatch")
	}
	for i := range a.Shape {
		if a.Shape[i] != b.Shape[i] {
			panic("autograd: CosineSimilarity shape mismatch")
		}
	}
	if axis < 0 {
		axis += len(a.Shape)
	}
	if axis < 0 || axis >= len(a.Shape) {
		panic("autograd: CosineSimilarity axis out of range")
	}
	if eps <= 0 {
		eps = 1e-8
	}
	dot := Sum(Mul(a, b), axis)
	na := Sqrt(AddScalar(Sum(Mul(a, a), axis), eps*eps))
	nb := Sqrt(AddScalar(Sum(Mul(b, b), axis), eps*eps))
	denom := Clamp(Mul(na, nb), eps, float32(math.MaxFloat32))
	return Div(dot, denom)
}
