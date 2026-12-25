package autograd

import "math"

// KLDivLoss computes batchmean KL divergence between log-probabilities (input)
// and target probabilities (target >= 0): sum(target * (log(target) - input)) / batch.
func KLDivLoss(logProbs, targetProbs *Tensor) *Tensor {
	if !inferenceDevice(logProbs.Device) {
		dispatchBackend("kl_div_loss", logProbs.Device)
	}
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

// HuberLoss is the quadratic loss for |d| < delta and the linear loss
// delta*(|d|-0.5*delta) otherwise, where d = prediction - target.
func HuberLoss(prediction, target *Tensor, delta float32, opts ...LossOptions) *Tensor {
	if !inferenceDevice(prediction.Device) {
		dispatchBackend("huber_loss", prediction.Device)
	}
	if !(delta > 0) || math.IsInf(float64(delta), 0) {
		panic("autograd: HuberLoss requires finite positive delta")
	}
	if len(opts) > 1 {
		panic("autograd: HuberLoss accepts at most one LossOptions")
	}
	options := LossOptions{}
	if len(opts) == 1 {
		options = opts[0]
	}
	validateLossReduction(options.Reduction)
	rejectPosWeight(options)
	same(prediction, target)
	if inferenceDevice(prediction.Device) {
		ad := Abs(Sub(prediction, target))
		m := Clamp(ad, 0, delta)
		return reduceLoss(MulScalar(Mul(m, Sub(MulScalar(ad, 2), m)), 0.5), options, true)
	}
	scaled := DivScalar(Sub(prediction, target), delta)
	zero, err := ZerosLike(scaled, false)
	if err != nil {
		panic(err)
	}
	zero.ephemeral = true
	elementwise := MulScalar(SmoothL1Loss(scaled, zero, LossOptions{Reduction: ReductionNone}), delta*delta)
	return reduceLoss(elementwise, options, true)
}

// NLLLoss computes the mean negative log-likelihood for 2D [N,C]
// log-probabilities, skipping targets equal to ignoreIndex.
func NLLLoss(logProbs *Tensor, targets []int, ignoreIndex int) *Tensor {
	dispatchBackend("nll_loss", logProbs.Device)
	same(logProbs)
	if len(logProbs.Shape) != 2 {
		panic("autograd: NLLLoss requires rank-two log-probabilities")
	}
	batch, classes := logProbs.Shape[0], logProbs.Shape[1]
	if len(targets) != batch {
		panic("autograd: NLLLoss target count mismatch")
	}
	if batch == 0 || classes == 0 {
		panic("autograd: NLLLoss requires non-empty input")
	}
	indices := make([]int, batch)
	keep := make([]bool, batch)
	active := 0
	for i, target := range targets {
		if target == ignoreIndex {
			indices[i] = 0
			continue
		}
		if target < 0 || target >= classes {
			panic("autograd: NLLLoss target out of range")
		}
		indices[i] = target
		keep[i] = true
		active++
	}
	selected := Gather(logProbs, 1, indices, []int{batch, 1})
	negative := MulScalar(selected, -1)
	zero, err := ZerosLike(negative, false)
	if err != nil {
		panic(err)
	}
	zero.ephemeral = true
	total := Sum(Where(keep, negative, zero), 0, 1)
	if active == 0 {
		return MulScalar(total, 0)
	}
	return DivScalar(total, float32(active))
}

type NLLLossOptions struct {
	Reduction      Reduction
	Weight         *Tensor
	IgnoreIndex    int
	HasIgnoreIndex bool
}

// NLLLossWithOptions computes negative log-likelihood for log-probabilities of
// any rank >= 2 with optional per-class weights, ignore index, and reduction.
func NLLLossWithOptions(logProbs *Tensor, targets []int, opts NLLLossOptions) *Tensor {
	dispatchBackend("nll_loss_with_options", logProbs.Device)
	validateLossReduction(opts.Reduction)
	same(logProbs)
	if len(logProbs.Shape) < 2 {
		panic("autograd: NLLLossWithOptions requires rank >= 2 log-probabilities")
	}
	classes := logProbs.Shape[len(logProbs.Shape)-1]
	if classes < 1 {
		panic("autograd: NLLLossWithOptions empty class axis")
	}
	batch := logProbs.Numel() / classes
	if batch == 0 {
		panic("autograd: NLLLossWithOptions requires non-empty input")
	}
	if len(targets) != batch {
		panic("autograd: NLLLossWithOptions target count mismatch")
	}
	if opts.Weight != nil {
		same(logProbs, opts.Weight)
		if len(opts.Weight.Shape) != 1 || opts.Weight.Shape[0] != classes {
			panic("autograd: NLLLossWithOptions weight shape mismatch")
		}
	}
	indices := make([]int, batch)
	keep := make([]bool, batch)
	active := 0
	for i, target := range targets {
		if opts.HasIgnoreIndex && target == opts.IgnoreIndex {
			indices[i] = 0
			continue
		}
		if target < 0 || target >= classes {
			panic("autograd: NLLLossWithOptions target out of range")
		}
		indices[i] = target
		keep[i] = true
		active++
	}
	flat := Reshape(logProbs, batch, classes)
	selected := Reshape(Gather(flat, 1, indices, []int{batch, 1}), batch)
	losses := MulScalar(selected, -1)
	zero, err := ZerosLike(losses, false)
	if err != nil {
		panic(err)
	}
	zero.ephemeral = true
	losses = Where(keep, losses, zero)

	weighted := losses
	validWeight := losses
	if opts.Weight != nil {
		rowWeight := Gather(opts.Weight, 0, indices, []int{batch})
		weighted = Mul(losses, rowWeight)
		validWeight = Where(keep, rowWeight, zero)
	}

	switch opts.Reduction {
	case ReductionNone:
		outShape := logProbs.Shape[:len(logProbs.Shape)-1]
		return Reshape(weighted, outShape...)
	case ReductionSum:
		return Sum(weighted, 0)
	case ReductionMean:
		total := Sum(weighted, 0)
		if active == 0 {
			return MulScalar(total, 0)
		}
		if opts.Weight != nil {
			return Div(total, Sum(validWeight, 0))
		}
		return DivScalar(total, float32(active))
	}
	panic("autograd: invalid loss reduction")
}

type KLDivLossOptions struct {
	Reduction Reduction
	LogTarget bool
}

// KLDivLossWithOptions computes KL divergence with configurable target space
// and reduction. Unlike KLDivLoss, ReductionMean divides by the element count.
func KLDivLossWithOptions(logProbs, targets *Tensor, opts KLDivLossOptions) *Tensor {
	if !inferenceDevice(logProbs.Device) {
		dispatchBackend("kl_div_loss_with_options", logProbs.Device)
	}
	validateLossReduction(opts.Reduction)
	same(logProbs, targets)
	if len(logProbs.Shape) == 0 || len(logProbs.Shape) != len(targets.Shape) {
		panic("autograd: KLDivLossWithOptions shape mismatch")
	}
	for i := range logProbs.Shape {
		if logProbs.Shape[i] != targets.Shape[i] {
			panic("autograd: KLDivLossWithOptions shape mismatch")
		}
	}
	var elementwise *Tensor
	if opts.LogTarget {
		elementwise = Mul(Exp(targets), Sub(targets, logProbs))
	} else {
		safeTarget := Clamp(targets, 1e-30, float32(math.MaxFloat32))
		elementwise = Mul(targets, Sub(Log(safeTarget), logProbs))
	}
	switch opts.Reduction {
	case ReductionNone:
		return elementwise
	case ReductionSum:
		return Sum(elementwise, lossAxes(elementwise.Shape)...)
	case ReductionMean:
		return Mean(elementwise, lossAxes(elementwise.Shape)...)
	}
	panic("autograd: invalid loss reduction")
}

// CosineSimilarity computes cosine similarity between a and b along axis.
func CosineSimilarity(a, b *Tensor, axis int, eps float32) *Tensor {
	if !inferenceDevice(a.Device) {
		dispatchBackend("cosine_similarity", a.Device)
	}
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
