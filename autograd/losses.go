package autograd

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"

	"github.com/yh2237/gograd/tensor"
)

// Reduction selects how a loss combines its per-element values.
type Reduction int

const (
	// ReductionMean is the default reduction.
	ReductionMean Reduction = iota
	// ReductionSum adds the weighted values without dividing.
	ReductionSum
	// ReductionNone returns the elementwise loss without reducing.
	ReductionNone
)

type LossOptions struct {
	Reduction Reduction
	// Weight broadcasts with the elementwise loss on the same device. A
	// weighted mean divides by the sum of the broadcast weights for MSELoss,
	// L1Loss and SmoothL1Loss, or by the element count for BCEWithLogitsLoss.
	Weight *Tensor
	// PosWeight is supported only by BCEWithLogitsLoss and broadcasts like Weight.
	PosWeight *Tensor
}

func rejectPosWeight(options LossOptions) {
	if options.PosWeight != nil {
		panic("autograd: PosWeight is only supported by BCEWithLogitsLoss")
	}
}

// lossAxes lists every axis of a shape so a reduction covers all elements. Sum
// and Mean with no axes reduce nothing, which is why the axes are explicit.
func lossAxes(shape []int) []int {
	axes := make([]int, len(shape))
	for i := range axes {
		axes[i] = i
	}
	return axes
}

func reduceLoss(elementwise *Tensor, options LossOptions, divideByWeightSum bool) *Tensor {
	switch options.Reduction {
	case ReductionMean, ReductionSum, ReductionNone:
	default:
		panic("autograd: invalid loss reduction")
	}
	weighted := elementwise
	weight := options.Weight
	if weight != nil {
		same(elementwise, weight)
		weighted = Mul(elementwise, weight)
	}
	if options.Reduction == ReductionNone {
		return weighted
	}
	axes := lossAxes(weighted.Shape)
	if options.Reduction == ReductionSum {
		return Sum(weighted, axes...)
	}
	if weight != nil && divideByWeightSum && weighted.Numel() != 0 {
		divisor := Sum(weight, lossAxes(weight.Shape)...)
		if copies := weighted.Numel() / weight.Numel(); copies != 1 {
			divisor = MulScalar(divisor, float32(copies))
		}
		return Div(Sum(weighted, axes...), divisor)
	}
	return Mean(weighted, axes...)
}

// MSELoss is the mean or sum of squared differences. It is the generic
// replacement for composing Sub/Mul/Mean per example.
func MSELoss(prediction, target *Tensor, options LossOptions) *Tensor {
	useCUDA := dispatchBackend("mse_loss", prediction.Device)
	validateLossReduction(options.Reduction)
	rejectPosWeight(options)
	same(prediction, target)
	if !useCUDA && prediction.Device == tensor.CPU && options.Weight == nil && slices.Equal(prediction.Shape, target.Shape) {
		return cpuMSELoss(prediction, target, options)
	}
	difference := Sub(prediction, target)
	return reduceLoss(Mul(difference, difference), options, true)
}

// L1Loss is the mean or sum of absolute differences.
func L1Loss(prediction, target *Tensor, options LossOptions) *Tensor {
	useCUDA := dispatchBackend("l1_loss", prediction.Device)
	validateLossReduction(options.Reduction)
	rejectPosWeight(options)
	same(prediction, target)
	if !useCUDA && prediction.Device == tensor.CPU && options.Weight == nil && slices.Equal(prediction.Shape, target.Shape) {
		return cpuL1Loss(prediction, target, options)
	}
	return reduceLoss(Abs(Sub(prediction, target)), options, true)
}

func cpuLossSum(n int, sumRange func(start, end int) float32) float64 {
	workers := min(runtime.GOMAXPROCS(0), n, n/65536)
	if workers < 2 {
		return float64(sumRange(0, n))
	}
	partials := make([]float64, workers)
	var wg sync.WaitGroup
	for w := 1; w < workers; w++ {
		start, end := n*w/workers, n*(w+1)/workers
		wg.Add(1)
		go func(w, start, end int) {
			defer wg.Done()
			partials[w] = float64(sumRange(start, end))
		}(w, start, end)
	}
	partials[0] = float64(sumRange(0, n/workers))
	wg.Wait()
	var total float64
	for _, p := range partials {
		total += p
	}
	return total
}

func validateLossReduction(r Reduction) {
	switch r {
	case ReductionMean, ReductionSum, ReductionNone:
	default:
		panic("autograd: invalid loss reduction")
	}
}

func cpuMSELoss(prediction, target *Tensor, options LossOptions) *Tensor {
	validateLossReduction(options.Reduction)
	pred, tgt := prediction, target
	if !pred.IsContiguous() {
		pred = pred.Contiguous()
	}
	if !tgt.IsContiguous() {
		tgt = tgt.Contiguous()
	}
	n := pred.Numel()
	xd, td := pred.Data, tgt.Data
	reduced := options.Reduction != ReductionNone
	var out []float32
	var shape []int
	if reduced {
		total := cpuLossSum(n, func(start, end int) float32 {
			var sum float32
			i := start
			if useCPUAVX2 && end-start >= 8 {
				sum = mseLossFwdAVX(&xd[start], &td[start], end-start)
				i += (end - start) &^ 7
			}
			for ; i < end; i++ {
				d := xd[i] - td[i]
				sum += d * d
			}
			return sum
		})
		if options.Reduction == ReductionMean {
			total /= float64(n)
		}
		out = cpuAllocUninit(1)
		out[0] = float32(total)
		shape = []int{}
	} else {
		out = cpuAllocUninit(n)
		parallelFor(n, func(start, end int) {
			for i := start; i < end; i++ {
				d := xd[i] - td[i]
				out[i] = d * d
			}
		})
		shape = append(make([]int, 0, len(pred.Shape)), pred.Shape...)
	}
	return result(out, shape, []*Tensor{pred, tgt}, func(g []float32) {
		dx := pred.ensureGradCPU()
		dt := tgt.ensureGradCPU()
		if dx == nil && dt == nil {
			return
		}
		if !reduced {
			parallelFor(len(g), func(start, end int) {
				for i := start; i < end; i++ {
					u := g[i] * 2 * (xd[i] - td[i])
					if dx != nil {
						dx[i] += u
					}
					if dt != nil {
						dt[i] -= u
					}
				}
			})
			return
		}
		scale := g[0]
		if options.Reduction == ReductionMean {
			scale /= float32(n)
		}
		scale *= 2
		parallelFor(n, func(start, end int) {
			i := start
			if useCPUAVX2 && end-start >= 8 {
				k := (end - start) &^ 7
				if dx != nil {
					mseLossBwdAVX(&dx[start], &xd[start], &td[start], k, scale)
				}
				if dt != nil {
					mseLossBwdAVX(&dt[start], &xd[start], &td[start], k, -scale)
				}
				i += k
			}
			for ; i < end; i++ {
				u := scale * (xd[i] - td[i])
				if dx != nil {
					dx[i] += u
				}
				if dt != nil {
					dt[i] -= u
				}
			}
		})
	})
}

func cpuL1Loss(prediction, target *Tensor, options LossOptions) *Tensor {
	validateLossReduction(options.Reduction)
	pred, tgt := prediction, target
	if !pred.IsContiguous() {
		pred = pred.Contiguous()
	}
	if !tgt.IsContiguous() {
		tgt = tgt.Contiguous()
	}
	n := pred.Numel()
	xd, td := pred.Data, tgt.Data
	reduced := options.Reduction != ReductionNone
	var out []float32
	var shape []int
	if reduced {
		total := cpuLossSum(n, func(start, end int) float32 {
			var sum float32
			i := start
			if useCPUAVX2 && end-start >= 8 {
				sum = l1LossFwdAVX(&xd[start], &td[start], end-start)
				i += (end - start) &^ 7
			}
			for ; i < end; i++ {
				sum += float32(math.Abs(float64(xd[i] - td[i])))
			}
			return sum
		})
		if options.Reduction == ReductionMean {
			total /= float64(n)
		}
		out = cpuAllocUninit(1)
		out[0] = float32(total)
		shape = []int{}
	} else {
		out = cpuAllocUninit(n)
		parallelFor(n, func(start, end int) {
			for i := start; i < end; i++ {
				out[i] = float32(math.Abs(float64(xd[i] - td[i])))
			}
		})
		shape = append(make([]int, 0, len(pred.Shape)), pred.Shape...)
	}
	return result(out, shape, []*Tensor{pred, tgt}, func(g []float32) {
		dx := pred.ensureGradCPU()
		dt := tgt.ensureGradCPU()
		if dx == nil && dt == nil {
			return
		}
		var scale float32
		if reduced {
			scale = g[0]
			if options.Reduction == ReductionMean {
				scale /= float32(n)
			}
		}
		parallelFor(n, func(start, end int) {
			i := start
			if reduced && useCPUAVX2 && end-start >= 8 {
				k := (end - start) &^ 7
				if dx != nil {
					l1LossBwdAVX(&dx[start], &xd[start], &td[start], k, scale)
				}
				if dt != nil {
					l1LossBwdAVX(&dt[start], &xd[start], &td[start], k, -scale)
				}
				i += k
			}
			for ; i < end; i++ {
				d := xd[i] - td[i]
				var u float32
				if d > 0 {
					u = scale
					if !reduced {
						u = g[i]
					}
				} else if d < 0 {
					u = -scale
					if !reduced {
						u = -g[i]
					}
				}
				if dx != nil {
					dx[i] += u
				}
				if dt != nil {
					dt[i] -= u
				}
			}
		})
	})
}

func SmoothL1Loss(prediction, target *Tensor, options LossOptions) *Tensor {
	useCUDA := dispatchBackend("smooth_l1_loss", prediction.Device)
	validateLossReduction(options.Reduction)
	rejectPosWeight(options)
	same(prediction, target)
	shape := bshape(prediction.Shape, target.Shape)
	if useCUDA {
		if !slices.Equal(prediction.Shape, shape) {
			prediction = Expand(prediction, shape...)
		}
		if !slices.Equal(target.Shape, shape) {
			target = Expand(target, shape...)
		}
		return reduceLoss(gpuSmoothL1(prediction.Contiguous(), target.Contiguous()), options, true)
	}
	prediction, target = prediction.Contiguous(), target.Contiguous()
	predIndex, targetIndex := makeBroadcastIndex(shape, prediction.Shape), makeBroadcastIndex(shape, target.Shape)
	equal := predIndex.kind == 1 && targetIndex.kind == 1
	indices := func(i int) (int, int) {
		if equal {
			return i, i
		}
		return predIndex.at(i), targetIndex.at(i)
	}
	v := cpuAllocUninit(numel(shape))
	parallelFor(len(v), func(start, end int) {
		i := start
		if equal && useCPUAVX2 && end-start >= 8 {
			smoothL1FwdAVX(&v[start], &prediction.Data[start], &target.Data[start], end-start)
			i += (end - start) &^ 7
		}
		for ; i < end; i++ {
			xi, ti := indices(i)
			d := prediction.Data[xi] - target.Data[ti]
			ad := float32(math.Abs(float64(d)))
			if ad < 1 {
				v[i] = .5 * d * d
			} else {
				v[i] = ad - .5
			}
		}
	})
	elementwise := result(v, shape, []*Tensor{prediction, target}, func(g []float32) {
		var dx, dt []float32
		if prediction.RequiresGrad {
			dx = cpuAlloc(prediction.Numel())
			defer cpuRelease(dx)
		}
		if target.RequiresGrad {
			dt = cpuAlloc(target.Numel())
			defer cpuRelease(dt)
		}
		back := func(start, end int) {
			i := start
			if equal && useCPUAVX2 && end-start >= 8 {
				k := (end - start) &^ 7
				if dx != nil {
					smoothL1BwdAVX(&dx[start], &prediction.Data[start], &target.Data[start], &g[start], k, 1)
				}
				if dt != nil {
					smoothL1BwdAVX(&dt[start], &prediction.Data[start], &target.Data[start], &g[start], k, -1)
				}
				i += k
			}
			for ; i < end; i++ {
				xi, ti := indices(i)
				d := prediction.Data[xi] - target.Data[ti]
				s := d
				if !(float32(math.Abs(float64(d))) < 1) {
					if d > 0 {
						s = 1
					} else if d < 0 {
						s = -1
					}
				}
				u := g[i] * s
				if dx != nil {
					dx[xi] += u
				}
				if dt != nil {
					dt[ti] -= u
				}
			}
		}
		if equal {
			parallelFor(len(g), back)
		} else {
			back(0, len(g))
		}
		prediction.addGrad(dx)
		target.addGrad(dt)
	})
	return reduceLoss(elementwise, options, true)
}

// bceLogits32 evaluates the stable BCE-with-logits form for one element.
func bceLogits32(x, y float32) float32 {
	xf := float64(x)
	return float32(math.Max(xf, 0) - xf*float64(y) + math.Log1p(math.Exp(-math.Abs(xf))))
}

// cpuBCELogitsBackward accumulates dx and dt for an equal-shape, unweighted BCE.
func cpuBCELogitsBackward(x, y, dx, dt []float32, scale float32) {
	parallelFor(len(x), func(start, end int) {
		k := end - start
		if useCPUAVX2 && k >= 8 {
			m := k &^ 7
			if dx != nil {
				sig := cpuAllocUninit(k)
				sigmoidFwdAVX(&sig[0], &x[start], k)
				for i := m; i < k; i++ {
					sig[i] = sigmoid32(x[start+i])
				}
				subAVX(&sig[0], &sig[0], &y[start], k)
				for i := m; i < k; i++ {
					sig[i] -= y[start+i]
				}
				axpyAVX(&dx[start], &sig[0], k, scale)
				for i := m; i < k; i++ {
					dx[start+i] += scale * sig[i]
				}
				cpuRelease(sig)
			}
			if dt != nil {
				bceLogitsBwdDtAVX(&dt[start], &x[start], k, -scale)
				for i := m; i < k; i++ {
					dt[start+i] -= scale * x[start+i]
				}
			}
			return
		}
		for i := start; i < end; i++ {
			if dx != nil {
				dx[i] += scale * (sigmoid32(x[i]) - y[i])
			}
			if dt != nil {
				dt[i] -= scale * x[i]
			}
		}
	})
}

// cpuBCELogitsReduced computes the reduced loss in one pass while keeping the
// compact elementwise->reduction graph shape.
func cpuBCELogitsReduced(logits, target *Tensor, options LossOptions) *Tensor {
	n := logits.Numel()
	xd, td := logits.Data, target.Data
	total := cpuLossSum(n, func(start, end int) float32 {
		var sum float32
		i := start
		if useCPUAVX2 && end-start >= 8 {
			sum = bceLogitsFwdAVX(&xd[start], &td[start], end-start)
			i += (end - start) &^ 7
		}
		for ; i < end; i++ {
			sum += bceLogits32(xd[i], td[i])
		}
		return sum
	})
	if options.Reduction == ReductionMean {
		total /= float64(n)
	}
	elementwise := result(nil, logits.Shape, []*Tensor{logits, target}, nil)
	out := cpuAllocUninit(1)
	out[0] = float32(total)
	return result(out, []int{}, []*Tensor{elementwise}, func(g []float32) {
		scale := g[0]
		if options.Reduction == ReductionMean {
			scale /= float32(n)
		}
		dx := logits.ensureGradCPU()
		dt := target.ensureGradCPU()
		if (dx == nil && dt == nil) || n == 0 {
			return
		}
		cpuBCELogitsBackward(logits.Data, target.Data, dx, dt, scale)
	})
}

// BCEWithLogitsLoss is the mean or sum of the binary cross-entropy of logits,
// using the max(x,0) - x*y + log(1+exp(-|x|)) form so large magnitudes stay
// finite. Targets are probabilities in [0,1]. Use it instead of computing
// log(sigmoid(x)) yourself; a probability-space BCE has to clamp its logarithm.
func BCEWithLogitsLoss(logits, target *Tensor, options LossOptions) *Tensor {
	useCUDA := dispatchBackend("bce_logits_loss", logits.Device)
	validateLossReduction(options.Reduction)
	same(logits, target)
	if options.PosWeight != nil {
		same(logits, target, options.PosWeight)
		return bceWithLogitsPosWeight(logits, target, options)
	}
	shape := bshape(logits.Shape, target.Shape)
	if useCUDA {
		// The fused kernels operate on equal, compact shapes. Expand preserves
		// the composed loss's broadcasting and sums broadcast adjoints in VJP.
		if !slices.Equal(logits.Shape, shape) {
			logits = Expand(logits, shape...)
		}
		if !slices.Equal(target.Shape, shape) {
			target = Expand(target, shape...)
		}
		return reduceLoss(gpuBCELogits(logits.Contiguous(), target.Contiguous()), options, false)
	}
	logits, target = logits.Contiguous(), target.Contiguous()
	if options.Weight == nil && options.Reduction != ReductionNone && slices.Equal(logits.Shape, target.Shape) {
		return cpuBCELogitsReduced(logits, target, options)
	}
	logitIndex, targetIndex := makeBroadcastIndex(shape, logits.Shape), makeBroadcastIndex(shape, target.Shape)
	equal := logitIndex.kind == 1 && targetIndex.kind == 1
	indices := func(i int) (int, int) {
		if equal {
			return i, i
		}
		return logitIndex.at(i), targetIndex.at(i)
	}
	v := cpuAllocUninit(numel(shape))
	if equal {
		xd, yd := logits.Data, target.Data
		parallelFor(len(v), func(start, end int) {
			i := start
			if useCPUAVX2 && end-start >= 8 {
				k := (end - start) &^ 7
				bceLogitsFwdElemAVX(&v[start], &xd[start], &yd[start], k)
				i += k
			}
			for ; i < end; i++ {
				v[i] = bceLogits32(xd[i], yd[i])
			}
		})
	} else {
		parallelFor(len(v), func(start, end int) {
			for i := start; i < end; i++ {
				xi, ti := indices(i)
				v[i] = bceLogits32(logits.Data[xi], target.Data[ti])
			}
		})
	}
	elementwise := result(v, shape, []*Tensor{logits, target}, func(g []float32) {
		dx := logits.ensureGradCPU()
		dt := target.ensureGradCPU()
		if equal {
			xd, yd := logits.Data, target.Data
			parallelFor(len(g), func(start, end int) {
				if dx != nil {
					n := end - start
					if useCPUAVX2 && n >= 8 {
						sig := cpuAllocUninit(n)
						defer cpuRelease(sig)
						sigmoidFwdAVX(&sig[0], &xd[start], n)
						k := n &^ 7
						for ; k < n; k++ {
							sig[k] = sigmoid32(xd[start+k])
						}
						subAVX(&sig[0], &sig[0], &yd[start], n)
						for k = n &^ 7; k < n; k++ {
							sig[k] -= yd[start+k]
						}
						avxMulAccum(dx[start:end], g[start:end], sig)
					} else {
						for i := start; i < end; i++ {
							dx[i] += g[i] * (sigmoid32(xd[i]) - yd[i])
						}
					}
				}
				if dt != nil {
					for i := start; i < end; i++ {
						dt[i] -= g[i] * xd[i]
					}
				}
			})
			return
		}
		for i := 0; i < len(g); i++ {
			xi, ti := indices(i)
			x := logits.Data[xi]
			if dx != nil {
				dx[xi] += g[i] * (sigmoid32(x) - target.Data[ti])
			}
			if dt != nil {
				dt[ti] -= g[i] * x
			}
		}
	})
	return reduceLoss(elementwise, options, false)
}

func bceWithLogitsPosWeight(logits, target *Tensor, options LossOptions) *Tensor {
	posWeight := options.PosWeight
	stable := Add(Log1p(Exp(Neg(Abs(logits)))), ReLU(Neg(logits)))
	logWeight := AddScalar(Mul(SubScalar(posWeight, 1), target), 1)
	elementwise := Add(Mul(AddScalar(Neg(target), 1), logits), Mul(logWeight, stable))
	return reduceLoss(elementwise, options, false)
}

// LossReduction names the reduction for error messages and diagnostics.
func (r Reduction) String() string {
	switch r {
	case ReductionMean:
		return "mean"
	case ReductionSum:
		return "sum"
	case ReductionNone:
		return "none"
	default:
		return fmt.Sprintf("unknown(%d)", int(r))
	}
}
