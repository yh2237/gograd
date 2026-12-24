package autograd

import (
	"fmt"
	"math"
	"slices"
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
	dispatchBackend("mse_loss", prediction.Device)
	same(prediction, target)
	difference := Sub(prediction, target)
	return reduceLoss(Mul(difference, difference), options, true)
}

// L1Loss is the mean or sum of absolute differences.
func L1Loss(prediction, target *Tensor, options LossOptions) *Tensor {
	dispatchBackend("l1_loss", prediction.Device)
	same(prediction, target)
	return reduceLoss(Abs(Sub(prediction, target)), options, true)
}

func SmoothL1Loss(prediction, target *Tensor, options LossOptions) *Tensor {
	useCUDA := dispatchBackend("smooth_l1_loss", prediction.Device)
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
		for i := start; i < end; i++ {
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
			for i := start; i < end; i++ {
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

// BCEWithLogitsLoss is the mean or sum of the binary cross-entropy of logits,
// using the max(x,0) - x*y + log(1+exp(-|x|)) form so large magnitudes stay
// finite. Targets are probabilities in [0,1]. Use it instead of computing
// log(sigmoid(x)) yourself; a probability-space BCE has to clamp its logarithm.
func BCEWithLogitsLoss(logits, target *Tensor, options LossOptions) *Tensor {
	useCUDA := dispatchBackend("bce_logits_loss", logits.Device)
	same(logits, target)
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
			for i := start; i < end; i++ {
				x, y := float64(xd[i]), float64(yd[i])
				v[i] = float32(math.Max(x, 0) - x*y + math.Log1p(math.Exp(-math.Abs(x))))
			}
		})
	} else {
		parallelFor(len(v), func(start, end int) {
			for i := start; i < end; i++ {
				xi, ti := indices(i)
				x, y := float64(logits.Data[xi]), float64(target.Data[ti])
				v[i] = float32(math.Max(x, 0) - x*y + math.Log1p(math.Exp(-math.Abs(x))))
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
