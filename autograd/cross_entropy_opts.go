package autograd

import (
	"fmt"
	"math"

	"github.com/yh2237/gograd/tensor"
)

type LossReduction = Reduction

// CrossEntropyOptions configures CrossEntropyWithOptions.
// IgnoreIndex is only honored when HasIgnoreIndex is true, so class 0 is never
// ignored by a zero-valued IgnoreIndex unless HasIgnoreIndex is set.
type CrossEntropyOptions struct {
	IgnoreIndex    int
	HasIgnoreIndex bool
	LabelSmoothing float32
	Weight         *Tensor
	Reduction      LossReduction
}

func CrossEntropyWithOptions(logits *Tensor, targets []int, opts CrossEntropyOptions) *Tensor {
	dispatchBackend("cross_entropy_options", logits.Device)
	if len(logits.Shape) < 2 {
		panic("autograd: cross entropy rank")
	}
	classes := logits.Shape[len(logits.Shape)-1]
	if classes < 1 {
		panic("autograd: cross entropy empty class axis")
	}
	batch := logits.Numel() / classes
	if len(targets) != batch {
		panic("autograd: cross entropy target shape")
	}
	smoothing := opts.LabelSmoothing
	if smoothing < 0 || smoothing >= 1 || math.IsNaN(float64(smoothing)) {
		panic("autograd: label smoothing must be in [0, 1)")
	}
	validateLossReduction(opts.Reduction)
	if opts.Weight != nil {
		if len(opts.Weight.Shape) != 1 || opts.Weight.Shape[0] != classes {
			panic("autograd: cross entropy weight shape")
		}
		if opts.Weight.Device != logits.Device {
			panic("autograd: mixed devices")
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
			panic("autograd: cross entropy target index")
		}
		indices[i] = target
		keep[i] = true
		active++
	}

	logp := Reshape(LogSoftmax(logits, -1), batch, classes)
	selected := Reshape(Gather(logp, 1, indices, []int{batch, 1}), batch)
	losses := MulScalar(selected, -1)
	if smoothing > 0 {
		uniform := MulScalar(Sum(logp, 1), -smoothing/float32(classes))
		losses = Add(MulScalar(losses, 1-smoothing), uniform)
	}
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
		outShape := logits.Shape[:len(logits.Shape)-1]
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

func buildKeyPaddingMask(valid []bool, batch, queries, keys, radius int, requireNonEmpty bool) []float32 {
	mask := make([]float32, batch*queries*keys)
	for b := 0; b < batch; b++ {
		for i := 0; i < queries; i++ {
			count := 0
			for j := 0; j < keys; j++ {
				if valid[b*keys+j] && (radius < 0 || (j >= i-radius && j <= i+radius)) {
					count++
				} else {
					mask[(b*queries+i)*keys+j] = -1e9
				}
			}
			if requireNonEmpty && count == 0 {
				panic("autograd: fully masked attention query")
			}
		}
	}
	return mask
}

// MakeKeyPaddingMask builds a [1, 1, seq, seq] additive attention mask (-1e9
// for masked positions) from key validity flags and an optional window radius.
func MakeKeyPaddingMask(valid []bool, radius int, device tensor.Device) (*Tensor, error) {
	if len(valid) == 0 {
		return nil, fmt.Errorf("autograd: MakeKeyPaddingMask valid must be non-empty")
	}
	seq := len(valid)
	data := buildKeyPaddingMask(valid, 1, seq, seq, radius, false)
	return New(data, []int{1, 1, seq, seq}, device, false)
}
