package autograd

import (
	"fmt"
	"math"

	"github.com/yh2237/gograd/tensor"
)

// CustomOp registers a user-defined differentiable CPU operation in the
// autograd graph. forward computes the output data and shape from contiguous
// inputs; backward receives the upstream gradient and inputs and returns one
// gradient slice per input (nil entries are skipped).
func CustomOp(
	inputs []*Tensor,
	forward func(inputs []*Tensor) (data []float32, shape []int),
	backward func(grad []float32, inputs []*Tensor) [][]float32,
) *Tensor {
	if len(inputs) == 0 {
		panic("autograd: CustomOp requires at least one input")
	}
	if forward == nil {
		panic("autograd: CustomOp requires a forward function")
	}
	same(inputs[0], inputs[1:]...)
	if dispatchBackend("custom_op", inputs[0].Device) {
		panic("autograd: CustomOp currently supports CPU tensors")
	}
	contiguous := make([]*Tensor, len(inputs))
	for i, in := range inputs {
		contiguous[i] = in.Contiguous()
	}
	data, shape := forward(contiguous)
	if err := validateShape(shape); err != nil {
		panic(err)
	}
	if len(data) != numel(shape) {
		panic("autograd: CustomOp forward data/shape mismatch")
	}
	out := cpuAllocUninit(len(data))
	copy(out, data)
	return result(out, append([]int(nil), shape...), contiguous, func(g []float32) {
		if backward == nil {
			return
		}
		grads := backward(g, contiguous)
		if len(grads) != len(contiguous) {
			panic("autograd: CustomOp backward returned wrong number of gradients")
		}
		for i, in := range contiguous {
			if !in.RequiresGrad || grads[i] == nil {
				continue
			}
			if len(grads[i]) != in.Numel() {
				panic("autograd: CustomOp backward gradient size mismatch")
			}
			in.addGrad(grads[i])
		}
	})
}

// GradCheck verifies analytical gradients produced by Backward against central
// finite differences (f(x+eps) - f(x-eps)) / (2*eps) on CPU tensors.
// fn must return a scalar tensor. Pass eps <= 0 for default 1e-3, and atol/rtol <= 0
// for defaults (1e-2 / 1e-2, appropriate for float32 central differences).
func GradCheck(fn func(inputs ...*Tensor) *Tensor, inputs []*Tensor, eps, atol, rtol float64) error {
	if len(inputs) == 0 {
		return fmt.Errorf("autograd: GradCheck requires at least one input")
	}
	if eps <= 0 {
		eps = 1e-3
	}
	if atol <= 0 {
		atol = 1e-2
	}
	if rtol <= 0 {
		rtol = 1e-2
	}
	for _, in := range inputs {
		if err := in.checkOpen(); err != nil {
			return err
		}
		if in.Device != tensor.CPU {
			return fmt.Errorf("autograd: GradCheck requires CPU tensors")
		}
		if !in.IsContiguous() {
			return fmt.Errorf("autograd: GradCheck requires contiguous inputs")
		}
		in.ZeroGrad()
	}
	out := fn(inputs...)
	if out.Numel() != 1 {
		out.ReleaseGraph()
		return fmt.Errorf("autograd: GradCheck function must return a scalar tensor, got shape %v", out.Shape)
	}
	if err := out.Backward(); err != nil {
		out.ReleaseGraph()
		return err
	}
	out.ReleaseGraph()

	analytical := make([][]float32, len(inputs))
	for i, in := range inputs {
		if in.RequiresGrad {
			if in.Grad == nil {
				analytical[i] = make([]float32, in.Numel())
			} else {
				analytical[i] = append([]float32(nil), in.Grad...)
			}
		}
	}

	var checkErr error
	NoGrad(func() {
		for idx, in := range inputs {
			if !in.RequiresGrad {
				continue
			}
			for j := 0; j < len(in.Data); j++ {
				orig := in.Data[j]
				in.Data[j] = float32(float64(orig) + eps)
				yPlus := fn(inputs...)
				vp := float64(yPlus.Data[0])
				yPlus.ReleaseGraph()

				in.Data[j] = float32(float64(orig) - eps)
				yMinus := fn(inputs...)
				vm := float64(yMinus.Data[0])
				yMinus.ReleaseGraph()

				in.Data[j] = orig
				num := (vp - vm) / (2 * eps)
				ana := float64(analytical[idx][j])
				diff := math.Abs(ana - num)
				tol := atol + rtol*math.Abs(num)
				if math.IsNaN(diff) || diff > tol {
					checkErr = fmt.Errorf("autograd: GradCheck mismatch at input[%d][%d]: analytical=%g numerical=%g diff=%g tol=%g", idx, j, ana, num, diff, tol)
					return
				}
			}
		}
	})
	return checkErr
}

// Jacobian computes the exact reverse-mode Jacobian matrix [outNumel, inNumel]
// of fn(x) with respect to x using BackwardWithGrad.
func Jacobian(fn func(*Tensor) *Tensor, x *Tensor) (*Tensor, error) {
	if x == nil || x.Device != tensor.CPU {
		return nil, fmt.Errorf("autograd: Jacobian requires a CPU tensor")
	}
	inN := x.Numel()
	probe := x.Detach()
	probe.RequiresGrad = true
	y0 := fn(probe)
	outN := y0.Numel()
	y0.ReleaseGraph()
	probe.Close()

	jac := make([]float32, outN*inN)
	for row := 0; row < outN; row++ {
		in := x.Detach()
		in.RequiresGrad = true
		y := fn(in)
		seed := make([]float32, outN)
		seed[row] = 1
		gradOut, err := New(seed, y.Shape, tensor.CPU, false)
		if err != nil {
			y.ReleaseGraph()
			in.Close()
			return nil, err
		}
		err = y.BackwardWithGrad(gradOut)
		gradOut.Close()
		if err != nil {
			y.ReleaseGraph()
			in.Close()
			return nil, err
		}
		if in.Grad != nil {
			copy(jac[row*inN:(row+1)*inN], in.Grad)
		}
		y.ReleaseGraph()
		in.Close()
	}
	return New(jac, []int{outN, inN}, tensor.CPU, false)
}
