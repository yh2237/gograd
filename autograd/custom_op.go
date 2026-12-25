package autograd

import (
	"fmt"
	"math"

	"github.com/yh2237/gograd/cuda"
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
		return customOpCUDA(inputs, forward, backward)
	}
	contiguous := make([]*Tensor, len(inputs))
	var temps []*Tensor
	done := false
	defer func() {
		if done {
			return
		}
		for _, c := range temps {
			c.Close()
		}
	}()
	for i, in := range inputs {
		c := in.Contiguous()
		contiguous[i] = c
		if c != in {
			temps = append(temps, c)
		}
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
	r := result(out, append([]int(nil), shape...), contiguous, func(g []float32) {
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
	for _, c := range temps {
		c.Close()
	}
	done = true
	return r
}

func customOpCUDA(
	inputs []*Tensor,
	forward func(inputs []*Tensor) (data []float32, shape []int),
	backward func(grad []float32, inputs []*Tensor) [][]float32,
) *Tensor {
	contiguous := make([]*Tensor, len(inputs))
	cpuInputs := make([]*Tensor, len(inputs))
	pooled := make([][]float32, len(inputs))
	var temps []*Tensor
	done := false
	defer func() {
		if done {
			return
		}
		for _, c := range temps {
			c.Close()
		}
		for _, b := range pooled {
			cpuRelease(b)
		}
	}()
	for i, in := range inputs {
		c := in.Contiguous()
		contiguous[i] = c
		if c != in {
			temps = append(temps, c)
		}
		host, err := c.ToHost()
		if err != nil {
			panic(err)
		}
		buf := cpuAllocUninit(len(host))
		copy(buf, host)
		pooled[i] = buf
		cpuInputs[i] = newCPUTensor(buf, append([]int(nil), c.Shape...), c.RequiresGrad)
	}
	data, shape := forward(cpuInputs)
	if err := validateShape(shape); err != nil {
		panic(err)
	}
	if len(data) != numel(shape) {
		panic("autograd: CustomOp forward data/shape mismatch")
	}
	outBuf := mustAlloc(len(data))
	if err := outBuf.CopyFromHost(floatBytes(data)); err != nil {
		outBuf.Free()
		panic(err)
	}
	outNumel := len(data)
	savedInputs := cpuInputs
	savedPooled := pooled
	r := resultGPU(outBuf, append([]int(nil), shape...), contiguous, func(g *cuda.Buffer) {
		if backward == nil {
			return
		}
		gHost := make([]float32, outNumel)
		if err := g.CopyToHost(floatBytes(gHost)); err != nil {
			panic(err)
		}
		grads := backward(gHost, savedInputs)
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
			dst := in.ensureGradGPU()
			if dst == nil {
				continue
			}
			tmp := mustAlloc(len(grads[i]))
			if err := tmp.CopyFromHost(floatBytes(grads[i])); err != nil {
				tmp.Free()
				panic(err)
			}
			addDevice(dst, tmp, len(grads[i]))
			tmp.Free()
		}
	})
	for _, c := range temps {
		c.Close()
	}
	if r.RequiresGrad && backward != nil {
		r.auxCPU = savedPooled
	} else {
		for _, b := range savedPooled {
			cpuRelease(b)
		}
	}
	done = true
	return r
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

// HVP computes the Hessian-vector product H(x)*v for a scalar-valued fn(x)
// using central differences of exact reverse-mode gradients in 2 backward passes.
func HVP(fn func(*Tensor) *Tensor, x, v *Tensor, eps float64) (*Tensor, error) {
	if x == nil || v == nil || x.Device != tensor.CPU || v.Device != tensor.CPU || x.Numel() != v.Numel() {
		return nil, fmt.Errorf("autograd: HVP requires matching CPU tensors")
	}
	if eps <= 0 {
		eps = 1e-3
	}
	n := x.Numel()
	xPlus := make([]float32, n)
	xMinus := make([]float32, n)
	for i := 0; i < n; i++ {
		xPlus[i] = float32(float64(x.Data[i]) + eps*float64(v.Data[i]))
		xMinus[i] = float32(float64(x.Data[i]) - eps*float64(v.Data[i]))
	}
	gradAt := func(vals []float32) ([]float32, error) {
		in, err := New(vals, x.Shape, tensor.CPU, true)
		if err != nil {
			return nil, err
		}
		defer in.Close()
		y := fn(in)
		if y.Numel() != 1 {
			y.ReleaseGraph()
			return nil, fmt.Errorf("autograd: HVP requires scalar output")
		}
		if err := y.Backward(); err != nil {
			y.ReleaseGraph()
			return nil, err
		}
		g := make([]float32, n)
		if in.Grad != nil {
			copy(g, in.Grad)
		}
		y.ReleaseGraph()
		return g, nil
	}
	gp, err := gradAt(xPlus)
	if err != nil {
		return nil, err
	}
	gm, err := gradAt(xMinus)
	if err != nil {
		return nil, err
	}
	out := make([]float32, n)
	inv2e := 1.0 / (2.0 * eps)
	for i := 0; i < n; i++ {
		out[i] = float32((float64(gp[i]) - float64(gm[i])) * inv2e)
	}
	return New(out, x.Shape, tensor.CPU, false)
}

// JVP computes (fn(x), J(x)*v) via central directional differences.
func JVP(fn func(*Tensor) *Tensor, x, v *Tensor, eps float64) (*Tensor, *Tensor, error) {
	if x == nil || v == nil || x.Device != tensor.CPU || v.Device != tensor.CPU || x.Numel() != v.Numel() {
		return nil, nil, fmt.Errorf("autograd: JVP requires matching CPU tensors")
	}
	if eps <= 0 {
		eps = 1e-3
	}
	n := x.Numel()
	xPlus := make([]float32, n)
	xMinus := make([]float32, n)
	for i := 0; i < n; i++ {
		xPlus[i] = float32(float64(x.Data[i]) + eps*float64(v.Data[i]))
		xMinus[i] = float32(float64(x.Data[i]) - eps*float64(v.Data[i]))
	}
	var y0, yp, ym *Tensor
	var outShape []int
	var outVals []float32
	NoGrad(func() {
		in0 := x.Detach()
		y0 = fn(in0).Detach()
		in0.Close()
		outShape = append([]int(nil), y0.Shape...)

		ip, _ := New(xPlus, x.Shape, tensor.CPU, false)
		yp = fn(ip)
		im, _ := New(xMinus, x.Shape, tensor.CPU, false)
		ym = fn(im)
		outVals = make([]float32, y0.Numel())
		inv2e := 1.0 / (2.0 * eps)
		for i := range outVals {
			outVals[i] = float32((float64(yp.Data[i]) - float64(ym.Data[i])) * inv2e)
		}
		yp.ReleaseGraph()
		ym.ReleaseGraph()
		ip.Close()
		im.Close()
	})
	jv, err := New(outVals, outShape, tensor.CPU, false)
	if err != nil {
		y0.Close()
		return nil, nil, err
	}
	return y0, jv, nil
}
