package autograd

import (
	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

// Checkpoint trades compute for memory by running fn under NoGrad during forward
// and recomputing its intermediate graph on demand during backward.
func Checkpoint(fn func(inputs ...*Tensor) *Tensor, inputs ...*Tensor) *Tensor {
	if fn == nil {
		panic("autograd: Checkpoint requires a forward function")
	}
	if len(inputs) == 0 {
		panic("autograd: Checkpoint requires at least one input")
	}
	same(inputs[0], inputs[1:]...)
	device := inputs[0].Device
	useCUDA := dispatchBackend("checkpoint", device)
	ctx, req := graphRecording(inputs)
	if !req {
		return fn(inputs...)
	}

	scope := ctx
	if scope == nil {
		scope = &defaultExecutionContext
	}
	var detachedOut *Tensor
	scope.NoGrad(func() {
		y := fn(inputs...)
		detachedOut = y.Detach()
		y.ReleaseGraph()
	})
	defer detachedOut.Close()

	savedInputs := append([]*Tensor(nil), inputs...)
	if useCUDA {
		outBuf := mustAlloc(detachedOut.Numel())
		if err := copyDevice(outBuf, detachedOut.buf, detachedOut.Numel()); err != nil {
			outBuf.Free()
			panic(err)
		}
		return resultGPU(outBuf, detachedOut.Shape, savedInputs, func(g *cuda.Buffer) {
			clones := make([]*Tensor, len(savedInputs))
			for i, in := range savedInputs {
				c := in.Detach()
				c.RequiresGrad = in.RequiresGrad
				c.execution = ctx
				clones[i] = c
			}
			defer func() {
				for _, c := range clones {
					c.Close()
				}
			}()
			gradBuf := mustAlloc(detachedOut.Numel())
			if err := copyDevice(gradBuf, g, detachedOut.Numel()); err != nil {
				gradBuf.Free()
				panic(err)
			}
			up := &Tensor{
				Shape:     append([]int(nil), detachedOut.Shape...),
				Strides:   strides(detachedOut.Shape),
				DType:     Float32,
				Device:    tensor.CUDA,
				buf:       gradBuf,
				storage:   deviceStorage(gradBuf),
				execution: ctx,
			}
			defer up.Close()

			recomputed := fn(clones...)
			defer recomputed.ReleaseGraph()
			if err := recomputed.BackwardWithGrad(up); err != nil {
				panic(err)
			}
			for i, in := range savedInputs {
				if !in.RequiresGrad || clones[i].gradBuf == nil {
					continue
				}
				in.copyOrAddGradGPU(clones[i].gradBuf, in.Numel())
			}
		})
	}

	out := cpuAllocUninit(detachedOut.Numel())
	copy(out, detachedOut.Data)
	return result(out, append([]int(nil), detachedOut.Shape...), savedInputs, func(g []float32) {
		clones := make([]*Tensor, len(savedInputs))
		for i, in := range savedInputs {
			c := in.Detach()
			c.RequiresGrad = in.RequiresGrad
			c.execution = ctx
			clones[i] = c
		}
		defer func() {
			for _, c := range clones {
				c.Close()
			}
		}()
		up, err := New(g, detachedOut.Shape, tensor.CPU, false)
		if err != nil {
			panic(err)
		}
		up.execution = ctx
		defer up.Close()

		recomputed := fn(clones...)
		defer recomputed.ReleaseGraph()
		if err := recomputed.BackwardWithGrad(up); err != nil {
			panic(err)
		}
		for i, in := range savedInputs {
			if !in.RequiresGrad || clones[i].Grad == nil {
				continue
			}
			in.addGrad(clones[i].Grad)
		}
	})
}
