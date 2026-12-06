package autograd

import (
	"errors"
	"fmt"

	_ "github.com/yh2237/gograd/directml" // Lazy registration, as with Vulkan.
	"github.com/yh2237/gograd/gpu"
	"github.com/yh2237/gograd/tensor"
	_ "github.com/yh2237/gograd/vulkan" // Lazy registration; importing autograd does not load a driver.
)

func inferenceDevice(device tensor.Device) bool { return device != tensor.CPU && device != tensor.CUDA }

func newInferenceTensor(values []float32, shape []int, device tensor.Device, grad, zero bool) (*Tensor, error) {
	n, err := gpu.Elements(shape...)
	if err != nil {
		return nil, err
	}
	if !zero && len(values) != n {
		return nil, fmt.Errorf("%w: shape/data mismatch", gpu.ErrInvalidArgument)
	}
	b, err := gpu.Get(string(device))
	if err != nil {
		return nil, err
	}
	var buffer *gpu.Buffer
	if zero {
		buffer, err = b.Alloc(n)
	} else {
		buffer, err = b.Upload(values)
	}
	if err != nil {
		return nil, err
	}
	if err = gpu.CheckBuffer(b, buffer, n); err == nil && zero {
		err = b.Zero(buffer)
	}
	if err != nil {
		buffer.Close()
		return nil, err
	}
	return &Tensor{Shape: append([]int(nil), shape...), Strides: strides(shape), Device: device, DType: Float32, RequiresGrad: grad, storage: inferenceStorage(buffer)}, nil
}

// Validate recording and all operands before materialization or allocation.
// Factory RequiresGrad flags are preserved; NoGrad on the appropriate context
// is what permits inference with ordinary trainable module parameters.
func inferenceOperands(inputs ...*Tensor) (gpu.Backend, *ExecutionContext) {
	same(inputs[0], inputs[1:]...)
	context, req := graphRecording(inputs)
	if req {
		panic(fmt.Errorf("%w: forward on %s requires NoGrad", gpu.ErrInferenceOnly, inputs[0].Device))
	}
	var backend gpu.Backend
	for _, t := range inputs {
		if t.DType != Float32 {
			panic(fmt.Errorf("%w: GPU inference requires float32", gpu.ErrUnsupported))
		}
		if t.storage == nil || t.storage.gpuBuffer == nil {
			panic(fmt.Errorf("%w: missing GPU storage", gpu.ErrBackendMismatch))
		}
		owner := t.storage.gpuBuffer.Backend()
		if backend != nil && backend != owner {
			panic(gpu.ErrBackendMismatch)
		}
		backend = owner
		if _, err := inferenceView(t).Validate(owner); err != nil {
			panic(err)
		}
	}
	return backend, context
}

func inferenceResult(buffer *gpu.Buffer, shape []int, context *ExecutionContext, parents ...*Tensor) *Tensor {
	r := &Tensor{Shape: append([]int(nil), shape...), Strides: strides(shape), DType: Float32, Device: parents[0].Device, storage: inferenceStorage(buffer), execution: context, intermediate: true}
	r.attachParents(parents)
	return r
}

func inferenceBinary(name string, a, b *Tensor) *Tensor {
	var extraOp gpu.BinaryOp
	var isExtra bool
	switch name {
	case "add", "mul":
	case "sub":
		extraOp, isExtra = gpu.BinarySub, true
	case "div":
		extraOp, isExtra = gpu.BinaryDiv, true
	case "max":
		extraOp, isExtra = gpu.BinaryMax, true
	case "min":
		extraOp, isExtra = gpu.BinaryMin, true
	default:
		panic(fmt.Errorf("%w: %s on %s", gpu.ErrUnsupported, name, a.Device))
	}
	backend, context := inferenceOperands(a, b)
	var viewExtra gpu.ViewBinaryOpBackend
	var flatExtra gpu.BinaryOpBackend
	var hasViewExtra, hasFlatExtra bool
	if isExtra {
		viewExtra, hasViewExtra = backend.(gpu.ViewBinaryOpBackend)
		flatExtra, hasFlatExtra = backend.(gpu.BinaryOpBackend)
		if !hasViewExtra && !hasFlatExtra {
			panic(fmt.Errorf("%w: %s on %s", gpu.ErrUnsupported, name, a.Device))
		}
	}
	shape, err := gpu.BroadcastShape(a.Shape, b.Shape)
	if err != nil {
		panic(err)
	}
	n, err := gpu.Elements(shape...)
	if err != nil {
		panic(err)
	}
	av, err := inferenceView(a).BroadcastTo(shape)
	if err != nil {
		panic(err)
	}
	bv, err := inferenceView(b).BroadcastTo(shape)
	if err != nil {
		panic(err)
	}
	out, err := backend.Alloc(n)
	if err != nil {
		panic(err)
	}
	defer func() {
		if r := recover(); r != nil {
			out.Close()
			panic(r)
		}
	}()
	if isExtra {
		if hasViewExtra {
			err = viewExtra.BinaryOpViews(extraOp, out, av, bv)
			if err == nil {
				return inferenceResult(out, shape, context, a, b)
			}
			if !errors.Is(err, gpu.ErrUnsupported) {
				panic(err)
			}
		}
		if !hasFlatExtra {
			panic(fmt.Errorf("%w: %s on %s", gpu.ErrUnsupported, name, a.Device))
		}
		x, releaseA := inferenceBuffer(backend, av)
		defer releaseA()
		y, releaseB := inferenceBuffer(backend, bv)
		defer releaseB()
		if err = flatExtra.BinaryOp(extraOp, out, x, y, n); err != nil {
			panic(err)
		}
		return inferenceResult(out, shape, context, a, b)
	}
	if views, ok := backend.(gpu.ViewBinaryBackend); ok {
		if name == "add" {
			err = views.AddViews(out, av, bv)
		} else {
			err = views.MulViews(out, av, bv)
		}
		if err == nil {
			return inferenceResult(out, shape, context, a, b)
		}
		if !errors.Is(err, gpu.ErrUnsupported) {
			panic(err)
		}
	}
	x, releaseA := inferenceBuffer(backend, av)
	defer releaseA()
	y, releaseB := inferenceBuffer(backend, bv)
	defer releaseB()
	if name == "add" {
		err = backend.Add(out, x, y, n)
	} else {
		err = backend.Mul(out, x, y, n)
	}
	if err != nil {
		panic(err)
	}
	return inferenceResult(out, shape, context, a, b)
}

func inferenceScalarOp(op gpu.ScalarOp, name string, a *Tensor, value float32) *Tensor {
	backend, context := inferenceOperands(a)
	ops, ok := backend.(gpu.ScalarOpBackend)
	if !ok {
		panic(fmt.Errorf("%w: %s on %s", gpu.ErrUnsupported, name, a.Device))
	}
	x, release := inferenceBuffer(backend, inferenceView(a))
	defer release()
	out, err := backend.Alloc(a.Numel())
	if err != nil {
		panic(err)
	}
	defer func() {
		if r := recover(); r != nil {
			out.Close()
			panic(r)
		}
	}()
	if err := ops.ScalarOp(op, out, x, a.Numel(), value); err != nil {
		panic(err)
	}
	return inferenceResult(out, a.Shape, context, a)
}

func inferenceUnaryOp(op gpu.UnaryOp, name string, a *Tensor) *Tensor {
	backend, context := inferenceOperands(a)
	ops, ok := backend.(gpu.UnaryOpBackend)
	if !ok {
		panic(fmt.Errorf("%w: %s on %s", gpu.ErrUnsupported, name, a.Device))
	}
	x, release := inferenceBuffer(backend, inferenceView(a))
	defer release()
	out, err := backend.Alloc(a.Numel())
	if err != nil {
		panic(err)
	}
	defer func() {
		if r := recover(); r != nil {
			out.Close()
			panic(r)
		}
	}()
	if err := ops.UnaryOp(op, out, x, a.Numel()); err != nil {
		panic(err)
	}
	return inferenceResult(out, a.Shape, context, a)
}

func inferenceClamp(a *Tensor, lo, hi float32) *Tensor {
	backend, context := inferenceOperands(a)
	ops, ok := backend.(gpu.UnaryOpBackend)
	if !ok {
		panic(fmt.Errorf("%w: clamp on %s", gpu.ErrUnsupported, a.Device))
	}
	x, release := inferenceBuffer(backend, inferenceView(a))
	defer release()
	out, err := backend.Alloc(a.Numel())
	if err != nil {
		panic(err)
	}
	defer func() {
		if r := recover(); r != nil {
			out.Close()
			panic(r)
		}
	}()
	if err := ops.Clamp(out, x, a.Numel(), lo, hi); err != nil {
		panic(err)
	}
	return inferenceResult(out, a.Shape, context, a)
}

func inferenceLeakyReLU(a *Tensor, negativeSlope float32) *Tensor {
	backend, context := inferenceOperands(a)
	if ops, ok := backend.(gpu.ParamActivationBackend); ok {
		x, release := inferenceBuffer(backend, inferenceView(a))
		defer release()
		out, err := backend.Alloc(a.Numel())
		if err != nil {
			panic(err)
		}
		defer func() {
			if r := recover(); r != nil {
				out.Close()
				panic(r)
			}
		}()
		if err := ops.LeakyReLU(out, x, a.Numel(), negativeSlope); err != nil {
			panic(err)
		}
		return inferenceResult(out, a.Shape, context, a)
	}
	return Add(ReLU(a), MulScalar(Min(a, Scalar(a, 0)), negativeSlope))
}

func inferenceELU(a *Tensor, alpha float32) *Tensor {
	backend, context := inferenceOperands(a)
	if ops, ok := backend.(gpu.ParamActivationBackend); ok {
		x, release := inferenceBuffer(backend, inferenceView(a))
		defer release()
		out, err := backend.Alloc(a.Numel())
		if err != nil {
			panic(err)
		}
		defer func() {
			if r := recover(); r != nil {
				out.Close()
				panic(r)
			}
		}()
		if err := ops.ELU(out, x, a.Numel(), alpha); err != nil {
			panic(err)
		}
		return inferenceResult(out, a.Shape, context, a)
	}
	zero := Scalar(a, 0)
	return Add(ReLU(a), MulScalar(Expm1(Min(a, zero)), alpha))
}

func inferenceMulScalar(a *Tensor, scalar float32) *Tensor {
	backend, context := inferenceOperands(a)
	x, release := inferenceBuffer(backend, inferenceView(a))
	defer release()
	out, err := backend.Alloc(a.Numel())
	if err != nil {
		panic(err)
	}
	defer func() {
		if r := recover(); r != nil {
			out.Close()
			panic(r)
		}
	}()
	if err := backend.MulScalar(out, x, a.Numel(), scalar); err != nil {
		panic(err)
	}
	return inferenceResult(out, a.Shape, context, a)
}

func detachInference(t *Tensor) *Tensor {
	backend := t.storage.gpuBuffer.Backend()
	v := inferenceView(t)
	if _, err := v.Validate(backend); err != nil {
		panic(err)
	}
	out, err := backend.Alloc(t.Numel())
	if err != nil {
		panic(err)
	}
	defer func() {
		if r := recover(); r != nil {
			out.Close()
			panic(r)
		}
	}()
	if t.IsContiguous() {
		copier, ok := backend.(gpu.Copier)
		if !ok {
			panic(fmt.Errorf("%w: device copy", gpu.ErrUnsupported))
		}
		if err := copier.Copy(out, t.storage.gpuBuffer, t.Numel()); err != nil {
			panic(err)
		}
	} else {
		views, ok := backend.(gpu.ViewBackend)
		if !ok {
			panic(fmt.Errorf("%w: device view copy", gpu.ErrUnsupported))
		}
		if err := views.Gather(out, v); err != nil {
			panic(err)
		}
	}
	return &Tensor{Shape: append([]int(nil), t.Shape...), Strides: strides(t.Shape), DType: t.DType, Device: t.Device, storage: inferenceStorage(out), execution: t.execution}
}

func inferenceView(t *Tensor) gpu.View {
	return gpu.View{Buffer: t.storage.gpuBuffer, Shape: t.Shape, Strides: t.Strides, Offset: t.Offset}
}

// Scratch buffers belong only to this dispatch, not to the autograd graph.
// Backend release semantics keep queued device reads safe without a download.
func inferenceBuffer(backend gpu.Backend, v gpu.View) (*gpu.Buffer, func()) {
	n, err := v.Validate(backend)
	if err != nil {
		panic(err)
	}
	if v.Offset == 0 && v.Buffer.Len() == n && v.Compact() {
		return v.Buffer, func() {}
	}
	views, ok := backend.(gpu.ViewBackend)
	if !ok {
		panic(fmt.Errorf("%w: GPU view materialization", gpu.ErrUnsupported))
	}
	out, err := backend.Alloc(n)
	if err != nil {
		panic(err)
	}
	defer func() {
		if r := recover(); r != nil {
			out.Close()
			panic(r)
		}
	}()
	if err := views.Gather(out, v); err != nil {
		panic(err)
	}
	return out, out.Close
}

func contiguousInference(t *Tensor) *Tensor {
	backend, context := inferenceOperands(t)
	views, ok := backend.(gpu.ViewBackend)
	if !ok {
		panic(fmt.Errorf("%w: GPU view materialization", gpu.ErrUnsupported))
	}
	out, err := backend.Alloc(t.Numel())
	if err != nil {
		panic(err)
	}
	defer func() {
		if r := recover(); r != nil {
			out.Close()
			panic(r)
		}
	}()
	if err := views.Gather(out, inferenceView(t)); err != nil {
		panic(err)
	}
	return inferenceResult(out, t.Shape, context, t)
}

func copyInferenceView(t *Tensor, values []float32) error {
	backend := t.storage.gpuBuffer.Backend()
	v := inferenceView(t)
	if _, err := v.ValidateWrite(backend); err != nil {
		return err
	}
	views, ok := backend.(gpu.ViewBackend)
	if !ok {
		return fmt.Errorf("%w: GPU view write", gpu.ErrUnsupported)
	}
	src, err := backend.Upload(values)
	if err != nil {
		return err
	}
	defer src.Close()
	return views.Scatter(v, src)
}

func inferenceMatMul(a, b *Tensor) *Tensor {
	backend, context := inferenceOperands(a, b)
	shape, err := gpu.MatMulShape(a.Shape, b.Shape)
	if err != nil {
		panic(err)
	}
	n, err := gpu.Elements(shape...)
	if err != nil {
		panic(err)
	}
	out, err := backend.Alloc(n)
	if err != nil {
		panic(err)
	}
	defer func() {
		if r := recover(); r != nil {
			out.Close()
			panic(r)
		}
	}()
	if matrices, ok := backend.(gpu.ViewMatMuler); ok {
		err = matrices.MatMulViews(out, inferenceView(a), inferenceView(b))
	} else {
		if len(a.Shape) != 2 || len(b.Shape) != 2 {
			panic(fmt.Errorf("%w: batched GPU GEMM", gpu.ErrUnsupported))
		}
		x, releaseA := inferenceBuffer(backend, inferenceView(a))
		defer releaseA()
		y, releaseB := inferenceBuffer(backend, inferenceView(b))
		defer releaseB()
		err = backend.MatMul(out, x, y, a.Shape[0], b.Shape[1], a.Shape[1], false, false)
	}
	if err != nil {
		panic(err)
	}
	return inferenceResult(out, shape, context, a, b)
}
