package autograd

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/gpu"
	"github.com/yh2237/gograd/kernels"
)

// Register only the inference adapter here. Existing CUDA training, BF16 and
// capture paths retain their execution options and gradient/lifetime handling.
// No driver is loaded by registration. Calls need the same pinned OS-thread
// context as the existing CUDA API (NewCUDAContext/NewCUDAContextOn).
func init() {
	if err := gpu.Register(&cudaInferenceBackend{}); err != nil {
		panic(err)
	}
}

// Non-zero size preserves distinct pointer identity for backend instances.
type cudaInferenceBackend struct{ identity byte }

type cudaInferenceMemory struct {
	buffer *cuda.Buffer
	stream *cuda.Stream
}

var (
	_ gpu.Backend                = (*cudaInferenceBackend)(nil)
	_ gpu.Copier                 = (*cudaInferenceBackend)(nil)
	_ gpu.BinaryOpBackend        = (*cudaInferenceBackend)(nil)
	_ gpu.ViewBinaryBackend      = (*cudaInferenceBackend)(nil)
	_ gpu.ViewBinaryOpBackend    = (*cudaInferenceBackend)(nil)
	_ gpu.ScalarOpBackend        = (*cudaInferenceBackend)(nil)
	_ gpu.UnaryOpBackend         = (*cudaInferenceBackend)(nil)
	_ gpu.ParamActivationBackend = (*cudaInferenceBackend)(nil)
	_ gpu.ExactGELUBackend       = (*cudaInferenceBackend)(nil)
	_ gpu.LogSoftmaxBackend      = (*cudaInferenceBackend)(nil)
	_ gpu.ReduceBackend          = (*cudaInferenceBackend)(nil)
	_ gpu.VisionBackend          = (*cudaInferenceBackend)(nil)
	_ gpu.BatchNormBackend       = (*cudaInferenceBackend)(nil)
	_ gpu.RMSNormBackend         = (*cudaInferenceBackend)(nil)
	_ gpu.RoPEBackend            = (*cudaInferenceBackend)(nil)
	_ gpu.FusedBiasBackend       = (*cudaInferenceBackend)(nil)
	_ gpu.ViewBackend            = (*cudaInferenceBackend)(nil)
	_ gpu.ViewMatMuler           = (*cudaInferenceBackend)(nil)
	_ gpu.Synchronizer           = (*cudaInferenceBackend)(nil)
)

func (*cudaInferenceBackend) Name() string    { return "cuda" }
func (*cudaInferenceBackend) Available() bool { return cuda.Available() }

// Existing CUDA helpers report driver/kernel failures by panicking with an
// error. Convert those errors at the new interface boundary, not programming
// panics such as a nil-pointer dereference.
func inferenceCUDA(fn func() error) (err error) {
	if !cuda.Available() {
		return gpu.ErrUnavailable
	}
	defer func() {
		if value := recover(); value != nil {
			if _, ok := value.(runtime.Error); ok {
				panic(value)
			}
			if failure, ok := value.(error); ok {
				err = fmt.Errorf("gpu cuda: %w", failure)
			} else {
				panic(value)
			}
		}
	}()
	return fn()
}

func (b *cudaInferenceBackend) memory(buffer *gpu.Buffer, n int) (*cudaInferenceMemory, error) {
	if err := gpu.CheckBuffer(b, buffer, n); err != nil {
		return nil, err
	}
	handle, err := buffer.Native(b)
	if err != nil {
		return nil, err
	}
	memory, ok := handle.(*cudaInferenceMemory)
	if !ok || memory == nil || memory.buffer == nil || memory.buffer.Size() != n*4 {
		return nil, fmt.Errorf("%w: invalid CUDA allocation", gpu.ErrInvalidArgument)
	}
	return memory, nil
}

// Transfers may be called on another thread/device. Restore both selections
// afterwards, and explicitly wait for the allocation's compute stream on reads.
func withInferenceMemory(memory *cudaInferenceMemory, fn func() error) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	return inferenceCUDA(func() error {
		previous, err := cuda.CurrentDevice()
		if err != nil {
			return err
		}
		if previous != memory.buffer.Device() {
			if err := cuda.SetDevice(memory.buffer.Device()); err != nil {
				return err
			}
			defer cuda.SetDevice(previous)
		}
		stream := cuda.CurrentStream()
		cuda.SetCurrentStream(memory.stream)
		defer cuda.SetCurrentStream(stream)
		return fn()
	})
}

func (b *cudaInferenceBackend) Alloc(n int) (*gpu.Buffer, error) {
	if _, err := gpu.Elements(n); err != nil {
		return nil, err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var native *cuda.Buffer
	err := inferenceCUDA(func() (err error) { native, err = cuda.Alloc(n * 4); return err })
	if err != nil {
		return nil, err
	}
	memory := &cudaInferenceMemory{buffer: native, stream: cuda.CurrentStream()}
	buffer, err := gpu.NewBuffer(b, n, memory, func() {
		// cuda.Free keys reuse by the calling thread's implicit stream. Return
		// this allocation to its own stream even after the caller switches it.
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		previous := cuda.CurrentStream()
		cuda.SetCurrentStream(memory.stream)
		defer cuda.SetCurrentStream(previous)
		native.Free()
	})
	if err != nil {
		native.Free()
	}
	return buffer, err
}

func (b *cudaInferenceBackend) Upload(values []float32) (*gpu.Buffer, error) {
	buffer, err := b.Alloc(len(values))
	if err != nil {
		return nil, err
	}
	if err := b.CopyFrom(buffer, values); err != nil {
		b.Release(buffer)
		return nil, err
	}
	return buffer, nil
}

func (b *cudaInferenceBackend) Download(buffer *gpu.Buffer, n int) ([]float32, error) {
	if buffer == nil {
		return nil, gpu.ErrClosed
	}
	memory, err := b.memory(buffer, buffer.Len())
	if err != nil {
		return nil, err
	}
	if n < 0 || n > buffer.Len() {
		return nil, fmt.Errorf("%w: download length", gpu.ErrInvalidArgument)
	}
	values := make([]float32, n)
	err = withInferenceMemory(memory, func() error {
		return memory.buffer.CopyToHost(floatBytes(values))
	})
	return values, err
}

func (b *cudaInferenceBackend) CopyFrom(buffer *gpu.Buffer, values []float32) error {
	memory, err := b.memory(buffer, len(values))
	if err != nil {
		return err
	}
	return withInferenceMemory(memory, func() error {
		return memory.buffer.CopyFromHost(floatBytes(values))
	})
}

func (b *cudaInferenceBackend) Zero(buffer *gpu.Buffer) error {
	if buffer == nil {
		return gpu.ErrClosed
	}
	memory, err := b.memory(buffer, buffer.Len())
	if err != nil {
		return err
	}
	return withInferenceMemory(memory, func() error { return memory.buffer.Memset(0, memory.buffer.Size()) })
}

func (b *cudaInferenceBackend) Release(buffer *gpu.Buffer) {
	if buffer != nil && buffer.Backend() != b {
		panic(gpu.ErrBackendMismatch)
	}
	buffer.Close()
}

// Inference output allocations must not alias any input. This is portable to
// backends whose compiled operators do not support in-place execution.
func (b *cudaInferenceBackend) operands(out *gpu.Buffer, count int, inputs []*gpu.Buffer, sizes ...int) ([]*cuda.Buffer, error) {
	output, err := b.memory(out, count)
	if err != nil {
		return nil, err
	}
	memories := []*cudaInferenceMemory{output}
	for i, input := range inputs {
		if input == out {
			return nil, fmt.Errorf("%w: output aliases input", gpu.ErrInvalidArgument)
		}
		memory, err := b.memory(input, sizes[i])
		if err != nil {
			return nil, err
		}
		memories = append(memories, memory)
	}
	device, err := cuda.CurrentDevice()
	if err != nil {
		return nil, err
	}
	values := make([]*cuda.Buffer, len(memories))
	for i, memory := range memories {
		if memory.buffer.Device() != device || memory.stream != cuda.CurrentStream() {
			return nil, fmt.Errorf("%w: CUDA allocation device/stream differs from the current context", gpu.ErrBackendMismatch)
		}
		values[i] = memory.buffer
	}
	return values, nil
}

func (b *cudaInferenceBackend) MatMul(out, a, right *gpu.Buffer, m, n, k int, transA, transB bool) error {
	mn, err := gpu.Elements(m, n)
	if err != nil {
		return err
	}
	mk, err := gpu.Elements(m, k)
	if err != nil {
		return err
	}
	kn, err := gpu.Elements(k, n)
	if err != nil {
		return err
	}
	v, err := b.operands(out, mn, []*gpu.Buffer{a, right}, mk, kn)
	if err != nil {
		return err
	}
	if mn == 0 {
		return nil
	}
	if k == 0 {
		return b.Zero(out)
	}
	return inferenceCUDA(func() error {
		return (ExecutionOptions{}).gemmSingle(m, n, k, transA, transB, ptr(v[1]), ptr(v[2]), ptr(v[0]), 0)
	})
}

func (b *cudaInferenceBackend) binary(out, a, right *gpu.Buffer, count, kind int) error {
	v, err := b.operands(out, count, []*gpu.Buffer{a, right}, count, count)
	if err != nil {
		return err
	}
	return inferenceCUDA(func() error {
		xp, bp, yp := ptr(v[1]), ptr(v[2]), ptr(v[0])
		n, op, one := int32(count), int32(kind), int32(1)
		launch("binary_f", count, unsafe.Pointer(&xp), unsafe.Pointer(&bp), unsafe.Pointer(&yp), unsafe.Pointer(&n), unsafe.Pointer(&one), unsafe.Pointer(&n), unsafe.Pointer(&one), unsafe.Pointer(&one), unsafe.Pointer(&n), unsafe.Pointer(&one), unsafe.Pointer(&one), unsafe.Pointer(&n), unsafe.Pointer(&op))
		return nil
	})
}

func (b *cudaInferenceBackend) Add(out, a, right *gpu.Buffer, n int) error {
	return b.binary(out, a, right, n, 0)
}
func (b *cudaInferenceBackend) Mul(out, a, right *gpu.Buffer, n int) error {
	return b.binary(out, a, right, n, 2)
}

func (b *cudaInferenceBackend) MulScalar(out, a *gpu.Buffer, count int, scalar float32) error {
	v, err := b.operands(out, count, []*gpu.Buffer{a}, count)
	if err != nil {
		return err
	}
	return inferenceCUDA(func() error {
		xp, yp := ptr(v[1]), ptr(v[0])
		n, kind := int32(count), int32(2)
		launch("scalar_f", count, unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&n), unsafe.Pointer(&scalar), unsafe.Pointer(&kind))
		return nil
	})
}

func (b *cudaInferenceBackend) GELU(out, a *gpu.Buffer, count int) error {
	return b.unaryPointwise(out, a, count, 6)
}

func (b *cudaInferenceBackend) unaryPointwise(out, a *gpu.Buffer, count int, kind int32) error {
	v, err := b.operands(out, count, []*gpu.Buffer{a}, count)
	if err != nil {
		return err
	}
	return inferenceCUDA(func() error {
		xp, yp := ptr(v[1]), ptr(v[0])
		n := int32(count)
		launch("unary_f", count, unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&n), unsafe.Pointer(&kind))
		return nil
	})
}

func (b *cudaInferenceBackend) GELUExact(out, a *gpu.Buffer, count int) error {
	return b.unaryPointwise(out, a, count, 5)
}

var unaryKernelKinds = [...]int32{0, 1, 2, 3, 4, 7, 10, 8, 9, 11, 12, 13, 14, 15}

func (b *cudaInferenceBackend) UnaryOp(op gpu.UnaryOp, out, a *gpu.Buffer, n int) error {
	if int(op) >= len(unaryKernelKinds) {
		return fmt.Errorf("%w: unary op", gpu.ErrInvalidArgument)
	}
	return b.unaryPointwise(out, a, n, unaryKernelKinds[op])
}

func (b *cudaInferenceBackend) Clamp(out, a *gpu.Buffer, n int, lo, hi float32) error {
	v, err := b.operands(out, n, []*gpu.Buffer{a}, n)
	if err != nil {
		return err
	}
	return inferenceCUDA(func() error {
		xp, yp := ptr(v[1]), ptr(v[0])
		count := int32(n)
		launch("clamp_f", n, unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&count), unsafe.Pointer(&lo), unsafe.Pointer(&hi))
		return nil
	})
}

func (b *cudaInferenceBackend) LeakyReLU(out, a *gpu.Buffer, n int, negativeSlope float32) error {
	v, err := b.operands(out, n, []*gpu.Buffer{a}, n)
	if err != nil {
		return err
	}
	return inferenceCUDA(func() error {
		xp, yp := ptr(v[1]), ptr(v[0])
		count := int32(n)
		launch("leaky_relu_f", n, unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&count), unsafe.Pointer(&negativeSlope))
		return nil
	})
}

func (b *cudaInferenceBackend) ELU(out, a *gpu.Buffer, n int, alpha float32) error {
	v, err := b.operands(out, n, []*gpu.Buffer{a}, n)
	if err != nil {
		return err
	}
	return inferenceCUDA(func() error {
		xp, yp := ptr(v[1]), ptr(v[0])
		count := int32(n)
		launch("elu_f", n, unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&count), unsafe.Pointer(&alpha))
		return nil
	})
}

var binaryKernelKinds = [...]int32{1, 3, 4, 5}

func (b *cudaInferenceBackend) BinaryOp(op gpu.BinaryOp, out, a, right *gpu.Buffer, n int) error {
	if int(op) >= len(binaryKernelKinds) {
		return fmt.Errorf("%w: binary op", gpu.ErrInvalidArgument)
	}
	v, err := b.operands(out, n, []*gpu.Buffer{a, right}, n, n)
	if err != nil {
		return err
	}
	return inferenceCUDA(func() error {
		xp, bp, yp := ptr(v[1]), ptr(v[2]), ptr(v[0])
		count, kind := int32(n), binaryKernelKinds[op]
		launch("binary_same_f", n, unsafe.Pointer(&xp), unsafe.Pointer(&bp), unsafe.Pointer(&yp), unsafe.Pointer(&count), unsafe.Pointer(&kind))
		return nil
	})
}

func (b *cudaInferenceBackend) ScalarOp(op gpu.ScalarOp, out, a *gpu.Buffer, n int, value float32) error {
	var kind int32
	switch op {
	case gpu.ScalarAdd:
		kind = 0
	case gpu.ScalarSub:
		kind = 1
	case gpu.ScalarDiv:
		kind = 3
	case gpu.ScalarPow:
		kind = -1
	default:
		return fmt.Errorf("%w: scalar op", gpu.ErrInvalidArgument)
	}
	v, err := b.operands(out, n, []*gpu.Buffer{a}, n)
	if err != nil {
		return err
	}
	return inferenceCUDA(func() error {
		xp, yp := ptr(v[1]), ptr(v[0])
		count := int32(n)
		if kind < 0 {
			launch("pow_scalar_f", n, unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&count), unsafe.Pointer(&value))
		} else {
			launch("scalar_f", n, unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&count), unsafe.Pointer(&value), unsafe.Pointer(&kind))
		}
		return nil
	})
}

func (b *cudaInferenceBackend) Copy(out, src *gpu.Buffer, n int) error {
	v, err := b.operands(out, n, []*gpu.Buffer{src}, n)
	if err != nil {
		return err
	}
	if n == 0 {
		return nil
	}
	return inferenceCUDA(func() error { return v[0].CopyFromBuffer(v[1]) })
}

func (b *cudaInferenceBackend) LogSoftmax(out, a *gpu.Buffer, rows, cols int) error {
	count, err := gpu.Elements(rows, cols)
	if err != nil {
		return err
	}
	if cols == 0 {
		return fmt.Errorf("%w: empty log_softmax axis", gpu.ErrInvalidArgument)
	}
	if _, err := gpu.Elements(rows, 32); err != nil {
		return err
	}
	v, err := b.operands(out, count, []*gpu.Buffer{a}, count)
	if err != nil {
		return err
	}
	return inferenceCUDA(func() error {
		xp, yp := ptr(v[1]), ptr(v[0])
		r, c, inner, mode := int32(rows), int32(cols), int32(1), int32(1)
		launch("softmax_f", rows*32, unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&r), unsafe.Pointer(&c), unsafe.Pointer(&inner), unsafe.Pointer(&mode))
		return nil
	})
}

func (b *cudaInferenceBackend) RMSNormLast(out, x, weight *gpu.Buffer, rows, cols int, eps float32) error {
	count, err := gpu.Elements(rows, cols)
	if err != nil {
		return err
	}
	if cols == 0 || !validInferenceEps(eps) {
		return fmt.Errorf("%w: RMSNorm dimensions/epsilon", gpu.ErrInvalidArgument)
	}
	if _, err := gpu.Elements(rows, 32); err != nil {
		return err
	}
	v, err := b.operands(out, count, []*gpu.Buffer{x, weight}, count, cols)
	if err != nil {
		return err
	}
	if count == 0 {
		return nil
	}
	return inferenceCUDA(func() error {
		invs, err := cuda.Alloc(rows * 4)
		if err != nil {
			return err
		}
		defer invs.Free()
		xp, wp, yp, ip := ptr(v[1]), ptr(v[2]), ptr(v[0]), ptr(invs)
		r, c := int32(rows), int32(cols)
		launch("rmsnorm_f", rows*32, unsafe.Pointer(&xp), unsafe.Pointer(&wp), unsafe.Pointer(&yp), unsafe.Pointer(&ip), unsafe.Pointer(&r), unsafe.Pointer(&c), unsafe.Pointer(&eps))
		return nil
	})
}

func (b *cudaInferenceBackend) RotaryHalf(out, x *gpu.Buffer, bh, seq, half, offset int, theta float32) error {
	if bh < 0 || seq <= 0 || half <= 0 || offset < 0 || theta <= 0 || math.IsNaN(float64(theta)) || math.IsInf(float64(theta), 0) {
		return fmt.Errorf("%w: RotaryHalf dimensions", gpu.ErrInvalidArgument)
	}
	count, err := gpu.Elements(bh, seq, half, 2)
	if err != nil {
		return err
	}
	pairs, err := gpu.Elements(bh, seq, half)
	if err != nil {
		return err
	}
	v, err := b.operands(out, count, []*gpu.Buffer{x}, count)
	if err != nil {
		return err
	}
	if count == 0 {
		return nil
	}
	return inferenceCUDA(func() error {
		xp, yp := ptr(v[1]), ptr(v[0])
		total, s, h, o := int32(pairs), int32(seq), int32(half), int32(offset)
		logTheta := float32(math.Log(float64(theta)))
		launch("rope_half_f", pairs, unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&total), unsafe.Pointer(&s), unsafe.Pointer(&h), unsafe.Pointer(&o), unsafe.Pointer(&logTheta))
		return nil
	})
}

func (b *cudaInferenceBackend) BiasGELU(out, a, bias *gpu.Buffer, rows, cols int) error {
	if cols < 1 {
		return fmt.Errorf("%w: fused bias columns", gpu.ErrInvalidArgument)
	}
	count, err := gpu.Elements(rows, cols)
	if err != nil {
		return err
	}
	v, err := b.operands(out, count, []*gpu.Buffer{a, bias}, count, cols)
	if err != nil {
		return err
	}
	if count == 0 {
		return nil
	}
	return inferenceCUDA(func() error {
		xp, bp, yp := ptr(v[1]), ptr(v[2]), ptr(v[0])
		n, c := int32(count), int32(cols)
		launch("bias_gelu_f", count, unsafe.Pointer(&xp), unsafe.Pointer(&bp), unsafe.Pointer(&yp), unsafe.Pointer(&n), unsafe.Pointer(&c))
		return nil
	})
}

func (b *cudaInferenceBackend) BiasResidual(out, a, bias, residual *gpu.Buffer, rows, cols int) error {
	if cols < 1 {
		return fmt.Errorf("%w: fused bias columns", gpu.ErrInvalidArgument)
	}
	count, err := gpu.Elements(rows, cols)
	if err != nil {
		return err
	}
	v, err := b.operands(out, count, []*gpu.Buffer{a, bias, residual}, count, cols, count)
	if err != nil {
		return err
	}
	if count == 0 {
		return nil
	}
	return inferenceCUDA(func() error {
		xp, bp, rp, yp := ptr(v[1]), ptr(v[2]), ptr(v[3]), ptr(v[0])
		n, c := int32(count), int32(cols)
		launch("bias_residual_f", count, unsafe.Pointer(&xp), unsafe.Pointer(&bp), unsafe.Pointer(&rp), unsafe.Pointer(&yp), unsafe.Pointer(&n), unsafe.Pointer(&c))
		return nil
	})
}

func (b *cudaInferenceBackend) Softmax(out, a *gpu.Buffer, rows, cols int) error {
	count, err := gpu.Elements(rows, cols)
	if err != nil {
		return err
	}
	if cols == 0 {
		return fmt.Errorf("%w: empty softmax axis", gpu.ErrInvalidArgument)
	}
	if _, err := gpu.Elements(rows, 32); err != nil {
		return err
	}
	v, err := b.operands(out, count, []*gpu.Buffer{a}, count)
	if err != nil {
		return err
	}
	return inferenceCUDA(func() error {
		xp, yp := ptr(v[1]), ptr(v[0])
		r, c, inner, mode := int32(rows), int32(cols), int32(1), int32(0)
		launch("softmax_f", rows*32, unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&r), unsafe.Pointer(&c), unsafe.Pointer(&inner), unsafe.Pointer(&mode))
		return nil
	})
}

func validInferenceEps(eps float32) bool {
	return eps > 0 && !math.IsInf(float64(eps), 0) && !math.IsNaN(float64(eps))
}

func (b *cudaInferenceBackend) LayerNorm(out, a, weight, bias *gpu.Buffer, rows, cols int, eps float32) error {
	count, err := gpu.Elements(rows, cols)
	if err != nil {
		return err
	}
	if cols == 0 || !validInferenceEps(eps) {
		return fmt.Errorf("%w: LayerNorm dimensions/epsilon", gpu.ErrInvalidArgument)
	}
	if _, err := gpu.Elements(rows, 32); err != nil {
		return err
	}
	v, err := b.operands(out, count, []*gpu.Buffer{a, weight, bias}, count, cols, cols)
	if err != nil {
		return err
	}
	return inferenceCUDA(func() error {
		stats, err := cuda.Alloc(rows * 2 * 4)
		if err != nil {
			return err
		}
		defer stats.Free()
		xp, wp, bp, yp, sp := ptr(v[1]), ptr(v[2]), ptr(v[3]), ptr(v[0]), ptr(stats)
		r, c := int32(rows), int32(cols)
		launch("layernorm_f", rows*32, unsafe.Pointer(&xp), unsafe.Pointer(&wp), unsafe.Pointer(&bp), unsafe.Pointer(&yp), unsafe.Pointer(&sp), unsafe.Pointer(&r), unsafe.Pointer(&c), unsafe.Pointer(&eps))
		return nil
	})
}

func (b *cudaInferenceBackend) GroupNorm(out, a, weight, bias *gpu.Buffer, batch, frames, channels, groups int, eps float32) error {
	count, err := gpu.Elements(batch, frames, channels)
	if err != nil {
		return err
	}
	if frames == 0 || channels == 0 || groups < 1 || channels%groups != 0 || !validInferenceEps(eps) {
		return fmt.Errorf("%w: GroupNorm dimensions/epsilon", gpu.ErrInvalidArgument)
	}
	work, err := gpu.Elements(batch, groups, 256)
	if err != nil {
		return err
	}
	v, err := b.operands(out, count, []*gpu.Buffer{a, weight, bias}, count, channels, channels)
	if err != nil {
		return err
	}
	return inferenceCUDA(func() error {
		stats, err := cuda.Alloc(batch * groups * 4 * 4)
		if err != nil {
			return err
		}
		defer stats.Free()
		xp, wp, bp, yp, sp := ptr(v[1]), ptr(v[2]), ptr(v[3]), ptr(v[0]), ptr(stats)
		n, bs, t, c, ng := int32(count), int32(batch), int32(frames), int32(channels), int32(groups)
		launch("group_stats", work, unsafe.Pointer(&xp), unsafe.Pointer(&sp), unsafe.Pointer(&bs), unsafe.Pointer(&t), unsafe.Pointer(&c), unsafe.Pointer(&ng), unsafe.Pointer(&eps))
		launch("group_f", count, unsafe.Pointer(&xp), unsafe.Pointer(&wp), unsafe.Pointer(&bp), unsafe.Pointer(&sp), unsafe.Pointer(&yp), unsafe.Pointer(&n), unsafe.Pointer(&t), unsafe.Pointer(&c), unsafe.Pointer(&ng))
		return nil
	})
}

func (b *cudaInferenceBackend) Conv1d(out, x, weight, bias *gpu.Buffer, o gpu.Conv1dOptions) error {
	length, err := o.OutputLength()
	if err != nil {
		return err
	}
	xSize, err := gpu.Elements(o.Batch, o.InputLength, o.InChannels)
	if err != nil {
		return err
	}
	wSize, err := gpu.Elements(o.OutChannels, o.InChannels, o.Kernel)
	if err != nil {
		return err
	}
	ySize, err := gpu.Elements(o.Batch, length, o.OutChannels)
	if err != nil {
		return err
	}
	colSize, err := gpu.Elements(o.Batch, length, o.InChannels, o.Kernel)
	if err != nil {
		return err
	}
	inputs, sizes := []*gpu.Buffer{x, weight}, []int{xSize, wSize}
	if bias != nil {
		inputs, sizes = append(inputs, bias), append(sizes, o.OutChannels)
	}
	v, err := b.operands(out, ySize, inputs, sizes...)
	if err != nil {
		return err
	}
	return inferenceCUDA(func() error {
		cols, err := cuda.Alloc(colSize * 4)
		if err != nil {
			return err
		}
		defer cols.Free()
		if err := kernels.Im2colStride(v[1], cols, o.Batch, o.InChannels, o.InputLength, o.Kernel, length, o.Stride, o.Padding, o.Dilation); err != nil {
			return err
		}
		rows, depth := o.Batch*length, o.InChannels*o.Kernel
		if err := (ExecutionOptions{}).gemmSingle(rows, o.OutChannels, depth, false, true, ptr(cols), ptr(v[2]), ptr(v[0]), 0); err != nil {
			return err
		}
		if bias != nil {
			return kernels.AddBiasColumns(v[0], v[3], rows, o.OutChannels)
		}
		return nil
	})
}

func (b *cudaInferenceBackend) Synchronize() error {
	return inferenceCUDA(func() error {
		if stream := cuda.CurrentStream(); stream != nil {
			return stream.Synchronize()
		}
		return cuda.Synchronize()
	})
}

func (b *cudaInferenceBackend) checkContext(memories ...*cudaInferenceMemory) error {
	device, err := cuda.CurrentDevice()
	if err != nil {
		return err
	}
	stream := cuda.CurrentStream()
	for _, memory := range memories {
		if memory.buffer.Device() != device || memory.stream != stream {
			return fmt.Errorf("%w: CUDA allocation device/stream differs from the current context", gpu.ErrBackendMismatch)
		}
	}
	return nil
}

func (b *cudaInferenceBackend) viewOperandMemories(out *gpu.Buffer, n int, views ...gpu.View) (*cudaInferenceMemory, []*cudaInferenceMemory, error) {
	outMem, err := b.memory(out, n)
	if err != nil {
		return nil, nil, err
	}
	memories := make([]*cudaInferenceMemory, len(views))
	for i, view := range views {
		if out == view.Buffer {
			return nil, nil, fmt.Errorf("%w: view output aliases input", gpu.ErrInvalidArgument)
		}
		mem, err := b.memory(view.Buffer, view.Buffer.Len())
		if err != nil {
			return nil, nil, err
		}
		memories[i] = mem
	}
	if err := b.checkContext(append([]*cudaInferenceMemory{outMem}, memories...)...); err != nil {
		return nil, nil, err
	}
	return outMem, memories, nil
}

const cudaInferenceViewStoreSource = `
struct CudaInferenceViewAxes6 { int d[6]; };
__device__ int cuda_inference_view_index(int i, CudaInferenceViewAxes6 shape, CudaInferenceViewAxes6 stride, int offset) {
	int j = offset;
	for (int axis = 5; axis >= 0; --axis) {
		int dim = shape.d[axis];
		int c = i % dim;
		i /= dim;
		j += c * stride.d[axis];
	}
	return j;
}
extern "C" __global__ void cuda_inference_view_store(const float* src, float* dst, int n, CudaInferenceViewAxes6 shape, CudaInferenceViewAxes6 stride, int offset) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) dst[cuda_inference_view_index(i, shape, stride, offset)] = src[i];
}
`

var cudaInferenceViewStoreCache cuda.KernelCache

func launchCUDAInferenceViewStore(dst, src *cuda.Buffer, shape, stride []int, offset, n int) {
	functions, err := cudaInferenceViewStoreCache.Get(cudaInferenceViewStoreSource, "cuda_inference_view_store")
	if err != nil {
		panic(err)
	}
	s, st := viewMeta(shape, stride)
	count, off := int32(n), int32(offset)
	sp, dp := ptr(src), ptr(dst)
	timedGPU("cuda_inference_view_store", func() error {
		return functions["cuda_inference_view_store"].Launch([3]int{(n + 255) / 256, 1, 1}, [3]int{256, 1, 1}, 0, nil,
			[]unsafe.Pointer{unsafe.Pointer(&sp), unsafe.Pointer(&dp), unsafe.Pointer(&count), unsafe.Pointer(&s), unsafe.Pointer(&st), unsafe.Pointer(&off)})
	})
}

func (b *cudaInferenceBackend) Gather(out *gpu.Buffer, src gpu.View) error {
	n, err := src.Validate(b)
	if err != nil {
		return err
	}
	outMem, memories, err := b.viewOperandMemories(out, n, src)
	if err != nil {
		return err
	}
	if n == 0 {
		return nil
	}
	srcMem := memories[0]
	return inferenceCUDA(func() error {
		s, st := viewMeta(src.Shape, src.Strides)
		count, off := int32(n), int32(src.Offset)
		x, y := ptr(srcMem.buffer), ptr(outMem.buffer)
		launch("view_gather", n, unsafe.Pointer(&x), unsafe.Pointer(&y), unsafe.Pointer(&count), unsafe.Pointer(&s), unsafe.Pointer(&st), unsafe.Pointer(&off))
		return nil
	})
}

func (b *cudaInferenceBackend) Scatter(dst gpu.View, src *gpu.Buffer) error {
	n, err := dst.ValidateWrite(b)
	if err != nil {
		return err
	}
	srcMem, err := b.memory(src, n)
	if err != nil {
		return err
	}
	if src == dst.Buffer {
		return fmt.Errorf("%w: view copy aliases input", gpu.ErrInvalidArgument)
	}
	dstMem, err := b.memory(dst.Buffer, dst.Buffer.Len())
	if err != nil {
		return err
	}
	if err := b.checkContext(srcMem, dstMem); err != nil {
		return err
	}
	if n == 0 {
		return nil
	}
	return inferenceCUDA(func() error {
		launchCUDAInferenceViewStore(dstMem.buffer, srcMem.buffer, dst.Shape, dst.Strides, dst.Offset, n)
		return nil
	})
}

func (b *cudaInferenceBackend) binaryViews(out *gpu.Buffer, a, right gpu.View, kind int32) error {
	n, err := a.Validate(b)
	if err != nil {
		return err
	}
	rn, err := right.Validate(b)
	if err != nil {
		return err
	}
	if n != rn || !slices.Equal(a.Shape, right.Shape) {
		return fmt.Errorf("%w: view operands must share a shape", gpu.ErrInvalidArgument)
	}
	outMem, memories, err := b.viewOperandMemories(out, n, a, right)
	if err != nil {
		return err
	}
	if n == 0 {
		return nil
	}
	aMem, rMem := memories[0], memories[1]
	return inferenceCUDA(func() error {
		shape, _ := viewMeta(a.Shape, strides(a.Shape))
		_, as := viewMeta(a.Shape, a.Strides)
		_, bs := viewMeta(right.Shape, right.Strides)
		count := int32(n)
		ap := ptr(aMem.buffer) + uintptr(a.Offset*4)
		bp := ptr(rMem.buffer) + uintptr(right.Offset*4)
		yp := ptr(outMem.buffer)
		launch("binary_nd_f", n, unsafe.Pointer(&ap), unsafe.Pointer(&bp), unsafe.Pointer(&yp), unsafe.Pointer(&count), unsafe.Pointer(&shape), unsafe.Pointer(&as), unsafe.Pointer(&bs), unsafe.Pointer(&kind))
		return nil
	})
}

func (b *cudaInferenceBackend) AddViews(out *gpu.Buffer, a, right gpu.View) error {
	return b.binaryViews(out, a, right, 0)
}

func (b *cudaInferenceBackend) MulViews(out *gpu.Buffer, a, right gpu.View) error {
	return b.binaryViews(out, a, right, 2)
}

func (b *cudaInferenceBackend) BinaryOpViews(op gpu.BinaryOp, out *gpu.Buffer, a, right gpu.View) error {
	if int(op) >= len(binaryKernelKinds) {
		return fmt.Errorf("%w: binary op", gpu.ErrInvalidArgument)
	}
	return b.binaryViews(out, a, right, binaryKernelKinds[op])
}

type cudaMatrixView struct {
	buffer         *cuda.Buffer
	shape, strides []int
	offset         int
}

func (v cudaMatrixView) matrixLayout(rows, cols int) (transposed bool, leading int, ok bool) {
	rowStride := v.strides[len(v.strides)-2]
	colStride := v.strides[len(v.strides)-1]
	if colStride == 1 && (rows <= 1 || rowStride >= cols) {
		if rows <= 1 {
			return false, cols, true
		}
		return false, rowStride, true
	}
	if rowStride == 1 && (cols <= 1 || colStride >= rows) {
		if cols <= 1 {
			return true, rows, true
		}
		return true, colStride, true
	}
	return false, 0, false
}

func cudaMatrixBatchOffset(view cudaMatrixView, batch []int, z int) int {
	offset := view.offset
	rest := z
	srcRank := len(view.shape) - 2
	for i := len(batch) - 1; i >= 0; i-- {
		coord := rest % batch[i]
		rest /= batch[i]
		if j := i - len(batch) + srcRank; j >= 0 && view.shape[j] != 1 {
			offset += coord * view.strides[j]
		}
	}
	return offset
}

func (b *cudaInferenceBackend) MatMulViews(out *gpu.Buffer, a, right gpu.View) error {
	if _, err := a.Validate(b); err != nil {
		return err
	}
	if _, err := right.Validate(b); err != nil {
		return err
	}
	shape, err := gpu.MatMulShape(a.Shape, right.Shape)
	if err != nil {
		return err
	}
	n, err := gpu.Elements(shape...)
	if err != nil {
		return err
	}
	outMem, err := b.memory(out, n)
	if err != nil {
		return err
	}
	if out == a.Buffer || out == right.Buffer {
		return fmt.Errorf("%w: GEMM output aliases input", gpu.ErrInvalidArgument)
	}
	aMem, err := b.memory(a.Buffer, a.Buffer.Len())
	if err != nil {
		return err
	}
	rMem, err := b.memory(right.Buffer, right.Buffer.Len())
	if err != nil {
		return err
	}
	if err := b.checkContext(outMem, aMem, rMem); err != nil {
		return err
	}
	if n == 0 {
		return nil
	}
	m, cols := shape[len(shape)-2], shape[len(shape)-1]
	k := a.Shape[len(a.Shape)-1]
	if k == 0 {
		return inferenceCUDA(func() error { return outMem.buffer.Memset(0, n*4) })
	}
	return inferenceCUDA(func() error {
		av := cudaMatrixView{buffer: aMem.buffer, shape: a.Shape, strides: a.Strides, offset: a.Offset}
		bv := cudaMatrixView{buffer: rMem.buffer, shape: right.Shape, strides: right.Strides, offset: right.Offset}
		var tempA, tempB *cuda.Buffer
		defer func() {
			if tempA != nil {
				tempA.Free()
			}
			if tempB != nil {
				tempB.Free()
			}
		}()
		materialize := func(view gpu.View, src *cuda.Buffer, dest **cuda.Buffer) (cudaMatrixView, error) {
			count, err := gpu.Elements(view.Shape...)
			if err != nil {
				return cudaMatrixView{}, err
			}
			temp, err := cuda.Alloc(count * 4)
			if err != nil {
				return cudaMatrixView{}, err
			}
			*dest = temp
			if count > 0 {
				s, st := viewMeta(view.Shape, view.Strides)
				cnt, off := int32(count), int32(view.Offset)
				x, y := ptr(src), ptr(temp)
				launch("view_gather", count, unsafe.Pointer(&x), unsafe.Pointer(&y), unsafe.Pointer(&cnt), unsafe.Pointer(&s), unsafe.Pointer(&st), unsafe.Pointer(&off))
			}
			return cudaMatrixView{buffer: temp, shape: view.Shape, strides: strides(view.Shape)}, nil
		}
		aTrans, aLead, aOK := av.matrixLayout(m, k)
		bTrans, bLead, bOK := bv.matrixLayout(k, cols)
		if aOK && bOK && aTrans && bTrans {
			aOK = false
		}
		if !aOK {
			av, err = materialize(a, aMem.buffer, &tempA)
			if err != nil {
				return err
			}
			aTrans, aLead, aOK = av.matrixLayout(m, k)
		}
		if !bOK {
			bv, err = materialize(right, rMem.buffer, &tempB)
			if err != nil {
				return err
			}
			bTrans, bLead, bOK = bv.matrixLayout(k, cols)
		}
		if !aOK || !bOK {
			return fmt.Errorf("%w: GEMM operand layout", gpu.ErrUnsupported)
		}
		batchShape := shape[:len(shape)-2]
		batches, err := gpu.Elements(batchShape...)
		if err != nil {
			return err
		}
		for z := 0; z < batches; z++ {
			ap := ptr(av.buffer) + uintptr(cudaMatrixBatchOffset(av, batchShape, z)*4)
			bp := ptr(bv.buffer) + uintptr(cudaMatrixBatchOffset(bv, batchShape, z)*4)
			cp := ptr(outMem.buffer) + uintptr(z*m*cols*4)
			switch {
			case !aTrans && !bTrans:
				err = blas().SgemmRowMajor(m, cols, k, 1, ap, aLead, bp, bLead, 0, cp, cols)
			case !aTrans && bTrans:
				err = blas().SgemmRowMajorNT(m, cols, k, 1, ap, aLead, bp, bLead, 0, cp, cols)
			default:
				err = blas().SgemmRowMajorTransposeA(m, cols, k, 1, ap, aLead, bp, bLead, 0, cp, cols)
			}
			if err != nil {
				return err
			}
		}
		return nil
	})
}

func (b *cudaInferenceBackend) Reduce(op gpu.ReduceOp, out, a *gpu.Buffer, shape, axes []int) error {
	var mean bool
	switch op {
	case gpu.ReduceSum:
	case gpu.ReduceMean:
		mean = true
	default:
		return fmt.Errorf("%w: reduce op", gpu.ErrInvalidArgument)
	}
	if len(shape) > 6 {
		return fmt.Errorf("%w: reduce rank", gpu.ErrInvalidArgument)
	}
	inN, err := gpu.Elements(shape...)
	if err != nil {
		return err
	}
	selected := make([]bool, len(shape))
	for _, ax := range axes {
		if ax < 0 {
			ax += len(shape)
		}
		if ax < 0 || ax >= len(shape) || selected[ax] {
			return fmt.Errorf("%w: reduce axis", gpu.ErrInvalidArgument)
		}
		selected[ax] = true
	}
	kept := make([]int, 0, len(shape))
	for i, d := range shape {
		if !selected[i] {
			kept = append(kept, d)
		}
	}
	outN, err := gpu.Elements(kept...)
	if err != nil {
		return err
	}
	v, err := b.operands(out, outN, []*gpu.Buffer{a}, inN)
	if err != nil {
		return err
	}
	if outN == 0 {
		return nil
	}
	return inferenceCUDA(func() error {
		yp := v[0]
		if inN == 0 {
			fill := byte(0)
			if mean {
				fill = 0xff
			}
			return yp.Memset(fill, outN*4)
		}
		if inN == outN {
			return yp.CopyFromBuffer(v[1])
		}
		if err := yp.Memset(0, outN*4); err != nil {
			return err
		}
		scale := float32(1)
		if mean {
			scale = 1 / float32(inN/outN)
		}
		if outN == 1 {
			launchScalarReduce(ptr(v[1]), ptr(yp), int32(inN), scale)
			return nil
		}
		mapStride := make([]int, len(shape))
		outStride := strides(kept)
		next := 0
		for i := range shape {
			if !selected[i] {
				mapStride[i] = outStride[next]
				next++
			}
		}
		shapeMeta, mapped := viewMeta(shape, mapStride)
		xp, ypPtr := ptr(v[1]), ptr(yp)
		count := int32(inN)
		launch("reduce_nd_f", inN, unsafe.Pointer(&xp), unsafe.Pointer(&ypPtr), unsafe.Pointer(&count), unsafe.Pointer(&shapeMeta), unsafe.Pointer(&mapped), unsafe.Pointer(&scale))
		return nil
	})
}

func (b *cudaInferenceBackend) Conv2d(out, input, weight, bias *gpu.Buffer, o gpu.Conv2dOptions) error {
	oh, ow, err := o.OutputShape()
	if err != nil {
		return err
	}
	xSize, err := gpu.Elements(o.Batch, o.InChannels, o.Height, o.Width)
	if err != nil {
		return err
	}
	wSize, err := gpu.Elements(o.OutChannels, o.InChannels/o.Groups, o.KernelH, o.KernelW)
	if err != nil {
		return err
	}
	ySize, err := gpu.Elements(o.Batch, o.OutChannels, oh, ow)
	if err != nil {
		return err
	}
	inputs := []*gpu.Buffer{input, weight}
	sizes := []int{xSize, wSize}
	if bias != nil {
		inputs = append(inputs, bias)
		sizes = append(sizes, o.OutChannels)
	}
	v, err := b.operands(out, ySize, inputs, sizes...)
	if err != nil {
		return err
	}
	if ySize == 0 {
		return nil
	}
	s := conv2dSpec{
		batch: o.Batch, ci: o.InChannels, h: o.Height, width: o.Width,
		co: o.OutChannels, kh: o.KernelH, kw: o.KernelW, oh: oh, ow: ow,
		options: Conv2dOptions{
			Stride: [2]int{o.StrideH, o.StrideW}, Padding: [2]int{o.PadH, o.PadW},
			Dilation: [2]int{o.DilationH, o.DilationW}, Groups: o.Groups,
		},
	}
	return inferenceCUDA(func() error {
		depth, co, spatial, tile := s.depth(), s.outChannels(), s.oh*s.ow, s.tileColumns()
		cols, err := cuda.Alloc(depth * tile * 4)
		if err != nil {
			return err
		}
		defer cols.Free()
		values, err := cuda.Alloc(co * tile * 4)
		if err != nil {
			return err
		}
		defer values.Free()
		meta := s.gpuMeta()
		var bp uintptr
		if bias != nil {
			bp = ptr(v[3])
		}
		for n := 0; n < s.batch; n++ {
			for group := 0; group < s.options.Groups; group++ {
				wp := ptr(v[2]) + uintptr(group*co*depth*4)
				for start := 0; start < spatial; start += tile {
					count := min(tile, spatial-start)
					conv2dTileLaunch("c2_columns", depth*count, ptr(v[1]), ptr(cols), meta, n, group, start, count)
					timedGPU("conv2d_forward_sgemm", func() error {
						return blas().SgemmRowMajor(co, count, depth, 1, wp, depth, ptr(cols), count, 0, ptr(values), count)
					})
					vp, yp := ptr(values), ptr(v[0])
					nn, gr, st, ct := int32(n), int32(group), int32(start), int32(count)
					launchConv2d("c2_output", co*count, unsafe.Pointer(&vp), unsafe.Pointer(&bp), unsafe.Pointer(&yp), unsafe.Pointer(&meta), unsafe.Pointer(&nn), unsafe.Pointer(&gr), unsafe.Pointer(&st), unsafe.Pointer(&ct))
				}
			}
		}
		return nil
	})
}

func validCUDAInferencePoolAxis(input, kernel, stride, start, end, dilation, output int) bool {
	for _, d := range []int{input, kernel, stride, dilation, output} {
		if d < 1 || d > math.MaxInt32 {
			return false
		}
	}
	if start < 0 || start > math.MaxInt32 || end < 0 || end > math.MaxInt32 {
		return false
	}
	padded := int64(input) + int64(start) + int64(end)
	span := int64(dilation)*int64(kernel-1) + 1
	if padded > math.MaxInt32 || span > math.MaxInt32 || span > padded {
		return false
	}
	return (padded-span)/int64(stride)+1 == int64(output)
}

func (b *cudaInferenceBackend) MaxPool2d(out, x *gpu.Buffer, o gpu.Pool2dOptions) error {
	return b.pool2d(out, x, o, false)
}

func (b *cudaInferenceBackend) AvgPool2d(out, x *gpu.Buffer, o gpu.Pool2dOptions) error {
	return b.pool2d(out, x, o, true)
}

func (b *cudaInferenceBackend) pool2d(out, x *gpu.Buffer, o gpu.Pool2dOptions, avg bool) error {
	if o.Batch < 1 || o.Channels < 1 ||
		!validCUDAInferencePoolAxis(o.Height, o.KernelH, o.StrideH, o.PadH, o.EndPadH, o.DilationH, o.OutH) ||
		!validCUDAInferencePoolAxis(o.Width, o.KernelW, o.StrideW, o.PadW, o.EndPadW, o.DilationW, o.OutW) {
		return fmt.Errorf("%w: pooling dimensions", gpu.ErrInvalidArgument)
	}
	if avg {
		if o.DilationH != 1 || o.DilationW != 1 {
			return fmt.Errorf("%w: dilated AvgPool2d", gpu.ErrUnsupported)
		}
		if o.IncludePad && (o.EndPadH > o.PadH || o.EndPadW > o.PadW) {
			return fmt.Errorf("%w: AvgPool2d ceil padding", gpu.ErrUnsupported)
		}
	}
	xSize, err := gpu.Elements(o.Batch, o.Channels, o.Height, o.Width)
	if err != nil {
		return err
	}
	ySize, err := gpu.Elements(o.Batch, o.Channels, o.OutH, o.OutW)
	if err != nil {
		return err
	}
	v, err := b.operands(out, ySize, []*gpu.Buffer{x}, xSize)
	if err != nil {
		return err
	}
	if ySize == 0 {
		return nil
	}
	exclude := int32(0)
	if avg && !o.IncludePad {
		exclude = 1
	}
	meta := [14]int32{int32(o.Height), int32(o.Width), int32(o.OutH), int32(o.OutW), int32(o.KernelH), int32(o.KernelW),
		int32(o.StrideH), int32(o.StrideW), int32(o.PadH), int32(o.PadW), int32(o.DilationH), int32(o.DilationW), exclude, 0}
	kind := int32(0)
	if avg {
		kind = 1
	}
	return inferenceCUDA(func() error {
		xp, yp, ip := ptr(v[1]), ptr(v[0]), uintptr(0)
		count, mode := int32(ySize), kind
		launchPool2d("pool2d_f", ySize, unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&ip), unsafe.Pointer(&meta), unsafe.Pointer(&count), unsafe.Pointer(&mode))
		return nil
	})
}

func (b *cudaInferenceBackend) BatchNormEval(out, x, weight, bias, mean, variance *gpu.Buffer, outer, channels, inner int, eps float32) error {
	if outer < 1 || channels < 1 || inner < 1 || !validInferenceEps(eps) {
		return fmt.Errorf("%w: BatchNorm dimensions/epsilon", gpu.ErrInvalidArgument)
	}
	n, err := gpu.Elements(outer, channels, inner)
	if err != nil {
		return err
	}
	if _, err := gpu.Elements(2, channels); err != nil {
		return err
	}
	inputs := []*gpu.Buffer{x, mean, variance}
	sizes := []int{n, channels, channels}
	weightIdx, biasIdx := -1, -1
	if weight != nil {
		weightIdx = len(inputs)
		inputs = append(inputs, weight)
		sizes = append(sizes, channels)
	}
	if bias != nil {
		biasIdx = len(inputs)
		inputs = append(inputs, bias)
		sizes = append(sizes, channels)
	}
	v, err := b.operands(out, n, inputs, sizes...)
	if err != nil {
		return err
	}
	if n == 0 {
		return nil
	}
	return inferenceCUDA(func() error {
		stats, err := cuda.Alloc(2 * channels * 4)
		if err != nil {
			return err
		}
		defer stats.Free()
		var wp, bp uintptr
		if weightIdx >= 0 {
			wp = ptr(v[weightIdx+1])
		}
		if biasIdx >= 0 {
			bp = ptr(v[biasIdx+1])
		}
		xp, mp, vp, sp, yp := ptr(v[1]), ptr(v[2]), ptr(v[3]), ptr(stats), ptr(v[0])
		cp := uintptr(0)
		ch32, inner32 := int32(channels), int32(inner)
		samples32 := int32(n / channels)
		zero, cumulative := int32(0), int32(0)
		momentum := float32(0)
		launchBatchNorm("bn_stats", channels, 256, unsafe.Pointer(&xp), unsafe.Pointer(&mp), unsafe.Pointer(&vp), unsafe.Pointer(&cp), unsafe.Pointer(&sp),
			unsafe.Pointer(&ch32), unsafe.Pointer(&inner32), unsafe.Pointer(&samples32), unsafe.Pointer(&zero), unsafe.Pointer(&cumulative), unsafe.Pointer(&eps), unsafe.Pointer(&momentum))
		count := int32(n)
		launchBatchNorm("bn_f", (n+255)/256, 256, unsafe.Pointer(&xp), unsafe.Pointer(&wp), unsafe.Pointer(&bp), unsafe.Pointer(&sp), unsafe.Pointer(&yp), unsafe.Pointer(&count), unsafe.Pointer(&ch32), unsafe.Pointer(&inner32))
		return nil
	})
}
