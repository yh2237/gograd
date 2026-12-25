package autograd

import (
	"errors"
	"fmt"
	"math"
	"testing"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/gpu"
	"github.com/yh2237/gograd/tensor"
)

func cudaPerfRun(t *testing.T, name string, fn func(*testing.T)) {
	t.Helper()
	t.Run(name, func(t *testing.T) {
		ctx, err := NewCUDAContext()
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(ctx.Close)
		fn(t)
	})
}

func cudaPerfBackend(t *testing.T) gpu.Backend {
	t.Helper()
	if !cuda.Available() || !gpu.Available("cuda") {
		t.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(ctx.Close)
	b, err := gpu.Get("cuda")
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func cudaPerfUpload(t *testing.T, b gpu.Backend, values []float32) *gpu.Buffer {
	t.Helper()
	x, err := b.Upload(values)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { b.Release(x) })
	return x
}

func cudaPerfAlloc(t *testing.T, b gpu.Backend, n int) *gpu.Buffer {
	t.Helper()
	x, err := b.Alloc(n)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { b.Release(x) })
	return x
}

func cudaPerfDownload(t *testing.T, b gpu.Backend, x *gpu.Buffer) []float32 {
	t.Helper()
	values, err := b.Download(x, x.Len())
	if err != nil {
		t.Fatal(err)
	}
	return values
}

func cudaPerfCPU(t *testing.T, values []float32, shape []int, fn func(*Tensor) *Tensor) []float32 {
	t.Helper()
	x := conv2dTestTensor(t, values, shape, tensor.CPU, false)
	y := fn(x)
	defer y.ReleaseGraph()
	out, err := y.ToHost()
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func cudaPerfPattern(n int, positive bool) []float32 {
	out := make([]float32, n)
	for i := range out {
		v := float32(i%29-14) * 0.125
		if positive && v <= 0 {
			v += 2.5
		}
		out[i] = v
	}
	return out
}

func TestCUDAPerfInferenceInterfaces(t *testing.T) {
	b := cudaPerfBackend(t)
	copier, ok := b.(gpu.Copier)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.Copier")
	}
	binary, ok := b.(gpu.BinaryOpBackend)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.BinaryOpBackend")
	}
	scalar, ok := b.(gpu.ScalarOpBackend)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.ScalarOpBackend")
	}
	unary, ok := b.(gpu.UnaryOpBackend)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.UnaryOpBackend")
	}
	param, ok := b.(gpu.ParamActivationBackend)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.ParamActivationBackend")
	}
	exact, ok := b.(gpu.ExactGELUBackend)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.ExactGELUBackend")
	}
	logSoftmax, ok := b.(gpu.LogSoftmaxBackend)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.LogSoftmaxBackend")
	}
	rms, ok := b.(gpu.RMSNormBackend)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.RMSNormBackend")
	}
	rope, ok := b.(gpu.RoPEBackend)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.RoPEBackend")
	}
	fused, ok := b.(gpu.FusedBiasBackend)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.FusedBiasBackend")
	}

	cudaPerfRun(t, "Copier", func(t *testing.T) {
		values := cudaPerfPattern(513, false)
		src := cudaPerfUpload(t, b, values)
		out := cudaPerfAlloc(t, b, len(values))
		if err := copier.Copy(out, src, len(values)); err != nil {
			t.Fatal(err)
		}
		conv2dClose(t, "copy", cudaPerfDownload(t, b, out), values, 0, 0)
		if err := copier.Copy(out, out, len(values)); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("aliased copy error = %v", err)
		}
	})

	cudaPerfRun(t, "BinaryOp", func(t *testing.T) {
		n := 137
		av, bv := cudaPerfPattern(n, false), cudaPerfPattern(n, false)
		for i := range bv {
			if bv[i] == 0 {
				bv[i] = 0.5
			}
		}
		a, right, out := cudaPerfUpload(t, b, av), cudaPerfUpload(t, b, bv), cudaPerfAlloc(t, b, n)
		x := conv2dTestTensor(t, av, []int{n}, tensor.CPU, false)
		y := conv2dTestTensor(t, bv, []int{n}, tensor.CPU, false)
		for _, tc := range []struct {
			name string
			op   gpu.BinaryOp
			fn   func(*Tensor, *Tensor) *Tensor
		}{
			{"sub", gpu.BinarySub, Sub},
			{"div", gpu.BinaryDiv, Div},
			{"max", gpu.BinaryMax, Max},
			{"min", gpu.BinaryMin, Min},
		} {
			cudaPerfRun(t, tc.name, func(t *testing.T) {
				if err := binary.BinaryOp(tc.op, out, a, right, n); err != nil {
					t.Fatal(err)
				}
				ref := tc.fn(x, y)
				want, err := ref.ToHost()
				ref.ReleaseGraph()
				if err != nil {
					t.Fatal(err)
				}
				conv2dClose(t, tc.name, cudaPerfDownload(t, b, out), want, 1e-5, 1e-5)
			})
		}
		if err := binary.BinaryOp(gpu.BinaryOp(99), out, a, right, n); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("invalid BinaryOp error = %v", err)
		}
	})

	cudaPerfRun(t, "ScalarOp", func(t *testing.T) {
		n := 131
		av := cudaPerfPattern(n, true)
		a, out := cudaPerfUpload(t, b, av), cudaPerfAlloc(t, b, n)
		x := conv2dTestTensor(t, av, []int{n}, tensor.CPU, false)
		for _, tc := range []struct {
			name  string
			op    gpu.ScalarOp
			value float32
			fn    func(*Tensor, float32) *Tensor
		}{
			{"add", gpu.ScalarAdd, 1.25, AddScalar},
			{"sub", gpu.ScalarSub, 0.75, SubScalar},
			{"div", gpu.ScalarDiv, 2.5, DivScalar},
			{"pow", gpu.ScalarPow, 1.5, PowScalar},
		} {
			cudaPerfRun(t, tc.name, func(t *testing.T) {
				if err := scalar.ScalarOp(tc.op, out, a, n, tc.value); err != nil {
					t.Fatal(err)
				}
				ref := tc.fn(x, tc.value)
				want, err := ref.ToHost()
				ref.ReleaseGraph()
				if err != nil {
					t.Fatal(err)
				}
				conv2dClose(t, tc.name, cudaPerfDownload(t, b, out), want, 1e-4, 1e-4)
			})
		}
		if err := scalar.ScalarOp(gpu.ScalarOp(99), out, a, n, 2); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("invalid ScalarOp error = %v", err)
		}
	})

	cudaPerfRun(t, "UnaryOp", func(t *testing.T) {
		n := 127
		mixed, positive := cudaPerfPattern(n, false), cudaPerfPattern(n, true)
		// Clamp mixed values into domains where log1p and exp stay finite.
		for i := range mixed {
			if mixed[i] < 0 {
				mixed[i] *= 0.1
			}
		}
		out := cudaPerfAlloc(t, b, n)
		for _, tc := range []struct {
			name string
			op   gpu.UnaryOp
			vals []float32
			fn   func(*Tensor) *Tensor
		}{
			{"exp", gpu.UnaryExp, mixed, Exp},
			{"log", gpu.UnaryLog, positive, Log},
			{"abs", gpu.UnaryAbs, mixed, Abs},
			{"tanh", gpu.UnaryTanh, mixed, Tanh},
			{"relu", gpu.UnaryReLU, mixed, ReLU},
			{"sin", gpu.UnarySin, mixed, Sin},
			{"cos", gpu.UnaryCos, mixed, Cos},
			{"sqrt", gpu.UnarySqrt, positive, Sqrt},
			{"sigmoid", gpu.UnarySigmoid, mixed, Sigmoid},
			{"softplus", gpu.UnarySoftplus, mixed, Softplus},
			{"erf", gpu.UnaryErf, mixed, Erf},
			{"log1p", gpu.UnaryLog1p, positive, Log1p},
			{"expm1", gpu.UnaryExpm1, mixed, Expm1},
			{"silu", gpu.UnarySiLU, mixed, SiLU},
		} {
			cudaPerfRun(t, tc.name, func(t *testing.T) {
				a := cudaPerfUpload(t, b, tc.vals)
				if err := unary.UnaryOp(tc.op, out, a, n); err != nil {
					t.Fatal(err)
				}
				want := cudaPerfCPU(t, tc.vals, []int{n}, tc.fn)
				conv2dClose(t, tc.name, cudaPerfDownload(t, b, out), want, 1e-4, 1e-4)
			})
		}
		cudaPerfRun(t, "clamp", func(t *testing.T) {
			a := cudaPerfUpload(t, b, mixed)
			if err := unary.Clamp(out, a, n, -0.5, 0.75); err != nil {
				t.Fatal(err)
			}
			want := cudaPerfCPU(t, mixed, []int{n}, func(x *Tensor) *Tensor { return Clamp(x, -0.5, 0.75) })
			conv2dClose(t, "clamp", cudaPerfDownload(t, b, out), want, 0, 0)
		})
		if err := unary.UnaryOp(gpu.UnaryOp(99), out, cudaPerfUpload(t, b, mixed), n); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("invalid UnaryOp error = %v", err)
		}
	})

	cudaPerfRun(t, "ParamActivation", func(t *testing.T) {
		n := 129
		vals := cudaPerfPattern(n, false)
		a := cudaPerfUpload(t, b, vals)
		out := cudaPerfAlloc(t, b, n)
		if err := param.LeakyReLU(out, a, n, 0.125); err != nil {
			t.Fatal(err)
		}
		want := cudaPerfCPU(t, vals, []int{n}, func(x *Tensor) *Tensor { return LeakyReLU(x, 0.125) })
		conv2dClose(t, "leaky_relu", cudaPerfDownload(t, b, out), want, 1e-5, 1e-5)
		if err := param.ELU(out, a, n, 0.75); err != nil {
			t.Fatal(err)
		}
		want = cudaPerfCPU(t, vals, []int{n}, func(x *Tensor) *Tensor { return ELU(x, 0.75) })
		conv2dClose(t, "elu", cudaPerfDownload(t, b, out), want, 1e-4, 1e-4)
	})

	cudaPerfRun(t, "ExactGELU", func(t *testing.T) {
		n := 133
		vals := cudaPerfPattern(n, false)
		a, out := cudaPerfUpload(t, b, vals), cudaPerfAlloc(t, b, n)
		if err := exact.GELUExact(out, a, n); err != nil {
			t.Fatal(err)
		}
		want := cudaPerfCPU(t, vals, []int{n}, func(x *Tensor) *Tensor { return GELU(x, false) })
		conv2dClose(t, "gelu_exact", cudaPerfDownload(t, b, out), want, 1e-4, 1e-4)
	})

	cudaPerfRun(t, "LogSoftmax", func(t *testing.T) {
		const rows, cols = 7, 33
		vals := cudaPerfPattern(rows*cols, false)
		a, out := cudaPerfUpload(t, b, vals), cudaPerfAlloc(t, b, rows*cols)
		if err := logSoftmax.LogSoftmax(out, a, rows, cols); err != nil {
			t.Fatal(err)
		}
		want := cudaPerfCPU(t, vals, []int{rows, cols}, func(x *Tensor) *Tensor { return LogSoftmax(x, -1) })
		conv2dClose(t, "log_softmax", cudaPerfDownload(t, b, out), want, 1e-4, 1e-4)
		if err := logSoftmax.LogSoftmax(out, a, rows, 0); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("empty LogSoftmax error = %v", err)
		}
	})

	cudaPerfRun(t, "RMSNorm", func(t *testing.T) {
		const rows, cols = 5, 17
		vals, weight := cudaPerfPattern(rows*cols, false), cudaPerfPattern(cols, true)
		x, w, out := cudaPerfUpload(t, b, vals), cudaPerfUpload(t, b, weight), cudaPerfAlloc(t, b, rows*cols)
		if err := rms.RMSNormLast(out, x, w, rows, cols, 1e-5); err != nil {
			t.Fatal(err)
		}
		cx := conv2dTestTensor(t, vals, []int{rows, cols}, tensor.CPU, false)
		cw := conv2dTestTensor(t, weight, []int{cols}, tensor.CPU, false)
		ref := RMSNormLast(cx, cw, 1e-5)
		want, err := ref.ToHost()
		ref.ReleaseGraph()
		if err != nil {
			t.Fatal(err)
		}
		conv2dClose(t, "rmsnorm", cudaPerfDownload(t, b, out), want, 1e-4, 1e-4)
		if err := rms.RMSNormLast(out, x, w, rows, 0, 1e-5); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("empty RMSNorm error = %v", err)
		}
	})

	cudaPerfRun(t, "RoPE", func(t *testing.T) {
		const bh, seq, half, offset = 6, 5, 4, 3
		shape := []int{2, 3, seq, 2 * half}
		vals := cudaPerfPattern(bh*seq*2*half, false)
		x, out := cudaPerfUpload(t, b, vals), cudaPerfAlloc(t, b, len(vals))
		if err := rope.RotaryHalf(out, x, bh, seq, half, offset, 10000); err != nil {
			t.Fatal(err)
		}
		want := cudaPerfCPU(t, vals, shape, func(t *Tensor) *Tensor { return RotaryHalfWithOffset(t, 10000, offset) })
		conv2dClose(t, "rope", cudaPerfDownload(t, b, out), want, 1e-4, 1e-4)
		if err := rope.RotaryHalf(out, x, bh, seq, 0, offset, 10000); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("invalid RoPE error = %v", err)
		}
	})

	cudaPerfRun(t, "FusedBias", func(t *testing.T) {
		const rows, cols = 9, 13
		av, bv, rv := cudaPerfPattern(rows*cols, false), cudaPerfPattern(cols, false), cudaPerfPattern(rows*cols, false)
		a, bias, residual := cudaPerfUpload(t, b, av), cudaPerfUpload(t, b, bv), cudaPerfUpload(t, b, rv)
		out := cudaPerfAlloc(t, b, rows*cols)
		if err := fused.BiasGELU(out, a, bias, rows, cols); err != nil {
			t.Fatal(err)
		}
		want := cudaPerfCPU(t, av, []int{rows, cols}, func(x *Tensor) *Tensor {
			cb := conv2dTestTensor(t, bv, []int{cols}, tensor.CPU, false)
			return BiasGELU(x, cb)
		})
		conv2dClose(t, "bias_gelu", cudaPerfDownload(t, b, out), want, 1e-4, 1e-4)
		if err := fused.BiasResidual(out, a, bias, residual, rows, cols); err != nil {
			t.Fatal(err)
		}
		want = cudaPerfCPU(t, av, []int{rows, cols}, func(x *Tensor) *Tensor {
			cb := conv2dTestTensor(t, bv, []int{cols}, tensor.CPU, false)
			cr := conv2dTestTensor(t, rv, []int{rows, cols}, tensor.CPU, false)
			return BiasResidual(x, cb, cr)
		})
		conv2dClose(t, "bias_residual", cudaPerfDownload(t, b, out), want, 1e-6, 1e-6)
		if err := fused.BiasGELU(out, a, bias, rows, 0); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("invalid BiasGELU error = %v", err)
		}
	})
}

func TestCUDAPerfConv2dBiasGrad(t *testing.T) {
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	cases := []struct {
		name                      string
		batch, inC, h, w, outC    int
		kernel                    [2]int
		stride, padding, dilation int
		groups                    int
	}{
		{"single_position", 5, 3, 1, 1, 4, [2]int{1, 1}, 1, 0, 1, 1},
		{"small_spatial", 2, 3, 7, 9, 5, [2]int{3, 3}, 1, 1, 1, 1},
		{"large_spatial", 2, 4, 37, 41, 6, [2]int{3, 3}, 2, 1, 1, 2},
		{"dilated", 3, 2, 19, 23, 4, [2]int{3, 2}, 1, 2, 2, 1},
	}
	for _, tc := range cases {
		cudaPerfRun(t, tc.name, func(t *testing.T) {
			xVals := cudaPerfPattern(tc.batch*tc.inC*tc.h*tc.w, false)
			wVals := cudaPerfPattern(tc.outC*tc.inC/tc.groups*tc.kernel[0]*tc.kernel[1], false)
			bVals := cudaPerfPattern(tc.outC, false)
			opt := Conv2dOptions{
				Stride: [2]int{tc.stride, tc.stride}, Padding: [2]int{tc.padding, tc.padding},
				Dilation: [2]int{tc.dilation, tc.dilation}, Groups: tc.groups,
			}
			x := conv2dTestTensor(t, xVals, []int{tc.batch, tc.inC, tc.h, tc.w}, tensor.CUDA, false)
			w := conv2dTestTensor(t, wVals, []int{tc.outC, tc.inC / tc.groups, tc.kernel[0], tc.kernel[1]}, tensor.CUDA, false)
			b := conv2dTestTensor(t, bVals, []int{tc.outC}, tensor.CUDA, true)
			y := Conv2d(x, w, b, opt)
			defer y.ReleaseGraph()
			upVals := cudaPerfPattern(y.Numel(), false)
			up := conv2dTestTensor(t, upVals, y.Shape, tensor.CUDA, false)
			loss := Sum(Mul(y, up), 0, 1, 2, 3)
			defer loss.ReleaseGraph()
			if err := loss.Backward(); err != nil {
				t.Fatal(err)
			}
			got, err := b.GradToHost()
			if err != nil {
				t.Fatal(err)
			}
			spatial := y.Shape[2] * y.Shape[3]
			want := make([]float32, tc.outC)
			for n := 0; n < tc.batch; n++ {
				for c := 0; c < tc.outC; c++ {
					for p := 0; p < spatial; p++ {
						want[c] += upVals[(n*tc.outC+c)*spatial+p]
					}
				}
			}
			conv2dClose(t, "bias_grad", got, want, 1e-4, 1e-4)
		})
	}
}

func TestCUDAPerfVectorPointwise(t *testing.T) {
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	sizes := []int{1, 3, 4, 7, 15, 16, 17, 1025}
	binaryCases := []struct {
		name string
		fn   func(*Tensor, *Tensor) *Tensor
	}{
		{"add", Add},
		{"sub", Sub},
		{"mul", Mul},
		{"div", Div},
		{"max", Max},
		{"min", Min},
	}
	unaryCases := []struct {
		name string
		fn   func(*Tensor) *Tensor
	}{
		{"exp", Exp}, {"log", Log}, {"abs", Abs}, {"tanh", Tanh},
		{"relu", ReLU}, {"sin", Sin}, {"cos", Cos}, {"sqrt", Sqrt},
		{"sigmoid", Sigmoid}, {"softplus", Softplus}, {"erf", Erf},
		{"log1p", Log1p}, {"expm1", Expm1}, {"silu", SiLU},
	}
	for _, n := range sizes {
		cudaPerfRun(t, fmt.Sprintf("n=%d", n), func(t *testing.T) {
			av, bv := cudaPerfPattern(n, false), cudaPerfPattern(n, true)
			for i := range bv {
				if bv[i] == 0 {
					bv[i] = 0.5
				}
			}
			ca := conv2dTestTensor(t, av, []int{n}, tensor.CPU, false)
			cb := conv2dTestTensor(t, bv, []int{n}, tensor.CPU, false)
			xa := conv2dTestTensor(t, av, []int{n}, tensor.CUDA, false)
			xb := conv2dTestTensor(t, bv, []int{n}, tensor.CUDA, false)
			for _, tc := range binaryCases {
				gotT := tc.fn(xa, xb)
				wantT := tc.fn(ca, cb)
				got, want := conv2dHost(t, gotT, false), conv2dHost(t, wantT, false)
				gotT.ReleaseGraph()
				wantT.ReleaseGraph()
				conv2dClose(t, tc.name, got, want, 1e-5, 1e-5)
			}
			mixed := cudaPerfPattern(n, false)
			for i := range mixed {
				if mixed[i] < 0 {
					mixed[i] *= 0.1
				}
			}
			positive := cudaPerfPattern(n, true)
			for _, domain := range []struct {
				v   []float32
				pos bool
			}{{mixed, false}, {positive, true}} {
				cm := conv2dTestTensor(t, domain.v, []int{n}, tensor.CPU, false)
				xm := conv2dTestTensor(t, domain.v, []int{n}, tensor.CUDA, false)
				for _, tc := range unaryCases {
					if domain.pos && (tc.name != "log" && tc.name != "sqrt" && tc.name != "log1p") {
						continue
					}
					if !domain.pos && (tc.name == "log" || tc.name == "sqrt" || tc.name == "log1p") {
						continue
					}
					gotT := tc.fn(xm)
					wantT := tc.fn(cm)
					got, want := conv2dHost(t, gotT, false), conv2dHost(t, wantT, false)
					gotT.ReleaseGraph()
					wantT.ReleaseGraph()
					conv2dClose(t, tc.name, got, want, 1e-4, 1e-4)
				}
			}
		})
	}
}

func TestCUDAPerfVectorKernelsUnaligned(t *testing.T) {
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	n := 19
	avals, bvals := cudaPerfPattern(n, false), cudaPerfPattern(n, true)
	for i := range bvals {
		if bvals[i] == 0 {
			bvals[i] = 0.5
		}
	}
	padded := func(values []float32) []float32 {
		out := make([]float32, len(values)+2)
		copy(out[1:], values)
		return out
	}
	apad, bpad, opad := padded(avals), padded(bvals), make([]float32, n+2)
	abuf, err := cuda.Alloc(len(apad) * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer abuf.Free()
	bbuf, err := cuda.Alloc(len(bpad) * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer bbuf.Free()
	obuf, err := cuda.Alloc(len(opad) * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer obuf.Free()
	if err := abuf.CopyFromHost(floatBytes(apad)); err != nil {
		t.Fatal(err)
	}
	if err := bbuf.CopyFromHost(floatBytes(bpad)); err != nil {
		t.Fatal(err)
	}
	for _, op := range []int32{0, 1, 2, 3, 4, 5} {
		ap, bp_, yp := abuf.Pointer()+4, bbuf.Pointer()+4, obuf.Pointer()+4
		count := int32(n)
		launch("binary_same_f", n, unsafe.Pointer(&ap), unsafe.Pointer(&bp_), unsafe.Pointer(&yp), unsafe.Pointer(&count), unsafe.Pointer(&op))
		if err := obuf.CopyToHost(floatBytes(opad)); err != nil {
			t.Fatal(err)
		}
		for i := range avals {
			x, y := avals[i], bvals[i]
			var want float32
			switch op {
			case 0:
				want = x + y
			case 1:
				want = x - y
			case 2:
				want = x * y
			case 3:
				want = x / y
			case 4:
				want = float32(math.Max(float64(x), float64(y)))
			default:
				want = float32(math.Min(float64(x), float64(y)))
			}
			if opad[1+i] != want {
				t.Fatalf("binary unaligned op=%d [%d]=%g want %g", op, i, opad[1+i], want)
			}
		}
	}
	upad := make([]float32, n+2)
	up := abuf.Pointer() + 4
	yp := obuf.Pointer() + 4
	count := int32(n)
	op := int32(2)
	launch("unary_f", n, unsafe.Pointer(&up), unsafe.Pointer(&yp), unsafe.Pointer(&count), unsafe.Pointer(&op))
	if err := obuf.CopyToHost(floatBytes(upad)); err != nil {
		t.Fatal(err)
	}
	for i, v := range avals {
		if want := float32(math.Abs(float64(v))); upad[1+i] != want {
			t.Fatalf("unary unaligned abs [%d]=%g want %g", i, upad[1+i], want)
		}
	}
}

func TestCUDAPerfAsyncCopies(t *testing.T) {
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	values := cudaPerfPattern(257, false)
	src, err := cuda.Alloc(len(values) * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Free()
	dst, err := cuda.Alloc(len(values) * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Free()
	if err := src.CopyFromHostAsync(floatBytes(values)); err != nil {
		t.Fatal(err)
	}
	if err := dst.CopyFromBuffer(src); err != nil {
		t.Fatal(err)
	}
	if err := cuda.Synchronize(); err != nil {
		t.Fatal(err)
	}
	got := make([]float32, len(values))
	if err := dst.CopyToHost(floatBytes(got)); err != nil {
		t.Fatal(err)
	}
	conv2dClose(t, "async host+d2d", got, values, 0, 0)
	gotAsync := make([]float32, len(values))
	if err := dst.CopyToHostAsync(floatBytes(gotAsync)); err != nil {
		t.Fatal(err)
	}
	if err := cuda.Synchronize(); err != nil {
		t.Fatal(err)
	}
	conv2dClose(t, "async download", gotAsync, values, 0, 0)

	stream, err := cuda.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Destroy()
	previous := cuda.CurrentStream()
	cuda.SetCurrentStream(stream)
	defer cuda.SetCurrentStream(previous)
	in, err := cuda.Alloc(len(values) * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Free()
	out, err := cuda.Alloc(len(values) * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Free()
	copied, err := cuda.Alloc(len(values) * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer copied.Free()
	if err := in.CopyFromHostAsync(floatBytes(values)); err != nil {
		t.Fatal(err)
	}
	unaryPtr := in.Pointer()
	outPtr := out.Pointer()
	n32, kind := int32(len(values)), int32(2)
	launch("unary_f", len(values), unsafe.Pointer(&unaryPtr), unsafe.Pointer(&outPtr), unsafe.Pointer(&n32), unsafe.Pointer(&kind))
	if err := copied.CopyFromBuffer(out); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	want := make([]float32, len(values))
	for i, v := range values {
		want[i] = float32(math.Abs(float64(v)))
	}
	gotOrder := make([]float32, len(values))
	if err := copied.CopyToHost(floatBytes(gotOrder)); err != nil {
		t.Fatal(err)
	}
	conv2dClose(t, "stream ordered d2d", gotOrder, want, 0, 0)

	small, err := cuda.Alloc(4)
	if err != nil {
		t.Fatal(err)
	}
	defer small.Free()
	if err := small.CopyFromBuffer(src); err == nil {
		t.Fatal("oversized CopyFromBuffer succeeded")
	}
}
