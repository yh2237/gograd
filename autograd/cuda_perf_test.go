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
	views, ok := b.(gpu.ViewBackend)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.ViewBackend")
	}
	viewBinary, ok := b.(gpu.ViewBinaryBackend)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.ViewBinaryBackend")
	}
	viewExtra, ok := b.(gpu.ViewBinaryOpBackend)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.ViewBinaryOpBackend")
	}
	matrices, ok := b.(gpu.ViewMatMuler)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.ViewMatMuler")
	}
	reducer, ok := b.(gpu.ReduceBackend)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.ReduceBackend")
	}
	vision, ok := b.(gpu.VisionBackend)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.VisionBackend")
	}
	batchNorm, ok := b.(gpu.BatchNormBackend)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.BatchNormBackend")
	}
	synchronizer, ok := b.(gpu.Synchronizer)
	if !ok {
		t.Fatal("cuda inference backend lacks gpu.Synchronizer")
	}
	_ = views
	_ = viewBinary
	_ = viewExtra
	_ = matrices
	_ = reducer
	_ = vision
	_ = batchNorm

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

	cudaPerfRun(t, "Synchronize", func(t *testing.T) {
		if err := synchronizer.Synchronize(); err != nil {
			t.Fatal(err)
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

func cudaPerfCloseNaN(t *testing.T, name string, got, want []float32, atol, rtol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s length %d != %d", name, len(got), len(want))
	}
	for i := range want {
		if math.IsNaN(float64(want[i])) {
			if !math.IsNaN(float64(got[i])) {
				t.Fatalf("%s[%d]=%g want NaN", name, i, got[i])
			}
			continue
		}
		diff := math.Abs(float64(got[i]) - float64(want[i]))
		if math.IsNaN(diff) || diff > atol+rtol*math.Abs(float64(want[i])) {
			t.Fatalf("%s[%d]=%.9g want %.9g (diff %.9g)", name, i, got[i], want[i], diff)
		}
	}
}

func cudaPerfMatMulViewRef(aVals []float32, a gpu.View, bVals []float32, b gpu.View) ([]float32, []int) {
	shape, err := gpu.MatMulShape(a.Shape, b.Shape)
	if err != nil {
		panic(err)
	}
	n, _ := gpu.Elements(shape...)
	out := make([]float32, n)
	if n == 0 {
		return out, shape
	}
	m, cols := shape[len(shape)-2], shape[len(shape)-1]
	k := a.Shape[len(a.Shape)-1]
	batch := shape[:len(shape)-2]
	batches, _ := gpu.Elements(batch...)
	offsetOf := func(v gpu.View, z int) int {
		offset := v.Offset
		rest := z
		srcRank := len(v.Shape) - 2
		for i := len(batch) - 1; i >= 0; i-- {
			coord := rest % batch[i]
			rest /= batch[i]
			if j := i - len(batch) + srcRank; j >= 0 && v.Shape[j] != 1 {
				offset += coord * v.Strides[j]
			}
		}
		return offset
	}
	ar, ac := a.Strides[len(a.Strides)-2], a.Strides[len(a.Strides)-1]
	br, bc := b.Strides[len(b.Strides)-2], b.Strides[len(b.Strides)-1]
	for z := 0; z < batches; z++ {
		ao, bo := offsetOf(a, z), offsetOf(b, z)
		for i := 0; i < m; i++ {
			for j := 0; j < cols; j++ {
				var sum float64
				for d := 0; d < k; d++ {
					sum += float64(aVals[ao+i*ar+d*ac]) * float64(bVals[bo+d*br+j*bc])
				}
				out[(z*m+i)*cols+j] = float32(sum)
			}
		}
	}
	return out, shape
}

func TestCUDAPerfInferenceViews(t *testing.T) {
	if !cuda.Available() || !gpu.Available("cuda") {
		t.Skip("CUDA unavailable")
	}
	t.Run("GatherScatter", func(t *testing.T) {
		b := cudaPerfBackend(t)
		views, ok := b.(gpu.ViewBackend)
		if !ok {
			t.Fatal("missing gpu.ViewBackend")
		}
		base := cudaPerfPattern(24, false)
		src := cudaPerfUpload(t, b, base)
		gatherCases := []struct {
			name    string
			shape   []int
			strides []int
			offset  int
		}{
			{"contiguous", []int{2, 3, 4}, []int{12, 4, 1}, 0},
			{"transposed_slice", []int{2, 3}, []int{12, 4}, 2},
			{"expanded", []int{2, 3}, []int{0, 1}, 2},
			{"rank6_broadcast", []int{1, 2, 1, 2, 1, 3}, []int{0, 12, 0, 4, 0, 1}, 0},
			{"scalar", nil, nil, 7},
			{"empty", []int{0, 3}, []int{3, 1}, 0},
		}
		for _, tc := range gatherCases {
			n, err := gpu.Elements(tc.shape...)
			if err != nil {
				t.Fatal(err)
			}
			out := cudaPerfAlloc(t, b, n)
			view := gpu.View{Buffer: src, Shape: tc.shape, Strides: tc.strides, Offset: tc.offset}
			if err := views.Gather(out, view); err != nil {
				t.Fatalf("%s: %v", tc.name, err)
			}
			got := cudaPerfDownload(t, b, out)
			want := make([]float32, n)
			for i := range want {
				want[i] = base[storageIndex(i, tc.shape, tc.strides, tc.offset)]
			}
			conv2dClose(t, tc.name, got, want, 0, 0)
		}
		out24 := cudaPerfAlloc(t, b, 24)
		if err := views.Gather(src, gpu.View{Buffer: src, Shape: []int{24}, Strides: []int{1}}); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("aliased gather error = %v", err)
		}
		if err := views.Gather(out24, gpu.View{Buffer: src, Shape: []int{2}, Strides: []int{12}, Offset: 23}); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("out-of-range gather error = %v", err)
		}

		dstBase := cudaPerfPattern(24, true)
		dst := cudaPerfUpload(t, b, dstBase)
		shape, stride, offset := []int{2, 3}, []int{8, 2}, 1
		updates := []float32{101, 102, 103, 104, 105, 106}
		updatesBuf := cudaPerfUpload(t, b, updates)
		if err := views.Scatter(gpu.View{Buffer: dst, Shape: shape, Strides: stride, Offset: offset}, updatesBuf); err != nil {
			t.Fatal(err)
		}
		want := append([]float32(nil), dstBase...)
		for i, v := range updates {
			want[storageIndex(i, shape, stride, offset)] = v
		}
		conv2dClose(t, "scatter replace", cudaPerfDownload(t, b, dst), want, 0, 0)
		scalarSrc := cudaPerfUpload(t, b, []float32{77})
		if err := views.Scatter(gpu.View{Buffer: dst, Shape: nil, Strides: nil, Offset: 0}, scalarSrc); err != nil {
			t.Fatal(err)
		}
		want[0] = 77
		conv2dClose(t, "scatter scalar", cudaPerfDownload(t, b, dst), want, 0, 0)
		if err := views.Scatter(gpu.View{Buffer: dst, Shape: []int{2, 3}, Strides: []int{0, 1}, Offset: 0}, updatesBuf); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("overlapping scatter error = %v", err)
		}
		if err := views.Scatter(gpu.View{Buffer: dst, Shape: []int{24}, Strides: []int{1}}, dst); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("aliased scatter error = %v", err)
		}
	})

	t.Run("BinaryViews", func(t *testing.T) {
		b := cudaPerfBackend(t)
		viewBinary, ok := b.(gpu.ViewBinaryBackend)
		if !ok {
			t.Fatal("missing gpu.ViewBinaryBackend")
		}
		viewExtra, ok := b.(gpu.ViewBinaryOpBackend)
		if !ok {
			t.Fatal("missing gpu.ViewBinaryOpBackend")
		}
		aVals := cudaPerfPattern(24, false)
		bVals := []float32{0.5, -1.25, 2.5, 0.75, 1.5}
		aBuf := cudaPerfUpload(t, b, aVals)
		bBuf := cudaPerfUpload(t, b, bVals)
		aView := gpu.View{Buffer: aBuf, Shape: []int{2, 1, 4}, Strides: []int{12, 4, 1}, Offset: 2}
		bView, err := (gpu.View{Buffer: bBuf, Shape: []int{1, 1, 4}, Strides: []int{0, 0, 1}, Offset: 1}).BroadcastTo([]int{2, 1, 4})
		if err != nil {
			t.Fatal(err)
		}
		n := 8
		out := cudaPerfAlloc(t, b, n)
		read := func(i int) (float32, float32) {
			return aVals[storageIndex(i, aView.Shape, aView.Strides, aView.Offset)],
				bVals[storageIndex(i, bView.Shape, bView.Strides, bView.Offset)]
		}
		wantAdd, wantMul := make([]float32, n), make([]float32, n)
		for i := 0; i < n; i++ {
			x, y := read(i)
			wantAdd[i], wantMul[i] = x+y, x*y
		}
		if err := viewBinary.AddViews(out, aView, bView); err != nil {
			t.Fatal(err)
		}
		conv2dClose(t, "add_views", cudaPerfDownload(t, b, out), wantAdd, 1e-5, 1e-5)
		if err := viewBinary.MulViews(out, aView, bView); err != nil {
			t.Fatal(err)
		}
		conv2dClose(t, "mul_views", cudaPerfDownload(t, b, out), wantMul, 1e-5, 1e-5)
		for _, tc := range []struct {
			name string
			op   gpu.BinaryOp
			fn   func(float32, float32) float32
		}{
			{"sub", gpu.BinarySub, func(x, y float32) float32 { return x - y }},
			{"div", gpu.BinaryDiv, func(x, y float32) float32 { return x / y }},
			{"max", gpu.BinaryMax, func(x, y float32) float32 { return float32(math.Max(float64(x), float64(y))) }},
			{"min", gpu.BinaryMin, func(x, y float32) float32 { return float32(math.Min(float64(x), float64(y))) }},
		} {
			want := make([]float32, n)
			for i := 0; i < n; i++ {
				x, y := read(i)
				want[i] = tc.fn(x, y)
			}
			if err := viewExtra.BinaryOpViews(tc.op, out, aView, bView); err != nil {
				t.Fatalf("%s: %v", tc.name, err)
			}
			conv2dClose(t, tc.name, cudaPerfDownload(t, b, out), want, 1e-5, 1e-5)
		}
		if err := viewExtra.BinaryOpViews(gpu.BinaryOp(99), out, aView, bView); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("invalid view binary op error = %v", err)
		}
		shortView, err := (gpu.View{Buffer: bBuf, Shape: []int{3}, Strides: []int{1}, Offset: 1}).BroadcastTo([]int{2, 1, 3})
		if err != nil {
			t.Fatal(err)
		}
		if err := viewBinary.AddViews(out, aView, shortView); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("mismatched view shapes error = %v", err)
		}
		alias := cudaPerfUpload(t, b, make([]float32, n))
		aliasView := gpu.View{Buffer: alias, Shape: []int{n}, Strides: []int{1}}
		if err := viewBinary.AddViews(alias, aliasView, aliasView); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("aliased view binary error = %v", err)
		}
		empty := cudaPerfAlloc(t, b, 0)
		emptyView := gpu.View{Buffer: bBuf, Shape: []int{0, 3}, Strides: []int{3, 1}, Offset: 0}
		if err := viewBinary.AddViews(empty, emptyView, emptyView); err != nil {
			t.Fatalf("empty view binary: %v", err)
		}
	})
}

func TestCUDAPerfInferenceMatMulViews(t *testing.T) {
	if !cuda.Available() || !gpu.Available("cuda") {
		t.Skip("CUDA unavailable")
	}
	cases := []struct {
		name             string
		aVals, bVals     []float32
		aShape, aStrides []int
		aOffset          int
		bShape, bStrides []int
		bOffset          int
	}{
		{
			"contiguous", cudaPerfPattern(6, false), cudaPerfPattern(12, false),
			[]int{2, 3}, []int{3, 1}, 0,
			[]int{3, 4}, []int{4, 1}, 0,
		},
		{
			"transposed_a", cudaPerfPattern(6, false), cudaPerfPattern(12, false),
			[]int{2, 3}, []int{1, 2}, 0,
			[]int{3, 4}, []int{4, 1}, 0,
		},
		{
			"strided_materialize", cudaPerfPattern(24, false), cudaPerfPattern(12, false),
			[]int{2, 4}, []int{12, 2}, 0,
			[]int{4, 3}, []int{3, 1}, 0,
		},
		{
			"batched_broadcast_transposed_b",
			cudaPerfPattern(30, false), cudaPerfPattern(140, false),
			[]int{2, 1, 3, 5}, []int{15, 15, 5, 1}, 0,
			[]int{1, 4, 5, 7}, []int{140, 35, 1, 5}, 0,
		},
		{
			"rank6_broadcast",
			cudaPerfPattern(48, false), cudaPerfPattern(80, false),
			[]int{2, 1, 2, 1, 3, 4}, []int{24, 0, 12, 0, 4, 1}, 0,
			[]int{1, 2, 1, 2, 4, 5}, []int{80, 40, 40, 20, 5, 1}, 0,
		},
		{
			"both_transposed",
			cudaPerfPattern(6, false), cudaPerfPattern(12, false),
			[]int{2, 3}, []int{1, 2}, 0,
			[]int{3, 4}, []int{1, 3}, 0,
		},
		{
			"offset_matrices",
			append([]float32{99, 98}, cudaPerfPattern(6, false)...),
			append([]float32{97}, cudaPerfPattern(12, false)...),
			[]int{2, 3}, []int{3, 1}, 2,
			[]int{3, 4}, []int{4, 1}, 1,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			b := cudaPerfBackend(t)
			matrices, ok := b.(gpu.ViewMatMuler)
			if !ok {
				t.Fatal("missing gpu.ViewMatMuler")
			}
			aBuf := cudaPerfUpload(t, b, tc.aVals)
			bBuf := cudaPerfUpload(t, b, tc.bVals)
			av := gpu.View{Buffer: aBuf, Shape: tc.aShape, Strides: tc.aStrides, Offset: tc.aOffset}
			bv := gpu.View{Buffer: bBuf, Shape: tc.bShape, Strides: tc.bStrides, Offset: tc.bOffset}
			want, shape := cudaPerfMatMulViewRef(tc.aVals, av, tc.bVals, bv)
			out := cudaPerfAlloc(t, b, len(want))
			if err := matrices.MatMulViews(out, av, bv); err != nil {
				t.Fatal(err)
			}
			conv2dClose(t, tc.name, cudaPerfDownload(t, b, out), want, 1e-4, 1e-4)
			if _, err := gpu.MatMulShape(av.Shape, bv.Shape); err != nil || len(shape) == 0 {
				t.Fatal("invalid reference shape")
			}
		})
	}
	t.Run("k_zero", func(t *testing.T) {
		b := cudaPerfBackend(t)
		matrices := b.(gpu.ViewMatMuler)
		aBuf := cudaPerfUpload(t, b, nil)
		bBuf := cudaPerfUpload(t, b, nil)
		av := gpu.View{Buffer: aBuf, Shape: []int{2, 0}, Strides: []int{0, 1}}
		bv := gpu.View{Buffer: bBuf, Shape: []int{0, 3}, Strides: []int{3, 1}}
		out := cudaPerfAlloc(t, b, 6)
		if err := matrices.MatMulViews(out, av, bv); err != nil {
			t.Fatal(err)
		}
		conv2dClose(t, "k_zero", cudaPerfDownload(t, b, out), make([]float32, 6), 0, 0)
	})
	t.Run("errors", func(t *testing.T) {
		b := cudaPerfBackend(t)
		matrices := b.(gpu.ViewMatMuler)
		squareBuf := cudaPerfUpload(t, b, cudaPerfPattern(4, false))
		square := gpu.View{Buffer: squareBuf, Shape: []int{2, 2}, Strides: []int{2, 1}}
		if err := matrices.MatMulViews(squareBuf, square, square); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("aliased matmul view error = %v", err)
		}
		aBuf := cudaPerfUpload(t, b, cudaPerfPattern(6, false))
		bBuf := cudaPerfUpload(t, b, cudaPerfPattern(20, false))
		out := cudaPerfAlloc(t, b, 8)
		if err := matrices.MatMulViews(out, gpu.View{Buffer: aBuf, Shape: []int{2, 3}, Strides: []int{3, 1}},
			gpu.View{Buffer: bBuf, Shape: []int{4, 5}, Strides: []int{5, 1}}); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("incompatible matmul view error = %v", err)
		}
		if err := matrices.MatMulViews(out, gpu.View{Buffer: aBuf, Shape: []int{2, 3}, Strides: []int{3, 1}, Offset: 5},
			gpu.View{Buffer: bBuf, Shape: []int{3, 4}, Strides: []int{4, 1}}); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("invalid matmul view error = %v", err)
		}
	})
}

func cudaPerfReduceRef(t *testing.T, values []float32, shape, axes []int, mean bool) ([]float32, []int) {
	t.Helper()
	inN := 1
	for _, d := range shape {
		inN *= d
	}
	selected := make([]bool, len(shape))
	for _, ax := range axes {
		if ax < 0 {
			ax += len(shape)
		}
		if ax < 0 || ax >= len(shape) || selected[ax] {
			t.Fatalf("invalid test axis %d", ax)
		}
		selected[ax] = true
	}
	kept := make([]int, 0, len(shape))
	for i, d := range shape {
		if !selected[i] {
			kept = append(kept, d)
		}
	}
	outN := 1
	for _, d := range kept {
		outN *= d
	}
	out := make([]float32, outN)
	if outN == 0 {
		return out, kept
	}
	if inN == 0 {
		if mean {
			for i := range out {
				out[i] = float32(math.NaN())
			}
		}
		return out, kept
	}
	outStride := strides(kept)
	mapStride := make([]int, len(shape))
	next := 0
	for i := range shape {
		if !selected[i] {
			mapStride[i] = outStride[next]
			next++
		}
	}
	sums := make([]float64, outN)
	for flat := 0; flat < inN; flat++ {
		rem, j := flat, 0
		for i := len(shape) - 1; i >= 0; i-- {
			c := rem % shape[i]
			rem /= shape[i]
			j += c * mapStride[i]
		}
		sums[j] += float64(values[flat])
	}
	count := 1
	for i, d := range shape {
		if selected[i] {
			count *= d
		}
	}
	for i := range out {
		v := sums[i]
		if mean {
			v /= float64(count)
		}
		out[i] = float32(v)
	}
	return out, kept
}

func TestCUDAPerfInferenceReduce(t *testing.T) {
	if !cuda.Available() || !gpu.Available("cuda") {
		t.Skip("CUDA unavailable")
	}
	b := cudaPerfBackend(t)
	reducer, ok := b.(gpu.ReduceBackend)
	if !ok {
		t.Fatal("missing gpu.ReduceBackend")
	}
	cases := []struct {
		name  string
		shape []int
		axes  []int
		op    gpu.ReduceOp
	}{
		{"sum_last", []int{2, 3, 4}, []int{-1}, gpu.ReduceSum},
		{"mean_mid", []int{2, 3, 4}, []int{1}, gpu.ReduceMean},
		{"sum_multi", []int{2, 3, 4, 5}, []int{0, 2}, gpu.ReduceSum},
		{"mean_all", []int{2, 3, 4}, []int{0, 1, 2}, gpu.ReduceMean},
		{"sum_rank6_alt", []int{2, 3, 2, 2, 2, 3}, []int{1, 3, 5}, gpu.ReduceSum},
		{"mean_rank6_alt", []int{2, 3, 2, 2, 2, 3}, []int{0, 2, 4}, gpu.ReduceMean},
		{"sum_no_axis", []int{2, 3}, nil, gpu.ReduceSum},
		{"mean_size1_axis", []int{2, 1, 3}, []int{1}, gpu.ReduceMean},
		{"sum_empty_axis", []int{0, 3}, []int{0}, gpu.ReduceSum},
		{"mean_empty_axis", []int{0, 3}, []int{0}, gpu.ReduceMean},
		{"sum_empty_out", []int{0, 3}, []int{1}, gpu.ReduceSum},
		{"sum_scalar", nil, nil, gpu.ReduceSum},
		{"mean_scalar", nil, nil, gpu.ReduceMean},
	}
	for _, tc := range cases {
		cudaPerfRun(t, tc.name, func(t *testing.T) {
			values := cudaPerfPattern(numel(tc.shape), false)
			want, kept := cudaPerfReduceRef(t, values, tc.shape, tc.axes, tc.op == gpu.ReduceMean)
			x := cudaPerfUpload(t, b, values)
			out := cudaPerfAlloc(t, b, len(want))
			if err := reducer.Reduce(tc.op, out, x, tc.shape, tc.axes); err != nil {
				t.Fatal(err)
			}
			got := cudaPerfDownload(t, b, out)
			if len(got) != len(want) || len(kept) > 6 {
				t.Fatalf("shape mismatch got=%d want=%d", len(got), len(want))
			}
			cudaPerfCloseNaN(t, tc.name, got, want, 1e-4, 1e-4)
		})
	}
	cudaPerfRun(t, "mean_large", func(t *testing.T) {
		const n = 4097
		values := cudaPerfPattern(n, false)
		want, _ := cudaPerfReduceRef(t, values, []int{n}, []int{0}, true)
		x := cudaPerfUpload(t, b, values)
		out := cudaPerfAlloc(t, b, 1)
		if err := reducer.Reduce(gpu.ReduceMean, out, x, []int{n}, []int{0}); err != nil {
			t.Fatal(err)
		}
		cudaPerfCloseNaN(t, "mean_large", cudaPerfDownload(t, b, out), want, 1e-4, 1e-4)
	})
	cudaPerfRun(t, "errors", func(t *testing.T) {
		x := cudaPerfUpload(t, b, cudaPerfPattern(12, false))
		out := cudaPerfAlloc(t, b, 4)
		if err := reducer.Reduce(gpu.ReduceOp(99), out, x, []int{2, 6}, []int{0}); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("invalid reduce op error = %v", err)
		}
		if err := reducer.Reduce(gpu.ReduceSum, out, x, []int{2, 6}, []int{1, 1}); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("duplicate reduce axis error = %v", err)
		}
		if err := reducer.Reduce(gpu.ReduceSum, out, x, []int{2, 6}, []int{2}); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("out-of-range reduce axis error = %v", err)
		}
		if err := reducer.Reduce(gpu.ReduceSum, out, x, []int{1, 1, 1, 1, 1, 1, 12}, []int{0}); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("rank7 reduce error = %v", err)
		}
		if err := reducer.Reduce(gpu.ReduceSum, x, x, []int{12}, nil); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("aliased reduce error = %v", err)
		}
		small := cudaPerfAlloc(t, b, 3)
		if err := reducer.Reduce(gpu.ReduceSum, small, x, []int{2, 6}, []int{0}); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("sized reduce error = %v", err)
		}
	})
}

func cudaPerfMaxPoolGPUOptions(t *testing.T, shape []int, o MaxPool2dOptions) (gpu.Pool2dOptions, []int) {
	t.Helper()
	s, err := pool2dShape(shape, o.KernelSize, o.Stride, o.Padding, o.Dilation, o.CeilMode)
	if err != nil {
		t.Fatal(err)
	}
	po := gpu.Pool2dOptions{
		Batch: s.batch, Channels: s.channels, Height: s.h, Width: s.w,
		KernelH: s.kernel[0], KernelW: s.kernel[1],
		StrideH: s.stride[0], StrideW: s.stride[1],
		PadH: s.padding[0], PadW: s.padding[1],
		EndPadH:   poolEndPad(s.h, s.oh, s.kernel[0], s.stride[0], s.padding[0], s.dilation[0]),
		EndPadW:   poolEndPad(s.w, s.ow, s.kernel[1], s.stride[1], s.padding[1], s.dilation[1]),
		DilationH: s.dilation[0], DilationW: s.dilation[1],
		OutH: s.oh, OutW: s.ow,
	}
	return po, s.outputShape()
}

func cudaPerfAvgPoolGPUOptions(t *testing.T, shape []int, o AvgPool2dOptions) (gpu.Pool2dOptions, []int) {
	t.Helper()
	s, err := pool2dShape(shape, o.KernelSize, o.Stride, o.Padding, [2]int{1, 1}, o.CeilMode)
	if err != nil {
		t.Fatal(err)
	}
	po := gpu.Pool2dOptions{
		Batch: s.batch, Channels: s.channels, Height: s.h, Width: s.w,
		KernelH: s.kernel[0], KernelW: s.kernel[1],
		StrideH: s.stride[0], StrideW: s.stride[1],
		PadH: s.padding[0], PadW: s.padding[1],
		EndPadH:   poolEndPad(s.h, s.oh, s.kernel[0], s.stride[0], s.padding[0], 1),
		EndPadW:   poolEndPad(s.w, s.ow, s.kernel[1], s.stride[1], s.padding[1], 1),
		DilationH: 1, DilationW: 1,
		OutH: s.oh, OutW: s.ow,
		IncludePad: !o.ExcludePad,
	}
	return po, s.outputShape()
}

func TestCUDAPerfInferenceVision(t *testing.T) {
	if !cuda.Available() || !gpu.Available("cuda") {
		t.Skip("CUDA unavailable")
	}
	t.Run("Conv2d", func(t *testing.T) {
		b := cudaPerfBackend(t)
		vis, ok := b.(gpu.VisionBackend)
		if !ok {
			t.Fatal("missing gpu.VisionBackend")
		}
		cases := []struct {
			name                   string
			batch, inC, h, w, outC int
			kh, kw                 int
			sh, sw, ph, pw         int
			dh, dw, groups         int
			withBias               bool
		}{
			{"basic_bias", 2, 3, 7, 8, 5, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},
			{"grouped_dilated", 2, 4, 7, 8, 6, 3, 3, 1, 2, 1, 1, 2, 1, 2, true},
			{"depthwise_no_bias", 2, 4, 5, 6, 4, 3, 2, 2, 1, 1, 0, 1, 1, 4, false},
			{"pointwise", 2, 3, 4, 5, 2, 1, 1, 1, 1, 0, 0, 1, 1, 1, true},
		}
		for _, tc := range cases {
			cudaPerfRun(t, tc.name, func(t *testing.T) {
				xShape := []int{tc.batch, tc.inC, tc.h, tc.w}
				wShape := []int{tc.outC, tc.inC / tc.groups, tc.kh, tc.kw}
				xVals := cudaPerfPattern(numel(xShape), false)
				wVals := cudaPerfPattern(numel(wShape), false)
				bVals := cudaPerfPattern(tc.outC, true)
				opts := Conv2dOptions{
					Stride: [2]int{tc.sh, tc.sw}, Padding: [2]int{tc.ph, tc.pw},
					Dilation: [2]int{tc.dh, tc.dw}, Groups: tc.groups,
				}
				want := cudaPerfCPU(t, xVals, xShape, func(x *Tensor) *Tensor {
					cw := conv2dTestTensor(t, wVals, wShape, tensor.CPU, false)
					var cb *Tensor
					if tc.withBias {
						cb = conv2dTestTensor(t, bVals, []int{tc.outC}, tensor.CPU, false)
					}
					return Conv2d(x, cw, cb, opts)
				})
				s, err := conv2dShape(xShape, wShape, opts)
				if err != nil {
					t.Fatal(err)
				}
				gopts := gpu.Conv2dOptions{
					Batch: s.batch, InChannels: s.ci, Height: s.h, Width: s.width,
					OutChannels: s.co, KernelH: s.kh, KernelW: s.kw,
					StrideH: s.options.Stride[0], StrideW: s.options.Stride[1],
					PadH: s.options.Padding[0], PadW: s.options.Padding[1],
					DilationH: s.options.Dilation[0], DilationW: s.options.Dilation[1], Groups: s.options.Groups,
				}
				x := cudaPerfUpload(t, b, xVals)
				w := cudaPerfUpload(t, b, wVals)
				var bias *gpu.Buffer
				if tc.withBias {
					bias = cudaPerfUpload(t, b, bVals)
				}
				out := cudaPerfAlloc(t, b, numel(s.outputShape()))
				if err := vis.Conv2d(out, x, w, bias, gopts); err != nil {
					t.Fatal(err)
				}
				cudaPerfCloseNaN(t, tc.name, cudaPerfDownload(t, b, out), want, 1e-4, 1e-4)
			})
		}
		cudaPerfRun(t, "errors", func(t *testing.T) {
			x := cudaPerfUpload(t, b, cudaPerfPattern(4, false))
			w := cudaPerfUpload(t, b, cudaPerfPattern(1, false))
			out := cudaPerfAlloc(t, b, 4)
			bad := gpu.Conv2dOptions{Batch: 1, InChannels: 1, Height: 2, Width: 2, OutChannels: 1, KernelH: 1, KernelW: 1, StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, Groups: 2}
			if err := vis.Conv2d(out, x, w, nil, bad); !errors.Is(err, gpu.ErrInvalidArgument) {
				t.Fatalf("invalid conv2d groups error = %v", err)
			}
			good := gpu.Conv2dOptions{Batch: 1, InChannels: 1, Height: 2, Width: 2, OutChannels: 1, KernelH: 1, KernelW: 1, StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, Groups: 1}
			if err := vis.Conv2d(out, out, w, nil, good); !errors.Is(err, gpu.ErrInvalidArgument) {
				t.Fatalf("aliased conv2d error = %v", err)
			}
		})
	})
	t.Run("MaxPool2d", func(t *testing.T) {
		b := cudaPerfBackend(t)
		vis := b.(gpu.VisionBackend)
		xShape := []int{2, 4, 7, 8}
		xVals := cudaPerfPattern(numel(xShape), false)
		cases := []struct {
			name string
			opts MaxPool2dOptions
		}{
			{"ceil_pad", MaxPool2dOptions{KernelSize: [2]int{3, 2}, Stride: [2]int{2, 2}, Padding: [2]int{1, 0}, CeilMode: true}},
			{"dilated", MaxPool2dOptions{KernelSize: [2]int{2, 2}, Stride: [2]int{1, 2}, Dilation: [2]int{2, 2}}},
		}
		for _, tc := range cases {
			want := cudaPerfCPU(t, xVals, xShape, func(x *Tensor) *Tensor { return MaxPool2d(x, tc.opts) })
			po, outShape := cudaPerfMaxPoolGPUOptions(t, xShape, tc.opts)
			x := cudaPerfUpload(t, b, xVals)
			out := cudaPerfAlloc(t, b, numel(outShape))
			if err := vis.MaxPool2d(out, x, po); err != nil {
				t.Fatalf("%s: %v", tc.name, err)
			}
			conv2dClose(t, tc.name, cudaPerfDownload(t, b, out), want, 0, 0)
		}
		cudaPerfRun(t, "errors", func(t *testing.T) {
			x := cudaPerfUpload(t, b, cudaPerfPattern(4, false))
			out := cudaPerfAlloc(t, b, 1)
			bad := gpu.Pool2dOptions{Batch: 1, Channels: 1, Height: 2, Width: 2, KernelH: 0, KernelW: 1, StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, OutH: 1, OutW: 1}
			if err := vis.MaxPool2d(out, x, bad); !errors.Is(err, gpu.ErrInvalidArgument) {
				t.Fatalf("invalid maxpool error = %v", err)
			}
			po, _ := cudaPerfMaxPoolGPUOptions(t, []int{1, 1, 2, 2}, MaxPool2dOptions{KernelSize: [2]int{1, 1}})
			if err := vis.MaxPool2d(x, x, po); !errors.Is(err, gpu.ErrInvalidArgument) {
				t.Fatalf("aliased maxpool error = %v", err)
			}
		})
	})
	t.Run("AvgPool2d", func(t *testing.T) {
		b := cudaPerfBackend(t)
		vis := b.(gpu.VisionBackend)
		xShape := []int{2, 4, 7, 8}
		xVals := cudaPerfPattern(numel(xShape), false)
		cases := []struct {
			name string
			opts AvgPool2dOptions
		}{
			{"include_pad", AvgPool2dOptions{KernelSize: [2]int{3, 3}, Stride: [2]int{2, 2}, Padding: [2]int{1, 1}}},
			{"ceil_exclude_pad", AvgPool2dOptions{KernelSize: [2]int{3, 3}, Stride: [2]int{2, 2}, Padding: [2]int{1, 0}, CeilMode: true, ExcludePad: true}},
		}
		for _, tc := range cases {
			want := cudaPerfCPU(t, xVals, xShape, func(x *Tensor) *Tensor { return AvgPool2d(x, tc.opts) })
			po, outShape := cudaPerfAvgPoolGPUOptions(t, xShape, tc.opts)
			x := cudaPerfUpload(t, b, xVals)
			out := cudaPerfAlloc(t, b, numel(outShape))
			if err := vis.AvgPool2d(out, x, po); err != nil {
				t.Fatalf("%s: %v", tc.name, err)
			}
			conv2dClose(t, tc.name, cudaPerfDownload(t, b, out), want, 1e-5, 1e-5)
		}
		cudaPerfRun(t, "adaptive_avg_pool_divisible", func(t *testing.T) {
			shape := []int{2, 4, 6, 8}
			vals := cudaPerfPattern(numel(shape), false)
			want := cudaPerfCPU(t, vals, shape, func(x *Tensor) *Tensor { return AdaptiveAvgPool2d(x, [2]int{2, 4}) })
			po, outShape := cudaPerfAvgPoolGPUOptions(t, shape, AvgPool2dOptions{KernelSize: [2]int{3, 2}, Stride: [2]int{3, 2}})
			x := cudaPerfUpload(t, b, vals)
			out := cudaPerfAlloc(t, b, numel(outShape))
			if err := vis.AvgPool2d(out, x, po); err != nil {
				t.Fatal(err)
			}
			conv2dClose(t, "adaptive", cudaPerfDownload(t, b, out), want, 1e-5, 1e-5)
		})
		cudaPerfRun(t, "adaptive_avg_pool_global", func(t *testing.T) {
			shape := []int{2, 3, 5, 6}
			vals := cudaPerfPattern(numel(shape), false)
			want := cudaPerfCPU(t, vals, shape, func(x *Tensor) *Tensor { return AdaptiveAvgPool2d(x, [2]int{1, 1}) })
			po, outShape := cudaPerfAvgPoolGPUOptions(t, shape, AvgPool2dOptions{KernelSize: [2]int{5, 6}, Stride: [2]int{5, 6}})
			x := cudaPerfUpload(t, b, vals)
			out := cudaPerfAlloc(t, b, numel(outShape))
			if err := vis.AvgPool2d(out, x, po); err != nil {
				t.Fatal(err)
			}
			conv2dClose(t, "adaptive_global", cudaPerfDownload(t, b, out), want, 1e-5, 1e-5)
		})
		cudaPerfRun(t, "errors", func(t *testing.T) {
			x := cudaPerfUpload(t, b, cudaPerfPattern(24, false))
			out := cudaPerfAlloc(t, b, 8)
			po, _ := cudaPerfMaxPoolGPUOptions(t, []int{1, 1, 5, 5}, MaxPool2dOptions{KernelSize: [2]int{2, 2}, Stride: [2]int{1, 1}, Dilation: [2]int{2, 2}})
			if err := vis.AvgPool2d(out, x, po); !errors.Is(err, gpu.ErrUnsupported) {
				t.Fatalf("dilated avgpool error = %v", err)
			}
			ceilPad := gpu.Pool2dOptions{Batch: 1, Channels: 1, Height: 7, Width: 7, KernelH: 3, KernelW: 3, StrideH: 2, StrideW: 2, PadH: 1, PadW: 1, EndPadH: 2, EndPadW: 1, DilationH: 1, DilationW: 1, OutH: 4, OutW: 4, IncludePad: true}
			if err := vis.AvgPool2d(out, x, ceilPad); !errors.Is(err, gpu.ErrUnsupported) {
				t.Fatalf("ceil pad avgpool error = %v", err)
			}
		})
	})
}

func TestCUDAPerfInferenceBatchNorm(t *testing.T) {
	if !cuda.Available() || !gpu.Available("cuda") {
		t.Skip("CUDA unavailable")
	}
	b := cudaPerfBackend(t)
	bn, ok := b.(gpu.BatchNormBackend)
	if !ok {
		t.Fatal("missing gpu.BatchNormBackend")
	}
	mean4 := []float32{0.2, -0.5, 0.1, 0.7}
	var4 := []float32{0.8, 1.5, 0.4, 2.2}
	weight4 := []float32{1.2, 0.7, -0.9, 1.5}
	bias4 := []float32{0.1, -0.3, 0.4, -0.2}
	cases := []struct {
		name         string
		shape        []int
		channelsLast bool
		hasW, hasB   bool
		mean, var_   []float32
		weight, bias []float32
	}{
		{"nchw_affine", []int{2, 4, 3, 5}, false, true, true, mean4, var4, weight4, bias4},
		{"nchw_no_affine", []int{2, 4, 3, 5}, false, false, false, mean4, var4, nil, nil},
		{"channels_last_weight", []int{2, 5, 3, 4}, true, true, false, mean4, var4, weight4, nil},
		{"channels_last_bias", []int{2, 5, 3, 4}, true, false, true, mean4, var4, nil, bias4},
		{"rank2", []int{6, 4}, false, false, true, mean4, var4, nil, bias4},
		{"rank6", []int{2, 4, 2, 2, 1, 2}, false, true, true, mean4, var4, weight4, bias4},
	}
	for _, tc := range cases {
		cudaPerfRun(t, tc.name, func(t *testing.T) {
			vals := cudaPerfPattern(numel(tc.shape), false)
			const eps float32 = 1e-5
			want := cudaPerfCPU(t, vals, tc.shape, func(x *Tensor) *Tensor {
				cm := conv2dTestTensor(t, tc.mean, []int{4}, tensor.CPU, false)
				cv := conv2dTestTensor(t, tc.var_, []int{4}, tensor.CPU, false)
				var cw, cb *Tensor
				if tc.hasW {
					cw = conv2dTestTensor(t, tc.weight, []int{4}, tensor.CPU, false)
				}
				if tc.hasB {
					cb = conv2dTestTensor(t, tc.bias, []int{4}, tensor.CPU, false)
				}
				return BatchNorm(x, cw, cb, cm, cv, BatchNormOptions{ChannelsLast: tc.channelsLast, Eps: eps})
			})
			s, err := batchNormShape(tc.shape, tc.channelsLast, false)
			if err != nil {
				t.Fatal(err)
			}
			x := cudaPerfUpload(t, b, vals)
			mean := cudaPerfUpload(t, b, tc.mean)
			variance := cudaPerfUpload(t, b, tc.var_)
			var weight, bias *gpu.Buffer
			if tc.hasW {
				weight = cudaPerfUpload(t, b, tc.weight)
			}
			if tc.hasB {
				bias = cudaPerfUpload(t, b, tc.bias)
			}
			out := cudaPerfAlloc(t, b, numel(tc.shape))
			if err := bn.BatchNormEval(out, x, weight, bias, mean, variance, s.outer, s.channels, s.inner, eps); err != nil {
				t.Fatal(err)
			}
			conv2dClose(t, tc.name, cudaPerfDownload(t, b, out), want, 1e-4, 1e-4)
		})
	}
	cudaPerfRun(t, "errors", func(t *testing.T) {
		x := cudaPerfUpload(t, b, cudaPerfPattern(8, false))
		mean := cudaPerfUpload(t, b, []float32{0, 0})
		variance := cudaPerfUpload(t, b, []float32{1, 1})
		out := cudaPerfAlloc(t, b, 8)
		if err := bn.BatchNormEval(out, x, nil, nil, mean, variance, 2, 2, 2, 0); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("zero eps batchnorm error = %v", err)
		}
		if err := bn.BatchNormEval(out, x, nil, nil, mean, variance, 0, 2, 2, 1e-5); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("zero outer batchnorm error = %v", err)
		}
		if err := bn.BatchNormEval(x, x, nil, nil, mean, variance, 2, 2, 2, 1e-5); !errors.Is(err, gpu.ErrInvalidArgument) {
			t.Fatalf("aliased batchnorm error = %v", err)
		}
	})
}
