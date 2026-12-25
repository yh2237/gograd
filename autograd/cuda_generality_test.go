package autograd

import (
	"fmt"
	"math"
	"testing"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

func cudaGeneralityRequire(t *testing.T) {
	t.Helper()
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(ctx.Close)
}

func TestCUDAGeneralityConvTranspose2d(t *testing.T) {
	cudaGeneralityRequire(t)
	cases := []struct {
		name    string
		xShape  []int
		wShape  []int
		bias    bool
		options ConvTranspose2dOptions
	}{
		{"groups-bias", []int{2, 4, 3, 4}, []int{4, 3, 2, 3}, true, ConvTranspose2dOptions{Groups: 2}},
		{
			"dilated-bias-nil", []int{2, 2, 4, 3}, []int{2, 2, 2, 3}, false,
			ConvTranspose2dOptions{
				Stride: [2]int{2, 3}, Padding: [2]int{1, 1},
				OutputPadding: [2]int{1, 2}, Dilation: [2]int{2, 1},
			},
		},
		{"depthwise-groups", []int{1, 4, 2, 3}, []int{4, 1, 3, 2}, true, ConvTranspose2dOptions{Groups: 4, Padding: [2]int{1, 0}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			spec, err := convTranspose2dShape(tc.xShape, tc.wShape, tc.options)
			if err != nil {
				t.Fatal(err)
			}
			xv := convTranspose2dValues(numel(tc.xShape), .31)
			wv := convTranspose2dValues(numel(tc.wShape), .23)
			var bv []float32
			if tc.bias {
				bv = convTranspose2dValues(spec.outC, .17)
			}
			upv := convTranspose2dValues(numel(spec.outputShape()), .47)
			run := func(device tensor.Device) (out, dx, dw, db []float32) {
				x := conv2dTestTensor(t, append([]float32(nil), xv...), tc.xShape, device, true)
				w := conv2dTestTensor(t, append([]float32(nil), wv...), tc.wShape, device, true)
				var b *Tensor
				if tc.bias {
					b = conv2dTestTensor(t, append([]float32(nil), bv...), []int{spec.outC}, device, true)
				}
				y := ConvTranspose2d(x, w, b, tc.options)
				if device == tensor.CUDA && y.Buffer() == nil {
					t.Fatal("ConvTranspose2d output left CUDA")
				}
				out = conv2dHost(t, y, false)
				up := conv2dTestTensor(t, append([]float32(nil), upv...), spec.outputShape(), device, false)
				loss := weightedSum(y, up)
				if err := loss.Backward(); err != nil {
					t.Fatal(err)
				}
				dx = conv2dHost(t, x, true)
				dw = conv2dHost(t, w, true)
				if b != nil {
					db = conv2dHost(t, b, true)
				}
				loss.ReleaseGraph()
				return
			}
			cpuOut, cpuDX, cpuDW, cpuDB := run(tensor.CPU)
			gpuOut, gpuDX, gpuDW, gpuDB := run(tensor.CUDA)
			conv2dClose(t, "conv_transpose2d output", gpuOut, cpuOut, 1e-4, 1e-4)
			conv2dClose(t, "conv_transpose2d dx", gpuDX, cpuDX, 1e-4, 1e-4)
			conv2dClose(t, "conv_transpose2d dw", gpuDW, cpuDW, 1e-4, 1e-4)
			if tc.bias {
				conv2dClose(t, "conv_transpose2d db", gpuDB, cpuDB, 1e-4, 1e-4)
			}
		})
	}
}

func TestCUDAGeneralityRMSprop(t *testing.T) {
	cudaGeneralityRequire(t)
	initial := []float32{1, -2, .5, .25, -1.5}
	grads := [][]float32{
		{.5, -1.5, 2, .25, -.75},
		{1, .25, -.5, -1.25, .5},
		{-.3, .8, .1, .6, -.9},
	}
	options := []struct {
		name string
		opts RMSpropOptions
	}{
		{"centered-momentum-decay", RMSpropOptions{LR: .01, Alpha: .9, Eps: 1e-8, WeightDecay: .1, Momentum: .9, Centered: true}},
		{"maximize", RMSpropOptions{LR: .01, Alpha: .9, Eps: 1e-8, WeightDecay: .1, Momentum: .9, Centered: true, Maximize: true}},
	}
	for _, tc := range options {
		t.Run(tc.name, func(t *testing.T) {
			pc := conv2dTestTensor(t, append([]float32(nil), initial...), []int{len(initial)}, tensor.CPU, true)
			pg := conv2dTestTensor(t, append([]float32(nil), initial...), []int{len(initial)}, tensor.CUDA, true)
			oc := NewRMSprop([]Parameter{{Name: "w", Value: pc}}, tc.opts)
			defer oc.Close()
			og := NewRMSprop([]Parameter{{Name: "w", Value: pg}}, tc.opts)
			defer og.Close()
			for i, grad := range grads {
				pc.Grad = append([]float32(nil), grad...)
				if err := pg.ensureGradGPU().CopyFromHost(floatBytes(grad)); err != nil {
					t.Fatal(err)
				}
				oc.Step()
				og.Step()
				conv2dClose(t, "RMSprop value", conv2dHost(t, pg, false), conv2dHost(t, pc, false), 1e-5, 1e-5)
				cs, err := oc.State()
				if err != nil {
					t.Fatal(err)
				}
				gs, err := og.State()
				if err != nil {
					t.Fatal(err)
				}
				if cs.StepCount != gs.StepCount || cs.Centered != gs.Centered {
					t.Fatalf("RMSprop step %d state metadata differs", i)
				}
				conv2dClose(t, "RMSprop square_avg", gs.SquareAvg[0], cs.SquareAvg[0], 1e-5, 1e-5)
				conv2dClose(t, "RMSprop grad_avg", gs.GradAvg[0], cs.GradAvg[0], 1e-5, 1e-5)
				conv2dClose(t, "RMSprop momentum", gs.MomentumBuf[0], cs.MomentumBuf[0], 1e-5, 1e-5)
			}
			state, err := og.State()
			if err != nil {
				t.Fatal(err)
			}
			restoredParam := conv2dTestTensor(t, append([]float32(nil), initial...), []int{len(initial)}, tensor.CUDA, true)
			restored := NewRMSprop([]Parameter{{Name: "w", Value: restoredParam}}, RMSpropOptions{LR: .5, Alpha: .5})
			defer restored.Close()
			if err := restored.LoadState(state); err != nil {
				t.Fatal(err)
			}
			got, err := restored.State()
			if err != nil {
				t.Fatal(err)
			}
			if got.StepCount != state.StepCount || got.LR != state.LR || got.Alpha != state.Alpha ||
				got.Eps != state.Eps || got.WeightDecay != state.WeightDecay || got.Momentum != state.Momentum ||
				got.Centered != state.Centered || got.Maximize != state.Maximize {
				t.Fatalf("RMSprop restored config differs: %+v vs %+v", got, state)
			}
			conv2dClose(t, "RMSprop restored square_avg", got.SquareAvg[0], state.SquareAvg[0], 0, 0)
			conv2dClose(t, "RMSprop restored grad_avg", got.GradAvg[0], state.GradAvg[0], 0, 0)
			conv2dClose(t, "RMSprop restored momentum", got.MomentumBuf[0], state.MomentumBuf[0], 0, 0)
			og.ZeroGrad()
			grad, err := pg.GradToHost()
			if err != nil || len(grad) != len(initial) {
				t.Fatalf("RMSprop ZeroGrad returned unexpected CUDA gradients: %v %v", grad, err)
			}
			for i, v := range grad {
				if v != 0 {
					t.Fatalf("RMSprop ZeroGrad left CUDA gradient %d = %g", i, v)
				}
			}
		})
	}
}

func TestCUDAGeneralityCumSum(t *testing.T) {
	cudaGeneralityRequire(t)
	shapes := [][]int{{2, 3}, {2, 3, 4}, {3, 2, 2, 2}}
	axesByShape := [][]int{{0, 1, -1}, {0, 1, 2, -1}, {0, 2, 3}}
	for si, shape := range shapes {
		for _, axis := range axesByShape[si] {
			t.Run(fmt.Sprintf("shape%d-axis%d", si, axis), func(t *testing.T) {
				data := pool1dRefValues(numel(shape), .39)
				upData := pool1dRefValues(numel(shape), .53)
				run := func(device tensor.Device) (out, grad []float32) {
					x := conv2dTestTensor(t, append([]float32(nil), data...), shape, device, true)
					y := CumSum(x, axis)
					if device == tensor.CUDA && y.Buffer() == nil {
						t.Fatal("CumSum output left CUDA")
					}
					out = conv2dHost(t, y, false)
					up := conv2dTestTensor(t, append([]float32(nil), upData...), shape, device, false)
					loss := weightedSum(y, up)
					if err := loss.Backward(); err != nil {
						t.Fatal(err)
					}
					grad = conv2dHost(t, x, true)
					loss.ReleaseGraph()
					return
				}
				cpuOut, cpuGrad := run(tensor.CPU)
				gpuOut, gpuGrad := run(tensor.CUDA)
				conv2dClose(t, "cumsum output", gpuOut, cpuOut, 1e-6, 1e-6)
				conv2dClose(t, "cumsum grad", gpuGrad, cpuGrad, 1e-5, 1e-5)
			})
		}
	}
}

func TestCUDAGeneralityScatter(t *testing.T) {
	cudaGeneralityRequire(t)
	cases := []struct {
		name       string
		aShape     []int
		axis       int
		indexShape []int
		indices    []int
		srcData    []float32
	}{
		{"axis1-duplicates", []int{2, 3}, 1, []int{2, 2}, []int{2, 0, 1, 1}, []float32{10, 20, 30, 40}},
		{"axis-negative", []int{2, 3}, -1, []int{2, 2}, []int{2, 0, 1, 1}, []float32{10, 20, 30, 40}},
		{"axis0-subset", []int{2, 3}, 0, []int{1, 3}, []int{1, 1, 0}, []float32{10, 20, 30}},
		{"rank3", []int{2, 2, 3}, 1, []int{2, 1, 3}, []int{1, 0, 0, 1, 1, 0}, []float32{1, 2, 3, 4, 5, 6}},
	}
	for _, tc := range cases {
		for _, addIndex := range []bool{false, true} {
			label := "scatter"
			if addIndex {
				label = "scatter_add_index"
			}
			t.Run(tc.name+"/"+label, func(t *testing.T) {
				aData := pool1dRefValues(numel(tc.aShape), .41)
				upData := pool1dRefValues(numel(tc.aShape), .67)
				run := func(device tensor.Device) (out, ga, gs []float32) {
					x := conv2dTestTensor(t, append([]float32(nil), aData...), tc.aShape, device, true)
					src := conv2dTestTensor(t, append([]float32(nil), tc.srcData...), tc.indexShape, device, true)
					var y *Tensor
					if addIndex {
						y = ScatterAddIndex(x, tc.axis, tc.indices, tc.indexShape, src)
					} else {
						y = Scatter(x, tc.axis, tc.indices, tc.indexShape, src)
					}
					if device == tensor.CUDA && y.Buffer() == nil {
						t.Fatal("Scatter output left CUDA")
					}
					out = conv2dHost(t, y, false)
					up := conv2dTestTensor(t, append([]float32(nil), upData...), tc.aShape, device, false)
					loss := weightedSum(y, up)
					if err := loss.Backward(); err != nil {
						t.Fatal(err)
					}
					ga = conv2dHost(t, x, true)
					gs = conv2dHost(t, src, true)
					loss.ReleaseGraph()
					return
				}
				cpuOut, cpuGA, cpuGS := run(tensor.CPU)
				gpuOut, gpuGA, gpuGS := run(tensor.CUDA)
				conv2dClose(t, label+" output", gpuOut, cpuOut, 1e-6, 1e-6)
				conv2dClose(t, label+" grad input", gpuGA, cpuGA, 1e-5, 1e-5)
				conv2dClose(t, label+" grad src", gpuGS, cpuGS, 1e-5, 1e-5)
			})
		}
	}
}

func TestCUDAGeneralityAdaptiveMaxPool2d(t *testing.T) {
	cudaGeneralityRequire(t)
	cases := []struct {
		name       string
		shape      []int
		outH, outW int
		values     []float32
	}{
		{"down", []int{2, 2, 3, 4}, 2, 3, nil},
		{"overlap", []int{1, 2, 5, 4}, 3, 5, nil},
		{"tie", []int{1, 1, 2, 2}, 1, 1, []float32{1, 2, 2, 1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			values := tc.values
			if values == nil {
				values = pool1dRefValues(numel(tc.shape), .37)
			}
			outShape := []int{tc.shape[0], tc.shape[1], tc.outH, tc.outW}
			upData := pool1dRefValues(numel(outShape), .53)
			run := func(device tensor.Device) (out, grad []float32) {
				x := conv2dTestTensor(t, append([]float32(nil), values...), tc.shape, device, true)
				y := AdaptiveMaxPool2d(x, tc.outH, tc.outW)
				if device == tensor.CUDA && y.Buffer() == nil {
					t.Fatal("AdaptiveMaxPool2d output left CUDA")
				}
				out = conv2dHost(t, y, false)
				up := conv2dTestTensor(t, append([]float32(nil), upData...), outShape, device, false)
				loss := weightedSum(y, up)
				if err := loss.Backward(); err != nil {
					t.Fatal(err)
				}
				grad = conv2dHost(t, x, true)
				loss.ReleaseGraph()
				return
			}
			cpuOut, cpuGrad := run(tensor.CPU)
			gpuOut, gpuGrad := run(tensor.CUDA)
			conv2dClose(t, "adaptive max output", gpuOut, cpuOut, 1e-6, 1e-6)
			conv2dClose(t, "adaptive max grad", gpuGrad, cpuGrad, 1e-5, 1e-5)
		})
	}
}

func TestCUDAGeneralityClipGradValue(t *testing.T) {
	cudaGeneralityRequire(t)
	n := 1027
	values := make([]float32, n)
	grads := make([]float32, n)
	for i := range values {
		values[i] = float32(i%7) * .1
		grads[i] = float32(math.Sin(float64(i)*.73)) * 5
	}
	cpu := conv2dTestTensor(t, append([]float32(nil), values...), []int{n}, tensor.CPU, true)
	gpu := conv2dTestTensor(t, append([]float32(nil), values...), []int{n}, tensor.CUDA, true)
	cpu.Grad = append([]float32(nil), grads...)
	if err := gpu.ensureGradGPU().CopyFromHost(floatBytes(grads)); err != nil {
		t.Fatal(err)
	}
	noGrad := conv2dTestTensor(t, append([]float32(nil), values...), []int{n}, tensor.CUDA, true)
	params := []Parameter{
		{Name: "cpu", Value: cpu},
		{Name: "gpu", Value: gpu},
		{Name: "no-grad", Value: noGrad},
		{Name: "nil", Value: nil},
	}
	ClipGradValue(params, 1.25)
	conv2dClose(t, "clip grad value", conv2dHost(t, gpu, true), conv2dHost(t, cpu, true), 0, 0)
	if noGrad.gradBuf != nil || noGrad.Grad != nil {
		t.Fatal("ClipGradValue initialized a missing CUDA gradient")
	}
	ClipGradValue(params, 0)
	conv2dClose(t, "zero clip grad value", conv2dHost(t, gpu, true), conv2dHost(t, cpu, true), 0, 0)
	if got := conv2dHost(t, gpu, true); len(got) != n || got[0] != 0 || got[n-1] != 0 {
		t.Fatalf("zero clip left nonzero gradients: %v/%v", got[0], got[n-1])
	}
	ClipGradValue([]Parameter{{Name: "nil", Value: nil}}, 1)
}
