package autograd

import (
	"math"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

func MaxPool1d(x *Tensor, kernel, stride, padding int) *Tensor {
	if !inferenceDevice(x.Device) {
		dispatchBackend("max_pool1d", x.Device)
	}
	if len(x.Shape) != 3 {
		panic("autograd: MaxPool1d requires rank-three input")
	}
	if stride == 0 {
		stride = kernel
	}
	if kernel < 1 || stride < 1 || padding < 0 {
		panic("autograd: invalid MaxPool1d parameters")
	}
	u := Unsqueeze(x, 2)
	ok := false
	defer func() {
		if !ok {
			u.Close()
		}
	}()
	y := MaxPool2d(u, MaxPool2dOptions{
		KernelSize: [2]int{1, kernel},
		Stride:     [2]int{1, stride},
		Padding:    [2]int{0, padding},
	})
	out := SqueezeAxis(y, 2)
	ok = true
	return out
}

func AvgPool1d(x *Tensor, kernel, stride, padding int) *Tensor {
	if !inferenceDevice(x.Device) {
		dispatchBackend("avg_pool1d", x.Device)
	}
	if len(x.Shape) != 3 {
		panic("autograd: AvgPool1d requires rank-three input")
	}
	if stride == 0 {
		stride = kernel
	}
	if kernel < 1 || stride < 1 || padding < 0 {
		panic("autograd: invalid AvgPool1d parameters")
	}
	u := Unsqueeze(x, 2)
	ok := false
	defer func() {
		if !ok {
			u.Close()
		}
	}()
	y := AvgPool2d(u, AvgPool2dOptions{
		KernelSize: [2]int{1, kernel},
		Stride:     [2]int{1, stride},
		Padding:    [2]int{0, padding},
	})
	out := SqueezeAxis(y, 2)
	ok = true
	return out
}

func AdaptiveAvgPool1d(x *Tensor, outLen int) *Tensor {
	if !inferenceDevice(x.Device) {
		dispatchBackend("adaptive_avg_pool1d", x.Device)
	}
	if len(x.Shape) != 3 {
		panic("autograd: AdaptiveAvgPool1d requires rank-three input")
	}
	if outLen < 1 {
		panic("autograd: AdaptiveAvgPool1d output length must be positive")
	}
	u := Unsqueeze(x, 2)
	ok := false
	defer func() {
		if !ok {
			u.Close()
		}
	}()
	y := AdaptiveAvgPool2d(u, [2]int{1, outLen})
	out := SqueezeAxis(y, 2)
	ok = true
	return out
}

func adaptiveBin(index, input, output int) (int, int) {
	start := int(int64(index) * int64(input) / int64(output))
	end := int((int64(index+1)*int64(input) + int64(output) - 1) / int64(output))
	return start, end
}

func gpuAdaptiveMaxPool2d(x *Tensor, outH, outW int, shape []int) *Tensor {
	batch, channels, h, w := x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3]
	planes := batch * channels
	n := planes * outH * outW
	out := mustAlloc(n)
	_, recording := graphRecording([]*Tensor{x})
	var indices *cuda.Buffer
	var ip uintptr
	if recording {
		indices = mustAlloc(n)
		ip = ptr(indices)
	}
	xp, yp := ptr(x.buf), ptr(out)
	planes32, h32, w32, oh32, ow32 := int32(planes), int32(h), int32(w), int32(outH), int32(outW)
	extraLaunch("amp2d_f", n, unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&ip),
		unsafe.Pointer(&planes32), unsafe.Pointer(&h32), unsafe.Pointer(&w32), unsafe.Pointer(&oh32), unsafe.Pointer(&ow32))
	r := resultGPU(out, shape, []*Tensor{x}, func(g *cuda.Buffer) {
		dx := x.ensureGradGPU()
		if dx == nil {
			return
		}
		gp, dp, count := ptr(g), ptr(dx), int32(n)
		extraLaunch("amp2d_b", n, unsafe.Pointer(&gp), unsafe.Pointer(&ip), unsafe.Pointer(&dp), unsafe.Pointer(&count))
	})
	if indices != nil {
		r.aux = []*cuda.Buffer{indices}
	}
	return r
}

func AdaptiveMaxPool2d(x *Tensor, outH, outW int) *Tensor {
	useCUDA := dispatchBackend("adaptive_max_pool2d", x.Device)
	x.assertOpen()
	if len(x.Shape) != 4 {
		panic("autograd: AdaptiveMaxPool2d requires NCHW input")
	}
	if outH < 1 || outW < 1 {
		panic("autograd: AdaptiveMaxPool2d output size must be positive")
	}
	if err := pool2dElements(x.Shape); err != nil {
		panic(err)
	}
	shape := []int{x.Shape[0], x.Shape[1], outH, outW}
	if err := pool2dElements(shape); err != nil {
		panic(err)
	}
	x = x.Contiguous()
	if useCUDA {
		return gpuAdaptiveMaxPool2d(x, outH, outW, shape)
	}
	batch, channels, h, w := x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3]
	planes := batch * channels
	planeSize := h * w
	outSpatial := outH * outW
	indices := make([]int, planes*outSpatial)
	out := cpuAllocUninit(len(indices))
	hStart := make([]int, outH)
	hEnd := make([]int, outH)
	for oy := range hStart {
		hStart[oy], hEnd[oy] = adaptiveBin(oy, h, outH)
	}
	wStart := make([]int, outW)
	wEnd := make([]int, outW)
	for ox := range wStart {
		wStart[ox], wEnd[ox] = adaptiveBin(ox, w, outW)
	}
	xd := x.Data
	parallelForWork(planes*outH, max(1, outW*max(1, planeSize/outSpatial)), func(startRow, endRow int) {
		for row := startRow; row < endRow; row++ {
			plane := row / outH
			oy := row % outH
			basePlane := plane * planeSize
			baseOut := row * outW
			for ox := 0; ox < outW; ox++ {
				value := float32(math.Inf(-1))
				index := -1
				for y := hStart[oy]; y < hEnd[oy]; y++ {
					rowBase := basePlane + y*w
					for xx := wStart[ox]; xx < wEnd[ox]; xx++ {
						p := rowBase + xx
						v := xd[p]
						if index < 0 || v > value || v != v {
							value, index = v, p
						}
					}
				}
				out[baseOut+ox] = value
				indices[baseOut+ox] = index
			}
		}
	})
	return result(out, shape, []*Tensor{x}, func(g []float32) {
		dx := x.ensureGradCPU()
		if dx == nil {
			return
		}
		parallelForWork(planes, outSpatial, func(startPlane, endPlane int) {
			for plane := startPlane; plane < endPlane; plane++ {
				base := plane * outSpatial
				for i := base; i < base+outSpatial; i++ {
					if index := indices[i]; index >= 0 {
						dx[index] += g[i]
					}
				}
			}
		})
	})
}

func PixelShuffle(x *Tensor, upscaleFactor int) *Tensor {
	dispatchBackend("pixel_shuffle", x.Device)
	if len(x.Shape) != 4 {
		panic("autograd: PixelShuffle requires rank-four input")
	}
	r := upscaleFactor
	if r < 1 || r > 1<<31-1 {
		panic("autograd: PixelShuffle upscale factor must be positive")
	}
	channels := x.Shape[1]
	rr := int64(r) * int64(r)
	if channels < 1 || rr > int64(channels) || int64(channels)%rr != 0 {
		panic("autograd: PixelShuffle channels must be divisible by upscaleFactor^2")
	}
	n, h, w := x.Shape[0], x.Shape[2], x.Shape[3]
	outC := int(int64(channels) / rr)
	if int64(h)*int64(r) > 1<<31-1 || int64(w)*int64(r) > 1<<31-1 {
		panic("autograd: oversized PixelShuffle output")
	}
	outShape := []int{n, outC, h * r, w * r}
	if err := validateShape(outShape); err != nil {
		panic(err)
	}
	return Reshape(Permute(Reshape(x, n, outC, r, r, h, w), 0, 1, 4, 2, 5, 3), n, outC, h*r, w*r)
}

func ClipGradValue(params []Parameter, clipValue float32) {
	if clipValue < 0 || math.IsNaN(float64(clipValue)) || math.IsInf(float64(clipValue), 0) {
		panic("autograd: ClipGradValue requires a finite non-negative clip value")
	}
	if err := checkTrainingDevices(params); err != nil {
		panic(err)
	}
	for _, p := range params {
		if p.Value == nil {
			continue
		}
		if p.Value.Device == tensor.CUDA {
			if p.Value.gradBuf == nil {
				continue
			}
			n := p.Value.Numel()
			if p.Value.gradBuf.Size() != n*4 {
				panic("autograd: ClipGradValue gradient shape mismatch")
			}
			gp, count := ptr(p.Value.gradBuf), int32(n)
			extraLaunch("clip_grad_value", n, unsafe.Pointer(&gp), unsafe.Pointer(&count), unsafe.Pointer(&clipValue))
			continue
		}
		if p.Value.Device != tensor.CPU {
			panic("autograd: ClipGradValue unsupported on non-CPU device")
		}
		grad := p.Value.Grad
		if len(grad) == 0 {
			continue
		}
		parallelFor(len(grad), func(start, end int) {
			for i := start; i < end; i++ {
				v := grad[i]
				if v > clipValue {
					grad[i] = clipValue
				} else if v < -clipValue {
					grad[i] = -clipValue
				}
			}
		})
	}
}
