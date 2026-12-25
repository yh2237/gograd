package autograd

import (
	"fmt"
	"math"
	"sync"

	"github.com/yh2237/gograd/tensor"
)

func InstanceNorm(x, weight, bias *Tensor, eps float32) *Tensor {
	inference := inferenceDevice(x.Device)
	useCUDA := false
	if !inference {
		useCUDA = dispatchBackend("instance_norm", x.Device)
	}
	if len(x.Shape) < 3 {
		panic("autograd: InstanceNorm requires rank >= 3")
	}
	if eps < 0 || math.IsNaN(float64(eps)) || math.IsInf(float64(eps), 0) {
		panic("autograd: InstanceNorm epsilon must be finite and non-negative")
	}
	if eps == 0 {
		eps = 1e-5
	}
	same(x, weight, bias)
	n, c := x.Shape[0], x.Shape[1]
	if n < 1 || c < 1 {
		panic("autograd: invalid InstanceNorm shape")
	}
	for _, d := range x.Shape[2:] {
		if d < 1 {
			panic("autograd: invalid InstanceNorm shape")
		}
	}
	for _, v := range []*Tensor{weight, bias} {
		if v != nil && (len(v.Shape) != 1 || v.Shape[0] != c) {
			panic("autograd: InstanceNorm channel vector shape")
		}
	}
	x = x.Contiguous()
	if weight != nil {
		weight = weight.Contiguous()
	}
	if bias != nil {
		bias = bias.Contiguous()
	}
	if useCUDA || inference {
		return instanceNormComposed(x, weight, bias, eps)
	}
	return cpuInstanceNorm(x, weight, bias, eps)
}

func cpuInstanceNorm(x, w, b *Tensor, eps float32) *Tensor {
	n, c := x.Shape[0], x.Shape[1]
	nc := n * c
	spatial := x.Numel() / nc
	out := cpuAllocUninit(x.Numel())
	stats := cpuAllocUninit(2 * nc)
	xd := x.Data
	var wd, bd []float32
	if w != nil {
		wd = w.Data
	}
	if b != nil {
		bd = b.Data
	}
	fast := useCPUAVX2 && spatial >= 8
	parallelForWork(nc, spatial, func(start, end int) {
		for item := start; item < end; item++ {
			ch := item % c
			base := item * spatial
			xs := xd[base : base+spatial]
			ys := out[base : base+spatial]
			var sum float64
			j := 0
			if fast {
				sum += float64(sumAVX(&xs[0], spatial))
				j = spatial &^ 7
			}
			for ; j < spatial; j++ {
				sum += float64(xs[j])
			}
			avg := sum / float64(spatial)
			mu := float32(avg)
			var squares float64
			j = 0
			if fast {
				squares += float64(sumSqDiffAVX(&xs[0], spatial, mu))
				j = spatial &^ 7
			}
			for ; j < spatial; j++ {
				d := float64(xs[j]) - avg
				squares += d * d
			}
			inv := float32(1 / math.Sqrt(squares/float64(spatial)+float64(eps)))
			stats[item], stats[nc+item] = mu, inv
			gamma, beta := float32(1), float32(0)
			if w != nil {
				gamma = wd[ch]
			}
			if b != nil {
				beta = bd[ch]
			}
			scale := inv * gamma
			shift := beta - mu*scale
			j = 0
			if fast {
				affineAVX(&ys[0], &xs[0], spatial, scale, shift)
				j = spatial &^ 7
			}
			for ; j < spatial; j++ {
				ys[j] = xs[j]*scale + shift
			}
		}
	})
	parents := []*Tensor{x}
	if w != nil {
		parents = append(parents, w)
	}
	if b != nil {
		parents = append(parents, b)
	}
	saved := &Tensor{Data: stats, storage: cpuStorage(stats, true), Shape: []int{2, nc}, Strides: []int{nc, 1}, Device: tensor.CPU, DType: Float32, ephemeral: true}
	return resultWithSaved(out, x.Shape, parents, []*Tensor{saved}, func(g []float32) {
		dx := x.ensureGradCPU()
		var dw, db []float32
		if w != nil {
			dw = w.ensureGradCPU()
		}
		if b != nil {
			db = b.ensureGradCPU()
		}
		if dx == nil && dw == nil && db == nil {
			return
		}
		var mu sync.Mutex
		parallelForWork(nc, spatial, func(start, end int) {
			var localDW, localDB, scratch []float32
			if dw != nil {
				localDW = cpuAlloc(c)
				defer cpuRelease(localDW)
			}
			if db != nil {
				localDB = cpuAlloc(c)
				defer cpuRelease(localDB)
			}
			if fast {
				scratch = cpuAllocUninit(spatial)
				defer cpuRelease(scratch)
			}
			for item := start; item < end; item++ {
				ch := item % c
				base := item * spatial
				xs := xd[base : base+spatial]
				gs := g[base : base+spatial]
				mean, inv := stats[item], stats[nc+item]
				var sumG, sumNorm float64
				j := 0
				if fast {
					sumG += float64(sumAVX(&gs[0], spatial))
					addScalarAVX(&scratch[0], &xs[0], spatial, -mean)
					scaleAVX(&scratch[0], &scratch[0], spatial, inv)
					sumNorm += float64(dotAVX(&gs[0], &scratch[0], spatial))
					j = spatial &^ 7
				}
				for ; j < spatial; j++ {
					gv := gs[j]
					norm := (xs[j] - mean) * inv
					sumG += float64(gv)
					sumNorm += float64(gv) * float64(norm)
				}
				if localDW != nil {
					localDW[ch] += float32(sumNorm)
				}
				if localDB != nil {
					localDB[ch] += float32(sumG)
				}
				if dx != nil {
					gamma := float32(1)
					if w != nil {
						gamma = wd[ch]
					}
					gammaInv := gamma * inv
					avg := float32(sumG / float64(spatial))
					avgNorm := float32(sumNorm / float64(spatial))
					c1 := avgNorm * inv
					c0 := avg - mean*c1
					ds := dx[base : base+spatial]
					j = 0
					if fast {
						axpyAVX(&ds[0], &gs[0], spatial, gammaInv)
						axpyAVX(&ds[0], &xs[0], spatial, -c1*gammaInv)
						addScalarAVX(&ds[0], &ds[0], spatial, -c0*gammaInv)
						j = spatial &^ 7
					}
					for ; j < spatial; j++ {
						ds[j] += (gs[j] - c0 - xs[j]*c1) * gammaInv
					}
				}
			}
			if localDW != nil || localDB != nil {
				mu.Lock()
				if localDW != nil {
					avxAddAccum(dw, localDW)
				}
				if localDB != nil {
					avxAddAccum(db, localDB)
				}
				mu.Unlock()
			}
		})
	})
}

func instanceNormComposed(x, w, b *Tensor, eps float32) *Tensor {
	n, c := x.Shape[0], x.Shape[1]
	nc := n * c
	spatial := x.Numel() / nc
	var owned []*Tensor
	keep := func(t *Tensor) *Tensor {
		owned = append(owned, t)
		return t
	}
	defer func() {
		if r := recover(); r != nil {
			for i := len(owned) - 1; i >= 0; i-- {
				owned[i].Close()
			}
			panic(r)
		}
	}()
	x2 := keep(Reshape(x, nc, spatial))
	mean := keep(Reshape(Mean(x2, 1), nc, 1))
	centered := keep(Sub(x2, mean))
	variance := keep(Reshape(Mean(Mul(centered, centered), 1), nc, 1))
	std := keep(Sqrt(AddScalar(variance, eps)))
	norm := keep(Div(centered, std))
	y := keep(Reshape(norm, x.Shape...))
	if w != nil || b != nil {
		shape := make([]int, len(x.Shape))
		for i := range shape {
			shape[i] = 1
		}
		shape[1] = c
		if w != nil {
			y = keep(Mul(y, Reshape(w, shape...)))
		}
		if b != nil {
			y = keep(Add(y, Reshape(b, shape...)))
		}
	}
	return y
}

type InstanceNormLayer struct {
	Module       Module
	Weight, Bias *Tensor
	Eps          float32
}

func NewInstanceNormLayer(channels int, affine bool, eps float32, device tensor.Device) (*InstanceNormLayer, error) {
	if channels < 1 {
		return nil, fmt.Errorf("autograd: invalid InstanceNormLayer channel count")
	}
	if eps == 0 {
		eps = 1e-5
	}
	if eps < 0 || math.IsNaN(float64(eps)) || math.IsInf(float64(eps), 0) {
		return nil, fmt.Errorf("autograd: invalid InstanceNormLayer epsilon")
	}
	l := &InstanceNormLayer{Eps: eps}
	if affine {
		w, err := layerParameter([]int{channels}, device, func(int) float32 { return 1 })
		if err != nil {
			return nil, err
		}
		b, err := Zeros([]int{channels}, device, true)
		if err != nil {
			w.Close()
			return nil, err
		}
		l.Weight, l.Bias = w, b
		l.Module.Parameters = []Parameter{{"weight", w}, {"bias", b}}
	}
	return l, nil
}

func (l *InstanceNormLayer) StateModule() *Module    { return &l.Module }
func (l *InstanceNormLayer) Train(training bool)     { l.Module.Train(training) }
func (l *InstanceNormLayer) Parameters() []Parameter { return l.Module.Parameters }
func (l *InstanceNormLayer) Forward(x *Tensor) *Tensor {
	return InstanceNorm(x, l.Weight, l.Bias, l.Eps)
}
func (l *InstanceNormLayer) Close() {
	for _, entries := range [][]Parameter{l.Module.Parameters, l.Module.Buffers} {
		for _, p := range entries {
			p.Value.Close()
		}
	}
}
