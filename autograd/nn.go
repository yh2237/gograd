package autograd

import (
	"fmt"
	"math"
	"sync"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/gpu"
	"github.com/yh2237/gograd/kernels"
	"github.com/yh2237/gograd/tensor"
)

// GradientNormToHost is a diagnostic readback of the last CUDA gradient norm on
// the calling OS thread.
func GradientNormToHost() float32 {
	state := currentClipState()
	if state == nil || state.norm == nil {
		return 0
	}
	v := []float32{0}
	if e := state.norm.CopyToHost(floatBytes(v)); e != nil {
		panic(e)
	}
	return v[0]
}

// Conv1d uses [batch,time,channels] and [out,in,kernel] weights. Bias may be nil.
func Conv1d(x, w, b *Tensor, dilation int) *Tensor {
	if inferenceDevice(x.Device) {
		return inferenceConv1d(x, w, b, 1, 0, dilation, true)
	}
	dispatchBackend("conv1d", x.Device)
	return Conv1dGEMM(x, w, b, dilation)
}

// GroupNorm normalizes each sample across its time and channels per group.
func GroupNorm(x, w, b *Tensor, groups int, eps float32) *Tensor {
	if inferenceDevice(x.Device) {
		return inferenceGroupNorm(x, w, b, groups, eps)
	}
	useCUDA := dispatchBackend("group_norm", x.Device)
	same(x, w, b)
	x, w, b = x.Contiguous(), w.Contiguous(), b.Contiguous()
	s := x.Shape
	if len(s) != 3 || groups < 1 || s[2]%groups != 0 || w.Numel() != s[2] || b.Numel() != s[2] {
		panic("autograd: groupnorm shape")
	}
	if useCUDA {
		return gpuGroupNorm(x, w, b, groups, eps)
	}
	bs, t, c := s[0], s[1], s[2]
	cg := c / groups
	size := float32(t * cg)
	v := cpuAllocUninit(len(x.Data))
	norm := cpuAllocUninit(len(x.Data))
	inv := cpuAllocUninit(bs * groups)
	fast := useCPUAVX2 && cg >= 8
	parallelForWork(bs*groups, t*cg, func(start, end int) {
		for item := start; item < end; item++ {
			n, gr := item/groups, item%groups
			gbase := gr * cg
			var mean, variance float32
			if fast {
				for at := 0; at < t; at++ {
					sl := x.Data[(n*t+at)*c+gbase : (n*t+at)*c+gbase+cg]
					mean += sumAVX(&sl[0], cg)
					for k := cg &^ 7; k < cg; k++ {
						mean += sl[k]
					}
				}
			} else {
				for at := 0; at < t; at++ {
					for ch := gbase; ch < gbase+cg; ch++ {
						mean += x.Data[(n*t+at)*c+ch]
					}
				}
			}
			mean /= size
			if fast {
				for at := 0; at < t; at++ {
					sl := x.Data[(n*t+at)*c+gbase : (n*t+at)*c+gbase+cg]
					variance += sumSqDiffAVX(&sl[0], cg, mean)
					for k := cg &^ 7; k < cg; k++ {
						d := sl[k] - mean
						variance += d * d
					}
				}
			} else {
				for at := 0; at < t; at++ {
					for ch := gbase; ch < gbase+cg; ch++ {
						d := x.Data[(n*t+at)*c+ch] - mean
						variance += d * d
					}
				}
			}
			variance /= size
			iv := float32(1 / math.Sqrt(float64(variance+eps)))
			inv[item] = iv
			wb := w.Data[gbase : gbase+cg]
			bb := b.Data[gbase : gbase+cg]
			if fast {
				for at := 0; at < t; at++ {
					base := (n*t+at)*c + gbase
					xb := x.Data[base : base+cg]
					yb := norm[base : base+cg]
					ob := v[base : base+cg]
					addScalarAVX(&yb[0], &xb[0], cg, -mean)
					scaleAVX(&yb[0], &yb[0], cg, iv)
					mulAVX(&ob[0], &yb[0], &wb[0], cg)
					addAVX(&ob[0], &ob[0], &bb[0], cg)
					for k := cg &^ 7; k < cg; k++ {
						yb[k] = (xb[k] - mean) * iv
						ob[k] = yb[k]*wb[k] + bb[k]
					}
				}
			} else {
				for at := 0; at < t; at++ {
					for ch := 0; ch < cg; ch++ {
						idx := (n*t+at)*c + gbase + ch
						norm[idx] = (x.Data[idx] - mean) * iv
						v[idx] = norm[idx]*wb[ch] + bb[ch]
					}
				}
			}
		}
	})
	r := result(v, s, []*Tensor{x, w, b}, func(g []float32) {
		dx := x.ensureGradCPU()
		dw := w.ensureGradCPU()
		db := b.ensureGradCPU()
		var mu sync.Mutex
		invSize := 1 / size
		parallelForWork(bs*groups, t*cg, func(start, end int) {
			localW := cpuAlloc(c)
			defer cpuRelease(localW)
			localB := cpuAlloc(c)
			defer cpuRelease(localB)
			var scratch []float32
			if fast {
				scratch = cpuAllocUninit(cg)
				defer cpuRelease(scratch)
			}
			for item := start; item < end; item++ {
				n, gr := item/groups, item%groups
				gbase := gr * cg
				var sg, sgn float32
				if fast {
					wg := w.Data[gbase : gbase+cg]
					for at := 0; at < t; at++ {
						idx := (n*t+at)*c + gbase
						grs := g[idx : idx+cg]
						nr := norm[idx : idx+cg]
						mulAVX(&scratch[0], &grs[0], &wg[0], cg)
						sg += sumAVX(&scratch[0], cg)
						sgn += dotAVX(&scratch[0], &nr[0], cg)
						mulAccumAVX(&localW[gbase], &grs[0], &nr[0], cg)
						addAccumAVX(&localB[gbase], &grs[0], cg)
						for k := cg &^ 7; k < cg; k++ {
							gw := grs[k] * wg[k]
							sg += gw
							sgn += gw * nr[k]
							localW[gbase+k] += grs[k] * nr[k]
							localB[gbase+k] += grs[k]
						}
					}
				} else {
					for at := 0; at < t; at++ {
						for ch := gr * cg; ch < (gr+1)*cg; ch++ {
							idx := (n*t+at)*c + ch
							z := g[idx] * w.Data[ch]
							sg += z
							sgn += z * norm[idx]
							localW[ch] += g[idx] * norm[idx]
							localB[ch] += g[idx]
						}
					}
				}
				if dx != nil {
					iv := inv[item]
					dScale := iv * invSize
					if fast {
						wg := w.Data[gbase : gbase+cg]
						for at := 0; at < t; at++ {
							idx := (n*t+at)*c + gbase
							grs := g[idx : idx+cg]
							nr := norm[idx : idx+cg]
							dxr := dx[idx : idx+cg]
							scaleAVX(&scratch[0], &grs[0], cg, size)
							mulAVX(&scratch[0], &scratch[0], &wg[0], cg)
							addScalarAVX(&scratch[0], &scratch[0], cg, -sg)
							axpyAVX(&scratch[0], &nr[0], cg, -sgn)
							scaleAVX(&scratch[0], &scratch[0], cg, dScale)
							addAccumAVX(&dxr[0], &scratch[0], cg)
							for k := cg &^ 7; k < cg; k++ {
								dxr[k] += dScale * (size*grs[k]*wg[k] - sg - nr[k]*sgn)
							}
						}
					} else {
						for at := 0; at < t; at++ {
							for ch := gr * cg; ch < (gr+1)*cg; ch++ {
								idx := (n*t+at)*c + ch
								dx[idx] += dScale * (size*g[idx]*w.Data[ch] - sg - norm[idx]*sgn)
							}
						}
					}
				}
			}
			mu.Lock()
			if dw != nil {
				avxAddAccum(dw, localW)
			}
			if db != nil {
				avxAddAccum(db, localB)
			}
			mu.Unlock()
		})
	})
	if r.RequiresGrad {
		r.auxCPU = [][]float32{norm, inv}
	} else {
		cpuRelease(norm)
		cpuRelease(inv)
	}
	return r
}

// LayerNorm normalizes over the last dimension.
func LayerNorm(x, w, b *Tensor, eps float32) *Tensor {
	if inferenceDevice(x.Device) {
		return inferenceLayerNorm(x, w, b, eps)
	}
	useCUDA := dispatchBackend("layer_norm", x.Device)
	if len(x.Shape) < 1 {
		panic("autograd: layernorm rank")
	}
	same(x, w, b)
	x, w, b = x.Contiguous(), w.Contiguous(), b.Contiguous()
	c := x.Shape[len(x.Shape)-1]
	if c < 1 || len(w.Shape) != 1 || len(b.Shape) != 1 || w.Numel() != c || b.Numel() != c {
		panic("autograd: layernorm shape")
	}
	if useCUDA {
		return gpuLayerNorm(x, w, b, eps)
	}
	rows := x.Numel() / c
	out, means, invs := cpuAllocUninit(x.Numel()), cpuAllocUninit(rows), cpuAllocUninit(rows)
	xd, wd, bd := x.Data, w.Data, b.Data
	invC := 1 / float32(c)
	parallelForWork(rows, c, func(start, end int) {
		for row := start; row < end; row++ {
			base := row * c
			xr := xd[base : base+c]
			yr := out[base : base+c]
			var mean, varsum float32
			j := 0
			if useCPUAVX2 && c >= 8 {
				mean = sumAVX(&xr[0], c)
				j = c &^ 7
			}
			for ; j < c; j++ {
				mean += xr[j]
			}
			mean *= invC
			j = 0
			if useCPUAVX2 && c >= 8 {
				varsum = sumSqDiffAVX(&xr[0], c, mean)
				j = c &^ 7
			}
			for ; j < c; j++ {
				z := xr[j] - mean
				varsum += z * z
			}
			inv := float32(1 / math.Sqrt(float64(varsum*invC+eps)))
			means[row], invs[row] = mean, inv
			j = 0
			if useCPUAVX2 && c >= 8 {
				layerNormFwdAVX(&yr[0], &xr[0], &wd[0], &bd[0], c, mean, inv)
				j = c &^ 7
			}
			for ; j < c; j++ {
				yr[j] = (xr[j]-mean)*inv*wd[j] + bd[j]
			}
		}
	})
	r := result(out, x.Shape, []*Tensor{x, w, b}, func(g []float32) {
		dx := x.ensureGradCPU()
		dw := w.ensureGradCPU()
		db := b.ensureGradCPU()
		var mu sync.Mutex
		parallelForWork(rows, c, func(start, end int) {
			var localW, localB []float32
			if dw != nil {
				localW = cpuAlloc(c)
				defer cpuRelease(localW)
			}
			if db != nil {
				localB = cpuAlloc(c)
				defer cpuRelease(localB)
			}
			for row := start; row < end; row++ {
				base := row * c
				xr := xd[base : base+c]
				gr := g[base : base+c]
				mean, inv := means[row], invs[row]
				var sg, sgn float32
				j := 0
				if useCPUAVX2 && c >= 8 {
					var lpW, lpB *float32
					if localW != nil {
						lpW = &localW[0]
					}
					if localB != nil {
						lpB = &localB[0]
					}
					var stats [2]float32
					layerNormBwdStatsAVX(&xr[0], &gr[0], &wd[0], lpW, lpB, c, mean, inv, &stats[0])
					sg, sgn = stats[0], stats[1]
					j = c &^ 7
				}
				for ; j < c; j++ {
					norm := (xr[j] - mean) * inv
					gv := gr[j]
					z := gv * wd[j]
					sg += z
					sgn += z * norm
					if localW != nil {
						localW[j] += gv * norm
					}
					if localB != nil {
						localB[j] += gv
					}
				}
				if dx != nil {
					sg *= invC
					sgn *= invC
					dr := dx[base : base+c]
					j := 0
					if useCPUAVX2 && c >= 8 {
						layerNormBwdDxAVX(&dr[0], &xr[0], &gr[0], &wd[0], c, mean, inv, sg, sgn)
						j = c &^ 7
					}
					for ; j < c; j++ {
						norm := (xr[j] - mean) * inv
						dr[j] += inv * (gr[j]*wd[j] - sg - norm*sgn)
					}
				}
			}
			if localW != nil || localB != nil {
				mu.Lock()
				if localW != nil {
					avxAddAccum(dw, localW)
				}
				if localB != nil {
					avxAddAccum(db, localB)
				}
				mu.Unlock()
			}
		})
	})
	if r.RequiresGrad {
		r.auxCPU = [][]float32{means, invs}
	} else {
		cpuRelease(means)
		cpuRelease(invs)
	}
	return r
}

type Parameter struct {
	Name  string
	Value *Tensor
}

func checkTrainingDevices(params []Parameter) error {
	for _, p := range params {
		if p.Value != nil && p.Value.Device != tensor.CPU && p.Value.Device != tensor.CUDA {
			return fmt.Errorf("%w: training parameter %s on %s", gpu.ErrInferenceOnly, p.Name, p.Value.Device)
		}
	}
	return nil
}

func ClipGradNorm(params []Parameter, maxNorm float32) float32 {
	if err := checkTrainingDevices(params); err != nil {
		panic(err)
	}
	if len(params) > 0 && params[0].Value.Device == tensor.CUDA {
		clipGPU(params, maxNorm)
		return float32(math.NaN())
	}
	var sum float64
	for _, p := range params {
		grad := p.Value.Grad
		if len(grad) == 0 {
			continue
		}
		i := 0
		if useCPUAVX2 && len(grad) >= 8 {
			sum += float64(dotAVX(&grad[0], &grad[0], len(grad)))
			i = len(grad) &^ 7
		}
		for ; i < len(grad); i++ {
			g := grad[i]
			sum += float64(g) * float64(g)
		}
	}
	norm := float32(math.Sqrt(sum))
	if norm > maxNorm && maxNorm > 0 {
		scale := maxNorm / (norm + 1e-6)
		for _, p := range params {
			grad := p.Value.Grad
			if len(grad) == 0 {
				continue
			}
			i := 0
			if useCPUAVX2 && len(grad) >= 8 {
				scaleAVX(&grad[0], &grad[0], len(grad), scale)
				i = len(grad) &^ 7
			}
			for ; i < len(grad); i++ {
				grad[i] *= scale
			}
		}
	}
	return norm
}

type AdamW struct {
	Params                             []Parameter
	LR, WeightDecay, Beta1, Beta2, Eps float32
	M, V                               [][]float32
	mGPU, vGPU                         []*cuda.Buffer
	unityGPU                           *cuda.Buffer
	graphStep                          *cuda.Buffer
	graphBC                            *cuda.Buffer
	groups                             []ParameterGroup
	groupOf                            []int
	StepCount                          int
}

// PrepareGraph initializes a device step counter before capturing AdamW.
// Captured replays advance this counter and recompute bias correction.
func (o *AdamW) PrepareGraph() error {
	if len(o.Params) == 0 || o.Params[0].Value.Device != tensor.CUDA {
		return cuda.ErrUnavailable
	}
	if o.graphStep == nil {
		o.graphStep = mustAlloc(1)
	}
	if o.graphBC == nil {
		o.graphBC = mustAlloc(2)
	}
	step := int32(o.StepCount)
	return o.graphStep.CopyFromHost(unsafe.Slice((*byte)(unsafe.Pointer(&step)), 4))
}
func (o *AdamW) GraphStepCount() (int, error) {
	if o.graphStep == nil {
		return 0, cuda.ErrUnavailable
	}
	var step int32
	if e := o.graphStep.CopyToHost(unsafe.Slice((*byte)(unsafe.Pointer(&step)), 4)); e != nil {
		return 0, e
	}
	return int(step), nil
}

// SyncGraphStepCount restores the host counter before switching from graph
// replay back to eager AdamW updates. It reads one scalar from the device.
func (o *AdamW) SyncGraphStepCount() error {
	step, e := o.GraphStepCount()
	if e != nil {
		return e
	}
	o.StepCount = step
	return nil
}

type AdamWOptions struct {
	LR          float32
	Beta1       float32
	Beta2       float32
	Eps         float32
	WeightDecay float32
}

func NewAdamW(params []Parameter, lr, decay float32) *AdamW {
	return NewAdamWWithOptions(params, AdamWOptions{LR: lr, WeightDecay: decay})
}

func NewAdamWWithOptions(params []Parameter, opts AdamWOptions) *AdamW {
	if err := checkTrainingDevices(params); err != nil {
		panic(err)
	}
	o, err := newAdamW(params, opts.LR, []ParameterGroupSpec{{Name: DefaultParameterGroupName, Params: params, WeightDecay: opts.WeightDecay}})
	if err != nil {
		panic(err)
	}
	if opts.Beta1 != 0 {
		o.Beta1 = opts.Beta1
	}
	if opts.Beta2 != 0 {
		o.Beta2 = opts.Beta2
	}
	if opts.Eps != 0 {
		o.Eps = opts.Eps
	}
	return o
}

// NewAdamWGroups splits parameters into named groups. Specs must partition the
// parameters exactly; each group carries its own weight decay and scales the
// base learning rate, which schedulers still drive through LR.
func NewAdamWGroups(params []Parameter, lr float32, specs []ParameterGroupSpec) (*AdamW, error) {
	if len(specs) == 0 {
		return nil, fmt.Errorf("autograd: NewAdamWGroups needs at least one parameter group")
	}
	return newAdamW(params, lr, specs)
}

func newAdamW(params []Parameter, lr float32, specs []ParameterGroupSpec) (*AdamW, error) {
	if err := validateLearningRate(lr); err != nil {
		return nil, err
	}
	if err := checkTrainingDevices(params); err != nil {
		return nil, err
	}
	// Every parameter has to live on one device: the update runs either on the
	// host or on the device, and a mixed list would freeze the other device's
	// parameters without reporting it.
	var device tensor.Device
	seenNames := make(map[string]bool, len(params))
	for i, p := range params {
		if p.Value == nil {
			return nil, fmt.Errorf("autograd: AdamW needs parameter values")
		}
		// State is keyed by name, so a duplicate would silently swap moments.
		if p.Name == "" || seenNames[p.Name] {
			return nil, fmt.Errorf("autograd: AdamW needs distinct named parameters")
		}
		seenNames[p.Name] = true
		if i == 0 {
			device = p.Value.Device
			continue
		}
		if p.Value.Device != device {
			return nil, fmt.Errorf("autograd: AdamW parameters must use one device")
		}
	}
	groups, owner, err := resolveParameterGroups(params, specs)
	if err != nil {
		return nil, err
	}
	o := &AdamW{Params: params, LR: lr, Beta1: .9, Beta2: .999, Eps: 1e-8, groups: groups, groupOf: owner}
	o.WeightDecay = groups[0].WeightDecay
	if len(params) > 0 && params[0].Value.Device == tensor.CUDA {
		o.unityGPU = mustAlloc(1)
		setOne(o.unityGPU)
	}
	for _, p := range params {
		if p.Value.Device == tensor.CUDA {
			m, v := mustAlloc(p.Value.Numel()), mustAlloc(p.Value.Numel())
			m.Memset(0, m.Size())
			v.Memset(0, v.Size())
			o.mGPU = append(o.mGPU, m)
			o.vGPU = append(o.vGPU, v)
		} else {
			o.M = append(o.M, make([]float32, p.Value.Numel()))
			o.V = append(o.V, make([]float32, p.Value.Numel()))
		}
	}
	return o, nil
}

// groupDecay returns the group's effective step size and coupled decay.
func (o *AdamW) groupScale(n int) (stepSize, decay float32) {
	group := o.groups[o.groupOf[n]]
	stepSize = o.LR * group.LRScale
	return stepSize, stepSize * group.WeightDecay
}
func (o *AdamW) Step() {
	if err := checkTrainingDevices(o.Params); err != nil {
		panic(err)
	}
	if cuda.InCapture() {
		if o.graphStep == nil || o.graphBC == nil {
			panic("autograd: call AdamW.PrepareGraph before capture")
		}
		step := ptr(o.graphStep)
		bc := ptr(o.graphBC)
		launch("graph_adam_inc", 1, unsafe.Pointer(&step), unsafe.Pointer(&bc), unsafe.Pointer(&o.Beta1), unsafe.Pointer(&o.Beta2))
		for i, p := range o.Params {
			if p.Value.gradBuf == nil {
				continue
			}
			lr, decay := o.groupScale(i)
			pp, gp, mp, vp := ptr(p.Value.buf), ptr(p.Value.gradBuf), ptr(o.mGPU[i]), ptr(o.vGPU[i])
			n := int32(p.Value.Numel())
			launch("graph_adamw", int(n), unsafe.Pointer(&pp), unsafe.Pointer(&gp), unsafe.Pointer(&mp), unsafe.Pointer(&vp), unsafe.Pointer(&bc), unsafe.Pointer(&n), unsafe.Pointer(&o.Beta1), unsafe.Pointer(&o.Beta2), unsafe.Pointer(&lr), unsafe.Pointer(&decay), unsafe.Pointer(&o.Eps))
		}
		return
	}
	if o.graphStep != nil {
		if err := o.SyncGraphStepCount(); err != nil {
			panic(err)
		}
	}
	o.StepCount++
	bc1 := float32(1 - math.Pow(float64(o.Beta1), float64(o.StepCount)))
	bc2 := float32(1 - math.Pow(float64(o.Beta2), float64(o.StepCount)))
	if len(o.Params) > 0 && o.Params[0].Value.Device == tensor.CUDA {
		for n, p := range o.Params {
			if p.Value.gradBuf == nil {
				continue
			}
			stepSize, decay := o.groupScale(n)
			if e := kernels.AdamWUpdate(p.Value.buf, p.Value.gradBuf, o.mGPU[n], o.vGPU[n], o.unityGPU, p.Value.Numel(), o.Beta1, o.Beta2, stepSize/bc1, bc2, decay, o.Eps, math.MaxFloat32); e != nil {
				panic(e)
			}
			p.Value.invalidateBF16()
			p.Value.storage.version.Add(1)
		}
		if o.graphStep != nil {
			if err := o.PrepareGraph(); err != nil {
				panic(err)
			}
		}
		return
	}
	b1, b2, eps := o.Beta1, o.Beta2, o.Eps
	oneMinusB1, oneMinusB2 := 1-b1, 1-b2
	for n, p := range o.Params {
		if len(p.Value.Grad) == 0 {
			continue
		}
		stepSize, decay := o.groupScale(n)
		invBC1, invBC2, oneMinusDecay := stepSize/bc1, 1/bc2, 1-decay
		m, v, data, grad := o.M[n], o.V[n], p.Value.Data, p.Value.Grad
		adamParams := [8]float32{b1, oneMinusB1, b2, oneMinusB2, invBC1, invBC2, oneMinusDecay, eps}
		parallelFor(len(grad), func(start, end int) {
			ps, gs, ms, vs := data[start:end], grad[start:end], m[start:end], v[start:end]
			i := 0
			if useCPUAVX2 && len(gs) >= 8 {
				adamwStepAVX(&ps[0], &gs[0], &ms[0], &vs[0], len(gs), &adamParams[0])
				i = len(gs) &^ 7
			}
			for ; i < len(gs); i++ {
				g := gs[i]
				mi := b1*ms[i] + oneMinusB1*g
				vi := b2*vs[i] + oneMinusB2*g*g
				ms[i], vs[i] = mi, vi
				ps[i] = ps[i]*oneMinusDecay - invBC1*mi/(float32(math.Sqrt(float64(vi*invBC2)))+eps)
			}
		})
		p.Value.storage.version.Add(1)
	}
}
func (o *AdamW) ZeroGrad() {
	for _, p := range o.Params {
		p.Value.ZeroGrad()
	}
}

type OneCycle struct {
	MaxLR, PctStart, DivFactor, FinalDivFactor float64
	Total, StepCount                           int
}

func NewOneCycle(maxLR float64, total int, pctStart float64) *OneCycle {
	// A schedule that cannot reach its peak or its end produces a NaN learning
	// rate in the middle of a training step.
	if total < 2 || pctStart <= 0 || pctStart >= 1 || maxLR <= 0 || math.IsNaN(maxLR) || math.IsInf(maxLR, 0) {
		panic("autograd: invalid OneCycle configuration")
	}
	return &OneCycle{MaxLR: maxLR, Total: total, PctStart: pctStart, DivFactor: 25, FinalDivFactor: 1e4}
}
func (c *OneCycle) LR() float64 {
	initial := c.MaxLR / c.DivFactor
	final := initial / c.FinalDivFactor
	step := float64(c.StepCount)
	// A short run can make the warmup span less than one step; clamping keeps
	// the first update at the documented initial rate instead of near the peak.
	warm := max(c.PctStart*float64(c.Total)-1, 0)
	var start, end, p float64
	if step <= warm {
		start, end = initial, c.MaxLR
		if warm > 0 {
			p = step / warm
		}
	} else {
		start, end = c.MaxLR, final
		p = (step - warm) / (float64(c.Total-1) - warm)
	}
	return end + (start-end)*(1+math.Cos(math.Pi*p))/2
}
func (c *OneCycle) Step(o Optimizer) { c.StepCount++; o.SetLearningRate(float32(c.LR())) }
