package autograd

import (
	"fmt"
	"math"
	"slices"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

// SGDOptions follows PyTorch SGD: coupled weight decay, momentum/dampening,
// optional Nesterov and gradient ascent. First momentum buffer equals the full
// decay-adjusted gradient, without dampening. Nesterov needs positive momentum
// and zero dampening. All numeric options must be finite/nonnegative.
type SGDOptions struct {
	LR, Momentum, Dampening, WeightDecay float32
	Nesterov, Maximize                   bool
}

func (o SGDOptions) validate() error {
	for _, v := range []float32{o.LR, o.Momentum, o.Dampening, o.WeightDecay} {
		if v < 0 || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("autograd: invalid SGD configuration")
		}
	}
	if o.Nesterov && (o.Momentum <= 0 || o.Dampening != 0) {
		return fmt.Errorf("autograd: Nesterov needs positive momentum and zero dampening")
	}
	return nil
}

type SGD struct {
	Params                    []Parameter
	LR                        float32
	StepCount                 int
	options                   SGDOptions
	buffers                   [][]float32
	initialized               []bool
	bufferGPU, initializedGPU []*cuda.Buffer
	graphStep                 *cuda.Buffer
	groups                    []ParameterGroup
	groupOf                   []int
	closed                    bool
}

func validateSGDParameters(params []Parameter) error {
	if err := checkTrainingDevices(params); err != nil {
		return err
	}
	seenNames := make(map[string]bool)
	seenStorage := make(map[*tensorStorage]bool)
	var device tensor.Device
	for i, p := range params {
		if p.Name == "" || seenNames[p.Name] || p.Value == nil {
			return fmt.Errorf("autograd: SGD needs distinct named parameters")
		}
		if err := p.Value.checkOpen(); err != nil {
			return err
		}
		v := p.Value
		if v.intermediate || v.ephemeral || !v.IsContiguous() || v.DType != Float32 || v.Numel() < 1 || v.Numel() > math.MaxInt32 || seenStorage[v.storage] {
			return fmt.Errorf("autograd: SGD requires distinct contiguous float32 leaves")
		}
		if i == 0 {
			device = v.Device
		}
		if v.Device != device {
			return fmt.Errorf("autograd: SGD parameters must use one device")
		}
		seenNames[p.Name], seenStorage[v.storage] = true, true
	}
	return nil
}

// NewSGD keeps the flat-parameter entry point: every parameter shares one
// implicit group named DefaultParameterGroupName. Use NewSGDGroups for
// per-group learning-rate scales and weight decay.
func NewSGD(params []Parameter, options SGDOptions) (*SGD, error) {
	return newSGD(params, options, nil)
}

// NewSGDGroups splits parameters into named groups. Specs must partition the
// parameters exactly; each group carries its own weight decay and scales the
// base learning rate. Momentum/dampening/Nesterov/ascent stay shared, so set the
// decay on the groups rather than in options.WeightDecay.
func NewSGDGroups(params []Parameter, options SGDOptions, specs []ParameterGroupSpec) (*SGD, error) {
	if len(specs) == 0 {
		return nil, fmt.Errorf("autograd: NewSGDGroups needs at least one parameter group")
	}
	if options.WeightDecay != 0 {
		return nil, fmt.Errorf("autograd: set weight decay on the parameter groups, not SGDOptions")
	}
	return newSGD(params, options, specs)
}

func newSGD(params []Parameter, options SGDOptions, specs []ParameterGroupSpec) (*SGD, error) {
	if err := options.validate(); err != nil {
		return nil, err
	}
	if err := validateSGDParameters(params); err != nil {
		return nil, err
	}
	groups, owner, err := resolveParameterGroups(params, specs)
	if err != nil {
		return nil, err
	}
	if len(specs) == 0 {
		groups[0].WeightDecay = options.WeightDecay
	} else {
		options.WeightDecay = groups[0].WeightDecay
	}
	o := &SGD{Params: slices.Clone(params), LR: options.LR, options: options, groups: groups, groupOf: owner,
		buffers: make([][]float32, len(params)), initialized: make([]bool, len(params))}
	if len(params) > 0 && params[0].Value.Device == tensor.CUDA && options.Momentum > 0 {
		var err error
		o.bufferGPU, o.initializedGPU, err = sgdDeviceStorage(params)
		if err != nil {
			o.Close()
			return nil, err
		}
	}
	return o, nil
}

// groupScale returns one parameter's effective step size and coupled decay.
func (o *SGD) groupScale(index int) (stepSize, decay float32) {
	group := o.groups[o.groupOf[index]]
	return o.LR * group.LRScale, group.WeightDecay
}
func (o *SGD) LearningRate() float32 { return o.LR }
func (o *SGD) SetLearningRate(lr float32) {
	if err := validateLearningRate(lr); err != nil {
		panic(err)
	}
	o.LR = lr
}
func (o *SGD) config() SGDOptions { config := o.options; config.LR = o.LR; return config }
func (o *SGD) validateOpen() error {
	if o == nil || o.closed {
		return fmt.Errorf("autograd: SGD is closed")
	}
	if err := o.config().validate(); err != nil {
		return err
	}
	if len(o.buffers) != len(o.Params) || len(o.initialized) != len(o.Params) {
		return fmt.Errorf("autograd: SGD parameter storage count changed")
	}
	if len(o.groups) == 0 || len(o.groupOf) != len(o.Params) {
		return fmt.Errorf("autograd: SGD parameter group configuration is incomplete")
	}
	if len(o.Params) > 0 && o.Params[0].Value != nil && o.Params[0].Value.Device == tensor.CUDA && o.options.Momentum > 0 && (len(o.bufferGPU) != len(o.Params) || len(o.initializedGPU) != len(o.Params)) {
		return fmt.Errorf("autograd: incomplete SGD device storage")
	}
	return validateSGDParameters(o.Params)
}
func (o *SGD) Step() {
	if err := o.validateOpen(); err != nil {
		panic(err)
	}
	for _, p := range o.Params {
		v := p.Value
		if v.Device == tensor.CPU && v.Grad != nil && len(v.Grad) != v.Numel() || v.Device == tensor.CUDA && v.gradBuf != nil && v.gradBuf.Size() != v.Numel()*4 {
			panic("autograd: SGD gradient shape mismatch")
		}
	}
	if cuda.InCapture() {
		if o.graphStep == nil {
			panic("autograd: call SGD.PrepareGraph before capture")
		}
		o.stepGPU(true)
		return
	}
	if o.graphStep != nil {
		if err := o.SyncGraphStepCount(); err != nil {
			panic(err)
		}
	}
	if o.StepCount >= math.MaxInt32 {
		panic("autograd: SGD step count overflow")
	}
	o.StepCount++
	if len(o.Params) > 0 && o.Params[0].Value.Device == tensor.CUDA {
		o.stepGPU(false)
		if o.graphStep != nil {
			if err := o.PrepareGraph(); err != nil {
				panic(err)
			}
		}
		return
	}
	for index, p := range o.Params {
		v := p.Value
		if v.Grad == nil {
			continue
		}
		first := !o.initialized[index]
		lr, decay := o.groupScale(index)
		momentum := o.options.Momentum
		oneMinusDamp := 1 - o.options.Dampening
		nesterov := o.options.Nesterov
		maximize := o.options.Maximize
		data, grad := v.Data, v.Grad
		if momentum == 0 {
			if decay == 0 {
				alpha := -lr
				if maximize {
					alpha = lr
				}
				parallelFor(len(grad), func(start, end int) {
					ds, gs := data[start:end], grad[start:end]
					i := 0
					if useCPUAVX2 && len(gs) >= 8 {
						axpyAVX(&ds[0], &gs[0], len(gs), alpha)
						i = len(gs) &^ 7
					}
					for ; i < len(gs); i++ {
						ds[i] += alpha * gs[i]
					}
				})
			} else {
				parallelFor(len(grad), func(start, end int) {
					ds, gs := data[start:end], grad[start:end]
					for i := 0; i < len(gs); i++ {
						g := gs[i]
						if maximize {
							g = -g
						}
						g += decay * ds[i]
						ds[i] -= lr * g
					}
				})
			}
		} else {
			if first {
				o.buffers[index] = make([]float32, v.Numel())
			}
			buf := o.buffers[index]
			sign := float32(1)
			if maximize {
				sign = -1
			}
			firstFlag := float32(0)
			if first {
				firstFlag = 1
			}
			nesterovFlag := float32(0)
			if nesterov {
				nesterovFlag = 1
			}
			sgdParams := [7]float32{lr, decay, momentum, oneMinusDamp, sign, firstFlag, nesterovFlag}
			parallelForWork(len(grad), 1, func(start, end int) {
				ps, gs, bs := data[start:end], grad[start:end], buf[start:end]
				i := 0
				if useCPUAVX2 && len(gs) >= 8 {
					sgdMomentumStepAVX(&ps[0], &gs[0], &bs[0], len(gs), &sgdParams[0])
					i = len(gs) &^ 7
				}
				if first {
					for ; i < len(gs); i++ {
						g := gs[i]
						if maximize {
							g = -g
						}
						g += decay * ps[i]
						bs[i] = g
						if nesterov {
							g += momentum * bs[i]
						} else {
							g = bs[i]
						}
						ps[i] -= lr * g
					}
					return
				}
				for ; i < len(gs); i++ {
					g := gs[i]
					if maximize {
						g = -g
					}
					g += decay * ps[i]
					bs[i] = momentum*bs[i] + oneMinusDamp*g
					if nesterov {
						g += momentum * bs[i]
					} else {
						g = bs[i]
					}
					ps[i] -= lr * g
				}
			})
			o.initialized[index] = true
		}
		v.storage.version.Add(1)
	}
}

// Eager SGD resets gradients to absent on both devices, matching PyTorch's
// set_to_none behavior. Prepared/captured graphs preserve CUDA gradient buffers
// and zero them, since replay needs stable addresses.
func (o *SGD) ZeroGrad() {
	if err := o.validateOpen(); err != nil {
		panic(err)
	}
	for _, p := range o.Params {
		if o.graphStep != nil || cuda.InCapture() {
			p.Value.ZeroGrad()
			continue
		}
		p.Value.Grad = nil
		if p.Value.gradBuf != nil {
			p.Value.gradBuf.Free()
			p.Value.gradBuf = nil
		}
	}
}
func (o *SGD) Close() {
	if o.closed {
		return
	}
	sgdFreeStorage(o.bufferGPU, o.initializedGPU)
	if o.graphStep != nil {
		o.graphStep.Free()
	}
	o.buffers, o.initialized, o.bufferGPU, o.initializedGPU, o.graphStep = nil, nil, nil, nil, nil
	o.closed = true
}
