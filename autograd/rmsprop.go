package autograd

import (
	"fmt"
	"math"

	"github.com/yh2237/gograd/tensor"
)

type RMSpropOptions struct {
	LR, Alpha, Eps, WeightDecay, Momentum float32
	Centered                              bool
}

func normalizeRMSpropOptions(o RMSpropOptions) (RMSpropOptions, error) {
	if o.Alpha == 0 {
		o.Alpha = 0.99
	}
	if o.Eps == 0 {
		o.Eps = 1e-8
	}
	invalid := func(v float32) bool {
		return v < 0 || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0)
	}
	for _, v := range []float32{o.LR, o.Alpha, o.Eps, o.WeightDecay, o.Momentum} {
		if invalid(v) {
			return o, fmt.Errorf("autograd: invalid RMSprop configuration")
		}
	}
	if o.Alpha >= 1 {
		return o, fmt.Errorf("autograd: RMSprop alpha must be less than 1")
	}
	return o, nil
}

type RMSprop struct {
	Params                                []Parameter
	LR, Alpha, Eps, WeightDecay, Momentum float32
	Centered                              bool
	SquareAvg                             [][]float32
	GradAvg                               [][]float32
	GradMomentum                          [][]float32
	StepCount                             int
	closed                                bool
}

func NewRMSprop(params []Parameter, opts RMSpropOptions) *RMSprop {
	opts, err := normalizeRMSpropOptions(opts)
	if err != nil {
		panic(err)
	}
	o := &RMSprop{
		Params:       append([]Parameter(nil), params...),
		LR:           opts.LR,
		Alpha:        opts.Alpha,
		Eps:          opts.Eps,
		WeightDecay:  opts.WeightDecay,
		Momentum:     opts.Momentum,
		Centered:     opts.Centered,
		SquareAvg:    make([][]float32, len(params)),
		GradMomentum: make([][]float32, len(params)),
	}
	if opts.Centered {
		o.GradAvg = make([][]float32, len(params))
	}
	for i, p := range params {
		if p.Value == nil {
			panic("autograd: RMSprop needs parameter values")
		}
		if p.Value.Device != tensor.CPU {
			panic("autograd: RMSprop only supports CPU parameters")
		}
		n := p.Value.Numel()
		o.SquareAvg[i] = make([]float32, n)
		if opts.Centered {
			o.GradAvg[i] = make([]float32, n)
		}
		if opts.Momentum > 0 {
			o.GradMomentum[i] = make([]float32, n)
		}
	}
	return o
}

func (o *RMSprop) LearningRate() float32 { return o.LR }

func (o *RMSprop) SetLearningRate(lr float32) {
	if err := validateLearningRate(lr); err != nil {
		panic(err)
	}
	o.LR = lr
}

func (o *RMSprop) Step() {
	if o == nil || o.closed {
		panic("autograd: RMSprop is closed")
	}
	if o.StepCount >= math.MaxInt32 {
		panic("autograd: RMSprop step count overflow")
	}
	o.StepCount++
	alpha, eps, decay := o.Alpha, o.Eps, o.WeightDecay
	momentum, lr, centered := o.Momentum, o.LR, o.Centered
	oneMinusAlpha := 1 - alpha
	for i, p := range o.Params {
		g := p.Value.Grad
		if len(g) == 0 {
			continue
		}
		data := p.Value.Data
		if len(g) != len(data) {
			panic("autograd: RMSprop gradient shape mismatch")
		}
		sq := o.SquareAvg[i]
		var ga, buf []float32
		if centered {
			ga = o.GradAvg[i]
		}
		if momentum > 0 {
			buf = o.GradMomentum[i]
		}
		parallelFor(len(g), func(start, end int) {
			ds, gs, ss := data[start:end], g[start:end], sq[start:end]
			var gas, bs []float32
			if centered {
				gas = ga[start:end]
			}
			if momentum > 0 {
				bs = buf[start:end]
			}
			for j := 0; j < len(gs); j++ {
				grad := gs[j]
				if decay != 0 {
					grad += decay * ds[j]
				}
				sj := alpha*ss[j] + oneMinusAlpha*grad*grad
				ss[j] = sj
				var avg float32
				if centered {
					gj := alpha*gas[j] + oneMinusAlpha*grad
					gas[j] = gj
					avg = float32(math.Sqrt(float64(sj - gj*gj + eps)))
				} else {
					avg = float32(math.Sqrt(float64(sj + eps)))
				}
				if momentum > 0 {
					bj := momentum*bs[j] + grad/avg
					bs[j] = bj
					ds[j] -= lr * bj
				} else {
					ds[j] -= lr * grad / avg
				}
			}
		})
		p.Value.storage.version.Add(1)
	}
}

func (o *RMSprop) ZeroGrad() {
	for _, p := range o.Params {
		p.Value.ZeroGrad()
	}
}

func (o *RMSprop) Close() {
	if o == nil || o.closed {
		return
	}
	o.SquareAvg, o.GradAvg, o.GradMomentum = nil, nil, nil
	o.closed = true
}

var _ Optimizer = (*RMSprop)(nil)
