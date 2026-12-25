package autograd

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"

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
	params := [6]float32{alpha, oneMinusAlpha, decay, eps, lr, momentum}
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
		parallelForWork(len(g), 1, func(start, end int) {
			ds, gs, ss := data[start:end], g[start:end], sq[start:end]
			var gas, bs []float32
			if centered {
				gas = ga[start:end]
			}
			if momentum > 0 {
				bs = buf[start:end]
			}
			j := 0
			if useCPUAVX2 && len(gs) >= 8 {
				var gap, bp *float32
				if centered {
					gap = &gas[0]
				}
				if momentum > 0 {
					bp = &bs[0]
				}
				rmspropStepAVX(&ds[0], &gs[0], &ss[0], gap, bp, len(gs), &params[0])
				j = len(gs) &^ 7
			}
			for ; j < len(gs); j++ {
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
					diff := float64(sj - gj*gj)
					if diff < 0 {
						diff = 0
					}
					avg = float32(math.Sqrt(diff)) + eps
				} else {
					avg = float32(math.Sqrt(float64(sj))) + eps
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

type RMSpropState struct {
	StepCount                             int
	Names                                 []string
	Shapes                                [][]int
	LR, Alpha, Eps, WeightDecay, Momentum float32
	Centered                              bool
	SquareAvg                             [][]float32
	GradAvg                               [][]float32
	MomentumBuf                           [][]float32
}

const rmspropStateFormat = "gograd-rmsprop"

func (o *RMSprop) State() (RMSpropState, error) {
	if o == nil || o.closed {
		return RMSpropState{}, fmt.Errorf("autograd: RMSprop is closed")
	}
	if len(o.SquareAvg) != len(o.Params) {
		return RMSpropState{}, fmt.Errorf("autograd: incomplete RMSprop state")
	}
	s := RMSpropState{
		StepCount:   o.StepCount,
		LR:          o.LR,
		Alpha:       o.Alpha,
		Eps:         o.Eps,
		WeightDecay: o.WeightDecay,
		Momentum:    o.Momentum,
		Centered:    o.Centered,
	}
	for i, p := range o.Params {
		if p.Value == nil {
			return RMSpropState{}, fmt.Errorf("autograd: RMSprop parameter %d has no value", i)
		}
		s.Names = append(s.Names, p.Name)
		s.Shapes = append(s.Shapes, slices.Clone(p.Value.Shape))
		s.SquareAvg = append(s.SquareAvg, slices.Clone(o.SquareAvg[i]))
		if o.Centered {
			if i >= len(o.GradAvg) || len(o.GradAvg[i]) != len(o.SquareAvg[i]) {
				return RMSpropState{}, fmt.Errorf("autograd: incomplete RMSprop grad average %d", i)
			}
			s.GradAvg = append(s.GradAvg, slices.Clone(o.GradAvg[i]))
		}
		if o.Momentum > 0 {
			if i >= len(o.GradMomentum) || len(o.GradMomentum[i]) != len(o.SquareAvg[i]) {
				return RMSpropState{}, fmt.Errorf("autograd: incomplete RMSprop momentum %d", i)
			}
			s.MomentumBuf = append(s.MomentumBuf, slices.Clone(o.GradMomentum[i]))
		}
	}
	if err := o.validateState(s); err != nil {
		return RMSpropState{}, err
	}
	return s, nil
}

func rmspropEmptyBuffers(b [][]float32, n int) bool {
	if len(b) == 0 {
		return true
	}
	if len(b) != n {
		return false
	}
	for _, v := range b {
		if len(v) != 0 {
			return false
		}
	}
	return true
}

func (o *RMSprop) validateState(s RMSpropState) error {
	if o == nil {
		return fmt.Errorf("autograd: nil RMSprop")
	}
	if o.closed {
		return fmt.Errorf("autograd: RMSprop is closed")
	}
	for _, value := range []float32{s.LR, s.Alpha, s.Eps, s.WeightDecay, s.Momentum} {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return fmt.Errorf("autograd: non-finite RMSprop configuration")
		}
	}
	if s.LR < 0 || s.Alpha < 0 || s.Alpha >= 1 || s.Eps <= 0 || s.WeightDecay < 0 || s.Momentum < 0 {
		return fmt.Errorf("autograd: invalid RMSprop configuration")
	}
	n := len(o.Params)
	if s.StepCount < 0 || s.StepCount > math.MaxInt32 || len(s.Names) != n || len(s.Shapes) != n || len(s.SquareAvg) != n {
		return fmt.Errorf("autograd: invalid RMSprop state count")
	}
	if s.Centered {
		if len(s.GradAvg) != n {
			return fmt.Errorf("autograd: invalid RMSprop grad average count")
		}
	} else if !rmspropEmptyBuffers(s.GradAvg, n) {
		return fmt.Errorf("autograd: unexpected RMSprop grad average")
	}
	if s.Momentum > 0 {
		if len(s.MomentumBuf) != n {
			return fmt.Errorf("autograd: invalid RMSprop momentum count")
		}
	} else if !rmspropEmptyBuffers(s.MomentumBuf, n) {
		return fmt.Errorf("autograd: unexpected RMSprop momentum")
	}
	for i, p := range o.Params {
		if p.Value == nil || p.Value.Device != tensor.CPU {
			return fmt.Errorf("autograd: RMSprop parameter %d must be a CPU value", i)
		}
		numel := p.Value.Numel()
		if s.Names[i] != p.Name || !slices.Equal(s.Shapes[i], p.Value.Shape) || len(s.SquareAvg[i]) != numel {
			return fmt.Errorf("autograd: RMSprop parameter %d name, shape or square average mismatch", i)
		}
		for _, v := range s.SquareAvg[i] {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v < 0 {
				return fmt.Errorf("autograd: invalid RMSprop square average %d", i)
			}
		}
		if s.Centered {
			if len(s.GradAvg[i]) != numel {
				return fmt.Errorf("autograd: RMSprop grad average %d has wrong size", i)
			}
			for _, v := range s.GradAvg[i] {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					return fmt.Errorf("autograd: invalid RMSprop grad average %d", i)
				}
			}
		}
		if s.Momentum > 0 {
			if len(s.MomentumBuf[i]) != numel {
				return fmt.Errorf("autograd: RMSprop momentum %d has wrong size", i)
			}
			for _, v := range s.MomentumBuf[i] {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					return fmt.Errorf("autograd: invalid RMSprop momentum %d", i)
				}
			}
		}
	}
	return nil
}

func (o *RMSprop) LoadState(s RMSpropState) error {
	if err := o.validateState(s); err != nil {
		return err
	}
	n := len(o.Params)
	o.LR, o.Alpha, o.Eps, o.WeightDecay, o.Momentum, o.Centered, o.StepCount = s.LR, s.Alpha, s.Eps, s.WeightDecay, s.Momentum, s.Centered, s.StepCount
	o.SquareAvg = make([][]float32, n)
	o.GradMomentum = make([][]float32, n)
	if s.Centered {
		o.GradAvg = make([][]float32, n)
	} else {
		o.GradAvg = nil
	}
	for i := 0; i < n; i++ {
		o.SquareAvg[i] = slices.Clone(s.SquareAvg[i])
		if s.Centered {
			o.GradAvg[i] = slices.Clone(s.GradAvg[i])
		}
		if s.Momentum > 0 {
			o.GradMomentum[i] = slices.Clone(s.MomentumBuf[i])
		}
	}
	return nil
}

func (o *RMSprop) Snapshot() (OptimizerSnapshot, error) {
	if o == nil {
		return OptimizerSnapshot{}, fmt.Errorf("autograd: nil RMSprop")
	}
	s, err := o.State()
	if err != nil {
		return OptimizerSnapshot{}, err
	}
	return OptimizerSnapshot{Version: 1, Kind: "rmsprop", RMSprop: &s}, nil
}

func (o *RMSprop) ValidateSnapshot(s OptimizerSnapshot) error {
	if o == nil {
		return fmt.Errorf("autograd: nil RMSprop")
	}
	if s.Version != 1 || s.Kind != "rmsprop" || s.RMSprop == nil || s.AdamW != nil || s.SGD != nil {
		return fmt.Errorf("autograd: incompatible RMSprop snapshot")
	}
	return o.validateState(*s.RMSprop)
}

func (o *RMSprop) LoadSnapshot(s OptimizerSnapshot) error {
	if err := o.ValidateSnapshot(s); err != nil {
		return err
	}
	return o.LoadState(*s.RMSprop)
}

func rmspropEntries(s RMSpropState) (map[string]safeTensorEntry, map[string]string, error) {
	entries := make(map[string]safeTensorEntry)
	for i := range s.SquareAvg {
		entries[fmt.Sprintf("square_avg.%d", i)] = safeTensorEntry{Values: s.SquareAvg[i], Shape: []int{len(s.SquareAvg[i])}}
	}
	if s.Centered {
		for i := range s.GradAvg {
			entries[fmt.Sprintf("grad_avg.%d", i)] = safeTensorEntry{Values: s.GradAvg[i], Shape: []int{len(s.GradAvg[i])}}
		}
	}
	if s.Momentum > 0 {
		for i := range s.MomentumBuf {
			entries[fmt.Sprintf("momentum.%d", i)] = safeTensorEntry{Values: s.MomentumBuf[i], Shape: []int{len(s.MomentumBuf[i])}}
		}
	}
	config := s
	config.SquareAvg, config.GradAvg, config.MomentumBuf = nil, nil, nil
	raw, err := json.Marshal(config)
	if err != nil {
		return nil, nil, err
	}
	return entries, map[string]string{"format": rmspropStateFormat, "version": "1", "step_count": strconv.Itoa(s.StepCount), "optimizer": string(raw)}, nil
}

func rmspropStateFromEntries(entries map[string]safeTensorEntry, metadata map[string]string) (RMSpropState, error) {
	var s RMSpropState
	if metadata["format"] != rmspropStateFormat || metadata["version"] != "1" {
		return s, fmt.Errorf("autograd: unsupported RMSprop state format")
	}
	if err := json.Unmarshal([]byte(metadata["optimizer"]), &s); err != nil {
		return s, err
	}
	step, err := strconv.Atoi(metadata["step_count"])
	if err != nil || step != s.StepCount || step < 0 || len(s.Shapes) != len(s.Names) {
		return s, fmt.Errorf("autograd: invalid RMSprop state metadata")
	}
	n := len(s.Names)
	s.SquareAvg = make([][]float32, n)
	if s.Centered {
		s.GradAvg = make([][]float32, n)
	} else {
		s.GradAvg = nil
	}
	if s.Momentum > 0 {
		s.MomentumBuf = make([][]float32, n)
	} else {
		s.MomentumBuf = nil
	}
	read := func(prefix string, i int) ([]float32, error) {
		entry, ok := entries[fmt.Sprintf("%s.%d", prefix, i)]
		if !ok || !slices.Equal(entry.Shape, []int{len(entry.Values)}) {
			return nil, fmt.Errorf("autograd: missing or invalid RMSprop state entry %s.%d", prefix, i)
		}
		return entry.Values, nil
	}
	expected := n
	for i := 0; i < n; i++ {
		v, err := read("square_avg", i)
		if err != nil {
			return s, err
		}
		s.SquareAvg[i] = v
		if s.Centered {
			v, err := read("grad_avg", i)
			if err != nil {
				return s, err
			}
			s.GradAvg[i] = v
			expected++
		}
		if s.Momentum > 0 {
			v, err := read("momentum", i)
			if err != nil {
				return s, err
			}
			s.MomentumBuf[i] = v
			expected++
		}
	}
	if len(entries) != expected {
		return s, fmt.Errorf("autograd: unexpected RMSprop state entries")
	}
	return s, nil
}

func (o *RMSprop) SaveSafeTensors(path string) error {
	s, err := o.State()
	if err != nil {
		return err
	}
	entries, metadata, err := rmspropEntries(s)
	if err != nil {
		return err
	}
	return writeSafetensors(path, entries, metadata)
}

func (o *RMSprop) LoadSafeTensors(path string) error {
	entries, metadata, err := readSafetensors(path)
	if err != nil {
		return err
	}
	s, err := rmspropStateFromEntries(entries, metadata)
	if err != nil {
		return err
	}
	return o.LoadState(s)
}

var _ Optimizer = (*RMSprop)(nil)
var _ CheckpointOptimizer = (*RMSprop)(nil)
