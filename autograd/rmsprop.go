package autograd

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

type RMSpropOptions struct {
	LR, Alpha, Eps, WeightDecay, Momentum float32
	Centered, Maximize                    bool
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
	Centered, Maximize                    bool
	SquareAvg                             [][]float32
	GradAvg                               [][]float32
	GradMomentum                          [][]float32
	squareAvgGPU                          []*cuda.Buffer
	gradAvgGPU                            []*cuda.Buffer
	gradMomentumGPU                       []*cuda.Buffer
	StepCount                             int
	closed                                bool
}

func allocRMSpropGPU(n int) (*cuda.Buffer, error) {
	b, err := cuda.Alloc(n * 4)
	if err != nil {
		return nil, err
	}
	if err := b.Memset(0, b.Size()); err != nil {
		b.Free()
		return nil, err
	}
	return b, nil
}

func validateRMSpropParams(params []Parameter) error {
	if err := checkTrainingDevices(params); err != nil {
		return err
	}
	seen := make(map[string]bool, len(params))
	for i, p := range params {
		if p.Value == nil {
			return fmt.Errorf("autograd: RMSprop needs parameter values")
		}
		if p.Name == "" || seen[p.Name] {
			return fmt.Errorf("autograd: RMSprop needs distinct named parameters")
		}
		seen[p.Name] = true
		if err := p.Value.checkOpen(); err != nil {
			return err
		}
		if p.Value.DType != Float32 || p.Value.Numel() < 0 || p.Value.Numel() > math.MaxInt32 || !p.Value.IsContiguous() {
			return fmt.Errorf("autograd: RMSprop requires contiguous float32 parameter leaves")
		}
		if p.Value.Device == tensor.CUDA && p.Value.Numel() > 0 && p.Value.buf == nil {
			return fmt.Errorf("autograd: RMSprop parameter %d has no CUDA buffer", i)
		}
		if p.Value.Device == tensor.CPU && len(p.Value.Data) != p.Value.Numel() {
			return fmt.Errorf("autograd: RMSprop parameter %d has invalid CPU data", i)
		}
	}
	return nil
}

func rmspropFreeGPU(lists ...[]*cuda.Buffer) {
	for _, list := range lists {
		for _, b := range list {
			if b != nil {
				b.Free()
			}
		}
	}
}

func NewRMSprop(params []Parameter, opts RMSpropOptions) *RMSprop {
	opts, err := normalizeRMSpropOptions(opts)
	if err != nil {
		panic(err)
	}
	if err := validateRMSpropParams(params); err != nil {
		panic(err)
	}
	o := &RMSprop{
		Params:          append([]Parameter(nil), params...),
		LR:              opts.LR,
		Alpha:           opts.Alpha,
		Eps:             opts.Eps,
		WeightDecay:     opts.WeightDecay,
		Momentum:        opts.Momentum,
		Centered:        opts.Centered,
		Maximize:        opts.Maximize,
		SquareAvg:       make([][]float32, len(params)),
		GradMomentum:    make([][]float32, len(params)),
		squareAvgGPU:    make([]*cuda.Buffer, len(params)),
		gradMomentumGPU: make([]*cuda.Buffer, len(params)),
	}
	if opts.Centered {
		o.GradAvg = make([][]float32, len(params))
		o.gradAvgGPU = make([]*cuda.Buffer, len(params))
	}
	ok := false
	defer func() {
		if !ok {
			rmspropFreeGPU(o.squareAvgGPU, o.gradAvgGPU, o.gradMomentumGPU)
		}
	}()
	for i, p := range params {
		n := p.Value.Numel()
		if p.Value.Device == tensor.CUDA {
			if n == 0 {
				continue
			}
			b, err := allocRMSpropGPU(n)
			if err != nil {
				panic(err)
			}
			o.squareAvgGPU[i] = b
			if opts.Centered {
				b, err := allocRMSpropGPU(n)
				if err != nil {
					panic(err)
				}
				o.gradAvgGPU[i] = b
			}
			if opts.Momentum > 0 {
				b, err := allocRMSpropGPU(n)
				if err != nil {
					panic(err)
				}
				o.gradMomentumGPU[i] = b
			}
			continue
		}
		o.SquareAvg[i] = make([]float32, n)
		if opts.Centered {
			o.GradAvg[i] = make([]float32, n)
		}
		if opts.Momentum > 0 {
			o.GradMomentum[i] = make([]float32, n)
		}
	}
	ok = true
	return o
}

func (o *RMSprop) LearningRate() float32 { return o.LR }

func (o *RMSprop) SetLearningRate(lr float32) {
	if err := validateLearningRate(lr); err != nil {
		panic(err)
	}
	o.LR = lr
}

func (o *RMSprop) validateStorage() error {
	n := len(o.Params)
	if len(o.SquareAvg) != n || len(o.GradMomentum) != n || len(o.squareAvgGPU) != n || len(o.gradMomentumGPU) != n {
		return fmt.Errorf("autograd: incomplete RMSprop state")
	}
	if o.Centered && (len(o.GradAvg) != n || len(o.gradAvgGPU) != n) {
		return fmt.Errorf("autograd: incomplete RMSprop grad average")
	}
	for i, p := range o.Params {
		if p.Value == nil {
			return fmt.Errorf("autograd: RMSprop parameter %d has no value", i)
		}
		numel := p.Value.Numel()
		switch p.Value.Device {
		case tensor.CUDA:
			if o.squareAvgGPU[i] == nil || o.squareAvgGPU[i].Size() != numel*4 {
				return fmt.Errorf("autograd: incomplete RMSprop square average %d", i)
			}
			if o.Centered && (o.gradAvgGPU[i] == nil || o.gradAvgGPU[i].Size() != numel*4) {
				return fmt.Errorf("autograd: incomplete RMSprop grad average %d", i)
			}
			if o.Momentum > 0 && (o.gradMomentumGPU[i] == nil || o.gradMomentumGPU[i].Size() != numel*4) {
				return fmt.Errorf("autograd: incomplete RMSprop momentum %d", i)
			}
		case tensor.CPU:
			if len(o.SquareAvg[i]) != numel {
				return fmt.Errorf("autograd: incomplete RMSprop square average %d", i)
			}
			if o.Centered && len(o.GradAvg[i]) != numel {
				return fmt.Errorf("autograd: incomplete RMSprop grad average %d", i)
			}
			if o.Momentum > 0 && len(o.GradMomentum[i]) != numel {
				return fmt.Errorf("autograd: incomplete RMSprop momentum %d", i)
			}
		default:
			return fmt.Errorf("autograd: RMSprop parameter %d must be a CPU or CUDA value", i)
		}
	}
	return nil
}

func (o *RMSprop) Step() {
	if o == nil || o.closed {
		panic("autograd: RMSprop is closed")
	}
	if err := validateRMSpropParams(o.Params); err != nil {
		panic(err)
	}
	if err := o.validateStorage(); err != nil {
		panic(err)
	}
	if o.StepCount >= math.MaxInt32 {
		panic("autograd: RMSprop step count overflow")
	}
	for _, p := range o.Params {
		v := p.Value
		if v.Device == tensor.CPU && v.Grad != nil && len(v.Grad) != v.Numel() ||
			v.Device == tensor.CUDA && v.gradBuf != nil && v.gradBuf.Size() != v.Numel()*4 {
			panic("autograd: RMSprop gradient shape mismatch")
		}
	}
	o.StepCount++
	alpha, eps, decay := o.Alpha, o.Eps, o.WeightDecay
	momentum, lr, centered, maximize := o.Momentum, o.LR, o.Centered, o.Maximize
	oneMinusAlpha := 1 - alpha
	params := [6]float32{alpha, oneMinusAlpha, decay, eps, lr, momentum}
	centeredFlag, maximizeFlag := int32(0), int32(0)
	if centered {
		centeredFlag = 1
	}
	if maximize {
		maximizeFlag = 1
	}
	for i, p := range o.Params {
		v := p.Value
		if v.Device == tensor.CUDA {
			if v.gradBuf == nil {
				continue
			}
			n := int32(v.Numel())
			pp, gp, sqp := ptr(v.buf), ptr(v.gradBuf), ptr(o.squareAvgGPU[i])
			var gap, bufp uintptr
			if centered {
				gap = ptr(o.gradAvgGPU[i])
			}
			if momentum > 0 {
				bufp = ptr(o.gradMomentumGPU[i])
			}
			extraLaunch("rmsprop_step", int(n), unsafe.Pointer(&pp), unsafe.Pointer(&gp), unsafe.Pointer(&sqp),
				unsafe.Pointer(&gap), unsafe.Pointer(&bufp), unsafe.Pointer(&n), unsafe.Pointer(&lr),
				unsafe.Pointer(&alpha), unsafe.Pointer(&eps), unsafe.Pointer(&decay), unsafe.Pointer(&momentum),
				unsafe.Pointer(&centeredFlag), unsafe.Pointer(&maximizeFlag))
			v.invalidateBF16()
			v.storage.version.Add(1)
			continue
		}
		g := v.Grad
		if len(g) == 0 {
			continue
		}
		data := v.Data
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
			if useCPUAVX2 && len(gs) >= 8 && !maximize {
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
				if maximize {
					grad = -grad
				}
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
		v.storage.version.Add(1)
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
	rmspropFreeGPU(o.squareAvgGPU, o.gradAvgGPU, o.gradMomentumGPU)
	o.SquareAvg, o.GradAvg, o.GradMomentum = nil, nil, nil
	o.squareAvgGPU, o.gradAvgGPU, o.gradMomentumGPU = nil, nil, nil
	o.closed = true
}

type RMSpropState struct {
	StepCount                             int
	Names                                 []string
	Shapes                                [][]int
	LR, Alpha, Eps, WeightDecay, Momentum float32
	Centered, Maximize                    bool
	SquareAvg                             [][]float32
	GradAvg                               [][]float32
	MomentumBuf                           [][]float32
}

const rmspropStateFormat = "gograd-rmsprop"

func (o *RMSprop) State() (RMSpropState, error) {
	if o == nil || o.closed {
		return RMSpropState{}, fmt.Errorf("autograd: RMSprop is closed")
	}
	if err := o.validateStorage(); err != nil {
		return RMSpropState{}, err
	}
	s := RMSpropState{
		StepCount:   o.StepCount,
		LR:          o.LR,
		Alpha:       o.Alpha,
		Eps:         o.Eps,
		WeightDecay: o.WeightDecay,
		Momentum:    o.Momentum,
		Centered:    o.Centered,
		Maximize:    o.Maximize,
	}
	readGPU := func(b *cuda.Buffer, n int) ([]float32, error) {
		out := make([]float32, n)
		if n > 0 {
			if err := b.CopyToHost(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), n*4)); err != nil {
				return nil, err
			}
		}
		return out, nil
	}
	for i, p := range o.Params {
		if p.Value == nil {
			return RMSpropState{}, fmt.Errorf("autograd: RMSprop parameter %d has no value", i)
		}
		s.Names = append(s.Names, p.Name)
		s.Shapes = append(s.Shapes, slices.Clone(p.Value.Shape))
		n := p.Value.Numel()
		if p.Value.Device == tensor.CUDA {
			if n == 0 {
				continue
			}
			sq, err := readGPU(o.squareAvgGPU[i], n)
			if err != nil {
				return RMSpropState{}, err
			}
			s.SquareAvg = append(s.SquareAvg, sq)
			if o.Centered {
				ga, err := readGPU(o.gradAvgGPU[i], n)
				if err != nil {
					return RMSpropState{}, err
				}
				s.GradAvg = append(s.GradAvg, ga)
			}
			if o.Momentum > 0 {
				buf, err := readGPU(o.gradMomentumGPU[i], n)
				if err != nil {
					return RMSpropState{}, err
				}
				s.MomentumBuf = append(s.MomentumBuf, buf)
			}
			continue
		}
		if len(o.SquareAvg[i]) != n {
			return RMSpropState{}, fmt.Errorf("autograd: incomplete RMSprop state")
		}
		s.SquareAvg = append(s.SquareAvg, slices.Clone(o.SquareAvg[i]))
		if o.Centered {
			if i >= len(o.GradAvg) || len(o.GradAvg[i]) != n {
				return RMSpropState{}, fmt.Errorf("autograd: incomplete RMSprop grad average %d", i)
			}
			s.GradAvg = append(s.GradAvg, slices.Clone(o.GradAvg[i]))
		}
		if o.Momentum > 0 {
			if i >= len(o.GradMomentum) || len(o.GradMomentum[i]) != n {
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
		if p.Value == nil || (p.Value.Device != tensor.CPU && p.Value.Device != tensor.CUDA) {
			return fmt.Errorf("autograd: RMSprop parameter %d must be a CPU or CUDA value", i)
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
	sqHost := make([][]float32, n)
	var gaHost, bufHost [][]float32
	if s.Centered {
		gaHost = make([][]float32, n)
	}
	if s.Momentum > 0 {
		bufHost = make([][]float32, n)
	}
	newSqGPU := make([]*cuda.Buffer, n)
	var newGaGPU, newBufGPU []*cuda.Buffer
	if s.Centered {
		newGaGPU = make([]*cuda.Buffer, n)
	}
	if s.Momentum > 0 {
		newBufGPU = make([]*cuda.Buffer, n)
	}
	upload := func(dst **cuda.Buffer, values []float32) error {
		b, err := cuda.Alloc(len(values) * 4)
		if err != nil {
			return err
		}
		if len(values) == 0 {
			*dst = b
			return nil
		}
		if err := b.CopyFromHost(floatBytes(values)); err != nil {
			b.Free()
			return err
		}
		*dst = b
		return nil
	}
	ok := false
	defer func() {
		if !ok {
			rmspropFreeGPU(newSqGPU, newGaGPU, newBufGPU)
		}
	}()
	for i, p := range o.Params {
		sqHost[i] = slices.Clone(s.SquareAvg[i])
		if s.Centered {
			gaHost[i] = slices.Clone(s.GradAvg[i])
		}
		if s.Momentum > 0 {
			bufHost[i] = slices.Clone(s.MomentumBuf[i])
		}
		if p.Value.Device == tensor.CUDA {
			if n == 0 {
				continue
			}
			if err := upload(&newSqGPU[i], sqHost[i]); err != nil {
				return err
			}
			if s.Centered {
				if err := upload(&newGaGPU[i], gaHost[i]); err != nil {
					return err
				}
			}
			if s.Momentum > 0 {
				if err := upload(&newBufGPU[i], bufHost[i]); err != nil {
					return err
				}
			}
		}
	}
	rmspropFreeGPU(o.squareAvgGPU, o.gradAvgGPU, o.gradMomentumGPU)
	o.LR, o.Alpha, o.Eps, o.WeightDecay, o.Momentum, o.Centered, o.Maximize, o.StepCount =
		s.LR, s.Alpha, s.Eps, s.WeightDecay, s.Momentum, s.Centered, s.Maximize, s.StepCount
	o.SquareAvg = make([][]float32, n)
	o.GradMomentum = make([][]float32, n)
	if s.Centered {
		o.GradAvg = make([][]float32, n)
	} else {
		o.GradAvg = nil
	}
	o.squareAvgGPU = newSqGPU
	if s.Centered {
		o.gradAvgGPU = newGaGPU
	} else {
		o.gradAvgGPU = nil
	}
	if s.Momentum > 0 {
		o.gradMomentumGPU = newBufGPU
	} else {
		o.gradMomentumGPU = make([]*cuda.Buffer, n)
	}
	for i, p := range o.Params {
		if p.Value.Device == tensor.CUDA {
			if n == 0 {
				continue
			}
			continue
		}
		o.SquareAvg[i] = sqHost[i]
		if s.Centered {
			o.GradAvg[i] = gaHost[i]
		}
		if s.Momentum > 0 {
			o.GradMomentum[i] = bufHost[i]
		}
	}
	ok = true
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
