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

type AdamOptions struct {
	LR, Beta1, Beta2, Eps, WeightDecay float32
	AMSGrad                            bool
}

func normalizeAdamOptions(o AdamOptions) (AdamOptions, error) {
	if o.Beta1 == 0 {
		o.Beta1 = .9
	}
	if o.Beta2 == 0 {
		o.Beta2 = .999
	}
	if o.Eps == 0 {
		o.Eps = 1e-8
	}
	for _, v := range []float32{o.LR, o.Beta1, o.Beta2, o.Eps, o.WeightDecay} {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return o, fmt.Errorf("autograd: invalid Adam configuration")
		}
	}
	if o.LR < 0 || o.WeightDecay < 0 || o.Eps <= 0 || o.Beta1 < 0 || o.Beta1 >= 1 || o.Beta2 < 0 || o.Beta2 >= 1 {
		return o, fmt.Errorf("autograd: invalid Adam configuration")
	}
	return o, nil
}

func validateAdamParams(params []Parameter) error {
	if err := checkTrainingDevices(params); err != nil {
		return err
	}
	seenNames := make(map[string]bool, len(params))
	seenStorage := make(map[*tensorStorage]bool, len(params))
	var device tensor.Device
	for i, p := range params {
		if p.Value == nil {
			return fmt.Errorf("autograd: Adam needs parameter values")
		}
		if p.Name == "" || seenNames[p.Name] {
			return fmt.Errorf("autograd: Adam needs distinct named parameters")
		}
		seenNames[p.Name] = true
		if err := p.Value.checkOpen(); err != nil {
			return err
		}
		v := p.Value
		if v.intermediate || v.ephemeral || !v.IsContiguous() || v.DType != Float32 || v.Numel() < 0 || v.Numel() > math.MaxInt32 || seenStorage[v.storage] {
			return fmt.Errorf("autograd: Adam requires distinct contiguous float32 leaves")
		}
		seenStorage[v.storage] = true
		if i == 0 {
			device = v.Device
		}
		if v.Device != device {
			return fmt.Errorf("autograd: Adam parameters must use one device")
		}
		switch v.Device {
		case tensor.CPU:
			if len(v.Data) != v.Numel() {
				return fmt.Errorf("autograd: Adam parameter %d has invalid CPU data", i)
			}
		case tensor.CUDA:
			if v.Numel() > 0 && v.buf == nil {
				return fmt.Errorf("autograd: Adam parameter %d has no CUDA buffer", i)
			}
		default:
			return fmt.Errorf("autograd: Adam parameter %d must be a CPU or CUDA value", i)
		}
	}
	return nil
}

type Adam struct {
	Params                             []Parameter
	LR, WeightDecay, Beta1, Beta2, Eps float32
	AMSGrad                            bool
	M, V, VMax                         [][]float32
	mGPU, vGPU, vmaxGPU                []*cuda.Buffer
	StepCount                          int
	steps                              []int
	closed                             bool
}

func NewAdam(params []Parameter, opts AdamOptions) *Adam {
	opts, err := normalizeAdamOptions(opts)
	if err != nil {
		panic(err)
	}
	if err := validateAdamParams(params); err != nil {
		panic(err)
	}
	o := &Adam{
		Params:      slices.Clone(params),
		LR:          opts.LR,
		WeightDecay: opts.WeightDecay,
		Beta1:       opts.Beta1,
		Beta2:       opts.Beta2,
		Eps:         opts.Eps,
		AMSGrad:     opts.AMSGrad,
		steps:       make([]int, len(params)),
	}
	if len(params) > 0 && params[0].Value.Device == tensor.CUDA {
		o.mGPU = make([]*cuda.Buffer, len(params))
		o.vGPU = make([]*cuda.Buffer, len(params))
		if opts.AMSGrad {
			o.vmaxGPU = make([]*cuda.Buffer, len(params))
		}
		free := func() {
			for _, b := range append(append(slices.Clone(o.mGPU), o.vGPU...), o.vmaxGPU...) {
				if b != nil {
					b.Free()
				}
			}
		}
		for i, p := range params {
			n := p.Value.Numel()
			if n == 0 {
				continue
			}
			alloc := func() *cuda.Buffer {
				b, err := cuda.Alloc(n * 4)
				if err != nil {
					free()
					panic(err)
				}
				if err := b.Memset(0, b.Size()); err != nil {
					b.Free()
					free()
					panic(err)
				}
				return b
			}
			o.mGPU[i], o.vGPU[i] = alloc(), alloc()
			if opts.AMSGrad {
				o.vmaxGPU[i] = alloc()
			}
		}
	} else {
		o.M = make([][]float32, len(params))
		o.V = make([][]float32, len(params))
		if opts.AMSGrad {
			o.VMax = make([][]float32, len(params))
		}
		for i, p := range params {
			n := p.Value.Numel()
			o.M[i] = make([]float32, n)
			o.V[i] = make([]float32, n)
			if opts.AMSGrad {
				o.VMax[i] = make([]float32, n)
			}
		}
	}
	return o
}

func (o *Adam) LearningRate() float32 { return o.LR }

func (o *Adam) SetLearningRate(lr float32) {
	if err := validateLearningRate(lr); err != nil {
		panic(err)
	}
	o.LR = lr
}

func (o *Adam) validateStorage() error {
	if o == nil {
		return fmt.Errorf("autograd: nil Adam")
	}
	if len(o.Params) == 0 {
		return nil
	}
	if o.Params[0].Value.Device == tensor.CUDA {
		n := len(o.Params)
		if len(o.mGPU) != n || len(o.vGPU) != n || (o.AMSGrad && len(o.vmaxGPU) != n) {
			return fmt.Errorf("autograd: incomplete Adam CUDA storage")
		}
		for i, p := range o.Params {
			numel := p.Value.Numel()
			if numel == 0 {
				continue
			}
			if o.mGPU[i] == nil || o.mGPU[i].Size() != numel*4 || o.vGPU[i] == nil || o.vGPU[i].Size() != numel*4 ||
				(o.AMSGrad && (o.vmaxGPU[i] == nil || o.vmaxGPU[i].Size() != numel*4)) {
				return fmt.Errorf("autograd: incomplete Adam CUDA storage %d", i)
			}
		}
		return nil
	}
	n := len(o.Params)
	if len(o.M) != n || len(o.V) != n || (o.AMSGrad && len(o.VMax) != n) {
		return fmt.Errorf("autograd: incomplete Adam host storage")
	}
	for i, p := range o.Params {
		numel := p.Value.Numel()
		if len(o.M[i]) != numel || len(o.V[i]) != numel || (o.AMSGrad && len(o.VMax[i]) != numel) {
			return fmt.Errorf("autograd: incomplete Adam host storage %d", i)
		}
	}
	return nil
}

func adamBiasCorrections(beta1, beta2 float32, step int) (float32, float32) {
	return float32(1 - math.Pow(float64(beta1), float64(step))),
		float32(1 - math.Pow(float64(beta2), float64(step)))
}

func (o *Adam) Step() {
	if o == nil || o.closed {
		panic("autograd: Adam is closed")
	}
	if err := validateAdamParams(o.Params); err != nil {
		panic(err)
	}
	if err := o.validateStorage(); err != nil {
		panic(err)
	}
	if o.StepCount >= math.MaxInt32 {
		panic("autograd: Adam step count overflow")
	}
	for _, p := range o.Params {
		v := p.Value
		if v.Device == tensor.CPU && v.Grad != nil && len(v.Grad) != v.Numel() ||
			v.Device == tensor.CUDA && v.gradBuf != nil && v.gradBuf.Size() != v.Numel()*4 {
			panic("autograd: Adam gradient shape mismatch")
		}
	}
	o.StepCount++
	lr, decay, eps := o.LR, o.WeightDecay, o.Eps
	b1, b2 := o.Beta1, o.Beta2
	oneMinusB1, oneMinusB2 := 1-b1, 1-b2
	amsgrad := o.AMSGrad
	for index, p := range o.Params {
		v := p.Value
		if v.Device == tensor.CUDA {
			if v.gradBuf == nil {
				continue
			}
			o.steps[index]++
			if v.Numel() == 0 {
				continue
			}
			step := o.steps[index]
			bc1, bc2 := adamBiasCorrections(b1, b2, step)
			var vmaxPtr uintptr
			if amsgrad {
				vmaxPtr = ptr(o.vmaxGPU[index])
			}
			pPtr, gPtr, mPtr, vPtr := ptr(v.buf), ptr(v.gradBuf), ptr(o.mGPU[index]), ptr(o.vGPU[index])
			n32 := int32(v.Numel())
			ams := int32(0)
			if amsgrad {
				ams = 1
			}
			adamLaunch("adam_step", v.Numel(), unsafe.Pointer(&pPtr), unsafe.Pointer(&gPtr), unsafe.Pointer(&mPtr),
				unsafe.Pointer(&vPtr), unsafe.Pointer(&vmaxPtr), unsafe.Pointer(&n32), unsafe.Pointer(&lr),
				unsafe.Pointer(&b1), unsafe.Pointer(&b2), unsafe.Pointer(&eps), unsafe.Pointer(&decay),
				unsafe.Pointer(&bc1), unsafe.Pointer(&bc2), unsafe.Pointer(&ams))
			v.invalidateBF16()
			v.storage.version.Add(1)
			continue
		}
		if v.Grad == nil {
			continue
		}
		o.steps[index]++
		if len(v.Grad) == 0 {
			continue
		}
		step := o.steps[index]
		bc1, bc2 := adamBiasCorrections(b1, b2, step)
		stepSize := lr / bc1
		bc2Sqrt := float32(math.Sqrt(float64(bc2)))
		data, grad := v.Data, v.Grad
		m, sq := o.M[index], o.V[index]
		var vmax []float32
		if amsgrad {
			vmax = o.VMax[index]
		}
		parallelFor(len(grad), func(start, end int) {
			ps, gs := data[start:end], grad[start:end]
			ms, vs := m[start:end], sq[start:end]
			if amsgrad {
				vms := vmax[start:end]
				for i := range gs {
					g := gs[i] + decay*ps[i]
					mi := b1*ms[i] + oneMinusB1*g
					vi := b2*vs[i] + oneMinusB2*g*g
					ms[i], vs[i] = mi, vi
					if vi > vms[i] {
						vms[i] = vi
					}
					denom := float32(math.Sqrt(float64(vms[i])))/bc2Sqrt + eps
					ps[i] -= stepSize * mi / denom
				}
				return
			}
			for i := range gs {
				g := gs[i] + decay*ps[i]
				mi := b1*ms[i] + oneMinusB1*g
				vi := b2*vs[i] + oneMinusB2*g*g
				ms[i], vs[i] = mi, vi
				denom := float32(math.Sqrt(float64(vi)))/bc2Sqrt + eps
				ps[i] -= stepSize * mi / denom
			}
		})
		v.storage.version.Add(1)
	}
}

func (o *Adam) ZeroGrad() {
	if o == nil {
		return
	}
	for _, p := range o.Params {
		p.Value.ZeroGrad()
	}
}

func (o *Adam) Close() {
	if o == nil || o.closed {
		return
	}
	for _, b := range append(append(slices.Clone(o.mGPU), o.vGPU...), o.vmaxGPU...) {
		if b != nil {
			b.Free()
		}
	}
	o.mGPU, o.vGPU, o.vmaxGPU = nil, nil, nil
	o.M, o.V, o.VMax = nil, nil, nil
	o.steps = nil
	o.closed = true
}

func (o *Adam) State() (OptimizerState, error) {
	if o == nil || o.closed {
		return OptimizerState{}, fmt.Errorf("autograd: Adam is closed")
	}
	if err := o.validateStorage(); err != nil {
		return OptimizerState{}, err
	}
	s := OptimizerState{
		StepCount:   o.StepCount,
		Moments:     make([]AdamWState, len(o.Params)),
		Names:       make([]string, len(o.Params)),
		Shapes:      make([][]int, len(o.Params)),
		LR:          o.LR,
		WeightDecay: o.WeightDecay,
		Beta1:       o.Beta1,
		Beta2:       o.Beta2,
		Eps:         o.Eps,
		AMSGrad:     o.AMSGrad,
		ParamSteps:  slices.Clone(o.steps),
	}
	for i, p := range o.Params {
		s.Names[i] = p.Name
		s.Shapes[i] = slices.Clone(p.Value.Shape)
	}
	readGPU := func(b *cuda.Buffer, n int) ([]float32, error) {
		out := make([]float32, n)
		if n > 0 {
			if b == nil {
				return nil, fmt.Errorf("autograd: missing Adam CUDA buffer")
			}
			if err := b.CopyToHost(floatBytes(out)); err != nil {
				return nil, err
			}
		}
		return out, nil
	}
	if len(o.Params) > 0 && o.Params[0].Value.Device == tensor.CUDA {
		for i, p := range o.Params {
			n := p.Value.Numel()
			m, err := readGPU(o.mGPU[i], n)
			if err != nil {
				return OptimizerState{}, err
			}
			v, err := readGPU(o.vGPU[i], n)
			if err != nil {
				return OptimizerState{}, err
			}
			s.Moments[i] = AdamWState{M: m, V: v}
			if o.AMSGrad {
				vmax, err := readGPU(o.vmaxGPU[i], n)
				if err != nil {
					return OptimizerState{}, err
				}
				s.Moments[i].VMax = vmax
			}
		}
		return s, nil
	}
	for i := range o.Params {
		s.Moments[i] = AdamWState{M: slices.Clone(o.M[i]), V: slices.Clone(o.V[i])}
		if o.AMSGrad {
			s.Moments[i].VMax = slices.Clone(o.VMax[i])
		}
	}
	return s, nil
}

func (o *Adam) validateState(s OptimizerState) error {
	if o == nil || o.closed {
		return fmt.Errorf("autograd: Adam is closed")
	}
	if err := o.validateStorage(); err != nil {
		return err
	}
	for _, value := range []float32{s.LR, s.WeightDecay, s.Beta1, s.Beta2, s.Eps} {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return fmt.Errorf("autograd: non-finite Adam configuration")
		}
	}
	if s.LR < 0 || s.WeightDecay < 0 || s.Eps <= 0 || s.Beta1 < 0 || s.Beta1 >= 1 || s.Beta2 < 0 || s.Beta2 >= 1 {
		return fmt.Errorf("autograd: invalid Adam configuration")
	}
	n := len(o.Params)
	if s.StepCount < 0 || s.StepCount > math.MaxInt32 || len(s.Moments) != n || len(s.Names) != n || len(s.Shapes) != n {
		return fmt.Errorf("autograd: invalid Adam state count")
	}
	if len(s.ParamSteps) != 0 && len(s.ParamSteps) != n {
		return fmt.Errorf("autograd: invalid Adam parameter step count")
	}
	if len(s.Groups) != 0 {
		return fmt.Errorf("autograd: unexpected Adam parameter groups")
	}
	for i, p := range o.Params {
		numel := p.Value.Numel()
		if s.Names[i] != p.Name || !slices.Equal(s.Shapes[i], p.Value.Shape) ||
			len(s.Moments[i].M) != numel || len(s.Moments[i].V) != numel {
			return fmt.Errorf("autograd: Adam parameter %d name, shape or moment mismatch", i)
		}
		if len(s.ParamSteps) == n && (s.ParamSteps[i] < 0 || s.ParamSteps[i] > s.StepCount) {
			return fmt.Errorf("autograd: invalid Adam parameter step %d", i)
		}
		for j, m := range s.Moments[i].M {
			v := s.Moments[i].V[j]
			if math.IsNaN(float64(m)) || math.IsInf(float64(m), 0) || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v < 0 {
				return fmt.Errorf("autograd: invalid Adam moment %d/%d", i, j)
			}
		}
		if s.AMSGrad {
			if len(s.Moments[i].VMax) != numel {
				return fmt.Errorf("autograd: Adam parameter %d has invalid AMSGrad state", i)
			}
			for _, v := range s.Moments[i].VMax {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v < 0 {
					return fmt.Errorf("autograd: invalid Adam AMSGrad moment %d", i)
				}
			}
		} else if len(s.Moments[i].VMax) != 0 {
			return fmt.Errorf("autograd: unexpected Adam AMSGrad state %d", i)
		}
	}
	return nil
}

func (o *Adam) LoadState(s OptimizerState) error {
	if err := o.validateState(s); err != nil {
		return err
	}
	n := len(o.Params)
	steps := s.ParamSteps
	if len(steps) == 0 {
		steps = make([]int, n)
		for i := range steps {
			steps[i] = s.StepCount
		}
	} else {
		steps = slices.Clone(steps)
	}
	if len(o.Params) > 0 && o.Params[0].Value.Device == tensor.CUDA {
		if s.AMSGrad && len(o.vmaxGPU) != n {
			o.vmaxGPU = make([]*cuda.Buffer, n)
			for i, p := range o.Params {
				if p.Value.Numel() == 0 {
					continue
				}
				b, err := cuda.Alloc(p.Value.Numel() * 4)
				if err != nil {
					for _, old := range o.vmaxGPU {
						if old != nil {
							old.Free()
						}
					}
					o.vmaxGPU = nil
					return err
				}
				o.vmaxGPU[i] = b
			}
		} else if !s.AMSGrad && len(o.vmaxGPU) > 0 {
			for _, b := range o.vmaxGPU {
				if b != nil {
					b.Free()
				}
			}
			o.vmaxGPU = nil
		}
		for i, p := range o.Params {
			numel := p.Value.Numel()
			if numel == 0 {
				continue
			}
			if err := o.mGPU[i].CopyFromHost(floatBytes(s.Moments[i].M)); err != nil {
				return err
			}
			if err := o.vGPU[i].CopyFromHost(floatBytes(s.Moments[i].V)); err != nil {
				return err
			}
			if s.AMSGrad {
				if err := o.vmaxGPU[i].CopyFromHost(floatBytes(s.Moments[i].VMax)); err != nil {
					return err
				}
			}
		}
	} else {
		if s.AMSGrad && len(o.VMax) != n {
			o.VMax = make([][]float32, n)
			for i, p := range o.Params {
				o.VMax[i] = make([]float32, p.Value.Numel())
			}
		} else if !s.AMSGrad {
			o.VMax = nil
		}
		for i, p := range o.Params {
			numel := p.Value.Numel()
			if len(o.M[i]) != numel {
				o.M[i] = make([]float32, numel)
			}
			if len(o.V[i]) != numel {
				o.V[i] = make([]float32, numel)
			}
			copy(o.M[i], s.Moments[i].M)
			copy(o.V[i], s.Moments[i].V)
			if s.AMSGrad {
				if len(o.VMax[i]) != numel {
					o.VMax[i] = make([]float32, numel)
				}
				copy(o.VMax[i], s.Moments[i].VMax)
			}
		}
	}
	o.LR, o.WeightDecay, o.Beta1, o.Beta2, o.Eps = s.LR, s.WeightDecay, s.Beta1, s.Beta2, s.Eps
	o.AMSGrad, o.StepCount, o.steps = s.AMSGrad, s.StepCount, steps
	return nil
}

func (o *Adam) Snapshot() (OptimizerSnapshot, error) {
	if o == nil {
		return OptimizerSnapshot{}, fmt.Errorf("autograd: nil Adam")
	}
	state, err := o.State()
	if err != nil {
		return OptimizerSnapshot{}, err
	}
	return OptimizerSnapshot{Version: 1, Kind: OptimizerKindAdam, AdamW: &state}, nil
}

func (o *Adam) ValidateSnapshot(s OptimizerSnapshot) error {
	if o == nil {
		return fmt.Errorf("autograd: nil Adam")
	}
	if s.Version != 1 || s.Kind != OptimizerKindAdam || s.AdamW == nil || s.SGD != nil || s.RMSprop != nil {
		return fmt.Errorf("autograd: incompatible Adam snapshot")
	}
	return o.validateState(*s.AdamW)
}

func (o *Adam) LoadSnapshot(s OptimizerSnapshot) error {
	if err := o.ValidateSnapshot(s); err != nil {
		return err
	}
	return o.LoadState(*s.AdamW)
}

func (o *Adam) RestoreSnapshot(s OptimizerSnapshot) error { return o.LoadSnapshot(s) }

const adamStateFormat = "gograd-adam"

func adamEntries(state OptimizerState) (map[string]safeTensorEntry, map[string]string, error) {
	entries := make(map[string]safeTensorEntry, len(state.Moments)*3)
	for i, moment := range state.Moments {
		entries[fmt.Sprintf("m.%d", i)] = safeTensorEntry{Values: moment.M, Shape: []int{len(moment.M)}}
		entries[fmt.Sprintf("v.%d", i)] = safeTensorEntry{Values: moment.V, Shape: []int{len(moment.V)}}
		if state.AMSGrad {
			entries[fmt.Sprintf("vmax.%d", i)] = safeTensorEntry{Values: moment.VMax, Shape: []int{len(moment.VMax)}}
		}
	}
	config := state
	config.Moments = nil
	raw, err := json.Marshal(config)
	if err != nil {
		return nil, nil, err
	}
	metadata := map[string]string{
		"format":     adamStateFormat,
		"version":    "1",
		"step_count": strconv.Itoa(state.StepCount),
		"optimizer":  string(raw),
	}
	return entries, metadata, nil
}

func adamStateFromEntries(entries map[string]safeTensorEntry, metadata map[string]string, count int) (OptimizerState, error) {
	var state OptimizerState
	if metadata["format"] != adamStateFormat || metadata["version"] != "1" {
		return state, fmt.Errorf("autograd: unsupported Adam state format")
	}
	step, err := strconv.Atoi(metadata["step_count"])
	if err != nil || step < 0 {
		return state, fmt.Errorf("autograd: invalid Adam step count")
	}
	if err := json.Unmarshal([]byte(metadata["optimizer"]), &state); err != nil {
		return state, fmt.Errorf("autograd: invalid Adam configuration: %w", err)
	}
	if state.StepCount != step || len(state.Names) != count || len(state.Shapes) != count {
		return state, fmt.Errorf("autograd: Adam state count or step mismatch")
	}
	state.Moments = make([]AdamWState, count)
	expected := count * 2
	for i := 0; i < count; i++ {
		read := func(prefix string) ([]float32, error) {
			entry, ok := entries[fmt.Sprintf("%s.%d", prefix, i)]
			if !ok || !slices.Equal(entry.Shape, []int{len(entry.Values)}) {
				return nil, fmt.Errorf("autograd: missing or invalid Adam state entry %s.%d", prefix, i)
			}
			return entry.Values, nil
		}
		m, err := read("m")
		if err != nil {
			return state, err
		}
		v, err := read("v")
		if err != nil {
			return state, err
		}
		state.Moments[i] = AdamWState{M: m, V: v}
		if state.AMSGrad {
			vmax, err := read("vmax")
			if err != nil {
				return state, err
			}
			state.Moments[i].VMax = vmax
			expected++
		}
	}
	if len(entries) != expected {
		return state, fmt.Errorf("autograd: unexpected Adam state entries")
	}
	return state, nil
}

func (o *Adam) SaveSafeTensors(path string) error {
	state, err := o.State()
	if err != nil {
		return err
	}
	entries, metadata, err := adamEntries(state)
	if err != nil {
		return err
	}
	return writeSafetensors(path, entries, metadata)
}

func (o *Adam) LoadSafeTensors(path string) error {
	entries, metadata, err := readSafetensors(path)
	if err != nil {
		return err
	}
	state, err := adamStateFromEntries(entries, metadata, len(o.Params))
	if err != nil {
		return err
	}
	return o.LoadState(state)
}

const adamSource = `
extern "C" __global__ void adam_step(float* p,const float* g,float* m,float* v,float* vmax,int n,
 float lr,float beta1,float beta2,float eps,float decay,float bc1,float bc2,int amsgrad) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float grad=g[i]+decay*p[i];
 float mi=beta1*m[i]+(1.0f-beta1)*grad;
 float vi=beta2*v[i]+(1.0f-beta2)*grad*grad;
 m[i]=mi;v[i]=vi;
 float dv=vi;
 if(amsgrad){
  if(vmax[i]>vi){dv=vmax[i];}else{vmax[i]=vi;}
 }
 float denom=sqrtf(dv)/sqrtf(bc2)+eps;
 p[i]-=(lr/bc1)*mi/denom;
}
`

var adamKernelCache cuda.KernelCache

func adamLaunch(name string, n int, args ...unsafe.Pointer) {
	if n <= 0 {
		return
	}
	functions, err := adamKernelCache.Get(adamSource, "adam_step")
	if err != nil {
		panic(err)
	}
	timedGPU(name, func() error {
		return functions["adam_step"].Launch([3]int{(n + 255) / 256, 1, 1}, [3]int{256, 1, 1}, 0, nil, args)
	})
}

var _ Optimizer = (*Adam)(nil)
var _ CheckpointOptimizer = (*Adam)(nil)
