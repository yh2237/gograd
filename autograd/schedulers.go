package autograd

import (
	"encoding/json"
	"fmt"
	"math"
)

// SchedulerState is a portable snapshot of a learning-rate scheduler.
type SchedulerState struct {
	Kind           string  `json:"kind,omitempty"`
	StepCount      int     `json:"step_count,omitempty"`
	MaxLR          float64 `json:"max_lr,omitempty"`
	PctStart       float64 `json:"pct_start,omitempty"`
	DivFactor      float64 `json:"div_factor,omitempty"`
	FinalDivFactor float64 `json:"final_div_factor,omitempty"`
	Total          int     `json:"total,omitempty"`
}

// OneCycle warms up linearly and then anneals along a cosine curve.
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

func (c *OneCycle) State() SchedulerState {
	return SchedulerState{
		Kind:           "onecycle",
		StepCount:      c.StepCount,
		MaxLR:          c.MaxLR,
		PctStart:       c.PctStart,
		DivFactor:      c.DivFactor,
		FinalDivFactor: c.FinalDivFactor,
		Total:          c.Total,
	}
}

func (c *OneCycle) LoadState(s SchedulerState) error {
	if s.Kind != "" && s.Kind != "onecycle" {
		return fmt.Errorf("autograd: incompatible scheduler state %q", s.Kind)
	}
	for _, v := range []float64{s.MaxLR, s.PctStart, s.DivFactor, s.FinalDivFactor} {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("autograd: non-finite OneCycle state")
		}
	}
	if s.Total < 2 || s.StepCount < 0 || s.StepCount > s.Total || s.MaxLR <= 0 ||
		s.PctStart <= 0 || s.PctStart >= 1 || s.DivFactor <= 0 || s.FinalDivFactor <= 0 {
		return fmt.Errorf("autograd: invalid OneCycle state")
	}
	c.StepCount, c.MaxLR, c.PctStart, c.DivFactor, c.FinalDivFactor, c.Total =
		s.StepCount, s.MaxLR, s.PctStart, s.DivFactor, s.FinalDivFactor, s.Total
	return nil
}

// OneCycleLR adapts OneCycle to the LRScheduler interface.
type OneCycleLR struct {
	OneCycle
}

func NewOneCycleLR(opt Optimizer, maxLR float64, total int, pctStart float64) *OneCycleLR {
	s := &OneCycleLR{OneCycle: *NewOneCycle(maxLR, total, pctStart)}
	if opt != nil {
		opt.SetLearningRate(float32(s.LR()))
	}
	return s
}

func (s *OneCycleLR) Step(o Optimizer) {
	s.StepCount++
	if o != nil {
		o.SetLearningRate(float32(s.LR()))
	}
}

// LRScheduler adjusts an Optimizer's learning rate each step.
type LRScheduler interface {
	LR() float64
	Step(o Optimizer)
}

// CosineAnnealingLR linearly warms up for WarmupSteps (if > 0) and then decays
// from BaseLR to MinLR following a half-cosine curve over TotalSteps.
type CosineAnnealingLR struct {
	BaseLR, MinLR           float64
	TotalSteps, WarmupSteps int
	StepCount               int
}

func NewCosineAnnealingLR(baseLR, minLR float64, totalSteps, warmupSteps int) *CosineAnnealingLR {
	if totalSteps < 1 || warmupSteps < 0 || warmupSteps >= totalSteps || baseLR <= 0 || minLR < 0 || minLR > baseLR ||
		math.IsNaN(baseLR) || math.IsInf(baseLR, 0) || math.IsNaN(minLR) || math.IsInf(minLR, 0) {
		panic("autograd: invalid CosineAnnealingLR configuration")
	}
	return &CosineAnnealingLR{BaseLR: baseLR, MinLR: minLR, TotalSteps: totalSteps, WarmupSteps: warmupSteps}
}

func (c *CosineAnnealingLR) LR() float64 {
	if c.WarmupSteps > 0 && c.StepCount < c.WarmupSteps {
		return c.BaseLR * float64(c.StepCount+1) / float64(c.WarmupSteps)
	}
	decaySteps := c.TotalSteps - c.WarmupSteps
	progress := float64(c.StepCount-c.WarmupSteps) / float64(max(1, decaySteps))
	if progress > 1 {
		progress = 1
	}
	return c.MinLR + 0.5*(c.BaseLR-c.MinLR)*(1+math.Cos(math.Pi*progress))
}

func (c *CosineAnnealingLR) Step(o Optimizer) {
	c.StepCount++
	o.SetLearningRate(float32(c.LR()))
}

// StepLR multiplies the learning rate by Gamma every StepSize steps.
type StepLR struct {
	BaseLR, Gamma       float64
	StepSize, StepCount int
}

func NewStepLR(baseLR, gamma float64, stepSize int) *StepLR {
	if stepSize < 1 || baseLR <= 0 || gamma <= 0 || math.IsNaN(baseLR) || math.IsInf(baseLR, 0) || math.IsNaN(gamma) || math.IsInf(gamma, 0) {
		panic("autograd: invalid StepLR configuration")
	}
	return &StepLR{BaseLR: baseLR, Gamma: gamma, StepSize: stepSize}
}

func (s *StepLR) LR() float64 {
	return s.BaseLR * math.Pow(s.Gamma, float64(s.StepCount/s.StepSize))
}

func (s *StepLR) Step(o Optimizer) {
	s.StepCount++
	o.SetLearningRate(float32(s.LR()))
}

// ExponentialLR multiplies the learning rate by Gamma on every step.
type ExponentialLR struct {
	BaseLR, Gamma float64
	StepCount     int
}

func NewExponentialLR(baseLR, gamma float64) *ExponentialLR {
	if baseLR <= 0 || gamma <= 0 || math.IsNaN(baseLR) || math.IsInf(baseLR, 0) || math.IsNaN(gamma) || math.IsInf(gamma, 0) {
		panic("autograd: invalid ExponentialLR configuration")
	}
	return &ExponentialLR{BaseLR: baseLR, Gamma: gamma}
}

func (e *ExponentialLR) LR() float64 {
	return e.BaseLR * math.Pow(e.Gamma, float64(e.StepCount))
}

func (e *ExponentialLR) Step(o Optimizer) {
	e.StepCount++
	o.SetLearningRate(float32(e.LR()))
}

// LinearLR linearly interpolates from StartLR to EndLR over TotalSteps.
type LinearLR struct {
	StartLR, EndLR        float64
	TotalSteps, StepCount int
}

func NewLinearLR(startLR, endLR float64, totalSteps int) *LinearLR {
	if totalSteps < 1 || startLR < 0 || endLR < 0 || math.IsNaN(startLR) || math.IsInf(startLR, 0) || math.IsNaN(endLR) || math.IsInf(endLR, 0) {
		panic("autograd: invalid LinearLR configuration")
	}
	return &LinearLR{StartLR: startLR, EndLR: endLR, TotalSteps: totalSteps}
}

func (l *LinearLR) LR() float64 {
	p := float64(l.StepCount) / float64(l.TotalSteps)
	if p > 1 {
		p = 1
	}
	return l.StartLR + (l.EndLR-l.StartLR)*p
}

func (l *LinearLR) Step(o Optimizer) {
	l.StepCount++
	o.SetLearningRate(float32(l.LR()))
}

// SequentialLR switches between child schedulers at ascending milestone steps.
type SequentialLR struct {
	Schedulers []LRScheduler
	Milestones []int
	StepCount  int
}

func NewSequentialLR(schedulers []LRScheduler, milestones []int) *SequentialLR {
	if len(schedulers) == 0 || len(milestones) != len(schedulers)-1 {
		panic("autograd: SequentialLR requires len(milestones) == len(schedulers)-1")
	}
	for i, m := range milestones {
		if m < 1 || (i > 0 && m <= milestones[i-1]) {
			panic("autograd: SequentialLR milestones must be strictly increasing positive integers")
		}
	}
	return &SequentialLR{
		Schedulers: append([]LRScheduler(nil), schedulers...),
		Milestones: append([]int(nil), milestones...),
	}
}

func (s *SequentialLR) activeIndex() int {
	idx := 0
	for _, m := range s.Milestones {
		if s.StepCount >= m {
			idx++
		}
	}
	return idx
}

func (s *SequentialLR) LR() float64 {
	return s.Schedulers[s.activeIndex()].LR()
}

func (s *SequentialLR) Step(o Optimizer) {
	s.StepCount++
	s.Schedulers[s.activeIndex()].Step(o)
}

type serializedLRScheduler struct {
	Type  string          `json:"type"`
	State json.RawMessage `json:"state"`
}

type sequentialLRJSON struct {
	Schedulers []serializedLRScheduler `json:"schedulers"`
	Milestones []int                   `json:"milestones"`
	StepCount  int                     `json:"step_count"`
}

func marshalLRScheduler(s LRScheduler) (serializedLRScheduler, error) {
	var typ string
	switch s.(type) {
	case *CosineAnnealingLR:
		typ = "cosine"
	case *StepLR:
		typ = "step"
	case *ExponentialLR:
		typ = "exponential"
	case *LinearLR:
		typ = "linear"
	case *MultiStepLR:
		typ = "multistep"
	case *CosineAnnealingWarmRestarts:
		typ = "cosine_restarts"
	case *SequentialLR:
		typ = "sequential"
	case *OneCycle:
		typ = "onecycle"
	case *OneCycleLR:
		typ = "onecycle_lr"
	default:
		return serializedLRScheduler{}, fmt.Errorf("autograd: unsupported LRScheduler type %T for JSON", s)
	}
	raw, err := json.Marshal(s)
	if err != nil {
		return serializedLRScheduler{}, err
	}
	return serializedLRScheduler{Type: typ, State: raw}, nil
}

func unmarshalLRScheduler(entry serializedLRScheduler) (LRScheduler, error) {
	var target LRScheduler
	switch entry.Type {
	case "cosine":
		target = &CosineAnnealingLR{}
	case "step":
		target = &StepLR{}
	case "exponential":
		target = &ExponentialLR{}
	case "linear":
		target = &LinearLR{}
	case "multistep":
		target = &MultiStepLR{}
	case "cosine_restarts":
		target = &CosineAnnealingWarmRestarts{}
	case "sequential":
		target = &SequentialLR{}
	case "onecycle":
		target = &OneCycle{}
	case "onecycle_lr":
		target = &OneCycleLR{}
	default:
		return nil, fmt.Errorf("autograd: unknown LRScheduler type %q", entry.Type)
	}
	if err := json.Unmarshal(entry.State, target); err != nil {
		return nil, err
	}
	return target, nil
}

func (s *SequentialLR) MarshalJSON() ([]byte, error) {
	out := sequentialLRJSON{
		Schedulers: make([]serializedLRScheduler, len(s.Schedulers)),
		Milestones: append([]int(nil), s.Milestones...),
		StepCount:  s.StepCount,
	}
	for i, child := range s.Schedulers {
		enc, err := marshalLRScheduler(child)
		if err != nil {
			return nil, err
		}
		out.Schedulers[i] = enc
	}
	return json.Marshal(out)
}

func (s *SequentialLR) UnmarshalJSON(data []byte) error {
	var in sequentialLRJSON
	if err := json.Unmarshal(data, &in); err != nil {
		return err
	}
	if len(in.Schedulers) == 0 || len(in.Milestones) != len(in.Schedulers)-1 {
		return fmt.Errorf("autograd: invalid SequentialLR JSON")
	}
	for i, m := range in.Milestones {
		if m < 1 || (i > 0 && m <= in.Milestones[i-1]) {
			return fmt.Errorf("autograd: invalid SequentialLR milestones")
		}
	}
	children := make([]LRScheduler, len(in.Schedulers))
	for i, entry := range in.Schedulers {
		child, err := unmarshalLRScheduler(entry)
		if err != nil {
			return err
		}
		children[i] = child
	}
	s.Schedulers = children
	s.Milestones = in.Milestones
	s.StepCount = in.StepCount
	return nil
}

// MultiStepLR multiplies the learning rate by Gamma each time StepCount
// reaches one of Milestones.
type MultiStepLR struct {
	BaseLR     float32
	Gamma      float32
	Milestones []int
	StepCount  int
}

func NewMultiStepLR(baseLR float32, milestones []int, gamma float32) *MultiStepLR {
	if baseLR <= 0 || gamma <= 0 || math.IsNaN(float64(baseLR)) || math.IsInf(float64(baseLR), 0) || math.IsNaN(float64(gamma)) || math.IsInf(float64(gamma), 0) {
		panic("autograd: invalid MultiStepLR configuration")
	}
	for i, m := range milestones {
		if m < 1 || (i > 0 && m <= milestones[i-1]) {
			panic("autograd: MultiStepLR milestones must be strictly increasing positive integers")
		}
	}
	return &MultiStepLR{
		BaseLR:     baseLR,
		Gamma:      gamma,
		Milestones: append([]int(nil), milestones...),
	}
}

func (m *MultiStepLR) LR() float64 {
	decays := 0
	for _, milestone := range m.Milestones {
		if m.StepCount >= milestone {
			decays++
		}
	}
	return float64(m.BaseLR) * math.Pow(float64(m.Gamma), float64(decays))
}

func (m *MultiStepLR) Step(o Optimizer) {
	m.StepCount++
	o.SetLearningRate(float32(m.LR()))
}

// ReduceLROnPlateau reduces the learning rate after Patience consecutive metrics
// fail to improve by more than Threshold.
type ReduceLROnPlateauOptions struct {
	Mode      string
	Factor    float32
	Patience  int
	Threshold float32
	MinLR     float32
}

type ReduceLROnPlateau struct {
	BaseLR     float32
	Mode       string
	Factor     float32
	Patience   int
	Threshold  float32
	MinLR      float32
	CurrentLR  float32
	BestMetric float32
	BadEpochs  int
	HasBest    bool
	StepCount  int
}

func NewReduceLROnPlateau(baseLR float32, opts ReduceLROnPlateauOptions) *ReduceLROnPlateau {
	if baseLR <= 0 || math.IsNaN(float64(baseLR)) || math.IsInf(float64(baseLR), 0) {
		panic("autograd: invalid ReduceLROnPlateau configuration")
	}
	mode := opts.Mode
	if mode == "" {
		mode = "min"
	}
	if mode != "min" && mode != "max" {
		panic("autograd: ReduceLROnPlateau Mode must be min or max")
	}
	factor := opts.Factor
	if factor == 0 {
		factor = 0.1
	}
	if factor <= 0 || factor >= 1 || math.IsNaN(float64(factor)) || math.IsInf(float64(factor), 0) {
		panic("autograd: invalid ReduceLROnPlateau Factor")
	}
	if opts.Patience < 0 {
		panic("autograd: invalid ReduceLROnPlateau Patience")
	}
	threshold := opts.Threshold
	if threshold < 0 || math.IsNaN(float64(threshold)) || math.IsInf(float64(threshold), 0) {
		panic("autograd: invalid ReduceLROnPlateau Threshold")
	}
	minLR := opts.MinLR
	if minLR < 0 || math.IsNaN(float64(minLR)) || math.IsInf(float64(minLR), 0) {
		panic("autograd: invalid ReduceLROnPlateau MinLR")
	}
	return &ReduceLROnPlateau{
		BaseLR:    baseLR,
		Mode:      mode,
		Factor:    factor,
		Patience:  opts.Patience,
		Threshold: threshold,
		MinLR:     minLR,
		CurrentLR: baseLR,
	}
}

func (r *ReduceLROnPlateau) LR() float32 {
	return r.CurrentLR
}

func (r *ReduceLROnPlateau) StepMetric(metric float32, opt Optimizer) float32 {
	if !r.HasBest {
		r.HasBest = true
		r.BestMetric = metric
		r.BadEpochs = 0
	} else {
		improved := false
		if r.Mode == "max" {
			improved = metric > r.BestMetric+r.Threshold
		} else {
			improved = metric < r.BestMetric-r.Threshold
		}
		if improved {
			r.BestMetric = metric
			r.BadEpochs = 0
		} else {
			r.BadEpochs++
		}
	}
	if r.BadEpochs > r.Patience {
		old := r.CurrentLR
		next := old * r.Factor
		if next < r.MinLR {
			next = r.MinLR
		}
		if next < old {
			r.CurrentLR = next
			r.BadEpochs = 0
		}
	}
	r.StepCount++
	if opt != nil {
		opt.SetLearningRate(r.CurrentLR)
	}
	return r.CurrentLR
}
