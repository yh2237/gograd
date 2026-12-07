package autograd

import "math"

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
	if totalSteps < 1 || warmupSteps < 0 || warmupSteps >= totalSteps || baseLR <= 0 || minLR < 0 || minLR > baseLR || math.IsNaN(baseLR) || math.IsInf(baseLR, 0) {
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
	if stepSize < 1 || baseLR <= 0 || gamma <= 0 || math.IsNaN(baseLR) || math.IsNaN(gamma) {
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
	if baseLR <= 0 || gamma <= 0 || math.IsNaN(baseLR) || math.IsNaN(gamma) {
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
	if totalSteps < 1 || startLR < 0 || endLR < 0 || math.IsNaN(startLR) || math.IsNaN(endLR) {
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
