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
