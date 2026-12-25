package autograd

import "math"

// CosineAnnealingWarmRestarts decays from BaseLR to MinLR over cosine cycles
// whose lengths start at T0 and grow by TMult.
type CosineAnnealingWarmRestarts struct {
	BaseLR, MinLR float64
	T0, TMult     int
	StepCount     int
}

func NewCosineAnnealingWarmRestarts(baseLR, minLR float64, t0, tMult int) *CosineAnnealingWarmRestarts {
	if tMult == 0 {
		tMult = 1
	}
	if t0 < 1 || tMult < 1 || baseLR <= 0 || minLR < 0 || minLR > baseLR ||
		math.IsNaN(baseLR) || math.IsInf(baseLR, 0) || math.IsNaN(minLR) || math.IsInf(minLR, 0) {
		panic("autograd: invalid CosineAnnealingWarmRestarts configuration")
	}
	return &CosineAnnealingWarmRestarts{BaseLR: baseLR, MinLR: minLR, T0: t0, TMult: tMult}
}

func (c *CosineAnnealingWarmRestarts) cyclePosition() (int, int) {
	if c.TMult <= 1 {
		return c.StepCount % c.T0, c.T0
	}
	tcur, ti := c.StepCount, c.T0
	for tcur >= ti {
		tcur -= ti
		if ti > math.MaxInt/c.TMult {
			ti = math.MaxInt
			break
		}
		ti *= c.TMult
	}
	return tcur, ti
}

func (c *CosineAnnealingWarmRestarts) LR() float64 {
	tcur, ti := c.cyclePosition()
	return c.MinLR + 0.5*(c.BaseLR-c.MinLR)*(1+math.Cos(math.Pi*float64(tcur)/float64(ti)))
}

func (c *CosineAnnealingWarmRestarts) Step(o Optimizer) {
	c.StepCount++
	o.SetLearningRate(float32(c.LR()))
}
