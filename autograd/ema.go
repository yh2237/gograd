package autograd

import (
	"fmt"
	"math"
)

// EMA maintains an exponential moving average of model parameters on host
// memory and can temporarily swap them into the model for evaluation.
type EMA struct {
	Decay  float32
	params []Parameter
	shadow map[string][]float32
}

func NewEMA(params []Parameter, decay float32) (*EMA, error) {
	if decay < 0 || decay >= 1 || math.IsNaN(float64(decay)) {
		return nil, fmt.Errorf("autograd: invalid EMA decay %g", decay)
	}
	shadow := make(map[string][]float32, len(params))
	for _, p := range params {
		vals, err := p.Value.ToHost()
		if err != nil {
			return nil, err
		}
		shadow[p.Name] = vals
	}
	return &EMA{Decay: decay, params: append([]Parameter(nil), params...), shadow: shadow}, nil
}

func (e *EMA) Update() error {
	oneMinus := 1 - e.Decay
	for _, p := range e.params {
		vals, err := p.Value.ToHost()
		if err != nil {
			return err
		}
		s := e.shadow[p.Name]
		for i := range s {
			s[i] = e.Decay*s[i] + oneMinus*vals[i]
		}
	}
	return nil
}

// Apply copies EMA weights into the model parameters and returns a function
// that restores the original live weights.
func (e *EMA) Apply() (restore func() error, err error) {
	backup := make(map[string][]float32, len(e.params))
	for _, p := range e.params {
		vals, err := p.Value.ToHost()
		if err != nil {
			return nil, err
		}
		backup[p.Name] = vals
	}
	for _, p := range e.params {
		if err := p.Value.CopyFrom(e.shadow[p.Name]); err != nil {
			return nil, err
		}
	}
	return func() error {
		for _, p := range e.params {
			if err := p.Value.CopyFrom(backup[p.Name]); err != nil {
				return err
			}
		}
		return nil
	}, nil
}

func (e *EMA) State() map[string][]float32 {
	out := make(map[string][]float32, len(e.shadow))
	for k, v := range e.shadow {
		out[k] = append([]float32(nil), v...)
	}
	return out
}

func (e *EMA) validateState(state map[string][]float32) error {
	for _, p := range e.params {
		vals, ok := state[p.Name]
		if !ok {
			return fmt.Errorf("autograd: missing EMA state for %s", p.Name)
		}
		if len(vals) != p.Value.Numel() {
			return fmt.Errorf("autograd: EMA state length mismatch for %s", p.Name)
		}
	}
	return nil
}

func (e *EMA) LoadState(state map[string][]float32) error {
	if err := e.validateState(state); err != nil {
		return err
	}
	for _, p := range e.params {
		e.shadow[p.Name] = append([]float32(nil), state[p.Name]...)
	}
	return nil
}
