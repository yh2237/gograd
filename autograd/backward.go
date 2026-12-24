package autograd

import (
	"fmt"
	"slices"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/gpu"
	"github.com/yh2237/gograd/tensor"
)

// BackwardOptions controls saved derivative history, independently of retaining
// a tensor's values or gradient. Default Backward consumes the history.
type BackwardOptions struct {
	RetainGraph bool
}

// BackwardWithOptions permits another backward through shared history when
// RetainGraph is true. Leaf gradients accumulate; intermediate gradients are
// fresh per pass so a repeated backward never propagates an old adjoint twice.
func (t *Tensor) BackwardWithOptions(options BackwardOptions) error {
	return t.backwardWithSeed(options, 1, nil, false)
}

// BackwardWithGrad runs reverse-mode differentiation (VJP) from an arbitrary
// non-scalar tensor using the supplied upstream gradient tensor.
func (t *Tensor) BackwardWithGrad(grad *Tensor) error {
	return t.BackwardWithGradOptions(grad, BackwardOptions{})
}

// BackwardWithGradOptions runs reverse-mode differentiation from an arbitrary
// tensor with explicit BackwardOptions.
func (t *Tensor) BackwardWithGradOptions(grad *Tensor, options BackwardOptions) error {
	if grad == nil {
		return fmt.Errorf("autograd: BackwardWithGrad requires a non-nil gradient tensor")
	}
	return t.backwardWithSeed(options, 0, grad, false)
}

func (t *Tensor) backwardScalar(options BackwardOptions, seed float32, keepOutput bool) error {
	return t.backwardWithSeed(options, seed, nil, keepOutput)
}

func (t *Tensor) backwardWithSeed(options BackwardOptions, seed float32, grad *Tensor, keepOutput bool) error {
	if err := t.checkOpen(); err != nil {
		return err
	}
	if t.Device != tensor.CPU && t.Device != tensor.CUDA {
		return fmt.Errorf("%w: backward on %s", gpu.ErrInferenceOnly, t.Device)
	}
	if grad == nil {
		if t.Numel() != 1 {
			return fmt.Errorf("autograd: backward requires scalar (use BackwardWithGrad for non-scalar tensors)")
		}
	} else {
		if err := grad.checkOpen(); err != nil {
			return err
		}
		if grad.Device != t.Device {
			return fmt.Errorf("autograd: backward gradient device %s does not match tensor device %s", grad.Device, t.Device)
		}
		if !slices.Equal(grad.Shape, t.Shape) {
			return fmt.Errorf("autograd: backward gradient shape %v does not match tensor shape %v", grad.Shape, t.Shape)
		}
	}
	if !t.RequiresGrad {
		return fmt.Errorf("autograd: backward requires a gradient-recorded tensor")
	}
	var topo []*Tensor
	epoch := globalVisitEpoch.Add(1)
	var visit func(*Tensor) error
	visit = func(v *Tensor) error {
		if !v.RequiresGrad || v.visitEpoch.Swap(epoch) == epoch {
			return nil
		}
		// An explicitly closed ancestor remains readable internally while this
		// graph has a dependency on it. Disposed storage cannot be used.
		if v.disposed.Load() || v.storage == nil {
			return fmt.Errorf("autograd: backward references released storage")
		}
		if v.intermediate {
			if v.historyReleased {
				return fmt.Errorf("autograd: graph history was released; retain it on the first backward or rebuild the graph")
			}
			if v.storage.version.Load() != v.outputVersion {
				return fmt.Errorf("autograd: saved output was modified after forward")
			}
			for i, p := range v.parents {
				if p.storage == nil || p.storage.version.Load() != v.savedVersions[i] {
					return fmt.Errorf("autograd: saved input was modified or released after forward")
				}
			}
		}
		for _, p := range v.gradParents {
			if err := visit(p); err != nil {
				return err
			}
		}
		topo = append(topo, v)
		return nil
	}
	// Validate the entire gradient graph before changing any gradients.
	if err := visit(t); err != nil {
		return err
	}
	var oldCPU map[*Tensor][]float32
	var oldGPU map[*Tensor]*cuda.Buffer
	for _, v := range topo {
		v.inBackward.Store(true)
		if !v.intermediate {
			continue
		}
		if v.retain {
			if v.Grad != nil {
				if oldCPU == nil {
					oldCPU = make(map[*Tensor][]float32)
				}
				oldCPU[v] = v.Grad
			}
			if v.gradBuf != nil {
				if oldGPU == nil {
					oldGPU = make(map[*Tensor]*cuda.Buffer)
				}
				oldGPU[v] = v.gradBuf
			}
			v.Grad, v.gradBuf = nil, nil
		} else {
			v.clearIntermediateGradient()
		}
	}
	// Non-gradient branches still own values/auxiliaries. Mark their lifetimes
	// before CUDA starts dropping completed nodes' edges. Gradient nodes are
	// protected by inBackward until their own callback has finished.
	reclaimCUDA := t.Device == tensor.CUDA && !options.RetainGraph
	if reclaimCUDA {
		for _, v := range t.collectLifetime() {
			if keepOutput && v == t {
				continue
			}
			if v.intermediate || v.ephemeral {
				v.releaseRequested.Store(true)
			}
		}
	}
	defer func() {
		for _, b := range oldGPU {
			if b != nil {
				b.Free()
			}
		}
		for _, v := range topo {
			v.inBackward.Store(false)
			v.maybeDispose()
		}
	}()
	if grad != nil {
		src := grad
		if !grad.IsContiguous() {
			src = grad.Contiguous()
			defer src.Close()
		}
		if t.Device == tensor.CUDA {
			t.copyOrAddGradGPU(src.buf, t.Numel())
		} else {
			t.addGrad(src.Data)
		}
	} else if t.Device == tensor.CUDA {
		dst, beta := t.allocGradGPU()
		seedGrad(dst, seed, beta != 0)
	} else {
		t.addGrad([]float32{seed})
	}
	for i := len(topo) - 1; i >= 0; i-- {
		v := topo[i]
		if v.Device == tensor.CUDA {
			if v.backwardGPU != nil && v.gradBuf != nil {
				v.backwardGPU(v.gradBuf)
			}
		} else if v.backward != nil && v.Grad != nil {
			v.backward(v.Grad)
		}
		if v.intermediate {
			if v.retain {
				if previous := oldCPU[v]; previous != nil {
					if v.Grad == nil {
						v.Grad = previous
					} else {
						for j, value := range previous {
							v.Grad[j] += value
						}
					}
				}
				if previous := oldGPU[v]; previous != nil {
					if v.gradBuf == nil {
						v.gradBuf = previous
					} else {
						addDevice(v.gradBuf, previous, v.Numel())
						previous.Free()
					}
					delete(oldGPU, v)
				}
			} else {
				v.clearIntermediateGradient()
			}
			if !options.RetainGraph {
				v.releaseSaved()
			}
		}
		v.inBackward.Store(false)
		v.maybeDispose()
	}
	if reclaimCUDA && keepOutput {
		t.dropParents()
	}
	return nil
}

func (t *Tensor) clearIntermediateGradient() {
	if t.gradPooled && t.Grad != nil {
		cpuRelease(t.Grad)
		t.gradPooled = false
	}
	t.Grad = nil
	if t.gradBuf != nil {
		t.gradBuf.Free()
		t.gradBuf = nil
	}
}
