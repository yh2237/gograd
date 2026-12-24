package autograd

import (
	"math/rand"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func TestConv1dLayerKernelParity(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	if _, err := NewConv1dLayer(2, 3, 2, 1, tensor.CPU, rng); err == nil {
		t.Fatal("NewConv1dLayer accepted even kernel for same-padded Conv1d")
	}
	if _, err := NewConv1dStrideLayer(2, 3, 2, 1, 0, 1, tensor.CPU, rng); err != nil {
		t.Fatalf("NewConv1dStrideLayer rejected even kernel: %v", err)
	}
}
