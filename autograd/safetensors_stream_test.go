package autograd

import (
	"path/filepath"
	"slices"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func TestSafeTensorStream(t *testing.T) {
	path := filepath.Join(t.TempDir(), "stream.safetensors")
	if err := writeSafetensors(path, map[string]safeTensorEntry{
		"block.weight": {Values: []float32{1.25, -2.5, 3.75, 4.5}, Shape: []int{2, 2}},
		"block.bias":   {Values: []float32{-.125, .375}, Shape: []int{2}},
	}, map[string]string{"format": "test"}); err != nil {
		t.Fatal(err)
	}
	s, err := OpenSafeTensorFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if s.Metadata["format"] != "test" || !slices.Equal(s.Names(), []string{"block.bias", "block.weight"}) {
		t.Fatal("invalid index")
	}
	if err := s.PreloadF32("block.bias"); err != nil {
		t.Fatal(err)
	}
	first, _, err := s.ReadF32("block.bias")
	if err != nil {
		t.Fatal(err)
	}
	second, _, err := s.ReadF32("block.bias")
	if err != nil {
		t.Fatal(err)
	}
	if s.CachedBytes() != 8 || &first[0] != &second[0] {
		t.Fatal("resident tensor was reloaded")
	}
	s.Close()
	w, err := Zeros([]int{2, 2}, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	b, err := Zeros([]int{2}, tensor.CPU, true)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	m := &Module{Children: []NamedModule{{Name: "block", Module: &Module{Parameters: []Parameter{{Name: "weight", Value: w}, {Name: "bias", Value: b}}}}}}
	if err := m.LoadSafeTensorsStream(path); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(w.Data, []float32{1.25, -2.5, 3.75, 4.5}) || !slices.Equal(b.Data, []float32{-.125, .375}) {
		t.Fatal("streamed values differ")
	}
}
