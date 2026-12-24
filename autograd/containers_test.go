package autograd

import (
	"reflect"
	"testing"
)

func containerTestLeaf(value float32, onChange *[]bool) *Module {
	m := &Module{Parameters: []Parameter{{Name: "weight", Value: Must([]float32{value}, []int{1}, false)}}}
	if onChange != nil {
		m.OnTrainingChange = func(training bool) { *onChange = append(*onChange, training) }
	}
	return m
}

func TestModuleListStateTrainingAndNames(t *testing.T) {
	var calls []bool
	a := containerTestLeaf(1, &calls)
	b := containerTestLeaf(2, &calls)
	list := NewModuleList(a)
	list.Append(b)
	if list.Len() != 2 || list.At(0) != a || list.At(1) != b {
		t.Fatalf("ModuleList contents unexpected: len=%d", list.Len())
	}
	children := list.Module().Children
	if len(children) != 2 || children[0].Name != "0" || children[1].Name != "1" {
		t.Fatalf("ModuleList child names = %+v", children)
	}
	state := list.Module().StateDict()
	if !reflect.DeepEqual(state, map[string][]float32{
		"0.weight": {1},
		"1.weight": {2},
	}) {
		t.Fatalf("ModuleList StateDict = %v", state)
	}
	params := list.NamedParameters()
	if len(params) != 2 || params[0].Name != "0.weight" || params[1].Name != "1.weight" {
		t.Fatalf("ModuleList NamedParameters = %+v", params)
	}
	root := &Module{Children: []NamedModule{{Name: "layers", Module: list.Module()}}}
	rootState := root.StateDict()
	if _, ok := rootState["layers.0.weight"]; !ok {
		t.Fatalf("nested ModuleList state = %v", rootState)
	}
	list.Train(false)
	if len(calls) != 2 || calls[0] || calls[1] || a.Training || b.Training {
		t.Fatalf("ModuleList Train(false) did not propagate: calls=%v training=%v/%v", calls, a.Training, b.Training)
	}
	root.Train(true)
	if !a.Training || !b.Training || len(calls) != 4 || !calls[2] || !calls[3] {
		t.Fatalf("root Train(true) did not propagate through ModuleList: calls=%v training=%v/%v", calls, a.Training, b.Training)
	}
}

func TestModuleDictStateTrainingAndKeyOrder(t *testing.T) {
	var calls []bool
	c := containerTestLeaf(3, &calls)
	a := containerTestLeaf(1, &calls)
	b := containerTestLeaf(2, &calls)
	dict := NewModuleDict()
	dict.Set("c", c)
	dict.Set("a", a)
	dict.Set("b", b)
	if dict.Len() != 3 {
		t.Fatalf("ModuleDict Len = %d", dict.Len())
	}
	if keys := dict.Keys(); !reflect.DeepEqual(keys, []string{"a", "b", "c"}) {
		t.Fatalf("ModuleDict Keys = %v", keys)
	}
	if got, ok := dict.Get("b"); !ok || got != b {
		t.Fatalf("ModuleDict Get(b) = %v, %v", got, ok)
	}
	if _, ok := dict.Get("missing"); ok {
		t.Fatal("ModuleDict Get(missing) succeeded")
	}
	state := dict.Module().StateDict()
	if !reflect.DeepEqual(state, map[string][]float32{
		"a.weight": {1},
		"b.weight": {2},
		"c.weight": {3},
	}) {
		t.Fatalf("ModuleDict StateDict = %v", state)
	}
	children := dict.Module().Children
	wantOrder := []string{"a", "b", "c"}
	for i, child := range children {
		if child.Name != wantOrder[i] {
			t.Fatalf("ModuleDict child[%d] = %q, want %q", i, child.Name, wantOrder[i])
		}
	}
	root := &Module{Children: []NamedModule{{Name: "blocks", Module: dict.Module()}}}
	if _, ok := root.StateDict()["blocks.b.weight"]; !ok {
		t.Fatalf("nested ModuleDict state = %v", root.StateDict())
	}
	dict.Train(false)
	if len(calls) != 3 || calls[0] || calls[1] || calls[2] || a.Training || b.Training || c.Training {
		t.Fatalf("ModuleDict Train(false) did not propagate: calls=%v", calls)
	}
	replacement := containerTestLeaf(4, nil)
	dict.Set("b", replacement)
	if dict.Len() != 3 {
		t.Fatalf("ModuleDict Len after replace = %d", dict.Len())
	}
	if got, ok := dict.Get("b"); !ok || got != replacement {
		t.Fatal("ModuleDict replacement not visible through Get")
	}
	if got := dict.Module().StateDict()["b.weight"]; len(got) != 1 || got[0] != 4 {
		t.Fatalf("ModuleDict replaced state = %v", got)
	}
	if keys := dict.Keys(); !reflect.DeepEqual(keys, []string{"a", "b", "c"}) {
		t.Fatalf("ModuleDict Keys after replace = %v", keys)
	}
}
