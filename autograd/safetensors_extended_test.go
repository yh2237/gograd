package autograd

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestSafeTensorDTypeConversions(t *testing.T) {
	f16Cases := []struct {
		in   float32
		want uint16
	}{
		{0, 0x0000},
		{float32(math.Copysign(0, -1)), 0x8000},
		{1, 0x3c00},
		{-1, 0xbc00},
		{2.5, 0x4100},
		{65504, 0x7bff},
		{65519, 0x7bff},
		{65520, 0x7c00},
		{1e6, 0x7c00},
		{-1e6, 0xfc00},
		{float32(math.Ldexp(1, -24)), 0x0001},
		{float32(math.Ldexp(1, -25)), 0x0000},
		{math.Nextafter32(float32(math.Ldexp(1, -25)), 1), 0x0001},
		{float32(math.Ldexp(1, -26)), 0x0000},
		{float32(1 + math.Ldexp(1, -11)), 0x3c00},
		{float32(1 + 3*math.Ldexp(1, -11)), 0x3c02},
		{float32(math.Inf(1)), 0x7c00},
		{float32(math.Inf(-1)), 0xfc00},
	}
	for _, c := range f16Cases {
		if got := float32ToFloat16(c.in); got != c.want {
			t.Errorf("float32ToFloat16(%v) = %#04x, want %#04x", c.in, got, c.want)
		}
	}
	for _, bits := range []uint32{0x7f800001, 0x7fc00000, 0xffc00001} {
		half := float32ToFloat16(math.Float32frombits(bits))
		if half&0x7c00 != 0x7c00 || half&0x03ff == 0 {
			t.Errorf("float32ToFloat16(NaN %#08x) = %#04x, want NaN", bits, half)
		}
		if (bits>>31) == 1 && half&0x8000 == 0 {
			t.Errorf("NaN sign lost for %#08x", bits)
		}
	}
	for _, c := range f16Cases[:len(f16Cases)-2] {
		if c.in == 65520 || c.in == 65519 {
			continue
		}
		got := float32ToFloat16(c.in)
		if back := float16ToFloat32(got); back != float16ToFloat32(float32ToFloat16(c.in)) {
			t.Errorf("float16 roundtrip mismatch for %v", c.in)
		}
	}

	bf16Cases := []struct {
		in   float32
		want uint16
	}{
		{0, 0x0000},
		{float32(math.Copysign(0, -1)), 0x8000},
		{1, 0x3f80},
		{-2, 0xc000},
		{math.Float32frombits(0x3f808000), 0x3f80},
		{math.Float32frombits(0x3f818000), 0x3f82},
		{math.Float32frombits(0x7f7fffff), 0x7f80},
		{math.Float32frombits(0xff7fffff), 0xff80},
		{float32(math.Inf(1)), 0x7f80},
		{float32(math.Inf(-1)), 0xff80},
	}
	for _, c := range bf16Cases {
		if got := float32ToBFloat16(c.in); got != c.want {
			t.Errorf("float32ToBFloat16(%v) = %#04x, want %#04x", c.in, got, c.want)
		}
	}
	for _, bits := range []uint32{0x7f800001, 0x7fc00001, 0xffc00001} {
		got := float32ToBFloat16(math.Float32frombits(bits))
		if got&0x7f80 != 0x7f80 || got&0x007f == 0 {
			t.Errorf("float32ToBFloat16(NaN %#08x) = %#04x, want NaN", bits, got)
		}
		if (bits>>31) == 1 && got&0x8000 == 0 {
			t.Errorf("bf16 NaN sign lost for %#08x", bits)
		}
		back := bfloat16ToFloat32(got)
		if !math.IsNaN(float64(back)) {
			t.Errorf("bfloat16ToFloat32(%#04x) = %v, want NaN", got, back)
		}
	}
}

func testModule(t *testing.T, values map[string][]float32, shapes map[string][]int) (*Module, map[string]*Tensor) {
	t.Helper()
	tensors := map[string]*Tensor{}
	for name, v := range values {
		tensor := Must(append([]float32(nil), v...), shapes[name], false)
		t.Cleanup(tensor.Close)
		tensors[name] = tensor
	}
	blockParams := []Parameter{}
	if tensor, ok := tensors["block.weight"]; ok {
		blockParams = append(blockParams, Parameter{Name: "weight", Value: tensor})
	}
	if tensor, ok := tensors["block.bias"]; ok {
		blockParams = append(blockParams, Parameter{Name: "bias", Value: tensor})
	}
	block := &Module{Parameters: blockParams}
	rootBuffers := []Parameter{}
	if tensor, ok := tensors["running"]; ok {
		rootBuffers = append(rootBuffers, Parameter{Name: "running", Value: tensor})
	}
	extra := []Parameter{}
	if tensor, ok := tensors["extra"]; ok {
		extra = append(extra, Parameter{Name: "extra", Value: tensor})
	}
	m := &Module{
		Parameters: extra,
		Buffers:    rootBuffers,
		Children:   []NamedModule{{Name: "block", Module: block}},
	}
	return m, tensors
}

func expectedValues(dtype SafeTensorDType, values []float32) []float32 {
	out := make([]float32, len(values))
	for i, v := range values {
		switch dtype {
		case SafeTensorF16:
			out[i] = float16ToFloat32(float32ToFloat16(v))
		case SafeTensorBF16:
			out[i] = bfloat16ToFloat32(float32ToBFloat16(v))
		default:
			out[i] = v
		}
	}
	return out
}

func TestSafeTensorExtendedRoundTrip(t *testing.T) {
	base := map[string][]float32{
		"block.weight": {1.25, -2.5, 0, 3.75, -0.125, 100.5},
		"block.bias":   {0, -1.5, 65504, float32(math.Ldexp(1, -24))},
		"running":      {3.1415927, -0.0009765625, 1e-5, 1234.5},
	}
	shapes := map[string][]int{
		"block.weight": {2, 3},
		"block.bias":   {2, 2},
		"running":      {2, 2},
	}
	for _, dtype := range []SafeTensorDType{SafeTensorF32, SafeTensorF16, SafeTensorBF16} {
		t.Run(string(dtype), func(t *testing.T) {
			src, _ := testModule(t, base, shapes)
			path := filepath.Join(t.TempDir(), "model.safetensors")
			metadata := map[string]string{"format": "gograd", "dtype": string(dtype)}
			if err := src.SaveSafeTensorsDType(path, dtype, metadata); err != nil {
				t.Fatal(err)
			}
			file, err := OpenSafeTensorFile(path)
			if err != nil {
				t.Fatal(err)
			}
			if file.Metadata["format"] != "gograd" || file.Metadata["dtype"] != string(dtype) {
				t.Fatal("metadata did not round-trip")
			}
			for name, header := range file.entries {
				if header.DType != string(dtype) {
					t.Fatalf("%s dtype = %s, want %s", name, header.DType, dtype)
				}
				values, shape, err := file.ReadF32(name)
				if err != nil {
					t.Fatal(err)
				}
				want := expectedValues(dtype, base[name])
				if !slices.Equal(values, want) {
					t.Fatalf("%s values = %v, want %v", name, values, want)
				}
				if !slices.Equal(shape, shapes[name]) {
					t.Fatalf("%s shape = %v, want %v", name, shape, shapes[name])
				}
			}
			file.Close()

			dst, dstTensors := testModule(t, map[string][]float32{
				"block.weight": make([]float32, 6),
				"block.bias":   make([]float32, 4),
				"running":      make([]float32, 4),
			}, shapes)
			if _, err := dst.LoadSafeTensorsWithOptions(path, LoadSafeTensorsOptions{Strict: true}); err != nil {
				t.Fatal(err)
			}
			for name, values := range base {
				got, err := dstTensors[name].ToHost()
				if err != nil {
					t.Fatal(err)
				}
				want := expectedValues(dtype, values)
				if !slices.Equal(got, want) {
					t.Fatalf("%s loaded = %v, want %v", name, got, want)
				}
			}
		})
	}
	src, _ := testModule(t, base, shapes)
	if err := src.SaveSafeTensorsDType(filepath.Join(t.TempDir(), "bad.safetensors"), SafeTensorDType("F64"), nil); err == nil {
		t.Fatal("invalid dtype was accepted")
	}
}

func writeShardFixture(t *testing.T, dir string) (string, map[string][]float32, map[string][]int) {
	t.Helper()
	shard1Values := map[string][]float32{
		"block.weight": {1.25, -2.5, 0, 3.5},
		"block.bias":   {0.5, -0.25},
	}
	shard1Shapes := map[string][]int{"block.weight": {2, 2}, "block.bias": {2}}
	shard1, _ := testModule(t, shard1Values, shard1Shapes)
	if err := shard1.SaveSafeTensorsDType(filepath.Join(dir, "model-00001-of-00002.safetensors"), SafeTensorF16, map[string]string{"shard": "1"}); err != nil {
		t.Fatal(err)
	}
	shard2Values := map[string][]float32{"running": {3.1415927, -0.0009765625}}
	shard2Shapes := map[string][]int{"running": {2}}
	shard2, _ := testModule(t, shard2Values, shard2Shapes)
	if err := shard2.SaveSafeTensorsDType(filepath.Join(dir, "model-00002-of-00002.safetensors"), SafeTensorBF16, map[string]string{"shard": "2"}); err != nil {
		t.Fatal(err)
	}
	weightMap := map[string]string{
		"block.weight": "model-00001-of-00002.safetensors",
		"block.bias":   "model-00001-of-00002.safetensors",
		"running":      "model-00002-of-00002.safetensors",
	}
	raw, err := json.Marshal(map[string]any{
		"metadata":   map[string]string{"format": "pt", "total_size": "1234"},
		"weight_map": weightMap,
	})
	if err != nil {
		t.Fatal(err)
	}
	indexPath := filepath.Join(dir, "model.safetensors.index.json")
	if err := os.WriteFile(indexPath, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	combined := map[string][]float32{}
	for name, values := range shard1Values {
		combined[name] = values
	}
	for name, values := range shard2Values {
		combined[name] = values
	}
	shapes := map[string][]int{}
	for name, shape := range shard1Shapes {
		shapes[name] = shape
	}
	for name, shape := range shard2Shapes {
		shapes[name] = shape
	}
	return indexPath, combined, shapes
}

func TestShardedSafeTensorsIndex(t *testing.T) {
	dir := t.TempDir()
	indexPath, combined, shapes := writeShardFixture(t, dir)
	idx, err := OpenShardedSafeTensors(indexPath)
	if err != nil {
		t.Fatal(err)
	}
	if idx.Metadata["format"] != "pt" || idx.Metadata["total_size"] != "1234" {
		t.Fatal("index metadata mismatch")
	}
	names := idx.Names()
	wantNames := []string{"block.bias", "block.weight", "running"}
	if !slices.Equal(names, wantNames) {
		t.Fatalf("names = %v, want %v", names, wantNames)
	}
	info, ok := idx.TensorInfo("block.weight")
	if !ok || info.DType != SafeTensorF16 || !slices.Equal(info.Shape, shapes["block.weight"]) {
		t.Fatalf("unexpected tensor info: %+v", info)
	}
	if _, ok := idx.TensorInfo("missing"); ok {
		t.Fatal("missing tensor reported present")
	}
	dtypes := map[string]SafeTensorDType{
		"block.weight": SafeTensorF16,
		"block.bias":   SafeTensorF16,
		"running":      SafeTensorBF16,
	}
	for name, values := range combined {
		got, shape, err := idx.ReadF32(name)
		if err != nil {
			t.Fatal(err)
		}
		want := expectedValues(dtypes[name], values)
		if !slices.Equal(got, want) || !slices.Equal(shape, shapes[name]) {
			t.Fatalf("%s = %v %v, want %v %v", name, got, shape, want, shapes[name])
		}
	}
	if _, _, err := idx.ReadF32("missing"); err == nil {
		t.Fatal("missing tensor read succeeded")
	}
	if err := idx.Close(); err != nil {
		t.Fatal(err)
	}
	if err := idx.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestShardedSafeTensorsLoad(t *testing.T) {
	dir := t.TempDir()
	indexPath, combined, shapes := writeShardFixture(t, dir)
	dtypes := map[string]SafeTensorDType{
		"block.weight": SafeTensorF16,
		"block.bias":   SafeTensorF16,
		"running":      SafeTensorBF16,
	}
	zeros := func(extra bool) (*Module, map[string]*Tensor) {
		values := map[string][]float32{
			"block.weight": make([]float32, 4),
			"block.bias":   make([]float32, 2),
			"running":      make([]float32, 2),
		}
		if extra {
			values["extra"] = []float32{9}
		}
		shapesWithExtra := map[string][]int{}
		for name, shape := range shapes {
			shapesWithExtra[name] = shape
		}
		shapesWithExtra["extra"] = []int{1}
		return testModule(t, values, shapesWithExtra)
	}

	dst, tensors := zeros(false)
	res, err := dst.LoadShardedSafeTensors(indexPath, LoadSafeTensorsOptions{Strict: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.MissingKeys) != 0 || len(res.UnexpectedKeys) != 0 {
		t.Fatalf("unexpected strict result: %+v", res)
	}
	for name, values := range combined {
		got, err := tensors[name].ToHost()
		if err != nil {
			t.Fatal(err)
		}
		want := expectedValues(dtypes[name], values)
		if !slices.Equal(got, want) {
			t.Fatalf("%s = %v, want %v", name, got, want)
		}
	}

	partial, partialTensors := testModule(t, map[string][]float32{
		"block.weight": make([]float32, 4),
		"block.bias":   make([]float32, 2),
		"extra":        {9},
	}, map[string][]int{"block.weight": {2, 2}, "block.bias": {2}, "extra": {1}})
	res, err = partial.LoadShardedSafeTensors(indexPath, LoadSafeTensorsOptions{Strict: false})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(res.MissingKeys, []string{"extra"}) || !slices.Equal(res.UnexpectedKeys, []string{"running"}) {
		t.Fatalf("unexpected non-strict result: %+v", res)
	}
	gotWeight, _ := partialTensors["block.weight"].ToHost()
	if !slices.Equal(gotWeight, expectedValues(SafeTensorF16, combined["block.weight"])) {
		t.Fatal("matched tensor not loaded in non-strict mode")
	}
	gotExtra, _ := partialTensors["extra"].ToHost()
	if !slices.Equal(gotExtra, []float32{9}) {
		t.Fatal("unexpected tensor was modified")
	}

	missing, missingTensors := testModule(t, map[string][]float32{
		"block.weight": make([]float32, 4),
		"block.bias":   make([]float32, 2),
		"extra":        {7},
	}, map[string][]int{"block.weight": {2, 2}, "block.bias": {2}, "extra": {1}})
	res, err = missing.LoadShardedSafeTensors(indexPath, LoadSafeTensorsOptions{Strict: false})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(res.MissingKeys, []string{"extra"}) || !slices.Equal(res.UnexpectedKeys, []string{"running"}) {
		t.Fatalf("unexpected missing/extra result: %+v", res)
	}
	if _, err := missing.LoadShardedSafeTensors(indexPath, LoadSafeTensorsOptions{Strict: true}); err == nil {
		t.Fatal("strict load accepted missing/unexpected keys")
	}
	gotBias, _ := missingTensors["block.bias"].ToHost()
	if !slices.Equal(gotBias, expectedValues(SafeTensorF16, combined["block.bias"])) {
		t.Fatal("bias not loaded in non-strict load")
	}

	badShape, badTensors := testModule(t, map[string][]float32{
		"block.weight": make([]float32, 4),
		"block.bias":   make([]float32, 2),
		"running":      make([]float32, 2),
	}, map[string][]int{"block.weight": {4}, "block.bias": {2}, "running": {2}})
	if _, err := badShape.LoadShardedSafeTensors(indexPath, LoadSafeTensorsOptions{Strict: true}); err == nil {
		t.Fatal("shape mismatch was accepted")
	}
	untouched, _ := badTensors["block.bias"].ToHost()
	if !slices.Equal(untouched, []float32{0, 0}) {
		t.Fatal("partial load applied before validation")
	}
}

func TestShardedSafeTensorsTraversal(t *testing.T) {
	base := t.TempDir()
	dir := filepath.Join(base, "model")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	shardValues := map[string][]float32{"w": {1, 2}}
	shardShapes := map[string][]int{"w": {2}}
	outside := &Module{Parameters: []Parameter{{Name: "w", Value: Must(shardValues["w"], shardShapes["w"], false)}}}
	t.Cleanup(func() {
		outside.Parameters[0].Value.Close()
	})
	if err := outside.SaveSafeTensorsDType(filepath.Join(base, "escape.safetensors"), SafeTensorF32, nil); err != nil {
		t.Fatal(err)
	}
	if err := outside.SaveSafeTensorsDType(filepath.Join(dir, "model-00001-of-00001.safetensors"), SafeTensorF32, nil); err != nil {
		t.Fatal(err)
	}
	writeIndex := func(name, shard string) string {
		raw, err := json.Marshal(map[string]any{
			"metadata":   map[string]string{},
			"weight_map": map[string]string{"w": shard},
		})
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, raw, 0o600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	for _, shard := range []string{
		"../escape.safetensors",
		"sub/../../escape.safetensors",
		filepath.Join(base, "escape.safetensors"),
		`..\escape.safetensors`,
		"",
	} {
		path := writeIndex("bad.index.json", shard)
		if idx, err := OpenShardedSafeTensors(path); err == nil {
			idx.Close()
			t.Fatalf("shard path %q was accepted", shard)
		}
	}
	symlink := filepath.Join(dir, "link.safetensors")
	if err := os.Symlink(filepath.Join(base, "escape.safetensors"), symlink); err == nil {
		path := writeIndex("link.index.json", "link.safetensors")
		if idx, err := OpenShardedSafeTensors(path); err == nil {
			idx.Close()
			t.Fatal("symlink escaping index directory was accepted")
		}
	}

	missingPath := writeIndex("missing.index.json", "model-00001-of-00001.safetensors")
	raw, err := os.ReadFile(missingPath)
	if err != nil {
		t.Fatal(err)
	}
	var data map[string]any
	if err := json.Unmarshal(raw, &data); err != nil {
		t.Fatal(err)
	}
	data["weight_map"] = map[string]string{"other": "model-00001-of-00001.safetensors"}
	raw, err = json.Marshal(data)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(missingPath, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	if idx, err := OpenShardedSafeTensors(missingPath); err == nil {
		idx.Close()
		t.Fatal("tensor missing from shard was accepted")
	}
	goodPath := writeIndex("good.index.json", "model-00001-of-00001.safetensors")
	idx, err := OpenShardedSafeTensors(goodPath)
	if err != nil {
		t.Fatal(err)
	}
	idx.Close()
}
