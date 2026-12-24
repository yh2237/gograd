package autograd

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

func fuzzSafeTensorSeed(header string, payload []byte) []byte {
	for len(header)%8 != 0 {
		header += " "
	}
	out := make([]byte, 8+len(header)+len(payload))
	binary.LittleEndian.PutUint64(out[:8], uint64(len(header)))
	copy(out[8:], header)
	copy(out[8+len(header):], payload)
	return out
}

func FuzzReadSafeTensors(f *testing.F) {
	payload := make([]byte, 8)
	binary.LittleEndian.PutUint32(payload[0:4], 0x3f800000)
	binary.LittleEndian.PutUint32(payload[4:8], 0x40000000)
	valid := `{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}`
	f.Add(fuzzSafeTensorSeed(valid, payload))
	f.Add(fuzzSafeTensorSeed(`{"__metadata__":{"format":"pt"},"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}`, payload))
	f.Add(fuzzSafeTensorSeed(`{"x":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}`, payload[:4]))
	f.Add(fuzzSafeTensorSeed(`{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}`, nil))
	f.Add(fuzzSafeTensorSeed(`{"x":{"dtype":"F32","shape":[-1],"data_offsets":[0,0]}}`, nil))
	f.Add(fuzzSafeTensorSeed(`{"x":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}}`, payload))
	f.Add(fuzzSafeTensorSeed(`{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}`, payload))
	f.Add(fuzzSafeTensorSeed(`{"x":{"dtype":"BAD","shape":[2],"data_offsets":[0,8]}}`, payload))
	f.Add(fuzzSafeTensorSeed(`{"x":`, nil))
	f.Add([]byte{})
	f.Add([]byte{1, 2, 3})
	f.Add([]byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff})

	dir, err := os.MkdirTemp("", "gograd-safetensors-fuzz-*")
	if err != nil {
		f.Fatal(err)
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "fuzz.safetensors")

	f.Fuzz(func(t *testing.T, input []byte) {
		if err := os.WriteFile(path, input, 0600); err != nil {
			t.Fatal(err)
		}
		file, err := OpenSafeTensorFile(path)
		if err == nil {
			for _, name := range file.Names() {
				_, _ = file.Shape(name)
				_, _, _ = file.ReadF32(name)
			}
			_ = file.Close()
		}
		module := &Module{Parameters: []Parameter{{Name: "x", Value: Must([]float32{0, 0}, []int{2}, false)}}}
		_ = module.LoadSafeTensors(path)
		module.Parameters[0].Value.Close()
	})
}
