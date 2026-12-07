package autograd

import (
	encodingbinary "encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"sort"
	"sync"
)

// SafeTensorFile reads individual F32 tensors without retaining the full
// checkpoint in host memory. This is suitable for multi-GB HF checkpoints.
type SafeTensorFile struct {
	file     *os.File
	dataBase int64
	entries  map[string]safeHeader
	Metadata map[string]string
	cacheMu  sync.RWMutex
	cache    map[string][]float32
}

// OpenSafeTensorFile validates the complete safetensors index before exposing
// any tensor. The payload is read only when ReadF32 is called.
func OpenSafeTensorFile(path string) (*SafeTensorFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	closeOnError := func(err error) (*SafeTensorFile, error) { f.Close(); return nil, err }
	stat, err := f.Stat()
	if err != nil {
		return closeOnError(err)
	}
	if stat.Size() < 8 {
		return closeOnError(fmt.Errorf("autograd: short safetensors file"))
	}
	var prefix [8]byte
	if _, err := io.ReadFull(f, prefix[:]); err != nil {
		return closeOnError(err)
	}
	hlen := encodingbinary.LittleEndian.Uint64(prefix[:])
	if hlen > safeTensorHeaderLimit || hlen > uint64(stat.Size()-8) {
		return closeOnError(fmt.Errorf("autograd: invalid safetensors header length"))
	}
	headerBytes := make([]byte, int(hlen))
	if _, err := io.ReadFull(f, headerBytes); err != nil {
		return closeOnError(err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(headerBytes, &raw); err != nil {
		return closeOnError(err)
	}
	metadata := map[string]string{}
	if value, ok := raw["__metadata__"]; ok {
		if err := json.Unmarshal(value, &metadata); err != nil {
			return closeOnError(fmt.Errorf("autograd: invalid safetensors metadata: %w", err))
		}
		delete(raw, "__metadata__")
	}
	entries := make(map[string]safeHeader, len(raw))
	var ranges [][2]int
	dataSize := stat.Size() - 8 - int64(hlen)
	limit := int(min(dataSize, math.MaxInt) / 2)
	for name, value := range raw {
		var h safeHeader
		if err := json.Unmarshal(value, &h); err != nil {
			return closeOnError(fmt.Errorf("autograd: %s: %w", name, err))
		}
		elemBytes := safeDTypeBytes(h.DType)
		if elemBytes == 0 {
			return closeOnError(fmt.Errorf("autograd: incompatible dtype %s for %s", h.DType, name))
		}
		count, err := safeNumel(h.Shape, limit)
		if err != nil {
			return closeOnError(fmt.Errorf("autograd: invalid shape %s: %w", name, err))
		}
		start, end := h.Offsets[0], h.Offsets[1]
		if start < 0 || end < start || int64(end) > dataSize || end-start != count*elemBytes {
			return closeOnError(fmt.Errorf("autograd: invalid offsets %s", name))
		}
		if end > start {
			ranges = append(ranges, h.Offsets)
		}
		entries[name] = h
	}
	sort.Slice(ranges, func(i, j int) bool { return ranges[i][0] < ranges[j][0] })
	for i := 1; i < len(ranges); i++ {
		if ranges[i][0] < ranges[i-1][1] {
			return closeOnError(fmt.Errorf("autograd: overlapping tensor ranges"))
		}
	}
	return &SafeTensorFile{file: f, dataBase: 8 + int64(hlen), entries: entries, Metadata: metadata}, nil
}

func (s *SafeTensorFile) Close() error { return s.file.Close() }

// Names returns sorted tensor names in the checkpoint.
func (s *SafeTensorFile) Names() []string {
	names := make([]string, 0, len(s.entries))
	for name := range s.entries {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func (s *SafeTensorFile) Shape(name string) ([]int, error) {
	h, ok := s.entries[name]
	if !ok {
		return nil, fmt.Errorf("autograd: missing tensor %s", name)
	}
	return slices.Clone(h.Shape), nil
}

// ReadF32 reads only the named tensor and returns its shape and values.
func (s *SafeTensorFile) ReadF32(name string) ([]float32, []int, error) {
	h, ok := s.entries[name]
	if !ok {
		return nil, nil, fmt.Errorf("autograd: missing tensor %s", name)
	}
	s.cacheMu.RLock()
	if values, ok := s.cache[name]; ok {
		s.cacheMu.RUnlock()
		return values, slices.Clone(h.Shape), nil
	}
	s.cacheMu.RUnlock()
	elemBytes := safeDTypeBytes(h.DType)
	values := make([]float32, (h.Offsets[1]-h.Offsets[0])/elemBytes)
	raw := make([]byte, min(len(values), safeTensorChunkValues)*elemBytes)
	offset := s.dataBase + int64(h.Offsets[0])
	for chunk := range slices.Chunk(values, safeTensorChunkValues) {
		size := len(chunk) * elemBytes
		if _, err := s.file.ReadAt(raw[:size], offset); err != nil {
			return nil, nil, err
		}
		switch h.DType {
		case "F32":
			for i := range chunk {
				chunk[i] = math.Float32frombits(encodingbinary.LittleEndian.Uint32(raw[i*4:]))
			}
		case "BF16":
			for i := range chunk {
				chunk[i] = math.Float32frombits(uint32(encodingbinary.LittleEndian.Uint16(raw[i*2:])) << 16)
			}
		case "F16":
			for i := range chunk {
				chunk[i] = float16ToFloat32(encodingbinary.LittleEndian.Uint16(raw[i*2:]))
			}
		}
		offset += int64(size)
	}
	return values, slices.Clone(h.Shape), nil
}

func safeDTypeBytes(dtype string) int {
	switch dtype {
	case "F32":
		return 4
	case "F16", "BF16":
		return 2
	default:
		return 0
	}
}

func float16ToFloat32(bits uint16) float32 {
	sign := uint32(bits>>15) << 31
	exp := uint32((bits >> 10) & 0x1f)
	frac := uint32(bits & 0x3ff)
	switch exp {
	case 0:
		if frac == 0 {
			return math.Float32frombits(sign)
		}
		e := int32(-14)
		for (frac & 0x400) == 0 {
			frac <<= 1
			e--
		}
		frac &= 0x3ff
		return math.Float32frombits(sign | uint32(e+127)<<23 | frac<<13)
	case 0x1f:
		if frac == 0 {
			return math.Float32frombits(sign | 0x7f800000)
		}
		return math.Float32frombits(sign | 0x7fc00000 | frac<<13)
	default:
		return math.Float32frombits(sign | (exp+112)<<23 | frac<<13)
	}
}

// PreloadF32 keeps selected checkpoint tensors resident in host memory.
// Cached slices returned by ReadF32 are shared and must be treated as read-only.
// Passing no names preloads the entire checkpoint. Call before concurrent reads.
func (s *SafeTensorFile) PreloadF32(names ...string) error {
	if len(names) == 0 {
		names = s.Names()
	}
	for _, name := range names {
		values, _, err := s.ReadF32(name)
		if err != nil {
			return err
		}
		s.cacheMu.Lock()
		if s.cache == nil {
			s.cache = make(map[string][]float32, len(names))
		}
		if _, ok := s.cache[name]; !ok {
			s.cache[name] = values
		}
		s.cacheMu.Unlock()
	}
	return nil
}

// CachedBytes reports the host memory retained by PreloadF32.
func (s *SafeTensorFile) CachedBytes() int64 {
	s.cacheMu.RLock()
	defer s.cacheMu.RUnlock()
	var bytes int64
	for _, v := range s.cache {
		bytes += int64(len(v)) * 4
	}
	return bytes
}

// LoadSafeTensorsStream loads an exact F32 state dict one tensor at a time.
// All names and shapes are checked before any live tensor is changed.
func (m *Module) LoadSafeTensorsStream(path string) error {
	s, err := OpenSafeTensorFile(path)
	if err != nil {
		return err
	}
	defer s.Close()
	state, err := m.namedState()
	if err != nil {
		return err
	}
	if len(state) != len(s.entries) {
		return fmt.Errorf("autograd: safetensors entry count %d != %d", len(s.entries), len(state))
	}
	for name, t := range state {
		h, ok := s.entries[name]
		if !ok {
			return fmt.Errorf("autograd: missing tensor %s", name)
		}
		if t.DType != Float32 || !slices.Equal(t.Shape, h.Shape) {
			return fmt.Errorf("autograd: incompatible tensor %s", name)
		}
	}
	for _, name := range s.Names() {
		values, _, err := s.ReadF32(name)
		if err != nil {
			return err
		}
		if err := state[name].CopyFrom(values); err != nil {
			return err
		}
	}
	return nil
}
