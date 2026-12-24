package autograd

import (
	encodingbinary "encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
)

type SafeTensorDType string

const (
	SafeTensorF32  SafeTensorDType = "F32"
	SafeTensorF16  SafeTensorDType = "F16"
	SafeTensorBF16 SafeTensorDType = "BF16"
)

func safeTensorDTypeBytes(dtype SafeTensorDType) int {
	switch dtype {
	case SafeTensorF32:
		return 4
	case SafeTensorF16, SafeTensorBF16:
		return 2
	default:
		return 0
	}
}

func float32ToFloat16(v float32) uint16 {
	bits := math.Float32bits(v)
	sign := uint16((bits >> 16) & 0x8000)
	if bits&0x7fffffff == 0 {
		return sign
	}
	exp := int((bits>>23)&0xff) - 127
	frac := bits & 0x7fffff
	if exp == 128 {
		if frac == 0 {
			return sign | 0x7c00
		}
		payload := uint16(frac >> 13)
		if payload == 0 {
			payload = 1
		}
		return sign | 0x7c00 | payload
	}
	if exp < -14 {
		if exp < -25 {
			return sign
		}
		shift := uint(-exp - 1)
		sig := uint32(0x800000) | frac
		q := sig >> shift
		rem := sig & ((uint32(1) << shift) - 1)
		half := uint32(1) << (shift - 1)
		if rem > half || (rem == half && q&1 == 1) {
			q++
		}
		return sign | uint16(q)
	}
	if exp > 15 {
		return sign | 0x7c00
	}
	mant := uint16(frac >> 13)
	rem := frac & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && mant&1 == 1) {
		mant++
		if mant == 0x400 {
			mant = 0
			exp++
			if exp > 15 {
				return sign | 0x7c00
			}
		}
	}
	return sign | uint16(exp+15)<<10 | mant
}

func float32ToBFloat16(v float32) uint16 {
	bits := math.Float32bits(v)
	if bits&0x7f800000 == 0x7f800000 && bits&0x007fffff != 0 {
		hi := uint16(bits >> 16)
		if hi&0x007f == 0 {
			hi |= 0x0040
		}
		return hi
	}
	lsb := (bits >> 16) & 1
	rounded := bits + 0x7fff + lsb
	return uint16(rounded >> 16)
}

func bfloat16ToFloat32(bits uint16) float32 {
	return math.Float32frombits(uint32(bits) << 16)
}

func (m *Module) SaveSafeTensorsDType(path string, dtype SafeTensorDType, metadata map[string]string) error {
	elemBytes := safeTensorDTypeBytes(dtype)
	if elemBytes == 0 {
		return fmt.Errorf("autograd: unsupported safetensors dtype %q", dtype)
	}
	entries, err := m.stateEntries()
	if err != nil {
		return err
	}
	names := make([]string, 0, len(entries))
	for name := range entries {
		names = append(names, name)
	}
	sort.Strings(names)
	header := make(map[string]any, len(names)+1)
	offset := 0
	for _, name := range names {
		entry := entries[name]
		count, err := safeNumel(entry.Shape, len(entry.Values))
		if err != nil || count != len(entry.Values) || name == "__metadata__" {
			return fmt.Errorf("autograd: incompatible tensor %s", name)
		}
		if count > (math.MaxInt-offset)/elemBytes {
			return fmt.Errorf("autograd: oversized tensor data")
		}
		end := offset + count*elemBytes
		header[name] = safeHeader{string(dtype), append([]int{}, entry.Shape...), [2]int{offset, end}}
		offset = end
	}
	if metadata != nil {
		header["__metadata__"] = metadata
	}
	h, err := json.Marshal(header)
	if err != nil {
		return err
	}
	for len(h)%8 != 0 {
		h = append(h, ' ')
	}
	if len(h) > safeTensorHeaderLimit {
		return fmt.Errorf("autograd: invalid safetensors header length")
	}

	file, err := os.CreateTemp(filepath.Dir(path), ".gograd-checkpoint-*")
	if err != nil {
		return err
	}
	name := file.Name()
	defer os.Remove(name)
	defer file.Close()
	var prefix [8]byte
	encodingbinary.LittleEndian.PutUint64(prefix[:], uint64(len(h)))
	if _, err := file.Write(prefix[:]); err != nil {
		return err
	}
	if _, err := file.Write(h); err != nil {
		return err
	}
	var scratch [safeTensorChunkValues * 4]byte
	for _, tensorName := range names {
		for chunk := range slices.Chunk(entries[tensorName].Values, safeTensorChunkValues) {
			written := 0
			switch dtype {
			case SafeTensorF32:
				for i, v := range chunk {
					encodingbinary.LittleEndian.PutUint32(scratch[i*4:], math.Float32bits(v))
				}
				written = len(chunk) * 4
			case SafeTensorF16:
				for i, v := range chunk {
					encodingbinary.LittleEndian.PutUint16(scratch[i*2:], float32ToFloat16(v))
				}
				written = len(chunk) * 2
			case SafeTensorBF16:
				for i, v := range chunk {
					encodingbinary.LittleEndian.PutUint16(scratch[i*2:], float32ToBFloat16(v))
				}
				written = len(chunk) * 2
			}
			if _, err := file.Write(scratch[:written]); err != nil {
				return err
			}
		}
	}
	if err := file.Sync(); err != nil {
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}
	return os.Rename(name, path)
}

type SafeTensorInfo struct {
	Name        string
	DType       SafeTensorDType
	Shape       []int
	DataOffsets [2]int
}

type ShardedSafeTensorIndex struct {
	Metadata map[string]string
	tensors  map[string]*SafeTensorFile
	infos    map[string]SafeTensorInfo
	shards   map[string]*SafeTensorFile
}

type shardedIndexData struct {
	Metadata  map[string]string `json:"metadata"`
	WeightMap map[string]string `json:"weight_map"`
}

func resolveShardPath(dir string, shard string) (string, error) {
	if shard == "" {
		return "", fmt.Errorf("autograd: empty shard filename")
	}
	if filepath.IsAbs(shard) || strings.HasPrefix(shard, "/") || strings.HasPrefix(shard, "\\") {
		return "", fmt.Errorf("autograd: absolute shard path %q", shard)
	}
	if len(shard) >= 2 && shard[1] == ':' {
		return "", fmt.Errorf("autograd: absolute shard path %q", shard)
	}
	norm := strings.ReplaceAll(shard, "\\", "/")
	for _, part := range strings.Split(norm, "/") {
		if part == ".." {
			return "", fmt.Errorf("autograd: shard path traversal %q", shard)
		}
	}
	joined := filepath.Join(dir, filepath.FromSlash(norm))
	rel, err := filepath.Rel(dir, joined)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return "", fmt.Errorf("autograd: shard path traversal %q", shard)
	}
	return joined, nil
}

func OpenShardedSafeTensors(indexPath string) (*ShardedSafeTensorIndex, error) {
	raw, err := os.ReadFile(indexPath)
	if err != nil {
		return nil, err
	}
	var data shardedIndexData
	if err := json.Unmarshal(raw, &data); err != nil {
		return nil, fmt.Errorf("autograd: invalid sharded safetensors index: %w", err)
	}
	absDir, err := filepath.Abs(filepath.Dir(indexPath))
	if err != nil {
		return nil, err
	}
	realDir := absDir
	if resolved, err := filepath.EvalSymlinks(absDir); err == nil {
		realDir = resolved
	}
	idx := &ShardedSafeTensorIndex{
		Metadata: data.Metadata,
		tensors:  make(map[string]*SafeTensorFile, len(data.WeightMap)),
		infos:    make(map[string]SafeTensorInfo, len(data.WeightMap)),
		shards:   map[string]*SafeTensorFile{},
	}
	closeOnError := func(err error) (*ShardedSafeTensorIndex, error) {
		idx.Close()
		return nil, err
	}
	for name, shard := range data.WeightMap {
		if name == "" {
			return closeOnError(fmt.Errorf("autograd: empty tensor name in sharded index"))
		}
		shardPath, err := resolveShardPath(absDir, shard)
		if err != nil {
			return closeOnError(err)
		}
		if resolved, err := filepath.EvalSymlinks(shardPath); err == nil {
			rel, err := filepath.Rel(realDir, resolved)
			if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
				return closeOnError(fmt.Errorf("autograd: shard path escapes index directory %q", shard))
			}
		}
		file, ok := idx.shards[shardPath]
		if !ok {
			file, err = OpenSafeTensorFile(shardPath)
			if err != nil {
				return closeOnError(err)
			}
			idx.shards[shardPath] = file
		}
		h, ok := file.entries[name]
		if !ok {
			return closeOnError(fmt.Errorf("autograd: missing tensor %s in shard %s", name, shard))
		}
		idx.tensors[name] = file
		idx.infos[name] = SafeTensorInfo{
			Name:        name,
			DType:       SafeTensorDType(h.DType),
			Shape:       slices.Clone(h.Shape),
			DataOffsets: h.Offsets,
		}
	}
	return idx, nil
}

func (s *ShardedSafeTensorIndex) Names() []string {
	names := make([]string, 0, len(s.infos))
	for name := range s.infos {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func (s *ShardedSafeTensorIndex) TensorInfo(name string) (SafeTensorInfo, bool) {
	info, ok := s.infos[name]
	if !ok {
		return SafeTensorInfo{}, false
	}
	info.Shape = slices.Clone(info.Shape)
	return info, true
}

func (s *ShardedSafeTensorIndex) ReadF32(name string) ([]float32, []int, error) {
	file, ok := s.tensors[name]
	if !ok {
		return nil, nil, fmt.Errorf("autograd: missing tensor %s", name)
	}
	return file.ReadF32(name)
}

func (s *ShardedSafeTensorIndex) Close() error {
	if s == nil {
		return nil
	}
	var errs []error
	for path, file := range s.shards {
		if file != nil {
			if err := file.Close(); err != nil {
				errs = append(errs, err)
			}
		}
		delete(s.shards, path)
	}
	return errors.Join(errs...)
}

func (m *Module) LoadShardedSafeTensors(indexPath string, opts LoadSafeTensorsOptions) (LoadSafeTensorsResult, error) {
	var res LoadSafeTensorsResult
	idx, err := OpenShardedSafeTensors(indexPath)
	if err != nil {
		return res, err
	}
	defer idx.Close()
	state, err := m.namedState()
	if err != nil {
		return res, err
	}
	validateTarget := func(name string, t *Tensor, info SafeTensorInfo) error {
		if t.DType != Float32 {
			return fmt.Errorf("autograd: unsupported dtype %s", t.DType)
		}
		if len(info.Shape) != len(t.Shape) {
			return fmt.Errorf("autograd: incompatible tensor %s", name)
		}
		if !slices.Equal(t.Shape, info.Shape) {
			return fmt.Errorf("autograd: shape mismatch %s", name)
		}
		return nil
	}
	matched := make([]string, 0, len(state))
	if opts.Strict {
		if len(idx.infos) != len(state) {
			return res, fmt.Errorf("autograd: safetensors entry count %d != %d", len(idx.infos), len(state))
		}
		for name, t := range state {
			info, ok := idx.infos[name]
			if !ok {
				return res, fmt.Errorf("autograd: missing tensor %s", name)
			}
			if err := validateTarget(name, t, info); err != nil {
				return res, err
			}
			matched = append(matched, name)
		}
	} else {
		for name, t := range state {
			info, ok := idx.infos[name]
			if !ok {
				res.MissingKeys = append(res.MissingKeys, name)
				continue
			}
			if err := validateTarget(name, t, info); err != nil {
				return res, err
			}
			matched = append(matched, name)
		}
		for _, name := range idx.Names() {
			if _, ok := state[name]; !ok {
				res.UnexpectedKeys = append(res.UnexpectedKeys, name)
			}
		}
		sort.Strings(res.MissingKeys)
		sort.Strings(res.UnexpectedKeys)
	}
	sort.Strings(matched)
	values := make(map[string][]float32, len(matched))
	for _, name := range matched {
		v, shape, err := idx.ReadF32(name)
		if err != nil {
			return res, err
		}
		info, _ := idx.TensorInfo(name)
		if !slices.Equal(shape, info.Shape) || len(v) != state[name].Numel() {
			return res, fmt.Errorf("autograd: invalid value count %s", name)
		}
		values[name] = v
	}
	for _, name := range matched {
		if err := state[name].CopyFrom(values[name]); err != nil {
			return res, err
		}
	}
	return res, nil
}
