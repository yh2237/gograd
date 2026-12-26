package autograd

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"sync/atomic"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

// HalfTensor stores 16-bit floating point data in 2 bytes per element, either
// as IEEE-754 binary16 or truncated/rounded bfloat16 bits.
type HalfTensor struct {
	Shape  []int
	DType  DType
	Device tensor.Device
	Data   []uint16
	buf    *cuda.Buffer
	closed atomic.Bool
}

func uint16Bytes(bits []uint16) []byte {
	if len(bits) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&bits[0])), len(bits)*2)
}

func NewFloat16(data []float32, shape []int, device tensor.Device) (*HalfTensor, error) {
	return newHalfFromFloat32(data, shape, Float16, device)
}

func NewBFloat16(data []float32, shape []int, device tensor.Device) (*HalfTensor, error) {
	return newHalfFromFloat32(data, shape, BFloat16, device)
}

func newHalfFromFloat32(data []float32, shape []int, dtype DType, device tensor.Device) (*HalfTensor, error) {
	if err := validateShape(shape); err != nil {
		return nil, err
	}
	if numel(shape) != len(data) {
		return nil, errors.New("autograd: shape/data mismatch")
	}
	switch dtype {
	case Float16, BFloat16:
	default:
		return nil, fmt.Errorf("autograd: unsupported half dtype %s", dtype)
	}
	bits := make([]uint16, len(data))
	if dtype == Float16 {
		for i, v := range data {
			bits[i] = float32ToFloat16(v)
		}
	} else {
		for i, v := range data {
			bits[i] = float32ToBFloat16(v)
		}
	}
	return NewHalfFromBits(bits, shape, dtype, device)
}

func NewHalfFromBits(bits []uint16, shape []int, dtype DType, device tensor.Device) (*HalfTensor, error) {
	switch dtype {
	case Float16, BFloat16:
	default:
		return nil, fmt.Errorf("autograd: unsupported half dtype %s", dtype)
	}
	if err := validateShape(shape); err != nil {
		return nil, err
	}
	n := numel(shape)
	if n != len(bits) {
		return nil, errors.New("autograd: shape/data mismatch")
	}
	if n > math.MaxInt/2 {
		return nil, errors.New("autograd: oversized shape")
	}
	h := &HalfTensor{Shape: append([]int(nil), shape...), DType: dtype, Device: device}
	switch device {
	case tensor.CPU:
		if len(bits) > 0 {
			h.Data = append([]uint16(nil), bits...)
		}
	case tensor.CUDA:
		if !cuda.Available() {
			return nil, cuda.ErrUnavailable
		}
		buf, err := cuda.Alloc(n * 2)
		if err != nil {
			return nil, err
		}
		if n > 0 {
			if err := buf.CopyFromHost(uint16Bytes(bits)); err != nil {
				buf.Free()
				return nil, err
			}
		}
		h.buf = buf
	default:
		return nil, errors.New("autograd: invalid device")
	}
	return h, nil
}

func (h *HalfTensor) checkOpen() error {
	if h == nil || h.closed.Load() {
		return errors.New("autograd: half tensor is closed")
	}
	if h.DType != Float16 && h.DType != BFloat16 {
		return fmt.Errorf("autograd: unsupported half dtype %s", h.DType)
	}
	if h.Device != tensor.CPU && h.Device != tensor.CUDA {
		return errors.New("autograd: invalid device")
	}
	return nil
}

func (t *Tensor) ToFloat16() (*HalfTensor, error) {
	return t.toHalf(Float16)
}

func (t *Tensor) ToBFloat16() (*HalfTensor, error) {
	return t.toHalf(BFloat16)
}

func (t *Tensor) toHalf(dtype DType) (*HalfTensor, error) {
	if t == nil {
		return nil, errors.New("autograd: nil tensor")
	}
	if err := t.checkOpen(); err != nil {
		return nil, err
	}
	if t.DType != Float32 {
		return nil, fmt.Errorf("autograd: unsupported dtype %s", t.DType)
	}
	if t.Device != tensor.CPU && t.Device != tensor.CUDA {
		return nil, errors.New("autograd: invalid device")
	}
	n := t.Numel()
	if n > math.MaxInt/2 {
		return nil, errors.New("autograd: oversized shape")
	}
	src := t
	if !t.IsContiguous() {
		src = t.Contiguous()
		defer src.Close()
	}
	if t.Device == tensor.CPU {
		bits := make([]uint16, n)
		if dtype == Float16 {
			for i := 0; i < n; i++ {
				bits[i] = float32ToFloat16(src.Data[i])
			}
		} else {
			for i := 0; i < n; i++ {
				bits[i] = float32ToBFloat16(src.Data[i])
			}
		}
		return &HalfTensor{
			Shape:  append([]int(nil), t.Shape...),
			DType:  dtype,
			Device: tensor.CPU,
			Data:   bits,
		}, nil
	}
	if !cuda.Available() {
		return nil, cuda.ErrUnavailable
	}
	buf, err := cuda.Alloc(n * 2)
	if err != nil {
		return nil, err
	}
	if n > 0 {
		cudaF32ToHalf(src.buf, buf, n, dtype)
	}
	return &HalfTensor{
		Shape:  append([]int(nil), t.Shape...),
		DType:  dtype,
		Device: tensor.CUDA,
		buf:    buf,
	}, nil
}

func (h *HalfTensor) ToFloat32() (*Tensor, error) {
	if err := h.checkOpen(); err != nil {
		return nil, err
	}
	n := h.Numel()
	if n > math.MaxInt/4 {
		return nil, errors.New("autograd: oversized shape")
	}
	switch h.Device {
	case tensor.CPU:
		if len(h.Data) != n {
			return nil, errors.New("autograd: invalid half storage")
		}
		values := make([]float32, n)
		if h.DType == Float16 {
			for i, b := range h.Data {
				values[i] = float16ToFloat32(b)
			}
		} else {
			for i, b := range h.Data {
				values[i] = bfloat16ToFloat32(b)
			}
		}
		return newCPUTensor(values, append([]int(nil), h.Shape...), false), nil
	case tensor.CUDA:
		if !cuda.Available() {
			return nil, cuda.ErrUnavailable
		}
		if n > 0 && h.buf == nil {
			return nil, errors.New("autograd: half tensor has no device buffer")
		}
		buf, err := cuda.Alloc(n * 4)
		if err != nil {
			return nil, err
		}
		if n > 0 {
			cudaHalfToF32(h.buf, buf, n, h.DType)
		}
		t := &Tensor{DType: Float32, Device: tensor.CUDA, buf: buf, storage: deviceStorage(buf)}
		t.initShapeStrides(h.Shape)
		return t, nil
	default:
		return nil, errors.New("autograd: invalid device")
	}
}

func (h *HalfTensor) ToHostFloat32() ([]float32, error) {
	if err := h.checkOpen(); err != nil {
		return nil, err
	}
	n := h.Numel()
	var bits []uint16
	switch h.Device {
	case tensor.CPU:
		if len(h.Data) != n {
			return nil, errors.New("autograd: invalid half storage")
		}
		bits = h.Data
	case tensor.CUDA:
		if n > 0 && h.buf == nil {
			return nil, errors.New("autograd: half tensor has no device buffer")
		}
		bits = make([]uint16, n)
		if n > 0 {
			if err := h.buf.CopyToHost(uint16Bytes(bits)); err != nil {
				return nil, err
			}
		}
	default:
		return nil, errors.New("autograd: invalid device")
	}
	out := make([]float32, n)
	if h.DType == Float16 {
		for i, b := range bits {
			out[i] = float16ToFloat32(b)
		}
	} else {
		for i, b := range bits {
			out[i] = bfloat16ToFloat32(b)
		}
	}
	return out, nil
}

func (h *HalfTensor) ToDevice(device tensor.Device) (*HalfTensor, error) {
	if err := h.checkOpen(); err != nil {
		return nil, err
	}
	if device != tensor.CPU && device != tensor.CUDA {
		return nil, errors.New("autograd: invalid device")
	}
	n := h.Numel()
	if n > math.MaxInt/2 {
		return nil, errors.New("autograd: oversized shape")
	}
	shape := append([]int(nil), h.Shape...)
	if device == tensor.CUDA && !cuda.Available() {
		return nil, cuda.ErrUnavailable
	}
	switch {
	case h.Device == tensor.CPU && device == tensor.CPU:
		if len(h.Data) != n {
			return nil, errors.New("autograd: invalid half storage")
		}
		var bits []uint16
		if n > 0 {
			bits = append([]uint16(nil), h.Data...)
		}
		return &HalfTensor{Shape: shape, DType: h.DType, Device: tensor.CPU, Data: bits}, nil
	case h.Device == tensor.CPU && device == tensor.CUDA:
		if len(h.Data) != n {
			return nil, errors.New("autograd: invalid half storage")
		}
		return NewHalfFromBits(h.Data, shape, h.DType, tensor.CUDA)
	case h.Device == tensor.CUDA && device == tensor.CPU:
		if n > 0 && h.buf == nil {
			return nil, errors.New("autograd: half tensor has no device buffer")
		}
		var bits []uint16
		if n > 0 {
			bits = make([]uint16, n)
			if err := h.buf.CopyToHost(uint16Bytes(bits)); err != nil {
				return nil, err
			}
		}
		return &HalfTensor{Shape: shape, DType: h.DType, Device: tensor.CPU, Data: bits}, nil
	default:
		if n > 0 && h.buf == nil {
			return nil, errors.New("autograd: half tensor has no device buffer")
		}
		buf, err := cuda.Alloc(n * 2)
		if err != nil {
			return nil, err
		}
		if n > 0 {
			if err := buf.CopyFromBuffer(h.buf); err != nil {
				buf.Free()
				return nil, err
			}
		}
		return &HalfTensor{Shape: shape, DType: h.DType, Device: tensor.CUDA, buf: buf}, nil
	}
}

func (h *HalfTensor) Numel() int {
	if h == nil {
		return 0
	}
	return numel(h.Shape)
}

func (h *HalfTensor) Bytes() int {
	if h == nil {
		return 0
	}
	n := h.Numel()
	if n > math.MaxInt/2 {
		return 0
	}
	return n * 2
}

func (h *HalfTensor) Close() {
	if h == nil || h.closed.Swap(true) {
		return
	}
	if h.buf != nil {
		h.buf.Free()
		h.buf = nil
	}
	h.Data = nil
}

type HalfLinear struct {
	Weight *HalfTensor
	Bias   *Tensor
}

func NewHalfLinear(layer *LinearLayer, dtype DType) (*HalfLinear, error) {
	if layer == nil || layer.Weight == nil {
		return nil, errors.New("autograd: invalid LinearLayer")
	}
	if dtype != Float16 && dtype != BFloat16 {
		return nil, fmt.Errorf("autograd: unsupported half dtype %s", dtype)
	}
	if len(layer.Weight.Shape) != 2 || layer.Weight.Shape[0] < 0 || layer.Weight.Shape[1] < 0 {
		return nil, errors.New("autograd: invalid Linear weight")
	}
	var weight *HalfTensor
	var err error
	if dtype == Float16 {
		weight, err = layer.Weight.ToFloat16()
	} else {
		weight, err = layer.Weight.ToBFloat16()
	}
	if err != nil {
		return nil, err
	}
	var bias *Tensor
	if layer.Bias != nil {
		out := layer.Weight.Shape[0]
		if len(layer.Bias.Shape) != 1 || layer.Bias.Shape[0] != out || layer.Bias.Device != layer.Weight.Device {
			weight.Close()
			return nil, errors.New("autograd: invalid Linear bias")
		}
		bias = layer.Bias.Detach()
	}
	return &HalfLinear{Weight: weight, Bias: bias}, nil
}

func (l *HalfLinear) Close() {
	if l == nil {
		return
	}
	if l.Weight != nil {
		l.Weight.Close()
		l.Weight = nil
	}
	if l.Bias != nil {
		l.Bias.Close()
		l.Bias = nil
	}
}

func (l *HalfLinear) Forward(x *Tensor) *Tensor {
	if l == nil || l.Weight == nil {
		panic("autograd: invalid HalfLinear")
	}
	if err := l.Weight.checkOpen(); err != nil {
		panic(err)
	}
	if x == nil {
		panic("autograd: nil HalfLinear input")
	}
	if err := x.checkOpen(); err != nil {
		panic(err)
	}
	if len(x.Shape) < 1 || len(l.Weight.Shape) != 2 {
		panic("autograd: invalid HalfLinear rank")
	}
	if x.Device != l.Weight.Device {
		panic("autograd: HalfLinear device mismatch")
	}
	in := x.Shape[len(x.Shape)-1]
	if in != l.Weight.Shape[1] {
		panic("autograd: invalid HalfLinear dimensions")
	}
	out := l.Weight.Shape[0]
	if l.Bias != nil {
		if err := l.Bias.checkOpen(); err != nil {
			panic(err)
		}
		if l.Bias.Device != x.Device || len(l.Bias.Shape) != 1 || l.Bias.Shape[0] != out {
			panic("autograd: invalid HalfLinear bias")
		}
	}
	src := x
	if !x.IsContiguous() {
		src = x.Contiguous()
		defer src.Close()
	}
	outShape := append([]int(nil), src.Shape...)
	outShape[len(outShape)-1] = out
	rows := numel(src.Shape[:len(src.Shape)-1])
	switch src.Device {
	case tensor.CPU:
		return l.forwardCPU(src, rows, in, out, outShape)
	case tensor.CUDA:
		return l.forwardCUDA(src, rows, in, out, outShape)
	default:
		panic("autograd: invalid HalfLinear device")
	}
}

func (l *HalfLinear) forwardCPU(x *Tensor, rows, in, out int, outShape []int) *Tensor {
	n := rows * out
	outData := cpuAllocUninit(n)
	wBits := l.Weight.Data
	if len(wBits) != out*in {
		panic("autograd: invalid HalfLinear weight storage")
	}
	if n > 0 {
		if in == 0 {
			clear(outData)
		} else {
			wf := cpuAllocUninit(out * in)
			if l.Weight.DType == Float16 {
				for i, b := range wBits {
					wf[i] = float16ToFloat32(b)
				}
			} else {
				for i, b := range wBits {
					wf[i] = bfloat16ToFloat32(b)
				}
			}
			tensor.SGEMMOp(outData, x.Data, wf, rows, out, in, false, true)
			cpuRelease(wf)
		}
		if l.Bias != nil {
			if len(l.Bias.Data) != out {
				panic("autograd: invalid HalfLinear bias storage")
			}
			bd := l.Bias.Data
			parallelForWork(rows, out, func(startRow, endRow int) {
				for row := startRow; row < endRow; row++ {
					base := row * out
					avxAddAccum(outData[base:base+out], bd)
				}
			})
		}
	}
	return result(outData, outShape, []*Tensor{x}, nil)
}

func (l *HalfLinear) forwardCUDA(x *Tensor, rows, in, out int, outShape []int) *Tensor {
	n := rows * out
	if n > math.MaxInt/4 {
		panic("autograd: oversized shape")
	}
	buf, err := cuda.Alloc(n * 4)
	if err != nil {
		panic(err)
	}
	if n > 0 {
		if in == 0 {
			if err := buf.Memset(0, buf.Size()); err != nil {
				buf.Free()
				panic(err)
			}
		} else {
			switch l.Weight.DType {
			case BFloat16:
				x16, err := cuda.Alloc(rows * in * 2)
				if err != nil {
					buf.Free()
					panic(err)
				}
				cudaF32ToHalf(x.buf, x16, rows*in, BFloat16)
				err = blas().GemmRowMajorBF16(rows, out, in, false, true, 1, ptr(x16), ptr(l.Weight.buf), 0, ptr(buf))
				x16.Free()
				if err != nil {
					buf.Free()
					panic(err)
				}
			case Float16:
				wf, err := cuda.Alloc(out * in * 4)
				if err != nil {
					buf.Free()
					panic(err)
				}
				cudaHalfToF32(l.Weight.buf, wf, out*in, Float16)
				err = blas().SgemmRowMajorNT(rows, out, in, 1, ptr(x.buf), in, ptr(wf), in, 0, ptr(buf), out)
				wf.Free()
				if err != nil {
					buf.Free()
					panic(err)
				}
			default:
				buf.Free()
				panic("autograd: invalid HalfLinear dtype")
			}
		}
		if l.Bias != nil {
			if l.Bias.buf == nil {
				buf.Free()
				panic("autograd: invalid HalfLinear bias buffer")
			}
			cudaHalfBiasAdd(buf, l.Bias.buf, n, out)
		}
	}
	return resultGPU(buf, outShape, []*Tensor{x}, nil)
}

func halfDTypeTag(dtype DType) (string, error) {
	switch dtype {
	case Float16:
		return "F16", nil
	case BFloat16:
		return "BF16", nil
	default:
		return "", fmt.Errorf("autograd: unsupported half dtype %s", dtype)
	}
}

func halfDTypeFromTag(tag string) (DType, bool) {
	switch tag {
	case "F16":
		return Float16, true
	case "BF16":
		return BFloat16, true
	default:
		return "", false
	}
}

func SaveSafeTensorsHalf(path string, tensors map[string]*HalfTensor) error {
	names := make([]string, 0, len(tensors))
	for name := range tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	header := make(map[string]any, len(names))
	offset := 0
	for _, name := range names {
		t := tensors[name]
		if name == "__metadata__" || t == nil {
			return fmt.Errorf("autograd: incompatible tensor %s", name)
		}
		if err := t.checkOpen(); err != nil {
			return fmt.Errorf("autograd: incompatible tensor %s: %w", name, err)
		}
		tag, err := halfDTypeTag(t.DType)
		if err != nil {
			return err
		}
		if err := validateShape(t.Shape); err != nil {
			return fmt.Errorf("autograd: incompatible tensor %s: %w", name, err)
		}
		count := t.Numel()
		switch t.Device {
		case tensor.CPU:
			if len(t.Data) != count {
				return fmt.Errorf("autograd: incompatible tensor %s", name)
			}
		case tensor.CUDA:
			if count > 0 && t.buf == nil {
				return fmt.Errorf("autograd: incompatible tensor %s", name)
			}
		}
		if count > (math.MaxInt-offset)/2 {
			return fmt.Errorf("autograd: oversized tensor data")
		}
		end := offset + count*2
		header[name] = safeHeader{tag, append([]int{}, t.Shape...), [2]int{offset, end}}
		offset = end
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
	tmpName := file.Name()
	defer os.Remove(tmpName)
	defer file.Close()
	var prefix [8]byte
	binary.LittleEndian.PutUint64(prefix[:], uint64(len(h)))
	if _, err := file.Write(prefix[:]); err != nil {
		return err
	}
	if _, err := file.Write(h); err != nil {
		return err
	}
	var scratch [safeTensorChunkValues * 2]byte
	for _, name := range names {
		t := tensors[name]
		n := t.Numel()
		if n == 0 {
			continue
		}
		if t.Device == tensor.CUDA {
			raw := make([]byte, n*2)
			if err := t.buf.CopyToHost(raw); err != nil {
				return err
			}
			for chunk := range slices.Chunk(raw, safeTensorChunkValues*2) {
				if _, err := file.Write(chunk); err != nil {
					return err
				}
			}
			continue
		}
		for chunk := range slices.Chunk(t.Data, safeTensorChunkValues) {
			for i, bits := range chunk {
				binary.LittleEndian.PutUint16(scratch[i*2:], bits)
			}
			if _, err := file.Write(scratch[:len(chunk)*2]); err != nil {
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
	return os.Rename(tmpName, path)
}

func closeHalfMap(tensors map[string]*HalfTensor) {
	for _, t := range tensors {
		if t != nil {
			t.Close()
		}
	}
}

func LoadSafeTensorsHalf(path string, device tensor.Device) (map[string]*HalfTensor, error) {
	if device != tensor.CPU && device != tensor.CUDA {
		return nil, errors.New("autograd: invalid device")
	}
	if device == tensor.CUDA && !cuda.Available() {
		return nil, cuda.ErrUnavailable
	}
	file, err := OpenSafeTensorFile(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	names := file.Names()
	out := make(map[string]*HalfTensor, len(names))
	cleanup := func(err error) (map[string]*HalfTensor, error) {
		closeHalfMap(out)
		return nil, err
	}
	for _, name := range names {
		h := file.entries[name]
		dtype, ok := halfDTypeFromTag(h.DType)
		if !ok {
			return cleanup(fmt.Errorf("autograd: incompatible dtype %s for %s", h.DType, name))
		}
		count, err := safeNumel(h.Shape, math.MaxInt/2)
		if err != nil {
			return cleanup(fmt.Errorf("autograd: invalid shape %s: %w", name, err))
		}
		if h.Offsets[1]-h.Offsets[0] != count*2 {
			return cleanup(fmt.Errorf("autograd: invalid offsets %s", name))
		}
		shape := append([]int(nil), h.Shape...)
		offset := file.dataBase + int64(h.Offsets[0])
		if device == tensor.CPU {
			bits := make([]uint16, count)
			raw := make([]byte, min(count, safeTensorChunkValues)*2)
			for chunk := range slices.Chunk(bits, safeTensorChunkValues) {
				size := len(chunk) * 2
				if _, err := file.file.ReadAt(raw[:size], offset); err != nil {
					return cleanup(fmt.Errorf("autograd: read %s: %w", name, err))
				}
				for i := range chunk {
					chunk[i] = binary.LittleEndian.Uint16(raw[i*2:])
				}
				offset += int64(size)
			}
			out[name] = &HalfTensor{Shape: shape, DType: dtype, Device: tensor.CPU, Data: bits}
			continue
		}
		raw := make([]byte, count*2)
		for chunk := range slices.Chunk(raw, safeTensorChunkValues*2) {
			if _, err := file.file.ReadAt(chunk, offset); err != nil {
				return cleanup(fmt.Errorf("autograd: read %s: %w", name, err))
			}
			offset += int64(len(chunk))
		}
		buf, err := cuda.Alloc(count * 2)
		if err != nil {
			return cleanup(err)
		}
		if count > 0 {
			if err := buf.CopyFromHost(raw); err != nil {
				buf.Free()
				return cleanup(err)
			}
		}
		out[name] = &HalfTensor{Shape: shape, DType: dtype, Device: tensor.CUDA, buf: buf}
	}
	return out, nil
}
