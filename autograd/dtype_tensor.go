package autograd

import (
	"errors"
	"math"
	"slices"

	"github.com/yh2237/gograd/tensor"
)

const (
	Float64  DType = "float64"
	Int32    DType = "int32"
	Int64    DType = "int64"
	Bool     DType = "bool"
	Float16  DType = "float16"
	BFloat16 DType = "bfloat16"
)

func (d DType) String() string { return string(d) }

type IntTensor struct {
	Data    []int64
	Shape   []int
	Strides []int
	DType   DType
}

type BoolTensor struct {
	Data    []bool
	Shape   []int
	Strides []int
	DType   DType
}

func NewInt64(data []int64, shape []int) (*IntTensor, error) {
	if err := validateShape(shape); err != nil {
		return nil, err
	}
	if numel(shape) != len(data) {
		return nil, errors.New("autograd: shape/data mismatch")
	}
	return &IntTensor{
		Data:    append([]int64(nil), data...),
		Shape:   append([]int(nil), shape...),
		Strides: strides(shape),
		DType:   Int64,
	}, nil
}

func NewInt32(data []int32, shape []int) (*IntTensor, error) {
	values := make([]int64, len(data))
	for i, v := range data {
		values[i] = int64(v)
	}
	t, err := NewInt64(values, shape)
	if err != nil {
		return nil, err
	}
	t.DType = Int32
	return t, nil
}

func ArangeInt(start, end, step int64) (*IntTensor, error) {
	if step == 0 {
		return nil, errors.New("autograd: ArangeInt step must be non-zero")
	}
	var data []int64
	if step > 0 {
		for v := start; v < end; v += step {
			data = append(data, v)
			if v > math.MaxInt64-step {
				break
			}
		}
	} else {
		for v := start; v > end; v += step {
			data = append(data, v)
			if v < math.MinInt64-step {
				break
			}
		}
	}
	return NewInt64(data, []int{len(data)})
}

func (t *IntTensor) Numel() int {
	return numel(t.Shape)
}

func (t *IntTensor) ToInts() []int {
	out := make([]int, len(t.Data))
	for i, v := range t.Data {
		out[i] = int(v)
	}
	return out
}

func (t *IntTensor) ToFloat32(device tensor.Device) (*Tensor, error) {
	values := make([]float32, len(t.Data))
	for i, v := range t.Data {
		values[i] = float32(v)
	}
	return New(values, append([]int(nil), t.Shape...), device, false)
}

func (t *IntTensor) Reshape(shape ...int) (*IntTensor, error) {
	s, err := inferShape(shape, t.Numel())
	if err != nil {
		return nil, err
	}
	if numel(s) != t.Numel() {
		return nil, errors.New("autograd: reshape size")
	}
	return &IntTensor{
		Data:    append([]int64(nil), t.Data...),
		Shape:   s,
		Strides: strides(s),
		DType:   t.DType,
	}, nil
}

func NewBool(data []bool, shape []int) (*BoolTensor, error) {
	if err := validateShape(shape); err != nil {
		return nil, err
	}
	if numel(shape) != len(data) {
		return nil, errors.New("autograd: shape/data mismatch")
	}
	return &BoolTensor{
		Data:    append([]bool(nil), data...),
		Shape:   append([]int(nil), shape...),
		Strides: strides(shape),
		DType:   Bool,
	}, nil
}

func (t *BoolTensor) Numel() int {
	return numel(t.Shape)
}

func (t *BoolTensor) Not() *BoolTensor {
	out := make([]bool, len(t.Data))
	for i, v := range t.Data {
		out[i] = !v
	}
	r, err := NewBool(out, t.Shape)
	if err != nil {
		panic(err)
	}
	return r
}

func (t *BoolTensor) And(other *BoolTensor) *BoolTensor {
	if !slices.Equal(t.Shape, other.Shape) {
		panic("autograd: bool shape mismatch")
	}
	out := make([]bool, len(t.Data))
	for i, v := range t.Data {
		out[i] = v && other.Data[i]
	}
	r, err := NewBool(out, t.Shape)
	if err != nil {
		panic(err)
	}
	return r
}

func (t *BoolTensor) Or(other *BoolTensor) *BoolTensor {
	if !slices.Equal(t.Shape, other.Shape) {
		panic("autograd: bool shape mismatch")
	}
	out := make([]bool, len(t.Data))
	for i, v := range t.Data {
		out[i] = v || other.Data[i]
	}
	r, err := NewBool(out, t.Shape)
	if err != nil {
		panic(err)
	}
	return r
}

func (t *BoolTensor) Any() bool {
	for _, v := range t.Data {
		if v {
			return true
		}
	}
	return false
}

func (t *BoolTensor) All() bool {
	for _, v := range t.Data {
		if !v {
			return false
		}
	}
	return true
}

func (t *BoolTensor) ToFloat32(device tensor.Device) (*Tensor, error) {
	values := make([]float32, len(t.Data))
	for i, v := range t.Data {
		if v {
			values[i] = 1
		}
	}
	return New(values, append([]int(nil), t.Shape...), device, false)
}

func compareTensor(a, b *Tensor, op func(float32, float32) bool) *BoolTensor {
	if !slices.Equal(a.Shape, b.Shape) {
		panic("autograd: comparison shape mismatch")
	}
	av, err := a.ToHost()
	if err != nil {
		panic(err)
	}
	bv, err := b.ToHost()
	if err != nil {
		panic(err)
	}
	out := make([]bool, len(av))
	for i := range av {
		out[i] = op(av[i], bv[i])
	}
	r, err := NewBool(out, a.Shape)
	if err != nil {
		panic(err)
	}
	return r
}

func Eq(a, b *Tensor) *BoolTensor {
	return compareTensor(a, b, func(x, y float32) bool { return x == y })
}

func Gt(a, b *Tensor) *BoolTensor {
	return compareTensor(a, b, func(x, y float32) bool { return x > y })
}

func Lt(a, b *Tensor) *BoolTensor {
	return compareTensor(a, b, func(x, y float32) bool { return x < y })
}

func Ge(a, b *Tensor) *BoolTensor {
	return compareTensor(a, b, func(x, y float32) bool { return x >= y })
}

func Le(a, b *Tensor) *BoolTensor {
	return compareTensor(a, b, func(x, y float32) bool { return x <= y })
}

func Ne(a, b *Tensor) *BoolTensor {
	return compareTensor(a, b, func(x, y float32) bool { return x != y })
}

func EmbeddingTensor(weight *Tensor, ids *IntTensor) *Tensor {
	dispatchBackend("embedding", weight.Device)
	return Embedding(weight, ids.ToInts(), ids.Shape)
}

func GatherTensor(a *Tensor, axis int, indices *IntTensor) *Tensor {
	dispatchBackend("gather", a.Device)
	return Gather(a, axis, indices.ToInts(), indices.Shape)
}

func IndexSelectTensor(a *Tensor, axis int, indices *IntTensor) *Tensor {
	dispatchBackend("index_select", a.Device)
	return IndexSelect(a, axis, indices.ToInts())
}

func WhereTensor(cond *BoolTensor, x, y *Tensor) *Tensor {
	dispatchBackend("where", x.Device)
	return Where(cond.Data, x, y)
}

func MaskedFillTensor(a *Tensor, mask *BoolTensor, value float32) *Tensor {
	dispatchBackend("masked_fill", a.Device)
	return MaskedFill(a, mask.Data, value)
}

func CrossEntropyTensor(logits *Tensor, targets *IntTensor, ignoreIndex int) *Tensor {
	dispatchBackend("cross_entropy", logits.Device)
	return CrossEntropy(logits, targets.ToInts(), ignoreIndex)
}

func ArgMaxTensor(a *Tensor, axis int) *IntTensor {
	indices, shape := ArgMax(a, axis)
	data := make([]int64, len(indices))
	for i, v := range indices {
		data[i] = int64(v)
	}
	t, err := NewInt64(data, shape)
	if err != nil {
		panic(err)
	}
	return t
}

func ArgMinTensor(a *Tensor, axis int) *IntTensor {
	indices, shape := ArgMin(a, axis)
	data := make([]int64, len(indices))
	for i, v := range indices {
		data[i] = int64(v)
	}
	t, err := NewInt64(data, shape)
	if err != nil {
		panic(err)
	}
	return t
}
