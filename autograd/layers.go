package autograd

import (
	"fmt"
	"math"
	"math/rand"
	"sync/atomic"

	"github.com/yh2237/gograd/tensor"
)

// ParameterizedLayer exposes a module's named state for composition.
type ParameterizedLayer interface{ StateModule() *Module }

func layerParameter(shape []int, device tensor.Device, init func(int) float32) (*Tensor, error) {
	if err := validateShape(shape); err != nil {
		return nil, err
	}
	v := make([]float32, numel(shape))
	for i := range v {
		v[i] = init(i)
	}
	return New(v, shape, device, true)
}

// EmbeddingLayer accepts flattened indices with an explicit leading shape.
type EmbeddingLayer struct {
	Module     Module
	Weight     *Tensor
	PaddingIdx int
}

func NewEmbeddingLayer(count, width, paddingIdx int, device tensor.Device, rng *rand.Rand) (*EmbeddingLayer, error) {
	if count < 1 || width < 1 || paddingIdx < -1 || paddingIdx >= count {
		return nil, fmt.Errorf("autograd: invalid Embedding dimensions")
	}
	w, err := layerParameter([]int{count, width}, device, func(int) float32 { return float32(rng.NormFloat64()) })
	if err != nil {
		return nil, err
	}
	l := &EmbeddingLayer{Weight: w, PaddingIdx: paddingIdx}
	l.Module.Parameters = []Parameter{{"weight", w}}
	return l, nil
}
func (l *EmbeddingLayer) StateModule() *Module { return &l.Module }
func (l *EmbeddingLayer) Train(training bool)  { l.Module.Train(training) }
func (l *EmbeddingLayer) Forward(ids []int, shape []int) *Tensor {
	return EmbeddingWithPadding(l.Weight, ids, shape, l.PaddingIdx)
}

// Conv1dLayer uses batch-time-channel activations and PyTorch [out,in,k] weights.
type Conv1dLayer struct {
	Module       Module
	Weight, Bias *Tensor
	Dilation     int
	Stride       int
	Padding      int
	Options      *Conv1dOptions
}

func newConv1dLayer(in, out, kernel int, opts Conv1dOptions, bias bool, device tensor.Device, rng *rand.Rand) (*Conv1dLayer, error) {
	if in < 1 || out < 1 || kernel < 1 || opts.Stride < 1 || opts.Dilation < 1 || opts.Padding < 0 || opts.Groups < 1 || in%opts.Groups != 0 || out%opts.Groups != 0 {
		return nil, fmt.Errorf("autograd: invalid Conv1d dimensions")
	}
	groupIn := in / opts.Groups
	bound := float64(1) / math.Sqrt(float64(groupIn*kernel))
	init := func(int) float32 { return float32((rng.Float64()*2 - 1) * bound) }
	w, e := layerParameter([]int{out, groupIn, kernel}, device, init)
	if e != nil {
		return nil, e
	}
	var b *Tensor
	if bias {
		b, e = layerParameter([]int{out}, device, init)
		if e != nil {
			w.Close()
			return nil, e
		}
	}
	l := &Conv1dLayer{Weight: w, Bias: b, Dilation: opts.Dilation, Stride: opts.Stride, Padding: opts.Padding}
	l.Module.Parameters = []Parameter{{"weight", w}}
	if b != nil {
		l.Module.Parameters = append(l.Module.Parameters, Parameter{"bias", b})
	}
	return l, nil
}

func NewConv1dLayer(in, out, kernel, dilation int, device tensor.Device, rng *rand.Rand) (*Conv1dLayer, error) {
	if in < 1 || out < 1 || kernel < 1 || kernel%2 == 0 || dilation < 1 {
		return nil, fmt.Errorf("autograd: invalid Conv1d dimensions")
	}
	bound := float64(1) / math.Sqrt(float64(in*kernel))
	init := func(int) float32 { return float32((rng.Float64()*2 - 1) * bound) }
	w, e := layerParameter([]int{out, in, kernel}, device, init)
	if e != nil {
		return nil, e
	}
	b, e := layerParameter([]int{out}, device, init)
	if e != nil {
		w.Close()
		return nil, e
	}
	l := &Conv1dLayer{Weight: w, Bias: b, Dilation: dilation}
	l.Module.Parameters = []Parameter{{"weight", w}, {"bias", b}}
	return l, nil
}
func (l *Conv1dLayer) StateModule() *Module {
	params := []Parameter{{Name: "weight", Value: l.Weight}}
	if l.Bias != nil {
		params = append(params, Parameter{Name: "bias", Value: l.Bias})
	}
	l.Module.Parameters = params
	return &l.Module
}
func (l *Conv1dLayer) Train(training bool) { l.Module.Train(training) }
func (l *Conv1dLayer) Forward(x *Tensor) *Tensor {
	if l.Options != nil {
		return Conv1dWithOptions(x, l.Weight, l.Bias, *l.Options)
	}
	if l.Stride == 0 {
		return Conv1dGEMM(x, l.Weight, l.Bias, l.Dilation)
	}
	return Conv1dGEMMStride(x, l.Weight, l.Bias, l.Stride, l.Padding, l.Dilation)
}

// NewConv1dLayerWithOptions creates a convolution layer with explicit layout and
// grouping options. Weight always has shape [out, in/groups, kernel].
func NewConv1dLayerWithOptions(in, out, kernel int, opts Conv1dOptions, bias bool, device tensor.Device, rng *rand.Rand) (*Conv1dLayer, error) {
	normalized := normalizeConv1dOptions(opts)
	l, err := newConv1dLayer(in, out, kernel, normalized, bias, device, rng)
	if err != nil {
		return nil, err
	}
	l.Options = &normalized
	return l, nil
}

// NewConv1dStrideLayer creates a convolution layer with explicit stride and padding.
func NewConv1dStrideLayer(in, out, kernel, stride, padding, dilation int, device tensor.Device, rng *rand.Rand) (*Conv1dLayer, error) {
	if in < 1 || out < 1 || kernel < 1 || stride < 1 || padding < 0 || dilation < 1 {
		return nil, fmt.Errorf("autograd: invalid Conv1d dimensions")
	}
	bound := float64(1) / math.Sqrt(float64(in*kernel))
	init := func(int) float32 { return float32((rng.Float64()*2 - 1) * bound) }
	w, e := layerParameter([]int{out, in, kernel}, device, init)
	if e != nil {
		return nil, e
	}
	b, e := layerParameter([]int{out}, device, init)
	if e != nil {
		w.Close()
		return nil, e
	}
	l := &Conv1dLayer{Weight: w, Bias: b, Dilation: dilation, Stride: stride, Padding: padding}
	l.Module.Parameters = []Parameter{{"weight", w}, {"bias", b}}
	return l, nil
}

type LayerNormLayer struct {
	Module       Module
	Weight, Bias *Tensor
	Eps          float32
}

func NewLayerNormLayer(width int, eps float32, device tensor.Device) (*LayerNormLayer, error) {
	if width < 1 || eps < 0 || math.IsNaN(float64(eps)) || math.IsInf(float64(eps), 0) {
		return nil, fmt.Errorf("autograd: invalid LayerNorm width or epsilon")
	}
	w, e := layerParameter([]int{width}, device, func(int) float32 { return 1 })
	if e != nil {
		return nil, e
	}
	b, e := Zeros([]int{width}, device, true)
	if e != nil {
		w.Close()
		return nil, e
	}
	l := &LayerNormLayer{Weight: w, Bias: b, Eps: eps}
	l.Module.Parameters = []Parameter{{"weight", w}, {"bias", b}}
	return l, nil
}
func (l *LayerNormLayer) StateModule() *Module      { return &l.Module }
func (l *LayerNormLayer) Train(training bool)       { l.Module.Train(training) }
func (l *LayerNormLayer) Forward(x *Tensor) *Tensor { return LayerNorm(x, l.Weight, l.Bias, l.Eps) }

// RMSNormLayer normalizes the last axis by its root mean square and scales it.
type RMSNormLayer struct {
	Module Module
	Weight *Tensor
	Eps    float32
}

func NewRMSNormLayer(width int, eps float32, device tensor.Device) (*RMSNormLayer, error) {
	if width < 1 || eps <= 0 || math.IsNaN(float64(eps)) || math.IsInf(float64(eps), 0) {
		return nil, fmt.Errorf("autograd: invalid RMSNorm width or epsilon")
	}
	w, e := layerParameter([]int{width}, device, func(int) float32 { return 1 })
	if e != nil {
		return nil, e
	}
	l := &RMSNormLayer{Weight: w, Eps: eps}
	l.Module.Parameters = []Parameter{{"weight", w}}
	return l, nil
}
func (l *RMSNormLayer) StateModule() *Module      { return &l.Module }
func (l *RMSNormLayer) Train(training bool)       { l.Module.Train(training) }
func (l *RMSNormLayer) Forward(x *Tensor) *Tensor { return RMSNormLast(x, l.Weight, l.Eps) }

// GroupNormLayer normalizes each sample across time and channels per group.
type GroupNormLayer struct {
	Module       Module
	Weight, Bias *Tensor
	Groups       int
	Eps          float32
}

func NewGroupNormLayer(channels, groups int, eps float32, device tensor.Device) (*GroupNormLayer, error) {
	if channels < 1 || groups < 1 || channels%groups != 0 || eps <= 0 || math.IsNaN(float64(eps)) || math.IsInf(float64(eps), 0) {
		return nil, fmt.Errorf("autograd: invalid GroupNorm dimensions")
	}
	w, e := layerParameter([]int{channels}, device, func(int) float32 { return 1 })
	if e != nil {
		return nil, e
	}
	b, e := Zeros([]int{channels}, device, true)
	if e != nil {
		w.Close()
		return nil, e
	}
	l := &GroupNormLayer{Weight: w, Bias: b, Groups: groups, Eps: eps}
	l.Module.Parameters = []Parameter{{"weight", w}, {"bias", b}}
	return l, nil
}
func (l *GroupNormLayer) StateModule() *Module { return &l.Module }
func (l *GroupNormLayer) Train(training bool)  { l.Module.Train(training) }
func (l *GroupNormLayer) Forward(x *Tensor) *Tensor {
	return GroupNorm(x, l.Weight, l.Bias, l.Groups, l.Eps)
}

// LinearLayer applies a PyTorch-layout [out,in] affine projection on the last axis.
type LinearLayer struct {
	Module       Module
	Weight, Bias *Tensor
}

// LinearOptions configures a linear layer. Bias defaults to false for the
// explicit WithOptions constructor; NewLinearLayer enables it.
type LinearOptions struct {
	Bias bool
}

func NewLinearLayer(in, out int, device tensor.Device, rng *rand.Rand) (*LinearLayer, error) {
	return NewLinearLayerWithOptions(in, out, LinearOptions{Bias: true}, device, rng)
}

func NewLinearLayerWithOptions(in, out int, opts LinearOptions, device tensor.Device, rng *rand.Rand) (*LinearLayer, error) {
	if in < 1 || out < 1 {
		return nil, fmt.Errorf("autograd: invalid Linear dimensions")
	}
	bound := 1 / math.Sqrt(float64(in))
	init := func(int) float32 { return float32((rng.Float64()*2 - 1) * bound) }
	w, e := layerParameter([]int{out, in}, device, init)
	if e != nil {
		return nil, e
	}
	var b *Tensor
	if opts.Bias {
		b, e = layerParameter([]int{out}, device, init)
		if e != nil {
			w.Close()
			return nil, e
		}
	}
	l := &LinearLayer{Weight: w, Bias: b}
	l.Module.Parameters = []Parameter{{"weight", w}}
	if b != nil {
		l.Module.Parameters = append(l.Module.Parameters, Parameter{"bias", b})
	}
	return l, nil
}
func (l *LinearLayer) StateModule() *Module {
	params := []Parameter{{Name: "weight", Value: l.Weight}}
	if l.Bias != nil {
		params = append(params, Parameter{Name: "bias", Value: l.Bias})
	}
	l.Module.Parameters = params
	return &l.Module
}
func (l *LinearLayer) Train(training bool) { l.Module.Train(training) }
func (l *LinearLayer) Forward(x *Tensor) *Tensor {
	return Linear(x, l.Weight, l.Bias)
}

type DropoutLayer struct {
	Probability float32
	Training    bool
	Seed        uint64
}

func NewDropoutLayer(probability float32, seed uint64) *DropoutLayer {
	if probability < 0 || probability >= 1 || math.IsNaN(float64(probability)) {
		panic("autograd: dropout probability")
	}
	return &DropoutLayer{Probability: probability, Training: true, Seed: seed}
}

func (l *DropoutLayer) Forward(x *Tensor, seed uint32) *Tensor {
	return Dropout(x, l.Probability, seed, l.Training)
}

func (l *DropoutLayer) NextSeed() uint32 {
	return uint32(atomic.AddUint64(&l.Seed, 1) - 1)
}

type dropoutTensor = *Tensor

func (l *DropoutLayer) ForwardAuto(x *Tensor) dropoutTensor {
	return Dropout(x, l.Probability, l.NextSeed(), l.Training)
}

func (l *DropoutLayer) Train(training bool) { l.Training = training }

type autoDropoutTensorLayer struct{ layer *DropoutLayer }

func (l autoDropoutTensorLayer) Forward(x *Tensor) *Tensor { return l.layer.ForwardAuto(x) }
func (l autoDropoutTensorLayer) Train(training bool)       { l.layer.Train(training) }

func (l *DropoutLayer) AsTensorLayer() TensorLayer {
	if l == nil {
		return nil
	}
	return autoDropoutTensorLayer{layer: l}
}

type GELULayer struct{ Approximate bool }

func (l GELULayer) Forward(x *Tensor) *Tensor { return GELU(x, l.Approximate) }

// FlattenLayer collapses every axis after the first. Rank 1 and scalars pass
// through unchanged.
type FlattenLayer struct{}

func (FlattenLayer) Forward(x *Tensor) *Tensor {
	if len(x.Shape) <= 1 {
		return x
	}
	return Flatten(x, 1, -1)
}

// Sequential applies tensor-to-tensor layers in order. Layers with additional
// inputs (embedding indices or a dropout seed) are composed in a plain struct.
type TensorLayer interface{ Forward(*Tensor) *Tensor }
type Sequential []TensorLayer

func (s Sequential) Train(training bool) {
	for _, layer := range s {
		if trainer, ok := layer.(Trainer); ok {
			trainer.Train(training)
		}
	}
}

func (s Sequential) Forward(x *Tensor) *Tensor {
	for _, l := range s {
		x = l.Forward(x)
	}
	return x
}
