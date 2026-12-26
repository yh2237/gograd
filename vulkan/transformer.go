package vulkan

import (
	"fmt"
	"math"

	"github.com/yh2237/gograd/gpu"
)

type reduceParams struct {
	Rows, Cols, Kind, Frames, Channels, Groups uint32
	Eps                                        float32
}

type convParams struct {
	N, InputLength, InChannels, Kernel, OutputLength uint32
	Stride, Padding, Dilation, Kind, OutChannels     uint32
}

type embeddingParams struct {
	Count, Vocab, Width uint32
	PaddingIdx          int32
}

type attentionParams struct {
	Batch, Heads, Queries, Keys uint32
	HeadDim, ValueDim           uint32
	Scale                       float32
	Flags                       uint32
	MaskStride                  [4]uint32
	MaskOffset                  uint32
}

type nativeOpsDriver interface {
	embedding(out, table, ids *block, outCount, tableCount, idsCount uint32, p embeddingParams) error
	attention(q, k, v, mask, out *block, qCount, kCount, vCount, maskCount, outCount uint32, p attentionParams) error
}

// convBatch is a fixed, internal 2/3-dispatch batch. Its scratch and input blocks
// stay owned by the caller until the single synchronous submission returns.
type convBatch struct {
	out, input, weight, bias, col                          *block
	outCount, inputCount, weightCount, biasCount, colCount uint32
	conv                                                   convParams
	gemm                                                   gemmParams
	variant                                                int
	hasBias                                                bool
}

var _ gpu.ExactGELUBackend = (*Backend)(nil)
var _ gpu.EmbeddingBackend = (*Backend)(nil)
var _ gpu.AttentionBackend = (*Backend)(nil)

func (b *Backend) GELU(out, a *gpu.Buffer, n int) error {
	return b.elementwise(out, a, a, n, 3, 0)
}

func (b *Backend) GELUExact(out, a *gpu.Buffer, n int) error {
	return b.elementwise(out, a, a, n, 4, 0)
}

func (b *Backend) Softmax(out, a *gpu.Buffer, rows, cols int) error {
	n, err := gpu.Elements(rows, cols)
	if err != nil {
		return err
	}
	if cols == 0 {
		return fmt.Errorf("%w: empty softmax axis", gpu.ErrInvalidArgument)
	}
	return b.reduction(out, a, nil, nil, n, 0, reduceParams{Rows: uint32(rows), Cols: uint32(cols)})
}

func validEps(eps float32) bool {
	return eps > 0 && !math.IsInf(float64(eps), 0) && !math.IsNaN(float64(eps))
}

func (b *Backend) LayerNorm(out, a, weight, bias *gpu.Buffer, rows, cols int, eps float32) error {
	n, err := gpu.Elements(rows, cols)
	if err != nil {
		return err
	}
	if cols == 0 || !validEps(eps) {
		return fmt.Errorf("%w: LayerNorm dimensions/epsilon", gpu.ErrInvalidArgument)
	}
	return b.reduction(out, a, weight, bias, n, cols, reduceParams{Rows: uint32(rows), Cols: uint32(cols), Kind: 1, Eps: eps})
}

func (b *Backend) RotaryHalf(out, x *gpu.Buffer, bh, seq, half, offset int, theta float32) error {
	n, err := gpu.Elements(bh, seq, 2*half)
	if err != nil {
		return err
	}
	if half <= 0 || seq <= 0 || offset < 0 || theta <= 0 {
		return fmt.Errorf("%w: RotaryHalf dimensions/theta", gpu.ErrInvalidArgument)
	}
	rows, err := gpu.Elements(bh, seq)
	if err != nil {
		return err
	}
	logTheta := float32(math.Log(float64(theta)))
	return b.reduction(out, x, nil, nil, n, 0, reduceParams{Rows: uint32(rows), Cols: uint32(half), Kind: 5, Frames: uint32(seq), Channels: uint32(offset), Eps: logTheta})
}

func (b *Backend) GroupNorm(out, a, weight, bias *gpu.Buffer, batch, frames, channels, groups int, eps float32) error {
	n, err := gpu.Elements(batch, frames, channels)
	if err != nil {
		return err
	}
	if frames == 0 || channels == 0 || groups < 1 || channels%groups != 0 || !validEps(eps) {
		return fmt.Errorf("%w: GroupNorm dimensions/epsilon", gpu.ErrInvalidArgument)
	}
	rows, err := gpu.Elements(batch, groups)
	if err != nil {
		return err
	}
	cols, err := gpu.Elements(frames, channels/groups)
	if err != nil {
		return err
	}
	return b.reduction(out, a, weight, bias, n, channels, reduceParams{Rows: uint32(rows), Cols: uint32(cols), Kind: 2, Frames: uint32(frames), Channels: uint32(channels), Groups: uint32(groups), Eps: eps})
}

func (b *Backend) Embedding(out, table *gpu.Buffer, ids []int, vocab, width, paddingIdx int) error {
	tableElems, err := gpu.Elements(vocab, width)
	if err != nil {
		return err
	}
	outElems, err := gpu.Elements(len(ids), width)
	if err != nil {
		return err
	}
	if paddingIdx < -1 || paddingIdx >= vocab {
		return fmt.Errorf("%w: Embedding padding index", gpu.ErrInvalidArgument)
	}
	for _, id := range ids {
		if id < 0 || id >= vocab {
			return fmt.Errorf("%w: Embedding index %d outside vocab %d", gpu.ErrInvalidArgument, id, vocab)
		}
	}
	if err := b.lock(); err != nil {
		return err
	}
	defer b.mu.Unlock()
	x, err := b.native(table, tableElems)
	if err != nil {
		return err
	}
	y, err := b.native(out, outElems)
	if err != nil {
		return err
	}
	if y == x {
		return fmt.Errorf("%w: Embedding output aliases table", gpu.ErrInvalidArgument)
	}
	if outElems == 0 {
		return nil
	}
	if uint64(len(ids))*4 > b.driver.info().MaxStorageBufferBytes {
		return fmt.Errorf("%w: Embedding indices exceed storage buffer range", gpu.ErrUnsupported)
	}
	temp, err := b.take(uint64(len(ids))*4, true)
	if err != nil {
		return err
	}
	defer b.put(temp)
	packed := make([]float32, len(ids))
	for i, id := range ids {
		packed[i] = math.Float32frombits(uint32(int32(id)))
	}
	b.driver.write(temp, packed)
	driver, ok := b.driver.(nativeOpsDriver)
	if !ok {
		return fmt.Errorf("%w: Embedding", gpu.ErrUnsupported)
	}
	p := embeddingParams{Count: uint32(len(ids)), Vocab: uint32(vocab), Width: uint32(width), PaddingIdx: int32(paddingIdx)}
	return b.fail(driver.embedding(y, x, temp, uint32(outElems), uint32(tableElems), uint32(len(ids)), p))
}

func (b *Backend) ScaledDotProductAttention(out, q, k, v, mask *gpu.Buffer, o gpu.AttentionOptions) error {
	if o.Batch < 0 || o.Heads < 0 || o.Queries < 0 || o.Keys < 0 || o.HeadDim < 0 || o.ValueDim < 0 {
		return fmt.Errorf("%w: attention dimensions", gpu.ErrInvalidArgument)
	}
	if o.ValueDim > 512 {
		return fmt.Errorf("%w: attention value dimension %d exceeds 512", gpu.ErrUnsupported, o.ValueDim)
	}
	if o.Causal && o.Queries > o.Keys {
		return fmt.Errorf("%w: causal attention queries exceed keys", gpu.ErrInvalidArgument)
	}
	qElems, err := gpu.Elements(o.Batch, o.Heads, o.Queries, o.HeadDim)
	if err != nil {
		return err
	}
	kElems, err := gpu.Elements(o.Batch, o.Heads, o.Keys, o.HeadDim)
	if err != nil {
		return err
	}
	vElems, err := gpu.Elements(o.Batch, o.Heads, o.Keys, o.ValueDim)
	if err != nil {
		return err
	}
	outElems, err := gpu.Elements(o.Batch, o.Heads, o.Queries, o.ValueDim)
	if err != nil {
		return err
	}
	if o.HasMask {
		if mask == nil {
			return fmt.Errorf("%w: attention mask missing", gpu.ErrInvalidArgument)
		}
		if o.MaskOffset < 0 {
			return fmt.Errorf("%w: attention mask offset", gpu.ErrInvalidArgument)
		}
		for i, stride := range o.MaskStride {
			if stride < 0 || uint64(stride) > math.MaxUint32 {
				return fmt.Errorf("%w: attention mask stride %d", gpu.ErrInvalidArgument, i)
			}
		}
		if o.Batch > 0 && o.Heads > 0 && o.Queries > 0 && o.Keys > 0 {
			maskLen := int64(mask.Len())
			maxIdx := int64(o.MaskOffset)
			if maxIdx >= maskLen {
				return fmt.Errorf("%w: attention mask offset outside buffer", gpu.ErrInvalidArgument)
			}
			dims := [4]int{o.Batch, o.Heads, o.Queries, o.Keys}
			for i, dim := range dims {
				if dim <= 1 || o.MaskStride[i] == 0 {
					continue
				}
				stride := int64(o.MaskStride[i])
				if stride > (maskLen-1-maxIdx)/int64(dim-1) {
					return fmt.Errorf("%w: attention mask span outside buffer", gpu.ErrInvalidArgument)
				}
				maxIdx += stride * int64(dim-1)
			}
		}
	}
	if err := b.lock(); err != nil {
		return err
	}
	defer b.mu.Unlock()
	qBlock, err := b.native(q, qElems)
	if err != nil {
		return err
	}
	kBlock, err := b.native(k, kElems)
	if err != nil {
		return err
	}
	vBlock, err := b.native(v, vElems)
	if err != nil {
		return err
	}
	y, err := b.native(out, outElems)
	if err != nil {
		return err
	}
	maskBlock, maskCount := qBlock, qElems
	if o.HasMask {
		maskBlock, err = b.native(mask, mask.Len())
		if err != nil {
			return err
		}
		maskCount = mask.Len()
	}
	if y == qBlock || y == kBlock || y == vBlock || y == maskBlock {
		return fmt.Errorf("%w: attention output aliases input", gpu.ErrInvalidArgument)
	}
	if outElems == 0 {
		return nil
	}
	driver, ok := b.driver.(nativeOpsDriver)
	if !ok {
		return fmt.Errorf("%w: attention", gpu.ErrUnsupported)
	}
	flags := uint32(0)
	if o.Causal {
		flags |= 1
	}
	if o.HasMask {
		flags |= 2
	}
	p := attentionParams{
		Batch: uint32(o.Batch), Heads: uint32(o.Heads), Queries: uint32(o.Queries), Keys: uint32(o.Keys),
		HeadDim: uint32(o.HeadDim), ValueDim: uint32(o.ValueDim), Scale: o.Scale, Flags: flags, MaskOffset: uint32(o.MaskOffset),
	}
	for i, stride := range o.MaskStride {
		p.MaskStride[i] = uint32(stride)
	}
	return b.fail(driver.attention(qBlock, kBlock, vBlock, maskBlock, y, uint32(qElems), uint32(kElems), uint32(vElems), uint32(maskCount), uint32(outElems), p))
}

func (b *Backend) reduction(out, a, weight, bias *gpu.Buffer, n, affineCount int, p reduceParams) error {
	if err := b.lock(); err != nil {
		return err
	}
	defer b.mu.Unlock()
	x, err := b.native(a, n)
	if err != nil {
		return err
	}
	y, err := b.native(out, n)
	if err != nil {
		return err
	}
	w, v := x, x
	if p.Kind == 1 || p.Kind == 2 || p.Kind == 4 {
		w, err = b.native(weight, affineCount)
		if err != nil {
			return err
		}
		v, err = b.native(bias, affineCount)
		if err != nil {
			return err
		}
	} else {
		affineCount = n
	}
	if y == x || y == w || y == v {
		return fmt.Errorf("%w: reduction output aliases input", gpu.ErrInvalidArgument)
	}
	if n == 0 {
		return nil
	}
	if _, _, err := groupGrid(uint64(p.Rows), b.driver.info().MaxWorkGroupCount); err != nil {
		return err
	}
	return b.fail(b.driver.reduce(y, x, w, v, uint32(n), uint32(affineCount), p))
}

// Conv1d lowers [batch,time,channels] into [batch*outTime,inChannels*kernel]
// on the device, multiplies by the transposed weights and adds channel bias.
// One bounded-pool scratch allocation holds im2col and is returned on failure.
func (b *Backend) Conv1d(out, input, weight, bias *gpu.Buffer, o gpu.Conv1dOptions) error {
	length, err := o.OutputLength()
	if err != nil {
		return err
	}
	xSize, err := gpu.Elements(o.Batch, o.InputLength, o.InChannels)
	if err != nil {
		return err
	}
	wSize, err := gpu.Elements(o.OutChannels, o.InChannels, o.Kernel)
	if err != nil {
		return err
	}
	ySize, err := gpu.Elements(o.Batch, length, o.OutChannels)
	if err != nil {
		return err
	}
	colSize, err := gpu.Elements(o.Batch, length, o.InChannels, o.Kernel)
	if err != nil {
		return err
	}
	if err := b.lock(); err != nil {
		return err
	}
	defer b.mu.Unlock()
	x, err := b.native(input, xSize)
	if err != nil {
		return err
	}
	w, err := b.native(weight, wSize)
	if err != nil {
		return err
	}
	y, err := b.native(out, ySize)
	if err != nil {
		return err
	}
	v := x // A valid unused descriptor when bias is absent.
	biasCount := xSize
	if bias != nil {
		v, err = b.native(bias, o.OutChannels)
		if err != nil {
			return err
		}
		biasCount = o.OutChannels
	}
	if y == x || y == w || y == v {
		return fmt.Errorf("%w: Conv1d output aliases input", gpu.ErrInvalidArgument)
	}
	if uint64(colSize)*4 > b.driver.info().MaxStorageBufferBytes {
		return fmt.Errorf("%w: Conv1d im2col exceeds storage buffer range", gpu.ErrUnsupported)
	}
	depth := o.InChannels * o.Kernel
	p, variant := matrixParams(
		gpu.View{Shape: []int{o.Batch * length, depth}, Strides: []int{depth, 1}},
		gpu.View{Shape: []int{depth, o.OutChannels}, Strides: []int{1, depth}},
		[]int{o.Batch * length, o.OutChannels})
	if _, _, err := dispatchGrid(uint32(colSize), b.driver.info().MaxWorkGroupCount); err != nil {
		return err
	}
	if _, _, err := dispatchGrid(uint32(ySize), b.driver.info().MaxWorkGroupCount); err != nil {
		return err
	}
	if _, _, err := groupGrid(uint64(p.TilesPerMatrix), b.driver.info().MaxWorkGroupCount); err != nil {
		return err
	}
	col, err := b.take(uint64(colSize)*4, false)
	if err != nil {
		return err
	}
	defer b.put(col)
	cp := convParams{N: uint32(colSize), InputLength: uint32(o.InputLength), InChannels: uint32(o.InChannels), Kernel: uint32(o.Kernel), OutputLength: uint32(length), Stride: uint32(o.Stride), Padding: uint32(o.Padding), Dilation: uint32(o.Dilation), OutChannels: uint32(o.OutChannels)}
	return b.fail(b.driver.conv1d(convBatch{
		out: y, input: x, weight: w, bias: v, col: col,
		outCount: uint32(ySize), inputCount: uint32(xSize), weightCount: uint32(wSize), biasCount: uint32(biasCount), colCount: uint32(colSize),
		conv: cp, gemm: p, variant: variant, hasBias: bias != nil,
	}))
}
