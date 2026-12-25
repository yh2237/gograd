// Package autograd implements a define-by-run float32 tensor graph on CPU and CUDA.
package autograd

import (
	"errors"
	"math"
	"math/bits"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/gpu"
	"github.com/yh2237/gograd/tensor"
)

type Tensor struct {
	Data, Grad       []float32
	Shape, Strides   []int
	shapeBuf         [4]int
	stridesBuf       [4]int
	parentsBuf       [2]*Tensor
	versionsBuf      [2]uint64
	Offset           int
	DType            DType
	Device           tensor.Device
	buf              *cuda.Buffer
	storage          *tensorStorage
	bf16Storage      *tensorStorage
	bf16Version      uint64
	bf16CaptureID    uint64
	gradBuf          *cuda.Buffer
	aux              []*cuda.Buffer
	auxCPU           [][]float32
	savedLeases      []*tensorStorage
	ephemeral        bool
	RequiresGrad     bool
	execution        *ExecutionContext
	parents          []*Tensor
	gradParents      []*Tensor
	savedVersions    []uint64
	outputVersion    uint64
	backward         func([]float32)
	backwardGPU      func(*cuda.Buffer)
	retain           bool
	retainData       bool
	gradPooled       bool
	intermediate     bool
	historyReleased  bool
	children         atomic.Int64
	closed           atomic.Bool
	disposed         atomic.Bool
	releaseRequested atomic.Bool
	inBackward       atomic.Bool
	visitEpoch       atomic.Uint64
}

var globalVisitEpoch atomic.Uint64

type DType string

const Float32 DType = "float32"

// GELU's two normalising factors are loop invariants; computing them per
// element would add a square root to every call.
const (
	invSqrt2Pi  = 0.3989422804014327
	sqrt2OverPi = 0.7978845608028654
)

func (t *Tensor) IsContiguous() bool {
	if t.Offset != 0 {
		return false
	}
	if t.Device == tensor.CPU && len(t.Data) != t.Numel() {
		return false
	}
	if t.storage != nil && t.storage.gpuBuffer != nil && t.storage.gpuBuffer.Len() != t.Numel() {
		return false
	}
	return contiguousBlock(t.Shape, t.Strides)
}

const maxCPUPoolSize = 1 << 26

var cpuPools [81]sync.Pool

func cpuPoolBucket(n int) (int, int) {
	if n <= 64 {
		return 0, 64
	}
	shift := bits.Len(uint(n - 1))
	base := 1 << (shift - 1)
	step := 1 << (shift - 3)
	sub := (n - 1 - base) / step
	return 1 + (shift-7)*4 + sub, base + (sub+1)*step
}

func cpuAlloc(n int) []float32 {
	out := cpuAllocUninit(n)
	clear(out)
	return out
}

func cpuAllocUninit(n int) []float32 {
	if n <= 0 {
		return make([]float32, 0)
	}
	if n > maxCPUPoolSize {
		return make([]float32, n)
	}
	idx, size := cpuPoolBucket(n)
	if v := cpuPools[idx].Get(); v != nil {
		return v.([]float32)[:n]
	}
	return make([]float32, n, size)
}

func cpuRelease(v []float32) {
	c := cap(v)
	if c == 0 || c > maxCPUPoolSize {
		return
	}
	idx, size := cpuPoolBucket(c)
	if c != size {
		return
	}
	cpuPools[idx].Put(v[:size])
}

// ReleaseGraph requests reclamation of this graph's intermediates. A node still
// used by another branch/view is reclaimed only after that dependent releases
// it. RetainData/RetainGrad pins a handle's data, not its derivative history.
// Persistent factory leaves (inputs/parameters) are closed by their callers.
func (t *Tensor) ReleaseGraph() {
	if t == nil || t.disposed.Load() {
		return
	}
	nodes := t.collectLifetime()
	for _, v := range nodes {
		if v.intermediate || v.ephemeral {
			v.releaseRequested.Store(true)
		}
	}
	for _, v := range nodes {
		v.maybeDispose()
	}
}

// NoGrad is the compatibility scope for unbound tensors. For independent
// execution use ExecutionContext.NoGrad with bound parameters and inputs.
func NoGrad(fn func()) { defaultExecutionContext.NoGrad(fn) }
func numel(s []int) int {
	n := 1
	for _, v := range s {
		n *= v
	}
	return n
}
func strides(s []int) []int {
	out := make([]int, len(s))
	n := 1
	for i := len(s) - 1; i >= 0; i-- {
		out[i] = n
		n *= s[i]
	}
	return out
}

func (t *Tensor) initShapeStrides(shape []int) {
	n := len(shape)
	if n <= len(t.shapeBuf) {
		copy(t.shapeBuf[:n], shape)
		stride := 1
		for i := n - 1; i >= 0; i-- {
			t.stridesBuf[i] = stride
			stride *= t.shapeBuf[i]
		}
		t.Shape = t.shapeBuf[:n]
		t.Strides = t.stridesBuf[:n]
		return
	}
	t.Shape = append([]int(nil), shape...)
	t.Strides = strides(shape)
}

func (t *Tensor) setShapeStrides(shape, stride []int) {
	n := len(shape)
	if n <= len(t.shapeBuf) && len(stride) == n {
		copy(t.shapeBuf[:n], shape)
		copy(t.stridesBuf[:n], stride)
		t.Shape = t.shapeBuf[:n]
		t.Strides = t.stridesBuf[:n]
		return
	}
	t.Shape = append([]int(nil), shape...)
	t.Strides = append([]int(nil), stride...)
}

func validateShape(shape []int) error {
	n := 1
	for _, d := range shape {
		if d < 0 {
			return errors.New("autograd: negative dimension")
		}
		if d != 0 && n > math.MaxInt/d {
			return errors.New("autograd: oversized shape")
		}
		n *= d
	}
	return nil
}

func New(data []float32, shape []int, device tensor.Device, grad bool) (*Tensor, error) {
	if inferenceDevice(device) {
		return newInferenceTensor(data, shape, device, grad, false)
	}
	if err := validateShape(shape); err != nil {
		return nil, err
	}
	if numel(shape) != len(data) {
		return nil, errors.New("autograd: shape/data mismatch")
	}
	if device == tensor.CUDA && !cuda.Available() {
		return nil, cuda.ErrUnavailable
	}
	if device != tensor.CPU && device != tensor.CUDA {
		return nil, errors.New("autograd: invalid device")
	}
	if device == tensor.CUDA {
		buf, err := cuda.Alloc(len(data) * 4)
		if err != nil {
			return nil, err
		}
		if err = buf.CopyFromHost(floatBytes(data)); err != nil {
			buf.Free()
			return nil, err
		}
		t := &Tensor{DType: Float32, Device: device, buf: buf, storage: deviceStorage(buf), RequiresGrad: grad}
		t.initShapeStrides(shape)
		return t, nil
	}
	return newCPUTensor(append([]float32(nil), data...), shape, grad), nil
}

func newCPUTensor(values []float32, shape []int, grad bool) *Tensor {
	t := &Tensor{Data: values, storage: cpuStorage(values, false), DType: Float32, Device: tensor.CPU, RequiresGrad: grad}
	t.initShapeStrides(shape)
	return t
}
func floatBytes(data []float32) []byte {
	if len(data) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4)
}

func slicesOverlap(a, b []float32) bool {
	if len(a) == 0 || len(b) == 0 {
		return false
	}
	a0 := uintptr(unsafe.Pointer(&a[0]))
	a1 := uintptr(unsafe.Pointer(&a[len(a)-1]))
	b0 := uintptr(unsafe.Pointer(&b[0]))
	b1 := uintptr(unsafe.Pointer(&b[len(b)-1]))
	return a0 <= b1 && b0 <= a1
}
func (t *Tensor) Numel() int { return numel(t.Shape) }
func (t *Tensor) ToHost() ([]float32, error) {
	if err := t.checkOpen(); err != nil {
		return nil, err
	}
	if !t.IsContiguous() {
		c := t.Contiguous()
		v, e := c.ToHost()
		if c != t {
			c.Close()
		}
		return v, e
	}
	if t.Device == tensor.CPU {
		return append([]float32(nil), t.Data...), nil
	}
	if inferenceDevice(t.Device) {
		return t.storage.gpuBuffer.Backend().Download(t.storage.gpuBuffer, t.Numel())
	}
	v := make([]float32, t.Numel())
	if e := t.buf.CopyToHost(floatBytes(v)); e != nil {
		return nil, e
	}
	return v, nil
}
func (t *Tensor) GradToHost() ([]float32, error) {
	if err := t.checkOpen(); err != nil {
		return nil, err
	}
	if t.Device == tensor.CPU {
		return append([]float32(nil), t.Grad...), nil
	}
	if t.gradBuf == nil {
		return nil, nil
	}
	v := make([]float32, t.Numel())
	if e := t.gradBuf.CopyToHost(floatBytes(v)); e != nil {
		return nil, e
	}
	return v, nil
}
func (t *Tensor) CopyFrom(data []float32) error {
	if err := t.checkOpen(); err != nil {
		return err
	}
	if len(data) != t.Numel() {
		return errors.New("autograd: copy size mismatch")
	}
	if inferenceDevice(t.Device) {
		if !t.IsContiguous() {
			if err := copyInferenceView(t, data); err != nil {
				return err
			}
		} else {
			if err := t.storage.gpuBuffer.Backend().CopyFrom(t.storage.gpuBuffer, data); err != nil {
				return err
			}
		}
		t.storage.version.Add(1)
		return nil
	}
	if t.Device == tensor.CPU {
		if !t.IsContiguous() {
			if viewOverlaps(t.Shape, t.Strides) {
				return errors.New("autograd: CopyFrom requires a non-overlapping view")
			}
			src := data
			if slicesOverlap(t.Data, data) {
				src = append([]float32(nil), data...)
			}
			for i, v := range src {
				t.Data[storageIndex(i, t.Shape, t.Strides, t.Offset)] = v
			}
			t.storage.version.Add(1)
			return nil
		}
		copy(t.Data, data)
		t.storage.version.Add(1)
		return nil
	}
	if !t.IsContiguous() {
		return errors.New("autograd: CopyFrom requires a contiguous CUDA tensor")
	}
	if err := t.buf.CopyFromHost(floatBytes(data)); err != nil {
		return err
	}
	t.dropBF16()
	t.storage.version.Add(1)
	return nil
}

// Buffer is borrowed; callers must not Free it or retain it after Close.
func (t *Tensor) Buffer() *cuda.Buffer {
	if t.closed.Load() {
		return nil
	}
	return t.buf
}

// Close ends this handle's lifetime. Dependencies still using its values or
// saved state keep them alive internally until their last edge is released.
// Repeated Close calls are safe.
func (t *Tensor) Close() {
	if t == nil {
		return
	}
	t.closed.Store(true)
	t.maybeDispose()
}
func Must(data []float32, shape []int, grad bool) *Tensor {
	v, e := New(data, shape, tensor.CPU, grad)
	if e != nil {
		panic(e)
	}
	return v
}
func Zeros(shape []int, device tensor.Device, grad bool) (*Tensor, error) {
	if inferenceDevice(device) {
		return newInferenceTensor(nil, shape, device, grad, true)
	}
	if err := validateShape(shape); err != nil {
		return nil, err
	}
	n := numel(shape)
	if n > math.MaxInt/4 {
		return nil, errors.New("autograd: oversized shape")
	}
	switch device {
	case tensor.CUDA:
		buf, e := cuda.Alloc(n * 4)
		if e != nil {
			return nil, e
		}
		if e = buf.Memset(0, buf.Size()); e != nil {
			buf.Free()
			return nil, e
		}
		t := &Tensor{DType: Float32, Device: device, buf: buf, storage: deviceStorage(buf), RequiresGrad: grad}
		t.initShapeStrides(shape)
		return t, nil
	case tensor.CPU:
		var values []float32
		if n != 0 {
			values = make([]float32, n)
		}
		return newCPUTensor(values, shape, grad), nil
	default:
		return nil, errors.New("autograd: invalid device")
	}
}
func (t *Tensor) Detach() *Tensor {
	t.assertOpen()
	if inferenceDevice(t.Device) {
		return detachInference(t)
	}
	if t.Device == tensor.CUDA {
		src := t
		if !t.IsContiguous() {
			src = t.Contiguous()
			defer src.Close()
		}
		buf, e := cuda.Alloc(t.Numel() * 4)
		if e != nil {
			panic(e)
		}
		if e = copyDevice(buf, src.buf, t.Numel()); e != nil {
			buf.Free()
			panic(e)
		}
		d := &Tensor{DType: Float32, Device: t.Device, buf: buf, storage: deviceStorage(buf), execution: t.execution}
		d.initShapeStrides(t.Shape)
		return d
	}
	values := make([]float32, t.Numel())
	gatherView(values, t.Data, t.Shape, t.Strides, t.Offset)
	d := &Tensor{Data: values, storage: cpuStorage(values, false), DType: t.DType, Device: t.Device, execution: t.execution}
	d.initShapeStrides(t.Shape)
	return d
}
func (t *Tensor) RetainGrad() {
	t.assertOpen()
	t.retain = true
	if t.gradPooled && t.Grad != nil {
		cp := append([]float32(nil), t.Grad...)
		cpuRelease(t.Grad)
		t.Grad = cp
		t.gradPooled = false
	}
}
func (t *Tensor) ZeroGrad() {
	t.assertOpen()
	if t.gradPooled && t.Grad != nil {
		cpuRelease(t.Grad)
		t.gradPooled = false
	}
	t.Grad = nil
	if t.gradBuf != nil {
		if t.Device == tensor.CUDA && !t.intermediate && t.RequiresGrad {
			if e := t.gradBuf.Memset(0, t.gradBuf.Size()); e != nil {
				panic(e)
			}
		} else {
			t.gradBuf.Free()
			t.gradBuf = nil
		}
	}
}
func result(data []float32, shape []int, parents []*Tensor, back func([]float32)) *Tensor {
	return resultWithSaved(data, shape, parents, nil, back)
}

func resultWithSaved(data []float32, shape []int, parents, saved []*Tensor, back func([]float32)) *Tensor {
	context, req := graphRecording(parents, saved...)
	if !req {
		back = nil
	}
	// Keep lifetime parents even when derivatives are disabled. ReleaseGraph
	// needs them to reclaim inference intermediates and shared-storage views.
	r := &Tensor{Data: data, storage: cpuStorage(data, true), DType: Float32, Device: parents[0].Device, RequiresGrad: req, execution: context, backward: back, intermediate: true}
	r.initShapeStrides(shape)
	r.attachParents(parents)
	for _, p := range saved {
		r.keepAlive(p)
	}
	return r
}
func resultGPU(buf *cuda.Buffer, shape []int, parents []*Tensor, back func(*cuda.Buffer)) *Tensor {
	return resultGPUWithSaved(buf, shape, parents, nil, back)
}

func resultGPUWithSaved(buf *cuda.Buffer, shape []int, parents, saved []*Tensor, back func(*cuda.Buffer)) *Tensor {
	context, req := graphRecording(parents, saved...)
	if !req {
		back = nil
	}
	r := &Tensor{DType: Float32, Device: tensor.CUDA, buf: buf, storage: deviceStorage(buf), RequiresGrad: req, execution: context, backwardGPU: back, intermediate: true}
	r.initShapeStrides(shape)
	r.attachParents(parents)
	for _, p := range saved {
		r.keepAlive(p)
	}
	return r
}
func (t *Tensor) ensureGradGPU() *cuda.Buffer {
	if !t.RequiresGrad {
		return nil
	}
	if t.gradBuf == nil {
		b, e := cuda.Alloc(t.Numel() * 4)
		if e != nil {
			panic(e)
		}
		if e = b.Memset(0, b.Size()); e != nil {
			panic(e)
		}
		t.gradBuf = b
	}
	return t.gradBuf
}

func (t *Tensor) allocGradGPU() (*cuda.Buffer, float32) {
	if !t.RequiresGrad {
		return nil, 0
	}
	if t.gradBuf == nil {
		b, e := cuda.Alloc(t.Numel() * 4)
		if e != nil {
			panic(e)
		}
		t.gradBuf = b
		return b, 0
	}
	return t.gradBuf, 1
}

func (t *Tensor) copyOrAddGradGPU(src *cuda.Buffer, n int) {
	dst, beta := t.allocGradGPU()
	if dst == nil {
		return
	}
	if beta == 0 {
		_ = copyDevice(dst, src, n)
	} else {
		addDevice(dst, src, n)
	}
}
func (t *Tensor) ensureGradCPU() []float32 {
	if !t.RequiresGrad {
		return nil
	}
	if t.Grad == nil {
		if t.intermediate && !t.retain {
			t.Grad = cpuAlloc(t.Numel())
			t.gradPooled = true
		} else {
			t.Grad = make([]float32, t.Numel())
		}
	}
	return t.Grad
}

func (t *Tensor) addGrad(g []float32) {
	if !t.RequiresGrad {
		return
	}
	if t.Grad == nil {
		if t.intermediate && !t.retain {
			t.Grad = cpuAllocUninit(t.Numel())
			t.gradPooled = true
		} else {
			t.Grad = make([]float32, t.Numel())
		}
		copy(t.Grad, g)
		return
	}
	grad := t.Grad
	parallelFor(len(g), func(start, end int) {
		ds, gs := grad[start:end], g[start:end]
		i := 0
		if useCPUAVX2 && len(gs) >= 8 {
			addAccumAVX(&ds[0], &gs[0], len(gs))
			i = len(gs) &^ 7
		}
		for ; i < len(gs); i++ {
			ds[i] += gs[i]
		}
	})
}
func (t *Tensor) addGradPooled(g []float32) {
	if !t.RequiresGrad {
		cpuRelease(g)
		return
	}
	if t.Grad == nil && t.intermediate && !t.retain {
		t.Grad = g
		t.gradPooled = true
		return
	}
	t.addGrad(g)
	cpuRelease(g)
}
func (t *Tensor) Backward() error {
	return t.BackwardWithOptions(BackwardOptions{})
}
func same(a *Tensor, others ...*Tensor) {
	a.assertOpen()
	context := a.execution
	for _, b := range others {
		if b == nil {
			continue
		}
		b.assertOpen()
		if a.Device != b.Device {
			panic("autograd: mixed devices")
		}
		context = mergeExecutionContext(context, b)
	}
}
func bshape(a, b []int) []int {
	n := max(len(a), len(b))
	s := make([]int, n)
	for i := 0; i < n; i++ {
		x, y := 1, 1
		if i >= n-len(a) {
			x = a[i-(n-len(a))]
		}
		if i >= n-len(b) {
			y = b[i-(n-len(b))]
		}
		if x != y && x != 1 && y != 1 {
			panic("autograd: broadcast mismatch")
		}
		// A size-one dim adopts the other length, so a zero dim stays zero
		// instead of becoming one.
		if x == 1 {
			s[i] = y
		} else {
			s[i] = x
		}
	}
	return s
}

type broadcastHigh struct {
	out, outStrides []int
	src, srcStrides []int
}

// broadcastIndex maps an output element to one operand. Ranks up to three use
// the packed fields; higher ranks walk only the dims the operand varies along.
type broadcastIndex struct {
	d1, d2, s0, s1, s2, kind int
	hi                       *broadcastHigh
	outBuf                   [6]int
	srcStrideBuf             [6]int
	outRank                  int
}

func makeBroadcastIndex(out, src []int) broadcastIndex {
	if slices.Equal(out, src) {
		return broadcastIndex{kind: 1}
	}
	if numel(src) == 1 {
		return broadcastIndex{kind: 2}
	}
	if len(out) > 3 {
		if len(out) > 6 || len(src) > 6 {
			return broadcastIndex{kind: 5, hi: &broadcastHigh{out: out, outStrides: strides(out), src: src, srcStrides: strides(src)}}
		}
		q := broadcastIndex{kind: 6, outRank: len(out)}
		copy(q.outBuf[:], out)
		pad := len(out) - len(src)
		stride := 1
		for i := len(src) - 1; i >= 0; i-- {
			if src[i] != 1 && i+pad >= 0 {
				q.srcStrideBuf[i+pad] = stride
			}
			stride *= src[i]
		}
		return q
	}
	o := [3]int{1, 1, 1}
	v := [3]int{1, 1, 1}
	for i, x := range out {
		o[3-len(out)+i] = x
	}
	for i, x := range src {
		v[3-len(src)+i] = x
	}
	q := broadcastIndex{d1: o[1], d2: o[2]}
	if len(src) == 1 && src[0] == out[len(out)-1] {
		q.kind = 3
		return q
	}
	if len(out) == 3 && len(src) == 3 && src[0] == out[0] && src[1] == 1 && src[2] == out[2] {
		q.kind = 4
		return q
	}
	if v[0] != 1 {
		q.s0 = v[1] * v[2]
	}
	if v[1] != 1 {
		q.s1 = v[2]
	}
	if v[2] != 1 {
		q.s2 = 1
	}
	return q
}
func (q broadcastIndex) at(i int) int {
	switch q.kind {
	case 1:
		return i
	case 2:
		return 0
	case 3:
		return i % q.d2
	case 4:
		return i/(q.d1*q.d2)*q.d2 + i%q.d2
	case 5:
		j := 0
		h := q.hi
		d := len(h.out) - len(h.src)
		for k := range h.src {
			if h.src[k] == 1 {
				continue
			}
			j += ((i / h.outStrides[k+d]) % h.out[k+d]) * h.srcStrides[k]
		}
		return j
	case 6:
		j := 0
		stride := 1
		for d := q.outRank - 1; d >= 0; d-- {
			dim := q.outBuf[d]
			if dim > 1 {
				j += ((i / stride) % dim) * q.srcStrideBuf[d]
				stride *= dim
			}
		}
		return j
	}
	return (i/(q.d1*q.d2))*q.s0 + (i/q.d2%q.d1)*q.s1 + (i%q.d2)*q.s2
}
func parallelFor(n int, fn func(int, int)) {
	parallelForWork(n, 1, fn)
}

// Split independent items using their element count, not just their count.
// A softmax row, for example, can contain hundreds of elements.
func parallelForWork(n, elementsPerItem int, fn func(int, int)) {
	workers := min(runtime.GOMAXPROCS(0), n, n*elementsPerItem/65536)
	if workers < 2 {
		fn(0, n)
		return
	}
	var wg sync.WaitGroup
	for w := 1; w < workers; w++ {
		start, end := n*w/workers, n*(w+1)/workers
		wg.Add(1)
		go func() { defer wg.Done(); fn(start, end) }()
	}
	fn(0, n/workers)
	wg.Wait()
}
func Add(a, b *Tensor) *Tensor {
	return dispatchElementwise("add", a, b)
}
func Sub(a, b *Tensor) *Tensor {
	return dispatchElementwise("sub", a, b)
}
func Mul(a, b *Tensor) *Tensor {
	return dispatchElementwise("mul", a, b)
}
func Div(a, b *Tensor) *Tensor {
	return dispatchElementwise("div", a, b)
}

// Max returns the elementwise maximum. Ties send the gradient to b.
func Max(a, b *Tensor) *Tensor {
	return dispatchElementwise("max", a, b)
}

// Min returns the elementwise minimum. Ties send the gradient to b.
func Min(a, b *Tensor) *Tensor {
	return dispatchElementwise("min", a, b)
}
func Scalar(a *Tensor, v float32) *Tensor {
	dispatchBackend("scalar", a.Device)
	b, err := New([]float32{v}, []int{}, a.Device, false)
	if err != nil {
		panic(err)
	}
	b.ephemeral = true
	b.execution = a.execution
	return b
}
func cpuScalar(a *Tensor, value float32, op int) *Tensor {
	if op < 0 || op > 3 {
		panic("autograd: unknown scalar op")
	}
	ad := a.Data
	out := cpuAllocUninit(a.Numel())
	parallelFor(len(out), func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		switch op {
		case 0:
			if useCPUAVX2 && len(as) >= 8 {
				addScalarAVX(&os[0], &as[0], len(as), value)
				i = len(as) &^ 7
			}
			for ; i < len(as); i++ {
				os[i] = as[i] + value
			}
		case 1:
			neg := -value
			if useCPUAVX2 && len(as) >= 8 {
				addScalarAVX(&os[0], &as[0], len(as), neg)
				i = len(as) &^ 7
			}
			for ; i < len(as); i++ {
				os[i] = as[i] - value
			}
		case 2:
			if useCPUAVX2 && len(as) >= 8 {
				scaleAVX(&os[0], &as[0], len(as), value)
				i = len(as) &^ 7
			}
			for ; i < len(as); i++ {
				os[i] = as[i] * value
			}
		case 3:
			inv := 1 / value
			if useCPUAVX2 && len(as) >= 8 && value != 0 && !math.IsNaN(float64(inv)) && !math.IsInf(float64(inv), 0) {
				scaleAVX(&os[0], &as[0], len(as), inv)
				i = len(as) &^ 7
			}
			for ; i < len(as); i++ {
				os[i] = as[i] / value
			}
		}
	})
	return result(out, a.Shape, []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		scale := float32(1)
		if op == 2 {
			scale = value
		} else if op == 3 {
			scale = 1 / value
		}
		parallelFor(len(g), func(start, end int) {
			ds, gs := grad[start:end], g[start:end]
			i := 0
			if scale == 1 {
				if useCPUAVX2 && len(gs) >= 8 {
					addAccumAVX(&ds[0], &gs[0], len(gs))
					i = len(gs) &^ 7
				}
				for ; i < len(gs); i++ {
					ds[i] += gs[i]
				}
				return
			}
			if useCPUAVX2 && len(gs) >= 8 {
				axpyAVX(&ds[0], &gs[0], len(gs), scale)
				i = len(gs) &^ 7
			}
			for ; i < len(gs); i++ {
				ds[i] += gs[i] * scale
			}
		})
	})
}
func AddScalar(a *Tensor, v float32) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceScalarOp(gpu.ScalarAdd, "add_scalar", a, v)
	}
	a = a.Contiguous()
	if dispatchBackend("add_scalar", a.Device) {
		return gpuScalar(a, v, 0)
	}
	return cpuScalar(a, v, 0)
}
func SubScalar(a *Tensor, v float32) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceScalarOp(gpu.ScalarSub, "sub_scalar", a, v)
	}
	a = a.Contiguous()
	if dispatchBackend("sub_scalar", a.Device) {
		return gpuScalar(a, v, 1)
	}
	return cpuScalar(a, v, 1)
}
func MulScalar(a *Tensor, v float32) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceMulScalar(a, v)
	}
	a = a.Contiguous()
	if dispatchBackend("mul_scalar", a.Device) {
		return gpuScalar(a, v, 2)
	}
	return cpuScalar(a, v, 2)
}
func DivScalar(a *Tensor, v float32) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceScalarOp(gpu.ScalarDiv, "div_scalar", a, v)
	}
	a = a.Contiguous()
	if dispatchBackend("div_scalar", a.Device) {
		return gpuScalar(a, v, 3)
	}
	return cpuScalar(a, v, 3)
}
func unary(a *Tensor, f, d func(float32) float32) *Tensor {
	v := cpuAllocUninit(len(a.Data))
	parallelFor(len(v), func(start, end int) {
		for i := start; i < end; i++ {
			v[i] = f(a.Data[i])
		}
	})
	return result(v, append([]int(nil), a.Shape...), []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		parallelFor(len(g), func(start, end int) {
			for i := start; i < end; i++ {
				grad[i] += g[i] * d(a.Data[i])
			}
		})
	})
}
func unaryAVX(a *Tensor, fwd func(dst, src *float32, n int), bwd func(dst, src, grad *float32, n int), f, d func(float32) float32) *Tensor {
	if !useCPUAVX2 || len(a.Data) < 8 {
		return unary(a, f, d)
	}
	ad := a.Data
	out := cpuAllocUninit(len(ad))
	parallelForWork(len(ad), 1, func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		if len(as) >= 8 {
			fwd(&os[0], &as[0], len(as))
			i = len(as) &^ 7
		}
		for ; i < len(as); i++ {
			os[i] = f(as[i])
		}
	})
	return result(out, append([]int(nil), a.Shape...), []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		parallelForWork(len(g), 1, func(start, end int) {
			ds, gs, as := grad[start:end], g[start:end], ad[start:end]
			i := 0
			if len(gs) >= 8 {
				bwd(&ds[0], &as[0], &gs[0], len(gs))
				i = len(gs) &^ 7
			}
			for ; i < len(gs); i++ {
				ds[i] += gs[i] * d(as[i])
			}
		})
	})
}
func Exp(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceUnaryOp(gpu.UnaryExp, "exp", a)
	}
	a = a.Contiguous()
	if dispatchBackend("exp", a.Device) {
		return gpuUnary(a, 0)
	}
	ad := a.Data
	out := cpuAllocUninit(len(ad))
	parallelFor(len(ad), func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		if useCPUAVX2 && len(as) >= 8 {
			expAVX(&os[0], &as[0], len(as))
			i = len(as) &^ 7
		}
		for ; i < len(as); i++ {
			os[i] = float32(math.Exp(float64(as[i])))
		}
	})
	return result(out, append([]int(nil), a.Shape...), []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		parallelFor(len(g), func(start, end int) {
			ds, gs, ys := grad[start:end], g[start:end], out[start:end]
			i := 0
			if useCPUAVX2 && len(gs) >= 8 {
				mulAccumAVX(&ds[0], &gs[0], &ys[0], len(gs))
				i = len(gs) &^ 7
			}
			for ; i < len(gs); i++ {
				ds[i] += gs[i] * ys[i]
			}
		})
	})
}
func Log(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceUnaryOp(gpu.UnaryLog, "log", a)
	}
	a = a.Contiguous()
	if dispatchBackend("log", a.Device) {
		return gpuUnary(a, 1)
	}
	return unaryAVX(a, logAVX, logBwdAVX, func(x float32) float32 { return float32(math.Log(float64(x))) }, func(x float32) float32 { return 1 / x })
}
func Abs(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceUnaryOp(gpu.UnaryAbs, "abs", a)
	}
	a = a.Contiguous()
	if dispatchBackend("abs", a.Device) {
		return gpuUnary(a, 2)
	}
	ad := a.Data
	out := cpuAllocUninit(len(ad))
	parallelFor(len(ad), func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		if useCPUAVX2 && len(as) >= 8 {
			absFwdAVX(&os[0], &as[0], len(as))
			i = len(as) &^ 7
		}
		for ; i < len(as); i++ {
			os[i] = float32(math.Abs(float64(as[i])))
		}
	})
	return result(out, append([]int(nil), a.Shape...), []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		parallelFor(len(g), func(start, end int) {
			ds, gs, as := grad[start:end], g[start:end], ad[start:end]
			i := 0
			if useCPUAVX2 && len(as) >= 8 {
				absBwdAVX(&ds[0], &as[0], &gs[0], len(as))
				i = len(as) &^ 7
			}
			for ; i < len(as); i++ {
				if as[i] < 0 {
					ds[i] -= gs[i]
				} else if as[i] > 0 {
					ds[i] += gs[i]
				}
			}
		})
	})
}
func Tanh(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceUnaryOp(gpu.UnaryTanh, "tanh", a)
	}
	a = a.Contiguous()
	if dispatchBackend("tanh", a.Device) {
		return gpuUnary(a, 3)
	}
	ad := a.Data
	out := cpuAllocUninit(len(ad))
	parallelFor(len(ad), func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		if useCPUAVX2 && len(as) >= 8 {
			tanhFwdAVX(&os[0], &as[0], len(as))
			i = len(as) &^ 7
		}
		for ; i < len(as); i++ {
			os[i] = float32(math.Tanh(float64(as[i])))
		}
	})
	return result(out, append([]int(nil), a.Shape...), []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		parallelFor(len(g), func(start, end int) {
			ds, gs, ys := grad[start:end], g[start:end], out[start:end]
			i := 0
			if useCPUAVX2 && len(gs) >= 8 {
				tanhBwdAVX(&ds[0], &ys[0], &gs[0], len(gs))
				i = len(gs) &^ 7
			}
			for ; i < len(gs); i++ {
				y := ys[i]
				ds[i] += gs[i] * (1 - y*y)
			}
		})
	})
}

// Sin applies sine elementwise.
func Sin(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceUnaryOp(gpu.UnarySin, "sin", a)
	}
	a = a.Contiguous()
	if dispatchBackend("sin", a.Device) {
		return gpuUnary(a, 7)
	}
	if useCPUAVX2 && len(a.Data) >= 8 {
		return sinCosCPU(a, 0)
	}
	return unary(a, func(x float32) float32 { return float32(math.Sin(float64(x))) }, func(x float32) float32 { return float32(math.Cos(float64(x))) })
}

// Cos applies cosine elementwise.
func Cos(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceUnaryOp(gpu.UnaryCos, "cos", a)
	}
	a = a.Contiguous()
	if dispatchBackend("cos", a.Device) {
		return gpuUnary(a, 10)
	}
	if useCPUAVX2 && len(a.Data) >= 8 {
		return sinCosCPU(a, 1)
	}
	return unary(a, func(x float32) float32 { return float32(math.Cos(float64(x))) }, func(x float32) float32 { return -float32(math.Sin(float64(x))) })
}

func sinCosCPU(a *Tensor, isCos int) *Tensor {
	ad := a.Data
	out := cpuAllocUninit(len(ad))
	parallelForWork(len(ad), 1, func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		if len(as) >= 8 && sinCosAVX(&os[0], &as[0], len(as), isCos) == 0 {
			i = len(as) &^ 7
		}
		for ; i < len(as); i++ {
			if isCos != 0 {
				os[i] = float32(math.Cos(float64(as[i])))
			} else {
				os[i] = float32(math.Sin(float64(as[i])))
			}
		}
	})
	return result(out, append([]int(nil), a.Shape...), []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		parallelForWork(len(g), 1, func(start, end int) {
			ds, gs, as := grad[start:end], g[start:end], ad[start:end]
			i := 0
			if len(gs) >= 8 && sinCosBwdAVX(&ds[0], &as[0], &gs[0], len(gs), isCos) == 0 {
				i = len(gs) &^ 7
			}
			for ; i < len(gs); i++ {
				if isCos != 0 {
					ds[i] -= gs[i] * float32(math.Sin(float64(as[i])))
				} else {
					ds[i] += gs[i] * float32(math.Cos(float64(as[i])))
				}
			}
		})
	})
}

// Sqrt applies the square root elementwise. The derivative is infinite at zero,
// matching the reference.
func Sqrt(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceUnaryOp(gpu.UnarySqrt, "sqrt", a)
	}
	a = a.Contiguous()
	if dispatchBackend("sqrt", a.Device) {
		return gpuUnary(a, 8)
	}
	ad := a.Data
	out := cpuAllocUninit(len(ad))
	parallelFor(len(ad), func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		if useCPUAVX2 && len(as) >= 8 {
			sqrtFwdAVX(&os[0], &as[0], len(as))
			i = len(as) &^ 7
		}
		for ; i < len(as); i++ {
			os[i] = float32(math.Sqrt(float64(as[i])))
		}
	})
	return result(out, append([]int(nil), a.Shape...), []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		parallelFor(len(g), func(start, end int) {
			ds, gs, ys := grad[start:end], g[start:end], out[start:end]
			i := 0
			if useCPUAVX2 && len(ys) >= 8 {
				sqrtBwdAVX(&ds[0], &ys[0], &gs[0], len(ys))
				i = len(ys) &^ 7
			}
			for ; i < len(ys); i++ {
				ds[i] += gs[i] * (0.5 / ys[i])
			}
		})
	})
}

// Sigmoid applies the logistic function elementwise.
func Sigmoid(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceUnaryOp(gpu.UnarySigmoid, "sigmoid", a)
	}
	a = a.Contiguous()
	if dispatchBackend("sigmoid", a.Device) {
		return gpuUnary(a, 9)
	}
	ad := a.Data
	out := cpuAllocUninit(len(ad))
	parallelFor(len(ad), func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		if useCPUAVX2 && len(as) >= 8 {
			sigmoidFwdAVX(&os[0], &as[0], len(as))
			i = len(as) &^ 7
		}
		for ; i < len(as); i++ {
			os[i] = sigmoid32(as[i])
		}
	})
	return result(out, append([]int(nil), a.Shape...), []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		parallelFor(len(g), func(start, end int) {
			ds, gs, ys := grad[start:end], g[start:end], out[start:end]
			i := 0
			if useCPUAVX2 && len(gs) >= 8 {
				sigmoidBwdAVX(&ds[0], &ys[0], &gs[0], len(gs))
				i = len(gs) &^ 7
			}
			for ; i < len(gs); i++ {
				y := ys[i]
				ds[i] += gs[i] * y * (1 - y)
			}
		})
	})
}

func sigmoid32(x float32) float32 {
	return float32(1 / (1 + math.Exp(-float64(x))))
}

// Softplus applies log(1+exp(x)) elementwise. The forward pass is evaluated as
// max(x,0)+log1p(exp(-|x|)) so that large magnitudes do not overflow.
func Softplus(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceUnaryOp(gpu.UnarySoftplus, "softplus", a)
	}
	a = a.Contiguous()
	if dispatchBackend("softplus", a.Device) {
		return gpuUnary(a, 11)
	}
	return unaryAVX(a, softplusAVX, softplusBwdAVX, func(x float32) float32 {
		return max(x, 0) + float32(math.Log1p(math.Exp(-math.Abs(float64(x)))))
	}, sigmoid32)
}

// Erf applies the Gauss error function elementwise.
func Erf(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceUnaryOp(gpu.UnaryErf, "erf", a)
	}
	a = a.Contiguous()
	if dispatchBackend("erf", a.Device) {
		return gpuUnary(a, 12)
	}
	return unaryAVX(a, erfAVX, erfBwdAVX, func(x float32) float32 { return float32(math.Erf(float64(x))) }, func(x float32) float32 {
		return float32(2 / math.Sqrt(math.Pi) * math.Exp(-float64(x)*float64(x)))
	})
}

// Log1p applies log(1+x) elementwise. It keeps precision for x near zero where
// log(1+x) would cancel.
func Log1p(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceUnaryOp(gpu.UnaryLog1p, "log1p", a)
	}
	a = a.Contiguous()
	if dispatchBackend("log1p", a.Device) {
		return gpuUnary(a, 13)
	}
	return unaryAVX(a, log1pAVX, log1pBwdAVX, func(x float32) float32 { return float32(math.Log1p(float64(x))) }, func(x float32) float32 {
		return 1 / (1 + x)
	})
}

// Expm1 applies exp(x)-1 elementwise. It keeps precision for x near zero where
// exp(x)-1 would cancel.
func Expm1(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceUnaryOp(gpu.UnaryExpm1, "expm1", a)
	}
	a = a.Contiguous()
	if dispatchBackend("expm1", a.Device) {
		return gpuUnary(a, 14)
	}
	if useCPUAVX2 && len(a.Data) >= 8 {
		return expm1CPU(a)
	}
	return unary(a, func(x float32) float32 { return float32(math.Expm1(float64(x))) }, func(x float32) float32 {
		return float32(math.Exp(float64(x)))
	})
}

func expm1CPU(a *Tensor) *Tensor {
	ad := a.Data
	out := cpuAllocUninit(len(ad))
	parallelForWork(len(ad), 1, func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		if len(as) >= 8 {
			expm1AVX(&os[0], &as[0], len(as))
			i = len(as) &^ 7
		}
		for ; i < len(as); i++ {
			os[i] = float32(math.Expm1(float64(as[i])))
		}
	})
	return result(out, append([]int(nil), a.Shape...), []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		parallelForWork(len(g), 1, func(start, end int) {
			ds, gs, ys := grad[start:end], g[start:end], out[start:end]
			i := 0
			if len(gs) >= 8 {
				expm1BwdAVX(&ds[0], &ys[0], &gs[0], len(gs))
				i = len(gs) &^ 7
			}
			for ; i < len(gs); i++ {
				ds[i] += gs[i] * (ys[i] + 1)
			}
		})
	})
}

// Clamp limits each element to [lo, hi]. The gradient passes through where the
// input lies inside the interval, endpoints included.
func Clamp(a *Tensor, lo, hi float32) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceClamp(a, lo, hi)
	}
	a = a.Contiguous()
	if dispatchBackend("clamp", a.Device) {
		return gpuClamp(a, lo, hi)
	}
	if useCPUAVX2 && len(a.Data) >= 8 && !math.IsNaN(float64(lo)) && !math.IsNaN(float64(hi)) {
		ad := a.Data
		out := cpuAllocUninit(len(ad))
		parallelFor(len(ad), func(start, end int) {
			os, as := out[start:end], ad[start:end]
			i := 0
			if len(as) >= 8 {
				clampFwdAVX(&os[0], &as[0], len(as), lo, hi)
				i = len(as) &^ 7
			}
			for ; i < len(as); i++ {
				os[i] = min(max(as[i], lo), hi)
			}
		})
		return result(out, a.Shape, []*Tensor{a}, func(g []float32) {
			grad := a.ensureGradCPU()
			if grad == nil {
				return
			}
			parallelFor(len(ad), func(start, end int) {
				as, gs, ds := ad[start:end], g[start:end], grad[start:end]
				i := 0
				if len(as) >= 8 {
					clampBwdAVX(&ds[0], &as[0], &gs[0], len(as), lo, hi)
					i = len(as) &^ 7
				}
				for ; i < len(as); i++ {
					if as[i] >= lo && as[i] <= hi {
						ds[i] += gs[i]
					}
				}
			})
		})
	}
	return unary(a, func(x float32) float32 { return min(max(x, lo), hi) }, func(x float32) float32 {
		if x >= lo && x <= hi {
			return 1
		}
		return 0
	})
}

// PowScalar raises each element to a constant power.
func PowScalar(a *Tensor, p float32) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceScalarOp(gpu.ScalarPow, "pow_scalar", a, p)
	}
	a = a.Contiguous()
	if dispatchBackend("pow_scalar", a.Device) {
		return gpuPowScalar(a, p)
	}
	return unary(a, func(x float32) float32 { return float32(math.Pow(float64(x), float64(p))) }, func(x float32) float32 {
		if p == 0 {
			return 0
		}
		return p * float32(math.Pow(float64(x), float64(p-1)))
	})
}
func ReLU(a *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceUnaryOp(gpu.UnaryReLU, "relu", a)
	}
	a = a.Contiguous()
	if dispatchBackend("relu", a.Device) {
		return gpuUnary(a, 4)
	}
	ad := a.Data
	out := cpuAllocUninit(len(ad))
	parallelFor(len(ad), func(start, end int) {
		os, as := out[start:end], ad[start:end]
		i := 0
		if useCPUAVX2 && len(as) >= 8 {
			reluFwdAVX(&os[0], &as[0], len(as))
			i = len(as) &^ 7
		}
		for ; i < len(as); i++ {
			if as[i] > 0 {
				os[i] = as[i]
			} else {
				os[i] = 0
			}
		}
	})
	return result(out, append([]int(nil), a.Shape...), []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		parallelFor(len(g), func(start, end int) {
			ds, gs, as := grad[start:end], g[start:end], ad[start:end]
			i := 0
			if useCPUAVX2 && len(gs) >= 8 {
				reluBwdAVX(&ds[0], &as[0], &gs[0], len(gs))
				i = len(gs) &^ 7
			}
			for ; i < len(gs); i++ {
				if as[i] > 0 {
					ds[i] += gs[i]
				}
			}
		})
	})
}
func erfApprox32(x float32) float32 {
	if x != x {
		return x
	}
	ax := x
	if ax < 0 {
		ax = -ax
	}
	if ax > 6 {
		if x < 0 {
			return -1
		}
		return 1
	}
	t := 1 / (1 + 0.3275911*ax)
	e := 1 - (((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*float32(math.Exp(float64(-ax*ax)))
	if x < 0 {
		return -e
	}
	return e
}

func GELU(a *Tensor, approx bool) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceGELU(a, approx)
	}
	a = a.Contiguous()
	if dispatchBackend("gelu", a.Device) {
		if approx {
			return gpuUnary(a, 6)
		}
		return gpuUnary(a, 5)
	}
	if !approx {
		ad := a.Data
		out := cpuAllocUninit(len(ad))
		const invSqrt2 = float32(1 / math.Sqrt2)
		const invSqrt2Pi32 = float32(invSqrt2Pi)
		parallelFor(len(ad), func(start, end int) {
			os, as := out[start:end], ad[start:end]
			i := 0
			if useCPUAVX2 && len(as) >= 8 {
				geluFwdAVX(&os[0], &as[0], len(as))
				i = len(as) &^ 7
			}
			for ; i < len(as); i++ {
				x := as[i]
				if x > 10 {
					os[i] = x
				} else if x < -10 {
					os[i] = 0
				} else {
					os[i] = 0.5 * x * (1 + erfApprox32(x*invSqrt2))
				}
			}
		})
		return result(out, a.Shape, []*Tensor{a}, func(g []float32) {
			grad := a.ensureGradCPU()
			if grad == nil {
				return
			}
			parallelFor(len(ad), func(start, end int) {
				as, gs, ds := ad[start:end], g[start:end], grad[start:end]
				i := 0
				if useCPUAVX2 && len(as) >= 8 {
					geluBwdAVX(&ds[0], &as[0], &gs[0], len(as))
					i = len(as) &^ 7
				}
				for ; i < len(as); i++ {
					x := as[i]
					if math.IsNaN(float64(x)) {
						ds[i] += gs[i] * x
					} else if x > 10 {
						ds[i] += gs[i]
					} else if x >= -10 {
						e := float32(math.Exp(float64(-0.5 * x * x)))
						ax := x * invSqrt2
						if ax < 0 {
							ax = -ax
						}
						t := 1 / (1 + 0.3275911*ax)
						erfVal := 1 - (((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*e
						if x < 0 {
							erfVal = -erfVal
						}
						ds[i] += gs[i] * (0.5*(1+erfVal) + x*e*invSqrt2Pi32)
					}
				}
			})
		})
	}
	if useCPUAVX2 && len(a.Data) >= 8 {
		ad := a.Data
		out := cpuAllocUninit(len(ad))
		parallelFor(len(ad), func(start, end int) {
			os, as := out[start:end], ad[start:end]
			i := 0
			if len(as) >= 8 {
				geluApproxFwdAVX(&os[0], &as[0], len(as))
				i = len(as) &^ 7
			}
			for ; i < len(as); i++ {
				v := float64(as[i])
				os[i] = float32(.5 * v * (1 + math.Tanh(sqrt2OverPi*(v+.044715*v*v*v))))
			}
		})
		return result(out, a.Shape, []*Tensor{a}, func(g []float32) {
			grad := a.ensureGradCPU()
			if grad == nil {
				return
			}
			parallelFor(len(ad), func(start, end int) {
				as, gs, ds := ad[start:end], g[start:end], grad[start:end]
				i := 0
				if len(as) >= 8 {
					geluApproxBwdAVX(&ds[0], &as[0], &gs[0], len(as))
					i = len(as) &^ 7
				}
				for ; i < len(as); i++ {
					v := float64(as[i])
					u := sqrt2OverPi * (v + .044715*v*v*v)
					th := math.Tanh(u)
					ds[i] += gs[i] * float32(.5*(1+th)+.5*v*(1-th*th)*sqrt2OverPi*(1+3*.044715*v*v))
				}
			})
		})
	}
	return unary(a, func(x float32) float32 {
		v := float64(x)
		return float32(.5 * v * (1 + math.Tanh(sqrt2OverPi*(v+.044715*v*v*v))))
	}, func(x float32) float32 {
		v := float64(x)
		u := sqrt2OverPi * (v + .044715*v*v*v)
		th := math.Tanh(u)
		return float32(.5*(1+th) + .5*v*(1-th*th)*sqrt2OverPi*(1+3*.044715*v*v))
	})
}
