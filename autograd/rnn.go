package autograd

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"sync/atomic"

	"github.com/yh2237/gograd/tensor"
)

type rnnCellParams struct {
	weightIH, weightHH, biasIH, biasHH *Tensor
	parameters                         []Parameter
}

func (p *rnnCellParams) close() {
	for _, t := range []*Tensor{p.weightIH, p.weightHH, p.biasIH, p.biasHH} {
		if t != nil {
			t.Close()
		}
	}
}

func newRNNCellParams(gates, inputSize, hiddenSize int, bias bool, device tensor.Device, rng *rand.Rand) (*rnnCellParams, error) {
	if rng == nil {
		rng = rand.New(rand.NewSource(1))
	}
	bound := 1 / math.Sqrt(float64(hiddenSize))
	init := func(int) float32 { return float32((rng.Float64()*2 - 1) * bound) }
	p := &rnnCellParams{}
	var err error
	if p.weightIH, err = layerParameter([]int{gates * hiddenSize, inputSize}, device, init); err != nil {
		p.close()
		return nil, err
	}
	p.parameters = append(p.parameters, Parameter{"weight_ih", p.weightIH})
	if p.weightHH, err = layerParameter([]int{gates * hiddenSize, hiddenSize}, device, init); err != nil {
		p.close()
		return nil, err
	}
	p.parameters = append(p.parameters, Parameter{"weight_hh", p.weightHH})
	if bias {
		if p.biasIH, err = layerParameter([]int{gates * hiddenSize}, device, init); err != nil {
			p.close()
			return nil, err
		}
		p.parameters = append(p.parameters, Parameter{"bias_ih", p.biasIH})
		if p.biasHH, err = layerParameter([]int{gates * hiddenSize}, device, init); err != nil {
			p.close()
			return nil, err
		}
		p.parameters = append(p.parameters, Parameter{"bias_hh", p.biasHH})
	}
	return p, nil
}

func closeModuleState(m *Module) {
	if m == nil {
		return
	}
	for _, entries := range [][]Parameter{m.Parameters, m.Buffers} {
		for _, p := range entries {
			if p.Value != nil {
				p.Value.Close()
			}
		}
	}
	for _, child := range m.Children {
		closeModuleState(child.Module)
	}
}

func rnnZeros(like *Tensor, shape []int) *Tensor {
	z, err := Zeros(shape, like.Device, false)
	if err != nil {
		panic(err)
	}
	z.ephemeral = true
	z.execution = like.execution
	return z
}

func rnnSliceState(state *Tensor, idx int) *Tensor {
	return SqueezeAxis(Slice(state, 0, idx, idx+1), 0)
}

func validateRNNState(state *Tensor, name string, rows, batch, hidden int) {
	if state == nil {
		return
	}
	if len(state.Shape) != 3 || state.Shape[0] != rows || state.Shape[1] != batch || state.Shape[2] != hidden {
		panic("autograd: invalid " + name + " shape")
	}
}

func rnnCanFuseCPU(ts ...*Tensor) bool {
	for _, t := range ts {
		if t != nil && (t.Device != tensor.CPU || !t.IsContiguous()) {
			return false
		}
	}
	return true
}

func rnnRawData(t *Tensor) []float32 {
	if t == nil {
		return nil
	}
	return t.Data
}

func rnnMatMulNTBiasRaw(out, a, w, b []float32, rows, n, k int, wTensor *Tensor) {
	if wTensor != nil && wTensor.storage != nil && !wTensor.intermediate && rows > 4 {
		if packed, ok := wTensor.storage.tryPackedB(w, n, k, true); ok {
			tensor.SGEMMPackedWorkers(false, rows, n, k, a, packed, out, false, runtime.GOMAXPROCS(0))
			if len(b) > 0 {
				rnnAddBiasRows(out, b, rows, n)
			}
			return
		}
	}
	tensor.SGEMMOp(out, a, w, rows, n, k, false, true)
	if len(b) > 0 {
		rnnAddBiasRows(out, b, rows, n)
	}
}

func rnnMatMulNNRaw(out, a, w []float32, rows, n, k int, wTensor *Tensor) {
	if wTensor != nil && wTensor.storage != nil && !wTensor.intermediate {
		if packed, ok := wTensor.storage.tryPackedB(w, n, k, false); ok {
			tensor.SGEMMPackedWorkers(false, rows, n, k, a, packed, out, false, runtime.GOMAXPROCS(0))
			return
		}
	}
	tensor.SGEMMOp(out, a, w, rows, n, k, false, false)
}

func rnnAddBiasRows(out, b []float32, rows, n int) {
	if rows <= 0 || n <= 0 || len(b) == 0 {
		return
	}
	parallelForWork(rows, n, func(startRow, endRow int) {
		for row := startRow; row < endRow; row++ {
			base := row * n
			avxAddAccum(out[base:base+n], b)
		}
	})
}

func rnnFillBiasRows(out, b []float32, rows, n int) {
	if len(out) == 0 {
		return
	}
	if len(b) == 0 {
		clear(out)
		return
	}
	for row := 0; row < rows; row++ {
		copy(out[row*n:(row+1)*n], b)
	}
}

func rnnSumRows(dst, src []float32, rows, n int) {
	clear(dst)
	for row := 0; row < rows; row++ {
		base := row * n
		avxAddAccum(dst, src[base:base+n])
	}
}

func rnnSigmoidInPlace(a []float32) {
	n := len(a)
	i := 0
	if useCPUAVX2 && n >= 8 {
		sigmoidFwdAVX(&a[0], &a[0], n)
		i = n &^ 7
	}
	for ; i < n; i++ {
		a[i] = sigmoid32(a[i])
	}
}

func rnnTanhInPlace(a []float32) {
	n := len(a)
	i := 0
	if useCPUAVX2 && n >= 8 {
		tanhFwdAVX(&a[0], &a[0], n)
		i = n &^ 7
	}
	for ; i < n; i++ {
		a[i] = float32(math.Tanh(float64(a[i])))
	}
}

func rnnMulBlock(dst, a, b []float32) {
	n := len(dst)
	i := 0
	if useCPUAVX2 && n >= 8 {
		mulAVX(&dst[0], &a[0], &b[0], n)
		i = n &^ 7
	}
	for ; i < n; i++ {
		dst[i] = a[i] * b[i]
	}
}

func rnnSavedHolder(data []float32) *Tensor {
	return &Tensor{
		Data: data, storage: cpuStorage(data, true), Shape: []int{len(data)}, Strides: []int{1},
		DType: Float32, Device: tensor.CPU, intermediate: true,
	}
}

func rnnDropoutForwardInPlace(buf []float32, p float32, seed uint32) {
	cutoff := uint32(float64(p) * 4294967296.0)
	invKeep := 1 / (1 - p)
	parallelFor(len(buf), func(start, end int) {
		i := start
		if useCPUAVX2 && end-start >= 8 {
			dropoutFwdAVX(&buf[start], &buf[start], end-start, uint32(start), seed, cutoff, invKeep)
			i = start + ((end - start) &^ 7)
		}
		for ; i < end; i++ {
			x := uint32(i) ^ seed
			x ^= x >> 16
			x *= 0x7feb352d
			x ^= x >> 15
			x *= 0x846ca68b
			x ^= x >> 16
			if x >= cutoff {
				buf[i] *= invKeep
			} else {
				buf[i] = 0
			}
		}
	})
}

func rnnDropoutBackwardInPlace(buf []float32, p float32, seed uint32) {
	cutoff := uint32(float64(p) * 4294967296.0)
	invKeep := 1 / (1 - p)
	parallelFor(len(buf), func(start, end int) {
		for i := start; i < end; i++ {
			x := uint32(i) ^ seed
			x ^= x >> 16
			x *= 0x7feb352d
			x ^= x >> 15
			x *= 0x846ca68b
			x ^= x >> 16
			if x >= cutoff {
				buf[i] *= invKeep
			} else {
				buf[i] = 0
			}
		}
	})
}

// rnnGradSync combines upstream gradients from multi-output nodes before one
// shared backward runs. Outputs on one graph are all marked inBackward before
// any callback executes, so a pending sibling is distinguishable from one that
// is absent from the loss.
type rnnGradSync struct {
	outs      []*Tensor
	delivered []bool
	saved     [][]float32
	run       func([][]float32)
}

func (s *rnnGradSync) deliver(i int, g []float32) {
	s.delivered[i] = true
	for j, o := range s.outs {
		if j != i && o != nil && !s.delivered[j] && o.inBackward.Load() {
			buf := cpuAllocUninit(len(g))
			copy(buf, g)
			s.saved[i] = buf
			return
		}
	}
	var stored [][]float32
	grads := make([][]float32, len(s.outs))
	for j := range s.outs {
		if s.saved[j] != nil {
			grads[j] = s.saved[j]
			stored = append(stored, s.saved[j])
			s.saved[j] = nil
		}
	}
	grads[i] = g
	s.run(grads)
	for _, b := range stored {
		cpuRelease(b)
	}
	for j := range s.delivered {
		s.delivered[j] = false
	}
}

func carveSlice(flat []float32, off *int, n int) []float32 {
	s := flat[*off : *off+n]
	*off += n
	return s
}

type GRUCell struct {
	Module
	InputSize, HiddenSize              int
	WeightIH, WeightHH, BiasIH, BiasHH *Tensor
}

func NewGRUCell(inputSize, hiddenSize int, bias bool, device tensor.Device, rng *rand.Rand) (*GRUCell, error) {
	if inputSize < 1 || hiddenSize < 1 || hiddenSize > math.MaxInt/4 {
		return nil, fmt.Errorf("autograd: invalid GRUCell dimensions")
	}
	p, err := newRNNCellParams(3, inputSize, hiddenSize, bias, device, rng)
	if err != nil {
		return nil, err
	}
	c := &GRUCell{
		InputSize: inputSize, HiddenSize: hiddenSize,
		WeightIH: p.weightIH, WeightHH: p.weightHH, BiasIH: p.biasIH, BiasHH: p.biasHH,
	}
	c.Module.Parameters = p.parameters
	return c, nil
}

func (c *GRUCell) StateModule() *Module { return &c.Module }
func (c *GRUCell) Train(training bool)  { c.Module.Train(training) }
func (c *GRUCell) Close()               { closeModuleState(&c.Module) }

func (c *GRUCell) Forward(x, h *Tensor) *Tensor {
	if x == nil || len(x.Shape) != 2 || x.Shape[1] != c.InputSize {
		panic("autograd: invalid GRUCell input shape")
	}
	batch := x.Shape[0]
	if h != nil && (len(h.Shape) != 2 || h.Shape[0] != batch || h.Shape[1] != c.HiddenSize) {
		panic("autograd: invalid GRUCell hidden shape")
	}
	if rnnCanFuseCPU(x, h, c.WeightIH, c.WeightHH, c.BiasIH, c.BiasHH) {
		return c.forwardCPU(x, h)
	}
	if h == nil {
		h = rnnZeros(x, []int{batch, c.HiddenSize})
	}
	gi := matMulTransBBias(x, c.WeightIH, c.BiasIH)
	gh := matMulTransBBias(h, c.WeightHH, c.BiasHH)
	hidden := c.HiddenSize
	ir, iz, in := Slice(gi, 1, 0, hidden), Slice(gi, 1, hidden, 2*hidden), Slice(gi, 1, 2*hidden, 3*hidden)
	hr, hz, hn := Slice(gh, 1, 0, hidden), Slice(gh, 1, hidden, 2*hidden), Slice(gh, 1, 2*hidden, 3*hidden)
	r := Sigmoid(Add(ir, hr))
	z := Sigmoid(Add(iz, hz))
	n := Tanh(Add(in, Mul(r, hn)))
	return Add(Mul(AddScalar(MulScalar(z, -1), 1), n), Mul(z, h))
}

func (c *GRUCell) forwardCPU(x, h *Tensor) *Tensor {
	batch, hidden := x.Shape[0], c.HiddenSize
	gates := 3
	ghSize := gates * hidden
	parents := []*Tensor{x, c.WeightIH, c.WeightHH}
	if c.BiasIH != nil {
		parents = append(parents, c.BiasIH)
	}
	if c.BiasHH != nil {
		parents = append(parents, c.BiasHH)
	}
	if h != nil {
		parents = append(parents, h)
	}
	same(x, parents[1:]...)
	_, req := graphRecording(parents)

	gi := cpuAllocUninit(batch * ghSize)
	gh := cpuAllocUninit(batch * ghSize)
	defer cpuRelease(gi)
	defer cpuRelease(gh)
	out := cpuAllocUninit(batch * hidden)

	rnnMatMulNTBiasRaw(gi, x.Data, c.WeightIH.Data, rnnRawData(c.BiasIH), batch, ghSize, c.InputSize, c.WeightIH)
	hData := rnnRawData(h)
	if hData != nil {
		rnnMatMulNTBiasRaw(gh, hData, c.WeightHH.Data, rnnRawData(c.BiasHH), batch, ghSize, hidden, c.WeightHH)
	} else {
		rnnFillBiasRows(gh, rnnRawData(c.BiasHH), batch, ghSize)
	}

	var holder *Tensor
	var saveR, saveZ, saveN, saveHN []float32
	if req {
		flat := cpuAllocUninit(4 * batch * hidden)
		holder = rnnSavedHolder(flat)
		n := batch * hidden
		off := 0
		saveR = carveSlice(flat, &off, n)
		saveZ = carveSlice(flat, &off, n)
		saveN = carveSlice(flat, &off, n)
		saveHN = carveSlice(flat, &off, n)
	}
	parallelForWork(batch, hidden*12, func(bStart, bEnd int) {
		for b := bStart; b < bEnd; b++ {
			giRow := gi[b*ghSize : (b+1)*ghSize]
			ghRow := gh[b*ghSize : (b+1)*ghSize]
			if saveHN != nil {
				copy(saveHN[b*hidden:(b+1)*hidden], ghRow[2*hidden:3*hidden])
			}
			avxAddAccum(ghRow[0:hidden], giRow[0:hidden])
			avxAddAccum(ghRow[hidden:2*hidden], giRow[hidden:2*hidden])
			rRow := ghRow[0:hidden]
			zRow := ghRow[hidden : 2*hidden]
			cand := ghRow[2*hidden : 3*hidden]
			rnnSigmoidInPlace(rRow)
			rnnSigmoidInPlace(zRow)
			inRow := giRow[2*hidden : 3*hidden]
			for j := 0; j < hidden; j++ {
				cand[j] = inRow[j] + rRow[j]*cand[j]
			}
			rnnTanhInPlace(cand)
			outRow := out[b*hidden : (b+1)*hidden]
			if hData != nil {
				hRow := hData[b*hidden : (b+1)*hidden]
				for j := 0; j < hidden; j++ {
					outRow[j] = (1-zRow[j])*cand[j] + zRow[j]*hRow[j]
				}
			} else {
				for j := 0; j < hidden; j++ {
					outRow[j] = (1 - zRow[j]) * cand[j]
				}
			}
			if saveR != nil {
				pos := b * hidden
				copy(saveR[pos:pos+hidden], rRow)
				copy(saveZ[pos:pos+hidden], zRow)
				copy(saveN[pos:pos+hidden], cand)
			}
		}
	})
	shape := []int{batch, hidden}
	if req {
		back := func(g []float32) {
			gruCellBackwardCPU(x, h, c.WeightIH, c.WeightHH, c.BiasIH, c.BiasHH, saveR, saveZ, saveN, saveHN, g, batch, hidden)
		}
		res := resultWithSaved(out, shape, parents, []*Tensor{holder}, back)
		holder.Close()
		return res
	}
	return resultWithSaved(out, shape, parents, nil, nil)
}

func gruCellBackwardCPU(x, h, weightIH, weightHH, biasIH, biasHH *Tensor, saveR, saveZ, saveN, saveHN, grad []float32, batch, hidden int) {
	gates := 3
	ghSize := gates * hidden
	hData := rnnRawData(h)
	dgi := cpuAllocUninit(batch * ghSize)
	dgh := cpuAllocUninit(batch * ghSize)
	defer cpuRelease(dgi)
	defer cpuRelease(dgh)
	parallelForWork(batch*hidden, 64, func(start, end int) {
		for u := start; u < end; u++ {
			b, j := u/hidden, u%hidden
			r, z, n, hn := saveR[u], saveZ[u], saveN[u], saveHN[u]
			var hv float32
			if hData != nil {
				hv = hData[u]
			}
			dh := grad[u]
			dn := dh * (1 - z)
			dz := dh * (hv - n)
			daN := dn * (1 - n*n)
			daR := daN * hn * r * (1 - r)
			daZ := dz * z * (1 - z)
			giBase := b * ghSize
			dgi[giBase+j] = daR
			dgi[giBase+hidden+j] = daZ
			dgi[giBase+2*hidden+j] = daN
			dgh[giBase+j] = daR
			dgh[giBase+hidden+j] = daZ
			dgh[giBase+2*hidden+j] = daN * r
		}
	})
	if h != nil && h.RequiresGrad {
		dh := cpuAllocUninit(batch * hidden)
		rnnMatMulNNRaw(dh, dgh, weightHH.Data, batch, hidden, ghSize, weightHH)
		for u := 0; u < batch*hidden; u++ {
			dh[u] += grad[u] * saveZ[u]
		}
		h.addGradPooled(dh)
	}
	if x.RequiresGrad {
		dx := cpuAllocUninit(batch * x.Shape[1])
		rnnMatMulNNRaw(dx, dgi, weightIH.Data, batch, x.Shape[1], ghSize, weightIH)
		x.addGradPooled(dx)
	}
	if weightIH.RequiresGrad {
		dw := cpuAllocUninit(ghSize * x.Shape[1])
		tensor.SGEMMOp(dw, dgi, x.Data, ghSize, x.Shape[1], batch, true, false)
		weightIH.addGradPooled(dw)
	}
	if weightHH.RequiresGrad {
		if hData != nil {
			dw := cpuAllocUninit(ghSize * hidden)
			tensor.SGEMMOp(dw, dgh, hData, ghSize, hidden, batch, true, false)
			weightHH.addGradPooled(dw)
		} else {
			dw := cpuAlloc(ghSize * hidden)
			weightHH.addGradPooled(dw)
		}
	}
	if biasIH != nil && biasIH.RequiresGrad {
		db := cpuAllocUninit(ghSize)
		rnnSumRows(db, dgi, batch, ghSize)
		biasIH.addGradPooled(db)
	}
	if biasHH != nil && biasHH.RequiresGrad {
		db := cpuAllocUninit(ghSize)
		rnnSumRows(db, dgh, batch, ghSize)
		biasHH.addGradPooled(db)
	}
}

type LSTMCell struct {
	Module
	InputSize, HiddenSize              int
	WeightIH, WeightHH, BiasIH, BiasHH *Tensor
}

func NewLSTMCell(inputSize, hiddenSize int, bias bool, device tensor.Device, rng *rand.Rand) (*LSTMCell, error) {
	if inputSize < 1 || hiddenSize < 1 || hiddenSize > math.MaxInt/4 {
		return nil, fmt.Errorf("autograd: invalid LSTMCell dimensions")
	}
	p, err := newRNNCellParams(4, inputSize, hiddenSize, bias, device, rng)
	if err != nil {
		return nil, err
	}
	c := &LSTMCell{
		InputSize: inputSize, HiddenSize: hiddenSize,
		WeightIH: p.weightIH, WeightHH: p.weightHH, BiasIH: p.biasIH, BiasHH: p.biasHH,
	}
	c.Module.Parameters = p.parameters
	return c, nil
}

func (c *LSTMCell) StateModule() *Module { return &c.Module }
func (c *LSTMCell) Train(training bool)  { c.Module.Train(training) }
func (c *LSTMCell) Close()               { closeModuleState(&c.Module) }

func (c *LSTMCell) Forward(x, h, cellState *Tensor) (nextH, nextC *Tensor) {
	if x == nil || len(x.Shape) != 2 || x.Shape[1] != c.InputSize {
		panic("autograd: invalid LSTMCell input shape")
	}
	batch := x.Shape[0]
	if h != nil && (len(h.Shape) != 2 || h.Shape[0] != batch || h.Shape[1] != c.HiddenSize) {
		panic("autograd: invalid LSTMCell hidden shape")
	}
	if cellState != nil && (len(cellState.Shape) != 2 || cellState.Shape[0] != batch || cellState.Shape[1] != c.HiddenSize) {
		panic("autograd: invalid LSTMCell cell shape")
	}
	if rnnCanFuseCPU(x, h, cellState, c.WeightIH, c.WeightHH, c.BiasIH, c.BiasHH) {
		return c.forwardCPU(x, h, cellState)
	}
	if h == nil {
		h = rnnZeros(x, []int{batch, c.HiddenSize})
	}
	if cellState == nil {
		cellState = rnnZeros(x, []int{batch, c.HiddenSize})
	}
	gates := Add(matMulTransBBias(x, c.WeightIH, c.BiasIH), matMulTransBBias(h, c.WeightHH, c.BiasHH))
	hidden := c.HiddenSize
	i := Sigmoid(Slice(gates, 1, 0, hidden))
	f := Sigmoid(Slice(gates, 1, hidden, 2*hidden))
	g := Tanh(Slice(gates, 1, 2*hidden, 3*hidden))
	o := Sigmoid(Slice(gates, 1, 3*hidden, 4*hidden))
	nextC = Add(Mul(f, cellState), Mul(i, g))
	nextH = Mul(o, Tanh(nextC))
	return nextH, nextC
}

func (c *LSTMCell) forwardCPU(x, h, cellState *Tensor) (nextH, nextC *Tensor) {
	batch, hidden := x.Shape[0], c.HiddenSize
	gates := 4
	ghSize := gates * hidden
	parents := []*Tensor{x, c.WeightIH, c.WeightHH}
	if c.BiasIH != nil {
		parents = append(parents, c.BiasIH)
	}
	if c.BiasHH != nil {
		parents = append(parents, c.BiasHH)
	}
	if h != nil {
		parents = append(parents, h)
	}
	if cellState != nil {
		parents = append(parents, cellState)
	}
	same(x, parents[1:]...)
	_, req := graphRecording(parents)

	gi := cpuAllocUninit(batch * ghSize)
	gh := cpuAllocUninit(batch * ghSize)
	defer cpuRelease(gi)
	defer cpuRelease(gh)
	hOut := cpuAllocUninit(batch * hidden)
	cOut := cpuAllocUninit(batch * hidden)

	rnnMatMulNTBiasRaw(gi, x.Data, c.WeightIH.Data, rnnRawData(c.BiasIH), batch, ghSize, c.InputSize, c.WeightIH)
	hData := rnnRawData(h)
	if hData != nil {
		rnnMatMulNTBiasRaw(gh, hData, c.WeightHH.Data, rnnRawData(c.BiasHH), batch, ghSize, hidden, c.WeightHH)
	} else {
		rnnFillBiasRows(gh, rnnRawData(c.BiasHH), batch, ghSize)
	}
	cData := rnnRawData(cellState)

	var holder *Tensor
	var saveI, saveF, saveG, saveO, saveTH []float32
	if req {
		flat := cpuAllocUninit(5 * batch * hidden)
		holder = rnnSavedHolder(flat)
		n := batch * hidden
		off := 0
		saveI = carveSlice(flat, &off, n)
		saveF = carveSlice(flat, &off, n)
		saveG = carveSlice(flat, &off, n)
		saveO = carveSlice(flat, &off, n)
		saveTH = carveSlice(flat, &off, n)
	}
	parallelForWork(batch, hidden*16, func(bStart, bEnd int) {
		for b := bStart; b < bEnd; b++ {
			giRow := gi[b*ghSize : (b+1)*ghSize]
			ghRow := gh[b*ghSize : (b+1)*ghSize]
			avxAddAccum(ghRow, giRow)
			iRow := ghRow[0:hidden]
			fRow := ghRow[hidden : 2*hidden]
			gRow := ghRow[2*hidden : 3*hidden]
			oRow := ghRow[3*hidden : 4*hidden]
			rnnSigmoidInPlace(iRow)
			rnnSigmoidInPlace(fRow)
			rnnTanhInPlace(gRow)
			rnnSigmoidInPlace(oRow)
			cOutRow := cOut[b*hidden : (b+1)*hidden]
			if cData != nil {
				cPrevRow := cData[b*hidden : (b+1)*hidden]
				for j := 0; j < hidden; j++ {
					cOutRow[j] = fRow[j]*cPrevRow[j] + iRow[j]*gRow[j]
				}
			} else {
				for j := 0; j < hidden; j++ {
					cOutRow[j] = iRow[j] * gRow[j]
				}
			}
			if saveI != nil {
				pos := b * hidden
				copy(saveI[pos:pos+hidden], iRow)
				copy(saveF[pos:pos+hidden], fRow)
				copy(saveG[pos:pos+hidden], gRow)
				copy(saveO[pos:pos+hidden], oRow)
			}
			thRow := hOut[b*hidden : (b+1)*hidden]
			copy(thRow, cOutRow)
			rnnTanhInPlace(thRow)
			if saveTH != nil {
				copy(saveTH[b*hidden:(b+1)*hidden], thRow)
			}
			rnnMulBlock(thRow, oRow, thRow)
		}
	})
	hShape := []int{batch, hidden}
	cShape := []int{batch, hidden}
	if req {
		sync := &rnnGradSync{outs: make([]*Tensor, 2), delivered: make([]bool, 2), saved: make([][]float32, 2)}
		sync.run = func(grads [][]float32) {
			lstmCellBackwardCPU(x, h, cellState, c.WeightIH, c.WeightHH, c.BiasIH, c.BiasHH, saveI, saveF, saveG, saveO, saveTH, grads[0], grads[1], batch, hidden)
		}
		nh := resultWithSaved(hOut, hShape, parents, []*Tensor{holder}, nil)
		nc := resultWithSaved(cOut, cShape, parents, []*Tensor{holder}, nil)
		holder.Close()
		sync.outs = []*Tensor{nh, nc}
		nh.backward = func(g []float32) { sync.deliver(0, g) }
		nc.backward = func(g []float32) { sync.deliver(1, g) }
		return nh, nc
	}
	nh := resultWithSaved(hOut, hShape, parents, nil, nil)
	nc := resultWithSaved(cOut, cShape, parents, nil, nil)
	return nh, nc
}

func lstmCellBackwardCPU(x, h, cellState, weightIH, weightHH, biasIH, biasHH *Tensor, saveI, saveF, saveG, saveO, saveTH, gradH, gradC []float32, batch, hidden int) {
	gates := 4
	ghSize := gates * hidden
	hData := rnnRawData(h)
	cData := rnnRawData(cellState)
	dgi := cpuAllocUninit(batch * ghSize)
	dgh := cpuAllocUninit(batch * ghSize)
	defer cpuRelease(dgi)
	defer cpuRelease(dgh)
	needDC := cellState != nil && cellState.RequiresGrad
	var dcPrev []float32
	if needDC {
		dcPrev = cpuAllocUninit(batch * hidden)
	}
	parallelForWork(batch*hidden, 64, func(start, end int) {
		for u := start; u < end; u++ {
			b, j := u/hidden, u%hidden
			iv, fv, gv, ov, th := saveI[u], saveF[u], saveG[u], saveO[u], saveTH[u]
			var cp float32
			if cData != nil {
				cp = cData[u]
			}
			var dhVal, dcVal float32
			if gradH != nil {
				dhVal = gradH[u]
			}
			if gradC != nil {
				dcVal = gradC[u]
			}
			dC := dcVal + dhVal*ov*(1-th*th)
			dI := dC * gv * iv * (1 - iv)
			dF := dC * cp * fv * (1 - fv)
			dG := dC * iv * (1 - gv*gv)
			dO := dhVal * th * ov * (1 - ov)
			if needDC {
				dcPrev[u] = dC * fv
			}
			base := b * ghSize
			dgi[base+j] = dI
			dgi[base+hidden+j] = dF
			dgi[base+2*hidden+j] = dG
			dgi[base+3*hidden+j] = dO
			dgh[base+j] = dI
			dgh[base+hidden+j] = dF
			dgh[base+2*hidden+j] = dG
			dgh[base+3*hidden+j] = dO
		}
	})
	if h != nil && h.RequiresGrad {
		dh := cpuAllocUninit(batch * hidden)
		rnnMatMulNNRaw(dh, dgh, weightHH.Data, batch, hidden, ghSize, weightHH)
		h.addGradPooled(dh)
	}
	if needDC {
		cellState.addGradPooled(dcPrev)
	}
	if x.RequiresGrad {
		dx := cpuAllocUninit(batch * x.Shape[1])
		rnnMatMulNNRaw(dx, dgi, weightIH.Data, batch, x.Shape[1], ghSize, weightIH)
		x.addGradPooled(dx)
	}
	if weightIH.RequiresGrad {
		dw := cpuAllocUninit(ghSize * x.Shape[1])
		tensor.SGEMMOp(dw, dgi, x.Data, ghSize, x.Shape[1], batch, true, false)
		weightIH.addGradPooled(dw)
	}
	if weightHH.RequiresGrad {
		if hData != nil {
			dw := cpuAllocUninit(ghSize * hidden)
			tensor.SGEMMOp(dw, dgh, hData, ghSize, hidden, batch, true, false)
			weightHH.addGradPooled(dw)
		} else {
			dw := cpuAlloc(ghSize * hidden)
			weightHH.addGradPooled(dw)
		}
	}
	if biasIH != nil && biasIH.RequiresGrad {
		db := cpuAllocUninit(ghSize)
		rnnSumRows(db, dgi, batch, ghSize)
		biasIH.addGradPooled(db)
	}
	if biasHH != nil && biasHH.RequiresGrad {
		db := cpuAllocUninit(ghSize)
		rnnSumRows(db, dgh, batch, ghSize)
		biasHH.addGradPooled(db)
	}
}

type RNNOptions struct {
	NumLayers     int
	NoBias        bool
	Bidirectional bool
	Dropout       float32
	DropoutSeed   uint64
}

func normalizeRNNOptions(opts RNNOptions) (RNNOptions, error) {
	if opts.NumLayers == 0 {
		opts.NumLayers = 1
	}
	if opts.NumLayers < 0 {
		return opts, fmt.Errorf("autograd: invalid RNN layer count")
	}
	if opts.Dropout < 0 || opts.Dropout >= 1 || math.IsNaN(float64(opts.Dropout)) {
		return opts, fmt.Errorf("autograd: invalid RNN dropout")
	}
	return opts, nil
}

func rnnChildName(layer, direction int) string {
	if direction == 1 {
		return fmt.Sprintf("layer_%d_reverse", layer)
	}
	return fmt.Sprintf("layer_%d", layer)
}

type GRU struct {
	Module
	InputSize, HiddenSize, NumLayers int
	Bidirectional                    bool
	Dropout                          float32
	Training                         bool
	seed                             atomic.Uint64
	cells                            [][]*GRUCell
}

func NewGRU(inputSize, hiddenSize int, opts RNNOptions, device tensor.Device, rng *rand.Rand) (*GRU, error) {
	if inputSize < 1 || hiddenSize < 1 || hiddenSize > math.MaxInt/4 {
		return nil, fmt.Errorf("autograd: invalid GRU dimensions")
	}
	o, err := normalizeRNNOptions(opts)
	if err != nil {
		return nil, err
	}
	if rng == nil {
		rng = rand.New(rand.NewSource(1))
	}
	dirs := 1
	if o.Bidirectional {
		dirs = 2
	}
	g := &GRU{
		InputSize: inputSize, HiddenSize: hiddenSize, NumLayers: o.NumLayers,
		Bidirectional: o.Bidirectional, Dropout: o.Dropout, Training: true,
	}
	g.seed.Store(o.DropoutSeed)
	g.cells = make([][]*GRUCell, o.NumLayers)
	for l := 0; l < o.NumLayers; l++ {
		layerInput := inputSize
		if l > 0 {
			layerInput = hiddenSize * dirs
		}
		g.cells[l] = make([]*GRUCell, 0, dirs)
		for d := 0; d < dirs; d++ {
			cell, err := NewGRUCell(layerInput, hiddenSize, !o.NoBias, device, rng)
			if err != nil {
				g.Close()
				return nil, err
			}
			g.cells[l] = append(g.cells[l], cell)
			g.Module.Children = append(g.Module.Children, NamedModule{Name: rnnChildName(l, d), Module: cell.StateModule()})
		}
	}
	g.Module.OnTrainingChange = func(training bool) { g.Training = training }
	g.Module.Train(true)
	return g, nil
}

func (g *GRU) StateModule() *Module { return &g.Module }
func (g *GRU) Train(training bool)  { g.Module.Train(training) }
func (g *GRU) Close()               { closeModuleState(&g.Module) }

func (g *GRU) nextDropoutSeed() uint32 {
	return uint32(g.seed.Add(1) - 1)
}

func (g *GRU) canFuseCPU(x, h0 *Tensor) bool {
	if !rnnCanFuseCPU(x, h0) {
		return false
	}
	for l := 0; l < g.NumLayers; l++ {
		for _, cell := range g.cells[l] {
			if !rnnCanFuseCPU(cell.WeightIH, cell.WeightHH, cell.BiasIH, cell.BiasHH) {
				return false
			}
		}
	}
	return true
}

func (g *GRU) Forward(x, h0 *Tensor) (output, hn *Tensor) {
	if x == nil || len(x.Shape) != 3 || x.Shape[2] != g.InputSize || x.Shape[0] < 1 || x.Shape[1] < 1 {
		panic("autograd: invalid GRU input shape")
	}
	batch, seq := x.Shape[0], x.Shape[1]
	dirs := 1
	if g.Bidirectional {
		dirs = 2
	}
	validateRNNState(h0, "GRU h0", g.NumLayers*dirs, batch, g.HiddenSize)
	if g.canFuseCPU(x, h0) {
		return g.forwardCPU(x, h0)
	}
	input := x
	hnParts := make([]*Tensor, 0, g.NumLayers*dirs)
	for l := 0; l < g.NumLayers; l++ {
		dirOuts := make([]*Tensor, 0, dirs)
		finalH := make([]*Tensor, 0, dirs)
		for d := 0; d < dirs; d++ {
			idx := l*dirs + d
			var h *Tensor
			if h0 == nil {
				h = rnnZeros(input, []int{batch, g.HiddenSize})
			} else {
				h = rnnSliceState(h0, idx)
			}
			outs := make([]*Tensor, seq)
			cell := g.cells[l][d]
			if d == 0 {
				for t := 0; t < seq; t++ {
					xt := SqueezeAxis(Slice(input, 1, t, t+1), 1)
					h = cell.Forward(xt, h)
					outs[t] = h
				}
			} else {
				for t := seq - 1; t >= 0; t-- {
					xt := SqueezeAxis(Slice(input, 1, t, t+1), 1)
					h = cell.Forward(xt, h)
					outs[t] = h
				}
			}
			dirOuts = append(dirOuts, Stack(1, outs...))
			finalH = append(finalH, h)
		}
		hnParts = append(hnParts, Stack(0, finalH...))
		var layerOut *Tensor
		if dirs == 1 {
			layerOut = dirOuts[0]
		} else {
			layerOut = Concat(2, dirOuts[0], dirOuts[1])
		}
		if l < g.NumLayers-1 && g.Dropout > 0 && g.Training {
			layerOut = Dropout(layerOut, g.Dropout, g.nextDropoutSeed(), true)
		}
		input = layerOut
	}
	return input, Concat(0, hnParts...)
}

type gruDirSave struct {
	r, z, n, hn, hPrev []float32
}

type gruLayerSave struct {
	input         []float32
	dropoutActive bool
	dropoutSeed   uint32
	dirs          []gruDirSave
}

type gruNetSave struct {
	layers []gruLayerSave
}

func carveGRUSave(flat []float32, layers, batch, seq, hidden, dirs int) *gruNetSave {
	s := &gruNetSave{layers: make([]gruLayerSave, layers)}
	off := 0
	for l := 0; l < layers; l++ {
		lay := &s.layers[l]
		if l > 0 {
			lay.input = carveSlice(flat, &off, batch*seq*hidden*dirs)
		}
		lay.dirs = make([]gruDirSave, dirs)
		n := seq * batch * hidden
		for d := 0; d < dirs; d++ {
			lay.dirs[d] = gruDirSave{
				r: carveSlice(flat, &off, n), z: carveSlice(flat, &off, n),
				n: carveSlice(flat, &off, n), hn: carveSlice(flat, &off, n),
				hPrev: carveSlice(flat, &off, n),
			}
		}
	}
	return s
}

func (g *GRU) forwardCPU(x, h0 *Tensor) (output, hn *Tensor) {
	batch, seq := x.Shape[0], x.Shape[1]
	hidden := g.HiddenSize
	gates := 3
	ghSize := gates * hidden
	layers := g.NumLayers
	dirs := 1
	if g.Bidirectional {
		dirs = 2
	}
	parents := []*Tensor{x}
	if h0 != nil {
		parents = append(parents, h0)
	}
	for l := 0; l < layers; l++ {
		for _, cell := range g.cells[l] {
			parents = append(parents, cell.WeightIH, cell.WeightHH)
			if cell.BiasIH != nil {
				parents = append(parents, cell.BiasIH)
			}
			if cell.BiasHH != nil {
				parents = append(parents, cell.BiasHH)
			}
		}
	}
	same(x, parents[1:]...)
	_, req := graphRecording(parents)

	outShape := []int{batch, seq, hidden * dirs}
	hnShape := []int{layers * dirs, batch, hidden}
	outData := cpuAllocUninit(batch * seq * hidden * dirs)
	hnData := cpuAllocUninit(layers * dirs * batch * hidden)
	var holder *Tensor
	var saved *gruNetSave
	if req {
		total := 0
		for l := 0; l < layers; l++ {
			if l > 0 {
				total += batch * seq * hidden * dirs
			}
			total += dirs * 5 * seq * batch * hidden
		}
		flat := cpuAllocUninit(total)
		holder = rnnSavedHolder(flat)
		saved = carveGRUSave(flat, layers, batch, seq, hidden, dirs)
	}
	giFull := cpuAllocUninit(batch * seq * ghSize)
	ghStep := cpuAllocUninit(batch * ghSize)
	defer cpuRelease(giFull)
	defer cpuRelease(ghStep)
	hA := cpuAlloc(batch * hidden)
	hB := cpuAllocUninit(batch * hidden)
	defer cpuRelease(hA)
	defer cpuRelease(hB)

	curIn := x.Data
	var ownedIn []float32
	for l := 0; l < layers; l++ {
		inFeat := g.InputSize
		if l > 0 {
			inFeat = hidden * dirs
		}
		var outBuf []float32
		switch {
		case l == layers-1:
			outBuf = outData
		case req:
			outBuf = saved.layers[l+1].input
		default:
			outBuf = cpuAllocUninit(batch * seq * hidden * dirs)
		}
		for d := 0; d < dirs; d++ {
			cell := g.cells[l][d]
			idx := l*dirs + d
			var sd *gruDirSave
			if req {
				sd = &saved.layers[l].dirs[d]
			}
			rnnMatMulNTBiasRaw(giFull, curIn, cell.WeightIH.Data, rnnRawData(cell.BiasIH), batch*seq, ghSize, inFeat, cell.WeightIH)
			if h0 != nil {
				copy(hA, h0.Data[idx*batch*hidden:(idx+1)*batch*hidden])
			} else {
				clear(hA)
			}
			hCur, hNext := hA, hB
			for k := 0; k < seq; k++ {
				t := k
				if d == 1 {
					t = seq - 1 - k
				}
				if sd != nil {
					copy(sd.hPrev[k*batch*hidden:(k+1)*batch*hidden], hCur)
				}
				rnnMatMulNTBiasRaw(ghStep, hCur, cell.WeightHH.Data, rnnRawData(cell.BiasHH), batch, ghSize, hidden, cell.WeightHH)
				si := k * batch * hidden
				tLocal, siLocal, sdLocal, dLocal := t, si, sd, d
				parallelForWork(batch, hidden*12, func(bStart, bEnd int) {
					for b := bStart; b < bEnd; b++ {
						giBase := (b*seq + tLocal) * ghSize
						giRow := giFull[giBase : giBase+ghSize]
						ghRow := ghStep[b*ghSize : (b+1)*ghSize]
						if sdLocal != nil {
							copy(sdLocal.hn[siLocal+b*hidden:siLocal+(b+1)*hidden], ghRow[2*hidden:3*hidden])
						}
						avxAddAccum(ghRow[0:hidden], giRow[0:hidden])
						avxAddAccum(ghRow[hidden:2*hidden], giRow[hidden:2*hidden])
						rRow := ghRow[0:hidden]
						zRow := ghRow[hidden : 2*hidden]
						cand := ghRow[2*hidden : 3*hidden]
						rnnSigmoidInPlace(rRow)
						rnnSigmoidInPlace(zRow)
						inRow := giRow[2*hidden : 3*hidden]
						for j := 0; j < hidden; j++ {
							cand[j] = inRow[j] + rRow[j]*cand[j]
						}
						rnnTanhInPlace(cand)
						hCurRow := hCur[b*hidden : (b+1)*hidden]
						hNextRow := hNext[b*hidden : (b+1)*hidden]
						outStart := (b*seq+tLocal)*hidden*dirs + dLocal*hidden
						outRow := outBuf[outStart : outStart+hidden]
						for j := 0; j < hidden; j++ {
							hv := (1-zRow[j])*cand[j] + zRow[j]*hCurRow[j]
							hNextRow[j] = hv
							outRow[j] = hv
						}
						if sdLocal != nil {
							pos := siLocal + b*hidden
							copy(sdLocal.r[pos:pos+hidden], rRow)
							copy(sdLocal.z[pos:pos+hidden], zRow)
							copy(sdLocal.n[pos:pos+hidden], cand)
						}
					}
				})
				hCur, hNext = hNext, hCur
			}
			copy(hnData[idx*batch*hidden:(idx+1)*batch*hidden], hCur)
		}
		if l < layers-1 && g.Dropout > 0 && g.Training {
			seed := g.nextDropoutSeed()
			rnnDropoutForwardInPlace(outBuf, g.Dropout, seed)
			if req {
				saved.layers[l].dropoutActive = true
				saved.layers[l].dropoutSeed = seed
			}
		}
		if ownedIn != nil {
			cpuRelease(ownedIn)
			ownedIn = nil
		}
		if l < layers-1 && !req {
			ownedIn = outBuf
		}
		curIn = outBuf
	}
	if holder == nil {
		out := resultWithSaved(outData, outShape, parents, nil, nil)
		hn = resultWithSaved(hnData, hnShape, parents, nil, nil)
		return out, hn
	}
	savedList := []*Tensor{holder}
	out := resultWithSaved(outData, outShape, parents, savedList, nil)
	hn = resultWithSaved(hnData, hnShape, parents, savedList, nil)
	holder.Close()
	if out.RequiresGrad {
		sync := &rnnGradSync{outs: []*Tensor{out, hn}, delivered: make([]bool, 2), saved: make([][]float32, 2)}
		sync.run = func(grads [][]float32) {
			gruBackwardCPU(g, x, h0, saved, grads[0], grads[1])
		}
		out.backward = func(g []float32) { sync.deliver(0, g) }
		hn.backward = func(g []float32) { sync.deliver(1, g) }
	}
	return out, hn
}

func gruBackwardCPU(model *GRU, x, h0 *Tensor, saved *gruNetSave, outGrad, hnGrad []float32) {
	batch, seq := x.Shape[0], x.Shape[1]
	hidden := model.HiddenSize
	gates := 3
	ghSize := gates * hidden
	layers := model.NumLayers
	dirs := 1
	if model.Bidirectional {
		dirs = 2
	}
	dgiAll := cpuAllocUninit(batch * seq * ghSize)
	dghAll := cpuAllocUninit(seq * batch * ghSize)
	dh := cpuAllocUninit(batch * hidden)
	dhMat := cpuAllocUninit(batch * hidden)
	defer cpuRelease(dgiAll)
	defer cpuRelease(dghAll)
	defer cpuRelease(dh)
	defer cpuRelease(dhMat)
	var dh0All []float32
	if h0 != nil && h0.RequiresGrad {
		dh0All = cpuAllocUninit(layers * dirs * batch * hidden)
	}
	curOutGrad := outGrad
	ownsCur := false
	for l := layers - 1; l >= 0; l-- {
		inFeat := model.InputSize
		inData := x.Data
		if l > 0 {
			inFeat = hidden * dirs
			inData = saved.layers[l].input
		}
		dIn := cpuAllocUninit(batch * seq * inFeat)
		for d := 0; d < dirs; d++ {
			cell := model.cells[l][d]
			idx := l*dirs + d
			sd := &saved.layers[l].dirs[d]
			if hnGrad != nil {
				copy(dh, hnGrad[idx*batch*hidden:(idx+1)*batch*hidden])
			} else {
				clear(dh)
			}
			for k := seq - 1; k >= 0; k-- {
				t := k
				if d == 1 {
					t = seq - 1 - k
				}
				if curOutGrad != nil {
					for b := 0; b < batch; b++ {
						src := (b*seq+t)*hidden*dirs + d*hidden
						avxAddAccum(dh[b*hidden:(b+1)*hidden], curOutGrad[src:src+hidden])
					}
				}
				si := k * batch * hidden
				kLocal, tLocal, siLocal, sdLocal := k, t, si, sd
				parallelForWork(batch*hidden, 64, func(start, end int) {
					for u := start; u < end; u++ {
						b, j := u/hidden, u%hidden
						r, z := sdLocal.r[siLocal+u], sdLocal.z[siLocal+u]
						n, hn := sdLocal.n[siLocal+u], sdLocal.hn[siLocal+u]
						hPrev := sdLocal.hPrev[siLocal+u]
						dhOut := dh[u]
						dn := dhOut * (1 - z)
						dz := dhOut * (hPrev - n)
						daN := dn * (1 - n*n)
						daR := daN * hn * r * (1 - r)
						daZ := dz * z * (1 - z)
						giBase := (b*seq + tLocal) * ghSize
						ghBase := (kLocal*batch + b) * ghSize
						dgiAll[giBase+j] = daR
						dgiAll[giBase+hidden+j] = daZ
						dgiAll[giBase+2*hidden+j] = daN
						dghAll[ghBase+j] = daR
						dghAll[ghBase+hidden+j] = daZ
						dghAll[ghBase+2*hidden+j] = daN * r
					}
				})
				dghStep := dghAll[k*batch*ghSize : (k+1)*batch*ghSize]
				rnnMatMulNNRaw(dhMat, dghStep, cell.WeightHH.Data, batch, hidden, ghSize, cell.WeightHH)
				for u := 0; u < batch*hidden; u++ {
					dh[u] = dhMat[u] + dh[u]*sd.z[si+u]
				}
			}
			if dh0All != nil {
				copy(dh0All[idx*batch*hidden:(idx+1)*batch*hidden], dh)
			}
			if d == 0 {
				rnnMatMulNNRaw(dIn, dgiAll, cell.WeightIH.Data, batch*seq, inFeat, ghSize, cell.WeightIH)
			} else {
				dxTmp := cpuAllocUninit(batch * seq * inFeat)
				rnnMatMulNNRaw(dxTmp, dgiAll, cell.WeightIH.Data, batch*seq, inFeat, ghSize, cell.WeightIH)
				avxAddAccum(dIn, dxTmp)
				cpuRelease(dxTmp)
			}
			if cell.WeightIH.RequiresGrad {
				dw := cpuAllocUninit(ghSize * inFeat)
				tensor.SGEMMOp(dw, dgiAll, inData, ghSize, inFeat, batch*seq, true, false)
				cell.WeightIH.addGradPooled(dw)
			}
			if cell.WeightHH.RequiresGrad {
				dw := cpuAllocUninit(ghSize * hidden)
				tensor.SGEMMOp(dw, dghAll, sd.hPrev, ghSize, hidden, seq*batch, true, false)
				cell.WeightHH.addGradPooled(dw)
			}
			if cell.BiasIH != nil && cell.BiasIH.RequiresGrad {
				db := cpuAllocUninit(ghSize)
				rnnSumRows(db, dgiAll, batch*seq, ghSize)
				cell.BiasIH.addGradPooled(db)
			}
			if cell.BiasHH != nil && cell.BiasHH.RequiresGrad {
				db := cpuAllocUninit(ghSize)
				rnnSumRows(db, dghAll, seq*batch, ghSize)
				cell.BiasHH.addGradPooled(db)
			}
		}
		if ownsCur && curOutGrad != nil {
			cpuRelease(curOutGrad)
			curOutGrad = nil
			ownsCur = false
		}
		if l == 0 {
			if x.RequiresGrad {
				x.addGradPooled(dIn)
			} else {
				cpuRelease(dIn)
			}
		} else {
			if saved.layers[l-1].dropoutActive {
				rnnDropoutBackwardInPlace(dIn, model.Dropout, saved.layers[l-1].dropoutSeed)
			}
			curOutGrad = dIn
			ownsCur = true
		}
	}
	if dh0All != nil {
		h0.addGradPooled(dh0All)
	}
}

type LSTM struct {
	Module
	InputSize, HiddenSize, NumLayers int
	Bidirectional                    bool
	Dropout                          float32
	Training                         bool
	seed                             atomic.Uint64
	cells                            [][]*LSTMCell
}

func NewLSTM(inputSize, hiddenSize int, opts RNNOptions, device tensor.Device, rng *rand.Rand) (*LSTM, error) {
	if inputSize < 1 || hiddenSize < 1 || hiddenSize > math.MaxInt/4 {
		return nil, fmt.Errorf("autograd: invalid LSTM dimensions")
	}
	o, err := normalizeRNNOptions(opts)
	if err != nil {
		return nil, err
	}
	if rng == nil {
		rng = rand.New(rand.NewSource(1))
	}
	dirs := 1
	if o.Bidirectional {
		dirs = 2
	}
	m := &LSTM{
		InputSize: inputSize, HiddenSize: hiddenSize, NumLayers: o.NumLayers,
		Bidirectional: o.Bidirectional, Dropout: o.Dropout, Training: true,
	}
	m.seed.Store(o.DropoutSeed)
	m.cells = make([][]*LSTMCell, o.NumLayers)
	for l := 0; l < o.NumLayers; l++ {
		layerInput := inputSize
		if l > 0 {
			layerInput = hiddenSize * dirs
		}
		m.cells[l] = make([]*LSTMCell, 0, dirs)
		for d := 0; d < dirs; d++ {
			cell, err := NewLSTMCell(layerInput, hiddenSize, !o.NoBias, device, rng)
			if err != nil {
				m.Close()
				return nil, err
			}
			m.cells[l] = append(m.cells[l], cell)
			m.Module.Children = append(m.Module.Children, NamedModule{Name: rnnChildName(l, d), Module: cell.StateModule()})
		}
	}
	m.Module.OnTrainingChange = func(training bool) { m.Training = training }
	m.Module.Train(true)
	return m, nil
}

func (m *LSTM) StateModule() *Module { return &m.Module }
func (m *LSTM) Train(training bool)  { m.Module.Train(training) }
func (m *LSTM) Close()               { closeModuleState(&m.Module) }

func (m *LSTM) nextDropoutSeed() uint32 {
	return uint32(m.seed.Add(1) - 1)
}

func (m *LSTM) canFuseCPU(x, h0, c0 *Tensor) bool {
	if !rnnCanFuseCPU(x, h0, c0) {
		return false
	}
	for l := 0; l < m.NumLayers; l++ {
		for _, cell := range m.cells[l] {
			if !rnnCanFuseCPU(cell.WeightIH, cell.WeightHH, cell.BiasIH, cell.BiasHH) {
				return false
			}
		}
	}
	return true
}

func (m *LSTM) Forward(x, h0, c0 *Tensor) (output, hn, cn *Tensor) {
	if x == nil || len(x.Shape) != 3 || x.Shape[2] != m.InputSize || x.Shape[0] < 1 || x.Shape[1] < 1 {
		panic("autograd: invalid LSTM input shape")
	}
	batch, seq := x.Shape[0], x.Shape[1]
	dirs := 1
	if m.Bidirectional {
		dirs = 2
	}
	validateRNNState(h0, "LSTM h0", m.NumLayers*dirs, batch, m.HiddenSize)
	validateRNNState(c0, "LSTM c0", m.NumLayers*dirs, batch, m.HiddenSize)
	if m.canFuseCPU(x, h0, c0) {
		return m.forwardCPU(x, h0, c0)
	}
	input := x
	hnParts := make([]*Tensor, 0, m.NumLayers*dirs)
	cnParts := make([]*Tensor, 0, m.NumLayers*dirs)
	for l := 0; l < m.NumLayers; l++ {
		dirOuts := make([]*Tensor, 0, dirs)
		finalH := make([]*Tensor, 0, dirs)
		finalC := make([]*Tensor, 0, dirs)
		for d := 0; d < dirs; d++ {
			idx := l*dirs + d
			var h, cellState *Tensor
			if h0 == nil {
				h = rnnZeros(input, []int{batch, m.HiddenSize})
			} else {
				h = rnnSliceState(h0, idx)
			}
			if c0 == nil {
				cellState = rnnZeros(input, []int{batch, m.HiddenSize})
			} else {
				cellState = rnnSliceState(c0, idx)
			}
			outs := make([]*Tensor, seq)
			cell := m.cells[l][d]
			if d == 0 {
				for t := 0; t < seq; t++ {
					xt := SqueezeAxis(Slice(input, 1, t, t+1), 1)
					h, cellState = cell.Forward(xt, h, cellState)
					outs[t] = h
				}
			} else {
				for t := seq - 1; t >= 0; t-- {
					xt := SqueezeAxis(Slice(input, 1, t, t+1), 1)
					h, cellState = cell.Forward(xt, h, cellState)
					outs[t] = h
				}
			}
			dirOuts = append(dirOuts, Stack(1, outs...))
			finalH = append(finalH, h)
			finalC = append(finalC, cellState)
		}
		hnParts = append(hnParts, Stack(0, finalH...))
		cnParts = append(cnParts, Stack(0, finalC...))
		var layerOut *Tensor
		if dirs == 1 {
			layerOut = dirOuts[0]
		} else {
			layerOut = Concat(2, dirOuts[0], dirOuts[1])
		}
		if l < m.NumLayers-1 && m.Dropout > 0 && m.Training {
			layerOut = Dropout(layerOut, m.Dropout, m.nextDropoutSeed(), true)
		}
		input = layerOut
	}
	return input, Concat(0, hnParts...), Concat(0, cnParts...)
}

type lstmDirSave struct {
	i, f, g, o, th, cPrev, hPrev []float32
}

type lstmLayerSave struct {
	input         []float32
	dropoutActive bool
	dropoutSeed   uint32
	dirs          []lstmDirSave
}

type lstmNetSave struct {
	layers []lstmLayerSave
}

func carveLSTMSave(flat []float32, layers, batch, seq, hidden, dirs int) *lstmNetSave {
	s := &lstmNetSave{layers: make([]lstmLayerSave, layers)}
	off := 0
	for l := 0; l < layers; l++ {
		lay := &s.layers[l]
		if l > 0 {
			lay.input = carveSlice(flat, &off, batch*seq*hidden*dirs)
		}
		lay.dirs = make([]lstmDirSave, dirs)
		n := seq * batch * hidden
		for d := 0; d < dirs; d++ {
			lay.dirs[d] = lstmDirSave{
				i: carveSlice(flat, &off, n), f: carveSlice(flat, &off, n),
				g: carveSlice(flat, &off, n), o: carveSlice(flat, &off, n),
				th: carveSlice(flat, &off, n), cPrev: carveSlice(flat, &off, n),
				hPrev: carveSlice(flat, &off, n),
			}
		}
	}
	return s
}

func (m *LSTM) forwardCPU(x, h0, c0 *Tensor) (output, hn, cn *Tensor) {
	batch, seq := x.Shape[0], x.Shape[1]
	hidden := m.HiddenSize
	gates := 4
	ghSize := gates * hidden
	layers := m.NumLayers
	dirs := 1
	if m.Bidirectional {
		dirs = 2
	}
	parents := []*Tensor{x}
	if h0 != nil {
		parents = append(parents, h0)
	}
	if c0 != nil {
		parents = append(parents, c0)
	}
	for l := 0; l < layers; l++ {
		for _, cell := range m.cells[l] {
			parents = append(parents, cell.WeightIH, cell.WeightHH)
			if cell.BiasIH != nil {
				parents = append(parents, cell.BiasIH)
			}
			if cell.BiasHH != nil {
				parents = append(parents, cell.BiasHH)
			}
		}
	}
	same(x, parents[1:]...)
	_, req := graphRecording(parents)

	outShape := []int{batch, seq, hidden * dirs}
	hnShape := []int{layers * dirs, batch, hidden}
	cnShape := []int{layers * dirs, batch, hidden}
	outData := cpuAllocUninit(batch * seq * hidden * dirs)
	hnData := cpuAllocUninit(layers * dirs * batch * hidden)
	cnData := cpuAllocUninit(layers * dirs * batch * hidden)
	var holder *Tensor
	var saved *lstmNetSave
	if req {
		total := 0
		for l := 0; l < layers; l++ {
			if l > 0 {
				total += batch * seq * hidden * dirs
			}
			total += dirs * 7 * seq * batch * hidden
		}
		flat := cpuAllocUninit(total)
		holder = rnnSavedHolder(flat)
		saved = carveLSTMSave(flat, layers, batch, seq, hidden, dirs)
	}
	giFull := cpuAllocUninit(batch * seq * ghSize)
	ghStep := cpuAllocUninit(batch * ghSize)
	defer cpuRelease(giFull)
	defer cpuRelease(ghStep)
	hA := cpuAlloc(batch * hidden)
	hB := cpuAllocUninit(batch * hidden)
	cA := cpuAlloc(batch * hidden)
	cB := cpuAllocUninit(batch * hidden)
	defer cpuRelease(hA)
	defer cpuRelease(hB)
	defer cpuRelease(cA)
	defer cpuRelease(cB)

	curIn := x.Data
	var ownedIn []float32
	for l := 0; l < layers; l++ {
		inFeat := m.InputSize
		if l > 0 {
			inFeat = hidden * dirs
		}
		var outBuf []float32
		switch {
		case l == layers-1:
			outBuf = outData
		case req:
			outBuf = saved.layers[l+1].input
		default:
			outBuf = cpuAllocUninit(batch * seq * hidden * dirs)
		}
		for d := 0; d < dirs; d++ {
			cell := m.cells[l][d]
			idx := l*dirs + d
			var sd *lstmDirSave
			if req {
				sd = &saved.layers[l].dirs[d]
			}
			rnnMatMulNTBiasRaw(giFull, curIn, cell.WeightIH.Data, rnnRawData(cell.BiasIH), batch*seq, ghSize, inFeat, cell.WeightIH)
			if h0 != nil {
				copy(hA, h0.Data[idx*batch*hidden:(idx+1)*batch*hidden])
			} else {
				clear(hA)
			}
			if c0 != nil {
				copy(cA, c0.Data[idx*batch*hidden:(idx+1)*batch*hidden])
			} else {
				clear(cA)
			}
			hCur, hNext := hA, hB
			cCur, cNext := cA, cB
			for k := 0; k < seq; k++ {
				t := k
				if d == 1 {
					t = seq - 1 - k
				}
				si := k * batch * hidden
				if sd != nil {
					copy(sd.hPrev[si:si+batch*hidden], hCur)
					copy(sd.cPrev[si:si+batch*hidden], cCur)
				}
				rnnMatMulNTBiasRaw(ghStep, hCur, cell.WeightHH.Data, rnnRawData(cell.BiasHH), batch, ghSize, hidden, cell.WeightHH)
				tLocal, siLocal, sdLocal, dLocal := t, si, sd, d
				parallelForWork(batch, hidden*16, func(bStart, bEnd int) {
					for b := bStart; b < bEnd; b++ {
						giBase := (b*seq + tLocal) * ghSize
						giRow := giFull[giBase : giBase+ghSize]
						ghRow := ghStep[b*ghSize : (b+1)*ghSize]
						avxAddAccum(ghRow, giRow)
						iRow := ghRow[0:hidden]
						fRow := ghRow[hidden : 2*hidden]
						gRow := ghRow[2*hidden : 3*hidden]
						oRow := ghRow[3*hidden : 4*hidden]
						rnnSigmoidInPlace(iRow)
						rnnSigmoidInPlace(fRow)
						rnnTanhInPlace(gRow)
						rnnSigmoidInPlace(oRow)
						cPrevRow := cCur[b*hidden : (b+1)*hidden]
						cOutRow := cNext[b*hidden : (b+1)*hidden]
						for j := 0; j < hidden; j++ {
							cOutRow[j] = fRow[j]*cPrevRow[j] + iRow[j]*gRow[j]
						}
						if sdLocal != nil {
							pos := siLocal + b*hidden
							copy(sdLocal.i[pos:pos+hidden], iRow)
							copy(sdLocal.f[pos:pos+hidden], fRow)
							copy(sdLocal.g[pos:pos+hidden], gRow)
							copy(sdLocal.o[pos:pos+hidden], oRow)
						}
						hNextRow := hNext[b*hidden : (b+1)*hidden]
						copy(hNextRow, cOutRow)
						rnnTanhInPlace(hNextRow)
						if sdLocal != nil {
							copy(sdLocal.th[siLocal+b*hidden:siLocal+(b+1)*hidden], hNextRow)
						}
						rnnMulBlock(hNextRow, oRow, hNextRow)
						outStart := (b*seq+tLocal)*hidden*dirs + dLocal*hidden
						copy(outBuf[outStart:outStart+hidden], hNextRow)
					}
				})
				hCur, hNext = hNext, hCur
				cCur, cNext = cNext, cCur
			}
			copy(hnData[idx*batch*hidden:(idx+1)*batch*hidden], hCur)
			copy(cnData[idx*batch*hidden:(idx+1)*batch*hidden], cCur)
		}
		if l < layers-1 && m.Dropout > 0 && m.Training {
			seed := m.nextDropoutSeed()
			rnnDropoutForwardInPlace(outBuf, m.Dropout, seed)
			if req {
				saved.layers[l].dropoutActive = true
				saved.layers[l].dropoutSeed = seed
			}
		}
		if ownedIn != nil {
			cpuRelease(ownedIn)
			ownedIn = nil
		}
		if l < layers-1 && !req {
			ownedIn = outBuf
		}
		curIn = outBuf
	}
	if holder == nil {
		out := resultWithSaved(outData, outShape, parents, nil, nil)
		hn = resultWithSaved(hnData, hnShape, parents, nil, nil)
		cn = resultWithSaved(cnData, cnShape, parents, nil, nil)
		return out, hn, cn
	}
	savedList := []*Tensor{holder}
	out := resultWithSaved(outData, outShape, parents, savedList, nil)
	hn = resultWithSaved(hnData, hnShape, parents, savedList, nil)
	cn = resultWithSaved(cnData, cnShape, parents, savedList, nil)
	holder.Close()
	if out.RequiresGrad {
		sync := &rnnGradSync{outs: []*Tensor{out, hn, cn}, delivered: make([]bool, 3), saved: make([][]float32, 3)}
		sync.run = func(grads [][]float32) {
			lstmBackwardCPU(m, x, h0, c0, saved, grads[0], grads[1], grads[2])
		}
		out.backward = func(g []float32) { sync.deliver(0, g) }
		hn.backward = func(g []float32) { sync.deliver(1, g) }
		cn.backward = func(g []float32) { sync.deliver(2, g) }
	}
	return out, hn, cn
}

func lstmBackwardCPU(model *LSTM, x, h0, c0 *Tensor, saved *lstmNetSave, outGrad, hnGrad, cnGrad []float32) {
	batch, seq := x.Shape[0], x.Shape[1]
	hidden := model.HiddenSize
	gates := 4
	ghSize := gates * hidden
	layers := model.NumLayers
	dirs := 1
	if model.Bidirectional {
		dirs = 2
	}
	dgiAll := cpuAllocUninit(batch * seq * ghSize)
	dghAll := cpuAllocUninit(seq * batch * ghSize)
	dh := cpuAllocUninit(batch * hidden)
	dc := cpuAllocUninit(batch * hidden)
	defer cpuRelease(dgiAll)
	defer cpuRelease(dghAll)
	defer cpuRelease(dh)
	defer cpuRelease(dc)
	var dh0All, dc0All []float32
	if h0 != nil && h0.RequiresGrad {
		dh0All = cpuAllocUninit(layers * dirs * batch * hidden)
	}
	if c0 != nil && c0.RequiresGrad {
		dc0All = cpuAllocUninit(layers * dirs * batch * hidden)
	}
	curOutGrad := outGrad
	ownsCur := false
	for l := layers - 1; l >= 0; l-- {
		inFeat := model.InputSize
		inData := x.Data
		if l > 0 {
			inFeat = hidden * dirs
			inData = saved.layers[l].input
		}
		dIn := cpuAllocUninit(batch * seq * inFeat)
		for d := 0; d < dirs; d++ {
			cell := model.cells[l][d]
			idx := l*dirs + d
			sd := &saved.layers[l].dirs[d]
			if hnGrad != nil {
				copy(dh, hnGrad[idx*batch*hidden:(idx+1)*batch*hidden])
			} else {
				clear(dh)
			}
			if cnGrad != nil {
				copy(dc, cnGrad[idx*batch*hidden:(idx+1)*batch*hidden])
			} else {
				clear(dc)
			}
			for k := seq - 1; k >= 0; k-- {
				t := k
				if d == 1 {
					t = seq - 1 - k
				}
				if curOutGrad != nil {
					for b := 0; b < batch; b++ {
						src := (b*seq+t)*hidden*dirs + d*hidden
						avxAddAccum(dh[b*hidden:(b+1)*hidden], curOutGrad[src:src+hidden])
					}
				}
				si := k * batch * hidden
				kLocal, tLocal, siLocal, sdLocal := k, t, si, sd
				parallelForWork(batch*hidden, 64, func(start, end int) {
					for u := start; u < end; u++ {
						b, j := u/hidden, u%hidden
						iv := sdLocal.i[siLocal+u]
						fv := sdLocal.f[siLocal+u]
						gv := sdLocal.g[siLocal+u]
						ov := sdLocal.o[siLocal+u]
						th := sdLocal.th[siLocal+u]
						cp := sdLocal.cPrev[siLocal+u]
						dhVal := dh[u]
						dC := dc[u] + dhVal*ov*(1-th*th)
						dI := dC * gv * iv * (1 - iv)
						dF := dC * cp * fv * (1 - fv)
						dG := dC * iv * (1 - gv*gv)
						dO := dhVal * th * ov * (1 - ov)
						dc[u] = dC * fv
						giBase := (b*seq + tLocal) * ghSize
						ghBase := (kLocal*batch + b) * ghSize
						dgiAll[giBase+j] = dI
						dgiAll[giBase+hidden+j] = dF
						dgiAll[giBase+2*hidden+j] = dG
						dgiAll[giBase+3*hidden+j] = dO
						dghAll[ghBase+j] = dI
						dghAll[ghBase+hidden+j] = dF
						dghAll[ghBase+2*hidden+j] = dG
						dghAll[ghBase+3*hidden+j] = dO
					}
				})
				dghStep := dghAll[k*batch*ghSize : (k+1)*batch*ghSize]
				rnnMatMulNNRaw(dh, dghStep, cell.WeightHH.Data, batch, hidden, ghSize, cell.WeightHH)
			}
			if dh0All != nil {
				copy(dh0All[idx*batch*hidden:(idx+1)*batch*hidden], dh)
			}
			if dc0All != nil {
				copy(dc0All[idx*batch*hidden:(idx+1)*batch*hidden], dc)
			}
			if d == 0 {
				rnnMatMulNNRaw(dIn, dgiAll, cell.WeightIH.Data, batch*seq, inFeat, ghSize, cell.WeightIH)
			} else {
				dxTmp := cpuAllocUninit(batch * seq * inFeat)
				rnnMatMulNNRaw(dxTmp, dgiAll, cell.WeightIH.Data, batch*seq, inFeat, ghSize, cell.WeightIH)
				avxAddAccum(dIn, dxTmp)
				cpuRelease(dxTmp)
			}
			if cell.WeightIH.RequiresGrad {
				dw := cpuAllocUninit(ghSize * inFeat)
				tensor.SGEMMOp(dw, dgiAll, inData, ghSize, inFeat, batch*seq, true, false)
				cell.WeightIH.addGradPooled(dw)
			}
			if cell.WeightHH.RequiresGrad {
				dw := cpuAllocUninit(ghSize * hidden)
				tensor.SGEMMOp(dw, dghAll, sd.hPrev, ghSize, hidden, seq*batch, true, false)
				cell.WeightHH.addGradPooled(dw)
			}
			if cell.BiasIH != nil && cell.BiasIH.RequiresGrad {
				db := cpuAllocUninit(ghSize)
				rnnSumRows(db, dgiAll, batch*seq, ghSize)
				cell.BiasIH.addGradPooled(db)
			}
			if cell.BiasHH != nil && cell.BiasHH.RequiresGrad {
				db := cpuAllocUninit(ghSize)
				rnnSumRows(db, dghAll, seq*batch, ghSize)
				cell.BiasHH.addGradPooled(db)
			}
		}
		if ownsCur && curOutGrad != nil {
			cpuRelease(curOutGrad)
			curOutGrad = nil
			ownsCur = false
		}
		if l == 0 {
			if x.RequiresGrad {
				x.addGradPooled(dIn)
			} else {
				cpuRelease(dIn)
			}
		} else {
			if saved.layers[l-1].dropoutActive {
				rnnDropoutBackwardInPlace(dIn, model.Dropout, saved.layers[l-1].dropoutSeed)
			}
			curOutGrad = dIn
			ownsCur = true
		}
	}
	if dh0All != nil {
		h0.addGradPooled(dh0All)
	}
	if dc0All != nil {
		c0.addGradPooled(dc0All)
	}
}
