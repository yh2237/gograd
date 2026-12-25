package autograd

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/yh2237/gograd/gpu"
	"github.com/yh2237/gograd/tensor"
)

// Unsqueeze inserts a size-1 axis at axis, which may equal the rank.
func Unsqueeze(a *Tensor, axis int) *Tensor {
	dispatchBackend("reshape", a.Device)
	if axis < 0 {
		axis += len(a.Shape) + 1
	}
	if axis < 0 || axis > len(a.Shape) {
		panic(fmt.Errorf("autograd: unsqueeze axis %d out of range for rank %d", axis, len(a.Shape)))
	}
	shape := make([]int, 0, len(a.Shape)+1)
	shape = append(shape, a.Shape[:axis]...)
	shape = append(shape, 1)
	shape = append(shape, a.Shape[axis:]...)
	return Reshape(a, shape...)
}

// Flatten collapses the axes from start through end, both inclusive. Negative
// indices count from the end, and start == end leaves the shape unchanged. A
// scalar becomes shape [1], matching PyTorch.
func Flatten(a *Tensor, start, end int) *Tensor {
	dispatchBackend("reshape", a.Device)
	rank := len(a.Shape)
	if rank == 0 {
		if start != 0 || (end != 0 && end != -1) {
			panic(fmt.Errorf("autograd: flatten range %d..%d out of range for rank 0", start, end))
		}
		return Reshape(a, 1)
	}
	if start < 0 {
		start += rank
	}
	if end < 0 {
		end += rank
	}
	if start < 0 || start >= rank || end < start || end >= rank {
		panic(fmt.Errorf("autograd: flatten range %d..%d out of range for rank %d", start, end, rank))
	}
	if start == end {
		return Reshape(a, a.Shape...)
	}
	size := 1
	for _, d := range a.Shape[start : end+1] {
		size *= d
	}
	shape := make([]int, 0, rank-(end-start))
	shape = append(shape, a.Shape[:start]...)
	shape = append(shape, size)
	shape = append(shape, a.Shape[end+1:]...)
	return Reshape(a, shape...)
}

func Squeeze(a *Tensor) *Tensor {
	dispatchBackend("reshape", a.Device)
	shape := make([]int, 0, len(a.Shape))
	for _, d := range a.Shape {
		if d != 1 {
			shape = append(shape, d)
		}
	}
	return Reshape(a, shape...)
}

func SqueezeAxis(a *Tensor, axis int) *Tensor {
	dispatchBackend("reshape", a.Device)
	rank := len(a.Shape)
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		panic("autograd: squeeze axis")
	}
	if a.Shape[axis] != 1 {
		return Reshape(a, a.Shape...)
	}
	shape := make([]int, 0, rank-1)
	shape = append(shape, a.Shape[:axis]...)
	shape = append(shape, a.Shape[axis+1:]...)
	return Reshape(a, shape...)
}

func SumAll(a *Tensor) *Tensor {
	dispatchBackend("sum", a.Device)
	if len(a.Shape) == 0 {
		return Sum(a)
	}
	axes := make([]int, len(a.Shape))
	for i := range axes {
		axes[i] = i
	}
	return Sum(a, axes...)
}

func MeanAll(a *Tensor) *Tensor {
	dispatchBackend("mean", a.Device)
	if len(a.Shape) == 0 {
		return Mean(a)
	}
	axes := make([]int, len(a.Shape))
	for i := range axes {
		axes[i] = i
	}
	return Mean(a, axes...)
}

func inferShape(s []int, total int) ([]int, error) {
	shape := append([]int(nil), s...)
	neg := -1
	for i, d := range shape {
		if d < 0 {
			if d != -1 || neg >= 0 {
				return nil, errors.New("autograd: invalid reshape shape")
			}
			neg = i
		}
	}
	if neg >= 0 {
		known := 1
		for i, d := range shape {
			if i == neg {
				continue
			}
			if d != 0 && known > math.MaxInt/d {
				return nil, errors.New("autograd: oversized shape")
			}
			known *= d
		}
		if known == 0 || total%known != 0 {
			return nil, errors.New("autograd: reshape size")
		}
		shape[neg] = total / known
	}
	if err := validateShape(shape); err != nil {
		return nil, err
	}
	return shape, nil
}

func Reshape(a *Tensor, s ...int) *Tensor {
	dispatchBackend("reshape", a.Device)
	shape, err := inferShape(s, a.Numel())
	if err != nil {
		panic(err)
	}
	if inferenceDevice(a.Device) {
		inferenceOperands(a)
		if len(shape) > 6 {
			panic(gpu.ErrInvalidArgument)
		}
		n, err := gpu.Elements(shape...)
		if err != nil {
			panic(err)
		}
		if n != a.Numel() {
			panic("autograd: reshape size")
		}
		st := strides(shape)
		for _, stride := range st {
			if _, err := gpu.Elements(stride); err != nil {
				panic(err)
			}
		}
		if !inferenceView(a).Compact() {
			a = a.Contiguous()
		}
		return makeView(a, shape, st, a.Offset)
	}
	if numel(shape) != a.Numel() {
		panic("autograd: reshape size")
	}
	a = a.Contiguous()
	return makeView(a, shape, strides(shape), 0)
}
func Permute(a *Tensor, axes ...int) *Tensor {
	dispatchBackend("permute", a.Device)
	n := len(a.Shape)
	if len(axes) != n {
		panic("autograd: permutation rank")
	}
	seen := make([]bool, n)
	norm := make([]int, n)
	s := make([]int, n)
	for i, x := range axes {
		if x < 0 {
			x += n
		}
		if x < 0 || x >= n || seen[x] {
			panic("autograd: invalid permutation")
		}
		seen[x] = true
		norm[i] = x
		s[i] = a.Shape[x]
	}
	if !inferenceDevice(a.Device) {
		a = a.Contiguous()
	}
	st := make([]int, n)
	for i, axis := range norm {
		st[i] = a.Strides[axis]
	}
	offset := 0
	if inferenceDevice(a.Device) {
		offset = a.Offset
	}
	return makeView(a, s, st, offset)
}
func Transpose(a *Tensor, i, j int) *Tensor {
	dispatchBackend("transpose", a.Device)
	// Negative axes count from the end, like the other shape operations.
	if i < 0 {
		i += len(a.Shape)
	}
	if j < 0 {
		j += len(a.Shape)
	}
	if i < 0 || i >= len(a.Shape) || j < 0 || j >= len(a.Shape) {
		panic("autograd: invalid permutation")
	}
	axes := make([]int, len(a.Shape))
	for k := range axes {
		axes[k] = k
	}
	axes[i], axes[j] = axes[j], axes[i]
	return Permute(a, axes...)
}
func Sum(a *Tensor, axes ...int) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceReduce(gpu.ReduceSum, "sum", a, axes...)
	}
	dispatchBackend("sum", a.Device)
	return reduce(a, false, axes...)
}
func Mean(a *Tensor, axes ...int) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceReduce(gpu.ReduceMean, "mean", a, axes...)
	}
	dispatchBackend("mean", a.Device)
	return reduce(a, true, axes...)
}
func reduce(a *Tensor, mean bool, axes ...int) *Tensor {
	useCUDA := dispatchBackend(map[bool]string{true: "mean", false: "sum"}[mean], a.Device)
	a = a.Contiguous()
	selected := make([]bool, len(a.Shape))
	for _, ax := range axes {
		if ax < 0 {
			ax += len(selected)
		}
		if ax < 0 || ax >= len(selected) || selected[ax] {
			panic("autograd: invalid axis")
		}
		selected[ax] = true
	}
	s := []int{}
	for i, d := range a.Shape {
		if !selected[i] {
			s = append(s, d)
		}
	}
	if useCUDA {
		return gpuReduce(a, s, selected, mean)
	}
	v := cpuAlloc(numel(s))
	// The divisor is the number of reduced elements per output element. An
	// empty reduction has no output element, so the divisor stays zero instead
	// of dividing by zero.
	divisor := 0
	if len(v) > 0 {
		divisor = len(a.Data) / len(v)
	}
	count := float32(divisor)
	outStrides := strides(s)
	mapAt := func(i int) int {
		j := 0
		shift := len(s) - 1
		for k := len(a.Shape) - 1; k >= 0; k-- {
			if !selected[k] {
				j += (i / a.Strides[k] % a.Shape[k]) * outStrides[shift]
				shift--
			}
		}
		return j
	}
	// The innermost input dim either survives or is reduced, so one output
	// index covers a whole run of input elements in both cases. Mapping per run
	// keeps the division out of the element loop.
	run := 1
	if len(a.Shape) > 0 {
		run = a.Shape[len(a.Shape)-1]
	}
	innerKept := len(selected) > 0 && !selected[len(selected)-1]
	blocks := len(a.Data) / max(run, 1)
	workers := min(runtime.GOMAXPROCS(0), len(a.Data)/65536)
	if len(v) > 65536 && len(a.Data) >= 65536 {
		w := workers
		if w < 2 && runtime.GOMAXPROCS(0) >= 2 {
			w = 2
		}
		reduceLargeOutput(a, v, selected, run, innerKept, w)
	} else if workers >= 2 {
		partials := make([][]float32, workers)
		var wg sync.WaitGroup
		for w := 0; w < workers; w++ {
			partials[w] = cpuAlloc(len(v))
			wg.Add(1)
			go func(w, start, end int) {
				defer wg.Done()
				p := partials[w]
				for b := start; b < end; b++ {
					base, j := b*run, mapAt(b*run)
					if innerKept {
						avxAddAccum(p[j:j+run], a.Data[base:base+run])
						continue
					}
					var sum float32
					k := 0
					if useCPUAVX2 && run >= 8 {
						sum = sumAVX(&a.Data[base], run)
						k = run &^ 7
					}
					for ; k < run; k++ {
						sum += a.Data[base+k]
					}
					p[j] += sum
				}
			}(w, blocks*w/workers, blocks*(w+1)/workers)
		}
		wg.Wait()
		for _, p := range partials {
			avxAddAccum(v, p)
			cpuRelease(p)
		}
	} else {
		for b := 0; b < blocks; b++ {
			base, j := b*run, mapAt(b*run)
			if innerKept {
				avxAddAccum(v[j:j+run], a.Data[base:base+run])
				continue
			}
			var sum float32
			k := 0
			if useCPUAVX2 && run >= 8 {
				sum = sumAVX(&a.Data[base], run)
				k = run &^ 7
			}
			for ; k < run; k++ {
				sum += a.Data[base+k]
			}
			v[j] += sum
		}
	}
	if mean {
		for i := range v {
			v[i] /= count
		}
	}
	return result(v, s, []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		invCount := float32(1)
		if mean {
			invCount = 1 / count
		}
		parallelForWork(blocks, run, func(start, end int) {
			for b := start; b < end; b++ {
				base, j := b*run, mapAt(b*run)
				if innerKept {
					if mean {
						k := 0
						if useCPUAVX2 && run >= 8 {
							axpyAVX(&grad[base], &g[j], run, invCount)
							k = run &^ 7
						}
						for ; k < run; k++ {
							grad[base+k] += g[j+k] * invCount
						}
					} else {
						avxAddAccum(grad[base:base+run], g[j:j+run])
					}
					continue
				}
				fill := g[j]
				if mean {
					fill *= invCount
				}
				k := 0
				if useCPUAVX2 && run >= 8 {
					addFillAVX(&grad[base], run, fill)
					k = run &^ 7
				}
				for ; k < run; k++ {
					grad[base+k] += fill
				}
			}
		})
	})
}

type reduceRedAxis struct {
	size, stride int
}

func sumBlockCPU(data []float32, off, n int) float32 {
	var sum float32
	k := 0
	if useCPUAVX2 && n >= 8 {
		sum = sumAVX(&data[off], n)
		k = n &^ 7
	}
	for ; k < n; k++ {
		sum += data[off+k]
	}
	return sum
}

// reduceLargeOutput parallelizes over disjoint output groups so no partial
// buffers or locks are needed.
func reduceLargeOutput(a *Tensor, v []float32, selected []bool, run int, innerKept bool, workers int) {
	if run <= 0 || len(v) == 0 {
		return
	}
	groupSize := 1
	if innerKept {
		groupSize = run
	}
	groups := len(v) / groupSize
	if groups <= 0 {
		return
	}
	rank := len(a.Shape)
	inStrides := strides(a.Shape)
	red := make([]reduceRedAxis, 0, rank)
	keptDims := make([]int, 0, rank)
	keptStrides := make([]int, 0, rank)
	for ax := 0; ax < rank-1; ax++ {
		d := a.Shape[ax]
		if selected[ax] {
			if d == 0 {
				return
			}
			red = append(red, reduceRedAxis{size: d, stride: inStrides[ax]})
		} else {
			keptDims = append(keptDims, d)
			keptStrides = append(keptStrides, inStrides[ax])
		}
	}
	data := a.Data
	processRange := func(start, end int, redCoords []int) {
		for g := start; g < end; g++ {
			rem := g
			base := 0
			for i := len(keptDims) - 1; i >= 0; i-- {
				d := keptDims[i]
				coord := rem % d
				rem /= d
				base += coord * keptStrides[i]
			}
			outGroup := v[g*groupSize : (g+1)*groupSize]
			if len(red) == 0 {
				if innerKept {
					avxAddAccum(outGroup, data[base:base+run])
				} else {
					outGroup[0] += sumBlockCPU(data, base, run)
				}
				continue
			}
			clear(redCoords)
			off := base
			for {
				if innerKept {
					avxAddAccum(outGroup, data[off:off+run])
				} else {
					outGroup[0] += sumBlockCPU(data, off, run)
				}
				i := len(red) - 1
				for i >= 0 {
					redCoords[i]++
					off += red[i].stride
					if redCoords[i] < red[i].size {
						break
					}
					off -= redCoords[i] * red[i].stride
					redCoords[i] = 0
					i--
				}
				if i < 0 {
					break
				}
			}
		}
	}
	if workers >= 2 && groups > 1 {
		workers = min(workers, groups)
		var wg sync.WaitGroup
		for w := 1; w < workers; w++ {
			start, end := groups*w/workers, groups*(w+1)/workers
			wg.Add(1)
			go func(start, end int) {
				defer wg.Done()
				processRange(start, end, make([]int, len(red)))
			}(start, end)
		}
		processRange(0, groups/workers, make([]int, len(red)))
		wg.Wait()
		return
	}
	processRange(0, groups, make([]int, len(red)))
}

// Stack joins the inputs along a new axis inserted at axis. Every input must
// have the same shape. It composes Unsqueeze and Concat, which own the device
// dispatch.
func Stack(axis int, inputs ...*Tensor) *Tensor {
	if len(inputs) == 0 {
		panic("autograd: empty stack")
	}
	rank := len(inputs[0].Shape)
	if axis < 0 {
		axis += rank + 1
	}
	if axis < 0 || axis > rank {
		panic("autograd: invalid stack axis")
	}
	expanded := make([]*Tensor, len(inputs))
	for i, t := range inputs {
		expanded[i] = Unsqueeze(t, axis)
	}
	return Concat(axis, expanded...)
}

func Concat(axis int, inputs ...*Tensor) *Tensor {
	if len(inputs) == 0 {
		panic("autograd: empty concat")
	}
	if inferenceDevice(inputs[0].Device) {
		return inferenceConcat(axis, inputs...)
	}
	if axis < 0 {
		axis += len(inputs[0].Shape)
	}
	if axis < 0 || axis >= len(inputs[0].Shape) {
		panic("autograd: invalid concat axis")
	}
	// Variadic arguments may alias a caller-owned slice. Keep our compact
	// handles and backward dependencies independent of later caller edits.
	inputs = append([]*Tensor(nil), inputs...)
	same(inputs[0], inputs[1:]...)
	s := append([]int(nil), inputs[0].Shape...)
	s[axis] = 0
	for _, x := range inputs {
		same(inputs[0], x)
		if len(x.Shape) != len(s) {
			panic("autograd: concat shape")
		}
		for i, d := range x.Shape {
			if i != axis && d != s[i] {
				panic("autograd: concat shape")
			}
		}
		s[axis] += x.Shape[axis]
	}
	for i, x := range inputs {
		inputs[i] = x.Contiguous()
	}
	if dispatchBackend("concat", inputs[0].Device) {
		out := inputs[0]
		for _, p := range inputs[1:] {
			if out == p {
				// concat_b writes each occurrence from different threads. A
				// zero-copy identity gives duplicates distinct adjoint buffers,
				// then accumulates them into the shared parent in graph order.
				if _, recording := graphRecording([]*Tensor{p}); recording {
					p = makeView(p, p.Shape, p.Strides, p.Offset)
				}
			}
			out = gpuConcat(axis, out, p)
		}
		return out
	}
	v := cpuAllocUninit(numel(s))
	outer := numel(s[:axis])
	inner := numel(s[axis+1:])
	width := s[axis] * inner
	sizes, offsets := make([]int, len(inputs)), make([]int, len(inputs))
	offset := 0
	for i, x := range inputs {
		sizes[i], offsets[i] = x.Shape[axis]*inner, offset
		offset += sizes[i]
	}
	for o := 0; o < outer; o++ {
		for i, x := range inputs {
			size := sizes[i]
			copy(v[o*width+offsets[i]:], x.Data[o*size:(o+1)*size])
		}
	}
	return result(v, s, inputs, func(g []float32) {
		for i, x := range inputs {
			if !x.RequiresGrad {
				continue
			}
			dx := cpuAllocUninit(outer * sizes[i])
			for o := 0; o < outer; o++ {
				size := sizes[i]
				copy(dx[o*size:(o+1)*size], g[o*width+offsets[i]:])
			}
			x.addGradPooled(dx)
		}
	})
}
func Slice(a *Tensor, axis, start, end int) *Tensor {
	dispatchBackend("slice", a.Device)
	if axis < 0 {
		axis += len(a.Shape)
	}
	if axis < 0 || axis >= len(a.Shape) || start < 0 || end < start || end > a.Shape[axis] {
		panic("autograd: slice bounds")
	}
	s := append([]int(nil), a.Shape...)
	s[axis] = end - start
	if inferenceDevice(a.Device) {
		inferenceOperands(a)
		offset := a.Offset + start*a.Strides[axis]
		if numel(s) == 0 {
			offset = a.Offset
		}
		return makeView(a, s, a.Strides, offset)
	}
	a = a.Contiguous()
	return makeView(a, s, a.Strides, start*a.Strides[axis])
}
func parallelBatches(count int, fn func(int)) {
	workers := min(runtime.GOMAXPROCS(0), count)
	if workers < 2 {
		for z := 0; z < count; z++ {
			fn(z)
		}
		return
	}
	var wg sync.WaitGroup
	for w := 1; w < workers; w++ {
		start, end := count*w/workers, count*(w+1)/workers
		wg.Add(1)
		go func() {
			defer wg.Done()
			for z := start; z < end; z++ {
				fn(z)
			}
		}()
	}
	for z := 0; z < count/workers; z++ {
		fn(z)
	}
	wg.Wait()
}
func MatMul(a, b *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceMatMul(a, b)
	}
	useCUDA := dispatchBackend("matmul", a.Device)
	same(a, b)
	if len(a.Shape) < 1 || len(b.Shape) < 1 {
		panic("autograd: matmul rank")
	}
	if len(a.Shape) == 1 && len(b.Shape) == 1 {
		if a.Shape[0] != b.Shape[0] {
			panic("autograd: matmul inner dimension")
		}
		return Sum(Mul(a, b), 0)
	}
	if len(a.Shape) == 1 {
		y := MatMul(Unsqueeze(a, 0), b)
		return SqueezeAxis(y, len(y.Shape)-2)
	}
	if len(b.Shape) == 1 {
		y := MatMul(a, Unsqueeze(b, 1))
		return SqueezeAxis(y, len(y.Shape)-1)
	}
	a = a.Contiguous()
	m, k := a.Shape[len(a.Shape)-2], a.Shape[len(a.Shape)-1]
	if b.Shape[len(b.Shape)-2] != k {
		panic("autograd: matmul inner dimension")
	}
	n := b.Shape[len(b.Shape)-1]
	batch := bshape(a.Shape[:len(a.Shape)-2], b.Shape[:len(b.Shape)-2])
	s := append(append([]int(nil), batch...), m, n)
	count := numel(batch)
	aBatch, bBatch := a.Shape[:len(a.Shape)-2], b.Shape[:len(b.Shape)-2]
	aMatrices, bMatrices := numel(aBatch), numel(bBatch)
	flatLinear := count > 1 && aMatrices == count && bMatrices == 1
	transposedB := b.Offset == 0 && lastTwoTranspose(b.Shape, b.Strides, b.Offset) &&
		((!useCUDA && len(b.Data) == b.Numel()) || (useCUDA && b.buf != nil && b.buf.Size() == b.Numel()*4))
	if !transposedB {
		b = b.Contiguous()
	}
	if useCUDA {
		return gpuMatMul(a, b, s, m, n, k, batch, transposedB)
	}
	// Divide the CPU budget between independent batches and each GEMM. In
	// particular, an ordinary rank-two product must not be capped at one core.
	gemmWorkers := max(1, runtime.GOMAXPROCS(0)/max(1, count))
	v := cpuAllocUninit(numel(s))
	var indices *[2]broadcastIndex
	if flatLinear || count == 1 {
		if !b.intermediate && count*m > 4 {
			if packed, ok := b.storage.tryPackedB(b.Data, n, k, transposedB); ok {
				tensor.SGEMMPackedWorkers(false, count*m, n, k, a.Data, packed, v, false, runtime.GOMAXPROCS(0))
			} else {
				tensor.SGEMMOp(v, a.Data, b.Data, count*m, n, k, false, transposedB)
			}
		} else {
			tensor.SGEMMOp(v, a.Data, b.Data, count*m, n, k, false, transposedB)
		}
	} else {
		if aMatrices != count || bMatrices != count {
			indices = &[2]broadcastIndex{makeBroadcastIndex(batch, aBatch), makeBroadcastIndex(batch, bBatch)}
		}
		parallelBatches(count, func(z int) {
			ai, bi := z*m*k, z*k*n
			if indices != nil {
				ai = indices[0].at(z) * m * k
				bi = indices[1].at(z) * k * n
			}
			tensor.SGEMMOpWorkers(v[z*m*n:(z+1)*m*n], a.Data[ai:ai+m*k], b.Data[bi:bi+k*n], m, n, k, false, transposedB, gemmWorkers)
		})
	}
	return result(v, s, []*Tensor{a, b}, func(g []float32) {
		if flatLinear || count == 1 {
			if a.RequiresGrad {
				da := cpuAllocUninit(len(a.Data))
				tensor.SGEMMOp(da, g, b.Data, count*m, k, n, false, !transposedB)
				a.addGradPooled(da)
			}
			if b.RequiresGrad {
				db := cpuAllocUninit(len(b.Data))
				tensor.SGEMMOp(db, a.Data, g, k, n, count*m, true, false)
				b.addGradPooled(db)
			}
			return
		}
		if count > 1 && indices == nil {
			var da, db []float32
			if a.RequiresGrad {
				da = cpuAllocUninit(len(a.Data))
			}
			if b.RequiresGrad {
				db = cpuAllocUninit(len(b.Data))
			}
			parallelBatches(count, func(z int) {
				ai := z * m * k
				bi := z * k * n
				gg := g[z*m*n : (z+1)*m*n]
				if a.RequiresGrad {
					tensor.SGEMMOpWorkers(da[ai:ai+m*k], gg, b.Data[bi:bi+k*n], m, k, n, false, !transposedB, gemmWorkers)
				}
				if b.RequiresGrad {
					tensor.SGEMMOpWorkers(db[bi:bi+k*n], a.Data[ai:ai+m*k], gg, k, n, m, true, false, gemmWorkers)
				}
			})
			if da != nil {
				a.addGradPooled(da)
			}
			if db != nil {
				b.addGradPooled(db)
			}
			return
		}
		var da, db []float32
		if a.RequiresGrad {
			da = cpuAlloc(len(a.Data))
		}
		if b.RequiresGrad {
			db = cpuAlloc(len(b.Data))
		}
		var tmpA, tmpB []float32
		if a.RequiresGrad {
			tmpA = cpuAllocUninit(m * k)
			defer cpuRelease(tmpA)
		}
		if b.RequiresGrad {
			tmpB = cpuAllocUninit(k * n)
			defer cpuRelease(tmpB)
		}
		for z := 0; z < count; z++ {
			ai := indices[0].at(z) * m * k
			bi := indices[1].at(z) * k * n
			gg := g[z*m*n : (z+1)*m*n]
			if a.RequiresGrad {
				tensor.SGEMMOp(tmpA, gg, b.Data[bi:bi+k*n], m, k, n, false, !transposedB)
				avxAddAccum(da[ai:ai+m*k], tmpA)
			}
			if b.RequiresGrad {
				tensor.SGEMMOp(tmpB, a.Data[ai:ai+m*k], gg, k, n, m, true, false)
				avxAddAccum(db[bi:bi+k*n], tmpB)
			}
		}
		if da != nil {
			a.addGradPooled(da)
		}
		if db != nil {
			b.addGradPooled(db)
		}
	})
}

func matMulTransB(a, w *Tensor) *Tensor {
	if inferenceDevice(a.Device) {
		wt := Transpose(w, 0, 1)
		defer func() {
			if r := recover(); r != nil {
				wt.Close()
				panic(r)
			}
		}()
		out := MatMul(a, wt)
		wt.releaseRequested.Store(true)
		return out
	}
	useCUDA := dispatchBackend("matmul", a.Device)
	same(a, w)
	a, w = a.Contiguous(), w.Contiguous()
	if len(a.Shape) < 2 || len(w.Shape) != 2 {
		panic("autograd: matmul rank")
	}
	k := a.Shape[len(a.Shape)-1]
	if w.Shape[1] != k {
		panic("autograd: matmul inner dimension")
	}
	n := w.Shape[0]
	s := append(append([]int(nil), a.Shape[:len(a.Shape)-1]...), n)
	rows := numel(a.Shape[:len(a.Shape)-1])
	if useCUDA {
		return gpuMatMulTransB(a, w, s, rows, n, k)
	}
	v := cpuAllocUninit(rows * n)
	if !w.intermediate && rows > 4 {
		if packed, ok := w.storage.tryPackedB(w.Data, n, k, true); ok {
			tensor.SGEMMPackedWorkers(false, rows, n, k, a.Data, packed, v, false, runtime.GOMAXPROCS(0))
		} else {
			tensor.SGEMMOp(v, a.Data, w.Data, rows, n, k, false, true)
		}
	} else {
		tensor.SGEMMOp(v, a.Data, w.Data, rows, n, k, false, true)
	}
	return result(v, s, []*Tensor{a, w}, func(g []float32) {
		if a.RequiresGrad {
			da := cpuAllocUninit(rows * k)
			tensor.SGEMMOp(da, g, w.Data, rows, k, n, false, false)
			a.addGradPooled(da)
		}
		if w.RequiresGrad {
			dw := cpuAllocUninit(n * k)
			tensor.SGEMMOp(dw, g, a.Data, n, k, rows, true, false)
			w.addGradPooled(dw)
		}
	})
}

func matMulTransBBias(a, w, b *Tensor) *Tensor {
	if b == nil {
		return matMulTransB(a, w)
	}
	if a.Device != tensor.CPU {
		return Add(matMulTransB(a, w), b)
	}
	dispatchBackend("matmul", a.Device)
	same(a, w, b)
	a, w, b = a.Contiguous(), w.Contiguous(), b.Contiguous()
	if len(a.Shape) < 2 || len(w.Shape) != 2 {
		panic("autograd: matmul rank")
	}
	k := a.Shape[len(a.Shape)-1]
	if w.Shape[1] != k {
		panic("autograd: matmul inner dimension")
	}
	n := w.Shape[0]
	if len(b.Shape) != 1 || b.Numel() != n {
		return Add(matMulTransB(a, w), b)
	}
	s := append(append([]int(nil), a.Shape[:len(a.Shape)-1]...), n)
	rows := numel(a.Shape[:len(a.Shape)-1])
	v := cpuAllocUninit(rows * n)
	if !w.intermediate && rows > 4 {
		if packed, ok := w.storage.tryPackedB(w.Data, n, k, true); ok {
			tensor.SGEMMPackedWorkers(false, rows, n, k, a.Data, packed, v, false, runtime.GOMAXPROCS(0))
		} else {
			tensor.SGEMMOp(v, a.Data, w.Data, rows, n, k, false, true)
		}
	} else {
		tensor.SGEMMOp(v, a.Data, w.Data, rows, n, k, false, true)
	}
	if rows > 0 && n > 0 {
		bd := b.Data
		parallelForWork(rows, n, func(startRow, endRow int) {
			for row := startRow; row < endRow; row++ {
				base := row * n
				avxAddAccum(v[base:base+n], bd)
			}
		})
	}
	return result(v, s, []*Tensor{a, w, b}, func(g []float32) {
		if a.RequiresGrad {
			da := cpuAllocUninit(rows * k)
			tensor.SGEMMOp(da, g, w.Data, rows, k, n, false, false)
			a.addGradPooled(da)
		}
		if w.RequiresGrad {
			dw := cpuAllocUninit(n * k)
			tensor.SGEMMOp(dw, g, a.Data, n, k, rows, true, false)
			w.addGradPooled(dw)
		}
		if db := b.ensureGradCPU(); db != nil && rows > 0 && n > 0 {
			var mu sync.Mutex
			parallelForWork(rows, n, func(startRow, endRow int) {
				localB := cpuAlloc(n)
				defer cpuRelease(localB)
				for row := startRow; row < endRow; row++ {
					base := row * n
					avxAddAccum(localB, g[base:base+n])
				}
				mu.Lock()
				avxAddAccum(db, localB)
				mu.Unlock()
			})
		}
	})
}
func Embedding(weight *Tensor, ids []int, shape []int) *Tensor {
	if inferenceDevice(weight.Device) {
		return inferenceEmbedding(weight, ids, shape, -1)
	}
	dispatchBackend("embedding", weight.Device)
	return EmbeddingWithPadding(weight, ids, shape, -1)
}

// EmbeddingWithPadding gathers rows and leaves the padding row's gradient zero.
func EmbeddingWithPadding(weight *Tensor, ids []int, shape []int, paddingIdx int) *Tensor {
	if inferenceDevice(weight.Device) {
		return inferenceEmbedding(weight, ids, shape, paddingIdx)
	}
	useCUDA := dispatchBackend("embedding_padding", weight.Device)
	weight = weight.Contiguous()
	if len(weight.Shape) != 2 || numel(shape) != len(ids) {
		panic("autograd: embedding shape")
	}
	if paddingIdx < -1 || paddingIdx >= weight.Shape[0] {
		panic("autograd: padding index")
	}
	// Host metadata belongs to the caller, not the saved backward state.
	ids = append([]int(nil), ids...)
	shape = append([]int(nil), shape...)
	dim := weight.Shape[1]
	s := append(append([]int(nil), shape...), dim)
	if useCUDA {
		for _, id := range ids {
			if id < 0 || id >= weight.Shape[0] {
				panic("autograd: embedding index")
			}
		}
		return gpuEmbedding(weight, ids, shape, paddingIdx)
	}
	for _, id := range ids {
		if id < 0 || id >= weight.Shape[0] {
			panic("autograd: embedding index")
		}
	}
	v := cpuAllocUninit(len(ids) * dim)
	for i, id := range ids {
		copy(v[i*dim:], weight.Data[id*dim:(id+1)*dim])
	}
	return result(v, s, []*Tensor{weight}, func(g []float32) {
		dw := weight.ensureGradCPU()
		if dw == nil {
			return
		}
		for i, id := range ids {
			if id == paddingIdx {
				continue
			}
			avxAddAccum(dw[id*dim:(id+1)*dim], g[i*dim:(i+1)*dim])
		}
	})
}
