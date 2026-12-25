package autograd

import (
	"math"
	"sync"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/gpu"
	"github.com/yh2237/gograd/tensor"
)

const (
	maxRopePositions    = 16384
	maxRopeTableElems   = 1 << 20
	maxRopeCacheEntries = 64
)

type ropeTableKey struct {
	thetaBits uint64
	half      int
}

type ropeTableEntry struct {
	invFreq []float64
	co, si  []float32
	cap     int
}

var (
	ropeTableMu    sync.RWMutex
	ropeTableCache = make(map[ropeTableKey]*ropeTableEntry)
)

func ropeInvFreq(theta float64, half int) []float64 {
	invFreq := make([]float64, half)
	dim := 2 * half
	for d := 0; d < half; d++ {
		invFreq[d] = 1.0 / math.Pow(theta, float64(2*d)/float64(dim))
	}
	return invFreq
}

func fillRopePositions(co, si []float32, invFreq []float64, half, startPos, endPos, dstRow int) {
	for pos := startPos; pos < endPos; pos++ {
		p := float64(pos)
		row := dstRow * half
		for d, inv := range invFreq {
			s, c := math.Sincos(p * inv)
			co[row+d] = float32(c)
			si[row+d] = float32(s)
		}
		dstRow++
	}
}

// getRopeTable returns cos/sin tables indexed at (pos+posBase)*half+d for
// pos in [0, seq). Cached base tables cover all offsets; spans beyond the cache
// cap use pooled window tables and must be released by the caller.
func getRopeTable(theta float64, seq, offset, half int) (co, si []float32, posBase int, cached bool) {
	n := seq * half
	if n <= 0 || half <= 0 {
		return nil, nil, 0, true
	}
	need := offset + seq
	limitPos := maxRopePositions
	if h := maxRopeTableElems / half; h < limitPos {
		limitPos = h
	}
	key := ropeTableKey{thetaBits: math.Float64bits(theta), half: half}
	if offset >= 0 && need <= limitPos {
		minPos := need * half
		ropeTableMu.RLock()
		entry := ropeTableCache[key]
		if entry != nil && entry.cap >= need {
			co, si = entry.co[:minPos], entry.si[:minPos]
			ropeTableMu.RUnlock()
			return co, si, offset, true
		}
		ropeTableMu.RUnlock()

		ropeTableMu.Lock()
		entry = ropeTableCache[key]
		if entry == nil {
			if len(ropeTableCache) >= maxRopeCacheEntries {
				clear(ropeTableCache)
			}
			entry = &ropeTableEntry{invFreq: ropeInvFreq(theta, half)}
			ropeTableCache[key] = entry
		}
		if entry.cap < need {
			oldCap := entry.cap
			newCap := need
			if oldCap > 0 && oldCap <= limitPos/2 {
				if dbl := oldCap * 2; dbl > newCap {
					newCap = dbl
				}
			}
			if newCap > limitPos {
				newCap = limitPos
			}
			newLen := newCap * half
			newCo := make([]float32, newLen)
			newSi := make([]float32, newLen)
			if oldCap > 0 {
				copy(newCo, entry.co)
				copy(newSi, entry.si)
			}
			fillRopePositions(newCo, newSi, entry.invFreq, half, oldCap, newCap, oldCap)
			entry.co, entry.si, entry.cap = newCo, newSi, newCap
		}
		co, si = entry.co[:minPos], entry.si[:minPos]
		ropeTableMu.Unlock()
		return co, si, offset, true
	}
	ropeTableMu.RLock()
	entry := ropeTableCache[key]
	var invFreq []float64
	if entry != nil {
		invFreq = entry.invFreq
	}
	ropeTableMu.RUnlock()
	if invFreq == nil {
		invFreq = ropeInvFreq(theta, half)
	}
	co, si = cpuAllocUninit(n), cpuAllocUninit(n)
	fillRopePositions(co, si, invFreq, half, offset, offset+seq, 0)
	return co, si, 0, false
}

func RotaryHalf(x *Tensor, theta float64) *Tensor {
	if !inferenceDevice(x.Device) {
		dispatchBackend("rotary_half", x.Device)
	}
	return RotaryHalfWithOffset(x, theta, 0)
}

// RotaryHalfWithOffset applies half-rotation RoPE to [batch,heads,sequence,headDim].
func RotaryHalfWithOffset(x *Tensor, theta float64, offset int) *Tensor {
	if inferenceDevice(x.Device) {
		backend, context := inferenceOperands(x)
		if len(x.Shape) != 4 || x.Shape[3]%2 != 0 || x.Shape[3] == 0 || theta <= 0 || offset < 0 {
			panic("autograd: invalid RotaryHalf input")
		}
		if rope, ok := backend.(gpu.RoPEBackend); ok {
			bh, seq, half := x.Shape[0]*x.Shape[1], x.Shape[2], x.Shape[3]/2
			xb, releaseX := inferenceBuffer(backend, inferenceView(x))
			defer releaseX()
			out, err := backend.Alloc(x.Numel())
			if err != nil {
				panic(err)
			}
			defer func() {
				if r := recover(); r != nil {
					out.Close()
					panic(r)
				}
			}()
			if err := rope.RotaryHalf(out, xb, bh, seq, half, offset, float32(theta)); err != nil {
				panic(err)
			}
			return inferenceResult(out, x.Shape, context, x)
		}
	} else {
		dispatchBackend("rotary_half_offset", x.Device)
	}
	if len(x.Shape) != 4 || x.Shape[3]%2 != 0 || x.Shape[3] == 0 || theta <= 0 || offset < 0 {
		panic("autograd: invalid RotaryHalf input")
	}
	seq, half := x.Shape[2], x.Shape[3]/2
	if x.Device == tensor.CPU {
		return cpuRotaryHalf(x.Contiguous(), theta, offset)
	}
	if x.Device == tensor.CUDA {
		return gpuRotaryHalf(x.Contiguous(), theta, offset)
	}
	co, si := make([]float32, seq*half), make([]float32, seq*half)
	for pos := 0; pos < seq; pos++ {
		for d := 0; d < half; d++ {
			angle := float64(pos+offset) / math.Pow(theta, float64(2*d)/float64(2*half))
			co[pos*half+d] = float32(math.Cos(angle))
			si[pos*half+d] = float32(math.Sin(angle))
		}
	}
	var owned []*Tensor
	keep := func(t *Tensor) *Tensor { owned = append(owned, t); return t }
	defer func() {
		if r := recover(); r != nil {
			for i := len(owned) - 1; i >= 0; i-- {
				owned[i].Close()
			}
			panic(r)
		}
	}()
	c, err := New(co, []int{1, 1, seq, half}, x.Device, false)
	if err != nil {
		panic(err)
	}
	keep(c)
	s, err := New(si, []int{1, 1, seq, half}, x.Device, false)
	if err != nil {
		panic(err)
	}
	keep(s)
	c.ephemeral, s.ephemeral = true, true
	c.execution, s.execution = x.execution, x.execution
	first := keep(Slice(x, 3, 0, half))
	second := keep(Slice(x, 3, half, 2*half))
	left := keep(Sub(keep(Mul(first, c)), keep(Mul(second, s))))
	right := keep(Add(keep(Mul(second, c)), keep(Mul(first, s))))
	return Concat(3, left, right)
}

func cpuRotaryHalf(x *Tensor, theta float64, offset int) *Tensor {
	bh := x.Shape[0] * x.Shape[1]
	seq, half := x.Shape[2], x.Shape[3]/2
	dim := 2 * half
	co, si, posBase, cached := getRopeTable(theta, seq, offset, half)
	out := cpuAllocUninit(x.Numel())
	xd := x.Data
	parallelForWork(bh*seq, dim, func(startRow, endRow int) {
		for row := startRow; row < endRow; row++ {
			pos := row % seq
			base := row * dim
			trig := (pos + posBase) * half
			coRow := co[trig : trig+half]
			siRow := si[trig : trig+half]
			in0 := xd[base : base+half]
			in1 := xd[base+half : base+2*half]
			out0 := out[base : base+half]
			out1 := out[base+half : base+2*half]
			d := 0
			for ; d+4 <= half; d += 4 {
				c0, s0 := coRow[d], siRow[d]
				c1, s1 := coRow[d+1], siRow[d+1]
				c2, s2 := coRow[d+2], siRow[d+2]
				c3, s3 := coRow[d+3], siRow[d+3]
				a0, b0 := in0[d], in1[d]
				a1, b1 := in0[d+1], in1[d+1]
				a2, b2 := in0[d+2], in1[d+2]
				a3, b3 := in0[d+3], in1[d+3]
				out0[d] = a0*c0 - b0*s0
				out1[d] = b0*c0 + a0*s0
				out0[d+1] = a1*c1 - b1*s1
				out1[d+1] = b1*c1 + a1*s1
				out0[d+2] = a2*c2 - b2*s2
				out1[d+2] = b2*c2 + a2*s2
				out0[d+3] = a3*c3 - b3*s3
				out1[d+3] = b3*c3 + a3*s3
			}
			for ; d < half; d++ {
				c, s := coRow[d], siRow[d]
				x0, x1 := in0[d], in1[d]
				out0[d] = x0*c - x1*s
				out1[d] = x1*c + x0*s
			}
		}
	})
	r := result(out, append([]int(nil), x.Shape...), []*Tensor{x}, func(g []float32) {
		dx := x.ensureGradCPU()
		if dx == nil {
			return
		}
		parallelForWork(bh*seq, dim, func(startRow, endRow int) {
			for row := startRow; row < endRow; row++ {
				pos := row % seq
				base := row * dim
				trig := (pos + posBase) * half
				coRow := co[trig : trig+half]
				siRow := si[trig : trig+half]
				dx0 := dx[base : base+half]
				dx1 := dx[base+half : base+2*half]
				g0 := g[base : base+half]
				g1 := g[base+half : base+2*half]
				d := 0
				for ; d+4 <= half; d += 4 {
					c0, s0 := coRow[d], siRow[d]
					c1, s1 := coRow[d+1], siRow[d+1]
					c2, s2 := coRow[d+2], siRow[d+2]
					c3, s3 := coRow[d+3], siRow[d+3]
					dx0[d] += g0[d]*c0 + g1[d]*s0
					dx1[d] += g1[d]*c0 - g0[d]*s0
					dx0[d+1] += g0[d+1]*c1 + g1[d+1]*s1
					dx1[d+1] += g1[d+1]*c1 - g0[d+1]*s1
					dx0[d+2] += g0[d+2]*c2 + g1[d+2]*s2
					dx1[d+2] += g1[d+2]*c2 - g0[d+2]*s2
					dx0[d+3] += g0[d+3]*c3 + g1[d+3]*s3
					dx1[d+3] += g1[d+3]*c3 - g0[d+3]*s3
				}
				for ; d < half; d++ {
					c, s := coRow[d], siRow[d]
					g0v, g1v := g0[d], g1[d]
					dx0[d] += g0v*c + g1v*s
					dx1[d] += g1v*c - g0v*s
				}
			}
		})
	})
	if !cached {
		if r.RequiresGrad {
			r.auxCPU = [][]float32{co, si}
		} else {
			cpuRelease(co)
			cpuRelease(si)
		}
	}
	return r
}

func gpuRotaryHalf(x *Tensor, theta float64, offset int) *Tensor {
	bh := x.Shape[0] * x.Shape[1]
	seq, half := x.Shape[2], x.Shape[3]/2
	totalPairs := bh * seq * half
	out := mustAlloc(x.Numel())
	xp, yp := ptr(x.buf), ptr(out)
	tp32, s32, h32, o32 := int32(totalPairs), int32(seq), int32(half), int32(offset)
	logTheta := float32(math.Log(theta))
	launch("rope_half_f", totalPairs, unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&tp32), unsafe.Pointer(&s32), unsafe.Pointer(&h32), unsafe.Pointer(&o32), unsafe.Pointer(&logTheta))
	return resultGPU(out, append([]int(nil), x.Shape...), []*Tensor{x}, func(g *cuda.Buffer) {
		if dxBuf := x.ensureGradGPU(); dxBuf != nil {
			gp, dxp := ptr(g), ptr(dxBuf)
			launch("rope_half_b", totalPairs, unsafe.Pointer(&gp), unsafe.Pointer(&dxp), unsafe.Pointer(&tp32), unsafe.Pointer(&s32), unsafe.Pointer(&h32), unsafe.Pointer(&o32), unsafe.Pointer(&logTheta))
		}
	})
}

func cpuGeGLU(x *Tensor) *Tensor {
	x = x.Contiguous()
	axis := len(x.Shape) - 1
	half := x.Shape[axis] / 2
	outShape := append([]int(nil), x.Shape...)
	outShape[axis] = half
	rows := 0
	if half > 0 {
		rows = x.Numel() / (2 * half)
	}
	out := cpuAllocUninit(rows * half)
	xd := x.Data
	const invSqrt2 = float32(1 / math.Sqrt2)
	const invSqrt2Pi32 = float32(invSqrt2Pi)
	if rows > 0 && half > 0 {
		parallelForWork(rows, half, func(startRow, endRow int) {
			for row := startRow; row < endRow; row++ {
				base := row * 2 * half
				first := xd[base : base+half]
				second := xd[base+half : base+2*half]
				yr := out[row*half : (row+1)*half]
				j := 0
				if useCPUAVX2 && half >= 8 {
					geluFwdAVX(&yr[0], &first[0], half)
					mulAVX(&yr[0], &yr[0], &second[0], half)
					j = half &^ 7
				}
				for ; j < half; j++ {
					v := first[j]
					var gv float32
					if v > 10 {
						gv = v
					} else if v >= -10 {
						gv = 0.5 * v * (1 + erfApprox32(v*invSqrt2))
					}
					yr[j] = gv * second[j]
				}
			}
		})
	}
	return result(out, outShape, []*Tensor{x}, func(g []float32) {
		dx := x.ensureGradCPU()
		if dx == nil || rows == 0 || half == 0 {
			return
		}
		parallelForWork(rows, half, func(startRow, endRow int) {
			tmp := cpuAllocUninit(half)
			defer cpuRelease(tmp)
			for row := startRow; row < endRow; row++ {
				base := row * 2 * half
				first := xd[base : base+half]
				second := xd[base+half : base+2*half]
				gr := g[row*half : (row+1)*half]
				dFirst := dx[base : base+half]
				dSecond := dx[base+half : base+2*half]

				j := 0
				if useCPUAVX2 && half >= 8 {
					geluFwdAVX(&tmp[0], &first[0], half)
					mulAccumAVX(&dSecond[0], &gr[0], &tmp[0], half)
					mulAVX(&tmp[0], &gr[0], &second[0], half)
					geluBwdAVX(&dFirst[0], &first[0], &tmp[0], half)
					j = half &^ 7
				}
				for ; j < half; j++ {
					v := first[j]
					var gv float32
					if v > 10 {
						gv = v
						dFirst[j] += gr[j] * second[j]
					} else if v >= -10 {
						e := float32(math.Exp(float64(-0.5 * v * v)))
						ax := v * invSqrt2
						if ax < 0 {
							ax = -ax
						}
						t := 1 / (1 + 0.3275911*ax)
						erfVal := 1 - (((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*e
						if v < 0 {
							erfVal = -erfVal
						}
						gv = 0.5 * v * (1 + erfVal)
						dFirst[j] += gr[j] * second[j] * (0.5*(1+erfVal) + v*e*invSqrt2Pi32)
					}
					dSecond[j] += gr[j] * gv
				}
			}
		})
	})
}

func GeGLU(x *Tensor) *Tensor {
	if inferenceDevice(x.Device) {
		inferenceOperands(x)
	} else {
		useCUDA := dispatchBackend("geglu", x.Device)
		if !useCUDA {
			if len(x.Shape) == 0 || x.Shape[len(x.Shape)-1]%2 != 0 {
				panic("autograd: invalid GeGLU shape")
			}
			return cpuGeGLU(x)
		}
	}
	if len(x.Shape) == 0 || x.Shape[len(x.Shape)-1]%2 != 0 {
		panic("autograd: invalid GeGLU shape")
	}
	var owned []*Tensor
	keep := func(t *Tensor) *Tensor { owned = append(owned, t); return t }
	defer func() {
		if r := recover(); r != nil {
			for i := len(owned) - 1; i >= 0; i-- {
				owned[i].Close()
			}
			panic(r)
		}
	}()
	axis := len(x.Shape) - 1
	half := x.Shape[axis] / 2
	gate := keep(GELU(keep(Slice(x, axis, 0, half)), false))
	value := keep(Slice(x, axis, half, 2*half))
	return Mul(gate, value)
}

func cpuSiLUMul(a, b *Tensor) *Tensor {
	a, b = a.Contiguous(), b.Contiguous()
	n := a.Numel()
	out := cpuAllocUninit(n)
	ad, bd := a.Data, b.Data
	if n > 0 {
		parallelFor(n, func(start, end int) {
			as, bs, os := ad[start:end], bd[start:end], out[start:end]
			m := len(as)
			i := 0
			if useCPUAVX2 && m >= 8 {
				siluFwdAVX(&os[0], &as[0], m)
				mulAVX(&os[0], &os[0], &bs[0], m)
				i = m &^ 7
			}
			for ; i < m; i++ {
				x := float64(as[i])
				s := float32(1 / (1 + math.Exp(-x)))
				os[i] = as[i] * s * bs[i]
			}
		})
	}
	return result(out, append([]int(nil), a.Shape...), []*Tensor{a, b}, func(g []float32) {
		da := a.ensureGradCPU()
		db := b.ensureGradCPU()
		if (da == nil && db == nil) || n == 0 {
			return
		}
		parallelFor(n, func(start, end int) {
			as, bs, gs := ad[start:end], bd[start:end], g[start:end]
			m := len(as)
			var tmp []float32
			if useCPUAVX2 && m >= 8 {
				tmp = cpuAllocUninit(m)
				defer cpuRelease(tmp)
			}
			if db != nil {
				dbs := db[start:end]
				i := 0
				if tmp != nil {
					siluFwdAVX(&tmp[0], &as[0], m)
					mulAccumAVX(&dbs[0], &gs[0], &tmp[0], m)
					i = m &^ 7
				}
				for ; i < m; i++ {
					x := float64(as[i])
					s := float32(1 / (1 + math.Exp(-x)))
					dbs[i] += gs[i] * as[i] * s
				}
			}
			if da != nil {
				das := da[start:end]
				i := 0
				if tmp != nil {
					mulAVX(&tmp[0], &gs[0], &bs[0], m)
					siluBwdAVX(&das[0], &as[0], &tmp[0], m)
					i = m &^ 7
				}
				for ; i < m; i++ {
					x := float64(as[i])
					s := 1 / (1 + math.Exp(-x))
					das[i] += gs[i] * bs[i] * float32(s*(1+x*(1-s)))
				}
			}
		})
	})
}

// SwiGLUProjection weights use the [out,in] layout.
func SwiGLUProjection(x, w1, w2, w3 *Tensor) *Tensor {
	if inferenceDevice(x.Device) {
		inferenceOperands(x, w1, w2, w3)
	} else {
		dispatchBackend("swiglu_projection", x.Device)
	}
	if len(x.Shape) < 2 || len(w1.Shape) != 2 || len(w2.Shape) != 2 || len(w3.Shape) != 2 || w1.Shape[0] != w3.Shape[0] || w1.Shape[1] != x.Shape[len(x.Shape)-1] || w3.Shape[1] != w1.Shape[1] || w2.Shape[1] != w1.Shape[0] || w2.Shape[0] != w1.Shape[1] {
		panic("autograd: invalid SwiGLU shape")
	}
	var owned []*Tensor
	keep := func(t *Tensor) *Tensor { owned = append(owned, t); return t }
	defer func() {
		if r := recover(); r != nil {
			for i := len(owned) - 1; i >= 0; i-- {
				owned[i].Close()
			}
			panic(r)
		}
	}()
	a := keep(matMulTransB(x, w1))
	b := keep(matMulTransB(x, w3))
	if x.Device == tensor.CPU {
		return matMulTransB(keep(cpuSiLUMul(a, b)), w2)
	}
	silu := keep(Mul(a, keep(Sigmoid(a))))
	return matMulTransB(keep(Mul(silu, b)), w2)
}
