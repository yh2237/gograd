package autograd

import (
	"math"
	"sync"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/gpu"
	"github.com/yh2237/gograd/tensor"
)

type ropeTableKey struct {
	thetaBits uint64
	seq       int
	offset    int
	half      int
}

type ropeTableEntry struct {
	co []float32
	si []float32
}

var (
	ropeTableMu    sync.RWMutex
	ropeTableCache = make(map[ropeTableKey]ropeTableEntry)
)

func getRopeTable(theta float64, seq, offset, half int) (co, si []float32, cached bool) {
	n := seq * half
	if n > 0 && n <= 1<<18 {
		key := ropeTableKey{math.Float64bits(theta), seq, offset, half}
		ropeTableMu.RLock()
		entry, ok := ropeTableCache[key]
		ropeTableMu.RUnlock()
		if ok {
			return entry.co, entry.si, true
		}
		co = make([]float32, n)
		si = make([]float32, n)
		fillRopeTable(co, si, theta, seq, offset, half)
		ropeTableMu.Lock()
		if len(ropeTableCache) >= 64 {
			clear(ropeTableCache)
		}
		ropeTableCache[key] = ropeTableEntry{co: co, si: si}
		ropeTableMu.Unlock()
		return co, si, true
	}
	co, si = cpuAllocUninit(n), cpuAllocUninit(n)
	fillRopeTable(co, si, theta, seq, offset, half)
	return co, si, false
}

func fillRopeTable(co, si []float32, theta float64, seq, offset, half int) {
	dim := 2 * half
	invFreq := make([]float64, half)
	for d := 0; d < half; d++ {
		invFreq[d] = 1.0 / math.Pow(theta, float64(2*d)/float64(dim))
	}
	for pos := 0; pos < seq; pos++ {
		p := float64(pos + offset)
		row := pos * half
		for d := 0; d < half; d++ {
			s, c := math.Sincos(p * invFreq[d])
			co[row+d] = float32(c)
			si[row+d] = float32(s)
		}
	}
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
	co, si, cached := getRopeTable(theta, seq, offset, half)
	out := cpuAllocUninit(x.Numel())
	xd := x.Data
	parallelForWork(bh*seq, dim, func(startRow, endRow int) {
		for row := startRow; row < endRow; row++ {
			pos := row % seq
			base := row * dim
			trig := pos * half
			for d := 0; d < half; d++ {
				c, s := co[trig+d], si[trig+d]
				x0, x1 := xd[base+d], xd[base+half+d]
				out[base+d] = x0*c - x1*s
				out[base+half+d] = x1*c + x0*s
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
				trig := pos * half
				for d := 0; d < half; d++ {
					c, s := co[trig+d], si[trig+d]
					g0, g1 := g[base+d], g[base+half+d]
					dx[base+d] += g0*c + g1*s
					dx[base+half+d] += g1*c - g0*s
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

// KeyPaddingAttention masks keys outside the inclusive query-centered window.
// A negative radius selects full attention.
func KeyPaddingAttention(q, k, v *Tensor, valid []bool, radius int) *Tensor {
	ctx := q.execution
	if inferenceDevice(q.Device) {
		_, ctx = inferenceOperands(q, k, v)
	} else {
		dispatchBackend("key_padding_attention", q.Device)
	}
	if len(q.Shape) != 4 || len(k.Shape) != 4 || len(v.Shape) != 4 || q.Shape[0] != k.Shape[0] || k.Shape[0] != v.Shape[0] || q.Shape[1] != k.Shape[1] || k.Shape[1] != v.Shape[1] || k.Shape[2] != v.Shape[2] || q.Shape[3] != k.Shape[3] || k.Shape[3] != v.Shape[3] || len(valid) != q.Shape[0]*k.Shape[2] {
		panic("autograd: invalid attention shape")
	}
	batch, queries, keys := q.Shape[0], q.Shape[2], k.Shape[2]
	mask := make([]float32, batch*queries*keys)
	for b := 0; b < batch; b++ {
		for i := 0; i < queries; i++ {
			count := 0
			for j := 0; j < keys; j++ {
				if valid[b*keys+j] && (radius < 0 || (j >= i-radius && j <= i+radius)) {
					count++
				} else {
					mask[(b*queries+i)*keys+j] = -1e9
				}
			}
			if count == 0 {
				panic("autograd: fully masked attention query")
			}
		}
	}
	m, err := New(mask, []int{batch, 1, queries, keys}, q.Device, false)
	if err != nil {
		panic(err)
	}
	defer func() {
		if r := recover(); r != nil {
			m.Close()
			panic(r)
		}
	}()
	m.ephemeral = true
	m.execution = ctx
	return ScaledDotProductAttention(q, k, v, m)
}
