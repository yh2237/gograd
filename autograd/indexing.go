package autograd

import (
	"slices"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
)

// IndexSelect selects slices along axis using the given integer indices.
func IndexSelect(a *Tensor, axis int, indices []int) *Tensor {
	useCUDA := dispatchBackend("index_select", a.Device)
	a = a.Contiguous()
	outer, dim, inner := axisParts(a.Shape, axis)
	if axis < 0 {
		axis += len(a.Shape)
	}
	idxCopy := append([]int(nil), indices...)
	for _, id := range idxCopy {
		if id < 0 || id >= dim {
			panic("autograd: index_select index out of range")
		}
	}
	outShape := append([]int(nil), a.Shape...)
	outShape[axis] = len(idxCopy)
	k := len(idxCopy)

	if useCUDA {
		out := mustAlloc(outer * k * inner)
		id32 := make([]int32, k)
		for i, id := range idxCopy {
			id32[i] = int32(id)
		}
		idBuf := mustAlloc(k)
		if k > 0 {
			if err := idBuf.CopyFromHost(unsafe.Slice((*byte)(unsafe.Pointer(&id32[0])), k*4)); err != nil {
				idBuf.Free()
				out.Free()
				panic(err)
			}
		}
		ap, ip, yp := ptr(a.buf), ptr(idBuf), ptr(out)
		n32, o32, d32, k32, in32 := int32(outer*k*inner), int32(outer), int32(dim), int32(k), int32(inner)
		_ = o32
		launch("index_select_f", int(n32), unsafe.Pointer(&ap), unsafe.Pointer(&ip), unsafe.Pointer(&yp), unsafe.Pointer(&n32), unsafe.Pointer(&d32), unsafe.Pointer(&k32), unsafe.Pointer(&in32))
		res := resultGPU(out, outShape, []*Tensor{a}, func(g *cuda.Buffer) {
			if dx := a.ensureGradGPU(); dx != nil {
				gp, dp := ptr(g), ptr(dx)
				launch("index_select_b", int(n32), unsafe.Pointer(&gp), unsafe.Pointer(&ip), unsafe.Pointer(&dp), unsafe.Pointer(&n32), unsafe.Pointer(&d32), unsafe.Pointer(&k32), unsafe.Pointer(&in32))
			}
		})
		if res.RequiresGrad {
			res.aux = []*cuda.Buffer{idBuf}
		} else {
			idBuf.Free()
		}
		return res
	}

	out := cpuAllocUninit(outer * k * inner)
	parallelForWork(outer*k, inner, func(start, end int) {
		for item := start; item < end; item++ {
			o, idxPos := item/k, item%k
			srcBase := (o*dim + idxCopy[idxPos]) * inner
			dstBase := item * inner
			copy(out[dstBase:dstBase+inner], a.Data[srcBase:srcBase+inner])
		}
	})
	return result(out, outShape, []*Tensor{a}, func(g []float32) {
		dx := a.ensureGradCPU()
		if dx == nil {
			return
		}
		parallelForWork(outer, k*inner, func(startO, endO int) {
			for o := startO; o < endO; o++ {
				for idxPos, id := range idxCopy {
					srcBase := (o*k + idxPos) * inner
					dstBase := (o*dim + id) * inner
					avxAddAccum(dx[dstBase:dstBase+inner], g[srcBase:srcBase+inner])
				}
			}
		})
	})
}

// Gather collects elements along axis where index[...i...] selects the coordinate
// along axis in a. indexShape must match a.Shape on every axis except axis.
func Gather(a *Tensor, axis int, indices []int, indexShape []int) *Tensor {
	useCUDA := dispatchBackend("gather", a.Device)
	a = a.Contiguous()
	if axis < 0 {
		axis += len(a.Shape)
	}
	if axis < 0 || axis >= len(a.Shape) {
		panic("autograd: invalid gather axis")
	}
	if len(indexShape) != len(a.Shape) || numel(indexShape) != len(indices) {
		panic("autograd: gather index shape mismatch")
	}
	for i, d := range a.Shape {
		if i != axis && indexShape[i] != d {
			panic("autograd: gather shape mismatch on non-gather axis")
		}
	}
	outer, dim, inner := axisParts(a.Shape, axis)
	k := indexShape[axis]
	idxCopy := append([]int(nil), indices...)
	for _, id := range idxCopy {
		if id < 0 || id >= dim {
			panic("autograd: gather index out of range")
		}
	}
	outShape := append([]int(nil), indexShape...)
	n := len(idxCopy)

	if useCUDA {
		out := mustAlloc(n)
		id32 := make([]int32, n)
		for i, id := range idxCopy {
			id32[i] = int32(id)
		}
		idBuf := mustAlloc(n)
		if n > 0 {
			if err := idBuf.CopyFromHost(unsafe.Slice((*byte)(unsafe.Pointer(&id32[0])), n*4)); err != nil {
				idBuf.Free()
				out.Free()
				panic(err)
			}
		}
		ap, ip, yp := ptr(a.buf), ptr(idBuf), ptr(out)
		n32, d32, k32, in32 := int32(n), int32(dim), int32(k), int32(inner)
		launch("gather_nd_f", n, unsafe.Pointer(&ap), unsafe.Pointer(&ip), unsafe.Pointer(&yp), unsafe.Pointer(&n32), unsafe.Pointer(&d32), unsafe.Pointer(&k32), unsafe.Pointer(&in32))
		res := resultGPU(out, outShape, []*Tensor{a}, func(g *cuda.Buffer) {
			if dx := a.ensureGradGPU(); dx != nil {
				gp, dp := ptr(g), ptr(dx)
				launch("gather_nd_b", n, unsafe.Pointer(&gp), unsafe.Pointer(&ip), unsafe.Pointer(&dp), unsafe.Pointer(&n32), unsafe.Pointer(&d32), unsafe.Pointer(&k32), unsafe.Pointer(&in32))
			}
		})
		if res.RequiresGrad {
			res.aux = []*cuda.Buffer{idBuf}
		} else {
			idBuf.Free()
		}
		return res
	}

	out := cpuAllocUninit(n)
	parallelForWork(outer, k*inner, func(startO, endO int) {
		for o := startO; o < endO; o++ {
			srcBase := o * dim * inner
			dstBase := o * k * inner
			for p := 0; p < k; p++ {
				pos := dstBase + p*inner
				if inner == 1 {
					out[pos] = a.Data[srcBase+idxCopy[pos]]
					continue
				}
				in := 0
				for in < inner {
					id := idxCopy[pos+in]
					end := in + 1
					for end < inner && idxCopy[pos+end] == id {
						end++
					}
					src := srcBase + id*inner
					if end == in+1 {
						out[pos+in] = a.Data[src+in]
					} else {
						copy(out[pos+in:pos+end], a.Data[src+in:src+end])
					}
					in = end
				}
			}
		}
	})
	return result(out, outShape, []*Tensor{a}, func(g []float32) {
		dx := a.ensureGradCPU()
		if dx == nil {
			return
		}
		parallelForWork(outer, k*inner, func(startO, endO int) {
			for o := startO; o < endO; o++ {
				dstBase := o * dim * inner
				srcBase := o * k * inner
				for p := 0; p < k; p++ {
					pos := srcBase + p*inner
					if inner == 1 {
						dx[dstBase+idxCopy[pos]] += g[pos]
						continue
					}
					in := 0
					for in < inner {
						id := idxCopy[pos+in]
						end := in + 1
						for end < inner && idxCopy[pos+end] == id {
							end++
						}
						dst := dstBase + id*inner
						if end == in+1 {
							dx[dst+in] += g[pos+in]
						} else {
							avxAddAccum(dx[dst+in:dst+end], g[pos+in:pos+end])
						}
						in = end
					}
				}
			}
		})
	})
}

// ScatterAdd returns a copy of dst with src elements added at positions given by
// indices along axis. indices must have the same element count as src.
func ScatterAdd(dst *Tensor, axis int, indices []int, src *Tensor) *Tensor {
	same(dst, src)
	useCUDA := dispatchBackend("scatter_add", dst.Device)
	dst, src = dst.Contiguous(), src.Contiguous()
	if axis < 0 {
		axis += len(dst.Shape)
	}
	if axis < 0 || axis >= len(dst.Shape) {
		panic("autograd: invalid scatter_add axis")
	}
	if len(src.Shape) != len(dst.Shape) || src.Numel() != len(indices) {
		panic("autograd: scatter_add shape mismatch")
	}
	for i, d := range dst.Shape {
		if i != axis && src.Shape[i] != d {
			panic("autograd: scatter_add shape mismatch on non-scatter axis")
		}
	}
	outer, dim, inner := axisParts(dst.Shape, axis)
	k := src.Shape[axis]
	idxCopy := append([]int(nil), indices...)
	for _, id := range idxCopy {
		if id < 0 || id >= dim {
			panic("autograd: scatter_add index out of range")
		}
	}
	n := len(idxCopy)

	if useCUDA {
		out := mustAlloc(dst.Numel())
		if err := copyDevice(out, dst.buf, dst.Numel()); err != nil {
			out.Free()
			panic(err)
		}
		id32 := make([]int32, n)
		for i, id := range idxCopy {
			id32[i] = int32(id)
		}
		idBuf := mustAlloc(n)
		if n > 0 {
			if err := idBuf.CopyFromHost(unsafe.Slice((*byte)(unsafe.Pointer(&id32[0])), n*4)); err != nil {
				idBuf.Free()
				out.Free()
				panic(err)
			}
		}
		sp, ip, yp := ptr(src.buf), ptr(idBuf), ptr(out)
		n32, d32, k32, in32 := int32(n), int32(dim), int32(k), int32(inner)
		launch("gather_nd_b", n, unsafe.Pointer(&sp), unsafe.Pointer(&ip), unsafe.Pointer(&yp), unsafe.Pointer(&n32), unsafe.Pointer(&d32), unsafe.Pointer(&k32), unsafe.Pointer(&in32))
		res := resultGPU(out, dst.Shape, []*Tensor{dst, src}, func(g *cuda.Buffer) {
			if dst.RequiresGrad {
				dst.copyOrAddGradGPU(g, dst.Numel())
			}
			if ds := src.ensureGradGPU(); ds != nil {
				gp, dp := ptr(g), ptr(ds)
				launch("gather_nd_f_add", n, unsafe.Pointer(&gp), unsafe.Pointer(&ip), unsafe.Pointer(&dp), unsafe.Pointer(&n32), unsafe.Pointer(&d32), unsafe.Pointer(&k32), unsafe.Pointer(&in32))
			}
		})
		if res.RequiresGrad {
			res.aux = []*cuda.Buffer{idBuf}
		} else {
			idBuf.Free()
		}
		return res
	}

	out := cpuAllocUninit(dst.Numel())
	copy(out, dst.Data)
	parallelForWork(outer, k*inner, func(startO, endO int) {
		for o := startO; o < endO; o++ {
			dstBase := o * dim * inner
			srcBase := o * k * inner
			for p := 0; p < k; p++ {
				pos := srcBase + p*inner
				if inner == 1 {
					out[dstBase+idxCopy[pos]] += src.Data[pos]
					continue
				}
				in := 0
				for in < inner {
					id := idxCopy[pos+in]
					end := in + 1
					for end < inner && idxCopy[pos+end] == id {
						end++
					}
					dst := dstBase + id*inner
					if end == in+1 {
						out[dst+in] += src.Data[pos+in]
					} else {
						avxAddAccum(out[dst+in:dst+end], src.Data[pos+in:pos+end])
					}
					in = end
				}
			}
		}
	})
	return result(out, slices.Clone(dst.Shape), []*Tensor{dst, src}, func(g []float32) {
		if dst.RequiresGrad {
			dst.addGrad(g)
		}
		if ds := src.ensureGradCPU(); ds != nil {
			parallelForWork(outer, k*inner, func(startO, endO int) {
				for o := startO; o < endO; o++ {
					dstBase := o * dim * inner
					srcBase := o * k * inner
					for p := 0; p < k; p++ {
						pos := srcBase + p*inner
						if inner == 1 {
							ds[pos] += g[dstBase+idxCopy[pos]]
							continue
						}
						in := 0
						for in < inner {
							id := idxCopy[pos+in]
							end := in + 1
							for end < inner && idxCopy[pos+end] == id {
								end++
							}
							dst := dstBase + id*inner
							if end == in+1 {
								ds[pos+in] += g[dst+in]
							} else {
								avxAddAccum(ds[pos+in:pos+end], g[dst+in:dst+end])
							}
							in = end
						}
					}
				}
			})
		}
	})
}
