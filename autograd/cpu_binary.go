package autograd

import (
	"runtime"
	"sync"
)

func binaryScalar(op int, x, y float32) float32 {
	switch op {
	case 0:
		return x + y
	case 1:
		return x - y
	case 2:
		return x * y
	case 3:
		return x / y
	case 4:
		return max(x, y)
	case 5:
		return min(x, y)
	}
	panic("autograd: unknown binary op")
}

// For max and min the comparison is strict on the left, so ties send the whole
// gradient right and no element is counted twice.
func binaryGrad(op int, up, x, y float32) (float32, float32) {
	switch op {
	case 0:
		return up, up
	case 1:
		return up, -up
	case 2:
		return up * y, up * x
	case 3:
		return up / y, -up * x / (y * y)
	case 4:
		if x > y {
			return up, 0
		}
		return 0, up
	case 5:
		if x < y {
			return up, 0
		}
		return 0, up
	}
	panic("autograd: unknown binary op")
}

func avxBinarySlice(op int, dst, a, b []float32) {
	i := 0
	if useCPUAVX2 && len(dst) >= 8 {
		switch op {
		case 0:
			addAVX(&dst[0], &a[0], &b[0], len(dst))
			i = len(dst) &^ 7
		case 1:
			subAVX(&dst[0], &a[0], &b[0], len(dst))
			i = len(dst) &^ 7
		case 2:
			mulAVX(&dst[0], &a[0], &b[0], len(dst))
			i = len(dst) &^ 7
		case 3:
			divAVX(&dst[0], &a[0], &b[0], len(dst))
			i = len(dst) &^ 7
		case 4:
			binMaxAVX(&dst[0], &a[0], &b[0], len(dst))
			i = len(dst) &^ 7
		case 5:
			binMinAVX(&dst[0], &a[0], &b[0], len(dst))
			i = len(dst) &^ 7
		}
	}
	switch op {
	case 0:
		for ; i < len(dst); i++ {
			dst[i] = a[i] + b[i]
		}
	case 1:
		for ; i < len(dst); i++ {
			dst[i] = a[i] - b[i]
		}
	case 2:
		for ; i < len(dst); i++ {
			dst[i] = a[i] * b[i]
		}
	case 3:
		for ; i < len(dst); i++ {
			dst[i] = a[i] / b[i]
		}
	default:
		for ; i < len(dst); i++ {
			dst[i] = binaryScalar(op, a[i], b[i])
		}
	}
}

func avxBinaryScalarRight(op int, dst, a []float32, bv float32) {
	i := 0
	if useCPUAVX2 && len(dst) >= 8 {
		switch op {
		case 0:
			addScalarAVX(&dst[0], &a[0], len(dst), bv)
			i = len(dst) &^ 7
		case 1:
			addScalarAVX(&dst[0], &a[0], len(dst), -bv)
			i = len(dst) &^ 7
		case 2:
			scaleAVX(&dst[0], &a[0], len(dst), bv)
			i = len(dst) &^ 7
		}
	}
	switch op {
	case 0:
		for ; i < len(dst); i++ {
			dst[i] = a[i] + bv
		}
	case 1:
		for ; i < len(dst); i++ {
			dst[i] = a[i] - bv
		}
	case 2:
		for ; i < len(dst); i++ {
			dst[i] = a[i] * bv
		}
	case 3:
		for ; i < len(dst); i++ {
			dst[i] = a[i] / bv
		}
	default:
		for ; i < len(dst); i++ {
			dst[i] = binaryScalar(op, a[i], bv)
		}
	}
}

func avxBinaryScalarLeft(op int, dst []float32, av float32, b []float32) {
	i := 0
	if useCPUAVX2 && len(dst) >= 8 {
		switch op {
		case 0:
			addScalarAVX(&dst[0], &b[0], len(dst), av)
			i = len(dst) &^ 7
		case 2:
			scaleAVX(&dst[0], &b[0], len(dst), av)
			i = len(dst) &^ 7
		}
	}
	switch op {
	case 0:
		for ; i < len(dst); i++ {
			dst[i] = av + b[i]
		}
	case 1:
		for ; i < len(dst); i++ {
			dst[i] = av - b[i]
		}
	case 2:
		for ; i < len(dst); i++ {
			dst[i] = av * b[i]
		}
	case 3:
		for ; i < len(dst); i++ {
			dst[i] = av / b[i]
		}
	default:
		for ; i < len(dst); i++ {
			dst[i] = binaryScalar(op, av, b[i])
		}
	}
}

func avxAddAccum(dst, src []float32) {
	i := 0
	if useCPUAVX2 && len(src) >= 8 {
		addAccumAVX(&dst[0], &src[0], len(src))
		i = len(src) &^ 7
	}
	for ; i < len(src); i++ {
		dst[i] += src[i]
	}
}

func avxSubAccum(dst, src []float32) {
	i := 0
	if useCPUAVX2 && len(src) >= 8 {
		subAccumAVX(&dst[0], &src[0], len(src))
		i = len(src) &^ 7
	}
	for ; i < len(src); i++ {
		dst[i] -= src[i]
	}
}

func avxMulAccum(dst, a, b []float32) {
	i := 0
	if useCPUAVX2 && len(a) >= 8 {
		mulAccumAVX(&dst[0], &a[0], &b[0], len(a))
		i = len(a) &^ 7
	}
	for ; i < len(a); i++ {
		dst[i] += a[i] * b[i]
	}
}

func cpuBinaryOp(a, b *Tensor, op int) *Tensor {
	same(a, b)
	s := bshape(a.Shape, b.Shape)
	ai, bi := makeBroadcastIndex(s, a.Shape), makeBroadcastIndex(s, b.Shape)
	identity := ai.kind == 1 && bi.kind == 1
	lastAxis := ai.kind == 1 && bi.kind == 3 && bi.d2 > 0
	out := cpuAllocUninit(numel(s))
	ad, bd := a.Data, b.Data

	// Innermost contiguous run length for general N-D broadcast.
	inner := 1
	if len(s) > 0 {
		inner = s[len(s)-1]
	}
	aVary := len(a.Shape) > 0 && a.Shape[len(a.Shape)-1] == inner && inner > 1
	bVary := len(b.Shape) > 0 && b.Shape[len(b.Shape)-1] == inner && inner > 1
	blocks := 0
	if inner > 0 {
		blocks = len(out) / inner
	}

	switch {
	case identity:
		parallelFor(len(out), func(start, end int) {
			avxBinarySlice(op, out[start:end], ad[start:end], bd[start:end])
		})
	case lastAxis:
		m := bi.d2
		rows := len(out) / m
		parallelForWork(rows, m, func(startRow, endRow int) {
			for r := startRow; r < endRow; r++ {
				base := r * m
				avxBinarySlice(op, out[base:base+m], ad[base:base+m], bd[:m])
			}
		})
	default:
		if inner > 1 && blocks > 0 {
			parallelForWork(blocks, inner, func(startBlock, endBlock int) {
				for blk := startBlock; blk < endBlock; blk++ {
					base := blk * inner
					aBase, bBase := ai.at(base), bi.at(base)
					os := out[base : base+inner]
					switch {
					case aVary && bVary:
						avxBinarySlice(op, os, ad[aBase:aBase+inner], bd[bBase:bBase+inner])
					case aVary && !bVary:
						avxBinaryScalarRight(op, os, ad[aBase:aBase+inner], bd[bBase])
					case !aVary && bVary:
						avxBinaryScalarLeft(op, os, ad[aBase], bd[bBase:bBase+inner])
					default:
						val := binaryScalar(op, ad[aBase], bd[bBase])
						for i := range os {
							os[i] = val
						}
					}
				}
			})
		} else {
			parallelFor(len(out), func(start, end int) {
				for i := start; i < end; i++ {
					out[i] = binaryScalar(op, ad[ai.at(i)], bd[bi.at(i)])
				}
			})
		}
	}
	return result(out, s, []*Tensor{a, b}, func(g []float32) {
		if !a.RequiresGrad && !b.RequiresGrad {
			return
		}
		aGrad := a.ensureGradCPU()
		bGrad := b.ensureGradCPU()
		workers := min(runtime.GOMAXPROCS(0), len(g)/65536)
		if workers < 2 {
			workers = 1
		}
		localsA, localsB := make([][]float32, workers), make([][]float32, workers)
		run := func(worker, start, end int) {
			var da, db []float32
			if aGrad != nil {
				da = aGrad
				if ai.kind != 1 && workers > 1 {
					da = cpuAlloc(a.Numel())
					localsA[worker] = da
				}
			}
			if bGrad != nil {
				db = bGrad
				if bi.kind != 1 && workers > 1 {
					db = cpuAlloc(b.Numel())
					localsB[worker] = db
				}
			}
			if lastAxis {
				m := bi.d2
				if op == 0 {
					if da != nil {
						avxAddAccum(da[start:end], g[start:end])
					}
					if db != nil {
						i := start
						if rem := i % m; rem != 0 {
							take := min(end-i, m-rem)
							avxAddAccum(db[rem:rem+take], g[i:i+take])
							i += take
						}
						for ; i+m <= end; i += m {
							avxAddAccum(db[:m], g[i:i+m])
						}
						if i < end {
							avxAddAccum(db[:end-i], g[i:end])
						}
					}
					return
				}
				j := start % m
				for i := start; i < end; i++ {
					ga, gb := binaryGrad(op, g[i], ad[i], bd[j])
					if da != nil {
						da[i] += ga
					}
					if db != nil {
						db[j] += gb
					}
					if j++; j == m {
						j = 0
					}
				}
				return
			}
			if identity {
				gs := g[start:end]
				switch op {
				case 0:
					if da != nil {
						avxAddAccum(da[start:end], gs)
					}
					if db != nil {
						avxAddAccum(db[start:end], gs)
					}
					return
				case 1:
					if da != nil {
						avxAddAccum(da[start:end], gs)
					}
					if db != nil {
						avxSubAccum(db[start:end], gs)
					}
					return
				case 2:
					if da != nil {
						avxMulAccum(da[start:end], gs, bd[start:end])
					}
					if db != nil {
						avxMulAccum(db[start:end], gs, ad[start:end])
					}
					return
				}
				for i := start; i < end; i++ {
					ga, gb := binaryGrad(op, g[i], ad[i], bd[i])
					if da != nil {
						da[i] += ga
					}
					if db != nil {
						db[i] += gb
					}
				}
				return
			}
			if inner > 1 && blocks > 0 && start%inner == 0 && end%inner == 0 {
				for base := start; base < end; base += inner {
					aBase, bBase := ai.at(base), bi.at(base)
					gs := g[base : base+inner]
					if op == 0 {
						if da != nil {
							if aVary {
								avxAddAccum(da[aBase:aBase+inner], gs)
							} else {
								var s float32
								k := 0
								if useCPUAVX2 && inner >= 8 {
									s = sumAVX(&gs[0], inner)
									k = inner &^ 7
								}
								for ; k < inner; k++ {
									s += gs[k]
								}
								da[aBase] += s
							}
						}
						if db != nil {
							if bVary {
								avxAddAccum(db[bBase:bBase+inner], gs)
							} else {
								var s float32
								k := 0
								if useCPUAVX2 && inner >= 8 {
									s = sumAVX(&gs[0], inner)
									k = inner &^ 7
								}
								for ; k < inner; k++ {
									s += gs[k]
								}
								db[bBase] += s
							}
						}
						continue
					}
					if op == 2 {
						if da != nil {
							if aVary && bVary {
								avxMulAccum(da[aBase:aBase+inner], gs, bd[bBase:bBase+inner])
							} else if aVary && !bVary {
								bv := bd[bBase]
								k := 0
								if useCPUAVX2 && inner >= 8 {
									axpyAVX(&da[aBase], &gs[0], inner, bv)
									k = inner &^ 7
								}
								for ; k < inner; k++ {
									da[aBase+k] += gs[k] * bv
								}
							} else if !aVary && bVary {
								var s float32
								k := 0
								if useCPUAVX2 && inner >= 8 {
									s = dotAVX(&gs[0], &bd[bBase], inner)
									k = inner &^ 7
								}
								for ; k < inner; k++ {
									s += gs[k] * bd[bBase+k]
								}
								da[aBase] += s
							} else {
								var s float32
								for k := 0; k < inner; k++ {
									s += gs[k]
								}
								da[aBase] += s * bd[bBase]
							}
						}
						if db != nil {
							if aVary && bVary {
								avxMulAccum(db[bBase:bBase+inner], gs, ad[aBase:aBase+inner])
							} else if !aVary && bVary {
								av := ad[aBase]
								k := 0
								if useCPUAVX2 && inner >= 8 {
									axpyAVX(&db[bBase], &gs[0], inner, av)
									k = inner &^ 7
								}
								for ; k < inner; k++ {
									db[bBase+k] += gs[k] * av
								}
							} else if aVary && !bVary {
								var s float32
								k := 0
								if useCPUAVX2 && inner >= 8 {
									s = dotAVX(&gs[0], &ad[aBase], inner)
									k = inner &^ 7
								}
								for ; k < inner; k++ {
									s += gs[k] * ad[aBase+k]
								}
								db[bBase] += s
							} else {
								var s float32
								for k := 0; k < inner; k++ {
									s += gs[k]
								}
								db[bBase] += s * ad[aBase]
							}
						}
						continue
					}
					for k := 0; k < inner; k++ {
						ia, ib := aBase, bBase
						if aVary {
							ia += k
						}
						if bVary {
							ib += k
						}
						ga, gb := binaryGrad(op, gs[k], ad[ia], bd[ib])
						if da != nil {
							da[ia] += ga
						}
						if db != nil {
							db[ib] += gb
						}
					}
				}
				return
			}
			for i := start; i < end; i++ {
				ia, ib := ai.at(i), bi.at(i)
				ga, gb := binaryGrad(op, g[i], ad[ia], bd[ib])
				if da != nil {
					da[ia] += ga
				}
				if db != nil {
					db[ib] += gb
				}
			}
		}
		if workers == 1 {
			run(0, 0, len(g))
		} else if inner > 1 && blocks >= workers && !identity && !lastAxis {
			var wg sync.WaitGroup
			for w := 0; w < workers; w++ {
				wg.Add(1)
				go func(w int) {
					defer wg.Done()
					run(w, (blocks*w/workers)*inner, (blocks*(w+1)/workers)*inner)
				}(w)
			}
			wg.Wait()
		} else {
			var wg sync.WaitGroup
			for w := 0; w < workers; w++ {
				wg.Add(1)
				go func(w int) {
					defer wg.Done()
					run(w, len(g)*w/workers, len(g)*(w+1)/workers)
				}(w)
			}
			wg.Wait()
		}
		for _, local := range localsA {
			if local != nil {
				avxAddAccum(aGrad, local)
				cpuRelease(local)
			}
		}
		for _, local := range localsB {
			if local != nil {
				avxAddAccum(bGrad, local)
				cpuRelease(local)
			}
		}
	})
}
