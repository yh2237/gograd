package autograd

import (
	"math"

	"github.com/yh2237/gograd/tensor"
)

const (
	cpuFlashBr = 32
	cpuFlashBc = 64
)

type cpuFlashMask struct {
	data []float32
	idx  broadcastIndex
	last int
}

func cpuFlashDot(a, b []float32) float32 {
	n := len(a)
	var sum float32
	i := 0
	if useCPUAVX2 && n >= 8 {
		sum = dotAVX(&a[0], &b[0], n)
		i = n &^ 7
	}
	for ; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum
}

func cpuFlashAxpy(dst, src []float32, alpha float32) {
	n := len(src)
	i := 0
	if useCPUAVX2 && n >= 8 {
		axpyAVX(&dst[0], &src[0], n, alpha)
		i = n &^ 7
	}
	for ; i < n; i++ {
		dst[i] += alpha * src[i]
	}
}

func cpuFlashScale(dst, src []float32, alpha float32) {
	n := len(src)
	i := 0
	if useCPUAVX2 && n >= 8 {
		scaleAVX(&dst[0], &src[0], n, alpha)
		i = n &^ 7
	}
	for ; i < n; i++ {
		dst[i] = alpha * src[i]
	}
}

func cpuFlashMulAB(c, a, b []float32, m, n, k int) {
	for row := 0; row < m; row += 4 {
		rows := min(4, m-row)
		tensor.SGEMMOpWorkers(c[row*n:(row+rows)*n], a[row*k:(row+rows)*k], b, rows, n, k, false, false, 1)
	}
}

func cpuFlashMulATB(c, a, b []float32, m, n, k int) {
	for row := 0; row < m; row += 4 {
		rows := min(4, m-row)
		tensor.SGEMMOpWorkers(c[row*n:(row+rows)*n], a[row*k:(row+rows)*k], b, rows, n, k, false, true, 1)
	}
}

func cpuFlashTranspose(dst, src []float32, rows, cols int) {
	if useCPUAVX2 && rows%8 == 0 && cols%8 == 0 {
		for r := 0; r < rows; r += 8 {
			for c := 0; c < cols; c += 8 {
				transpose8x8AVX(&dst[c*rows+r], &src[r*cols+c], rows, cols)
			}
		}
		return
	}
	for r := 0; r < rows; r++ {
		row := src[r*cols : (r+1)*cols]
		for c := 0; c < cols; c++ {
			dst[c*rows+r] = row[c]
		}
	}
}

func cpuFlashMax(a []float32) float32 {
	mx := float32(math.Inf(-1))
	i := 0
	if useCPUAVX2 && len(a) >= 8 {
		mx = maxAVX(&a[0], len(a))
		i = len(a) &^ 7
	}
	for ; i < len(a); i++ {
		if a[i] > mx {
			mx = a[i]
		}
	}
	return mx
}

func cpuFlashExpSubMax(dst, src []float32, m float32) float32 {
	n := len(src)
	var sum float32
	i := 0
	if useCPUAVX2 && n >= 8 && !math.IsNaN(float64(m)) && !math.IsInf(float64(m), 0) {
		sum = expSubMaxAVX(&dst[0], &src[0], n, m)
		i = n &^ 7
	}
	for ; i < n; i++ {
		e := float32(math.Exp(float64(src[i] - m)))
		dst[i] = e
		sum += e
	}
	return sum
}

func cpuFlashScores(dst []float32, stride int, qTile, kHead []float32, kStart, qRows, kCols, depth, keyLen int, scale float32, mask cpuFlashMask, rowBase int) {
	masked := mask.data != nil
	fullRow := masked && mask.last == keyLen
	for r := 0; r < qRows; r++ {
		qr := qTile[r*depth : (r+1)*depth]
		sr := dst[r*stride : r*stride+kCols]
		if !masked {
			for j := 0; j < kCols; j++ {
				kr := kHead[(kStart+j)*depth : (kStart+j+1)*depth]
				sr[j] = cpuFlashDot(qr, kr) * scale
			}
			continue
		}
		mb := mask.idx.at(rowBase + r)
		if fullRow {
			mb = mb*keyLen + kStart
			for j := 0; j < kCols; j++ {
				kr := kHead[(kStart+j)*depth : (kStart+j+1)*depth]
				sr[j] = cpuFlashDot(qr, kr)*scale + mask.data[mb+j]
			}
		} else {
			mv := mask.data[mb]
			for j := 0; j < kCols; j++ {
				kr := kHead[(kStart+j)*depth : (kStart+j+1)*depth]
				sr[j] = cpuFlashDot(qr, kr)*scale + mv
			}
		}
	}
}

func cpuFlashTileScores(tile, qTile, kHead []float32, kStart, qRows, kCols, depth, keyLen int, scale float32, mask cpuFlashMask, rowBase int, useSGEMM bool) {
	if useSGEMM {
		kTile := kHead[kStart*depth : (kStart+kCols)*depth]
		t := tile[:qRows*kCols]
		cpuFlashMulATB(t, qTile, kTile, qRows, kCols, depth)
		cpuFlashScale(t, t, scale)
		if mask.data != nil {
			fullRow := mask.last == keyLen
			for r := 0; r < qRows; r++ {
				sr := t[r*kCols : (r+1)*kCols]
				mb := mask.idx.at(rowBase + r)
				if fullRow {
					mb = mb*keyLen + kStart
					avxAddAccum(sr, mask.data[mb:mb+kCols])
				} else {
					mv := mask.data[mb]
					for j := range sr {
						sr[j] += mv
					}
				}
			}
		}
		return
	}
	cpuFlashScores(tile, kCols, qTile, kHead, kStart, qRows, kCols, depth, keyLen, scale, mask, rowBase)
}

func cpuTiledAttention(q, k, v, mask *Tensor, scale float32) *Tensor {
	if q == nil || k == nil || v == nil {
		panic("autograd: attention requires non-nil inputs")
	}
	if q.Device != tensor.CPU || k.Device != tensor.CPU || v.Device != tensor.CPU {
		panic("autograd: cpuTiledAttention requires CPU tensors")
	}
	if mask != nil && mask.RequiresGrad {
		panic("autograd: cpuTiledAttention requires a non-gradient mask")
	}
	same(q, k, v, mask)
	q, k, v = q.Contiguous(), k.Contiguous(), v.Contiguous()
	if len(q.Shape) != 4 || len(k.Shape) != 4 || len(v.Shape) != 4 {
		panic("autograd: tiled attention expects rank-4 tensors")
	}
	batch, heads, qSeq, depth := q.Shape[0], q.Shape[1], q.Shape[2], q.Shape[3]
	kvSeq := k.Shape[2]
	valDim := v.Shape[3]
	if k.Shape[0] != batch || k.Shape[1] != heads || k.Shape[3] != depth || v.Shape[0] != batch || v.Shape[1] != heads || v.Shape[2] != kvSeq {
		panic("autograd: tiled attention shape mismatch")
	}

	var fm cpuFlashMask
	var maskTensor *Tensor
	if mask != nil {
		maskShape := mask.Shape
		scoreShape := []int{batch, heads, qSeq, kvSeq}
		if len(maskShape) > len(scoreShape) {
			panic("autograd: attention mask rank")
		}
		pad := len(scoreShape) - len(maskShape)
		for i, d := range maskShape {
			want := scoreShape[i+pad]
			if d != 1 && d != want {
				panic("autograd: attention mask shape")
			}
		}
		maskTensor = mask.Contiguous()
		fm.data = maskTensor.Data
		if len(maskShape) == 0 {
			fm.last = 1
			fm.idx = makeBroadcastIndex(scoreShape[:3], nil)
		} else {
			fm.last = maskShape[len(maskShape)-1]
			fm.idx = makeBroadcastIndex(scoreShape[:3], maskShape[:len(maskShape)-1])
		}
	}

	rows := batch * heads * qSeq
	outShape := []int{batch, heads, qSeq, valDim}
	out := cpuAllocUninit(rows * valDim)
	logSum := cpuAllocUninit(rows)
	qd, kd, vd := q.Data, k.Data, v.Data
	qTiles := (qSeq + cpuFlashBr - 1) / cpuFlashBr
	tasks := batch * heads * qTiles
	work := cpuFlashBr * cpuFlashBc * max(1, depth+valDim)
	useSGEMM := useCPUAVX2 && depth >= 8 && valDim >= 8
	if tasks > 0 {
		parallelForWork(tasks, work, func(startTask, endTask int) {
			var mRow [cpuFlashBr]float32
			var lRow [cpuFlashBr]float32
			tileBuf := cpuAllocUninit(cpuFlashBr * cpuFlashBc)
			defer cpuRelease(tileBuf)
			var pvBuf []float32
			if useSGEMM {
				pvBuf = cpuAllocUninit(cpuFlashBr * valDim)
				defer cpuRelease(pvBuf)
			}
			for task := startTask; task < endTask; task++ {
				bh := task / qTiles
				qt := task % qTiles
				qStart := qt * cpuFlashBr
				qEnd := min(qStart+cpuFlashBr, qSeq)
				qRows := qEnd - qStart
				qTile := qd[(bh*qSeq+qStart)*depth : (bh*qSeq+qEnd)*depth]
				outTile := out[(bh*qSeq+qStart)*valDim : (bh*qSeq+qEnd)*valDim]
				clear(outTile)
				for r := 0; r < qRows; r++ {
					mRow[r] = float32(math.Inf(-1))
					lRow[r] = 0
				}
				kHead := kd[bh*kvSeq*depth : (bh+1)*kvSeq*depth]
				vHead := vd[bh*kvSeq*valDim : (bh+1)*kvSeq*valDim]
				for kStart := 0; kStart < kvSeq; kStart += cpuFlashBc {
					kEnd := min(kStart+cpuFlashBc, kvSeq)
					kCols := kEnd - kStart
					cpuFlashTileScores(tileBuf, qTile, kHead, kStart, qRows, kCols, depth, kvSeq, scale, fm, bh*qSeq+qStart, useSGEMM)
					tile := tileBuf[:qRows*kCols]
					for r := 0; r < qRows; r++ {
						srow := tile[r*kCols : (r+1)*kCols]
						mTile := cpuFlashMax(srow)
						oldM := mRow[r]
						newM := oldM
						if mTile > newM {
							newM = mTile
						}
						alpha := float32(math.Exp(float64(oldM - newM)))
						sum := cpuFlashExpSubMax(srow, srow, newM)
						lRow[r] = lRow[r]*alpha + sum
						mRow[r] = newM
						outRow := outTile[r*valDim : (r+1)*valDim]
						if alpha != 1 {
							cpuFlashScale(outRow, outRow, alpha)
						}
					}
					if useSGEMM {
						pv := pvBuf[:qRows*valDim]
						vTile := vHead[kStart*valDim : kEnd*valDim]
						cpuFlashMulAB(pv, tile, vTile, qRows, valDim, kCols)
						for r := 0; r < qRows; r++ {
							cpuFlashAxpy(outTile[r*valDim:(r+1)*valDim], pv[r*valDim:(r+1)*valDim], 1)
						}
					} else {
						for r := 0; r < qRows; r++ {
							outRow := outTile[r*valDim : (r+1)*valDim]
							srow := tile[r*kCols : (r+1)*kCols]
							for j := 0; j < kCols; j++ {
								p := srow[j]
								if p != 0 {
									cpuFlashAxpy(outRow, vHead[(kStart+j)*valDim:(kStart+j+1)*valDim], p)
								}
							}
						}
					}
				}
				for r := 0; r < qRows; r++ {
					sum := lRow[r]
					qi := bh*qSeq + qStart + r
					if sum != 0 {
						logSum[qi] = mRow[r] + float32(math.Log(float64(sum)))
						outRow := outTile[r*valDim : (r+1)*valDim]
						cpuFlashScale(outRow, outRow, 1/sum)
					} else {
						logSum[qi] = float32(math.Inf(-1))
					}
				}
			}
		})
	}

	parents := []*Tensor{q, k, v}
	if maskTensor != nil {
		parents = append(parents, maskTensor)
	}
	r := result(out, outShape, parents, func(g []float32) {
		needQ, needK, needV := q.RequiresGrad, k.RequiresGrad, v.RequiresGrad
		if !needQ && !needK && !needV {
			return
		}
		var delta []float32
		if rows > 0 {
			delta = cpuAllocUninit(rows)
			defer cpuRelease(delta)
			parallelForWork(rows, valDim, func(startRow, endRow int) {
				for row := startRow; row < endRow; row++ {
					base := row * valDim
					delta[row] = cpuFlashDot(g[base:base+valDim], out[base:base+valDim])
				}
			})
		}
		var dq, dk, dv []float32
		if needQ {
			dq = cpuAlloc(len(qd))
		}
		if needK {
			dk = cpuAlloc(len(kd))
		}
		if needV {
			dv = cpuAlloc(len(vd))
		}
		dWork := cpuFlashBr * cpuFlashBc * max(1, depth+valDim)

		if needQ && tasks > 0 {
			parallelForWork(tasks, dWork, func(startTask, endTask int) {
				tileBuf := cpuAllocUninit(cpuFlashBr * cpuFlashBc)
				defer cpuRelease(tileBuf)
				var auxBuf, prodBuf []float32
				if useSGEMM {
					auxBuf = cpuAllocUninit(cpuFlashBr * cpuFlashBc)
					defer cpuRelease(auxBuf)
					prodBuf = cpuAllocUninit(cpuFlashBr * max(depth, valDim))
					defer cpuRelease(prodBuf)
				}
				for task := startTask; task < endTask; task++ {
					bh := task / qTiles
					qt := task % qTiles
					qStart := qt * cpuFlashBr
					qEnd := min(qStart+cpuFlashBr, qSeq)
					qRows := qEnd - qStart
					qTile := qd[(bh*qSeq+qStart)*depth : (bh*qSeq+qEnd)*depth]
					dqTile := dq[(bh*qSeq+qStart)*depth : (bh*qSeq+qEnd)*depth]
					gTile := g[(bh*qSeq+qStart)*valDim : (bh*qSeq+qEnd)*valDim]
					kHead := kd[bh*kvSeq*depth : (bh+1)*kvSeq*depth]
					vHead := vd[bh*kvSeq*valDim : (bh+1)*kvSeq*valDim]
					for kStart := 0; kStart < kvSeq; kStart += cpuFlashBc {
						kEnd := min(kStart+cpuFlashBc, kvSeq)
						kCols := kEnd - kStart
						cpuFlashTileScores(tileBuf, qTile, kHead, kStart, qRows, kCols, depth, kvSeq, scale, fm, bh*qSeq+qStart, useSGEMM)
						tile := tileBuf[:qRows*kCols]
						for r0 := 0; r0 < qRows; r0++ {
							srow := tile[r0*kCols : (r0+1)*kCols]
							cpuFlashExpSubMax(srow, srow, logSum[bh*qSeq+qStart+r0])
						}
						if useSGEMM {
							aux := auxBuf[:qRows*kCols]
							vTile := vHead[kStart*valDim : kEnd*valDim]
							cpuFlashMulATB(aux, gTile, vTile, qRows, kCols, valDim)
							for r0 := 0; r0 < qRows; r0++ {
								row := bh*qSeq + qStart + r0
								deltaI := delta[row]
								srow := tile[r0*kCols : (r0+1)*kCols]
								arow := aux[r0*kCols : (r0+1)*kCols]
								for j := 0; j < kCols; j++ {
									arow[j] = srow[j] * (arow[j] - deltaI) * scale
								}
							}
							prod := prodBuf[:qRows*depth]
							kTile := kHead[kStart*depth : kEnd*depth]
							cpuFlashMulAB(prod, aux, kTile, qRows, depth, kCols)
							avxAddAccum(dqTile, prod)
						} else {
							for r0 := 0; r0 < qRows; r0++ {
								srow := tile[r0*kCols : (r0+1)*kCols]
								row := bh*qSeq + qStart + r0
								gRow := gTile[r0*valDim : (r0+1)*valDim]
								deltaI := delta[row]
								dqRow := dqTile[r0*depth : (r0+1)*depth]
								for j := 0; j < kCols; j++ {
									p := srow[j]
									if p == 0 {
										continue
									}
									vRow := vHead[(kStart+j)*valDim : (kStart+j+1)*valDim]
									dS := p * (cpuFlashDot(gRow, vRow) - deltaI) * scale
									if dS != 0 {
										kRow := kHead[(kStart+j)*depth : (kStart+j+1)*depth]
										cpuFlashAxpy(dqRow, kRow, dS)
									}
								}
							}
						}
					}
				}
			})
		}

		if (needK || needV) && kvSeq > 0 && batch*heads > 0 {
			kTiles := (kvSeq + cpuFlashBc - 1) / cpuFlashBc
			kvTasks := batch * heads * kTiles
			parallelForWork(kvTasks, dWork, func(startTask, endTask int) {
				tileBuf := cpuAllocUninit(cpuFlashBr * cpuFlashBc)
				defer cpuRelease(tileBuf)
				var auxBuf, prodBuf, transBuf []float32
				if useSGEMM {
					auxBuf = cpuAllocUninit(cpuFlashBr * cpuFlashBc)
					defer cpuRelease(auxBuf)
					prodBuf = cpuAllocUninit(cpuFlashBc * max(depth, valDim))
					defer cpuRelease(prodBuf)
					transBuf = cpuAllocUninit(cpuFlashBr * cpuFlashBc)
					defer cpuRelease(transBuf)
				}
				for task := startTask; task < endTask; task++ {
					bh := task / kTiles
					kt := task % kTiles
					kStart := kt * cpuFlashBc
					kEnd := min(kStart+cpuFlashBc, kvSeq)
					kCols := kEnd - kStart
					kHead := kd[bh*kvSeq*depth : (bh+1)*kvSeq*depth]
					vHead := vd[bh*kvSeq*valDim : (bh+1)*kvSeq*valDim]
					var dkTile, dvTile []float32
					if needK {
						dkTile = dk[(bh*kvSeq+kStart)*depth : (bh*kvSeq+kEnd)*depth]
					}
					if needV {
						dvTile = dv[(bh*kvSeq+kStart)*valDim : (bh*kvSeq+kEnd)*valDim]
					}
					for qt := 0; qt < qTiles; qt++ {
						qStart := qt * cpuFlashBr
						qEnd := min(qStart+cpuFlashBr, qSeq)
						qRows := qEnd - qStart
						qTile := qd[(bh*qSeq+qStart)*depth : (bh*qSeq+qEnd)*depth]
						gTile := g[(bh*qSeq+qStart)*valDim : (bh*qSeq+qEnd)*valDim]
						cpuFlashTileScores(tileBuf, qTile, kHead, kStart, qRows, kCols, depth, kvSeq, scale, fm, bh*qSeq+qStart, useSGEMM)
						tile := tileBuf[:qRows*kCols]
						for r0 := 0; r0 < qRows; r0++ {
							srow := tile[r0*kCols : (r0+1)*kCols]
							cpuFlashExpSubMax(srow, srow, logSum[bh*qSeq+qStart+r0])
						}
						if useSGEMM {
							if needK {
								aux := auxBuf[:qRows*kCols]
								vTile := vHead[kStart*valDim : kEnd*valDim]
								cpuFlashMulATB(aux, gTile, vTile, qRows, kCols, valDim)
								for r0 := 0; r0 < qRows; r0++ {
									row := bh*qSeq + qStart + r0
									deltaI := delta[row]
									srow := tile[r0*kCols : (r0+1)*kCols]
									arow := aux[r0*kCols : (r0+1)*kCols]
									for j := 0; j < kCols; j++ {
										arow[j] = srow[j] * (arow[j] - deltaI) * scale
									}
								}
								prod := prodBuf[:kCols*depth]
								cpuFlashTranspose(transBuf[:kCols*qRows], aux, qRows, kCols)
								cpuFlashMulAB(prod, transBuf[:kCols*qRows], qTile, kCols, depth, qRows)
								avxAddAccum(dkTile, prod)
							}
							if needV {
								prod := prodBuf[:kCols*valDim]
								cpuFlashTranspose(transBuf[:kCols*qRows], tile, qRows, kCols)
								cpuFlashMulAB(prod, transBuf[:kCols*qRows], gTile, kCols, valDim, qRows)
								avxAddAccum(dvTile, prod)
							}
						} else {
							for j := 0; j < kCols; j++ {
								var dkRow, dvRow []float32
								if needK {
									dkRow = dkTile[j*depth : (j+1)*depth]
								}
								if needV {
									dvRow = dvTile[j*valDim : (j+1)*valDim]
								}
								var vRow []float32
								if needK {
									vRow = vHead[(kStart+j)*valDim : (kStart+j+1)*valDim]
								}
								for r0 := 0; r0 < qRows; r0++ {
									p := tile[r0*kCols+j]
									if p == 0 {
										continue
									}
									gRow := gTile[r0*valDim : (r0+1)*valDim]
									if needK {
										qRow := qTile[r0*depth : (r0+1)*depth]
										dS := p * (cpuFlashDot(gRow, vRow) - delta[bh*qSeq+qStart+r0]) * scale
										if dS != 0 {
											cpuFlashAxpy(dkRow, qRow, dS)
										}
									}
									if needV {
										cpuFlashAxpy(dvRow, gRow, p)
									}
								}
							}
						}
					}
				}
			})
		}

		if needQ {
			q.addGradPooled(dq)
		}
		if needK {
			k.addGradPooled(dk)
		}
		if needV {
			v.addGradPooled(dv)
		}
	})
	if r.RequiresGrad {
		r.auxCPU = [][]float32{logSum}
	} else {
		cpuRelease(logSum)
	}
	return r
}
