package autograd

import (
	"math"
	"sync"

	"github.com/yh2237/gograd/tensor"
)

const (
	cpuFlashBr = 64
	cpuFlashBc = 128
)

var cpuFlashLockPool sync.Pool

func cpuFlashAcquireLocks(n int) []sync.Mutex {
	if n <= 0 {
		return nil
	}
	if v := cpuFlashLockPool.Get(); v != nil {
		locks := v.([]sync.Mutex)
		if cap(locks) >= n {
			return locks[:n]
		}
	}
	return make([]sync.Mutex, n)
}

func cpuFlashReleaseLocks(locks []sync.Mutex) {
	c := cap(locks)
	if c == 0 || c > 1024 {
		return
	}
	clear(locks[:c])
	cpuFlashLockPool.Put(locks[:c])
}

type cpuFlashMask struct {
	data   []float32
	idx    broadcastIndex
	last   int
	causal bool
	offset int
	qLen   int
}

func cpuFlashCausalRow(sr []float32, kStart, row, qLen, offset int) {
	if len(sr) == 0 || qLen <= 0 {
		return
	}
	start := (row % qLen) + offset - kStart + 1
	if start < 0 {
		start = 0
	}
	ninf := float32(math.Inf(-1))
	for j := start; j < len(sr); j++ {
		sr[j] = ninf
	}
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

func cpuFlashPackForward(kd, vd []float32, batchHeads, kvSeq, depth, valDim, kTiles int) ([]*tensor.PackedB, []*tensor.PackedB) {
	packedKT := make([]*tensor.PackedB, batchHeads*kTiles)
	packedV := make([]*tensor.PackedB, batchHeads*kTiles)
	for bh := 0; bh < batchHeads; bh++ {
		kHead := kd[bh*kvSeq*depth : (bh+1)*kvSeq*depth]
		vHead := vd[bh*kvSeq*valDim : (bh+1)*kvSeq*valDim]
		for kt := 0; kt < kTiles; kt++ {
			kStart := kt * cpuFlashBc
			kEnd := min(kStart+cpuFlashBc, kvSeq)
			idx := bh*kTiles + kt
			packedKT[idx] = tensor.PackB(kHead[kStart*depth:kEnd*depth], kEnd-kStart, depth, true)
			packedV[idx] = tensor.PackB(vHead[kStart*valDim:kEnd*valDim], valDim, kEnd-kStart, false)
		}
	}
	return packedKT, packedV
}

func cpuFlashPackBackward(kd, vd []float32, batchHeads, kvSeq, depth, valDim, kTiles int, packedKT []*tensor.PackedB, needQ, needK bool) ([]*tensor.PackedB, []*tensor.PackedB, []*tensor.PackedB) {
	reuseK := len(packedKT) == batchHeads*kTiles
	if !reuseK {
		packedKT = make([]*tensor.PackedB, batchHeads*kTiles)
	}
	var packedVT, packedK []*tensor.PackedB
	if needQ || needK {
		packedVT = make([]*tensor.PackedB, batchHeads*kTiles)
	}
	if needQ {
		packedK = make([]*tensor.PackedB, batchHeads*kTiles)
	}
	for bh := 0; bh < batchHeads; bh++ {
		kHead := kd[bh*kvSeq*depth : (bh+1)*kvSeq*depth]
		vHead := vd[bh*kvSeq*valDim : (bh+1)*kvSeq*valDim]
		for kt := 0; kt < kTiles; kt++ {
			kStart := kt * cpuFlashBc
			kEnd := min(kStart+cpuFlashBc, kvSeq)
			idx := bh*kTiles + kt
			kTile := kHead[kStart*depth : kEnd*depth]
			if !reuseK || packedKT[idx] == nil {
				packedKT[idx] = tensor.PackB(kTile, kEnd-kStart, depth, true)
			}
			if needQ || needK {
				packedVT[idx] = tensor.PackB(vHead[kStart*valDim:kEnd*valDim], kEnd-kStart, valDim, true)
			}
			if needQ {
				packedK[idx] = tensor.PackB(kTile, depth, kEnd-kStart, false)
			}
		}
	}
	return packedKT, packedVT, packedK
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
		} else if fullRow {
			mb := mask.idx.at(rowBase+r)*keyLen + kStart
			for j := 0; j < kCols; j++ {
				kr := kHead[(kStart+j)*depth : (kStart+j+1)*depth]
				sr[j] = cpuFlashDot(qr, kr)*scale + mask.data[mb+j]
			}
		} else {
			mv := mask.data[mask.idx.at(rowBase+r)]
			for j := 0; j < kCols; j++ {
				kr := kHead[(kStart+j)*depth : (kStart+j+1)*depth]
				sr[j] = cpuFlashDot(qr, kr)*scale + mv
			}
		}
		if mask.causal {
			cpuFlashCausalRow(sr, kStart, rowBase+r, mask.qLen, mask.offset)
		}
	}
}

func cpuFlashTileScores(tile, qTile, kHead []float32, kStart, qRows, kCols, depth, keyLen int, scale float32, mask cpuFlashMask, rowBase int, useSGEMM bool, packedK *tensor.PackedB) {
	if useSGEMM {
		t := tile[:qRows*kCols]
		tensor.SGEMMPackedWorkers(false, qRows, kCols, depth, qTile, *packedK, t, false, 1)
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
		if mask.causal {
			for r := 0; r < qRows; r++ {
				cpuFlashCausalRow(t[r*kCols:(r+1)*kCols], kStart, rowBase+r, mask.qLen, mask.offset)
			}
		}
		return
	}
	cpuFlashScores(tile, kCols, qTile, kHead, kStart, qRows, kCols, depth, keyLen, scale, mask, rowBase)
}

func cpuTiledAttention(q, k, v, mask *Tensor, scale float32) *Tensor {
	return cpuTiledAttentionMode(q, k, v, mask, scale, false)
}

func cpuTiledAttentionMode(q, k, v, mask *Tensor, scale float32, causal bool) *Tensor {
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
	if causal && qSeq > kvSeq {
		panic("autograd: causal attention query length exceeds key length")
	}

	var fm cpuFlashMask
	var maskTensor *Tensor
	if causal {
		fm.causal = true
		fm.offset = kvSeq - qSeq
		fm.qLen = qSeq
	}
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
	batchHeads := batch * heads
	qTiles := (qSeq + cpuFlashBr - 1) / cpuFlashBr
	kTiles := (kvSeq + cpuFlashBc - 1) / cpuFlashBc
	tasks := batchHeads * qTiles
	work := cpuFlashBr * cpuFlashBc * max(1, depth+valDim)
	useSGEMM := useCPUAVX2 && depth >= 8 && valDim >= 8
	var packedKT, packedV []*tensor.PackedB
	if useSGEMM && tasks > 0 && kTiles > 0 {
		packedKT, packedV = cpuFlashPackForward(kd, vd, batchHeads, kvSeq, depth, valDim, kTiles)
	}
	if tasks > 0 {
		parallelForWork(tasks, work, func(startTask, endTask int) {
			var mRow [cpuFlashBr]float32
			var lRow [cpuFlashBr]float32
			tileBuf := cpuAllocUninit(cpuFlashBr * cpuFlashBc)
			defer cpuRelease(tileBuf)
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
				maxKey := kvSeq
				if causal {
					maxKey = min(kvSeq, qEnd+fm.offset)
				}
				for kt := 0; kt < kTiles; kt++ {
					kStart := kt * cpuFlashBc
					if kStart >= maxKey {
						break
					}
					kEnd := min(kStart+cpuFlashBc, kvSeq)
					kCols := kEnd - kStart
					idx := bh*kTiles + kt
					var packedK *tensor.PackedB
					if useSGEMM {
						packedK = packedKT[idx]
					}
					cpuFlashTileScores(tileBuf, qTile, kHead, kStart, qRows, kCols, depth, kvSeq, scale, fm, bh*qSeq+qStart, useSGEMM, packedK)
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
						tensor.SGEMMPackedWorkers(false, qRows, valDim, kCols, tile, *packedV[idx], outTile, true, 1)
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
		var kvLocks []sync.Mutex
		if (needK || needV) && kTiles > 0 {
			kvLocks = cpuFlashAcquireLocks(batchHeads * kTiles)
			defer cpuFlashReleaseLocks(kvLocks)
		}
		var bwdKT, packedVT, packedK []*tensor.PackedB
		if useSGEMM && tasks > 0 && kTiles > 0 {
			bwdKT, packedVT, packedK = cpuFlashPackBackward(kd, vd, batchHeads, kvSeq, depth, valDim, kTiles, packedKT, needQ, needK)
		}

		if tasks > 0 {
			parallelForWork(tasks, dWork, func(startTask, endTask int) {
				tileBuf := cpuAllocUninit(cpuFlashBr * cpuFlashBc)
				defer cpuRelease(tileBuf)
				var auxBuf, prodBuf []float32
				if useSGEMM {
					if needQ || needK {
						auxBuf = cpuAllocUninit(cpuFlashBr * cpuFlashBc)
						defer cpuRelease(auxBuf)
					}
					if needK || needV {
						prodBuf = cpuAllocUninit(cpuFlashBc * max(depth, valDim))
						defer cpuRelease(prodBuf)
					}
				}
				for task := startTask; task < endTask; task++ {
					bh := task / qTiles
					qt := task % qTiles
					qStart := qt * cpuFlashBr
					qEnd := min(qStart+cpuFlashBr, qSeq)
					qRows := qEnd - qStart
					qTile := qd[(bh*qSeq+qStart)*depth : (bh*qSeq+qEnd)*depth]
					gTile := g[(bh*qSeq+qStart)*valDim : (bh*qSeq+qEnd)*valDim]
					var dqTile []float32
					if needQ {
						dqTile = dq[(bh*qSeq+qStart)*depth : (bh*qSeq+qEnd)*depth]
					}
					var packedQ, packedG *tensor.PackedB
					if useSGEMM && kTiles > 0 {
						if needK {
							packedQ = tensor.PackB(qTile, depth, qRows, false)
						}
						if needV {
							packedG = tensor.PackB(gTile, valDim, qRows, false)
						}
					}
					kHead := kd[bh*kvSeq*depth : (bh+1)*kvSeq*depth]
					vHead := vd[bh*kvSeq*valDim : (bh+1)*kvSeq*valDim]
					maxKey := kvSeq
					if causal {
						maxKey = min(kvSeq, qEnd+fm.offset)
					}
					for kt := 0; kt < kTiles; kt++ {
						kStart := kt * cpuFlashBc
						if kStart >= maxKey {
							break
						}
						kEnd := min(kStart+cpuFlashBc, kvSeq)
						kCols := kEnd - kStart
						idx := bh*kTiles + kt
						var packedPK *tensor.PackedB
						if useSGEMM {
							packedPK = bwdKT[idx]
						}
						cpuFlashTileScores(tileBuf, qTile, kHead, kStart, qRows, kCols, depth, kvSeq, scale, fm, bh*qSeq+qStart, useSGEMM, packedPK)
						tile := tileBuf[:qRows*kCols]
						for r0 := 0; r0 < qRows; r0++ {
							srow := tile[r0*kCols : (r0+1)*kCols]
							cpuFlashExpSubMax(srow, srow, logSum[bh*qSeq+qStart+r0])
						}
						var dkTile, dvTile []float32
						if needK {
							dkTile = dk[(bh*kvSeq+kStart)*depth : (bh*kvSeq+kEnd)*depth]
						}
						if needV {
							dvTile = dv[(bh*kvSeq+kStart)*valDim : (bh*kvSeq+kEnd)*valDim]
						}
						var lockIdx int
						if needK || needV {
							lockIdx = idx
						}
						if useSGEMM {
							var aux []float32
							if needQ || needK {
								aux = auxBuf[:qRows*kCols]
								tensor.SGEMMPackedWorkers(false, qRows, kCols, valDim, gTile, *packedVT[idx], aux, false, 1)
								for r0 := 0; r0 < qRows; r0++ {
									row := bh*qSeq + qStart + r0
									deltaI := delta[row]
									srow := tile[r0*kCols : (r0+1)*kCols]
									arow := aux[r0*kCols : (r0+1)*kCols]
									for j := 0; j < kCols; j++ {
										arow[j] = srow[j] * (arow[j] - deltaI) * scale
									}
								}
							}
							if needQ {
								tensor.SGEMMPackedWorkers(false, qRows, depth, kCols, aux, *packedK[idx], dqTile, true, 1)
							}
							if needK {
								prod := prodBuf[:kCols*depth]
								tensor.SGEMMPackedWorkers(true, kCols, depth, qRows, aux, *packedQ, prod, false, 1)
								kvLocks[lockIdx].Lock()
								avxAddAccum(dkTile, prod)
								kvLocks[lockIdx].Unlock()
							}
							if needV {
								prod := prodBuf[:kCols*valDim]
								tensor.SGEMMPackedWorkers(true, kCols, valDim, qRows, tile, *packedG, prod, false, 1)
								kvLocks[lockIdx].Lock()
								avxAddAccum(dvTile, prod)
								kvLocks[lockIdx].Unlock()
							}
						} else {
							if needK || needV {
								kvLocks[lockIdx].Lock()
							}
							for r0 := 0; r0 < qRows; r0++ {
								row := bh*qSeq + qStart + r0
								srow := tile[r0*kCols : (r0+1)*kCols]
								gRow := gTile[r0*valDim : (r0+1)*valDim]
								qRow := qTile[r0*depth : (r0+1)*depth]
								deltaI := delta[row]
								var dqRow []float32
								if needQ {
									dqRow = dqTile[r0*depth : (r0+1)*depth]
								}
								for j := 0; j < kCols; j++ {
									p := srow[j]
									if p == 0 {
										continue
									}
									var dS float32
									if needQ || needK {
										vRow := vHead[(kStart+j)*valDim : (kStart+j+1)*valDim]
										dS = p * (cpuFlashDot(gRow, vRow) - deltaI) * scale
									}
									if needQ && dS != 0 {
										kRow := kHead[(kStart+j)*depth : (kStart+j+1)*depth]
										cpuFlashAxpy(dqRow, kRow, dS)
									}
									if needK && dS != 0 {
										dkRow := dkTile[j*depth : (j+1)*depth]
										cpuFlashAxpy(dkRow, qRow, dS)
									}
									if needV {
										dvRow := dvTile[j*valDim : (j+1)*valDim]
										cpuFlashAxpy(dvRow, gRow, p)
									}
								}
							}
							if needK || needV {
								kvLocks[lockIdx].Unlock()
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
