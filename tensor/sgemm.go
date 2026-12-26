package tensor

import (
	"math/bits"
	"os"
	"runtime"
	"sync"
)

const maxSGEMMPoolSize = 1 << 26

var sgemmPools [81]sync.Pool

func sgemmPoolBucket(n int) (int, int) {
	if n <= 64 {
		return 0, 64
	}
	shift := bits.Len(uint(n - 1))
	base := 1 << (shift - 1)
	step := 1 << (shift - 3)
	sub := (n - 1 - base) / step
	return 1 + (shift-7)*4 + sub, base + (sub+1)*step
}

// The 4x16 microkernel needs six loads per eight FMAs, one fewer per FMA than
// 8x8. Set the environment variable to 0 to keep the 4x8 fallback.
var use4x16 = useAVX2FMA && os.Getenv("GOGRAD_SGEMM_4X16") != "0"

var packTransB8 func(dst, src *float32, k int)

// sgemmTile reports the microkernel block size.
func sgemmTile() (mr, nr int) {
	if !useAVX2FMA {
		return 4, 4
	}
	if use4x16 {
		return 6, 16
	}
	return 4, 8
}

type PackedB struct {
	data []float32
	n, k int
	nr   int
}

func packBPlane(panel, b []float32, n, k, column, width, nr int, transB bool) {
	if k == 0 {
		return
	}
	if transB {
		if useAVX2FMA && nr == 16 && width == 16 {
			packTransB16AVX(&panel[0], &b[column*k], k)
			return
		}
		if useAVX2FMA && packTransB8 != nil && nr == 8 && width == 8 {
			packTransB8(&panel[0], &b[column*k], k)
			return
		}
		for depth := 0; depth < k; depth++ {
			for offset := 0; offset < width; offset++ {
				panel[depth*nr+offset] = b[(column+offset)*k+depth]
			}
		}
		return
	}
	if useAVX2FMA && nr == 16 && width == 16 {
		for depth := 0; depth < k; depth++ {
			*(*[16]float32)(panel[depth*nr:]) = *(*[16]float32)(b[depth*n+column:])
		}
		return
	}
	for depth := 0; depth < k; depth++ {
		copy(panel[depth*nr:depth*nr+width], b[depth*n+column:depth*n+column+width])
	}
}

func PackB(b []float32, n, k int, transB bool) *PackedB {
	if n < 0 || k < 0 || len(b) != n*k {
		panic("tensor: SGEMM shape mismatch")
	}
	_, nr := sgemmTile()
	groups := (n + nr - 1) / nr
	packed := &PackedB{data: make([]float32, groups*k*nr), n: n, k: k, nr: nr}
	for group := 0; group < groups; group++ {
		column := group * nr
		width := min(n-column, nr)
		panel := packed.data[group*k*nr : (group+1)*k*nr]
		packBPlane(panel, b, n, k, column, width, nr, transB)
	}
	return packed
}

func SGEMMPacked(c, a []float32, b *PackedB, m, maxWorkers int) {
	if b == nil {
		panic("tensor: SGEMM shape mismatch")
	}
	sgemmOpWorkers(c, a, nil, m, b.n, b.k, false, false, false, maxWorkers, b)
}

func SGEMMPackedWorkers(transA bool, m, n, k int, a []float32, b PackedB, c []float32, add bool, maxWorkers int) {
	sgemmOpWorkers(c, a, nil, m, n, k, transA, false, add, maxWorkers, &b)
}

func sgemmBuffer(n int) []float32 {
	if n <= 0 {
		return make([]float32, 0)
	}
	if n > maxSGEMMPoolSize {
		return make([]float32, n)
	}
	idx, size := sgemmPoolBucket(n)
	if v := sgemmPools[idx].Get(); v != nil {
		return v.([]float32)[:n]
	}
	return make([]float32, n, size)
}
func releaseSGEMMBuffer(v []float32) {
	c := cap(v)
	if c == 0 || c > maxSGEMMPoolSize {
		return
	}
	idx, size := sgemmPoolBucket(c)
	if c != size {
		return
	}
	sgemmPools[idx].Put(v[:size])
}

// SGEMM computes C = A*B for contiguous row-major matrices.
func SGEMM(c, a, b []float32, m, n, k int) {
	SGEMMOp(c, a, b, m, n, k, false, false)
}

// SGEMMOp computes C = op(A)*op(B), with row-major stored operands.
// transA stores A as k-by-m; transB stores B as n-by-k.
func SGEMMOp(c, a, b []float32, m, n, k int, transA, transB bool) {
	SGEMMOpWorkers(c, a, b, m, n, k, transA, transB, runtime.GOMAXPROCS(0))
}

// SGEMMOpWorkers caps internal row parallelism, useful when independent batch
// matrices are already processed by outer workers.
func SGEMMOpWorkers(c, a, b []float32, m, n, k int, transA, transB bool, maxWorkers int) {
	sgemmOpWorkers(c, a, b, m, n, k, transA, transB, false, maxWorkers, nil)
}

const sgemmSmallDim = 8

func sgemmSmall(c, a, b []float32, m, n, k int, transA, transB, add bool) {
	aRow, aDepth := k, 1
	bDepth, bCol := n, 1
	if transA {
		aRow, aDepth = 1, m
	}
	if transB {
		bDepth, bCol = 1, k
	}
	var out [sgemmSmallDim * sgemmSmallDim]float32
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			ai, bi := i*aRow, j*bCol
			var sum float32
			for d := 0; d < k; d++ {
				sum += a[ai] * b[bi]
				ai += aDepth
				bi += bDepth
			}
			if add {
				sum += c[i*n+j]
			}
			out[i*n+j] = sum
		}
	}
	copy(c, out[:m*n])
}

func sgemmWorkerLimit(maxWorkers int) int {
	if maxWorkers < 1 {
		return 1
	}
	if g := runtime.GOMAXPROCS(0); maxWorkers > g {
		return g
	}
	return maxWorkers
}

func sgemmOpWorkers(c, a, b []float32, m, n, k int, transA, transB, add bool, maxWorkers int, packed *PackedB) {
	if m < 0 || n < 0 || k < 0 || len(a) != m*k || len(c) != m*n {
		panic("tensor: SGEMM shape mismatch")
	}
	if packed == nil {
		if len(b) != k*n {
			panic("tensor: SGEMM shape mismatch")
		}
	} else {
		_, nr := sgemmTile()
		groups := (n + nr - 1) / nr
		if packed.n != n || packed.k != k || packed.nr != nr || len(packed.data) != groups*k*nr {
			panic("tensor: SGEMM shape mismatch")
		}
	}
	if m == 0 || n == 0 {
		return
	}
	if k == 0 {
		if !add {
			clear(c)
		}
		return
	}
	if packed == nil && max(m, n, k) <= sgemmSmallDim {
		sgemmSmall(c, a, b, m, n, k, transA, transB, add)
		return
	}
	if packed == nil && !transA && m <= 4 {
		if transB {
			sgemmSkinnyNT(c, a, b, m, n, k, add, maxWorkers)
		} else {
			sgemmSkinnyNN(c, a, b, m, n, k, add, maxWorkers)
		}
		return
	}
	// A short row block keeps enough tiles to spread over the workers when m is
	// small; tall matrices already have plenty.
	mc := 36
	if m <= 512 {
		mc = 18
	}
	if !use4x16 {
		mc = 32
		if m <= 512 {
			mc = 16
		}
	}
	const kc = 256
	mr, nr := sgemmTile()
	groups := (n + nr - 1) / nr
	var bp []float32
	if packed != nil {
		bp = packed.data
	} else {
		bp = sgemmBuffer(groups * k * nr)
		defer releaseSGEMMBuffer(bp)
		pack := func(g int) {
			j := g * nr
			width := min(n-j, nr)
			panel := bp[g*k*nr : (g+1)*k*nr]
			packBPlane(panel, b, n, k, j, width, nr, transB)
		}
		packWorkers := min(sgemmWorkerLimit(maxWorkers), groups)
		if packWorkers > 1 && groups*k*nr >= 16384 {
			var wg sync.WaitGroup
			wg.Add(packWorkers - 1)
			for w := 1; w < packWorkers; w++ {
				start, end := groups*w/packWorkers, groups*(w+1)/packWorkers
				go func(start, end int) {
					defer wg.Done()
					for g := start; g < end; g++ {
						pack(g)
					}
				}(start, end)
			}
			for g := 0; g < groups/packWorkers; g++ {
				pack(g)
			}
			wg.Wait()
		} else {
			for g := 0; g < groups; g++ {
				pack(g)
			}
		}
	}
	// 端の小さなブロックも、一時領域でAVXのカーネルを使う。余った行と列の結果は捨てる。
	process := func(row, gStart, gEnd int, ap []float32) {
		edge := ap[mc*kc : mc*kc+96]
		end := min(row+mc, m)
		for depth := 0; depth < k; depth += kc {
			nk := min(kc, k-depth)
			for i := row; i < end; i += mr {
				height := min(mr, end-i)
				panel := ap[(i-row)*kc : (i-row+mr)*kc]
				if transA {
					if height == 6 && mr == 6 {
						for d := 0; d < nk; d++ {
							*(*[6]float32)(panel[d*6:]) = *(*[6]float32)(a[(depth+d)*m+i:])
						}
					} else {
						for d := 0; d < nk; d++ {
							copy(panel[d*mr:d*mr+height], a[(depth+d)*m+i:(depth+d)*m+i+height])
						}
					}
				} else if height == 6 && mr == 6 {
					r0 := a[i*k+depth : i*k+depth+nk]
					r1 := a[(i+1)*k+depth : (i+1)*k+depth+nk]
					r2 := a[(i+2)*k+depth : (i+2)*k+depth+nk]
					r3 := a[(i+3)*k+depth : (i+3)*k+depth+nk]
					r4 := a[(i+4)*k+depth : (i+4)*k+depth+nk]
					r5 := a[(i+5)*k+depth : (i+5)*k+depth+nk]
					for d := 0; d < nk; d++ {
						p := panel[d*6 : d*6+6]
						p[0], p[1], p[2], p[3], p[4], p[5] = r0[d], r1[d], r2[d], r3[d], r4[d], r5[d]
					}
				} else {
					for r := 0; r < height; r++ {
						source := a[(i+r)*k+depth : (i+r)*k+depth+nk]
						for d, v := range source {
							panel[d*mr+r] = v
						}
					}
				}
			}
			for g := gStart; g < gEnd; g++ {
				j := g * nr
				width := min(n-j, nr)
				bb := bp[g*k*nr+depth*nr:]
				for i := row; i < end; i += mr {
					height := min(mr, end-i)
					aa := ap[(i-row)*kc:]
					if height == mr && width == nr {
						acc := add || depth != 0
						if use4x16 {
							kernel6x16AVX(&c[i*n+j], &aa[0], &bb[0], n, nk, acc)
						} else if useAVX2FMA {
							kernel4x8AVX(&c[i*n+j], &aa[0], &bb[0], n, nk, acc)
						} else {
							kernel4x4(c, aa, bb, i*n+j, n, nk, acc)
						}
					} else if use4x16 {
						if add || depth != 0 {
							for r := 0; r < height; r++ {
								copy(edge[r*nr:r*nr+width], c[(i+r)*n+j:(i+r)*n+j+width])
							}
						}
						kernel6x16AVX(&edge[0], &aa[0], &bb[0], nr, nk, add || depth != 0)
						for r := 0; r < height; r++ {
							copy(c[(i+r)*n+j:(i+r)*n+j+width], edge[r*nr:r*nr+width])
						}
					} else {
						for r := 0; r < height; r++ {
							for q := 0; q < width; q++ {
								var sum float32
								if add || depth != 0 {
									sum = c[(i+r)*n+j+q]
								}
								for d := 0; d < nk; d++ {
									sum += aa[d*mr+r] * bb[d*nr+q]
								}
								c[(i+r)*n+j+q] = sum
							}
						}
					}
				}
			}
		}
	}

	rowTiles := (m + mc - 1) / mc
	maxW := sgemmWorkerLimit(maxWorkers)
	work := int64(m) * int64(n) * int64(k)
	colChunks := 1
	workers := 1
	if maxW > 1 && work >= 1<<19 {
		if rowTiles < maxW && groups >= 2 {
			colChunks = min(groups, (maxW+rowTiles-1)/rowTiles)
			workers = min(maxW, rowTiles*colChunks)
		} else {
			workers = min(maxW, rowTiles)
		}
	}
	if workers <= 1 {
		ap := sgemmBuffer(mc*kc + 96)
		defer releaseSGEMMBuffer(ap)
		for row := 0; row < m; row += mc {
			process(row, 0, groups, ap)
		}
		return
	}
	tasks := rowTiles * colChunks
	runWorker := func(w int) {
		ap := sgemmBuffer(mc*kc + 96)
		defer releaseSGEMMBuffer(ap)
		start := tasks * w / workers
		end := tasks * (w + 1) / workers
		for task := start; task < end; task++ {
			row := (task / colChunks) * mc
			chunk := task % colChunks
			process(row, groups*chunk/colChunks, groups*(chunk+1)/colChunks, ap)
		}
	}
	var wg sync.WaitGroup
	wg.Add(workers - 1)
	for w := 1; w < workers; w++ {
		go func(w int) {
			defer wg.Done()
			runWorker(w)
		}(w)
	}
	runWorker(0)
	wg.Wait()
}

func sgemmSkinnyNTRange(c, a, b []float32, m, n, k, colStart, colEnd int, add bool) {
	if colStart >= colEnd {
		return
	}
	if useAVX2FMA {
		kernelSkinnyNTAVX(&c[colStart], &a[0], &b[colStart*k], n, colEnd-colStart, k, m, add)
		return
	}
	for j := colStart; j < colEnd; j++ {
		bj := b[j*k : j*k+k]
		for i := 0; i < m; i++ {
			ai := a[i*k : i*k+k]
			var sum float32
			for d := 0; d < k; d++ {
				sum += ai[d] * bj[d]
			}
			if add {
				c[i*n+j] += sum
			} else {
				c[i*n+j] = sum
			}
		}
	}
}

func sgemmSkinnyNT(c, a, b []float32, m, n, k int, add bool, maxWorkers int) {
	workers := sgemmWorkerLimit(maxWorkers)
	chunks := 1
	chunk := n
	if workers > 1 && n >= 64 && int64(m)*int64(n)*int64(k) >= 65536 {
		chunk = (n + workers - 1) / workers
		chunk = (chunk + 7) &^ 7
		if chunk < 8 {
			chunk = 8
		}
		chunks = (n + chunk - 1) / chunk
	}
	if chunks <= 1 {
		sgemmSkinnyNTRange(c, a, b, m, n, k, 0, n, add)
		return
	}
	var wg sync.WaitGroup
	wg.Add(chunks - 1)
	for ci := 1; ci < chunks; ci++ {
		start := ci * chunk
		end := min(start+chunk, n)
		go func(start, end int) {
			defer wg.Done()
			sgemmSkinnyNTRange(c, a, b, m, n, k, start, end, add)
		}(start, end)
	}
	sgemmSkinnyNTRange(c, a, b, m, n, k, 0, min(chunk, n), add)
	wg.Wait()
}

func sgemmSkinnyNNRange(c, a, b []float32, m, n, k, colStart, colEnd int, add bool) {
	for i := 0; i < m; i++ {
		ci := c[i*n+colStart : i*n+colEnd]
		ai := a[i*k : i*k+k]
		if !add {
			clear(ci)
		}
		for d := 0; d < k; d++ {
			av := ai[d]
			br := b[d*n+colStart : d*n+colEnd]
			for j, bv := range br {
				ci[j] += av * bv
			}
		}
	}
}

func sgemmSkinnyNNTailChunk(c, a, b []float32, m, n, ncols, astride, depth, nk int, acc bool, tb, tc []float32) {
	width := n - ncols
	if width <= 0 {
		return
	}
	for d := 0; d < nk; d++ {
		row := (depth+d)*n + ncols
		copy(tb[d*8:d*8+width], b[row:row+width])
	}
	clear(tc[:m*8])
	if acc {
		for i := 0; i < m; i++ {
			copy(tc[i*8:i*8+width], c[i*n+ncols:i*n+n])
		}
	}
	kernelSkinnyNNAVX(&tc[0], &a[depth], &tb[0], 8, 8, nk, astride, m, acc)
	for i := 0; i < m; i++ {
		copy(c[i*n+ncols:i*n+n], tc[i*8:i*8+width])
	}
}

func sgemmSkinnyNNAVXRange(c, a, b []float32, m, n, k, ncols, colStart, colEnd int, add, tail bool) {
	const kc = 64
	var scratch, tb, tc []float32
	if tail && n > ncols {
		rows := min(kc, k)
		scratch = sgemmBuffer(rows*8 + 32)
		tb = scratch[:rows*8]
		tc = scratch[rows*8 : rows*8+32]
		width := n - ncols
		for d := 0; d < rows; d++ {
			clear(tb[d*8+width : d*8+8])
		}
	}
	for depth := 0; depth < k; depth += kc {
		nk := min(kc, k-depth)
		acc := add || depth != 0
		if colEnd > colStart {
			kernelSkinnyNNAVX(&c[colStart], &a[depth], &b[depth*n+colStart], n, colEnd-colStart, nk, k, m, acc)
		}
		if tb != nil {
			sgemmSkinnyNNTailChunk(c, a, b, m, n, ncols, k, depth, nk, acc, tb, tc)
		}
	}
	if scratch != nil {
		releaseSGEMMBuffer(scratch)
	}
}

func sgemmSkinnyNN(c, a, b []float32, m, n, k int, add bool, maxWorkers int) {
	workers := sgemmWorkerLimit(maxWorkers)
	if !useAVX2FMA {
		chunks := 1
		chunk := n
		if workers > 1 && n >= 64 && int64(m)*int64(n)*int64(k) >= 65536 {
			chunk = (n + workers - 1) / workers
			chunk = (chunk + 7) &^ 7
			if chunk < 8 {
				chunk = 8
			}
			chunks = (n + chunk - 1) / chunk
		}
		if chunks <= 1 {
			sgemmSkinnyNNRange(c, a, b, m, n, k, 0, n, add)
			return
		}
		var wg sync.WaitGroup
		wg.Add(chunks - 1)
		for ci := 1; ci < chunks; ci++ {
			start := ci * chunk
			end := min(start+chunk, n)
			go func(start, end int) {
				defer wg.Done()
				sgemmSkinnyNNRange(c, a, b, m, n, k, start, end, add)
			}(start, end)
		}
		sgemmSkinnyNNRange(c, a, b, m, n, k, 0, min(chunk, n), add)
		wg.Wait()
		return
	}
	ncols := n &^ 7
	chunks := 1
	chunk := ncols
	if workers > 1 && n >= 64 && ncols > 0 && int64(m)*int64(n)*int64(k) >= 65536 {
		chunk = (ncols + workers - 1) / workers
		chunk = (chunk + 7) &^ 7
		if chunk < 8 {
			chunk = 8
		}
		chunks = (ncols + chunk - 1) / chunk
	}
	if chunks <= 1 {
		sgemmSkinnyNNAVXRange(c, a, b, m, n, k, ncols, 0, ncols, add, true)
		return
	}
	var wg sync.WaitGroup
	wg.Add(chunks - 1)
	for ci := 1; ci < chunks; ci++ {
		start := ci * chunk
		end := min(start+chunk, ncols)
		last := ci == chunks-1
		go func(start, end int, last bool) {
			defer wg.Done()
			sgemmSkinnyNNAVXRange(c, a, b, m, n, k, ncols, start, end, add, last)
		}(start, end, last)
	}
	sgemmSkinnyNNAVXRange(c, a, b, m, n, k, ncols, 0, min(chunk, ncols), add, false)
	wg.Wait()
}

func kernel4x4(c, a, b []float32, offset, stride, k int, add bool) {
	var c00 float32
	var c01 float32
	var c02 float32
	var c03 float32
	var c10 float32
	var c11 float32
	var c12 float32
	var c13 float32
	var c20 float32
	var c21 float32
	var c22 float32
	var c23 float32
	var c30 float32
	var c31 float32
	var c32 float32
	var c33 float32
	if add {
		c00 = c[offset+0*stride+0]
		c01 = c[offset+0*stride+1]
		c02 = c[offset+0*stride+2]
		c03 = c[offset+0*stride+3]
		c10 = c[offset+1*stride+0]
		c11 = c[offset+1*stride+1]
		c12 = c[offset+1*stride+2]
		c13 = c[offset+1*stride+3]
		c20 = c[offset+2*stride+0]
		c21 = c[offset+2*stride+1]
		c22 = c[offset+2*stride+2]
		c23 = c[offset+2*stride+3]
		c30 = c[offset+3*stride+0]
		c31 = c[offset+3*stride+1]
		c32 = c[offset+3*stride+2]
		c33 = c[offset+3*stride+3]
	}
	for d := 0; d < k; d++ {
		ar := a[d*4 : d*4+4]
		br := b[d*4 : d*4+4]
		a0 := ar[0]
		a1 := ar[1]
		a2 := ar[2]
		a3 := ar[3]
		b0 := br[0]
		b1 := br[1]
		b2 := br[2]
		b3 := br[3]
		c00 += a0 * b0
		c01 += a0 * b1
		c02 += a0 * b2
		c03 += a0 * b3
		c10 += a1 * b0
		c11 += a1 * b1
		c12 += a1 * b2
		c13 += a1 * b3
		c20 += a2 * b0
		c21 += a2 * b1
		c22 += a2 * b2
		c23 += a2 * b3
		c30 += a3 * b0
		c31 += a3 * b1
		c32 += a3 * b2
		c33 += a3 * b3
	}
	c[offset+0*stride+0] = c00
	c[offset+0*stride+1] = c01
	c[offset+0*stride+2] = c02
	c[offset+0*stride+3] = c03
	c[offset+1*stride+0] = c10
	c[offset+1*stride+1] = c11
	c[offset+1*stride+2] = c12
	c[offset+1*stride+3] = c13
	c[offset+2*stride+0] = c20
	c[offset+2*stride+1] = c21
	c[offset+2*stride+2] = c22
	c[offset+2*stride+3] = c23
	c[offset+3*stride+0] = c30
	c[offset+3*stride+1] = c31
	c[offset+3*stride+2] = c32
	c[offset+3*stride+3] = c33
}
