package autograd

import (
	"fmt"
	"math"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/gpu"
)

func axisParts(shape []int, axis int) (int, int, int) {
	if axis < 0 {
		axis += len(shape)
	}
	if axis < 0 || axis >= len(shape) {
		panic("autograd: invalid axis")
	}
	return numel(shape[:axis]), shape[axis], numel(shape[axis+1:])
}

func Softmax(a *Tensor, axis int) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceSoftmax(a, axis)
	}
	dispatchBackend("softmax", a.Device)
	return softmax(a, axis, false)
}
func LogSoftmax(a *Tensor, axis int) *Tensor {
	if inferenceDevice(a.Device) {
		return inferenceLogSoftmax(a, axis)
	}
	dispatchBackend("log_softmax", a.Device)
	return softmax(a, axis, true)
}
func softmax(a *Tensor, axis int, logmode bool) *Tensor {
	name := "softmax"
	if logmode {
		name = "log_softmax"
	}
	useCUDA := dispatchBackend(name, a.Device)
	a = a.Contiguous()
	outer, dim, inner := axisParts(a.Shape, axis)
	if dim == 0 {
		panic("autograd: softmax empty axis")
	}
	if useCUDA {
		out := mustAlloc(a.Numel())
		ap, yp := ptr(a.buf), ptr(out)
		rows, d, in, mode := int32(outer*inner), int32(dim), int32(inner), int32(0)
		if logmode {
			mode = 1
		}
		launch("softmax_f", int(rows)*32, unsafe.Pointer(&ap), unsafe.Pointer(&yp), unsafe.Pointer(&rows), unsafe.Pointer(&d), unsafe.Pointer(&in), unsafe.Pointer(&mode))
		return resultGPU(out, a.Shape, []*Tensor{a}, func(g *cuda.Buffer) {
			if dx := a.ensureGradGPU(); dx != nil {
				gp, dp := ptr(g), ptr(dx)
				launch("softmax_b", int(rows)*32, unsafe.Pointer(&yp), unsafe.Pointer(&gp), unsafe.Pointer(&dp), unsafe.Pointer(&rows), unsafe.Pointer(&d), unsafe.Pointer(&in), unsafe.Pointer(&mode))
			}
		})
	}
	v := cpuAllocUninit(a.Numel())
	if inner == 1 {
		parallelForWork(outer, dim, func(start, end int) {
			var scratch []float32
			if logmode && useCPUAVX2 && dim >= 8 {
				scratch = cpuAllocUninit(dim)
				defer cpuRelease(scratch)
			}
			for row := start; row < end; row++ {
				base := row * dim
				ar := a.Data[base : base+dim]
				vr := v[base : base+dim]
				mx := float32(math.Inf(-1))
				kMax := 0
				if useCPUAVX2 && dim >= 8 {
					mx = maxAVX(&ar[0], dim)
					kMax = dim &^ 7
				}
				for ; kMax < dim; kMax++ {
					if ar[kMax] > mx {
						mx = ar[kMax]
					}
				}
				var sum float32
				if logmode {
					k := 0
					if scratch != nil && !math.IsNaN(float64(mx)) && !math.IsInf(float64(mx), 0) {
						sum = expSubMaxAVX(&scratch[0], &ar[0], dim, mx)
						k = dim &^ 7
					}
					for ; k < dim; k++ {
						sum += float32(math.Exp(float64(ar[k] - mx)))
					}
					ls := float32(math.Log(float64(sum)))
					for k, x := range ar {
						vr[k] = (x - mx) - ls
					}
				} else {
					k := 0
					if useCPUAVX2 && dim >= 8 && !math.IsNaN(float64(mx)) && !math.IsInf(float64(mx), 0) {
						sum = expSubMaxAVX(&vr[0], &ar[0], dim, mx)
						k = dim &^ 7
					}
					for ; k < dim; k++ {
						e := float32(math.Exp(float64(ar[k] - mx)))
						sum += e
						vr[k] = e
					}
					inv := 1 / sum
					k = 0
					if useCPUAVX2 && dim >= 8 {
						scaleAVX(&vr[0], &vr[0], dim, inv)
						k = dim &^ 7
					}
					for ; k < dim; k++ {
						vr[k] *= inv
					}
				}
			}
		})
	} else {
		parallelForWork(outer*inner, dim, func(start, end int) {
			for row := start; row < end; row++ {
				base := (row/inner)*dim*inner + row%inner
				mx := float32(math.Inf(-1))
				for k := 0; k < dim; k++ {
					mx = max(mx, a.Data[base+k*inner])
				}
				var sum float32
				for k := 0; k < dim; k++ {
					idx := base + k*inner
					e := float32(math.Exp(float64(a.Data[idx] - mx)))
					sum += e
					if !logmode {
						v[idx] = e
					}
				}
				if logmode {
					ls := float32(math.Log(float64(sum)))
					for k := 0; k < dim; k++ {
						idx := base + k*inner
						v[idx] = a.Data[idx] - mx - ls
					}
				} else {
					inv := 1 / sum
					for k := 0; k < dim; k++ {
						idx := base + k*inner
						v[idx] *= inv
					}
				}
			}
		})
	}
	return result(v, a.Shape, []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		if inner == 1 {
			parallelForWork(outer, dim, func(start, end int) {
				for row := start; row < end; row++ {
					base := row * dim
					gr := g[base : base+dim]
					vr := v[base : base+dim]
					dr := grad[base : base+dim]
					var dot float32
					if logmode {
						k := 0
						if useCPUAVX2 && dim >= 8 {
							dot = sumAVX(&gr[0], dim)
							k = dim &^ 7
						}
						for ; k < dim; k++ {
							dot += gr[k]
						}
						k = 0
						if useCPUAVX2 && dim >= 8 {
							logSoftmaxBwdAVX(&dr[0], &vr[0], &gr[0], dim, dot)
							k = dim &^ 7
						}
						for ; k < dim; k++ {
							dr[k] += gr[k] - float32(math.Exp(float64(vr[k])))*dot
						}
					} else {
						k := 0
						if useCPUAVX2 && dim >= 8 {
							dot = dotAVX(&gr[0], &vr[0], dim)
							k = dim &^ 7
						}
						for ; k < dim; k++ {
							dot += gr[k] * vr[k]
						}
						k = 0
						if useCPUAVX2 && dim >= 8 {
							softmaxBwdAVX(&dr[0], &vr[0], &gr[0], dim, dot)
							k = dim &^ 7
						}
						for ; k < dim; k++ {
							dr[k] += vr[k] * (gr[k] - dot)
						}
					}
				}
			})
			return
		}
		parallelForWork(outer*inner, dim, func(start, end int) {
			for row := start; row < end; row++ {
				base := (row/inner)*dim*inner + row%inner
				var dot float32
				for k := 0; k < dim; k++ {
					idx := base + k*inner
					if logmode {
						dot += g[idx]
					} else {
						dot += g[idx] * v[idx]
					}
				}
				for k := 0; k < dim; k++ {
					idx := base + k*inner
					if logmode {
						grad[idx] += g[idx] - float32(math.Exp(float64(v[idx])))*dot
					} else {
						grad[idx] += v[idx] * (g[idx] - dot)
					}
				}
			}
		})
	})
}

// Dropout uses the same index/seed hash on CPU and CUDA. A fixed seed makes a
// forward/backward pair reproducible without keeping a mask tensor.
func Dropout(a *Tensor, p float32, seed uint32, training bool) *Tensor {
	if inferenceDevice(a.Device) {
		inferenceOperands(a)
		if training {
			panic(gpu.ErrInferenceOnly)
		}
		return a
	}
	useCUDA := dispatchBackend("dropout", a.Device)
	if !training || p == 0 {
		return a
	}
	if p < 0 || p >= 1 || math.IsNaN(float64(p)) {
		panic("autograd: dropout probability")
	}
	a = a.Contiguous()
	cutoff := uint32(float64(p) * 4294967296.0)
	if useCUDA {
		n := int32(a.Numel())
		out := mustAlloc(int(n))
		ap, yp := ptr(a.buf), ptr(out)
		launch("dropout_f", int(n), unsafe.Pointer(&ap), unsafe.Pointer(&yp), unsafe.Pointer(&n), unsafe.Pointer(&p), unsafe.Pointer(&seed), unsafe.Pointer(&cutoff))
		return resultGPU(out, a.Shape, []*Tensor{a}, func(g *cuda.Buffer) {
			if dx := a.ensureGradGPU(); dx != nil {
				gp, dp := ptr(g), ptr(dx)
				launch("dropout_b", int(n), unsafe.Pointer(&gp), unsafe.Pointer(&dp), unsafe.Pointer(&n), unsafe.Pointer(&p), unsafe.Pointer(&seed), unsafe.Pointer(&cutoff))
			}
		})
	}
	v := cpuAllocUninit(a.Numel())
	invKeep := 1 / (1 - p)
	keep := func(i int) bool {
		x := uint32(i) ^ seed
		x ^= x >> 16
		x *= 0x7feb352d
		x ^= x >> 15
		x *= 0x846ca68b
		x ^= x >> 16
		return x >= cutoff
	}
	parallelFor(len(v), func(start, end int) {
		i := start
		if useCPUAVX2 && end-start >= 8 {
			dropoutFwdAVX(&v[start], &a.Data[start], end-start, uint32(start), seed, cutoff, invKeep)
			i = start + ((end - start) &^ 7)
		}
		for ; i < end; i++ {
			if keep(i) {
				v[i] = a.Data[i] * invKeep
			} else {
				v[i] = 0
			}
		}
	})
	return result(v, a.Shape, []*Tensor{a}, func(g []float32) {
		grad := a.ensureGradCPU()
		if grad == nil {
			return
		}
		parallelFor(len(g), func(start, end int) {
			i := start
			if useCPUAVX2 && end-start >= 8 {
				dropoutBwdAVX(&grad[start], &g[start], end-start, uint32(start), seed, cutoff, invKeep)
				i = start + ((end - start) &^ 7)
			}
			for ; i < end; i++ {
				if keep(i) {
					grad[i] += g[i] * invKeep
				}
			}
		})
	})
}

// ScaledDotProductAttention accepts [..., query, depth] and [..., key, depth].
// The additive mask broadcasts over the attention score shape.
// AttentionAlgorithm is the compatibility policy for unbound tensors:
// "materialized", "flash", or "auto". Explicit contexts use ExecutionOptions.
// Auto selects the tiled path only
// when materialized score scratch would exceed roughly 1 GiB.
var AttentionAlgorithm = "auto"

func ScaledDotProductAttention(q, k, v, mask *Tensor) *Tensor {
	if inferenceDevice(q.Device) {
		return inferenceAttention(q, k, v, mask)
	}
	dispatchBackend("attention", q.Device)
	return attentionWithDropout(q, k, v, mask, 0, 0, false)
}

// ScaledDotProductAttentionCausal lets query i attend to keys j <= i + (nk - nq).
func ScaledDotProductAttentionCausal(q, k, v *Tensor) *Tensor {
	if inferenceDevice(q.Device) {
		return inferenceAttentionCausal(q, k, v)
	}
	dispatchBackend("attention_causal", q.Device)
	return attentionWithDropoutMode(q, k, v, nil, 0, 0, false, true)
}

func attentionWithDropout(q, k, v, mask *Tensor, p float32, seed uint32, training bool) *Tensor {
	return attentionWithDropoutMode(q, k, v, mask, p, seed, training, false)
}
func attentionWithDropoutMode(q, k, v, mask *Tensor, p float32, seed uint32, training bool, causal bool) *Tensor {
	if inferenceDevice(q.Device) {
		if training {
			panic(gpu.ErrInferenceOnly)
		}
		if causal {
			return inferenceAttentionCausal(q, k, v)
		}
		return inferenceAttention(q, k, v, mask)
	}
	useCUDA := dispatchBackend("attention", q.Device)
	same(q, k, v, mask)
	options := executionOptions(q, k, v, mask)
	if len(q.Shape) < 2 || len(k.Shape) < 2 || len(v.Shape) < 2 {
		panic("autograd: attention rank")
	}
	depth := q.Shape[len(q.Shape)-1]
	if depth != k.Shape[len(k.Shape)-1] {
		panic("autograd: attention depth")
	}
	if causal {
		nq, nk := q.Shape[len(q.Shape)-2], k.Shape[len(k.Shape)-2]
		if nk != v.Shape[len(v.Shape)-2] {
			panic("autograd: attention shape")
		}
		if nq > nk {
			panic("autograd: causal attention query length exceeds key length")
		}
	}
	if useCUDA && (!training || p == 0) && canFuseAttention(q, k, v, mask) {
		flashSupported := q.Shape[len(q.Shape)-1] <= 128 && v.Shape[len(v.Shape)-1] <= 128
		switch options.AttentionAlgorithm {
		case "flash":
			if !flashSupported {
				panic("autograd: flash attention head dimension exceeds 128")
			}
			return gpuFlashAttentionMode(q, k, v, mask, causal)
		case "auto":
			batchCount := numel(q.Shape[:len(q.Shape)-2])
			nq, nk := q.Shape[len(q.Shape)-2], k.Shape[len(k.Shape)-2]
			if flashSupported && (int64(batchCount)*int64(nq)*int64(nk)*12 >= 1<<30 || (causal && nq >= 256)) {
				return gpuFlashAttentionMode(q, k, v, mask, causal)
			}
		case "materialized":
		default:
			panic("autograd: unknown attention algorithm")
		}
		if causal && mask == nil {
			return gpuAttentionCausal(q, k, v, options)
		}
		return gpuAttention(q, k, v, mask, options)
	}
	if !useCUDA {
		scale := 1 / float32(math.Sqrt(float64(depth)))
		if (!training || p == 0) && len(q.Shape) == 4 && len(k.Shape) == 4 && len(v.Shape) == 4 &&
			q.Shape[0] == k.Shape[0] && q.Shape[0] == v.Shape[0] &&
			q.Shape[1] == k.Shape[1] && q.Shape[1] == v.Shape[1] &&
			k.Shape[2] == v.Shape[2] && (mask == nil || !mask.RequiresGrad) {
			useTiled := false
			switch options.AttentionAlgorithm {
			case "flash":
				useTiled = true
			case "auto":
				if int64(q.Shape[0])*int64(q.Shape[1])*int64(q.Shape[2])*int64(k.Shape[2])*4 >= 256<<20 || (causal && q.Shape[2] >= 256) {
					useTiled = true
				}
			case "materialized":
			default:
				panic("autograd: unknown attention algorithm")
			}
			if useTiled {
				return cpuTiledAttentionMode(q, k, v, mask, scale, causal)
			}
		}
		raw := MatMul(q, Transpose(k, len(k.Shape)-2, len(k.Shape)-1))
		weights := Dropout(cpuScaledMaskedSoftmax(raw, mask, scale, causal), p, seed, training)
		return MatMul(weights, v)
	}
	if causal && mask == nil {
		mask = causalMaskTensorFor(q, k)
		defer mask.Close()
	}
	scores := MulScalar(MatMul(q, Transpose(k, len(k.Shape)-2, len(k.Shape)-1)), 1/float32(math.Sqrt(float64(depth))))
	if mask != nil {
		scores = Add(scores, mask)
	}
	weights := Dropout(Softmax(scores, -1), p, seed, training)
	return MatMul(weights, v)
}

func causalMaskShapeData(nq, nk, rank int) ([]int, []float32) {
	if rank < 2 {
		rank = 2
	}
	shape := make([]int, rank)
	for i := range shape {
		shape[i] = 1
	}
	shape[rank-2], shape[rank-1] = nq, nk
	data := make([]float32, nq*nk)
	offset := nk - nq
	for i := 0; i < nq; i++ {
		for j := i + offset + 1; j < nk; j++ {
			data[i*nk+j] = -1e9
		}
	}
	return shape, data
}

func causalMaskTensorFor(q, k *Tensor) *Tensor {
	nq := q.Shape[len(q.Shape)-2]
	nk := k.Shape[len(k.Shape)-2]
	rank := max(len(q.Shape), len(k.Shape))
	shape, data := causalMaskShapeData(nq, nk, rank)
	m, err := New(data, shape, q.Device, false)
	if err != nil {
		panic(err)
	}
	return m
}

func inferenceAttentionCausal(q, k, v *Tensor) *Tensor {
	same(q, k, v)
	if len(q.Shape) < 2 || len(k.Shape) < 2 || len(v.Shape) < 2 ||
		q.Shape[len(q.Shape)-1] != k.Shape[len(k.Shape)-1] ||
		k.Shape[len(k.Shape)-2] != v.Shape[len(v.Shape)-2] {
		panic(fmt.Errorf("%w: attention dimensions", gpu.ErrInvalidArgument))
	}
	nq, nk := q.Shape[len(q.Shape)-2], k.Shape[len(k.Shape)-2]
	if nq > nk {
		panic(fmt.Errorf("%w: causal attention query length exceeds key length", gpu.ErrInvalidArgument))
	}
	mask := causalMaskTensorFor(q, k)
	defer mask.Close()
	return inferenceAttention(q, k, v, mask)
}

func cpuScaledMaskedSoftmax(raw, mask *Tensor, scale float32, causal bool) *Tensor {
	if mask != nil && mask.RequiresGrad {
		return Softmax(Add(MulScalar(raw, scale), mask), -1)
	}
	raw = raw.Contiguous()
	rank := len(raw.Shape)
	dim := raw.Shape[rank-1]
	outer := raw.Numel() / max(dim, 1)
	var maskData []float32
	var maskLast int
	var maskIdx broadcastIndex
	var parents []*Tensor
	var qLen, causalOffset int
	if causal {
		if len(raw.Shape) < 2 {
			panic("autograd: attention rank")
		}
		qLen = raw.Shape[len(raw.Shape)-2]
		causalOffset = dim - qLen
		if causalOffset < 0 {
			panic("autograd: causal attention query length exceeds key length")
		}
	}
	if mask != nil {
		mask = mask.Contiguous()
		outShape := bshape(raw.Shape, mask.Shape)
		if len(outShape) != rank {
			return Softmax(Add(MulScalar(raw, scale), mask), -1)
		}
		for i := range outShape {
			if outShape[i] != raw.Shape[i] {
				return Softmax(Add(MulScalar(raw, scale), mask), -1)
			}
		}
		maskData = mask.Data
		if len(mask.Shape) == 0 {
			maskLast = 1
			maskIdx = makeBroadcastIndex(raw.Shape[:rank-1], nil)
		} else {
			maskLast = mask.Shape[len(mask.Shape)-1]
			maskIdx = makeBroadcastIndex(raw.Shape[:rank-1], mask.Shape[:len(mask.Shape)-1])
		}
		parents = []*Tensor{raw, mask}
	} else {
		parents = []*Tensor{raw}
	}
	out := cpuAllocUninit(raw.Numel())
	if raw.Numel() > 0 && dim > 0 {
		parallelForWork(outer, dim, func(start, end int) {
			for row := start; row < end; row++ {
				base := row * dim
				ar := raw.Data[base : base+dim]
				vr := out[base : base+dim]
				k := 0
				if useCPUAVX2 && dim >= 8 {
					scaleAVX(&vr[0], &ar[0], dim, scale)
					k = dim &^ 7
				}
				for ; k < dim; k++ {
					vr[k] = ar[k] * scale
				}
				if maskData != nil {
					mb := maskIdx.at(row) * maskLast
					if maskLast == dim {
						avxAddAccum(vr, maskData[mb:mb+dim])
					} else {
						mv := maskData[mb]
						k = 0
						if useCPUAVX2 && dim >= 8 {
							addScalarAVX(&vr[0], &vr[0], dim, mv)
							k = dim &^ 7
						}
						for ; k < dim; k++ {
							vr[k] += mv
						}
					}
				}
				if causal {
					maxKey := (row % qLen) + causalOffset
					ninf := float32(math.Inf(-1))
					for k := maxKey + 1; k < dim; k++ {
						vr[k] = ninf
					}
				}
				mx := float32(math.Inf(-1))
				kMax := 0
				if useCPUAVX2 && dim >= 8 {
					mx = maxAVX(&vr[0], dim)
					kMax = dim &^ 7
				}
				for ; kMax < dim; kMax++ {
					if vr[kMax] > mx {
						mx = vr[kMax]
					}
				}
				var sum float32
				k = 0
				if useCPUAVX2 && dim >= 8 && !math.IsNaN(float64(mx)) && !math.IsInf(float64(mx), 0) {
					sum = expSubMaxAVX(&vr[0], &vr[0], dim, mx)
					k = dim &^ 7
				}
				for ; k < dim; k++ {
					e := float32(math.Exp(float64(vr[k] - mx)))
					sum += e
					vr[k] = e
				}
				inv := 1 / sum
				k = 0
				if useCPUAVX2 && dim >= 8 {
					scaleAVX(&vr[0], &vr[0], dim, inv)
					k = dim &^ 7
				}
				for ; k < dim; k++ {
					vr[k] *= inv
				}
			}
		})
	}
	return result(out, append([]int(nil), raw.Shape...), parents, func(g []float32) {
		grad := raw.ensureGradCPU()
		if grad == nil || raw.Numel() == 0 || dim == 0 {
			return
		}
		parallelForWork(outer, dim, func(start, end int) {
			var scaledY []float32
			if useCPUAVX2 && dim >= 8 {
				scaledY = cpuAllocUninit(dim)
				defer cpuRelease(scaledY)
			}
			for row := start; row < end; row++ {
				base := row * dim
				gr := g[base : base+dim]
				vr := out[base : base+dim]
				dr := grad[base : base+dim]
				var dot float32
				k := 0
				if useCPUAVX2 && dim >= 8 {
					dot = dotAVX(&gr[0], &vr[0], dim)
					k = dim &^ 7
				}
				for ; k < dim; k++ {
					dot += gr[k] * vr[k]
				}
				k = 0
				if scaledY != nil {
					scaleAVX(&scaledY[0], &vr[0], dim, scale)
					softmaxBwdAVX(&dr[0], &scaledY[0], &gr[0], dim, dot)
					k = dim &^ 7
				}
				for ; k < dim; k++ {
					dr[k] += scale * vr[k] * (gr[k] - dot)
				}
			}
		})
	})
}

// CrossEntropy treats the final logits axis as classes and averages over
// targets other than ignoreIndex. Targets are integer class IDs on the host.
func CrossEntropy(logits *Tensor, targets []int, ignoreIndex int) *Tensor {
	useCUDA := dispatchBackend("cross_entropy", logits.Device)
	logits = logits.Contiguous()
	if len(logits.Shape) < 1 {
		panic("autograd: cross entropy rank")
	}
	classes := logits.Shape[len(logits.Shape)-1]
	if classes < 1 {
		panic("autograd: cross entropy empty class axis")
	}
	rows := logits.Numel() / classes
	if len(targets) != rows {
		panic("autograd: cross entropy target shape")
	}
	for _, id := range targets {
		if id != ignoreIndex && (id < 0 || id >= classes) {
			panic("autograd: cross entropy target index")
		}
	}
	if useCUDA {
		ids := make([]int32, rows)
		for i, id := range targets {
			ids[i] = int32(id)
		}
		idBuf := mustAlloc(rows)
		if rows > 0 {
			if err := idBuf.CopyFromHost(unsafe.Slice((*byte)(unsafe.Pointer(&ids[0])), rows*4)); err != nil {
				panic(err)
			}
		}
		acc := mustAlloc(2)
		if err := acc.Memset(0, acc.Size()); err != nil {
			panic(err)
		}
		out := mustAlloc(1)
		xp, ip, ap, yp := ptr(logits.buf), ptr(idBuf), ptr(acc), ptr(out)
		r, c, ig := int32(rows), int32(classes), int32(ignoreIndex)
		launch("ce_f", rows*32, unsafe.Pointer(&xp), unsafe.Pointer(&ip), unsafe.Pointer(&ap), unsafe.Pointer(&r), unsafe.Pointer(&c), unsafe.Pointer(&ig))
		launch("ce_finish", 1, unsafe.Pointer(&ap), unsafe.Pointer(&yp))
		res := resultGPU(out, []int{}, []*Tensor{logits}, func(g *cuda.Buffer) {
			if dx := logits.ensureGradGPU(); dx != nil {
				gp, dp := ptr(g), ptr(dx)
				launch("ce_b", rows*32, unsafe.Pointer(&xp), unsafe.Pointer(&ip), unsafe.Pointer(&ap), unsafe.Pointer(&gp), unsafe.Pointer(&dp), unsafe.Pointer(&r), unsafe.Pointer(&c), unsafe.Pointer(&ig))
			}
		})
		if res.RequiresGrad {
			res.aux = []*cuda.Buffer{idBuf, acc}
		} else {
			idBuf.Free()
			acc.Free()
		}
		return res
	}
	// The caller may reuse its host target buffer before backward.
	targets = append([]int(nil), targets...)
	count := 0
	rowLosses := cpuAllocUninit(rows)
	defer cpuRelease(rowLosses)
	parallelForWork(rows, classes, func(startRow, endRow int) {
		var scratch []float32
		if useCPUAVX2 && classes >= 8 {
			scratch = cpuAllocUninit(classes)
			defer cpuRelease(scratch)
		}
		for row := startRow; row < endRow; row++ {
			id := targets[row]
			if id == ignoreIndex {
				rowLosses[row] = 0
				continue
			}
			base := row * classes
			rowData := logits.Data[base : base+classes]
			mx := float32(math.Inf(-1))
			kMax := 0
			if useCPUAVX2 && classes >= 8 {
				mx = maxAVX(&rowData[0], classes)
				kMax = classes &^ 7
			}
			for ; kMax < classes; kMax++ {
				if rowData[kMax] > mx {
					mx = rowData[kMax]
				}
			}
			var sum float32
			j := 0
			if scratch != nil && !math.IsNaN(float64(mx)) && !math.IsInf(float64(mx), 0) {
				sum = expSubMaxAVX(&scratch[0], &rowData[0], classes, mx)
				j = classes &^ 7
			}
			for ; j < classes; j++ {
				sum += float32(math.Exp(float64(rowData[j] - mx)))
			}
			rowLosses[row] = (mx - rowData[id]) + float32(math.Log(float64(sum)))
		}
	})
	var loss float32
	for row, id := range targets {
		if id == ignoreIndex {
			continue
		}
		loss += rowLosses[row]
		count++
	}
	if count > 0 {
		loss /= float32(count)
	} else {
		loss = float32(math.NaN())
	}
	v := cpuAlloc(1)
	v[0] = loss
	return result(v, []int{}, []*Tensor{logits}, func(g []float32) {
		grad := logits.ensureGradCPU()
		if grad == nil || count == 0 {
			return
		}
		invCount := g[0] / float32(count)
		parallelForWork(rows, classes, func(startRow, endRow int) {
			scratch := cpuAllocUninit(classes)
			defer cpuRelease(scratch)
			for row := startRow; row < endRow; row++ {
				id := targets[row]
				if id == ignoreIndex {
					continue
				}
				base := row * classes
				rowData := logits.Data[base : base+classes]
				dr := grad[base : base+classes]
				mx := float32(math.Inf(-1))
				kMax := 0
				if useCPUAVX2 && classes >= 8 {
					mx = maxAVX(&rowData[0], classes)
					kMax = classes &^ 7
				}
				for ; kMax < classes; kMax++ {
					if rowData[kMax] > mx {
						mx = rowData[kMax]
					}
				}
				var sum float32
				j := 0
				if useCPUAVX2 && classes >= 8 && !math.IsNaN(float64(mx)) && !math.IsInf(float64(mx), 0) {
					sum = expSubMaxAVX(&scratch[0], &rowData[0], classes, mx)
					j = classes &^ 7
				}
				for ; j < classes; j++ {
					e := float32(math.Exp(float64(rowData[j] - mx)))
					scratch[j] = e
					sum += e
				}
				scale := invCount / sum
				j = 0
				if useCPUAVX2 && classes >= 8 {
					axpyAVX(&dr[0], &scratch[0], classes, scale)
					j = classes &^ 7
				}
				for ; j < classes; j++ {
					dr[j] += scratch[j] * scale
				}
				dr[id] -= invCount
			}
		})
	})
}

// CrossEntropyWithLabelSmoothing computes cross-entropy loss with label smoothing
// in [0, 1). When smoothing == 0 it delegates to CrossEntropy.
func CrossEntropyWithLabelSmoothing(logits *Tensor, targets []int, ignoreIndex int, smoothing float32) *Tensor {
	useCUDA := dispatchBackend("cross_entropy_label_smoothing", logits.Device)
	if smoothing < 0 || smoothing >= 1 || math.IsNaN(float64(smoothing)) {
		panic("autograd: label smoothing must be in [0, 1)")
	}
	if smoothing == 0 {
		return CrossEntropy(logits, targets, ignoreIndex)
	}
	logits = logits.Contiguous()
	if len(logits.Shape) < 1 {
		panic("autograd: cross entropy rank")
	}
	classes := logits.Shape[len(logits.Shape)-1]
	if classes < 1 {
		panic("autograd: cross entropy empty class axis")
	}
	rows := logits.Numel() / classes
	if len(targets) != rows {
		panic("autograd: cross entropy target shape")
	}
	for _, id := range targets {
		if id != ignoreIndex && (id < 0 || id >= classes) {
			panic("autograd: cross entropy target index")
		}
	}
	if useCUDA {
		ids := make([]int32, rows)
		for i, id := range targets {
			ids[i] = int32(id)
		}
		idBuf := mustAlloc(rows)
		if rows > 0 {
			if err := idBuf.CopyFromHost(unsafe.Slice((*byte)(unsafe.Pointer(&ids[0])), rows*4)); err != nil {
				panic(err)
			}
		}
		acc := mustAlloc(2)
		if err := acc.Memset(0, acc.Size()); err != nil {
			panic(err)
		}
		out := mustAlloc(1)
		xp, ip, ap, yp := ptr(logits.buf), ptr(idBuf), ptr(acc), ptr(out)
		r, c, ig := int32(rows), int32(classes), int32(ignoreIndex)
		launch("ce_smooth_f", rows*32, unsafe.Pointer(&xp), unsafe.Pointer(&ip), unsafe.Pointer(&ap), unsafe.Pointer(&r), unsafe.Pointer(&c), unsafe.Pointer(&ig), unsafe.Pointer(&smoothing))
		launch("ce_finish", 1, unsafe.Pointer(&ap), unsafe.Pointer(&yp))
		res := resultGPU(out, []int{}, []*Tensor{logits}, func(g *cuda.Buffer) {
			if dx := logits.ensureGradGPU(); dx != nil {
				gp, dp := ptr(g), ptr(dx)
				launch("ce_smooth_b", rows*32, unsafe.Pointer(&xp), unsafe.Pointer(&ip), unsafe.Pointer(&ap), unsafe.Pointer(&gp), unsafe.Pointer(&dp), unsafe.Pointer(&r), unsafe.Pointer(&c), unsafe.Pointer(&ig), unsafe.Pointer(&smoothing))
			}
		})
		if res.RequiresGrad {
			res.aux = []*cuda.Buffer{idBuf, acc}
		} else {
			idBuf.Free()
			acc.Free()
		}
		return res
	}

	targets = append([]int(nil), targets...)
	rowLosses := cpuAllocUninit(rows)
	defer cpuRelease(rowLosses)
	invClasses := 1 / float32(classes)
	oneMinusSmooth := 1 - smoothing
	parallelForWork(rows, classes, func(startRow, endRow int) {
		var scratch []float32
		if useCPUAVX2 && classes >= 8 {
			scratch = cpuAllocUninit(classes)
			defer cpuRelease(scratch)
		}
		for row := startRow; row < endRow; row++ {
			id := targets[row]
			if id == ignoreIndex {
				rowLosses[row] = 0
				continue
			}
			base := row * classes
			rowData := logits.Data[base : base+classes]
			mx := float32(math.Inf(-1))
			kMax := 0
			if useCPUAVX2 && classes >= 8 {
				mx = maxAVX(&rowData[0], classes)
				kMax = classes &^ 7
			}
			for ; kMax < classes; kMax++ {
				if rowData[kMax] > mx {
					mx = rowData[kMax]
				}
			}
			var sum, sumDiff float32
			j := 0
			if scratch != nil && !math.IsNaN(float64(mx)) && !math.IsInf(float64(mx), 0) {
				sum = expSubMaxAVX(&scratch[0], &rowData[0], classes, mx)
				j = classes &^ 7
			}
			for ; j < classes; j++ {
				sum += float32(math.Exp(float64(rowData[j] - mx)))
			}
			for _, x := range rowData {
				sumDiff += x - mx
			}
			lse := float32(math.Log(float64(sum)))
			nll := (mx - rowData[id]) + lse
			uni := lse - sumDiff*invClasses
			rowLosses[row] = oneMinusSmooth*nll + smoothing*uni
		}
	})
	count := 0
	var loss float32
	for row, id := range targets {
		if id == ignoreIndex {
			continue
		}
		loss += rowLosses[row]
		count++
	}
	if count > 0 {
		loss /= float32(count)
	} else {
		loss = float32(math.NaN())
	}
	v := cpuAlloc(1)
	v[0] = loss
	return result(v, []int{}, []*Tensor{logits}, func(g []float32) {
		grad := logits.ensureGradCPU()
		if grad == nil || count == 0 {
			return
		}
		invCount := g[0] / float32(count)
		uniShift := invCount * smoothing * invClasses
		targetShift := invCount * oneMinusSmooth
		parallelForWork(rows, classes, func(startRow, endRow int) {
			scratch := cpuAllocUninit(classes)
			defer cpuRelease(scratch)
			for row := startRow; row < endRow; row++ {
				id := targets[row]
				if id == ignoreIndex {
					continue
				}
				base := row * classes
				rowData := logits.Data[base : base+classes]
				dr := grad[base : base+classes]
				mx := float32(math.Inf(-1))
				kMax := 0
				if useCPUAVX2 && classes >= 8 {
					mx = maxAVX(&rowData[0], classes)
					kMax = classes &^ 7
				}
				for ; kMax < classes; kMax++ {
					if rowData[kMax] > mx {
						mx = rowData[kMax]
					}
				}
				var sum float32
				j := 0
				if useCPUAVX2 && classes >= 8 && !math.IsNaN(float64(mx)) && !math.IsInf(float64(mx), 0) {
					sum = expSubMaxAVX(&scratch[0], &rowData[0], classes, mx)
					j = classes &^ 7
				}
				for ; j < classes; j++ {
					e := float32(math.Exp(float64(rowData[j] - mx)))
					scratch[j] = e
					sum += e
				}
				scale := invCount / sum
				j = 0
				if useCPUAVX2 && classes >= 8 {
					affineAVX(&scratch[0], &scratch[0], classes, scale, -uniShift)
					addAccumAVX(&dr[0], &scratch[0], classes)
					j = classes &^ 7
				}
				for ; j < classes; j++ {
					dr[j] += scratch[j]*scale - uniShift
				}
				dr[id] -= targetShift
			}
		})
	})
}
