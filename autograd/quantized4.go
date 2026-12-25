package autograd

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

// QuantizedLinear4 stores group-wise symmetrically quantized int4 weights
// ([-8, 7] biased by +8, packed per 16 elements) for CPU or CUDA inference.
type QuantizedLinear4 struct {
	InFeatures  int
	OutFeatures int
	GroupSize   int
	RowBytes    int
	WeightQ     []uint8
	Scales      []float32
	Bias        []float32
	Device      tensor.Device
	dataGPU     *cuda.Buffer
	scalesGPU   *cuda.Buffer
	biasGPU     *cuda.Buffer
}

func (q *QuantizedLinear4) validate() error {
	if q == nil || q.InFeatures < 1 || q.OutFeatures < 1 || q.GroupSize < 16 || q.GroupSize%16 != 0 {
		return fmt.Errorf("autograd: invalid QuantizedLinear4 state")
	}
	numGroups := (q.InFeatures + q.GroupSize - 1) / q.GroupSize
	if q.RowBytes != int4RowBytes(q.InFeatures) || len(q.WeightQ) != q.OutFeatures*q.RowBytes ||
		len(q.Scales) != q.OutFeatures*numGroups || (q.Bias != nil && len(q.Bias) != q.OutFeatures) {
		return fmt.Errorf("autograd: invalid QuantizedLinear4 buffers")
	}
	return nil
}

func (q *QuantizedLinear4) ToCUDA() error {
	if err := q.validate(); err != nil {
		return err
	}
	if q.Device == tensor.CUDA && q.dataGPU != nil && q.scalesGPU != nil && (q.Bias == nil || q.biasGPU != nil) {
		return nil
	}
	if !cuda.Available() {
		return cuda.ErrUnavailable
	}
	q.Close()
	data, err := quantizedUploadBuffer(quantizedRawBytes(q.WeightQ))
	if err != nil {
		return err
	}
	scales, err := quantizedUploadBuffer(quantizedRawBytes(q.Scales))
	if err != nil {
		data.Free()
		return err
	}
	var bias *cuda.Buffer
	if q.Bias != nil {
		bias, err = quantizedUploadBuffer(quantizedRawBytes(q.Bias))
		if err != nil {
			data.Free()
			scales.Free()
			return err
		}
	}
	q.dataGPU, q.scalesGPU, q.biasGPU = data, scales, bias
	q.Device = tensor.CUDA
	return nil
}

func (q *QuantizedLinear4) Close() {
	if q == nil {
		return
	}
	freeQuantizedBuffers(&q.dataGPU, &q.scalesGPU, &q.biasGPU)
	q.Device = tensor.CPU
}

func int4RowBytes(inF int) int {
	full16 := inF &^ 15
	rem := inF - full16
	return full16/2 + (rem+1)/2
}

func packInt4Segment(dst []uint8, q []int8) {
	n := len(q)
	full16 := n &^ 15
	for i := 0; i < full16; i += 16 {
		base := i / 2
		for j := 0; j < 8; j++ {
			lo := uint8(q[i+j] + 8)
			hi := uint8(q[i+8+j] + 8)
			dst[base+j] = (lo & 0x0f) | ((hi & 0x0f) << 4)
		}
	}
	byteOff := full16 / 2
	for i := full16; i < n; i += 2 {
		lo := uint8(q[i] + 8)
		hi := uint8(8)
		if i+1 < n {
			hi = uint8(q[i+1] + 8)
		}
		dst[byteOff] = (lo & 0x0f) | ((hi & 0x0f) << 4)
		byteOff++
	}
}

func dotInt4SegmentScalar(x []float32, packed []uint8, n int) float32 {
	var sum float32
	full16 := n &^ 15
	for i := 0; i < full16; i += 16 {
		base := i / 2
		for j := 0; j < 8; j++ {
			b := packed[base+j]
			q0 := float32(int(b&0x0f) - 8)
			q1 := float32(int(b>>4) - 8)
			sum += x[i+j]*q0 + x[i+8+j]*q1
		}
	}
	byteOff := full16 / 2
	for i := full16; i < n; i += 2 {
		b := packed[byteOff]
		byteOff++
		sum += x[i] * float32(int(b&0x0f)-8)
		if i+1 < n {
			sum += x[i+1] * float32(int(b>>4)-8)
		}
	}
	return sum
}

func dotInt4TailScalar(x []float32, packed []uint8, full16, n int) float32 {
	var sum float32
	byteOff := full16 / 2
	for i := full16; i < n; i += 2 {
		b := packed[byteOff]
		byteOff++
		sum += x[i] * float32(int(b&0x0f)-8)
		if i+1 < n {
			sum += x[i+1] * float32(int(b>>4)-8)
		}
	}
	return sum
}

// QuantizeGroupInt4 quantizes a 2D weight tensor [out, in] into group-wise
// symmetric int4 representation. groupSize == 0 defaults to 32.
func QuantizeGroupInt4(weight, bias *Tensor, groupSize int) (*QuantizedLinear4, error) {
	if weight == nil || len(weight.Shape) != 2 {
		return nil, fmt.Errorf("autograd: QuantizeGroupInt4 requires a 2D weight tensor")
	}
	if groupSize == 0 {
		groupSize = 32
	}
	if groupSize < 16 || groupSize%16 != 0 {
		return nil, fmt.Errorf("autograd: QuantizeGroupInt4 groupSize must be a positive multiple of 16")
	}
	wVals, err := weight.ToHost()
	if err != nil {
		return nil, err
	}
	outF, inF := weight.Shape[0], weight.Shape[1]
	if outF < 1 || inF < 1 {
		return nil, fmt.Errorf("autograd: QuantizeGroupInt4 requires positive dimensions")
	}
	numGroups := (inF + groupSize - 1) / groupSize
	rowBytes := int4RowBytes(inF)
	packed := make([]uint8, outF*rowBytes)
	scales := make([]float32, outF*numGroups)
	qRow := make([]int8, inF)

	for r := 0; r < outF; r++ {
		row := wVals[r*inF : (r+1)*inF]
		for g := 0; g < numGroups; g++ {
			start := g * groupSize
			end := min(start+groupSize, inF)
			var maxAbs float32
			for _, v := range row[start:end] {
				if av := float32(math.Abs(float64(v))); av > maxAbs {
					maxAbs = av
				}
			}
			if maxAbs == 0 {
				scales[r*numGroups+g] = 0
				clear(qRow[start:end])
				continue
			}
			scale := maxAbs / 7.0
			invScale := 1.0 / scale
			scales[r*numGroups+g] = scale
			for c := start; c < end; c++ {
				iv := int(math.Round(float64(row[c] * invScale)))
				if iv > 7 {
					iv = 7
				} else if iv < -8 {
					iv = -8
				}
				qRow[c] = int8(iv)
			}
		}
		packInt4Segment(packed[r*rowBytes:(r+1)*rowBytes], qRow)
	}

	var bVals []float32
	if bias != nil {
		if len(bias.Shape) != 1 || bias.Shape[0] != outF {
			return nil, fmt.Errorf("autograd: QuantizeGroupInt4 bias shape mismatch")
		}
		bVals, err = bias.ToHost()
		if err != nil {
			return nil, err
		}
	}
	ql := &QuantizedLinear4{
		InFeatures:  inF,
		OutFeatures: outF,
		GroupSize:   groupSize,
		RowBytes:    rowBytes,
		WeightQ:     packed,
		Scales:      scales,
		Bias:        bVals,
		Device:      tensor.CPU,
	}
	if weight.Device == tensor.CUDA {
		if err := ql.ToCUDA(); err != nil {
			return nil, err
		}
	}
	return ql, nil
}

func (l *LinearLayer) QuantizeInt4(groupSize int) (*QuantizedLinear4, error) {
	return QuantizeGroupInt4(l.Weight, l.Bias, groupSize)
}

func QuantizeLinearLayersInt4(layers map[string]*LinearLayer, groupSize int) (map[string]*QuantizedLinear4, error) {
	out := make(map[string]*QuantizedLinear4, len(layers))
	for name, l := range layers {
		if l == nil {
			return nil, fmt.Errorf("autograd: nil LinearLayer %q", name)
		}
		ql, err := l.QuantizeInt4(groupSize)
		if err != nil {
			return nil, fmt.Errorf("autograd: quantize4 %q: %w", name, err)
		}
		out[name] = ql
	}
	return out, nil
}

func (q *QuantizedLinear4) Forward(x *Tensor) *Tensor {
	if q == nil || q.InFeatures < 1 || q.OutFeatures < 1 || q.GroupSize < 16 || q.GroupSize%16 != 0 {
		panic("autograd: invalid QuantizedLinear4")
	}
	if x == nil || len(x.Shape) == 0 || x.Shape[len(x.Shape)-1] != q.InFeatures {
		panic("autograd: QuantizedLinear4 expects tensor with last dim == InFeatures")
	}
	device := q.Device
	if device == "" {
		device = tensor.CPU
	}
	if device == tensor.CUDA {
		if x.Device != tensor.CUDA {
			panic("autograd: QuantizedLinear4 expects CUDA tensor with last dim == InFeatures")
		}
	} else if device == tensor.CPU {
		if x.Device != tensor.CPU {
			panic("autograd: QuantizedLinear4 expects CPU tensor with last dim == InFeatures")
		}
	} else {
		panic("autograd: invalid QuantizedLinear4 device")
	}
	x = x.Contiguous()
	rows := x.Numel() / q.InFeatures
	inF, outF, gs := q.InFeatures, q.OutFeatures, q.GroupSize
	numGroups := (inF + gs - 1) / gs
	outShape := make([]int, len(x.Shape))
	copy(outShape, x.Shape[:len(x.Shape)-1])
	outShape[len(x.Shape)-1] = outF
	if device == tensor.CUDA {
		if err := q.validate(); err != nil {
			panic(err)
		}
		return q.forwardCUDA(x, rows, outShape)
	}
	rowBytes := q.RowBytes
	out := cpuAllocUninit(rows * outF)
	xd := x.Data
	wq, scales, bias := q.WeightQ, q.Scales, q.Bias

	fullGroups := inF / gs
	groupBlocks := gs / 16
	const block = 64
	outBlocks := (outF + block - 1) / block
	rowGroups := (rows + 3) / 4
	tasks := rowGroups * outBlocks
	if tasks > 0 {
		work := min(block, outF) * inF * 4
		parallelForWork(tasks, work, func(startTask, endTask int) {
			for task := startTask; task < endTask; task++ {
				rg := task / outBlocks
				ob := task % outBlocks
				rStart := rg * 4
				rEnd := min(rStart+4, rows)
				oStart := ob * block
				oEnd := min(oStart+block, outF)

				if useCPUAVX2 && inF >= 16 && rEnd-rStart == 4 {
					x0 := xd[(rStart+0)*inF : (rStart+1)*inF]
					x1 := xd[(rStart+1)*inF : (rStart+2)*inF]
					x2 := xd[(rStart+2)*inF : (rStart+3)*inF]
					x3 := xd[(rStart+3)*inF : (rStart+4)*inF]
					y0 := out[(rStart+0)*outF : (rStart+1)*outF]
					y1 := out[(rStart+1)*outF : (rStart+2)*outF]
					y2 := out[(rStart+2)*outF : (rStart+3)*outF]
					y3 := out[(rStart+3)*outF : (rStart+4)*outF]
					var sums [4]float32
					remStart := fullGroups * gs
					remLen := inF - remStart
					remFull16 := remLen &^ 15
					for o := oStart; o < oEnd; o++ {
						pr := wq[o*rowBytes : (o+1)*rowBytes]
						scRow := scales[o*numGroups : (o+1)*numGroups]
						var a0, a1, a2, a3 float32
						if fullGroups > 0 {
							dotInt4GroupsF32x4AVX(&x0[0], &x1[0], &x2[0], &x3[0], &pr[0], &scRow[0], groupBlocks, fullGroups, &sums[0])
							a0, a1, a2, a3 = sums[0], sums[1], sums[2], sums[3]
						}
						if remLen > 0 {
							pSeg := pr[remStart/2:]
							sc := scRow[fullGroups]
							var s0, s1, s2, s3 float32
							if remFull16 > 0 {
								dotInt4F32x4AVX(&x0[remStart], &x1[remStart], &x2[remStart], &x3[remStart], &pSeg[0], remFull16, &sums[0])
								s0, s1, s2, s3 = sums[0], sums[1], sums[2], sums[3]
							}
							if remFull16 < remLen {
								s0 += dotInt4TailScalar(x0[remStart:inF], pSeg, remFull16, remLen)
								s1 += dotInt4TailScalar(x1[remStart:inF], pSeg, remFull16, remLen)
								s2 += dotInt4TailScalar(x2[remStart:inF], pSeg, remFull16, remLen)
								s3 += dotInt4TailScalar(x3[remStart:inF], pSeg, remFull16, remLen)
							}
							a0 += s0 * sc
							a1 += s1 * sc
							a2 += s2 * sc
							a3 += s3 * sc
						}
						var bv float32
						if bias != nil {
							bv = bias[o]
						}
						y0[o] = a0 + bv
						y1[o] = a1 + bv
						y2[o] = a2 + bv
						y3[o] = a3 + bv
					}
					continue
				}

				for r := rStart; r < rEnd; r++ {
					xr := xd[r*inF : (r+1)*inF]
					outRow := out[r*outF : (r+1)*outF]
					o := oStart
					if useCPUAVX2 && inF >= 16 {
						var sums [4]float32
						var args int4o4Args
						args.x = &xr[0]
						args.out = &sums[0]
						args.groupBlocks = groupBlocks
						args.numGroups = fullGroups
						remStart := fullGroups * gs
						remLen := inF - remStart
						remFull16 := remLen &^ 15
						remOff := remStart / 2
						for ; o+4 <= oEnd; o += 4 {
							p0 := wq[(o+0)*rowBytes : (o+1)*rowBytes]
							p1 := wq[(o+1)*rowBytes : (o+2)*rowBytes]
							p2 := wq[(o+2)*rowBytes : (o+3)*rowBytes]
							p3 := wq[(o+3)*rowBytes : (o+4)*rowBytes]
							sc0 := scales[(o+0)*numGroups : (o+1)*numGroups]
							sc1 := scales[(o+1)*numGroups : (o+2)*numGroups]
							sc2 := scales[(o+2)*numGroups : (o+3)*numGroups]
							sc3 := scales[(o+3)*numGroups : (o+4)*numGroups]
							var a0, a1, a2, a3 float32
							if fullGroups > 0 {
								args.p0, args.p1, args.p2, args.p3 = &p0[0], &p1[0], &p2[0], &p3[0]
								args.sc0, args.sc1, args.sc2, args.sc3 = &sc0[0], &sc1[0], &sc2[0], &sc3[0]
								dotInt4GroupsF32o4AVX(&args)
								a0, a1, a2, a3 = sums[0], sums[1], sums[2], sums[3]
							}
							if remLen > 0 {
								var s0, s1, s2, s3 float32
								if remFull16 > 0 {
									dotInt4F32o4AVX(&xr[remStart], &p0[remOff], &p1[remOff], &p2[remOff], &p3[remOff], remFull16, &sums[0])
									s0, s1, s2, s3 = sums[0], sums[1], sums[2], sums[3]
								}
								if remFull16 < remLen {
									xs := xr[remStart:inF]
									s0 += dotInt4TailScalar(xs, p0[remOff:], remFull16, remLen)
									s1 += dotInt4TailScalar(xs, p1[remOff:], remFull16, remLen)
									s2 += dotInt4TailScalar(xs, p2[remOff:], remFull16, remLen)
									s3 += dotInt4TailScalar(xs, p3[remOff:], remFull16, remLen)
								}
								a0 += s0 * sc0[fullGroups]
								a1 += s1 * sc1[fullGroups]
								a2 += s2 * sc2[fullGroups]
								a3 += s3 * sc3[fullGroups]
							}
							if bias != nil {
								outRow[o+0] = a0 + bias[o+0]
								outRow[o+1] = a1 + bias[o+1]
								outRow[o+2] = a2 + bias[o+2]
								outRow[o+3] = a3 + bias[o+3]
							} else {
								outRow[o+0] = a0
								outRow[o+1] = a1
								outRow[o+2] = a2
								outRow[o+3] = a3
							}
						}
					}
					for ; o < oEnd; o++ {
						pr := wq[o*rowBytes : (o+1)*rowBytes]
						scRow := scales[o*numGroups : (o+1)*numGroups]
						var acc float32
						for g := 0; g < numGroups; g++ {
							kStart := g * gs
							kLen := min(gs, inF-kStart)
							pSeg := pr[kStart/2:]
							var s float32
							if useCPUAVX2 && kLen >= 16 {
								full16 := kLen &^ 15
								s = dotInt4F32AVX(&xr[kStart], &pSeg[0], full16)
								if full16 < kLen {
									s += dotInt4TailScalar(xr[kStart:kStart+kLen], pSeg, full16, kLen)
								}
							} else {
								s = dotInt4SegmentScalar(xr[kStart:kStart+kLen], pSeg, kLen)
							}
							acc += s * scRow[g]
						}
						if bias != nil {
							acc += bias[o]
						}
						outRow[o] = acc
					}
				}
			}
		})
	}
	return result(out, outShape, []*Tensor{x}, nil)
}

func (q *QuantizedLinear4) forwardCUDA(x *Tensor, rows int, outShape []int) *Tensor {
	if q.dataGPU == nil || q.scalesGPU == nil || (q.Bias != nil && q.biasGPU == nil) {
		panic("autograd: QuantizedLinear4 CUDA buffers not uploaded")
	}
	out := mustAlloc(rows * q.OutFeatures)
	if rows > 0 && q.OutFeatures > 0 && q.InFeatures > 0 {
		xp, wp, sp := ptr(x.buf), ptr(q.dataGPU), ptr(q.scalesGPU)
		bp, op := ptr(q.biasGPU), ptr(out)
		numGroups := (q.InFeatures + q.GroupSize - 1) / q.GroupSize
		r32, i32, o32 := int32(rows), int32(q.InFeatures), int32(q.OutFeatures)
		g32, ng32, rb32 := int32(q.GroupSize), int32(numGroups), int32(q.RowBytes)
		hasBias := int32(0)
		if q.Bias != nil {
			hasBias = 1
		}
		var grid [3]int
		if rows <= 4 {
			const warpsPerBlock = 8
			grid = [3]int{(q.OutFeatures + warpsPerBlock - 1) / warpsPerBlock, rows, 1}
		} else {
			const tileOut, tileRows = 16, 16
			grid = [3]int{(q.OutFeatures + tileOut - 1) / tileOut, (rows + tileRows - 1) / tileRows, 1}
		}
		quantizedLaunchGrid("q4_linear_f", grid, [3]int{256, 1, 1},
			unsafe.Pointer(&xp), unsafe.Pointer(&wp), unsafe.Pointer(&sp),
			unsafe.Pointer(&bp), unsafe.Pointer(&op),
			unsafe.Pointer(&r32), unsafe.Pointer(&i32), unsafe.Pointer(&o32),
			unsafe.Pointer(&g32), unsafe.Pointer(&ng32), unsafe.Pointer(&rb32),
			unsafe.Pointer(&hasBias))
	}
	return resultGPU(out, outShape, []*Tensor{x}, nil)
}

const quantizedInt4Magic = "GGQ4"

func (q *QuantizedLinear4) SaveFile(path string) error {
	if q == nil || q.InFeatures < 1 || q.OutFeatures < 1 || q.GroupSize < 16 || q.GroupSize%16 != 0 {
		return fmt.Errorf("autograd: invalid QuantizedLinear4 state")
	}
	numGroups := (q.InFeatures + q.GroupSize - 1) / q.GroupSize
	rowBytes := int4RowBytes(q.InFeatures)
	if q.RowBytes != rowBytes || len(q.WeightQ) != q.OutFeatures*rowBytes ||
		len(q.Scales) != q.OutFeatures*numGroups || (q.Bias != nil && len(q.Bias) != q.OutFeatures) {
		return fmt.Errorf("autograd: invalid QuantizedLinear4 buffers")
	}
	hasBias := uint32(0)
	biasBytes := 0
	if q.Bias != nil {
		hasBias = 1
		biasBytes = len(q.Bias) * 4
	}
	buf := make([]byte, 20+len(q.WeightQ)+len(q.Scales)*4+biasBytes)
	copy(buf[0:4], quantizedInt4Magic)
	binary.LittleEndian.PutUint32(buf[4:8], uint32(q.InFeatures))
	binary.LittleEndian.PutUint32(buf[8:12], uint32(q.OutFeatures))
	binary.LittleEndian.PutUint32(buf[12:16], uint32(q.GroupSize))
	binary.LittleEndian.PutUint32(buf[16:20], hasBias)
	off := 20
	copy(buf[off:off+len(q.WeightQ)], q.WeightQ)
	off += len(q.WeightQ)
	for _, s := range q.Scales {
		binary.LittleEndian.PutUint32(buf[off:off+4], math.Float32bits(s))
		off += 4
	}
	for _, b := range q.Bias {
		binary.LittleEndian.PutUint32(buf[off:off+4], math.Float32bits(b))
		off += 4
	}
	return writeAtomicFile(path, buf)
}

func LoadQuantizedLinear4(path string) (*QuantizedLinear4, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(data) < 20 || string(data[0:4]) != quantizedInt4Magic {
		return nil, fmt.Errorf("autograd: invalid quantized int4 file")
	}
	inF := int(binary.LittleEndian.Uint32(data[4:8]))
	outF := int(binary.LittleEndian.Uint32(data[8:12]))
	gs := int(binary.LittleEndian.Uint32(data[12:16]))
	hasBias := binary.LittleEndian.Uint32(data[16:20])
	if inF < 1 || outF < 1 || gs < 16 || gs%16 != 0 || (hasBias != 0 && hasBias != 1) {
		return nil, fmt.Errorf("autograd: invalid quantized int4 header")
	}
	numGroups := (inF + gs - 1) / gs
	rowBytes := int4RowBytes(inF)
	wBytes := int64(outF) * int64(rowBytes)
	sCount := int64(outF) * int64(numGroups)
	want := int64(20) + wBytes + sCount*4
	if hasBias == 1 {
		want += int64(outF) * 4
	}
	if int64(len(data)) != want {
		return nil, fmt.Errorf("autograd: quantized int4 file size mismatch")
	}
	off := 20
	wq := append([]uint8(nil), data[off:off+int(wBytes)]...)
	off += int(wBytes)
	scales := make([]float32, sCount)
	for i := range scales {
		scales[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[off : off+4]))
		off += 4
	}
	var bias []float32
	if hasBias == 1 {
		bias = make([]float32, outF)
		for i := range bias {
			bias[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[off : off+4]))
			off += 4
		}
	}
	return &QuantizedLinear4{
		InFeatures:  inF,
		OutFeatures: outF,
		GroupSize:   gs,
		RowBytes:    rowBytes,
		WeightQ:     wq,
		Scales:      scales,
		Bias:        bias,
		Device:      tensor.CPU,
	}, nil
}
