package autograd

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"unsafe"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

// QuantizedLinear stores per-row symmetrically quantized int8 weights [out, in]
// and runs on-the-fly dequantized CPU or CUDA inference.
type QuantizedLinear struct {
	InFeatures  int
	OutFeatures int
	WeightQ     []int8
	Scales      []float32
	Bias        []float32
	Device      tensor.Device
	dataGPU     *cuda.Buffer
	scalesGPU   *cuda.Buffer
	biasGPU     *cuda.Buffer
}

func (q *QuantizedLinear) validate() error {
	if q == nil || q.InFeatures < 1 || q.OutFeatures < 1 ||
		len(q.WeightQ) != q.InFeatures*q.OutFeatures ||
		len(q.Scales) != q.OutFeatures ||
		(q.Bias != nil && len(q.Bias) != q.OutFeatures) {
		return fmt.Errorf("autograd: invalid QuantizedLinear state")
	}
	return nil
}

func (q *QuantizedLinear) ToCUDA() error {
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

func (q *QuantizedLinear) Close() {
	if q == nil {
		return
	}
	freeQuantizedBuffers(&q.dataGPU, &q.scalesGPU, &q.biasGPU)
	q.Device = tensor.CPU
}

// QuantizeRowInt8 quantizes a 2D weight tensor [out, in] (and optional bias [out])
// into per-output-row symmetric int8 representation.
func QuantizeRowInt8(weight, bias *Tensor) (*QuantizedLinear, error) {
	if weight == nil || len(weight.Shape) != 2 {
		return nil, fmt.Errorf("autograd: QuantizeRowInt8 requires a 2D weight tensor")
	}
	wVals, err := weight.ToHost()
	if err != nil {
		return nil, err
	}
	outF, inF := weight.Shape[0], weight.Shape[1]
	if outF < 1 || inF < 1 {
		return nil, fmt.Errorf("autograd: QuantizeRowInt8 requires positive dimensions")
	}
	q := make([]int8, outF*inF)
	scales := make([]float32, outF)
	for r := 0; r < outF; r++ {
		row := wVals[r*inF : (r+1)*inF]
		var maxAbs float32
		for _, v := range row {
			if av := float32(math.Abs(float64(v))); av > maxAbs {
				maxAbs = av
			}
		}
		if maxAbs == 0 {
			scales[r] = 0
			continue
		}
		scale := maxAbs / 127.0
		invScale := 1.0 / scale
		scales[r] = scale
		qRow := q[r*inF : (r+1)*inF]
		for c, v := range row {
			iv := int(math.Round(float64(v * invScale)))
			if iv > 127 {
				iv = 127
			} else if iv < -127 {
				iv = -127
			}
			qRow[c] = int8(iv)
		}
	}
	var bVals []float32
	if bias != nil {
		if len(bias.Shape) != 1 || bias.Shape[0] != outF {
			return nil, fmt.Errorf("autograd: QuantizeRowInt8 bias shape mismatch")
		}
		bVals, err = bias.ToHost()
		if err != nil {
			return nil, err
		}
	}
	ql := &QuantizedLinear{
		InFeatures:  inF,
		OutFeatures: outF,
		WeightQ:     q,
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

// QuantizeInt8 converts a LinearLayer to an int8-quantized inference layer.
func (l *LinearLayer) QuantizeInt8() (*QuantizedLinear, error) {
	return QuantizeRowInt8(l.Weight, l.Bias)
}

// Forward applies quantized linear projection to input [..., InFeatures].
func (q *QuantizedLinear) Forward(x *Tensor) *Tensor {
	if q == nil || q.InFeatures < 1 || q.OutFeatures < 1 {
		panic("autograd: invalid QuantizedLinear")
	}
	if x == nil || len(x.Shape) == 0 || x.Shape[len(x.Shape)-1] != q.InFeatures {
		panic("autograd: QuantizedLinear expects tensor with last dim == InFeatures")
	}
	device := q.Device
	if device == "" {
		device = tensor.CPU
	}
	if device == tensor.CUDA {
		if x.Device != tensor.CUDA {
			panic("autograd: QuantizedLinear expects CUDA tensor with last dim == InFeatures")
		}
	} else if device == tensor.CPU {
		if x.Device != tensor.CPU {
			panic("autograd: QuantizedLinear expects CPU tensor with last dim == InFeatures")
		}
	} else {
		panic("autograd: invalid QuantizedLinear device")
	}
	x = x.Contiguous()
	rows := x.Numel() / q.InFeatures
	inF, outF := q.InFeatures, q.OutFeatures
	outShape := make([]int, len(x.Shape))
	copy(outShape, x.Shape[:len(x.Shape)-1])
	outShape[len(x.Shape)-1] = outF
	if device == tensor.CUDA {
		return q.forwardCUDA(x, rows, outShape)
	}
	out := cpuAllocUninit(rows * outF)
	xd := x.Data
	wq, scales, bias := q.WeightQ, q.Scales, q.Bias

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
				if useCPUAVX2 && inF >= 8 && rEnd-rStart == 4 {
					x0 := xd[(rStart+0)*inF : (rStart+1)*inF]
					x1 := xd[(rStart+1)*inF : (rStart+2)*inF]
					x2 := xd[(rStart+2)*inF : (rStart+3)*inF]
					x3 := xd[(rStart+3)*inF : (rStart+4)*inF]
					y0 := out[(rStart+0)*outF : (rStart+1)*outF]
					y1 := out[(rStart+1)*outF : (rStart+2)*outF]
					y2 := out[(rStart+2)*outF : (rStart+3)*outF]
					y3 := out[(rStart+3)*outF : (rStart+4)*outF]
					var sums [4]float32
					tail := inF &^ 7
					for o := oStart; o < oEnd; o++ {
						qr := wq[o*inF : (o+1)*inF]
						dotInt8F32x4AVX(&x0[0], &x1[0], &x2[0], &x3[0], &qr[0], inF, &sums[0])
						s0, s1, s2, s3 := sums[0], sums[1], sums[2], sums[3]
						for k := tail; k < inF; k++ {
							qf := float32(qr[k])
							s0 += x0[k] * qf
							s1 += x1[k] * qf
							s2 += x2[k] * qf
							s3 += x3[k] * qf
						}
						sc := scales[o]
						var bv float32
						if bias != nil {
							bv = bias[o]
						}
						y0[o] = s0*sc + bv
						y1[o] = s1*sc + bv
						y2[o] = s2*sc + bv
						y3[o] = s3*sc + bv
					}
					continue
				}
				for r := rStart; r < rEnd; r++ {
					xr := xd[r*inF : (r+1)*inF]
					outRow := out[r*outF : (r+1)*outF]
					o := oStart
					if useCPUAVX2 && inF >= 8 {
						var sums [4]float32
						tail := inF &^ 7
						for ; o+4 <= oEnd; o += 4 {
							q0 := wq[(o+0)*inF : (o+1)*inF]
							q1 := wq[(o+1)*inF : (o+2)*inF]
							q2 := wq[(o+2)*inF : (o+3)*inF]
							q3 := wq[(o+3)*inF : (o+4)*inF]
							dotInt8F32o4AVX(&xr[0], &q0[0], &q1[0], &q2[0], &q3[0], inF, &sums[0])
							s0, s1, s2, s3 := sums[0], sums[1], sums[2], sums[3]
							for k := tail; k < inF; k++ {
								xv := xr[k]
								s0 += xv * float32(q0[k])
								s1 += xv * float32(q1[k])
								s2 += xv * float32(q2[k])
								s3 += xv * float32(q3[k])
							}
							if bias != nil {
								outRow[o+0] = s0*scales[o+0] + bias[o+0]
								outRow[o+1] = s1*scales[o+1] + bias[o+1]
								outRow[o+2] = s2*scales[o+2] + bias[o+2]
								outRow[o+3] = s3*scales[o+3] + bias[o+3]
							} else {
								outRow[o+0] = s0 * scales[o+0]
								outRow[o+1] = s1 * scales[o+1]
								outRow[o+2] = s2 * scales[o+2]
								outRow[o+3] = s3 * scales[o+3]
							}
						}
					}
					for ; o < oEnd; o++ {
						qr := wq[o*inF : (o+1)*inF]
						var sum float32
						k := 0
						if useCPUAVX2 && inF >= 8 {
							sum = dotInt8F32AVX(&xr[0], &qr[0], inF)
							k = inF &^ 7
						}
						for ; k < inF; k++ {
							sum += xr[k] * float32(qr[k])
						}
						val := sum * scales[o]
						if bias != nil {
							val += bias[o]
						}
						outRow[o] = val
					}
				}
			}
		})
	}
	return result(out, outShape, []*Tensor{x}, nil)
}

func (q *QuantizedLinear) forwardCUDA(x *Tensor, rows int, outShape []int) *Tensor {
	if q.dataGPU == nil || q.scalesGPU == nil || (q.Bias != nil && q.biasGPU == nil) {
		panic("autograd: QuantizedLinear CUDA buffers not uploaded")
	}
	out := mustAlloc(rows * q.OutFeatures)
	if rows > 0 && q.OutFeatures > 0 && q.InFeatures > 0 {
		xp, wp, sp := ptr(x.buf), ptr(q.dataGPU), ptr(q.scalesGPU)
		bp, op := ptr(q.biasGPU), ptr(out)
		r32, i32, o32 := int32(rows), int32(q.InFeatures), int32(q.OutFeatures)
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
		quantizedLaunchGrid("q8_linear_f", grid, [3]int{256, 1, 1},
			unsafe.Pointer(&xp), unsafe.Pointer(&wp), unsafe.Pointer(&sp),
			unsafe.Pointer(&bp), unsafe.Pointer(&op),
			unsafe.Pointer(&r32), unsafe.Pointer(&i32), unsafe.Pointer(&o32),
			unsafe.Pointer(&hasBias))
	}
	return resultGPU(out, outShape, []*Tensor{x}, nil)
}

func QuantizeLinearLayersInt8(layers map[string]*LinearLayer) (map[string]*QuantizedLinear, error) {
	out := make(map[string]*QuantizedLinear, len(layers))
	for name, l := range layers {
		if l == nil {
			return nil, fmt.Errorf("autograd: nil LinearLayer %q", name)
		}
		ql, err := l.QuantizeInt8()
		if err != nil {
			return nil, fmt.Errorf("autograd: quantize %q: %w", name, err)
		}
		out[name] = ql
	}
	return out, nil
}

const quantizedInt8Magic = "GGQ8"

func writeAtomicFile(path string, data []byte) error {
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, ".gograd-q-*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func (q *QuantizedLinear) SaveFile(path string) error {
	if q == nil || q.InFeatures < 1 || q.OutFeatures < 1 ||
		len(q.WeightQ) != q.InFeatures*q.OutFeatures || len(q.Scales) != q.OutFeatures ||
		(q.Bias != nil && len(q.Bias) != q.OutFeatures) {
		return fmt.Errorf("autograd: invalid QuantizedLinear state")
	}
	hasBias := uint32(0)
	biasBytes := 0
	if q.Bias != nil {
		hasBias = 1
		biasBytes = len(q.Bias) * 4
	}
	buf := make([]byte, 16+len(q.WeightQ)+len(q.Scales)*4+biasBytes)
	copy(buf[0:4], quantizedInt8Magic)
	binary.LittleEndian.PutUint32(buf[4:8], uint32(q.InFeatures))
	binary.LittleEndian.PutUint32(buf[8:12], uint32(q.OutFeatures))
	binary.LittleEndian.PutUint32(buf[12:16], hasBias)
	off := 16
	for _, v := range q.WeightQ {
		buf[off] = byte(v)
		off++
	}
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

func LoadQuantizedLinear(path string) (*QuantizedLinear, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(data) < 16 || string(data[0:4]) != quantizedInt8Magic {
		return nil, fmt.Errorf("autograd: invalid quantized int8 file")
	}
	inF := int(binary.LittleEndian.Uint32(data[4:8]))
	outF := int(binary.LittleEndian.Uint32(data[8:12]))
	hasBias := binary.LittleEndian.Uint32(data[12:16])
	if inF < 1 || outF < 1 || (hasBias != 0 && hasBias != 1) {
		return nil, fmt.Errorf("autograd: invalid quantized int8 header")
	}
	wCount := int64(inF) * int64(outF)
	want := int64(16) + wCount + int64(outF)*4
	if hasBias == 1 {
		want += int64(outF) * 4
	}
	if int64(len(data)) != want {
		return nil, fmt.Errorf("autograd: quantized int8 file size mismatch")
	}
	off := 16
	wq := make([]int8, wCount)
	for i := range wq {
		wq[i] = int8(data[off])
		off++
	}
	scales := make([]float32, outF)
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
	return &QuantizedLinear{
		InFeatures:  inF,
		OutFeatures: outF,
		WeightQ:     wq,
		Scales:      scales,
		Bias:        bias,
		Device:      tensor.CPU,
	}, nil
}
