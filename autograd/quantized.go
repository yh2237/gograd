package autograd

import (
	"fmt"
	"math"

	"github.com/yh2237/gograd/tensor"
)

// QuantizedLinear stores per-row symmetrically quantized int8 weights [out, in]
// and runs on-the-fly dequantized CPU inference (AVX2 accelerated on amd64).
type QuantizedLinear struct {
	InFeatures  int
	OutFeatures int
	WeightQ     []int8
	Scales      []float32
	Bias        []float32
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
	return &QuantizedLinear{
		InFeatures:  inF,
		OutFeatures: outF,
		WeightQ:     q,
		Scales:      scales,
		Bias:        bVals,
	}, nil
}

// QuantizeInt8 converts a LinearLayer to an int8-quantized inference layer.
func (l *LinearLayer) QuantizeInt8() (*QuantizedLinear, error) {
	return QuantizeRowInt8(l.Weight, l.Bias)
}

// Forward applies quantized linear projection to CPU input [..., InFeatures].
func (q *QuantizedLinear) Forward(x *Tensor) *Tensor {
	if x == nil || x.Device != tensor.CPU || len(x.Shape) == 0 || x.Shape[len(x.Shape)-1] != q.InFeatures {
		panic("autograd: QuantizedLinear expects CPU tensor with last dim == InFeatures")
	}
	x = x.Contiguous()
	rows := x.Numel() / q.InFeatures
	inF, outF := q.InFeatures, q.OutFeatures
	outShape := make([]int, len(x.Shape))
	copy(outShape, x.Shape[:len(x.Shape)-1])
	outShape[len(x.Shape)-1] = outF
	out := cpuAllocUninit(rows * outF)
	xd := x.Data
	wq, scales, bias := q.WeightQ, q.Scales, q.Bias

	const block = 64
	outBlocks := (outF + block - 1) / block
	tasks := rows * outBlocks
	if tasks > 0 {
		work := min(block, outF) * inF
		parallelForWork(tasks, work, func(startTask, endTask int) {
			for task := startTask; task < endTask; task++ {
				r := task / outBlocks
				ob := task % outBlocks
				oStart := ob * block
				oEnd := min(oStart+block, outF)
				xr := xd[r*inF : (r+1)*inF]
				outRow := out[r*outF : (r+1)*outF]
				for o := oStart; o < oEnd; o++ {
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
		})
	}
	return result(out, outShape, []*Tensor{x}, nil)
}
