package autograd

import (
	encodingbinary "encoding/binary"
	"math"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func TestSafeTensorsF16AndBF16Read(t *testing.T) {
	// F16 values: 1.5 (0x3e00), -2.0 (0xc000), 0.0 (0x0000), smallest subnormal 2^-24 (0x0001), +Inf (0x7c00)
	f16Bits := []uint16{0x3e00, 0xc000, 0x0000, 0x0001, 0x7c00}
	// BF16 values: 1.5 (0x3fc0), -3.25 (0xc050), 0.0 (0x0000)
	bf16Bits := []uint16{0x3fc0, 0xc050, 0x0000}

	payload := make([]byte, len(f16Bits)*2+len(bf16Bits)*2)
	for i, b := range f16Bits {
		encodingbinary.LittleEndian.PutUint16(payload[i*2:], b)
	}
	bfOff := len(f16Bits) * 2
	for i, b := range bf16Bits {
		encodingbinary.LittleEndian.PutUint16(payload[bfOff+i*2:], b)
	}
	path := writeIOAuditSafeFixture(t, map[string]safeHeader{
		"half": {DType: "F16", Shape: []int{len(f16Bits)}, Offsets: [2]int{0, bfOff}},
		"bf":   {DType: "BF16", Shape: []int{len(bf16Bits)}, Offsets: [2]int{bfOff, len(payload)}},
	}, payload)

	entries, _, err := readSafetensors(path)
	if err != nil {
		t.Fatalf("readSafetensors F16/BF16: %v", err)
	}
	wantF16 := []float32{1.5, -2.0, 0.0, float32(math.Ldexp(1, -24)), float32(math.Inf(1))}
	gotF16 := entries["half"].Values
	for i, w := range wantF16 {
		if math.IsInf(float64(w), 1) {
			if !math.IsInf(float64(gotF16[i]), 1) {
				t.Fatalf("F16[%d]=%g want +Inf", i, gotF16[i])
			}
			continue
		}
		if gotF16[i] != w {
			t.Fatalf("F16[%d]=%g want %g", i, gotF16[i], w)
		}
	}
	wantBF := []float32{1.5, -3.25, 0.0}
	gotBF := entries["bf"].Values
	for i, w := range wantBF {
		if gotBF[i] != w {
			t.Fatalf("BF16[%d]=%g want %g", i, gotBF[i], w)
		}
	}
}

func TestCPUPureGoFallbackParity(t *testing.T) {
	if !useCPUAVX2 {
		t.Skip("AVX2 not active")
	}
	xData := make([]float32, 4*19)
	wData := make([]float32, 19)
	bData := make([]float32, 19)
	for i := range xData {
		xData[i] = float32((i%13)-6) * 0.25
	}
	for i := range wData {
		wData[i] = 0.8 + float32(i)*0.03
		bData[i] = float32(i-9) * 0.05
	}

	run := func(avx bool) (lnY, lnDX, rmsY, rmsDX, adamP []float32) {
		orig := useCPUAVX2
		useCPUAVX2 = avx
		defer func() { useCPUAVX2 = orig }()

		x1, _ := New(xData, []int{4, 19}, tensor.CPU, true)
		w1, _ := New(wData, []int{19}, tensor.CPU, true)
		b1, _ := New(bData, []int{19}, tensor.CPU, true)
		y1 := LayerNorm(x1, w1, b1, 1e-5)
		lnY = append([]float32(nil), y1.Data...)
		l1 := Sum(Mul(y1, SiLU(y1)), 0, 1)
		_ = l1.Backward()
		lnDX = append([]float32(nil), x1.Grad...)
		l1.ReleaseGraph()
		x1.Close()
		w1.Close()
		b1.Close()

		x2, _ := New(xData, []int{4, 19}, tensor.CPU, true)
		w2, _ := New(wData, []int{19}, tensor.CPU, true)
		y2 := RMSNormLast(x2, w2, 1e-5)
		rmsY = append([]float32(nil), y2.Data...)
		l2 := Sum(Mul(y2, y2), 0, 1)
		_ = l2.Backward()
		rmsDX = append([]float32(nil), x2.Grad...)
		ClipGradNorm([]Parameter{{Name: "x2", Value: x2}}, 1.0)
		opt := NewAdamW([]Parameter{{Name: "x2", Value: x2}}, 0.01, 0.01)
		opt.Step()
		adamP = append([]float32(nil), x2.Data...)
		l2.ReleaseGraph()
		x2.Close()
		w2.Close()
		return
	}

	lnY1, lnDX1, rmsY1, rmsDX1, adamP1 := run(true)
	lnY0, lnDX0, rmsY0, rmsDX0, adamP0 := run(false)
	check := func(name string, got, want []float32) {
		t.Helper()
		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > 1e-5 {
				t.Fatalf("%s[%d]: avx=%g pure=%g", name, i, got[i], want[i])
			}
		}
	}
	check("LayerNorm.Y", lnY1, lnY0)
	check("LayerNorm.dX", lnDX1, lnDX0)
	check("RMSNorm.Y", rmsY1, rmsY0)
	check("RMSNorm.dX", rmsDX1, rmsDX0)
	check("AdamW.P", adamP1, adamP0)
}
