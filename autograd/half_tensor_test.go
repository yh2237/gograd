package autograd

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/yh2237/gograd/cuda"
	"github.com/yh2237/gograd/tensor"
)

func TestDTypeHalfConstants(t *testing.T) {
	if Float16 != "float16" || BFloat16 != "bfloat16" {
		t.Fatalf("unexpected half dtypes: %q %q", Float16, BFloat16)
	}
	if Float16.String() != "float16" || BFloat16.String() != "bfloat16" {
		t.Fatalf("unexpected String: %q %q", Float16.String(), BFloat16.String())
	}
	if Float32.String() != "float32" || Float64.String() != "float64" || Int32.String() != "int32" || Int64.String() != "int64" || Bool.String() != "bool" {
		t.Fatal("existing dtype strings changed")
	}
}

func halfTestDevices(t *testing.T, run func(*testing.T, tensor.Device)) {
	t.Helper()
	for _, device := range []tensor.Device{tensor.CPU, tensor.CUDA} {
		t.Run(string(device), func(t *testing.T) {
			if device == tensor.CUDA {
				if !cuda.Available() {
					t.Skip("CUDA unavailable")
				}
				ctx, err := NewCUDAContext()
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(ctx.Close)
				before := cuda.MemoryStats().LiveBytes
				t.Cleanup(func() {
					if after := cuda.MemoryStats().LiveBytes; after != before {
						t.Errorf("CUDA live bytes changed: %d -> %d", before, after)
					}
				})
			}
			run(t, device)
		})
	}
}

func halfBitsOf(t *testing.T, h *HalfTensor) []uint16 {
	t.Helper()
	if h.Device == tensor.CPU {
		return append([]uint16(nil), h.Data...)
	}
	cpu, err := h.ToDevice(tensor.CPU)
	if err != nil {
		t.Fatal(err)
	}
	defer cpu.Close()
	return append([]uint16(nil), cpu.Data...)
}

func halfCheckNaNPattern(t *testing.T, bits uint16, name string) {
	t.Helper()
	if bits&0x7c00 != 0x7c00 || bits&0x03ff == 0 {
		t.Fatalf("%s: %#04x is not an F16 NaN", name, bits)
	}
}

func halfCheckBF16NaNPattern(t *testing.T, bits uint16, name string) {
	t.Helper()
	if bits&0x7f80 != 0x7f80 || bits&0x007f == 0 {
		t.Fatalf("%s: %#04x is not a BF16 NaN", name, bits)
	}
}

func TestHalfConversionAccuracy(t *testing.T) {
	negZero := float32(math.Copysign(0, -1))
	nan32 := math.Float32frombits(0x7fc12345)
	f16Cases := []struct {
		name string
		in   float32
		want uint16
		nan  bool
	}{
		{"zero", 0, 0x0000, false},
		{"negative_zero", negZero, 0x8000, false},
		{"one", 1, 0x3c00, false},
		{"negative_one", -1, 0xbc00, false},
		{"half", 0.5, 0x3800, false},
		{"one_point_five", 1.5, 0x3e00, false},
		{"max_finite", 65504, 0x7bff, false},
		{"overflow", 65520, 0x7c00, false},
		{"negative_overflow", -65520, 0xfc00, false},
		{"positive_inf", float32(math.Inf(1)), 0x7c00, false},
		{"negative_inf", float32(math.Inf(-1)), 0xfc00, false},
		{"min_normal", float32(math.Ldexp(1, -14)), 0x0400, false},
		{"min_subnormal", float32(math.Ldexp(1, -24)), 0x0001, false},
		{"underflow_tie_to_zero", float32(math.Ldexp(1, -25)), 0x0000, false},
		{"underflow_round_up", float32(math.Ldexp(3, -26)), 0x0001, false},
		{"tie_round_even_down", 1 + float32(math.Ldexp(1, -11)), 0x3c00, false},
		{"tie_round_even_up", 1 + 3*float32(math.Ldexp(1, -11)), 0x3c02, false},
		{"nan", nan32, 0, true},
	}
	bf16Cases := []struct {
		name string
		in   float32
		want uint16
		nan  bool
	}{
		{"zero", 0, 0x0000, false},
		{"negative_zero", negZero, 0x8000, false},
		{"one", 1, 0x3f80, false},
		{"negative_one", -1, 0xbf80, false},
		{"one_point_five", 1.5, 0x3fc0, false},
		{"max_finite_bf16", math.Float32frombits(0x7f7f0000), 0x7f7f, false},
		{"overflow", math.Float32frombits(0x7f7fffff), 0x7f80, false},
		{"negative_overflow", -math.Float32frombits(0x7f7fffff), 0xff80, false},
		{"positive_inf", float32(math.Inf(1)), 0x7f80, false},
		{"negative_inf", float32(math.Inf(-1)), 0xff80, false},
		{"tie_round_even_down", math.Float32frombits(0x3f808000), 0x3f80, false},
		{"tie_round_even_up", math.Float32frombits(0x3f818000), 0x3f82, false},
		{"subnormal_tie_to_zero", math.Float32frombits(0x00008000), 0x0000, false},
		{"nan", nan32, 0, true},
	}

	checkF16Bits := func(t *testing.T, got []uint16, tag string) {
		t.Helper()
		for i, c := range f16Cases {
			if c.nan {
				halfCheckNaNPattern(t, got[i], tag+" "+c.name)
			} else if got[i] != c.want {
				t.Fatalf("%s %s: bits=%#04x want %#04x", tag, c.name, got[i], c.want)
			}
		}
	}
	checkBF16Bits := func(t *testing.T, got []uint16, tag string) {
		t.Helper()
		for i, c := range bf16Cases {
			if c.nan {
				halfCheckBF16NaNPattern(t, got[i], tag+" "+c.name)
			} else if got[i] != c.want {
				t.Fatalf("%s %s: bits=%#04x want %#04x", tag, c.name, got[i], c.want)
			}
		}
	}

	// CPU encode.
	{
		vals := make([]float32, len(f16Cases))
		for i, c := range f16Cases {
			vals[i] = c.in
		}
		for _, dtype := range []DType{Float16, BFloat16} {
			var h *HalfTensor
			var err error
			if dtype == Float16 {
				h, err = NewFloat16(vals, []int{len(vals)}, tensor.CPU)
			} else {
				bfVals := make([]float32, len(bf16Cases))
				for i, c := range bf16Cases {
					bfVals[i] = c.in
				}
				h, err = NewBFloat16(bfVals, []int{len(bfVals)}, tensor.CPU)
			}
			if err != nil {
				t.Fatal(err)
			}
			if dtype == Float16 {
				checkF16Bits(t, h.Data, "cpu")
			} else {
				checkBF16Bits(t, h.Data, "cpu")
			}
			h.Close()
		}
	}

	// CPU decode with known bit patterns.
	{
		f16Decode := []struct {
			bits uint16
			want float32
			nan  bool
			neg  bool
		}{
			{0x0000, 0, false, false},
			{0x8000, 0, false, true},
			{0x3c00, 1, false, false},
			{0xbc00, -1, false, false},
			{0x0400, float32(math.Ldexp(1, -14)), false, false},
			{0x0001, float32(math.Ldexp(1, -24)), false, false},
			{0x03ff, float32(1023 * math.Ldexp(1, -24)), false, false},
			{0x7bff, 65504, false, false},
			{0x7c00, float32(math.Inf(1)), false, false},
			{0xfc00, float32(math.Inf(-1)), false, false},
			{0x7e00, 0, true, false},
		}
		bits := make([]uint16, len(f16Decode))
		for i, c := range f16Decode {
			bits[i] = c.bits
		}
		h, err := NewHalfFromBits(bits, []int{len(bits)}, Float16, tensor.CPU)
		if err != nil {
			t.Fatal(err)
		}
		got, err := h.ToHostFloat32()
		if err != nil {
			t.Fatal(err)
		}
		for i, c := range f16Decode {
			if c.nan {
				if !math.IsNaN(float64(got[i])) {
					t.Fatalf("f16 decode %#04x: got %v want NaN", c.bits, got[i])
				}
				continue
			}
			if got[i] != c.want || (c.neg && !math.Signbit(float64(got[i]))) {
				t.Fatalf("f16 decode %#04x: got %v want %v", c.bits, got[i], c.want)
			}
		}
		h.Close()

		bfBits := []uint16{0x0000, 0x8000, 0x3f80, 0xbf80, 0x7f80, 0xff80, 0x0001, 0x7fc0}
		bh, err := NewHalfFromBits(bfBits, []int{len(bfBits)}, BFloat16, tensor.CPU)
		if err != nil {
			t.Fatal(err)
		}
		gotBF, err := bh.ToHostFloat32()
		if err != nil {
			t.Fatal(err)
		}
		for i, b := range bfBits {
			if b == 0x7fc0 {
				if !math.IsNaN(float64(gotBF[i])) {
					t.Fatalf("bf16 decode NaN: got %v", gotBF[i])
				}
				continue
			}
			if math.Float32bits(gotBF[i]) != uint32(b)<<16 {
				t.Fatalf("bf16 decode %#04x: got bits %#08x", b, math.Float32bits(gotBF[i]))
			}
		}
		bh.Close()
	}

	if !cuda.Available() {
		return
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(ctx.Close)

	// CUDA encode matches reference bit patterns and CPU bits.
	for _, dtype := range []DType{Float16, BFloat16} {
		var vals []float32
		if dtype == Float16 {
			vals = make([]float32, len(f16Cases))
			for i, c := range f16Cases {
				vals[i] = c.in
			}
		} else {
			vals = make([]float32, len(bf16Cases))
			for i, c := range bf16Cases {
				vals[i] = c.in
			}
		}
		x := conv2dTestTensor(t, vals, []int{len(vals)}, tensor.CUDA, false)
		var h *HalfTensor
		if dtype == Float16 {
			h, err = x.ToFloat16()
		} else {
			h, err = x.ToBFloat16()
		}
		if err != nil {
			t.Fatal(err)
		}
		if h.Device != tensor.CUDA || h.Data != nil || h.buf == nil {
			t.Fatalf("%s CUDA conversion did not stay on device", dtype)
		}
		got := halfBitsOf(t, h)
		if dtype == Float16 {
			checkF16Bits(t, got, "cuda")
			cpu, err := NewFloat16(vals, []int{len(vals)}, tensor.CPU)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, cpu.Data) {
				t.Fatalf("F16 CUDA bits differ from CPU:\n got=%v\nwant=%v", got, cpu.Data)
			}
			cpu.Close()
		} else {
			checkBF16Bits(t, got, "cuda")
			cpu, err := NewBFloat16(vals, []int{len(vals)}, tensor.CPU)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, cpu.Data) {
				t.Fatalf("BF16 CUDA bits differ from CPU:\n got=%v\nwant=%v", got, cpu.Data)
			}
			cpu.Close()
		}
		h.Close()
	}

	// CUDA decode F16/BF16 bits back to FP32.
	{
		f16Decode := []uint16{0x0000, 0x8000, 0x3c00, 0xbc00, 0x0400, 0x0001, 0x03ff, 0x7bff, 0x7c00, 0xfc00, 0x7e00}
		h, err := NewHalfFromBits(f16Decode, []int{len(f16Decode)}, Float16, tensor.CUDA)
		if err != nil {
			t.Fatal(err)
		}
		f32, err := h.ToFloat32()
		if err != nil {
			t.Fatal(err)
		}
		if f32.Device != tensor.CUDA || f32.Buffer() == nil || f32.Data != nil {
			t.Fatal("F16 ToFloat32 did not stay on device")
		}
		got := conv2dHost(t, f32, false)
		want := make([]float32, len(f16Decode))
		for i, b := range f16Decode {
			want[i] = float16ToFloat32(b)
		}
		for i := range want {
			if math.IsNaN(float64(want[i])) {
				if !math.IsNaN(float64(got[i])) {
					t.Fatalf("CUDA f16 decode %#04x: got %v want NaN", f16Decode[i], got[i])
				}
				continue
			}
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("CUDA f16 decode %#04x: got %#08x want %#08x", f16Decode[i], math.Float32bits(got[i]), math.Float32bits(want[i]))
			}
		}
		f32.Close()
		h.Close()

		bfDecode := []uint16{0x0000, 0x8000, 0x3f80, 0xbf80, 0x7f80, 0xff80, 0x0001, 0x7fc0}
		bh, err := NewHalfFromBits(bfDecode, []int{len(bfDecode)}, BFloat16, tensor.CUDA)
		if err != nil {
			t.Fatal(err)
		}
		bf32, err := bh.ToFloat32()
		if err != nil {
			t.Fatal(err)
		}
		gotBF := conv2dHost(t, bf32, false)
		for i, b := range bfDecode {
			if b == 0x7fc0 {
				if !math.IsNaN(float64(gotBF[i])) {
					t.Fatalf("CUDA bf16 decode NaN: got %v", gotBF[i])
				}
				continue
			}
			if math.Float32bits(gotBF[i]) != uint32(b)<<16 {
				t.Fatalf("CUDA bf16 decode %#04x: got %#08x", b, math.Float32bits(gotBF[i]))
			}
		}
		bf32.Close()
		bh.Close()
	}
}

func TestHalfRoundTrip(t *testing.T) {
	halfTestDevices(t, func(t *testing.T, device tensor.Device) {
		negZero := float32(math.Copysign(0, -1))
		values := []float32{0, negZero, 1, -1, 0.5, -2, 1.5, 65504, 1e-4, -3.75, 0.1, 1234.5}
		shape := []int{3, 4}
		for _, dtype := range []DType{Float16, BFloat16} {
			t.Run(dtype.String(), func(t *testing.T) {
				var h *HalfTensor
				var err error
				if dtype == Float16 {
					h, err = NewFloat16(values, shape, device)
				} else {
					h, err = NewBFloat16(values, shape, device)
				}
				if err != nil {
					t.Fatal(err)
				}
				if h.DType != dtype || h.Device != device || !slices.Equal(h.Shape, shape) {
					t.Fatalf("unexpected metadata: dtype=%s device=%s shape=%v", h.DType, h.Device, h.Shape)
				}
				if h.Numel() != len(values) || h.Bytes() != len(values)*2 {
					t.Fatalf("Numel=%d Bytes=%d", h.Numel(), h.Bytes())
				}
				if device == tensor.CPU {
					if len(h.Data) != len(values) {
						t.Fatalf("CPU half storage len=%d", len(h.Data))
					}
				} else if h.Data != nil || h.buf == nil {
					t.Fatal("CUDA half tensor staged data on host")
				}

				convert := float32ToFloat16
				decode := float16ToFloat32
				if dtype == BFloat16 {
					convert = float32ToBFloat16
					decode = bfloat16ToFloat32
				}
				wantBits := make([]uint16, len(values))
				for i, v := range values {
					wantBits[i] = convert(v)
				}
				if gotBits := halfBitsOf(t, h); !slices.Equal(gotBits, wantBits) {
					t.Fatalf("bits=%v want %v", gotBits, wantBits)
				}
				gotHost, err := h.ToHostFloat32()
				if err != nil {
					t.Fatal(err)
				}
				for i, b := range wantBits {
					want := decode(b)
					if math.Float32bits(gotHost[i]) != math.Float32bits(want) {
						t.Fatalf("host[%d]=%v want %v", i, gotHost[i], want)
					}
				}

				f32, err := h.ToFloat32()
				if err != nil {
					t.Fatal(err)
				}
				if f32.DType != Float32 || f32.Device != device || !slices.Equal(f32.Shape, shape) {
					t.Fatalf("ToFloat32 metadata: dtype=%s device=%s shape=%v", f32.DType, f32.Device, f32.Shape)
				}
				if device == tensor.CUDA && (f32.Buffer() == nil || f32.Data != nil) {
					t.Fatal("CUDA ToFloat32 returned host data")
				}
				got32 := conv2dHost(t, f32, false)
				for i, b := range wantBits {
					want := decode(b)
					if math.Float32bits(got32[i]) != math.Float32bits(want) {
						t.Fatalf("float32[%d]=%v want %v", i, got32[i], want)
					}
				}
				f32.Close()

				if device == tensor.CUDA {
					moved, err := h.ToDevice(tensor.CPU)
					if err != nil {
						t.Fatal(err)
					}
					if moved.Device != tensor.CPU || moved.DType != dtype || !slices.Equal(moved.Shape, shape) {
						t.Fatalf("ToDevice metadata: %+v", moved)
					}
					if gotBits := halfBitsOf(t, moved); !slices.Equal(gotBits, wantBits) {
						t.Fatalf("ToDevice(CPU) bits=%v want %v", gotBits, wantBits)
					}
					back, err := moved.ToDevice(tensor.CUDA)
					if err != nil {
						t.Fatal(err)
					}
					if gotBits := halfBitsOf(t, back); !slices.Equal(gotBits, wantBits) {
						t.Fatalf("ToDevice roundtrip bits=%v want %v", gotBits, wantBits)
					}
					back.Close()
					moved.Close()
				} else {
					moved, err := h.ToDevice(tensor.CPU)
					if err != nil {
						t.Fatal(err)
					}
					if gotBits := halfBitsOf(t, moved); !slices.Equal(gotBits, wantBits) {
						t.Fatalf("ToDevice(CPU) bits=%v want %v", gotBits, wantBits)
					}
					moved.Close()
				}

				// Non-contiguous input conversion gathers in row-major order.
				baseVals := []float32{1, 2, 3, 4, 5, 6}
				base := conv2dTestTensor(t, baseVals, []int{2, 3}, device, false)
				view := Transpose(base, 0, 1)
				converted, err := view.ToFloat16()
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(converted.Shape, []int{3, 2}) {
					t.Fatalf("transposed conversion shape=%v", converted.Shape)
				}
				convertedHost, err := converted.ToHostFloat32()
				if err != nil {
					t.Fatal(err)
				}
				wantOrder := []float32{1, 4, 2, 5, 3, 6}
				for i, want := range wantOrder {
					if convertedHost[i] != want {
						t.Fatalf("transposed conversion[%d]=%v want %v", i, convertedHost[i], want)
					}
				}
				converted.Close()
				view.Close()

				h.Close()
				h.Close()
				if h.Data != nil || h.buf != nil {
					t.Fatal("Close did not release half tensor storage")
				}
			})
		}
	})
}

func halfExactValue(i int) float32 {
	return float32(((i*17+3)%33)-16) / 16
}

func halfExactInput(i int) float32 {
	return float32(((i*13+7)%17)-8) / 16
}

func TestHalfLinearParity(t *testing.T) {
	halfTestDevices(t, func(t *testing.T, device tensor.Device) {
		const in, out = 37, 19
		for _, dtype := range []DType{Float16, BFloat16} {
			for _, withBias := range []bool{false, true} {
				for _, shape := range [][]int{{5, in}, {2, 3, in}} {
					name := fmt.Sprintf("%s_bias%v_rank%d", dtype, withBias, len(shape))
					t.Run(name, func(t *testing.T) {
						wVals := make([]float32, out*in)
						for i := range wVals {
							wVals[i] = halfExactValue(i)
						}
						w := conv2dTestTensor(t, wVals, []int{out, in}, device, false)
						var b *Tensor
						if withBias {
							bVals := make([]float32, out)
							for i := range bVals {
								bVals[i] = float32(((i*7+5)%17)-8) / 16
							}
							b = conv2dTestTensor(t, bVals, []int{out}, device, false)
						}
						xVals := make([]float32, numel(shape))
						for i := range xVals {
							xVals[i] = halfExactInput(i)
						}
						x := conv2dTestTensor(t, xVals, shape, device, false)
						lin := &LinearLayer{Weight: w, Bias: b}
						ref := lin.Forward(x)
						defer ref.ReleaseGraph()

						hl, err := NewHalfLinear(lin, dtype)
						if err != nil {
							t.Fatal(err)
						}
						defer hl.Close()
						if hl.Weight == nil || hl.Weight.DType != dtype || hl.Weight.Device != device {
							t.Fatalf("unexpected half weight: %+v", hl.Weight)
						}
						if hl.Weight.Bytes() != out*in*2 || hl.Weight.Numel() != out*in {
							t.Fatalf("weight bytes=%d numel=%d", hl.Weight.Bytes(), hl.Weight.Numel())
						}
						if withBias {
							if hl.Bias == nil || hl.Bias == b || hl.Bias.Device != device {
								t.Fatal("bias was not cloned on the same device")
							}
							if !slices.Equal(hl.Bias.Data, b.Data) && device == tensor.CPU {
								t.Fatal("bias clone differs")
							}
						} else if hl.Bias != nil {
							t.Fatal("unexpected bias")
						}

						y := hl.Forward(x)
						defer y.ReleaseGraph()
						if !slices.Equal(y.Shape, ref.Shape) || y.Device != device {
							t.Fatalf("output shape=%v device=%s want shape=%v device=%s", y.Shape, y.Device, ref.Shape, device)
						}
						if device == tensor.CUDA && (y.Buffer() == nil || y.Data != nil) {
							t.Fatal("HalfLinear CUDA output staged on host")
						}
						got := conv2dHost(t, y, false)
						want := conv2dHost(t, ref, false)
						conv2dClose(t, name, got, want, 5e-4, 5e-4)
					})
				}
			}
		}
	})
}

func TestHalfCUDAMemoryFootprintAndLeaks(t *testing.T) {
	if !cuda.Available() {
		t.Skip("CUDA unavailable")
	}
	ctx, err := NewCUDAContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	const n = 1024 * 1024
	baseline := cuda.MemoryStats().LiveBytes
	data := make([]float32, n)
	for i := range data {
		data[i] = float32((i%17)-8) / 8
	}

	for _, dtype := range []DType{Float16, BFloat16} {
		var h *HalfTensor
		if dtype == Float16 {
			h, err = NewFloat16(data, []int{1024, 1024}, tensor.CUDA)
		} else {
			h, err = NewBFloat16(data, []int{1024, 1024}, tensor.CUDA)
		}
		if err != nil {
			t.Fatal(err)
		}
		delta := cuda.MemoryStats().LiveBytes - baseline
		if delta != 2*1024*1024 {
			t.Fatalf("%s 1024x1024 CUDA footprint=%d bytes want %d", dtype, delta, 2*1024*1024)
		}
		if h.Bytes() != 2*1024*1024 || h.Numel() != n {
			t.Fatalf("%s Bytes=%d Numel=%d", dtype, h.Bytes(), h.Numel())
		}
		h.Close()
		h.Close()
		if h.buf != nil || h.Data != nil {
			t.Fatalf("%s Close did not clear storage", dtype)
		}
		if live := cuda.MemoryStats().LiveBytes; live != baseline {
			t.Fatalf("%s leak after Close: %d != %d", dtype, live, baseline)
		}
	}

	f32, err := New(data, []int{1024, 1024}, tensor.CUDA, false)
	if err != nil {
		t.Fatal(err)
	}
	f32Delta := cuda.MemoryStats().LiveBytes - baseline
	if f32Delta != 4*1024*1024 {
		t.Fatalf("FP32 1024x1024 footprint=%d bytes want %d", f32Delta, 4*1024*1024)
	}
	f32.Close()
	if live := cuda.MemoryStats().LiveBytes; live != baseline {
		t.Fatalf("FP32 leak after Close: %d != %d", live, baseline)
	}

	// BF16 HalfLinear must feed the BF16 weight buffer directly without an FP32
	// weight expansion; forward temporaries stay tiny for a single-row input.
	hlWeight, err := NewBFloat16(data, []int{1024, 1024}, tensor.CUDA)
	if err != nil {
		t.Fatal(err)
	}
	hl := &HalfLinear{Weight: hlWeight}
	row, err := New(make([]float32, 1024), []int{1, 1024}, tensor.CUDA, false)
	if err != nil {
		hl.Close()
		t.Fatal(err)
	}
	beforeForward := cuda.MemoryStats().LiveBytes
	cuda.ResetAllocationPeak()
	y := hl.Forward(row)
	peak := cuda.MemoryStats().PeakLiveBytes
	peakDelta := peak - beforeForward
	if peakDelta <= 0 || peakDelta >= 1<<20 {
		t.Fatalf("BF16 HalfLinear forward transient peak=%d bytes, expected < 1 MiB", peakDelta)
	}
	if !slices.Equal(y.Shape, []int{1, 1024}) {
		t.Fatalf("forward shape=%v", y.Shape)
	}
	y.Close()
	row.Close()
	hl.Close()
	if live := cuda.MemoryStats().LiveBytes; live != baseline {
		t.Fatalf("HalfLinear leak after Close: %d != %d", live, baseline)
	}
}

func TestHalfSafeTensorsRoundTrip(t *testing.T) {
	halfTestDevices(t, func(t *testing.T, device tensor.Device) {
		dir := t.TempDir()
		path := filepath.Join(dir, "half.safetensors")
		f16Vals := []float32{1, -1, 0.5, 1.5, -3.75, 65504, 0.1, 1e-4}
		bfVals := []float32{-2, 0, 3.5, -0.25, 42, 0.1}
		f16, err := NewFloat16(f16Vals, []int{2, 4}, device)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(f16.Close)
		bf, err := NewBFloat16(bfVals, []int{6}, device)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(bf.Close)
		empty, err := NewHalfFromBits(nil, []int{0, 3}, Float16, device)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(empty.Close)
		originals := map[string]*HalfTensor{"weight": f16, "bias": bf, "empty": empty}
		if err := SaveSafeTensorsHalf(path, originals); err != nil {
			t.Fatal(err)
		}
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		wantPayload := int64((len(f16Vals) + len(bfVals)) * 2)
		if info.Size() < 8+wantPayload {
			t.Fatalf("safetensors size=%d want >= %d", info.Size(), 8+wantPayload)
		}
		index, err := OpenSafeTensorFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if got := index.entries["weight"].DType; got != "F16" {
			t.Fatalf("weight dtype=%s want F16", got)
		}
		if got := index.entries["bias"].DType; got != "BF16" {
			t.Fatalf("bias dtype=%s want BF16", got)
		}
		index.Close()

		loaded, err := LoadSafeTensorsHalf(path, device)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { closeHalfMap(loaded) })
		if len(loaded) != len(originals) {
			t.Fatalf("loaded %d tensors want %d", len(loaded), len(originals))
		}
		for name, orig := range originals {
			got, ok := loaded[name]
			if !ok {
				t.Fatalf("missing tensor %s", name)
			}
			if got.DType != orig.DType || got.Device != device || !slices.Equal(got.Shape, orig.Shape) {
				t.Fatalf("%s metadata: dtype=%s device=%s shape=%v want dtype=%s device=%s shape=%v",
					name, got.DType, got.Device, got.Shape, orig.DType, orig.Device, orig.Shape)
			}
			if got.Bytes() != orig.Bytes() || got.Numel() != orig.Numel() {
				t.Fatalf("%s Bytes=%d Numel=%d want %d %d", name, got.Bytes(), got.Numel(), orig.Bytes(), orig.Numel())
			}
			if !slices.Equal(halfBitsOf(t, got), halfBitsOf(t, orig)) {
				t.Fatalf("%s bits differ after round-trip", name)
			}
		}

		if device == tensor.CUDA {
			otherLoaded, err := LoadSafeTensorsHalf(path, tensor.CPU)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { closeHalfMap(otherLoaded) })
			for name, orig := range originals {
				got := otherLoaded[name]
				if got == nil || got.Device != tensor.CPU {
					t.Fatalf("%s on CPU missing or wrong device", name)
				}
				if !slices.Equal(halfBitsOf(t, got), halfBitsOf(t, orig)) {
					t.Fatalf("%s bits differ on CPU", name)
				}
			}
		}
	})
}

func TestHalfSafeTensorsErrors(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "bad.safetensors")
	if err := SaveSafeTensorsHalf(path, map[string]*HalfTensor{
		"bad": {Shape: []int{1}, DType: Float32, Device: tensor.CPU, Data: []uint16{0}},
	}); err == nil {
		t.Fatal("expected unsupported dtype error")
	}
	if err := SaveSafeTensorsHalf(path, map[string]*HalfTensor{"nil": nil}); err == nil {
		t.Fatal("expected nil tensor error")
	}
	if _, err := LoadSafeTensorsHalf(filepath.Join(dir, "missing.safetensors"), tensor.CPU); err == nil {
		t.Fatal("expected missing file error")
	}
	if _, err := LoadSafeTensorsHalf(path, tensor.Device("vulkan")); err == nil {
		t.Fatal("expected invalid device error")
	}
	f32Path := filepath.Join(dir, "f32.safetensors")
	if err := writeSafetensors(f32Path, map[string]safeTensorEntry{
		"weight": {Values: []float32{1, 2}, Shape: []int{2}},
	}, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadSafeTensorsHalf(f32Path, tensor.CPU); err == nil {
		t.Fatal("expected incompatible dtype error")
	}
	if _, err := NewFloat16([]float32{1}, []int{2}, tensor.CPU); err == nil {
		t.Fatal("expected shape mismatch error")
	}
	if _, err := NewHalfFromBits([]uint16{0}, []int{1}, Float32, tensor.CPU); err == nil {
		t.Fatal("expected invalid dtype error")
	}
}
