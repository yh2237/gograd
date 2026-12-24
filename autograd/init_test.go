package autograd

import (
	"math"
	"math/rand"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func initMeanVar(v []float32) (float64, float64) {
	var sum float64
	for _, x := range v {
		sum += float64(x)
	}
	mean := sum / float64(len(v))
	var sq float64
	for _, x := range v {
		d := float64(x) - mean
		sq += d * d
	}
	return mean, sq / float64(len(v))
}

func TestInitConstantsAndVersions(t *testing.T) {
	pool2dDevices(t, func(t *testing.T, device tensor.Device) {
		x := conv2dTestTensor(t, make([]float32, 6), []int{2, 3}, device, false)
		check := func(name string, fn func(*Tensor) error, want []float32) {
			t.Helper()
			before := x.storage.version.Load()
			if err := fn(x); err != nil {
				t.Fatal(err)
			}
			if x.storage.version.Load() != before+1 {
				t.Fatalf("%s did not bump storage version", name)
			}
			conv2dClose(t, name, conv2dHost(t, x, false), want, 0, 0)
		}
		zeros := make([]float32, 6)
		ones := []float32{1, 1, 1, 1, 1, 1}
		vals := []float32{2, 2, 2, 2, 2, 2}
		check("zeros", InitZeros, zeros)
		check("ones", InitOnes, ones)
		check("constant", func(v *Tensor) error { return InitConstant(v, 2) }, vals)
	})
}

func TestInitUniform(t *testing.T) {
	pool2dDevices(t, func(t *testing.T, device tensor.Device) {
		const low, high = float32(-2), float32(3)
		x := conv2dTestTensor(t, make([]float32, 200), []int{20, 10}, device, false)
		if err := InitUniform(x, low, high, rand.New(rand.NewSource(7))); err != nil {
			t.Fatal(err)
		}
		got := conv2dHost(t, x, false)
		for i, v := range got {
			if v < low || v > high {
				t.Fatalf("uniform[%d]=%g outside [%g,%g]", i, v, low, high)
			}
		}
		y := conv2dTestTensor(t, make([]float32, 200), []int{20, 10}, device, false)
		if err := InitUniform(y, low, high, nil); err != nil {
			t.Fatal(err)
		}
		z := conv2dTestTensor(t, make([]float32, 200), []int{20, 10}, device, false)
		if err := InitUniform(z, low, high, nil); err != nil {
			t.Fatal(err)
		}
		conv2dClose(t, "nil rng determinism", conv2dHost(t, y, false), conv2dHost(t, z, false), 0, 0)

		big := conv2dTestTensor(t, make([]float32, 20000), []int{200, 100}, device, false)
		if err := InitUniform(big, low, high, rand.New(rand.NewSource(11))); err != nil {
			t.Fatal(err)
		}
		values := conv2dHost(t, big, false)
		mean, variance := initMeanVar(values)
		if math.Abs(mean-.5) > .06 {
			t.Fatalf("uniform mean=%g want .5", mean)
		}
		if wantVar := 25.0 / 12; math.Abs(variance-wantVar) > .15 {
			t.Fatalf("uniform variance=%g want %g", variance, wantVar)
		}
	})
}

func TestInitNormal(t *testing.T) {
	pool2dDevices(t, func(t *testing.T, device tensor.Device) {
		const meanW, stdW = float32(1.5), float32(2)
		x := conv2dTestTensor(t, make([]float32, 20000), []int{200, 100}, device, false)
		rng := rand.New(rand.NewSource(13))
		if err := InitNormal(x, meanW, stdW, rng); err != nil {
			t.Fatal(err)
		}
		values := conv2dHost(t, x, false)
		for i, v := range values {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("normal[%d] is not finite", i)
			}
		}
		mean, variance := initMeanVar(values)
		if math.Abs(mean-1.5) > .08 {
			t.Fatalf("normal mean=%g want 1.5", mean)
		}
		if math.Abs(variance-4) > .25 {
			t.Fatalf("normal variance=%g want 4", variance)
		}

		y := conv2dTestTensor(t, make([]float32, 200), []int{20, 10}, device, false)
		if err := InitNormal(y, meanW, stdW, rand.New(rand.NewSource(13))); err != nil {
			t.Fatal(err)
		}
		w := conv2dTestTensor(t, make([]float32, 200), []int{20, 10}, device, false)
		if err := InitNormal(w, meanW, stdW, rand.New(rand.NewSource(13))); err != nil {
			t.Fatal(err)
		}
		conv2dClose(t, "normal reproducibility", conv2dHost(t, y, false), conv2dHost(t, w, false), 0, 0)

		constant := conv2dTestTensor(t, make([]float32, 6), []int{2, 3}, device, false)
		if err := InitNormal(constant, 3, 0, rand.New(rand.NewSource(1))); err != nil {
			t.Fatal(err)
		}
		conv2dClose(t, "zero std", conv2dHost(t, constant, false), []float32{3, 3, 3, 3, 3, 3}, 0, 0)
	})
}

func TestInitXavier(t *testing.T) {
	pool2dDevices(t, func(t *testing.T, device tensor.Device) {
		shape := []int{64, 128, 3, 3}
		const fanIn, fanOut = 128 * 3 * 3, 64 * 3 * 3
		const gain = float64(1.5)
		n := 64 * 128 * 3 * 3

		u := conv2dTestTensor(t, make([]float32, n), shape, device, false)
		if err := InitXavierUniform(u, float32(gain), rand.New(rand.NewSource(17))); err != nil {
			t.Fatal(err)
		}
		uVals := conv2dHost(t, u, false)
		std := gain * math.Sqrt(2/float64(fanIn+fanOut))
		bound := math.Sqrt(3) * std
		for i, v := range uVals {
			if math.Abs(float64(v)) > bound+1e-6 {
				t.Fatalf("xavier uniform[%d]=%g outside bound %g", i, v, bound)
			}
		}
		_, uVar := initMeanVar(uVals)
		if math.Abs(uVar-bound*bound/3) > bound*bound/3*.05 {
			t.Fatalf("xavier uniform variance=%g want %g", uVar, bound*bound/3)
		}
		uDef := conv2dTestTensor(t, make([]float32, n), shape, device, false)
		uOne := conv2dTestTensor(t, make([]float32, n), shape, device, false)
		if err := InitXavierUniform(uDef, 0, rand.New(rand.NewSource(17))); err != nil {
			t.Fatal(err)
		}
		if err := InitXavierUniform(uOne, 1, rand.New(rand.NewSource(17))); err != nil {
			t.Fatal(err)
		}
		conv2dClose(t, "gain default", conv2dHost(t, uDef, false), conv2dHost(t, uOne, false), 0, 0)

		norm := conv2dTestTensor(t, make([]float32, n), shape, device, false)
		if err := InitXavierNormal(norm, float32(gain), rand.New(rand.NewSource(19))); err != nil {
			t.Fatal(err)
		}
		nVals := conv2dHost(t, norm, false)
		mean, variance := initMeanVar(nVals)
		if math.Abs(mean) > .01 {
			t.Fatalf("xavier normal mean=%g want 0", mean)
		}
		if math.Abs(variance-std*std) > std*std*.05 {
			t.Fatalf("xavier normal variance=%g want %g", variance, std*std)
		}

		oneD := conv2dTestTensor(t, make([]float32, 4), []int{4}, device, false)
		if err := InitXavierUniform(oneD, 1, nil); err == nil {
			t.Fatal("xavier uniform accepted rank-1 tensor")
		}
		if err := InitXavierNormal(oneD, 1, nil); err == nil {
			t.Fatal("xavier normal accepted rank-1 tensor")
		}
	})
}

func TestInitKaiming(t *testing.T) {
	pool2dDevices(t, func(t *testing.T, device tensor.Device) {
		shape := []int{100, 1000}
		const fanIn, fanOut = 1000, 100
		const a = float64(.2)
		n := 100 * 1000
		gain := math.Sqrt(2 / (1 + a*a))

		uIn := conv2dTestTensor(t, make([]float32, n), shape, device, false)
		if err := InitKaimingUniform(uIn, float32(a), false, rand.New(rand.NewSource(23))); err != nil {
			t.Fatal(err)
		}
		inVals := conv2dHost(t, uIn, false)
		inBound := math.Sqrt(3) * gain / math.Sqrt(fanIn)
		for i, v := range inVals {
			if math.Abs(float64(v)) > inBound+1e-6 {
				t.Fatalf("kaiming uniform fan_in[%d]=%g outside bound %g", i, v, inBound)
			}
		}
		_, inVar := initMeanVar(inVals)
		if math.Abs(inVar-inBound*inBound/3) > inBound*inBound/3*.05 {
			t.Fatalf("kaiming uniform fan_in variance=%g want %g", inVar, inBound*inBound/3)
		}

		uOut := conv2dTestTensor(t, make([]float32, n), shape, device, false)
		if err := InitKaimingUniform(uOut, float32(a), true, rand.New(rand.NewSource(29))); err != nil {
			t.Fatal(err)
		}
		outVals := conv2dHost(t, uOut, false)
		outBound := math.Sqrt(3) * gain / math.Sqrt(fanOut)
		for i, v := range outVals {
			if math.Abs(float64(v)) > outBound+1e-6 {
				t.Fatalf("kaiming uniform fan_out[%d]=%g outside bound %g", i, v, outBound)
			}
		}
		_, outVar := initMeanVar(outVals)
		if math.Abs(outVar-outBound*outBound/3) > outBound*outBound/3*.05 {
			t.Fatalf("kaiming uniform fan_out variance=%g want %g", outVar, outBound*outBound/3)
		}
		if !(outBound > inBound*1.5) {
			t.Fatal("kaiming fan_out bound did not differ from fan_in bound")
		}

		normal := conv2dTestTensor(t, make([]float32, n), shape, device, false)
		if err := InitKaimingNormal(normal, float32(a), false, rand.New(rand.NewSource(31))); err != nil {
			t.Fatal(err)
		}
		mean, variance := initMeanVar(conv2dHost(t, normal, false))
		inStd := gain / math.Sqrt(fanIn)
		if math.Abs(mean) > .01 {
			t.Fatalf("kaiming normal mean=%g want 0", mean)
		}
		if math.Abs(variance-inStd*inStd) > inStd*inStd*.05 {
			t.Fatalf("kaiming normal variance=%g want %g", variance, inStd*inStd)
		}

		rep := conv2dTestTensor(t, make([]float32, n), shape, device, false)
		if err := InitKaimingNormal(rep, float32(a), false, rand.New(rand.NewSource(31))); err != nil {
			t.Fatal(err)
		}
		conv2dClose(t, "kaiming normal reproducibility", conv2dHost(t, normal, false), conv2dHost(t, rep, false), 0, 0)

		oneD := conv2dTestTensor(t, make([]float32, 4), []int{4}, device, false)
		if err := InitKaimingUniform(oneD, float32(a), false, nil); err == nil {
			t.Fatal("kaiming uniform accepted rank-1 tensor")
		}
		if err := InitKaimingNormal(oneD, float32(a), false, nil); err == nil {
			t.Fatal("kaiming normal accepted rank-1 tensor")
		}
	})
}

func TestInitValidation(t *testing.T) {
	x := conv2dTestTensor(t, make([]float32, 4), []int{2, 2}, tensor.CPU, false)
	if err := InitUniform(x, 2, 1, nil); err == nil {
		t.Fatal("uniform accepted low > high")
	}
	if err := InitUniform(x, float32(math.NaN()), 1, nil); err == nil {
		t.Fatal("uniform accepted NaN bound")
	}
	if err := InitUniform(x, 0, float32(math.Inf(1)), nil); err == nil {
		t.Fatal("uniform accepted infinite bound")
	}
	if err := InitNormal(x, 0, -1, nil); err == nil {
		t.Fatal("normal accepted negative std")
	}
	if err := InitNormal(x, 0, float32(math.NaN()), nil); err == nil {
		t.Fatal("normal accepted NaN std")
	}
	if err := InitXavierUniform(x, -1, nil); err == nil {
		t.Fatal("xavier accepted negative gain")
	}
	if err := InitXavierNormal(nil, 1, nil); err == nil {
		t.Fatal("xavier normal accepted nil tensor")
	}
	if err := InitKaimingUniform(x, float32(math.NaN()), false, nil); err == nil {
		t.Fatal("kaiming accepted NaN slope")
	}
	if err := InitKaimingNormal(nil, 0, false, nil); err == nil {
		t.Fatal("kaiming normal accepted nil tensor")
	}
	if err := InitZeros(nil); err == nil {
		t.Fatal("zeros accepted nil tensor")
	}
	if err := InitOnes(nil); err == nil {
		t.Fatal("ones accepted nil tensor")
	}
	if err := InitConstant(nil, 1); err == nil {
		t.Fatal("constant accepted nil tensor")
	}
}
