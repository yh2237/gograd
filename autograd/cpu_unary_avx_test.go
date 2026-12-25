package autograd

import (
	"math"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func avxUnaryParity(t *testing.T, name string, input []float32, op func(*Tensor) *Tensor, ref func(float64) float64, tol func(float64) float64) {
	t.Helper()
	if len(input) == 0 {
		return
	}
	x := conv2dTestTensor(t, input, []int{len(input)}, tensor.CPU, false)
	y := op(x)
	defer y.ReleaseGraph()
	got := conv2dHost(t, y, false)
	for i, v := range input {
		want := ref(float64(v))
		g := float64(got[i])
		if math.IsNaN(want) {
			if !math.IsNaN(g) {
				t.Fatalf("%s(%g)=%g want NaN", name, v, got[i])
			}
			continue
		}
		if math.IsInf(want, 0) {
			if !math.IsInf(g, 0) || math.Signbit(g) != math.Signbit(want) {
				t.Fatalf("%s(%g)=%g want %g", name, v, got[i], want)
			}
			continue
		}
		if math.Abs(want) > math.MaxFloat32 {
			if !math.IsInf(g, 0) {
				t.Fatalf("%s(%g)=%g want overflow to Inf", name, v, got[i])
			}
			continue
		}
		if math.IsNaN(g) {
			t.Fatalf("%s(%g)=NaN want %g", name, v, want)
		}
		if d := math.Abs(g - want); d > tol(want) {
			t.Fatalf("%s(%g)=%.9g want %.9g (diff %.3g tol %.3g)", name, v, got[i], want, d, tol(want))
		}
	}
}

func TestCPUUnaryAVXLogParity(t *testing.T) {
	var in []float32
	for i := 1; i <= 2000; i++ {
		in = append(in, float32(i)/100)
	}
	for i := -100; i <= 100; i++ {
		in = append(in, float32(1+float64(i)*1e-5))
	}
	for _, v := range []float32{
		1e-45, 2e-45, 1e-40, 1e-38, 1e-30, 1e-20, 1e-10, 1e-7, 1e-6, 1e-5,
		1e-4, 1e-3, 0.01, 0.1, 0.25, 0.5, 0.7071, 1, 1.4142, 2, 10, 100,
		1e4, 1e6, 1e10, 1e20, 1e30, 1e38, math.MaxFloat32,
	} {
		in = append(in, v)
	}
	avxUnaryParity(t, "Log", in, Log, math.Log, func(w float64) float64 {
		return 2e-6 + 1e-7*math.Abs(w)
	})
}

func TestCPUUnaryAVXLog1pParity(t *testing.T) {
	var in []float32
	for i := 1; i <= 100; i++ {
		v := float32(i) * 1e-7
		in = append(in, v, -v)
	}
	for i := -99; i <= 400; i++ {
		in = append(in, float32(i)/100)
	}
	for i := -999; i < -750; i += 7 {
		in = append(in, float32(i)/1000)
	}
	for _, v := range []float32{
		0, 0.25, 0.250001, -0.25, -0.250001, 0.5, -0.5, 1, 10, 100, 1e4, 1e6, 1e20, 1e30, 1e38, math.MaxFloat32,
		float32(math.Nextafter32(-1, 0)),
	} {
		in = append(in, v)
	}
	avxUnaryParity(t, "Log1p", in, Log1p, math.Log1p, func(w float64) float64 {
		return 2e-6 * math.Max(1, math.Abs(w))
	})
	// Near zero must retain relative precision rather than collapsing to zero.
	for _, v := range []float32{1e-8, -1e-8, 1e-7, -1e-7, 1e-6, -1e-6, 1e-5, -1e-5, 1e-4, -1e-4, 1e-2, -1e-2} {
		in := []float32{v, 1, 1, 1, 1, 1, 1, 1}
		x := conv2dTestTensor(t, in, []int{len(in)}, tensor.CPU, false)
		y := Log1p(x)
		got := conv2dHost(t, y, false)[0]
		want := math.Log1p(float64(v))
		y.ReleaseGraph()
		if got == 0 && v != 0 {
			t.Fatalf("Log1p(%g)=0 want %g", v, want)
		}
		if d := math.Abs(float64(got) - want); d > 5e-7*math.Abs(want)+1e-12 {
			t.Fatalf("Log1p(%g)=%.9g want %.9g rel %.3g", v, got, want, d/math.Abs(want))
		}
	}
}

func TestCPUUnaryAVXExpm1Parity(t *testing.T) {
	var in []float32
	for i := 1; i <= 100; i++ {
		v := float32(i) * 1e-7
		in = append(in, v, -v)
	}
	for i := -500; i <= 500; i++ {
		in = append(in, float32(i)/50)
	}
	for _, v := range []float32{
		0, -0.5001, 0.5001, 20, -20, 50, -50, 87, -87, 88, -88, 89, -89,
		100, -100, 1000, -1000, 1e20, -1e20, 1e30, -1e30, math.MaxFloat32, -math.MaxFloat32,
	} {
		in = append(in, v)
	}
	avxUnaryParity(t, "Expm1", in, Expm1, math.Expm1, func(w float64) float64 {
		return 2e-6 * math.Max(1, math.Abs(w))
	})
	for _, v := range []float32{1e-8, -1e-8, 1e-7, -1e-7, 1e-6, -1e-6, 1e-5, -1e-5, 1e-4, -1e-4} {
		in := []float32{v, 1, 1, 1, 1, 1, 1, 1}
		x := conv2dTestTensor(t, in, []int{len(in)}, tensor.CPU, false)
		y := Expm1(x)
		got := conv2dHost(t, y, false)[0]
		want := math.Expm1(float64(v))
		y.ReleaseGraph()
		if d := math.Abs(float64(got) - want); d > 5e-7*math.Abs(want)+1e-30 {
			t.Fatalf("Expm1(%g)=%.9g want %.9g rel %.3g", v, got, want, d/math.Abs(want))
		}
	}
}

func TestCPUUnaryAVXSoftplusParity(t *testing.T) {
	var in []float32
	for i := 1; i <= 100; i++ {
		v := float32(i) * 1e-7
		in = append(in, v, -v)
	}
	for i := -2000; i <= 2000; i++ {
		in = append(in, float32(i)/20)
	}
	for _, v := range []float32{
		0, 20, -20, 50, -50, 88, -88, 100, -100, 1000, -1000,
		1e20, -1e20, 1e30, -1e30, math.MaxFloat32, -math.MaxFloat32,
	} {
		in = append(in, v)
	}
	avxUnaryParity(t, "Softplus", in, Softplus, func(x float64) float64 {
		return math.Max(x, 0) + math.Log1p(math.Exp(-math.Abs(x)))
	}, func(w float64) float64 { return 2e-6 * math.Max(1, math.Abs(w)) })
}

func TestCPUUnaryAVXErfParity(t *testing.T) {
	var in []float32
	for i := -20000; i <= 20000; i++ {
		in = append(in, float32(i)/2000)
	}
	for _, v := range []float32{
		0, 1e-7, -1e-7, 1e-4, -1e-4, 5.999, 6, -6, -5.999, 6.001, -6.001,
		10, -10, 1e4, -1e4, 1e10, -1e10, 1e30, -1e30, math.MaxFloat32, -math.MaxFloat32,
	} {
		in = append(in, v)
	}
	avxUnaryParity(t, "Erf", in, Erf, math.Erf, func(w float64) float64 { return 2e-6 })
}

func TestCPUUnaryAVXSinCosParity(t *testing.T) {
	var in []float32
	for i := -20000; i <= 20000; i += 7 {
		in = append(in, float32(i)/200)
	}
	for _, v := range []float32{
		0, 1e-7, -1e-7, 1e-5, -1e-5, 0.5, -0.5, 1, -1,
		float32(math.Pi / 2), -float32(math.Pi / 2), -float32(math.Pi / 2),
		float32(math.Pi), float32(3 * math.Pi / 2), float32(2 * math.Pi),
		1000, -1000, 9999.9, -9999.9, 10000, -10000,
		10000.01, -10000.01, 1e5, -1e5, 1e10, -1e10, 1e20, -1e20,
		1e30, -1e30, math.MaxFloat32, -math.MaxFloat32,
	} {
		in = append(in, v)
	}
	avxUnaryParity(t, "Sin", in, Sin, math.Sin, func(w float64) float64 { return 2e-6 })
	avxUnaryParity(t, "Cos", in, Cos, math.Cos, func(w float64) float64 { return 2e-6 })
}

func TestCPUUnaryAVXSpecialValues(t *testing.T) {
	inf := float32(math.Inf(1))
	ninf := float32(math.Inf(-1))
	nan := float32(math.NaN())
	neg0 := float32(math.Copysign(0, -1))
	check := func(name string, in []float32, op func(*Tensor) *Tensor, want func(float64) bool) {
		t.Helper()
		n := len(in)
		padded := append([]float32(nil), in...)
		for len(padded) < 8 {
			padded = append(padded, 1)
		}
		x := conv2dTestTensor(t, padded, []int{len(padded)}, tensor.CPU, false)
		y := op(x)
		defer y.ReleaseGraph()
		got := conv2dHost(t, y, false)
		for i := 0; i < n; i++ {
			if !want(float64(got[i])) {
				t.Fatalf("%s(%g)=%g failed special-value check", name, in[i], got[i])
			}
		}
	}
	check("Log/zero", []float32{0, neg0}, Log, func(v float64) bool { return math.IsInf(v, -1) })
	check("Log/neg", []float32{-1, -0.5, ninf}, Log, func(v float64) bool { return math.IsNaN(v) })
	check("Log/inf", []float32{inf}, Log, func(v float64) bool { return math.IsInf(v, 1) })
	check("Log/nan", []float32{nan}, Log, func(v float64) bool { return math.IsNaN(v) })

	check("Log1p/negone", []float32{-1}, Log1p, func(v float64) bool { return math.IsInf(v, -1) })
	check("Log1p/ltnegone", []float32{-2, ninf}, Log1p, func(v float64) bool { return math.IsNaN(v) })
	check("Log1p/zero", []float32{0}, Log1p, func(v float64) bool { return v == 0 })
	check("Log1p/inf", []float32{inf}, Log1p, func(v float64) bool { return math.IsInf(v, 1) })
	check("Log1p/nan", []float32{nan}, Log1p, func(v float64) bool { return math.IsNaN(v) })

	check("Expm1/zero", []float32{0}, Expm1, func(v float64) bool { return v == 0 })
	check("Expm1/bigpos", []float32{100, inf}, Expm1, func(v float64) bool { return math.IsInf(v, 1) })
	check("Expm1/bigneg", []float32{-100, ninf}, Expm1, func(v float64) bool { return v == -1 })
	check("Expm1/nan", []float32{nan}, Expm1, func(v float64) bool { return math.IsNaN(v) })

	check("Softplus/inf", []float32{inf, 1e30}, Softplus, func(v float64) bool { return math.IsInf(v, 1) || math.Abs(v-1e30) < 1e24 })
	check("Softplus/neginf", []float32{ninf, -1e30, -100}, Softplus, func(v float64) bool { return v == 0 })
	check("Softplus/nan", []float32{nan}, Softplus, func(v float64) bool { return math.IsNaN(v) })

	check("Erf/zero", []float32{0}, Erf, func(v float64) bool { return v == 0 })
	check("Erf/sat", []float32{6, inf}, Erf, func(v float64) bool { return v == 1 })
	check("Erf/negsat", []float32{-6, ninf}, Erf, func(v float64) bool { return v == -1 })
	check("Erf/nan", []float32{nan}, Erf, func(v float64) bool { return math.IsNaN(v) })

	check("Sin/inf", []float32{inf, ninf, nan}, Sin, func(v float64) bool { return math.IsNaN(v) })
	check("Sin/zero", []float32{0, neg0}, Sin, func(v float64) bool { return v == 0 })
	check("Cos/inf", []float32{inf, ninf, nan}, Cos, func(v float64) bool { return math.IsNaN(v) })
	check("Cos/zero", []float32{0}, Cos, func(v float64) bool { return v == 1 })
}

func TestCPUUnaryAVXEdgeLengths(t *testing.T) {
	ops := []struct {
		name string
		op   func(*Tensor) *Tensor
		ref  func(float64) float64
		tol  func(float64) float64
	}{
		{"Log", Log, math.Log, func(w float64) float64 { return 2e-6 + 1e-7*math.Abs(w) }},
		{"Sin", Sin, math.Sin, func(w float64) float64 { return 2e-6 }},
		{"Cos", Cos, math.Cos, func(w float64) float64 { return 2e-6 }},
		{"Softplus", Softplus, func(x float64) float64 { return math.Max(x, 0) + math.Log1p(math.Exp(-math.Abs(x))) }, func(w float64) float64 { return 2e-6 * math.Max(1, math.Abs(w)) }},
		{"Erf", Erf, math.Erf, func(w float64) float64 { return 2e-6 }},
		{"Log1p", Log1p, math.Log1p, func(w float64) float64 { return 2e-6 * math.Max(1, math.Abs(w)) }},
		{"Expm1", Expm1, math.Expm1, func(w float64) float64 { return 2e-6 * math.Max(1, math.Abs(w)) }},
	}
	for _, n := range []int{0, 1, 7, 8, 15, 16, 17, 1025} {
		in := make([]float32, n)
		for i := range in {
			in[i] = float32(i%37+1) / 11
		}
		for _, tc := range ops {
			t.Run(tc.name+"/"+avxItoa(n), func(t *testing.T) {
				if n == 0 {
					x, err := New([]float32{}, []int{0}, tensor.CPU, false)
					if err != nil {
						t.Fatal(err)
					}
					y := tc.op(x)
					if y.Numel() != 0 || len(y.Data) != 0 {
						t.Fatalf("empty %s produced len %d", tc.name, len(y.Data))
					}
					y.ReleaseGraph()
					x.Close()
					return
				}
				avxUnaryParity(t, tc.name, in, tc.op, tc.ref, tc.tol)
			})
		}
	}
}

func avxItoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}

func TestCPUUnaryAVXGradCheck(t *testing.T) {
	cases := []struct {
		name string
		op   func(*Tensor) *Tensor
		vals []float32
	}{
		{"Log", Log, []float32{0.2, 0.5, 1, 2, 5, 10}},
		{"Log/large", Log, []float32{0.6, 1.4, 3.5, 8, 20, 50, 90, 200}},
		{"Sin", Sin, []float32{-2, -1, -0.3, 0.4, 1.7, 3, 10, -9}},
		{"Cos", Cos, []float32{-2, -1, -0.3, 0.4, 1.7, 3, 10, -9}},
		{"Softplus", Softplus, []float32{-2, -1, 0, 1, 2, 4, -5, 8}},
		{"Erf", Erf, []float32{-2, -1, 0, 1, 2, 3, -0.5, 0.7}},
		{"Log1p", Log1p, []float32{-0.8, -0.3, 0, 0.2, 1, 3, 7, 20}},
		{"Expm1", Expm1, []float32{-2, -0.5, 0, 0.5, 1, 2, 3, -1.5}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x, err := New(append([]float32(nil), tc.vals...), []int{len(tc.vals)}, tensor.CPU, true)
			if err != nil {
				t.Fatal(err)
			}
			defer x.Close()
			if err := GradCheck(func(in ...*Tensor) *Tensor {
				return SumAll(tc.op(in[0]))
			}, []*Tensor{x}, 1e-3, 1e-2, 1e-2); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func BenchmarkCPUUnaryMathAVX(b *testing.B) {
	if !useCPUAVX2 {
		b.Skip("AVX2/FMA unavailable")
	}
	const n = 65536
	pos := make([]float32, n)
	wide := make([]float32, n)
	log1pIn := make([]float32, n)
	for i := 0; i < n; i++ {
		pos[i] = float32(i%1000+1) / 100
		wide[i] = float32(i%97-48) / 4
		log1pIn[i] = float32(i%157-78) / 80
	}
	ops := []struct {
		name string
		op   func(*Tensor) *Tensor
		in   []float32
	}{
		{"Log", Log, pos},
		{"Sin", Sin, wide},
		{"Cos", Cos, wide},
		{"Softplus", Softplus, wide},
		{"Erf", Erf, wide},
		{"Log1p", Log1p, log1pIn},
		{"Expm1", Expm1, wide},
	}
	for _, tc := range ops {
		b.Run(tc.name+"/fwd", func(b *testing.B) {
			x, err := New(tc.in, []int{n}, tensor.CPU, false)
			if err != nil {
				b.Fatal(err)
			}
			defer x.Close()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				y := tc.op(x)
				y.ReleaseGraph()
			}
		})
		b.Run(tc.name+"/bwd", func(b *testing.B) {
			x, err := New(tc.in, []int{n}, tensor.CPU, true)
			if err != nil {
				b.Fatal(err)
			}
			defer x.Close()
			g := make([]float32, n)
			for i := range g {
				g[i] = 1
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				y := tc.op(x)
				y.backward(g)
				y.ReleaseGraph()
				x.ZeroGrad()
			}
		})
	}
}
