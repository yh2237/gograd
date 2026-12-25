package autograd

import (
	"math"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

var p4Lengths = []int{0, 1, 7, 8, 15, 16, 17, 1025}

func p4Close(t *testing.T, name string, got, want []float32, atol, rtol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d != %d", name, len(got), len(want))
	}
	for i := range want {
		g, w := float64(got[i]), float64(want[i])
		if math.IsNaN(w) {
			if !math.IsNaN(g) {
				t.Fatalf("%s[%d] = %g, want NaN", name, i, got[i])
			}
			continue
		}
		if math.IsNaN(g) || math.Abs(g-w) > atol+rtol*math.Abs(w) {
			t.Fatalf("%s[%d] = %g, want %g (diff %g)", name, i, got[i], want[i], math.Abs(g-w))
		}
	}
}

func p4SameFloat(x, y float32) bool {
	if math.IsNaN(float64(x)) && math.IsNaN(float64(y)) {
		return true
	}
	return math.Float32bits(x) == math.Float32bits(y)
}

func p4Specials(n int) ([]float32, []float32) {
	a, b := make([]float32, n), make([]float32, n)
	as := []float32{float32(math.NaN()), 1, float32(math.Copysign(0, -1)), 0, float32(math.Copysign(0, -1)), float32(math.Inf(1)), float32(math.Inf(-1)), -3, 0, -1, 2, float32(math.NaN())}
	bs := []float32{1, float32(math.NaN()), 0, float32(math.Copysign(0, -1)), float32(math.Copysign(0, -1)), float32(math.Inf(-1)), float32(math.Inf(1)), -2, -1, float32(math.Copysign(0, -1)), float32(math.NaN()), 0}
	for i := 0; i < n; i++ {
		a[i], b[i] = as[i%len(as)], bs[i%len(bs)]
	}
	return a, b
}

func p4Vals(n int, scale float32, offset float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(i%17-8)*scale + offset
	}
	return out
}

func TestCPUPerfPhase4BinaryMaxMinAVX(t *testing.T) {
	if !useCPUAVX2 {
		t.Skip("AVX2 unavailable")
	}
	for _, n := range p4Lengths {
		a, b := p4Specials(n)
		an, bn := p4Vals(n, 1.0/16, 0.01), p4Vals(n+3, 0.7, -0.3)[:n]
		for _, tc := range []struct {
			name string
			op   int
			avx  func(dst, a, b *float32, n int)
		}{
			{"max", 4, binMaxAVX},
			{"min", 5, binMinAVX},
		} {
			for _, pair := range [][2][]float32{{a, b}, {an, bn}} {
				dst := make([]float32, n)
				var pa, pb, pd *float32
				if n > 0 {
					pa, pb, pd = &pair[0][0], &pair[1][0], &dst[0]
				} else {
					z := make([]float32, 8)
					pa, pb, pd = &z[0], &z[0], &z[0]
				}
				tc.avx(pd, pa, pb, n)
				k := n &^ 7
				for i := 0; i < k; i++ {
					want := binaryScalar(tc.op, pair[0][i], pair[1][i])
					if !p4SameFloat(dst[i], want) {
						t.Fatalf("%s n=%d index %d: got %g (%x), want %g (%x)", tc.name, n, i, dst[i], math.Float32bits(dst[i]), want, math.Float32bits(want))
					}
				}
				// Full slice including scalar tail.
				got := make([]float32, n)
				avxBinarySlice(tc.op, got, pair[0], pair[1])
				for i := 0; i < n; i++ {
					want := binaryScalar(tc.op, pair[0][i], pair[1][i])
					if !p4SameFloat(got[i], want) {
						t.Fatalf("%s slice n=%d index %d: got %g (%x), want %g (%x)", tc.name, n, i, got[i], math.Float32bits(got[i]), want, math.Float32bits(want))
					}
				}
			}
		}
	}
}

func TestCPUPerfPhase4LossKernelsAVX(t *testing.T) {
	if !useCPUAVX2 {
		t.Skip("AVX2 unavailable")
	}
	for _, n := range p4Lengths {
		pred := p4Vals(n, 0.125, 0.02)
		tgt := p4Vals(n+5, 0.09, -0.03)[:n]
		k := n &^ 7
		var pp, tp *float32
		if n > 0 {
			pp, tp = &pred[0], &tgt[0]
		} else {
			z := make([]float32, 8)
			pp, tp = &z[0], &z[0]
		}

		var wantMSE, wantL1 float32
		for i := 0; i < k; i++ {
			d := pred[i] - tgt[i]
			wantMSE += d * d
			wantL1 += float32(math.Abs(float64(d)))
		}
		gotMSE := mseLossFwdAVX(pp, tp, n)
		gotL1 := l1LossFwdAVX(pp, tp, n)
		if math.Abs(float64(gotMSE-wantMSE)) > 1e-4*math.Max(1, math.Abs(float64(wantMSE))) {
			t.Fatalf("mseLossFwdAVX n=%d got %g want %g", n, gotMSE, wantMSE)
		}
		if math.Abs(float64(gotL1-wantL1)) > 1e-4*math.Max(1, math.Abs(float64(wantL1))) {
			t.Fatalf("l1LossFwdAVX n=%d got %g want %g", n, gotL1, wantL1)
		}

		for _, scale := range []float32{0.5, -1.25} {
			dxMSE := p4Vals(n, 0.02, 0.1)
			dxL1 := append([]float32(nil), dxMSE...)
			dxMSE0 := append([]float32(nil), dxMSE...)
			dxL10 := append([]float32(nil), dxMSE...)
			var pdx *float32
			if n > 0 {
				pdx = &dxMSE[0]
			} else {
				z := make([]float32, 8)
				pdx = &z[0]
			}
			mseLossBwdAVX(pdx, pp, tp, n, scale)
			if n > 0 {
				pdx = &dxL1[0]
			}
			l1LossBwdAVX(pdx, pp, tp, n, scale)
			for i := 0; i < k; i++ {
				d := pred[i] - tgt[i]
				wantM := dxMSE0[i] + scale*d
				wantL := dxL10[i]
				if d > 0 {
					wantL += scale
				} else if d < 0 {
					wantL -= scale
				}
				if math.Abs(float64(dxMSE[i]-wantM)) > 1e-6+1e-6*math.Abs(float64(wantM)) {
					t.Fatalf("mseLossBwdAVX n=%d i=%d got %g want %g", n, i, dxMSE[i], wantM)
				}
				if math.Abs(float64(dxL1[i]-wantL)) > 1e-6+1e-6*math.Abs(float64(wantL)) {
					t.Fatalf("l1LossBwdAVX n=%d i=%d got %g want %g", n, i, dxL1[i], wantL)
				}
			}
			for i := k; i < n; i++ {
				if dxMSE[i] != dxMSE0[i] || dxL1[i] != dxL10[i] {
					t.Fatalf("tail touched n=%d i=%d", n, i)
				}
			}
		}

		out := make([]float32, n)
		grad := p4Vals(n, 0.07, 0.3)
		var outp, gp *float32
		if n > 0 {
			outp, gp = &out[0], &grad[0]
		} else {
			z := make([]float32, 8)
			outp, gp = &z[0], &z[0]
		}
		smoothL1FwdAVX(outp, pp, tp, n)
		for i := 0; i < k; i++ {
			d := pred[i] - tgt[i]
			ad := float32(math.Abs(float64(d)))
			var want float32
			if ad < 1 {
				want = .5 * d * d
			} else {
				want = ad - .5
			}
			if !p4SameFloat(out[i], want) {
				t.Fatalf("smoothL1FwdAVX n=%d i=%d got %g want %g", n, i, out[i], want)
			}
		}
		for _, sign := range []float32{1, -1} {
			dx := p4Vals(n, 0.03, 0.2)
			dx0 := append([]float32(nil), dx...)
			var dp *float32
			if n > 0 {
				dp = &dx[0]
			} else {
				z := make([]float32, 8)
				dp = &z[0]
			}
			smoothL1BwdAVX(dp, pp, tp, gp, n, sign)
			for i := 0; i < k; i++ {
				d := pred[i] - tgt[i]
				s := d
				if !(float32(math.Abs(float64(d))) < 1) {
					if d > 0 {
						s = 1
					} else if d < 0 {
						s = -1
					}
				}
				want := dx0[i] + sign*grad[i]*s
				if math.Abs(float64(dx[i]-want)) > 1e-6+1e-6*math.Abs(float64(want)) {
					t.Fatalf("smoothL1BwdAVX sign=%g n=%d i=%d got %g want %g", sign, n, i, dx[i], want)
				}
			}
		}
	}
}

func TestCPUPerfPhase4LossAPIParity(t *testing.T) {
	if !useCPUAVX2 {
		t.Skip("AVX2 unavailable")
	}
	prev := useCPUAVX2
	defer func() { useCPUAVX2 = prev }()
	for _, n := range []int{7, 8, 15, 16, 17, 1025, 70000} {
		pv, tv := p4Vals(n, 0.11, 0.02), p4Vals(n+9, 0.07, -0.04)[:n]
		wv := p4Vals(n, 0.013, 0.9)
		for _, kind := range []struct {
			name string
			fn   func(*Tensor, *Tensor, LossOptions) *Tensor
		}{
			{"mse", MSELoss},
			{"l1", L1Loss},
			{"smooth_l1", SmoothL1Loss},
		} {
			for _, red := range []struct {
				name string
				r    Reduction
			}{{"mean", ReductionMean}, {"sum", ReductionSum}, {"none", ReductionNone}} {
				for _, weighted := range []bool{false, true} {
					run := func(avx bool) ([]float32, []float32, []float32) {
						useCPUAVX2 = avx
						pred, err := New(pv, []int{n}, tensor.CPU, true)
						if err != nil {
							t.Fatal(err)
						}
						tgt, err := New(tv, []int{n}, tensor.CPU, true)
						if err != nil {
							t.Fatal(err)
						}
						defer pred.Close()
						defer tgt.Close()
						opts := LossOptions{Reduction: red.r}
						if weighted {
							w, err := New(wv, []int{n}, tensor.CPU, false)
							if err != nil {
								t.Fatal(err)
							}
							defer w.Close()
							opts.Weight = w
						}
						loss := kind.fn(pred, tgt, opts)
						defer loss.ReleaseGraph()
						val, err := loss.ToHost()
						if err != nil {
							t.Fatal(err)
						}
						if red.r == ReductionNone {
							ones, err := New(make([]float32, n), []int{n}, tensor.CPU, false)
							if err != nil {
								t.Fatal(err)
							}
							for i := range ones.Data {
								ones.Data[i] = 1
							}
							err = loss.BackwardWithGrad(ones)
							ones.Close()
							if err != nil {
								t.Fatal(err)
							}
						} else if err := loss.Backward(); err != nil {
							t.Fatal(err)
						}
						dx := append([]float32(nil), pred.Grad...)
						dt := append([]float32(nil), tgt.Grad...)
						return val, dx, dt
					}
					valA, dxA, dtA := run(true)
					valS, dxS, dtS := run(false)
					name := kind.name + "/" + red.name
					if weighted {
						name += "/w"
					}
					p4Close(t, name+" value n="+itoa(n), valA, valS, 1e-3, 2e-3)
					p4Close(t, name+" dx n="+itoa(n), dxA, dxS, 5e-4, 5e-4)
					p4Close(t, name+" dt n="+itoa(n), dtA, dtS, 5e-4, 5e-4)
				}
			}
		}
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [24]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}

func TestCPUPerfPhase4GroupNormBackward(t *testing.T) {
	if !useCPUAVX2 {
		t.Skip("AVX2 unavailable")
	}
	prev := useCPUAVX2
	defer func() { useCPUAVX2 = prev }()
	for _, tc := range []struct {
		name   string
		shape  []int
		groups int
	}{
		{"cg8", []int{2, 3, 16}, 2},
		{"cg10", []int{1, 2, 20}, 2},
		{"cg17", []int{1, 2, 17}, 1},
		{"cg3", []int{2, 2, 6}, 2},
	} {
		total := 1
		for _, d := range tc.shape {
			total *= d
		}
		c := tc.shape[2]
		xv := p4Vals(total, 0.07, 0.01)
		wv := p4Vals(c, 0.13, 0.5)
		bv := p4Vals(c, 0.05, -0.2)
		up := p4Vals(total, 0.11, 0.03)
		run := func(avx bool) ([]float32, []float32, []float32, []float32) {
			useCPUAVX2 = avx
			x, err := New(append([]float32(nil), xv...), tc.shape, tensor.CPU, true)
			if err != nil {
				t.Fatal(err)
			}
			defer x.Close()
			w, err := New(append([]float32(nil), wv...), []int{c}, tensor.CPU, true)
			if err != nil {
				t.Fatal(err)
			}
			defer w.Close()
			b, err := New(append([]float32(nil), bv...), []int{c}, tensor.CPU, true)
			if err != nil {
				t.Fatal(err)
			}
			defer b.Close()
			y := GroupNorm(x, w, b, tc.groups, 1e-5)
			out := append([]float32(nil), y.Data...)
			y.backward(up)
			y.ReleaseGraph()
			return out, append([]float32(nil), x.Grad...), append([]float32(nil), w.Grad...), append([]float32(nil), b.Grad...)
		}
		outA, dxA, dwA, dbA := run(true)
		outS, dxS, dwS, dbS := run(false)
		p4Close(t, tc.name+" out", outA, outS, 2e-4, 5e-5)
		p4Close(t, tc.name+" dx", dxA, dxS, 2e-4, 1e-4)
		p4Close(t, tc.name+" dw", dwA, dwS, 2e-4, 1e-4)
		p4Close(t, tc.name+" db", dbA, dbS, 2e-4, 1e-4)
	}
}

func TestCPUPerfPhase4BatchNormEvalBackward(t *testing.T) {
	if !useCPUAVX2 {
		t.Skip("AVX2 unavailable")
	}
	prev := useCPUAVX2
	defer func() { useCPUAVX2 = prev }()
	for _, tc := range []struct {
		name         string
		shape        []int
		channelsLast bool
	}{
		{"inner10", []int{2, 3, 10}, false},
		{"channelsLast", []int{2, 10, 3}, true},
	} {
		c := tc.shape[1]
		if tc.channelsLast {
			c = tc.shape[len(tc.shape)-1]
		}
		total := 1
		for _, d := range tc.shape {
			total *= d
		}
		xv := p4Vals(total, 0.09, 0.4)
		meanV := p4Vals(c, 0.2, -0.1)
		varV := []float32{0.7, 1.3, 2.1}
		if c > len(varV) {
			varV = make([]float32, c)
			for i := range varV {
				varV[i] = 0.5 + float32(i)*0.1
			}
		}
		varV = varV[:c]
		wv := p4Vals(c, 0.17, 0.6)
		bv := p4Vals(c, 0.04, -0.3)
		up := p4Vals(total, 0.12, 0.05)
		eps := float32(1e-5)
		for _, req := range [][3]bool{{true, false, false}, {false, true, true}, {true, true, true}} {
			for _, avx := range []bool{true, false} {
				useCPUAVX2 = avx
				x, err := New(append([]float32(nil), xv...), tc.shape, tensor.CPU, req[0])
				if err != nil {
					t.Fatal(err)
				}
				w, err := New(append([]float32(nil), wv...), []int{c}, tensor.CPU, req[1])
				if err != nil {
					t.Fatal(err)
				}
				b, err := New(append([]float32(nil), bv...), []int{c}, tensor.CPU, req[2])
				if err != nil {
					t.Fatal(err)
				}
				mean, err := New(append([]float32(nil), meanV...), []int{c}, tensor.CPU, false)
				if err != nil {
					t.Fatal(err)
				}
				variance, err := New(append([]float32(nil), varV...), []int{c}, tensor.CPU, false)
				if err != nil {
					t.Fatal(err)
				}
				y := BatchNorm(x, w, b, mean, variance, BatchNormOptions{Training: false, ChannelsLast: tc.channelsLast, Eps: eps})
				y.backward(up)
				y.ReleaseGraph()
				s, err := batchNormShape(tc.shape, tc.channelsLast, false)
				if err != nil {
					t.Fatal(err)
				}
				wantDX := make([]float32, total)
				wantDW := make([]float32, c)
				wantDB := make([]float32, c)
				for ch := 0; ch < c; ch++ {
					mu := meanV[ch]
					iv := float32(1 / math.Sqrt(float64(varV[ch]+eps)))
					gamma := wv[ch]
					var sumNorm, sum float64
					for sample := 0; sample < s.samples; sample++ {
						idx := s.index(sample, ch)
						gv := up[idx]
						wantDX[idx] = gv * gamma * iv
						sumNorm += float64(gv * ((xv[idx] - mu) * iv))
						sum += float64(gv)
					}
					wantDW[ch] = float32(sumNorm)
					wantDB[ch] = float32(sum)
				}
				label := tc.name + "/avx=" + btoa(avx) + "/req=" + btoa(req[0]) + btoa(req[1]) + btoa(req[2])
				if req[0] {
					p4Close(t, label+" dx", x.Grad, wantDX, 3e-5, 5e-5)
				} else if x.Grad != nil {
					t.Fatalf("%s unexpected x grad", label)
				}
				if req[1] {
					p4Close(t, label+" dw", w.Grad, wantDW, 3e-5, 5e-5)
				}
				if req[2] {
					p4Close(t, label+" db", b.Grad, wantDB, 2e-5, 5e-5)
				}
				x.Close()
				w.Close()
				b.Close()
				mean.Close()
				variance.Close()
			}
		}
	}
}

func btoa(v bool) string {
	if v {
		return "1"
	}
	return "0"
}

func p4RMSpropStep(p, grad, sq, ga, buf []float32, n int, params []float32) {
	alpha, oneMinusAlpha, decay, eps, lr, momentum := params[0], params[1], params[2], params[3], params[4], params[5]
	k := n &^ 7
	for j := 0; j < k; j++ {
		g := grad[j]
		if decay != 0 {
			g += decay * p[j]
		}
		sj := alpha*sq[j] + oneMinusAlpha*g*g
		sq[j] = sj
		var avg float32
		if ga != nil {
			gj := alpha*ga[j] + oneMinusAlpha*g
			ga[j] = gj
			diff := float64(sj - gj*gj)
			if diff < 0 {
				diff = 0
			}
			avg = float32(math.Sqrt(diff)) + eps
		} else {
			avg = float32(math.Sqrt(float64(sj))) + eps
		}
		if buf != nil {
			bj := momentum*buf[j] + g/avg
			buf[j] = bj
			p[j] -= lr * bj
		} else {
			p[j] -= lr * g / avg
		}
	}
}

func TestCPUPerfPhase4RMSpropKernelAndStep(t *testing.T) {
	if !useCPUAVX2 {
		t.Skip("AVX2 unavailable")
	}
	prev := useCPUAVX2
	defer func() { useCPUAVX2 = prev }()
	for _, n := range p4Lengths {
		for _, cfgs := range []struct {
			name string
			ga   bool
			buf  bool
			dec  float32
		}{
			{"std", false, false, 0},
			{"decay", false, false, 0.1},
			{"direct", false, false, 0.1},
			{"centered", true, false, 0.1},
			{"momentum", false, true, 0.1},
			{"centered_momentum", true, true, 0.1},
		} {
			if cfgs.name == "direct" {
				continue
			}
			backing := n
			if backing < 8 {
				backing = 8
			}
			p0 := p4Vals(backing, 0.03, 1.0)[:n]
			g0 := p4Vals(backing, 0.2, 0.01)[:n]
			sq0 := make([]float32, n)
			for i := range sq0 {
				sq0[i] = 0.1 + float32(i%7)*0.01
			}
			ga0 := p4Vals(backing, 0.02, 0.0)[:n]
			buf0 := p4Vals(backing, 0.04, 0.1)[:n]
			params := []float32{0.9, 0.1, cfgs.dec, 1e-8, 0.01, 0.9}
			if !cfgs.buf {
				params[5] = 0
			}
			pA, sqA := append([]float32(nil), p0...), append([]float32(nil), sq0...)
			gA, bA := append([]float32(nil), ga0...), append([]float32(nil), buf0...)
			pS, sqS := append([]float32(nil), p0...), append([]float32(nil), sq0...)
			gS, bS := append([]float32(nil), ga0...), append([]float32(nil), buf0...)
			dummy := make([]float32, 8)
			pp, pg, pss := &dummy[0], &dummy[0], &dummy[0]
			var pga, pbuf *float32
			if n > 0 {
				pp, pg, pss = &pA[0], &g0[0], &sqA[0]
				if cfgs.ga {
					pga = &gA[0]
				}
				if cfgs.buf {
					pbuf = &bA[0]
				}
			} else {
				if cfgs.ga {
					pga = &dummy[0]
				}
				if cfgs.buf {
					pbuf = &dummy[0]
				}
			}
			rmspropStepAVX(pp, pg, pss, pga, pbuf, n, &params[0])
			var refGA, refBuf []float32
			if cfgs.ga {
				refGA = gS
			}
			if cfgs.buf {
				refBuf = bS
			}
			p4RMSpropStep(pS, g0, sqS, refGA, refBuf, n, params)
			label := cfgs.name + "/" + itoa(n)
			p4Close(t, label+" p", pA[:n&^7], pS[:n&^7], 2e-5, 2e-5)
			p4Close(t, label+" sq", sqA[:n&^7], sqS[:n&^7], 2e-5, 2e-5)
			if cfgs.ga {
				p4Close(t, label+" ga", gA[:n&^7], gS[:n&^7], 2e-5, 2e-5)
			}
			if cfgs.buf {
				p4Close(t, label+" buf", bA[:n&^7], bS[:n&^7], 2e-5, 2e-5)
			}
		}
		for _, opts := range []struct {
			name string
			o    RMSpropOptions
		}{
			{"std", RMSpropOptions{LR: 0.01, Alpha: 0.9, Eps: 1e-8}},
			{"momentum", RMSpropOptions{LR: 0.01, Alpha: 0.9, Eps: 1e-8, Momentum: 0.9, WeightDecay: 0.1}},
			{"centered", RMSpropOptions{LR: 0.01, Alpha: 0.9, Eps: 1e-8, Centered: true}},
			{"centered_momentum_decay", RMSpropOptions{LR: 0.01, Alpha: 0.9, Eps: 1e-8, Centered: true, Momentum: 0.9, WeightDecay: 0.1}},
		} {
			run := func(avx bool) ([]float32, []float32, []float32, []float32) {
				useCPUAVX2 = avx
				pinit := p4Vals(n, 0.04, 1.0)
				p, err := New(append([]float32(nil), pinit...), []int{n}, tensor.CPU, true)
				if err != nil {
					t.Fatal(err)
				}
				defer p.Close()
				o := NewRMSprop([]Parameter{{Name: "w", Value: p}}, opts.o)
				defer o.Close()
				for step := 0; step < 3; step++ {
					p.Grad = append([]float32(nil), p4Vals(n+step, 0.18, 0.02)[:n]...)
					o.Step()
				}
				var ga []float32
				if opts.o.Centered {
					ga = append([]float32(nil), o.GradAvg[0]...)
				}
				var mo []float32
				if opts.o.Momentum > 0 {
					mo = append([]float32(nil), o.GradMomentum[0]...)
				}
				return append([]float32(nil), p.Data...), append([]float32(nil), o.SquareAvg[0]...), ga, mo
			}
			pA, sqA, gaA, moA := run(true)
			pS, sqS, gaS, moS := run(false)
			label := "step/" + opts.name + "/" + itoa(n)
			p4Close(t, label+" p", pA, pS, 3e-5, 3e-5)
			p4Close(t, label+" sq", sqA, sqS, 3e-5, 3e-5)
			if opts.o.Centered {
				p4Close(t, label+" ga", gaA, gaS, 3e-5, 3e-5)
			}
			if opts.o.Momentum > 0 {
				p4Close(t, label+" mom", moA, moS, 3e-5, 3e-5)
			}
		}
	}
}

func p4SGDStep(p, grad, buf []float32, n int, params []float32, first bool) {
	lr, decay, momentum, oneMinusDamp, sign := params[0], params[1], params[2], params[3], params[4]
	nesterov := params[6] != 0
	k := n &^ 7
	for i := 0; i < k; i++ {
		g := grad[i] * sign
		g += decay * p[i]
		if first {
			buf[i] = g
			if nesterov {
				g += momentum * buf[i]
			} else {
				g = buf[i]
			}
		} else {
			buf[i] = momentum*buf[i] + oneMinusDamp*g
			if nesterov {
				g += momentum * buf[i]
			} else {
				g = buf[i]
			}
		}
		p[i] -= lr * g
	}
}

func TestCPUPerfPhase4SGDKernelAndStep(t *testing.T) {
	if !useCPUAVX2 {
		t.Skip("AVX2 unavailable")
	}
	prev := useCPUAVX2
	defer func() { useCPUAVX2 = prev }()
	for _, n := range p4Lengths {
		for _, tc := range []struct {
			name     string
			first    bool
			nesterov bool
			sign     float32
		}{
			{"subsequent", false, false, 1},
			{"subsequent_nesterov", false, true, 1},
			{"first", true, false, 1},
			{"first_nesterov", true, true, 1},
			{"maximize", false, false, -1},
		} {
			p0, g0, b0 := p4Vals(n, 0.04, 1.0), p4Vals(n+7, 0.16, 0.01)[:n], p4Vals(n, 0.02, 0.2)
			params := []float32{0.05, 0.02, 0.9, 0.8, tc.sign, 0, 0}
			if tc.first {
				params[5] = 1
			}
			if tc.nesterov {
				params[6] = 1
			}
			pA, bA := append([]float32(nil), p0...), append([]float32(nil), b0...)
			pS, bS := append([]float32(nil), p0...), append([]float32(nil), b0...)
			var ppA, pgA, pbA *float32
			if n > 0 {
				ppA, pgA, pbA = &pA[0], &g0[0], &bA[0]
			} else {
				z := make([]float32, 8)
				ppA, pgA, pbA = &z[0], &p4Vals(8, 0, 0)[0], &z[0]
			}
			sgdMomentumStepAVX(ppA, pgA, pbA, n, &params[0])
			p4SGDStep(pS, g0, bS, n, params, tc.first)
			label := tc.name + "/" + itoa(n)
			p4Close(t, label+" p", pA[:n&^7], pS[:n&^7], 3e-6, 3e-6)
			p4Close(t, label+" buf", bA[:n&^7], bS[:n&^7], 3e-6, 3e-6)
		}
		if n == 0 {
			continue
		}
		for _, opts := range []struct {
			name string
			o    SGDOptions
		}{
			{"momentum_decay", SGDOptions{LR: 0.05, Momentum: 0.9, WeightDecay: 0.02}},
			{"nesterov", SGDOptions{LR: 0.05, Momentum: 0.9, WeightDecay: 0.02, Nesterov: true}},
			{"dampening", SGDOptions{LR: 0.05, Momentum: 0.9, Dampening: 0.2, WeightDecay: 0.02}},
			{"maximize", SGDOptions{LR: 0.05, Momentum: 0.9, WeightDecay: 0.02, Maximize: true}},
		} {
			run := func(avx bool) []float32 {
				useCPUAVX2 = avx
				pinit := p4Vals(n, 0.04, 1.0)
				p, err := New(append([]float32(nil), pinit...), []int{n}, tensor.CPU, true)
				if err != nil {
					t.Fatal(err)
				}
				defer p.Close()
				o, err := NewSGD([]Parameter{{Name: "w", Value: p}}, opts.o)
				if err != nil {
					t.Fatal(err)
				}
				defer o.Close()
				for step := 0; step < 3; step++ {
					p.Grad = append([]float32(nil), p4Vals(n+step, 0.14, 0.02)[:n]...)
					o.Step()
				}
				return append([]float32(nil), p.Data...)
			}
			pA, pS := run(true), run(false)
			p4Close(t, "sgd/"+opts.name+"/"+itoa(n), pA, pS, 5e-6, 5e-6)
		}
	}
}

func BenchmarkCPULosses(b *testing.B) {
	n := 1 << 16
	pv, tv := p4Vals(n, 0.07, 0.01), p4Vals(n, 0.05, -0.02)
	pred, err := New(pv, []int{n}, tensor.CPU, true)
	if err != nil {
		b.Fatal(err)
	}
	defer pred.Close()
	tgt, err := New(tv, []int{n}, tensor.CPU, false)
	if err != nil {
		b.Fatal(err)
	}
	defer tgt.Close()
	for _, tc := range []struct {
		name string
		fn   func(*Tensor, *Tensor, LossOptions) *Tensor
	}{
		{"mse", MSELoss},
		{"l1", L1Loss},
		{"smooth_l1", SmoothL1Loss},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				loss := tc.fn(pred, tgt, LossOptions{})
				if err := loss.Backward(); err != nil {
					b.Fatal(err)
				}
				loss.ReleaseGraph()
				pred.ZeroGrad()
			}
		})
	}
}

func BenchmarkGroupNormBackwardCPU(b *testing.B) {
	shape := []int{2, 4, 64}
	c, groups := 64, 4
	total := 2 * 4 * c
	xv := p4Vals(total, 0.07, 0.01)
	wv := p4Vals(c, 0.11, 0.5)
	bv := p4Vals(c, 0.04, -0.2)
	up := p4Vals(total, 0.09, 0.03)
	x, err := New(xv, shape, tensor.CPU, true)
	if err != nil {
		b.Fatal(err)
	}
	defer x.Close()
	w, err := New(wv, []int{c}, tensor.CPU, true)
	if err != nil {
		b.Fatal(err)
	}
	defer w.Close()
	bias, err := New(bv, []int{c}, tensor.CPU, true)
	if err != nil {
		b.Fatal(err)
	}
	defer bias.Close()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		y := GroupNorm(x, w, bias, groups, 1e-5)
		y.backward(up)
		y.ReleaseGraph()
		x.ZeroGrad()
		w.ZeroGrad()
		bias.ZeroGrad()
	}
}

func BenchmarkRMSpropStepCPU(b *testing.B) {
	n := 1 << 16
	for _, tc := range []struct {
		name string
		o    RMSpropOptions
	}{
		{"standard", RMSpropOptions{LR: 0.01, Alpha: 0.9, Eps: 1e-8}},
		{"momentum", RMSpropOptions{LR: 0.01, Alpha: 0.9, Eps: 1e-8, Momentum: 0.9, WeightDecay: 0.01}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			pv := p4Vals(n, 0.02, 1.0)
			p, err := New(pv, []int{n}, tensor.CPU, false)
			if err != nil {
				b.Fatal(err)
			}
			defer p.Close()
			p.Grad = p4Vals(n, 0.15, 0.01)
			o := NewRMSprop([]Parameter{{Name: "w", Value: p}}, tc.o)
			defer o.Close()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				o.Step()
			}
		})
	}
}

func BenchmarkSGDMomentumStepCPU(b *testing.B) {
	n := 1 << 16
	for _, tc := range []struct {
		name string
		o    SGDOptions
	}{
		{"momentum", SGDOptions{LR: 0.05, Momentum: 0.9, WeightDecay: 0.01}},
		{"nesterov", SGDOptions{LR: 0.05, Momentum: 0.9, WeightDecay: 0.01, Nesterov: true}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			pv := p4Vals(n, 0.02, 1.0)
			p, err := New(pv, []int{n}, tensor.CPU, false)
			if err != nil {
				b.Fatal(err)
			}
			defer p.Close()
			p.Grad = p4Vals(n, 0.15, 0.01)
			o, err := NewSGD([]Parameter{{Name: "w", Value: p}}, tc.o)
			if err != nil {
				b.Fatal(err)
			}
			defer o.Close()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				o.Step()
			}
		})
	}
}

func BenchmarkCPUBinaryMaxMin(b *testing.B) {
	n := 1 << 16
	av, bv := p4Vals(n, 0.08, 0.01), p4Vals(n+11, 0.06, -0.02)[:n]
	a, err := New(av, []int{n}, tensor.CPU, false)
	if err != nil {
		b.Fatal(err)
	}
	defer a.Close()
	bb, err := New(bv, []int{n}, tensor.CPU, false)
	if err != nil {
		b.Fatal(err)
	}
	defer bb.Close()
	for _, tc := range []struct {
		name string
		fn   func(*Tensor, *Tensor) *Tensor
	}{
		{"max", Max},
		{"min", Min},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				y := tc.fn(a, bb)
				y.ReleaseGraph()
			}
		})
	}
}
