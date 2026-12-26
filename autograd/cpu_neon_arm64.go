//go:build arm64

package autograd

import (
	"math"
	"unsafe"
)

var useCPUAVX2 = true

//go:noescape
func addAVX(dst, a, b *float32, n int)

//go:noescape
func subAVX(dst, a, b *float32, n int)

//go:noescape
func mulAVX(dst, a, b *float32, n int)

//go:noescape
func divAVX(dst, a, b *float32, n int)

//go:noescape
func addAccumAVX(dst, src *float32, n int)

//go:noescape
func subAccumAVX(dst, src *float32, n int)

//go:noescape
func mulAccumAVX(dst, a, b *float32, n int)

//go:noescape
func axpyAVX(dst, src *float32, n int, alpha float32)

//go:noescape
func scaleAVX(dst, src *float32, n int, alpha float32)

//go:noescape
func addScalarAVX(dst, src *float32, n int, alpha float32)

//go:noescape
func affineAVX(dst, src *float32, n int, scale, shift float32)

//go:noescape
func addFillAVX(dst *float32, n int, fill float32)

//go:noescape
func reluFwdAVX(dst, src *float32, n int)

//go:noescape
func reluBwdAVX(dst, src, grad *float32, n int)

//go:noescape
func clampFwdAVX(dst, src *float32, n int, lo, hi float32)

//go:noescape
func clampBwdAVX(dst, src, grad *float32, n int, lo, hi float32)

//go:noescape
func dotAVX(a, b *float32, n int) float32

//go:noescape
func sumAVX(a *float32, n int) float32

//go:noescape
func sumSqDiffAVX(a *float32, n int, mean float32) float32

//go:noescape
func binMaxAVX(dst, a, b *float32, n int)

//go:noescape
func binMinAVX(dst, a, b *float32, n int)

//go:noescape
func mseLossFwdAVX(pred, target *float32, n int) float32

//go:noescape
func mseLossBwdAVX(dx, pred, target *float32, n int, scale float32)

//go:noescape
func l1LossFwdAVX(pred, target *float32, n int) float32

//go:noescape
func l1LossBwdAVX(dx, pred, target *float32, n int, scale float32)

//go:noescape
func hardSigmoidFwdAVX(dst, src *float32, n int)

//go:noescape
func hardSigmoidBwdAVX(dst, src, grad *float32, n int)

//go:noescape
func hardSwishFwdAVX(dst, src *float32, n int)

//go:noescape
func hardSwishBwdAVX(dst, src, grad *float32, n int)

//go:noescape
func adamwStepAVX(p, grad, m, v *float32, n int, params *float32)

//go:noescape
func sgdMomentumStepAVX(p, grad, buf *float32, n int, params *float32)

//go:noescape
func rmspropStepAVX(p, grad, sq, ga, buf *float32, n int, params *float32)

//go:noescape
func biasResidualFwdAVX(dst, x, b, r *float32, n int)

//go:noescape
func dotInt8F32AVX(x *float32, q *int8, n int) float32

//go:noescape
func dotInt8F32x4AVX(x0, x1, x2, x3 *float32, q *int8, n int, out *float32)

//go:noescape
func dotInt8F32o4AVX(x *float32, q0, q1, q2, q3 *int8, n int, out *float32)

func f32abs(x float32) float32 {
	return math.Float32frombits(math.Float32bits(x) & 0x7fffffff)
}

func expSubMaxAVX(dst, src *float32, n int, maxVal float32) float32 {
	k := n &^ 7
	if k == 0 {
		return 0
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	var sum float32
	for i := 0; i < k; i++ {
		e := float32(math.Exp(float64(s[i] - maxVal)))
		d[i] = e
		sum += e
	}
	return sum
}

func geluFwdAVX(dst, src *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	const invSqrt2 = float32(1 / math.Sqrt2)
	for i := 0; i < k; i++ {
		x := s[i]
		if x > 10 {
			d[i] = x
		} else if x < -10 {
			d[i] = 0
		} else {
			d[i] = 0.5 * x * (1 + erfApprox32(x*invSqrt2))
		}
	}
}

func geluBwdAVX(dst, src, grad *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	s := unsafe.Slice(src, k)
	g := unsafe.Slice(grad, k)
	const invSqrt2 = float32(1 / math.Sqrt2)
	const invSqrt2Pi32 = float32(invSqrt2Pi)
	for i := 0; i < k; i++ {
		x := s[i]
		if math.IsNaN(float64(x)) {
			d[i] += g[i] * x
		} else if x > 10 {
			d[i] += g[i]
		} else if x >= -10 {
			e := float32(math.Exp(float64(-0.5 * x * x)))
			ax := x * invSqrt2
			if ax < 0 {
				ax = -ax
			}
			t := 1 / (1 + 0.3275911*ax)
			erfVal := 1 - (((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*e
			if x < 0 {
				erfVal = -erfVal
			}
			d[i] += g[i] * (0.5*(1+erfVal) + x*e*invSqrt2Pi32)
		}
	}
}

func geluApproxFwdAVX(dst, src *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		v := float64(s[i])
		d[i] = float32(.5 * v * (1 + math.Tanh(sqrt2OverPi*(v+.044715*v*v*v))))
	}
}

func geluApproxBwdAVX(dst, src, grad *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	s := unsafe.Slice(src, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		v := float64(s[i])
		u := sqrt2OverPi * (v + .044715*v*v*v)
		th := math.Tanh(u)
		d[i] += g[i] * float32(.5*(1+th)+.5*v*(1-th*th)*sqrt2OverPi*(1+3*.044715*v*v))
	}
}

func expAVX(dst, src *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		d[i] = float32(math.Exp(float64(s[i])))
	}
}

func logAVX(dst, src *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		d[i] = float32(math.Log(float64(s[i])))
	}
}

func logBwdAVX(dst, src, grad *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	s := unsafe.Slice(src, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		d[i] += g[i] * (1 / s[i])
	}
}

func log1pAVX(dst, src *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		d[i] = float32(math.Log1p(float64(s[i])))
	}
}

func log1pBwdAVX(dst, src, grad *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	s := unsafe.Slice(src, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		d[i] += g[i] * (1 / (1 + s[i]))
	}
}

func expm1AVX(dst, src *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		d[i] = float32(math.Expm1(float64(s[i])))
	}
}

func expm1BwdAVX(dst, y, grad *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	ys := unsafe.Slice(y, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		d[i] += g[i] * (ys[i] + 1)
	}
}

func softplusAVX(dst, src *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		x := s[i]
		if math.IsNaN(float64(x)) {
			d[i] = x
			continue
		}
		ax := x
		if ax < 0 {
			ax = -ax
		}
		var t float32
		if ax <= 87.336548 {
			t = float32(math.Log1p(math.Exp(-float64(ax))))
		}
		if x > 0 {
			d[i] = x + t
		} else {
			d[i] = t
		}
	}
}

func softplusBwdAVX(dst, src, grad *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	s := unsafe.Slice(src, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		d[i] += g[i] * sigmoid32(s[i])
	}
}

func erfAVX(dst, src *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		d[i] = float32(math.Erf(float64(s[i])))
	}
}

func erfBwdAVX(dst, src, grad *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	s := unsafe.Slice(src, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		x := float64(s[i])
		d[i] += g[i] * float32(2/math.Sqrt(math.Pi)*math.Exp(-x*x))
	}
}

func sinCosAVX(dst, src *float32, n int, isCos int) int {
	k := n &^ 7
	if k == 0 {
		return 0
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	if isCos != 0 {
		for i := 0; i < k; i++ {
			d[i] = float32(math.Cos(float64(s[i])))
		}
	} else {
		for i := 0; i < k; i++ {
			d[i] = float32(math.Sin(float64(s[i])))
		}
	}
	return 0
}

func sinCosBwdAVX(dx, x, grad *float32, n int, isCos int) int {
	k := n &^ 7
	if k == 0 {
		return 0
	}
	d := unsafe.Slice(dx, k)
	xs := unsafe.Slice(x, k)
	g := unsafe.Slice(grad, k)
	if isCos != 0 {
		for i := 0; i < k; i++ {
			d[i] -= g[i] * float32(math.Sin(float64(xs[i])))
		}
	} else {
		for i := 0; i < k; i++ {
			d[i] += g[i] * float32(math.Cos(float64(xs[i])))
		}
	}
	return 0
}

func sigmoidFwdAVX(dst, src *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		d[i] = sigmoid32(s[i])
	}
}

func sigmoidBwdAVX(dst, y, grad *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	ys := unsafe.Slice(y, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		v := ys[i]
		d[i] += g[i] * v * (1 - v)
	}
}

func siluFwdAVX(dst, src *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		x := s[i]
		d[i] = x * sigmoid32(x)
	}
}

func siluBwdAVX(dst, src, grad *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	s := unsafe.Slice(src, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		x := s[i]
		sig := sigmoid32(x)
		d[i] += g[i] * sig * (1 + x*(1-sig))
	}
}

func tanhFwdAVX(dst, src *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		d[i] = float32(math.Tanh(float64(s[i])))
	}
}

func tanhBwdAVX(dst, y, grad *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	ys := unsafe.Slice(y, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		v := ys[i]
		d[i] += g[i] * (1 - v*v)
	}
}

func sqrtFwdAVX(dst, src *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		d[i] = float32(math.Sqrt(float64(s[i])))
	}
}

func sqrtBwdAVX(dst, y, grad *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	ys := unsafe.Slice(y, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		d[i] += g[i] * (0.5 / ys[i])
	}
}

func absFwdAVX(dst, src *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		d[i] = float32(math.Abs(float64(s[i])))
	}
}

func absBwdAVX(dst, src, grad *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	s := unsafe.Slice(src, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		if s[i] < 0 {
			d[i] -= g[i]
		} else if s[i] > 0 {
			d[i] += g[i]
		}
	}
}

func logSoftmaxBwdAVX(dst, y, grad *float32, n int, dot float32) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	ys := unsafe.Slice(y, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		d[i] += g[i] - float32(math.Exp(float64(ys[i])))*dot
	}
}

func softmaxBwdAVX(dst, y, grad *float32, n int, dot float32) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	ys := unsafe.Slice(y, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		d[i] += ys[i] * (g[i] - dot)
	}
}

func maxAVX(a *float32, n int) float32 {
	k := n &^ 7
	if k == 0 {
		return float32(math.Inf(-1))
	}
	s := unsafe.Slice(a, k)
	mx := float32(math.Inf(-1))
	for i := 0; i < k; i++ {
		if s[i] > mx {
			mx = s[i]
		}
	}
	return mx
}

func smoothL1FwdAVX(dst, pred, target *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	p := unsafe.Slice(pred, k)
	t := unsafe.Slice(target, k)
	for i := 0; i < k; i++ {
		diff := p[i] - t[i]
		ad := f32abs(diff)
		if ad < 1 {
			d[i] = .5 * diff * diff
		} else {
			d[i] = ad - .5
		}
	}
}

func smoothL1BwdAVX(dst, pred, target, grad *float32, n int, sign float32) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	p := unsafe.Slice(pred, k)
	t := unsafe.Slice(target, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		diff := p[i] - t[i]
		s := diff
		if !(f32abs(diff) < 1) {
			if diff > 0 {
				s = 1
			} else if diff < 0 {
				s = -1
			}
		}
		d[i] += (sign * g[i]) * s
	}
}

func bceLogitsFwdAVX(logits, target *float32, n int) float32 {
	k := n &^ 7
	if k == 0 {
		return 0
	}
	xs, ys := unsafe.Slice(logits, k), unsafe.Slice(target, k)
	var sum float32
	for i := 0; i < k; i++ {
		sum += bceLogits32(xs[i], ys[i])
	}
	return sum
}

func bceLogitsFwdElemAVX(dst, logits, target *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	xs := unsafe.Slice(logits, k)
	ys := unsafe.Slice(target, k)
	for i := 0; i < k; i++ {
		d[i] = bceLogits32(xs[i], ys[i])
	}
}

func bceLogitsBwdDtAVX(dt, logits *float32, n int, negScale float32) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dt, k)
	xs := unsafe.Slice(logits, k)
	for i := 0; i < k; i++ {
		d[i] += negScale * xs[i]
	}
}

func mishFwdAVX(dst, src *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		d[i] = mish32(s[i])
	}
}

func mishBwdAVX(dst, src, grad *float32, n int) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	s := unsafe.Slice(src, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		d[i] += g[i] * mishGrad32(s[i])
	}
}

func layerNormFwdAVX(dst, x, w, b *float32, n int, mean, inv float32) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	xs := unsafe.Slice(x, k)
	ws := unsafe.Slice(w, k)
	bs := unsafe.Slice(b, k)
	for i := 0; i < k; i++ {
		d[i] = (xs[i]-mean)*inv*ws[i] + bs[i]
	}
}

func layerNormBwdStatsAVX(x, grad, w, localW, localB *float32, n int, mean, inv float32, outStats *float32) {
	stats := unsafe.Slice(outStats, 2)
	k := n &^ 7
	if k == 0 {
		stats[0], stats[1] = 0, 0
		return
	}
	xs := unsafe.Slice(x, k)
	gs := unsafe.Slice(grad, k)
	ws := unsafe.Slice(w, k)
	var lw, lb []float32
	if localW != nil {
		lw = unsafe.Slice(localW, k)
	}
	if localB != nil {
		lb = unsafe.Slice(localB, k)
	}
	var sg, sgn float32
	for i := 0; i < k; i++ {
		norm := (xs[i] - mean) * inv
		gv := gs[i]
		z := gv * ws[i]
		sg += z
		sgn += z * norm
		if lw != nil {
			lw[i] += gv * norm
		}
		if lb != nil {
			lb[i] += gv
		}
	}
	stats[0], stats[1] = sg, sgn
}

func layerNormBwdDxAVX(dx, x, grad, w *float32, n int, mean, inv, sg, sgn float32) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dx, k)
	xs := unsafe.Slice(x, k)
	gs := unsafe.Slice(grad, k)
	ws := unsafe.Slice(w, k)
	for i := 0; i < k; i++ {
		norm := (xs[i] - mean) * inv
		d[i] += inv * (gs[i]*ws[i] - sg - norm*sgn)
	}
}

func rmsNormFwdAVX(dst, x, w *float32, n int, inv float32) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	xs := unsafe.Slice(x, k)
	ws := unsafe.Slice(w, k)
	for i := 0; i < k; i++ {
		d[i] = xs[i] * inv * ws[i]
	}
}

func rmsNormBwdStatsAVX(x, grad, w, localW *float32, n int, inv float32) float32 {
	k := n &^ 7
	if k == 0 {
		return 0
	}
	xs := unsafe.Slice(x, k)
	gs := unsafe.Slice(grad, k)
	ws := unsafe.Slice(w, k)
	var lw []float32
	if localW != nil {
		lw = unsafe.Slice(localW, k)
	}
	var dot float32
	for i := 0; i < k; i++ {
		gw := gs[i] * ws[i]
		dot += gw * xs[i]
		if lw != nil {
			lw[i] += gs[i] * xs[i] * inv
		}
	}
	return dot
}

func rmsNormBwdDxAVX(dx, x, grad, w *float32, n int, inv, coeff float32) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dx, k)
	xs := unsafe.Slice(x, k)
	gs := unsafe.Slice(grad, k)
	ws := unsafe.Slice(w, k)
	for i := 0; i < k; i++ {
		d[i] += gs[i]*ws[i]*inv - xs[i]*coeff
	}
}

func leakyReluFwdAVX(dst, src *float32, n int, slope float32) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		x := s[i]
		if x > 0 {
			d[i] = x
		} else {
			d[i] = x * slope
		}
	}
}

func leakyReluBwdAVX(dst, src, grad *float32, n int, slope float32) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	s := unsafe.Slice(src, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		if s[i] > 0 {
			d[i] += g[i]
		} else {
			d[i] += g[i] * slope
		}
	}
}

func eluFwdAVX(dst, src *float32, n int, alpha float32) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		x := s[i]
		if x > 0 {
			d[i] = x
		} else {
			d[i] = alpha * float32(math.Expm1(float64(x)))
		}
	}
}

func eluBwdAVX(dst, src, y, grad *float32, n int, alpha float32) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d := unsafe.Slice(dst, k)
	s := unsafe.Slice(src, k)
	ys := unsafe.Slice(y, k)
	g := unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		if s[i] > 0 {
			d[i] += g[i]
		} else {
			d[i] += g[i] * (ys[i] + alpha)
		}
	}
}

func dropoutFwdAVX(dst, src *float32, n int, startIdx, seed, cutoff uint32, invKeep float32) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, s := unsafe.Slice(dst, k), unsafe.Slice(src, k)
	for i := 0; i < k; i++ {
		x := (startIdx + uint32(i)) ^ seed
		x ^= x >> 16
		x *= 0x7feb352d
		x ^= x >> 15
		x *= 0x846ca68b
		x ^= x >> 16
		if x >= cutoff {
			d[i] = s[i] * invKeep
		} else {
			d[i] = 0
		}
	}
}

func dropoutBwdAVX(dst, grad *float32, n int, startIdx, seed, cutoff uint32, invKeep float32) {
	k := n &^ 7
	if k == 0 {
		return
	}
	d, g := unsafe.Slice(dst, k), unsafe.Slice(grad, k)
	for i := 0; i < k; i++ {
		x := (startIdx + uint32(i)) ^ seed
		x ^= x >> 16
		x *= 0x7feb352d
		x ^= x >> 15
		x *= 0x846ca68b
		x ^= x >> 16
		if x >= cutoff {
			d[i] += g[i] * invKeep
		}
	}
}

func transpose8x8AVX(dst, src *float32, dstStride, srcStride int) {
	d := unsafe.Slice(dst, 7*dstStride+8)
	s := unsafe.Slice(src, 7*srcStride+8)
	for i := 0; i < 8; i++ {
		for j := 0; j < 8; j++ {
			d[i*dstStride+j] = s[j*srcStride+i]
		}
	}
}

func transpose8x8AddAVX(dst, src *float32, dstStride, srcStride int) {
	d := unsafe.Slice(dst, 7*dstStride+8)
	s := unsafe.Slice(src, 7*srcStride+8)
	for i := 0; i < 8; i++ {
		for j := 0; j < 8; j++ {
			d[i*dstStride+j] += s[j*srcStride+i]
		}
	}
}

func dotInt4F32AVX(x *float32, packed *uint8, n int) float32 {
	k := n &^ 15
	if k == 0 {
		return 0
	}
	xs := unsafe.Slice(x, k)
	ps := unsafe.Slice(packed, k/2)
	var sum float32
	for i := 0; i < k; i += 16 {
		base := i / 2
		for j := 0; j < 8; j++ {
			b := ps[base+j]
			sum += xs[i+j]*float32(int(b&0x0f)-8) + xs[i+8+j]*float32(int(b>>4)-8)
		}
	}
	return sum
}

func dotInt4F32o4AVX(x *float32, p0, p1, p2, p3 *uint8, n int, out *float32) {
	o := unsafe.Slice(out, 4)
	k := n &^ 15
	o[0], o[1], o[2], o[3] = 0, 0, 0, 0
	if k == 0 {
		return
	}
	xs := unsafe.Slice(x, k)
	q := [4][]uint8{
		unsafe.Slice(p0, k/2),
		unsafe.Slice(p1, k/2),
		unsafe.Slice(p2, k/2),
		unsafe.Slice(p3, k/2),
	}
	var sum [4]float32
	for i := 0; i < k; i += 16 {
		base := i / 2
		for j := 0; j < 8; j++ {
			xlo, xhi := xs[i+j], xs[i+8+j]
			for r := 0; r < 4; r++ {
				b := q[r][base+j]
				sum[r] += xlo*float32(int(b&0x0f)-8) + xhi*float32(int(b>>4)-8)
			}
		}
	}
	o[0], o[1], o[2], o[3] = sum[0], sum[1], sum[2], sum[3]
}

func dotInt4F32x4AVX(x0, x1, x2, x3 *float32, packed *uint8, n int, out *float32) {
	o := unsafe.Slice(out, 4)
	k := n &^ 15
	o[0], o[1], o[2], o[3] = 0, 0, 0, 0
	if k == 0 {
		return
	}
	xs := [4][]float32{
		unsafe.Slice(x0, k),
		unsafe.Slice(x1, k),
		unsafe.Slice(x2, k),
		unsafe.Slice(x3, k),
	}
	ps := unsafe.Slice(packed, k/2)
	var sum [4]float32
	for i := 0; i < k; i += 16 {
		base := i / 2
		for j := 0; j < 8; j++ {
			b := ps[base+j]
			ql := float32(int(b&0x0f) - 8)
			qh := float32(int(b>>4) - 8)
			for r := 0; r < 4; r++ {
				sum[r] += xs[r][i+j]*ql + xs[r][i+8+j]*qh
			}
		}
	}
	o[0], o[1], o[2], o[3] = sum[0], sum[1], sum[2], sum[3]
}

type int4o4Args struct {
	x           *float32
	p0, p1      *uint8
	p2, p3      *uint8
	sc0, sc1    *float32
	sc2, sc3    *float32
	out         *float32
	groupBlocks int
	numGroups   int
}

func dotInt4GroupsF32o4AVX(args *int4o4Args) {
	o := unsafe.Slice(args.out, 4)
	o[0], o[1], o[2], o[3] = 0, 0, 0, 0
	ng := args.numGroups
	if ng == 0 || args.groupBlocks == 0 {
		return
	}
	blocks := args.groupBlocks
	elems := ng * blocks * 16
	xs := unsafe.Slice(args.x, elems)
	q := [4][]uint8{
		unsafe.Slice(args.p0, ng*blocks*8),
		unsafe.Slice(args.p1, ng*blocks*8),
		unsafe.Slice(args.p2, ng*blocks*8),
		unsafe.Slice(args.p3, ng*blocks*8),
	}
	sc := [4][]float32{
		unsafe.Slice(args.sc0, ng),
		unsafe.Slice(args.sc1, ng),
		unsafe.Slice(args.sc2, ng),
		unsafe.Slice(args.sc3, ng),
	}
	var total [4]float32
	for g := 0; g < ng; g++ {
		var sum [4]float32
		for blk := 0; blk < blocks; blk++ {
			i := (g*blocks + blk) * 16
			base := (g*blocks + blk) * 8
			for j := 0; j < 8; j++ {
				xlo, xhi := xs[i+j], xs[i+8+j]
				for r := 0; r < 4; r++ {
					b := q[r][base+j]
					sum[r] += xlo*float32(int(b&0x0f)-8) + xhi*float32(int(b>>4)-8)
				}
			}
		}
		for r := 0; r < 4; r++ {
			total[r] += sum[r] * sc[r][g]
		}
	}
	o[0], o[1], o[2], o[3] = total[0], total[1], total[2], total[3]
}

func dotInt4GroupsF32x4AVX(x0, x1, x2, x3 *float32, packed *uint8, scales *float32, groupBlocks, numGroups int, out *float32) {
	o := unsafe.Slice(out, 4)
	o[0], o[1], o[2], o[3] = 0, 0, 0, 0
	if numGroups == 0 || groupBlocks == 0 {
		return
	}
	elems := numGroups * groupBlocks * 16
	xs := [4][]float32{
		unsafe.Slice(x0, elems),
		unsafe.Slice(x1, elems),
		unsafe.Slice(x2, elems),
		unsafe.Slice(x3, elems),
	}
	ps := unsafe.Slice(packed, elems/2)
	sc := unsafe.Slice(scales, numGroups)
	var total [4]float32
	for g := 0; g < numGroups; g++ {
		var sum [4]float32
		for blk := 0; blk < groupBlocks; blk++ {
			i := (g*groupBlocks + blk) * 16
			base := (g*groupBlocks + blk) * 8
			for j := 0; j < 8; j++ {
				b := ps[base+j]
				ql := float32(int(b&0x0f) - 8)
				qh := float32(int(b>>4) - 8)
				for r := 0; r < 4; r++ {
					sum[r] += xs[r][i+j]*ql + xs[r][i+8+j]*qh
				}
			}
		}
		for r := 0; r < 4; r++ {
			total[r] += sum[r] * sc[g]
		}
	}
	o[0], o[1], o[2], o[3] = total[0], total[1], total[2], total[3]
}
