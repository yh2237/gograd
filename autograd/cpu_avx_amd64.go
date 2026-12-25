//go:build amd64

package autograd

func hasAVX2FMA() bool

//go:noescape
func expSubMaxAVX(dst, src *float32, n int, maxVal float32) float32

//go:noescape
func geluFwdAVX(dst, src *float32, n int)

//go:noescape
func geluBwdAVX(dst, src, grad *float32, n int)

//go:noescape
func geluApproxFwdAVX(dst, src *float32, n int)

//go:noescape
func geluApproxBwdAVX(dst, src, grad *float32, n int)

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
func expAVX(dst, src *float32, n int)

//go:noescape
func logAVX(dst, src *float32, n int)

//go:noescape
func logBwdAVX(dst, src, grad *float32, n int)

//go:noescape
func log1pAVX(dst, src *float32, n int)

//go:noescape
func log1pBwdAVX(dst, src, grad *float32, n int)

//go:noescape
func expm1AVX(dst, src *float32, n int)

//go:noescape
func expm1BwdAVX(dst, y, grad *float32, n int)

//go:noescape
func softplusAVX(dst, src *float32, n int)

//go:noescape
func softplusBwdAVX(dst, src, grad *float32, n int)

//go:noescape
func erfAVX(dst, src *float32, n int)

//go:noescape
func erfBwdAVX(dst, src, grad *float32, n int)

//go:noescape
func sinCosAVX(dst, src *float32, n int, isCos int) int

//go:noescape
func sinCosBwdAVX(dx, x, grad *float32, n int, isCos int) int

//go:noescape
func reluFwdAVX(dst, src *float32, n int)

//go:noescape
func reluBwdAVX(dst, src, grad *float32, n int)

//go:noescape
func sigmoidFwdAVX(dst, src *float32, n int)

//go:noescape
func sigmoidBwdAVX(dst, y, grad *float32, n int)

//go:noescape
func siluFwdAVX(dst, src *float32, n int)

//go:noescape
func siluBwdAVX(dst, src, grad *float32, n int)

//go:noescape
func tanhFwdAVX(dst, src *float32, n int)

//go:noescape
func tanhBwdAVX(dst, y, grad *float32, n int)

//go:noescape
func sqrtFwdAVX(dst, src *float32, n int)

//go:noescape
func sqrtBwdAVX(dst, y, grad *float32, n int)

//go:noescape
func absFwdAVX(dst, src *float32, n int)

//go:noescape
func absBwdAVX(dst, src, grad *float32, n int)

//go:noescape
func dotAVX(a, b *float32, n int) float32

//go:noescape
func sumAVX(a *float32, n int) float32

//go:noescape
func sumSqDiffAVX(a *float32, n int, mean float32) float32

//go:noescape
func logSoftmaxBwdAVX(dst, y, grad *float32, n int, dot float32)

//go:noescape
func softmaxBwdAVX(dst, y, grad *float32, n int, dot float32)

//go:noescape
func maxAVX(a *float32, n int) float32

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
func smoothL1FwdAVX(dst, pred, target *float32, n int)

//go:noescape
func smoothL1BwdAVX(dst, pred, target, grad *float32, n int, sign float32)

//go:noescape
func bceLogitsFwdAVX(logits, target *float32, n int) float32

//go:noescape
func bceLogitsFwdElemAVX(dst, logits, target *float32, n int)

//go:noescape
func bceLogitsBwdDtAVX(dt, logits *float32, n int, negScale float32)

//go:noescape
func hardSigmoidFwdAVX(dst, src *float32, n int)

//go:noescape
func hardSigmoidBwdAVX(dst, src, grad *float32, n int)

//go:noescape
func hardSwishFwdAVX(dst, src *float32, n int)

//go:noescape
func hardSwishBwdAVX(dst, src, grad *float32, n int)

//go:noescape
func mishFwdAVX(dst, src *float32, n int)

//go:noescape
func mishBwdAVX(dst, src, grad *float32, n int)

//go:noescape
func rmspropStepAVX(p, grad, sq, ga, buf *float32, n int, params *float32)

//go:noescape
func sgdMomentumStepAVX(p, grad, buf *float32, n int, params *float32)

//go:noescape
func adamwStepAVX(p, grad, m, v *float32, n int, params *float32)

//go:noescape
func layerNormFwdAVX(dst, x, w, b *float32, n int, mean, inv float32)

//go:noescape
func layerNormBwdStatsAVX(x, grad, w, localW, localB *float32, n int, mean, inv float32, outStats *float32)

//go:noescape
func layerNormBwdDxAVX(dx, x, grad, w *float32, n int, mean, inv, sg, sgn float32)

//go:noescape
func rmsNormFwdAVX(dst, x, w *float32, n int, inv float32)

//go:noescape
func rmsNormBwdStatsAVX(x, grad, w, localW *float32, n int, inv float32) float32

//go:noescape
func rmsNormBwdDxAVX(dx, x, grad, w *float32, n int, inv, coeff float32)

//go:noescape
func biasResidualFwdAVX(dst, x, b, r *float32, n int)

//go:noescape
func addFillAVX(dst *float32, n int, fill float32)

//go:noescape
func clampFwdAVX(dst, src *float32, n int, lo, hi float32)

//go:noescape
func clampBwdAVX(dst, src, grad *float32, n int, lo, hi float32)

//go:noescape
func leakyReluFwdAVX(dst, src *float32, n int, slope float32)

//go:noescape
func leakyReluBwdAVX(dst, src, grad *float32, n int, slope float32)

//go:noescape
func eluFwdAVX(dst, src *float32, n int, alpha float32)

//go:noescape
func eluBwdAVX(dst, src, y, grad *float32, n int, alpha float32)

//go:noescape
func dropoutFwdAVX(dst, src *float32, n int, startIdx, seed, cutoff uint32, invKeep float32)

//go:noescape
func dropoutBwdAVX(dst, grad *float32, n int, startIdx, seed, cutoff uint32, invKeep float32)

//go:noescape
func transpose8x8AVX(dst, src *float32, dstStride, srcStride int)

//go:noescape
func transpose8x8AddAVX(dst, src *float32, dstStride, srcStride int)

//go:noescape
func dotInt8F32AVX(x *float32, q *int8, n int) float32

//go:noescape
func dotInt8F32x4AVX(x0, x1, x2, x3 *float32, q *int8, n int, out *float32)

//go:noescape
func dotInt8F32o4AVX(x *float32, q0, q1, q2, q3 *int8, n int, out *float32)

//go:noescape
func dotInt4F32AVX(x *float32, packed *uint8, n int) float32

//go:noescape
func dotInt4F32o4AVX(x *float32, p0, p1, p2, p3 *uint8, n int, out *float32)

//go:noescape
func dotInt4F32x4AVX(x0, x1, x2, x3 *float32, packed *uint8, n int, out *float32)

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

//go:noescape
func dotInt4GroupsF32o4AVX(args *int4o4Args)

//go:noescape
func dotInt4GroupsF32x4AVX(x0, x1, x2, x3 *float32, packed *uint8, scales *float32, groupBlocks, numGroups int, out *float32)

var useCPUAVX2 = hasAVX2FMA()
