//go:build !amd64 && !arm64

package autograd

var useCPUAVX2 = false

func expSubMaxAVX(dst, src *float32, n int, maxVal float32) float32 {
	panic("autograd: AVX2 unavailable")
}
func geluFwdAVX(dst, src *float32, n int)                        { panic("autograd: AVX2 unavailable") }
func geluBwdAVX(dst, src, grad *float32, n int)                  { panic("autograd: AVX2 unavailable") }
func geluApproxFwdAVX(dst, src *float32, n int)                  { panic("autograd: AVX2 unavailable") }
func geluApproxBwdAVX(dst, src, grad *float32, n int)            { panic("autograd: AVX2 unavailable") }
func addAVX(dst, a, b *float32, n int)                           { panic("autograd: AVX2 unavailable") }
func subAVX(dst, a, b *float32, n int)                           { panic("autograd: AVX2 unavailable") }
func mulAVX(dst, a, b *float32, n int)                           { panic("autograd: AVX2 unavailable") }
func divAVX(dst, a, b *float32, n int)                           { panic("autograd: AVX2 unavailable") }
func addAccumAVX(dst, src *float32, n int)                       { panic("autograd: AVX2 unavailable") }
func subAccumAVX(dst, src *float32, n int)                       { panic("autograd: AVX2 unavailable") }
func mulAccumAVX(dst, a, b *float32, n int)                      { panic("autograd: AVX2 unavailable") }
func axpyAVX(dst, src *float32, n int, alpha float32)            { panic("autograd: AVX2 unavailable") }
func scaleAVX(dst, src *float32, n int, alpha float32)           { panic("autograd: AVX2 unavailable") }
func addScalarAVX(dst, src *float32, n int, alpha float32)       { panic("autograd: AVX2 unavailable") }
func affineAVX(dst, src *float32, n int, scale, shift float32)   { panic("autograd: AVX2 unavailable") }
func expAVX(dst, src *float32, n int)                            { panic("autograd: AVX2 unavailable") }
func logAVX(dst, src *float32, n int)                            { panic("autograd: AVX2 unavailable") }
func logBwdAVX(dst, src, grad *float32, n int)                   { panic("autograd: AVX2 unavailable") }
func log1pAVX(dst, src *float32, n int)                          { panic("autograd: AVX2 unavailable") }
func log1pBwdAVX(dst, src, grad *float32, n int)                 { panic("autograd: AVX2 unavailable") }
func expm1AVX(dst, src *float32, n int)                          { panic("autograd: AVX2 unavailable") }
func expm1BwdAVX(dst, y, grad *float32, n int)                   { panic("autograd: AVX2 unavailable") }
func softplusAVX(dst, src *float32, n int)                       { panic("autograd: AVX2 unavailable") }
func softplusBwdAVX(dst, src, grad *float32, n int)              { panic("autograd: AVX2 unavailable") }
func erfAVX(dst, src *float32, n int)                            { panic("autograd: AVX2 unavailable") }
func erfBwdAVX(dst, src, grad *float32, n int)                   { panic("autograd: AVX2 unavailable") }
func sinCosAVX(dst, src *float32, n int, isCos int) int          { panic("autograd: AVX2 unavailable") }
func sinCosBwdAVX(dx, x, grad *float32, n int, isCos int) int    { panic("autograd: AVX2 unavailable") }
func reluFwdAVX(dst, src *float32, n int)                        { panic("autograd: AVX2 unavailable") }
func reluBwdAVX(dst, src, grad *float32, n int)                  { panic("autograd: AVX2 unavailable") }
func sigmoidFwdAVX(dst, src *float32, n int)                     { panic("autograd: AVX2 unavailable") }
func sigmoidBwdAVX(dst, y, grad *float32, n int)                 { panic("autograd: AVX2 unavailable") }
func siluFwdAVX(dst, src *float32, n int)                        { panic("autograd: AVX2 unavailable") }
func siluBwdAVX(dst, src, grad *float32, n int)                  { panic("autograd: AVX2 unavailable") }
func tanhFwdAVX(dst, src *float32, n int)                        { panic("autograd: AVX2 unavailable") }
func tanhBwdAVX(dst, y, grad *float32, n int)                    { panic("autograd: AVX2 unavailable") }
func sqrtFwdAVX(dst, src *float32, n int)                        { panic("autograd: AVX2 unavailable") }
func sqrtBwdAVX(dst, y, grad *float32, n int)                    { panic("autograd: AVX2 unavailable") }
func absFwdAVX(dst, src *float32, n int)                         { panic("autograd: AVX2 unavailable") }
func absBwdAVX(dst, src, grad *float32, n int)                   { panic("autograd: AVX2 unavailable") }
func dotAVX(a, b *float32, n int) float32                        { panic("autograd: AVX2 unavailable") }
func sumAVX(a *float32, n int) float32                           { panic("autograd: AVX2 unavailable") }
func sumSqDiffAVX(a *float32, n int, mean float32) float32       { panic("autograd: AVX2 unavailable") }
func logSoftmaxBwdAVX(dst, y, grad *float32, n int, dot float32) { panic("autograd: AVX2 unavailable") }
func softmaxBwdAVX(dst, y, grad *float32, n int, dot float32)    { panic("autograd: AVX2 unavailable") }
func maxAVX(a *float32, n int) float32                           { panic("autograd: AVX2 unavailable") }
func binMaxAVX(dst, a, b *float32, n int)                        { panic("autograd: AVX2 unavailable") }
func binMinAVX(dst, a, b *float32, n int)                        { panic("autograd: AVX2 unavailable") }
func mseLossFwdAVX(pred, target *float32, n int) float32         { panic("autograd: AVX2 unavailable") }
func mseLossBwdAVX(dx, pred, target *float32, n int, scale float32) {
	panic("autograd: AVX2 unavailable")
}
func l1LossFwdAVX(pred, target *float32, n int) float32 { panic("autograd: AVX2 unavailable") }
func l1LossBwdAVX(dx, pred, target *float32, n int, scale float32) {
	panic("autograd: AVX2 unavailable")
}
func smoothL1FwdAVX(dst, pred, target *float32, n int) {
	panic("autograd: AVX2 unavailable")
}
func smoothL1BwdAVX(dst, pred, target, grad *float32, n int, sign float32) {
	panic("autograd: AVX2 unavailable")
}
func bceLogitsFwdAVX(logits, target *float32, n int) float32 {
	panic("autograd: AVX2 unavailable")
}
func bceLogitsFwdElemAVX(dst, logits, target *float32, n int) {
	panic("autograd: AVX2 unavailable")
}
func bceLogitsBwdDtAVX(dt, logits *float32, n int, negScale float32) {
	panic("autograd: AVX2 unavailable")
}
func hardSigmoidFwdAVX(dst, src *float32, n int) {
	panic("autograd: AVX2 unavailable")
}
func hardSigmoidBwdAVX(dst, src, grad *float32, n int) {
	panic("autograd: AVX2 unavailable")
}
func hardSwishFwdAVX(dst, src *float32, n int) {
	panic("autograd: AVX2 unavailable")
}
func hardSwishBwdAVX(dst, src, grad *float32, n int) {
	panic("autograd: AVX2 unavailable")
}
func mishFwdAVX(dst, src *float32, n int) {
	panic("autograd: AVX2 unavailable")
}
func mishBwdAVX(dst, src, grad *float32, n int) {
	panic("autograd: AVX2 unavailable")
}
func rmspropStepAVX(p, grad, sq, ga, buf *float32, n int, params *float32) {
	panic("autograd: AVX2 unavailable")
}
func sgdMomentumStepAVX(p, grad, buf *float32, n int, params *float32) {
	panic("autograd: AVX2 unavailable")
}
func adamwStepAVX(p, grad, m, v *float32, n int, params *float32) {
	panic("autograd: AVX2 unavailable")
}
func layerNormFwdAVX(dst, x, w, b *float32, n int, mean, inv float32) {
	panic("autograd: AVX2 unavailable")
}
func layerNormBwdStatsAVX(x, grad, w, localW, localB *float32, n int, mean, inv float32, outStats *float32) {
	panic("autograd: AVX2 unavailable")
}
func layerNormBwdDxAVX(dx, x, grad, w *float32, n int, mean, inv, sg, sgn float32) {
	panic("autograd: AVX2 unavailable")
}
func rmsNormFwdAVX(dst, x, w *float32, n int, inv float32) {
	panic("autograd: AVX2 unavailable")
}
func rmsNormBwdStatsAVX(x, grad, w, localW *float32, n int, inv float32) float32 {
	panic("autograd: AVX2 unavailable")
}
func rmsNormBwdDxAVX(dx, x, grad, w *float32, n int, inv, coeff float32) {
	panic("autograd: AVX2 unavailable")
}
func biasResidualFwdAVX(dst, x, b, r *float32, n int) {
	panic("autograd: AVX2 unavailable")
}
func addFillAVX(dst *float32, n int, fill float32) {
	panic("autograd: AVX2 unavailable")
}
func clampFwdAVX(dst, src *float32, n int, lo, hi float32) {
	panic("autograd: AVX2 unavailable")
}
func clampBwdAVX(dst, src, grad *float32, n int, lo, hi float32) {
	panic("autograd: AVX2 unavailable")
}
func leakyReluFwdAVX(dst, src *float32, n int, slope float32) {
	panic("autograd: AVX2 unavailable")
}
func leakyReluBwdAVX(dst, src, grad *float32, n int, slope float32) {
	panic("autograd: AVX2 unavailable")
}
func eluFwdAVX(dst, src *float32, n int, alpha float32) {
	panic("autograd: AVX2 unavailable")
}
func eluBwdAVX(dst, src, y, grad *float32, n int, alpha float32) {
	panic("autograd: AVX2 unavailable")
}
func dropoutFwdAVX(dst, src *float32, n int, startIdx, seed, cutoff uint32, invKeep float32) {
	panic("autograd: AVX2 unavailable")
}
func dropoutBwdAVX(dst, grad *float32, n int, startIdx, seed, cutoff uint32, invKeep float32) {
	panic("autograd: AVX2 unavailable")
}
func transpose8x8AVX(dst, src *float32, dstStride, srcStride int) {
	panic("autograd: AVX2 unavailable")
}
func transpose8x8AddAVX(dst, src *float32, dstStride, srcStride int) {
	panic("autograd: AVX2 unavailable")
}
func dotInt8F32AVX(x *float32, q *int8, n int) float32 {
	panic("autograd: AVX2 unavailable")
}
func dotInt8F32x4AVX(x0, x1, x2, x3 *float32, q *int8, n int, out *float32) {
	panic("autograd: AVX2 unavailable")
}
func dotInt8F32o4AVX(x *float32, q0, q1, q2, q3 *int8, n int, out *float32) {
	panic("autograd: AVX2 unavailable")
}
func dotInt4F32AVX(x *float32, packed *uint8, n int) float32 {
	panic("autograd: AVX2 unavailable")
}
func dotInt4F32o4AVX(x *float32, p0, p1, p2, p3 *uint8, n int, out *float32) {
	panic("autograd: AVX2 unavailable")
}
func dotInt4F32x4AVX(x0, x1, x2, x3 *float32, packed *uint8, n int, out *float32) {
	panic("autograd: AVX2 unavailable")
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
	panic("autograd: AVX2 unavailable")
}
func dotInt4GroupsF32x4AVX(x0, x1, x2, x3 *float32, packed *uint8, scales *float32, groupBlocks, numGroups int, out *float32) {
	panic("autograd: AVX2 unavailable")
}
