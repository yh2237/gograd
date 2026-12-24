//go:build amd64

package autograd

func hasAVX2FMA() bool
func expSubMaxAVX(dst, src *float32, n int, maxVal float32) float32
func geluFwdAVX(dst, src *float32, n int)
func geluBwdAVX(dst, src, grad *float32, n int)

func addAVX(dst, a, b *float32, n int)
func subAVX(dst, a, b *float32, n int)
func mulAVX(dst, a, b *float32, n int)
func divAVX(dst, a, b *float32, n int)
func addAccumAVX(dst, src *float32, n int)
func subAccumAVX(dst, src *float32, n int)
func mulAccumAVX(dst, a, b *float32, n int)
func axpyAVX(dst, src *float32, n int, alpha float32)
func scaleAVX(dst, src *float32, n int, alpha float32)
func addScalarAVX(dst, src *float32, n int, alpha float32)
func affineAVX(dst, src *float32, n int, scale, shift float32)

func expAVX(dst, src *float32, n int)
func reluFwdAVX(dst, src *float32, n int)
func reluBwdAVX(dst, src, grad *float32, n int)
func sigmoidFwdAVX(dst, src *float32, n int)
func sigmoidBwdAVX(dst, y, grad *float32, n int)
func siluFwdAVX(dst, src *float32, n int)
func siluBwdAVX(dst, src, grad *float32, n int)
func tanhFwdAVX(dst, src *float32, n int)
func tanhBwdAVX(dst, y, grad *float32, n int)
func sqrtFwdAVX(dst, src *float32, n int)
func sqrtBwdAVX(dst, y, grad *float32, n int)
func absFwdAVX(dst, src *float32, n int)
func absBwdAVX(dst, src, grad *float32, n int)

func dotAVX(a, b *float32, n int) float32
func sumAVX(a *float32, n int) float32
func sumSqDiffAVX(a *float32, n int, mean float32) float32
func logSoftmaxBwdAVX(dst, y, grad *float32, n int, dot float32)
func softmaxBwdAVX(dst, y, grad *float32, n int, dot float32)
func maxAVX(a *float32, n int) float32
func adamwStepAVX(p, grad, m, v *float32, n int, params *float32)
func layerNormFwdAVX(dst, x, w, b *float32, n int, mean, inv float32)
func layerNormBwdStatsAVX(x, grad, w, localW, localB *float32, n int, mean, inv float32, outStats *float32)
func layerNormBwdDxAVX(dx, x, grad, w *float32, n int, mean, inv, sg, sgn float32)
func rmsNormFwdAVX(dst, x, w *float32, n int, inv float32)
func rmsNormBwdStatsAVX(x, grad, w, localW *float32, n int, inv float32) float32
func rmsNormBwdDxAVX(dx, x, grad, w *float32, n int, inv, coeff float32)
func biasResidualFwdAVX(dst, x, b, r *float32, n int)
func addFillAVX(dst *float32, n int, fill float32)
func clampFwdAVX(dst, src *float32, n int, lo, hi float32)
func clampBwdAVX(dst, src, grad *float32, n int, lo, hi float32)
func leakyReluFwdAVX(dst, src *float32, n int, slope float32)
func leakyReluBwdAVX(dst, src, grad *float32, n int, slope float32)
func transpose8x8AVX(dst, src *float32, dstStride, srcStride int)
func transpose8x8AddAVX(dst, src *float32, dstStride, srcStride int)
func dotInt8F32AVX(x *float32, q *int8, n int) float32

var useCPUAVX2 = hasAVX2FMA()
