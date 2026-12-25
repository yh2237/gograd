package autograd

import (
	"fmt"

	"github.com/yh2237/gograd/gpu"
	"github.com/yh2237/gograd/tensor"
)

// KernelPair names the CPU implementation and the CUDA kernel or implementation
// used by one differentiable operation. Device selection is centralized here;
// shape checks and arguments remain with the public operation.
type KernelPair struct{ CPU, CUDA string }

var operationRegistry = map[string]KernelPair{
	"add": {"binary", "binary_f/b"}, "sub": {"binary", "binary_f/b"},
	"mul": {"binary", "binary_f/b"}, "div": {"binary", "binary_f/b"},
	"max": {"binary", "binary_f/b"}, "min": {"binary", "binary_f/b"},
	"scalar":     {"New", "New"},
	"add_scalar": {"cpuScalar", "scalar_f/b"}, "sub_scalar": {"cpuScalar", "scalar_f/b"},
	"mul_scalar": {"cpuScalar", "scalar_f/b"}, "div_scalar": {"cpuScalar", "scalar_f/b"},
	"exp": {"unary", "unary_f/b"}, "log": {"unary", "unary_f/b"},
	"abs": {"unary", "unary_f/b"}, "tanh": {"unary", "unary_f/b"}, "sin": {"unary", "unary_f/b"},
	"cos":      {"unary", "unary_f/b"},
	"softplus": {"unary", "unary_f/b"},
	"erf":      {"unary", "unary_f/b"},
	"log1p":    {"unary", "unary_f/b"},
	"expm1":    {"unary", "unary_f/b"},
	"relu":     {"unary", "unary_f/b"}, "gelu": {"unary", "unary_f/b"},
	"sqrt": {"unary", "unary_f/b"}, "sigmoid": {"unary", "unary_f/b"},
	"clamp": {"unary", "clamp_f/b"}, "pow_scalar": {"unary", "pow_scalar_f/b"},
	"reshape":    {"makeView", "view_gather/scatter"},
	"permute":    {"makeView", "view_gather/scatter"},
	"transpose":  {"makeView", "view_gather/scatter"},
	"slice":      {"makeView", "view_gather/scatter"},
	"expand":     {"makeView", "view_gather/scatter"},
	"contiguous": {"storageIndex", "view_gather/scatter"},
	"sum":        {"reduce", "reduce_nd_f/b"}, "mean": {"reduce", "reduce_nd_f/b"},
	"concat":                        {"concat", "concat_f/b"},
	"matmul":                        {"SGEMMOp", "cublasSgemmStridedBatched"},
	"embedding":                     {"scatter-add", "embedding_f/b"},
	"embedding_padding":             {"scatter-add", "embedding_f/b"},
	"embedding_index_buffer":        {"scatter-add", "embedding_f/b"},
	"conv1d":                        {"Conv1d reference", "im2col/col2im+cuBLAS"},
	"conv1d_gemm":                   {"SGEMMOp", "im2col/col2im+cuBLAS"},
	"conv1d_gemm_stride":            {"SGEMMOp", "im2col_stride/col2im_stride+cuBLAS"},
	"conv2d":                        {"tiled im2col+SGEMMOp", "tiled im2col/col2im+cuBLAS"},
	"max_pool2d":                    {"NCHW max windows", "pool2d_f/b"},
	"avg_pool2d":                    {"NCHW average windows", "pool2d_f/b"},
	"adaptive_avg_pool2d":           {"adaptive NCHW bins", "pool2d_f/b"},
	"group_norm":                    {"GroupNorm", "group_f/b"},
	"batch_norm":                    {"channel batch/running statistics", "bn_stats/f/grad_stats/dx"},
	"layer_norm":                    {"LayerNorm", "layernorm_f/b"},
	"rms_norm_last":                 {"cpuRMSNormLast", "rmsnorm_f/b"},
	"rotary_half":                   {"cpuRotaryHalf", "rope_half_f/b"},
	"rotary_half_offset":            {"cpuRotaryHalf", "rope_half_f/b"},
	"geglu":                         {"Slice+GELU+Mul", "view+unary+binary"},
	"swiglu_projection":             {"MatMul+Sigmoid+Mul", "cuBLAS+unary+binary"},
	"softmax":                       {"softmax", "softmax_f/b"},
	"log_softmax":                   {"softmax", "softmax_f/b"},
	"dropout":                       {"Dropout", "dropout_f/b"},
	"attention":                     {"MatMul+Softmax", "attn_qk/pv+softmax or flash_attention_tiled_f/b"},
	"attention_causal":              {"MatMul+causal softmax", "attn_softmax_causal_f/b or causal flash_attention_tiled_f/b"},
	"cross_entropy":                 {"CrossEntropy", "ce_f/b"},
	"bias_gelu":                     {"Add+GELU", "bias_gelu_f/b"},
	"bias_residual":                 {"Add", "bias_residual_f/b"},
	"mse_loss":                      {"Sub+Mul+Mean", "binary_f/b+reduce_nd_f/b"},
	"l1_loss":                       {"Sub+Abs+Mean", "binary_f/b+unary_f/b+reduce_nd_f/b"},
	"smooth_l1_loss":                {"smooth_l1", "smooth_l1_f/b"},
	"bce_logits_loss":               {"ReLU+Sub+Mul+Exp+Log+Add+Mean", "unary_f/b+binary_f/b+reduce_nd_f/b"},
	"custom_op":                     {"CustomOp", "CustomOp"},
	"neg":                           {"MulScalar(-1)", "scalar_f/b"},
	"silu":                          {"siluAVX", "unary_f/b"},
	"leaky_relu":                    {"LeakyReLU", "leaky_relu_f/b"},
	"elu":                           {"ELU", "elu_f/b"},
	"var":                           {"Mean+Sub+Mul+Sum+DivScalar", "reduce_nd+binary+scalar"},
	"std":                           {"Var+Sqrt", "reduce_nd+binary+unary"},
	"where":                         {"Where", "Mul+Add"},
	"masked_fill":                   {"MaskedFill", "Where"},
	"checkpoint":                    {"Checkpoint", "Checkpoint"},
	"index_select":                  {"IndexSelect", "index_select_f/b"},
	"gather":                        {"Gather", "gather_nd_f/b"},
	"scatter_add":                   {"ScatterAdd", "gather_nd_b/f_add"},
	"cross_entropy_label_smoothing": {"CrossEntropyWithLabelSmoothing", "ce_smooth_f/b"},
	"conv_transpose1d":              {"ConvTranspose1d", "conv_t1d_f/dx/dw/db"},
	"interpolate1d":                 {"Interpolate1d", "interp1d_f/b"},
	"interpolate2d":                 {"Interpolate2d", "interp2d_f/b"},
	"kl_div_loss":                   {"KLDivLoss", "clamp+log+sub+mul+sum"},
	"huber_loss":                    {"SmoothL1", "smooth_l1_f/b"},
	"nll_loss":                      {"Gather+Where+Sum+Mean", "gather+where+reduce"},
	"cosine_similarity":             {"CosineSimilarity", "mul+sum+sqrt+div"},
	"mish":                          {"Softplus+Tanh+Mul", "unary_f/b+binary_f/b"},
	"hardswish":                     {"AddScalar+Clamp+Mul+DivScalar", "scalar+clamp+binary"},
	"hardsigmoid":                   {"AddScalar+Clamp+DivScalar", "scalar+clamp"},
	"repeat":                        {"Concat", "concat"},
	"flip":                          {"IndexSelect", "index_select_f/b"},
	"norm":                          {"Abs+Pow+Sum+Sqrt", "unary+reduce"},
	"pad1d":                         {"Full+Concat", "concat"},
	"pad2d":                         {"Full+Concat", "concat"},
	"pad1d_with_mode":               {"Pad1d+IndexSelect", "concat+index_select_f/b"},
	"pad2d_with_mode":               {"Pad2d+IndexSelect", "concat+index_select_f/b"},
	"nll_loss_with_options":         {"Gather+Where+Sum+Mean", "gather+where+reduce"},
	"kl_div_loss_with_options":      {"Clamp/Exp+Log+Sub+Mul+Reduce", "unary_f/b+binary_f/b+reduce_nd_f/b"},
	"cumsum":                        {"CumSum", "cumsum_f/b"},
	"instance_norm":                 {"InstanceNorm", "reshape+reduce+binary"},
	"conv_transpose2d":              {"ConvTranspose2d", "ct2d_col2im/im2col+cuBLAS"},
	"max_pool1d":                    {"Unsqueeze+MaxPool2d+SqueezeAxis", "max_pool2d_f/b"},
	"avg_pool1d":                    {"Unsqueeze+AvgPool2d+SqueezeAxis", "avg_pool2d_f/b"},
	"adaptive_avg_pool1d":           {"Unsqueeze+AdaptiveAvgPool2d+SqueezeAxis", "adaptive_avg_pool2d_f/b"},
	"adaptive_max_pool2d":           {"AdaptiveMaxPool2d", "amp2d_f/b"},
	"pixel_shuffle":                 {"Reshape+Permute+Reshape", "permute"},
	"cross_entropy_options":         {"LogSoftmax+Gather+Where+Sum", "softmax+gather+reduce"},
	"triu":                          {"Triu", "Where"},
	"tril":                          {"Tril", "Where"},
	"scatter":                       {"Scatter", "scatter_mark/pick+bwd"},
	"linear":                        {"matMulTransB/matMulTransBBias", "MatMul+Add"},
	"rms_norm":                      {"RMSNormLast+composed", "rmsnorm_f/b+reduce/binary"},
	"conv1d_with_options":           {"Conv1dGEMMStride+Slice/Concat", "im2col/col2im+cuBLAS"},
	"group_norm_with_options":       {"GroupNorm/composed", "group_f/b+reduce/binary"},
	"sum_keep_dim":                  {"Sum+Reshape", "reduce_nd_f/b"},
	"mean_keep_dim":                 {"Mean+Reshape", "reduce_nd_f/b"},
	"log_sum_exp":                   {"MaxAxis+Exp+Sum+Log", "gather+reduce+binary"},
	"prod":                          {"prodCPU", "Slice+Mul"},
	"max_axis":                      {"ArgMax+Gather", "gather_nd_f/b"},
	"min_axis":                      {"ArgMin+Gather", "gather_nd_f/b"},
	"roll":                          {"Slice+Concat", "concat_f/b"},
	"diag":                          {"Slice+Concat", "view_gather/scatter"},
	"outer":                         {"Reshape+Mul", "binary_f/b"},
	"unbind":                        {"Slice+SqueezeAxis", "view_gather/scatter"},
	"broadcast_to":                  {"Expand", "view_gather/scatter"},
}

// dispatchBackend validates registration and selects the implementation.
// The bool is true for CUDA, false for CPU.
func dispatchBackend(name string, device tensor.Device) bool {
	k, ok := operationRegistry[name]
	if !ok || k.CPU == "" || k.CUDA == "" {
		panic("autograd: unregistered operation " + name)
	}
	switch device {
	case tensor.CPU:
		return false
	case tensor.CUDA:
		return true
	case tensor.Vulkan, tensor.DirectML:
		if inferenceMetadataOp(name) {
			return false
		}
		panic(fmt.Errorf("%w: %s on %s", gpu.ErrUnsupported, name, device))
	default:
		if _, ok := gpu.Lookup(string(device)); ok {
			if inferenceMetadataOp(name) {
				return false
			}
			panic(fmt.Errorf("%w: %s on %s", gpu.ErrUnsupported, name, device))
		}
		panic("autograd: unsupported device")
	}
}

func inferenceMetadataOp(name string) bool {
	switch name {
	case "reshape", "permute", "transpose", "slice", "expand", "contiguous", "scalar":
		return true
	}
	return false
}

// ElementwiseKernel names the CUDA opcode of one elementwise operation. The CPU
// rule lives in cpu_binary.go, keyed by the same opcode.
type ElementwiseKernel struct {
	CUDAOpcode int
}

var elementwiseRegistry = map[string]ElementwiseKernel{
	"add": {0},
	"sub": {1},
	"mul": {2},
	"div": {3},
	"max": {4},
	"min": {5},
}

func dispatchElementwise(name string, a, b *Tensor) *Tensor {
	spec, ok := elementwiseRegistry[name]
	if !ok {
		panic("autograd: unregistered operation " + name)
	}
	same(a, b)
	if inferenceDevice(a.Device) {
		return inferenceBinary(name, a, b)
	}
	a, b = a.Contiguous(), b.Contiguous()
	if dispatchBackend(name, a.Device) {
		return gpuBinary(a, b, spec.CUDAOpcode)
	}
	return cpuBinaryOp(a, b, spec.CUDAOpcode)
}
