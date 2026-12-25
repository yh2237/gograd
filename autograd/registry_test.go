package autograd

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// Keep this list explicit: adding a differentiable public Tensor operation
// must update the registry and pass the source-level dispatch check below.
var registeredPublicOps = map[string]string{
	"Add": "add", "Sub": "sub", "Mul": "mul", "Div": "div", "Scalar": "scalar",
	"AddScalar": "add_scalar", "SubScalar": "sub_scalar", "MulScalar": "mul_scalar", "DivScalar": "div_scalar",
	"Exp": "exp", "Log": "log", "Abs": "abs", "Tanh": "tanh", "Sin": "sin", "Cos": "cos", "Softplus": "softplus", "Erf": "erf", "Log1p": "log1p", "Expm1": "expm1", "ReLU": "relu", "GELU": "gelu",
	"Max": "max", "Min": "min",
	"Sqrt": "sqrt", "Sigmoid": "sigmoid", "Clamp": "clamp", "PowScalar": "pow_scalar",
	"Reshape": "reshape", "Unsqueeze": "reshape", "Squeeze": "reshape", "SqueezeAxis": "reshape", "Flatten": "reshape", "Permute": "permute", "Transpose": "transpose", "Slice": "slice", "Expand": "expand", "Contiguous": "contiguous",
	"Sum": "sum", "SumAll": "sum", "Mean": "mean", "MeanAll": "mean", "Concat": "concat", "MatMul": "matmul",
	"Embedding": "embedding", "EmbeddingWithPadding": "embedding_padding", "EmbeddingFromIndexBuffer": "embedding_index_buffer",
	"Conv1d": "conv1d", "Conv1dGEMM": "conv1d_gemm",
	"Conv1dGEMMStride": "conv1d_gemm_stride",
	"Conv2d":           "conv2d",
	"MaxPool2d":        "max_pool2d", "AvgPool2d": "avg_pool2d", "AdaptiveAvgPool2d": "adaptive_avg_pool2d",
	"GroupNorm": "group_norm", "LayerNorm": "layer_norm", "Softmax": "softmax", "LogSoftmax": "log_softmax",
	"BatchNorm":   "batch_norm",
	"RMSNormLast": "rms_norm_last",
	"RotaryHalf":  "rotary_half", "RotaryHalfWithOffset": "rotary_half_offset", "GeGLU": "geglu", "SwiGLUProjection": "swiglu_projection",
	"Dropout": "dropout", "ScaledDotProductAttention": "attention", "ScaledDotProductAttentionCausal": "attention_causal", "CrossEntropy": "cross_entropy",
	"BiasGELU": "bias_gelu", "BiasResidual": "bias_residual",
	"MSELoss": "mse_loss", "L1Loss": "l1_loss", "SmoothL1Loss": "smooth_l1_loss", "BCEWithLogitsLoss": "bce_logits_loss",
	"CustomOp": "custom_op", "Neg": "neg", "SiLU": "silu", "LeakyReLU": "leaky_relu", "ELU": "elu",
	"Var": "var", "Std": "std", "Where": "where", "MaskedFill": "masked_fill",
	"Checkpoint": "checkpoint", "IndexSelect": "index_select", "Gather": "gather", "ScatterAdd": "scatter_add",
	"CrossEntropyWithLabelSmoothing": "cross_entropy_label_smoothing",
	"ConvTranspose1d":                "conv_transpose1d", "Interpolate1d": "interpolate1d", "Interpolate2d": "interpolate2d",
	"KLDivLoss": "kl_div_loss", "HuberLoss": "huber_loss", "NLLLoss": "nll_loss", "CosineSimilarity": "cosine_similarity",
	"NLLLossWithOptions": "nll_loss_with_options", "KLDivLossWithOptions": "kl_div_loss_with_options",
	"Pad1dWithMode": "pad1d_with_mode", "Pad2dWithMode": "pad2d_with_mode",
	"Mish": "mish", "Hardswish": "hardswish", "Hardsigmoid": "hardsigmoid", "Repeat": "repeat", "Flip": "flip",
	"Norm": "norm", "Pad1d": "pad1d", "Pad2d": "pad2d", "CumSum": "cumsum", "InstanceNorm": "instance_norm",
	"ConvTranspose2d": "conv_transpose2d", "MaxPool1d": "max_pool1d", "AvgPool1d": "avg_pool1d", "AdaptiveAvgPool1d": "adaptive_avg_pool1d", "AdaptiveMaxPool2d": "adaptive_max_pool2d", "PixelShuffle": "pixel_shuffle",
	"EmbeddingTensor": "embedding", "GatherTensor": "gather", "IndexSelectTensor": "index_select", "WhereTensor": "where", "MaskedFillTensor": "masked_fill", "CrossEntropyTensor": "cross_entropy",
	"CrossEntropyWithOptions": "cross_entropy_options",
	"Triu":                    "triu", "Tril": "tril", "Scatter": "scatter", "ScatterAddIndex": "scatter_add",
	"Linear": "linear", "RMSNorm": "rms_norm", "Conv1dWithOptions": "conv1d_with_options", "GroupNormWithOptions": "group_norm_with_options",
	"SumKeepDim": "sum_keep_dim", "MeanKeepDim": "mean_keep_dim", "LogSumExp": "log_sum_exp", "Prod": "prod",
	"MaxAxis": "max_axis", "MinAxis": "min_axis", "Roll": "roll", "Diag": "diag", "Outer": "outer", "Unbind": "unbind", "BroadcastTo": "broadcast_to",
}

func TestDifferentiableOpsUseRegistry(t *testing.T) {
	for name, key := range registeredPublicOps {
		pair, ok := operationRegistry[key]
		if !ok || pair.CPU == "" || pair.CUDA == "" {
			t.Errorf("%s lacks CPU/CUDA registration", name)
		}
	}
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	for _, entry := range entries {
		if !strings.HasSuffix(entry.Name(), ".go") || strings.HasSuffix(entry.Name(), "_test.go") {
			continue
		}
		fset := token.NewFileSet()
		file, err := parser.ParseFile(fset, filepath.Join(".", entry.Name()), nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || !fn.Name.IsExported() || fn.Body == nil || fn.Type.Results == nil || len(fn.Type.Results.List) != 1 {
				continue
			}
			star, ok := fn.Type.Results.List[0].Type.(*ast.StarExpr)
			if !ok {
				continue
			}
			ident, ok := star.X.(*ast.Ident)
			if !ok || ident.Name != "Tensor" {
				continue
			}
			name := fn.Name.Name
			// Stack composes Unsqueeze and Concat, which dispatch themselves.
			if name == "Forward" || name == "ForwardSeed" || name == "Param" || name == "Must" || name == "Detach" || name == "Stack" {
				continue
			}
			key, ok := registeredPublicOps[name]
			if !ok {
				t.Errorf("public Tensor operation %s in %s lacks registry entry", name, entry.Name())
				continue
			}
			seen[name] = true
			found := false
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				call, ok := n.(*ast.CallExpr)
				if !ok || len(call.Args) == 0 {
					return true
				}
				id, ok := call.Fun.(*ast.Ident)
				if !ok || (id.Name != "dispatchBackend" && id.Name != "dispatchElementwise") {
					return true
				}
				lit, ok := call.Args[0].(*ast.BasicLit)
				if !ok || lit.Kind != token.STRING {
					return true
				}
				value, err := strconv.Unquote(lit.Value)
				if err == nil && value == key {
					found = true
				}
				return true
			})
			// Softmax/LogSoftmax and Sum/Mean enter a shared helper, but each
			// public entry must still declare its registry key.
			if !found {
				t.Errorf("%s bypasses registry dispatch for %s", name, key)
			}
		}
	}
	for name, key := range registeredPublicOps {
		if seen[name] {
			continue
		}
		// Multi-result and slice-returning public ops are registered too; the
		// source scan above only covers single-Tensor signatures.
		found := false
		for _, entry := range entries {
			if !strings.HasSuffix(entry.Name(), ".go") || strings.HasSuffix(entry.Name(), "_test.go") {
				continue
			}
			fset := token.NewFileSet()
			file, err := parser.ParseFile(fset, filepath.Join(".", entry.Name()), nil, 0)
			if err != nil {
				t.Fatal(err)
			}
			for _, decl := range file.Decls {
				fn, ok := decl.(*ast.FuncDecl)
				if !ok || fn.Name.Name != name || !fn.Name.IsExported() || fn.Body == nil {
					continue
				}
				dispatch := false
				ast.Inspect(fn.Body, func(n ast.Node) bool {
					call, ok := n.(*ast.CallExpr)
					if !ok || len(call.Args) == 0 {
						return true
					}
					id, ok := call.Fun.(*ast.Ident)
					if !ok || (id.Name != "dispatchBackend" && id.Name != "dispatchElementwise") {
						return true
					}
					lit, ok := call.Args[0].(*ast.BasicLit)
					if !ok || lit.Kind != token.STRING {
						return true
					}
					value, err := strconv.Unquote(lit.Value)
					if err == nil && value == key {
						dispatch = true
					}
					return true
				})
				if dispatch {
					found = true
				} else {
					t.Errorf("%s bypasses registry dispatch for %s", name, key)
				}
			}
		}
		if !found {
			t.Errorf("registered public op %s was not found", name)
		}
	}
}
