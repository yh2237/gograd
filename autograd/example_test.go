package autograd_test

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"

	"github.com/yh2237/gograd/autograd"
	"github.com/yh2237/gograd/tensor"
)

func closeParameters(params []autograd.Parameter) {
	for _, p := range params {
		if p.Value != nil {
			p.Value.Close()
		}
	}
}

func ExampleNew() {
	x, err := autograd.New([]float32{2, 3}, []int{2}, tensor.CPU, true)
	if err != nil {
		panic(err)
	}
	defer x.Close()

	y := autograd.SumAll(autograd.Mul(x, x))
	defer y.ReleaseGraph()
	if err := y.Backward(); err != nil {
		panic(err)
	}
	grad, err := x.GradToHost()
	if err != nil {
		panic(err)
	}
	fmt.Printf("y=%.1f grad=[%.1f %.1f]\n", y.Data[0], grad[0], grad[1])
	// Output:
	// y=13.0 grad=[4.0 6.0]
}

func ExampleSequential() {
	rng := rand.New(rand.NewSource(7))
	fc1, err := autograd.NewLinearLayer(2, 4, tensor.CPU, rng)
	if err != nil {
		panic(err)
	}
	fc2, err := autograd.NewLinearLayer(4, 1, tensor.CPU, rng)
	if err != nil {
		panic(err)
	}
	defer closeParameters(fc1.Module.Parameters)
	defer closeParameters(fc2.Module.Parameters)

	dropout := autograd.NewDropoutLayer(0.25, 42)
	model := autograd.Sequential{
		fc1,
		autograd.ReLULayer{},
		dropout.AsTensorLayer(),
		fc2,
	}
	model.Train(true)

	params := []autograd.Parameter{
		{Name: "fc1.weight", Value: fc1.Weight},
		{Name: "fc1.bias", Value: fc1.Bias},
		{Name: "fc2.weight", Value: fc2.Weight},
		{Name: "fc2.bias", Value: fc2.Bias},
	}
	optimizer := autograd.NewAdamW(params, 0.05, 0)

	x, err := autograd.New([]float32{1, 0, -1, 2}, []int{2, 2}, tensor.CPU, false)
	if err != nil {
		panic(err)
	}
	defer x.Close()
	target, err := autograd.New([]float32{1, -1}, []int{2, 1}, tensor.CPU, false)
	if err != nil {
		panic(err)
	}
	defer target.Close()

	model.Train(false)
	before := model.Forward(x)
	defer before.ReleaseGraph()
	beforeLoss := autograd.MSELoss(before, target, autograd.LossOptions{})
	defer beforeLoss.ReleaseGraph()

	model.Train(true)
	pred := model.Forward(x)
	defer pred.ReleaseGraph()
	loss := autograd.MSELoss(pred, target, autograd.LossOptions{})
	defer loss.ReleaseGraph()
	optimizer.ZeroGrad()
	if err := loss.Backward(); err != nil {
		panic(err)
	}
	optimizer.Step()

	model.Train(false)
	after := model.Forward(x)
	defer after.ReleaseGraph()
	afterLoss := autograd.MSELoss(after, target, autograd.LossOptions{})
	defer afterLoss.ReleaseGraph()
	fmt.Printf("before=%.3f after=%.3f grad_shape=%v\n", beforeLoss.Data[0], afterLoss.Data[0], fc2.Weight.Shape)
	// Output:
	// before=2.026 after=1.695 grad_shape=[1 4]
}

func ExampleTransformerEncoderLayer() {
	ctx := autograd.NewExecutionContext()
	layer, err := autograd.NewTransformerEncoderLayer(4, 2, 8, tensor.CPU)
	if err != nil {
		panic(err)
	}
	defer closeParameters(layer.NamedParameters())
	layer.Dropout = 0
	if err := ctx.BindModule(&layer.Module); err != nil {
		panic(err)
	}

	data := make([]float32, 8)
	for i := range data {
		data[i] = float32(i+1) * 0.125
	}
	x, err := ctx.New(data, []int{1, 2, 4}, tensor.CPU, true)
	if err != nil {
		panic(err)
	}
	defer x.Close()

	out := layer.Forward(x, nil, 0)
	defer out.ReleaseGraph()
	loss := autograd.MeanAll(out)
	defer loss.ReleaseGraph()
	if err := loss.Backward(); err != nil {
		panic(err)
	}
	grad, err := x.GradToHost()
	if err != nil {
		panic(err)
	}
	var norm float64
	for _, g := range grad {
		norm += float64(g) * float64(g)
	}
	fmt.Printf("shape=%v loss=%.2f grad_norm=%.2f\n", out.Shape, loss.Data[0], math.Sqrt(norm))
	// Output:
	// shape=[1 2 4] loss=0.67 grad_norm=0.89
}

func ExampleModule_SaveSafeTensors() {
	dir, err := os.MkdirTemp("", "gograd-example-safetensors-*")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "model.safetensors")

	srcWeight, err := autograd.New([]float32{1, 2, 3, 4}, []int{2, 2}, tensor.CPU, true)
	if err != nil {
		panic(err)
	}
	defer srcWeight.Close()
	src := &autograd.Module{Parameters: []autograd.Parameter{{Name: "weight", Value: srcWeight}}}
	if err := src.SaveSafeTensors(path); err != nil {
		panic(err)
	}

	dstWeight, err := autograd.Zeros([]int{2, 2}, tensor.CPU, true)
	if err != nil {
		panic(err)
	}
	defer dstWeight.Close()
	dstBias, err := autograd.Zeros([]int{2}, tensor.CPU, true)
	if err != nil {
		panic(err)
	}
	defer dstBias.Close()
	dst := &autograd.Module{Parameters: []autograd.Parameter{
		{Name: "weight", Value: dstWeight},
		{Name: "bias", Value: dstBias},
	}}
	res, err := dst.LoadSafeTensorsWithOptions(path, autograd.LoadSafeTensorsOptions{Strict: false})
	if err != nil {
		panic(err)
	}
	fmt.Printf("weight=%v bias=%v missing=%v\n", dstWeight.Data, dstBias.Data, res.MissingKeys)
	// Output:
	// weight=[1 2 3 4] bias=[0 0] missing=[bias]
}

func ExampleQuantizeRowInt8() {
	rng := rand.New(rand.NewSource(3))
	lin, err := autograd.NewLinearLayer(4, 3, tensor.CPU, rng)
	if err != nil {
		panic(err)
	}
	defer closeParameters(lin.Module.Parameters)

	qlin, err := autograd.QuantizeRowInt8(lin.Weight, lin.Bias)
	if err != nil {
		panic(err)
	}
	x, err := autograd.New([]float32{1, 0.5, -1, 2, -2, 0, 1, 1}, []int{2, 4}, tensor.CPU, false)
	if err != nil {
		panic(err)
	}
	defer x.Close()

	y := qlin.Forward(x)
	defer y.ReleaseGraph()
	fmt.Printf("shape=%v out=%.2f %.2f %.2f %.2f %.2f %.2f\n",
		y.Shape, y.Data[0], y.Data[1], y.Data[2], y.Data[3], y.Data[4], y.Data[5])
	// Output:
	// shape=[2 3] out=0.71 0.19 1.01 0.59 -1.00 0.96
}

func ExampleIntTensor() {
	ids, err := autograd.NewInt64([]int64{1, 3, 5, 7}, []int{2, 2})
	if err != nil {
		panic(err)
	}
	labels, err := ids.ToFloat32(tensor.CPU)
	if err != nil {
		panic(err)
	}
	defer labels.Close()
	scores, err := autograd.New([]float32{0.5, 4, 5, 8}, []int{2, 2}, tensor.CPU, false)
	if err != nil {
		panic(err)
	}
	defer scores.Close()

	mask := autograd.Gt(scores, labels)
	selected := autograd.WhereTensor(mask, scores, labels)
	defer selected.ReleaseGraph()
	fmt.Printf("ids=%v mask=%v selected=%v\n", ids.Data, mask.Data, selected.Data)
	// Output:
	// ids=[1 3 5 7] mask=[false true false true] selected=[1 4 5 8]
}
