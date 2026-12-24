package autograd

import (
	"fmt"
	"math"
	"math/rand"
)

func initRNG(rng *rand.Rand) *rand.Rand {
	if rng == nil {
		return rand.New(rand.NewSource(1))
	}
	return rng
}

func finiteInitFloat(v float32) bool {
	return !math.IsNaN(float64(v)) && !math.IsInf(float64(v), 0)
}

func InitConstant(t *Tensor, val float32) error {
	if t == nil {
		return fmt.Errorf("autograd: nil init tensor")
	}
	data := make([]float32, t.Numel())
	for i := range data {
		data[i] = val
	}
	return t.CopyFrom(data)
}

func InitZeros(t *Tensor) error {
	return InitConstant(t, 0)
}

func InitOnes(t *Tensor) error {
	return InitConstant(t, 1)
}

func fillUniform(t *Tensor, low, high float64, rng *rand.Rand) error {
	if t == nil {
		return fmt.Errorf("autograd: nil init tensor")
	}
	rng = initRNG(rng)
	data := make([]float32, t.Numel())
	span := high - low
	for i := range data {
		data[i] = float32(low + rng.Float64()*span)
	}
	return t.CopyFrom(data)
}

func InitUniform(t *Tensor, low, high float32, rng *rand.Rand) error {
	if !finiteInitFloat(low) || !finiteInitFloat(high) || low > high {
		return fmt.Errorf("autograd: invalid uniform init bounds")
	}
	return fillUniform(t, float64(low), float64(high), rng)
}

func fillNormal(t *Tensor, mean, std float64, rng *rand.Rand) error {
	if t == nil {
		return fmt.Errorf("autograd: nil init tensor")
	}
	data := make([]float32, t.Numel())
	if std == 0 {
		for i := range data {
			data[i] = float32(mean)
		}
		return t.CopyFrom(data)
	}
	rng = initRNG(rng)
	for i := range data {
		data[i] = float32(mean + std*rng.NormFloat64())
	}
	return t.CopyFrom(data)
}

func InitNormal(t *Tensor, mean, std float32, rng *rand.Rand) error {
	if !finiteInitFloat(mean) || !finiteInitFloat(std) || std < 0 {
		return fmt.Errorf("autograd: invalid normal init parameters")
	}
	return fillNormal(t, float64(mean), float64(std), rng)
}

func initFanInOut(t *Tensor) (int, int, error) {
	if t == nil {
		return 0, 0, fmt.Errorf("autograd: nil init tensor")
	}
	if len(t.Shape) < 2 {
		return 0, 0, fmt.Errorf("autograd: fan in/out needs rank >= 2")
	}
	rf := 1
	for _, d := range t.Shape[2:] {
		if d < 1 {
			return 0, 0, fmt.Errorf("autograd: invalid init shape")
		}
		rf *= d
	}
	fanIn := t.Shape[1] * rf
	fanOut := t.Shape[0] * rf
	if fanIn < 1 || fanOut < 1 {
		return 0, 0, fmt.Errorf("autograd: invalid init fan size")
	}
	return fanIn, fanOut, nil
}

func normalizeInitGain(gain float32) (float64, error) {
	if !finiteInitFloat(gain) || gain < 0 {
		return 0, fmt.Errorf("autograd: invalid init gain")
	}
	if gain == 0 {
		return 1, nil
	}
	return float64(gain), nil
}

func InitXavierUniform(t *Tensor, gain float32, rng *rand.Rand) error {
	g, err := normalizeInitGain(gain)
	if err != nil {
		return err
	}
	fanIn, fanOut, err := initFanInOut(t)
	if err != nil {
		return err
	}
	bound := g * math.Sqrt(3) * math.Sqrt(2/float64(fanIn+fanOut))
	return fillUniform(t, -bound, bound, rng)
}

func InitXavierNormal(t *Tensor, gain float32, rng *rand.Rand) error {
	g, err := normalizeInitGain(gain)
	if err != nil {
		return err
	}
	fanIn, fanOut, err := initFanInOut(t)
	if err != nil {
		return err
	}
	std := g * math.Sqrt(2/float64(fanIn+fanOut))
	return fillNormal(t, 0, std, rng)
}

func kaimingStd(t *Tensor, a float32, fanOut bool) (float64, error) {
	if !finiteInitFloat(a) {
		return 0, fmt.Errorf("autograd: invalid init negative slope")
	}
	fanIn, fanOutN, err := initFanInOut(t)
	if err != nil {
		return 0, err
	}
	fan := fanIn
	if fanOut {
		fan = fanOutN
	}
	gain := math.Sqrt(2 / (1 + float64(a)*float64(a)))
	return gain / math.Sqrt(float64(fan)), nil
}

func InitKaimingUniform(t *Tensor, a float32, fanOut bool, rng *rand.Rand) error {
	std, err := kaimingStd(t, a, fanOut)
	if err != nil {
		return err
	}
	bound := math.Sqrt(3) * std
	return fillUniform(t, -bound, bound, rng)
}

func InitKaimingNormal(t *Tensor, a float32, fanOut bool, rng *rand.Rand) error {
	std, err := kaimingStd(t, a, fanOut)
	if err != nil {
		return err
	}
	return fillNormal(t, 0, std, rng)
}
