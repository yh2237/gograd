package autograd

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func BenchmarkAutoregressiveDecodeCPU(b *testing.B) {
	for _, batch := range []int{1, 4, 8} {
		b.Run(fmt.Sprintf("batch%d", batch), func(b *testing.B) {
			layer, err := NewTransformerDecoderLayer(128, 4, 2, 256, tensor.CPU)
			if err != nil {
				b.Fatal(err)
			}
			defer closeParameters(layer.NamedParameters())

			rng := rand.New(rand.NewSource(42))
			xData := make([]float32, batch*1*128)
			for i := range xData {
				xData[i] = float32(rng.NormFloat64()) * 0.1
			}
			x, err := New(xData, []int{batch, 1, 128}, tensor.CPU, false)
			if err != nil {
				b.Fatal(err)
			}
			defer x.Close()

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				var cache KVCache
				NoGrad(func() {
					for step := 0; step < 16; step++ {
						y := layer.Forward(x, nil, &cache)
						y.ReleaseGraph()
					}
				})
				cache.Close()
			}
		})
	}
}
