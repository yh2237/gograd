//go:build windows && amd64

package directml

import (
	"testing"

	"github.com/yh2237/gograd/gpu"
)

func TestDirectMLFlushReuse(t *testing.T) {
	t.Run("multi_chunk_flushes", func(t *testing.T) {
		b := testBackend(t)
		x := upload(t, b, []float32{1, 2, 3, 4, 5, 6, 7, 8})
		y := alloc(t, b, 8)
		z := alloc(t, b, 8)
		b.mu.Lock()
		nd := b.driver.(*nativeDriver)
		origHeap := nd.batchHeapSize
		nd.batchHeapSize = 12
		b.mu.Unlock()
		defer func() {
			b.mu.Lock()
			nd.batchHeapSize = origHeap
			b.mu.Unlock()
		}()

		runRound := func() uint64 {
			before := submissionSerial(b)
			for i := 0; i < 24; i++ {
				if err := b.Add(y, x, x, 8); err != nil {
					t.Fatal(err)
				}
				if err := b.MulScalar(z, y, 8, 1); err != nil {
					t.Fatal(err)
				}
			}
			if err := b.Synchronize(); err != nil {
				t.Fatal(err)
			}
			check(t, b, y, []float32{2, 4, 6, 8, 10, 12, 14, 16})
			check(t, b, z, []float32{2, 4, 6, 8, 10, 12, 14, 16})
			return submissionSerial(b) - before
		}
		runRound()
		warmMemory := b.MemoryStats()
		warmOps := b.OperatorStats()
		for round := 0; round < 3; round++ {
			if delta := runRound(); delta < 2 {
				t.Fatalf("round %d flushed in %d submissions, want multiple chunks", round, delta)
			}
			if got := b.MemoryStats(); got != warmMemory {
				t.Fatalf("round %d memory changed: %+v -> %+v", round, warmMemory, got)
			}
			if got := b.OperatorStats(); got != warmOps {
				t.Fatalf("round %d operator cache changed: %+v -> %+v", round, warmOps, got)
			}
		}
		x.Close()
		y.Close()
		z.Close()
		b.ReleaseOperators()
		if stats := b.MemoryStats(); stats.LiveBuffers != 0 || stats.LiveBytes != 0 {
			t.Fatalf("live buffers after close: %+v", stats)
		}
		if stats := b.OperatorStats(); stats != (OperatorStats{}) {
			t.Fatalf("operators leaked: %+v", stats)
		}
		b.ReleasePool()
		if stats := b.MemoryStats(); stats.CachedBuffers != 0 || stats.CachedBytes != 0 || stats.ReservedBytes != 0 {
			t.Fatalf("pool leaked: %+v", stats)
		}
	})

	t.Run("diverse_shapes_beyond_64", func(t *testing.T) {
		b := testBackend(t)
		const shapes = 80
		xs := make([]*gpu.Buffer, shapes)
		ys := make([]*gpu.Buffer, shapes)
		for i := 0; i < shapes; i++ {
			n := 4 + i
			values := make([]float32, n)
			for j := range values {
				values[j] = float32(j%11 - 5)
			}
			xs[i] = upload(t, b, values)
			ys[i] = alloc(t, b, n)
		}
		runPass := func() error {
			for i := 0; i < shapes; i++ {
				n := 4 + i
				if err := b.Add(ys[i], xs[i], xs[i], n); err != nil {
					return err
				}
			}
			return b.Synchronize()
		}
		if err := runPass(); err != nil {
			t.Fatal(err)
		}
		stats := b.OperatorStats()
		if stats.CachedOperators <= maxCachedOperators || stats.CachedOperators > operatorCacheLimit {
			t.Fatalf("diverse cache size=%d, want %d > %d and <= %d", stats.CachedOperators, stats.CachedOperators, maxCachedOperators, operatorCacheLimit)
		}
		if stats.PersistentBytes+stats.TemporaryBytes > operatorCacheBytes {
			t.Fatalf("operator cache exceeds memory cap: %+v", stats)
		}
		for i := 0; i < shapes; i++ {
			n := 4 + i
			got, err := b.Download(ys[i], n)
			if err != nil {
				t.Fatal(err)
			}
			for j := 0; j < n; j++ {
				want := float32(j%11-5) * 2
				if got[j] != want {
					t.Fatalf("shape %d offset %d: got %g want %g", n, j, got[j], want)
				}
			}
		}
		before := submissionSerial(b)
		if err := runPass(); err != nil {
			t.Fatal(err)
		}
		if delta := submissionSerial(b) - before; delta != 1 {
			t.Fatalf("warm pass submitted %d times, want 1 (operator cache thrashed)", delta)
		}
		if got := b.OperatorStats(); got != stats {
			t.Fatalf("warm pass changed operator cache: %+v -> %+v", stats, got)
		}
		for i := range xs {
			xs[i].Close()
			ys[i].Close()
		}
		b.ReleaseOperators()
		if got := b.OperatorStats(); got != (OperatorStats{}) {
			t.Fatalf("operators leaked: %+v", got)
		}
		if mem := b.MemoryStats(); mem.LiveBuffers != 0 || mem.LiveBytes != 0 {
			t.Fatalf("live buffers after close: %+v", mem)
		}
		b.ReleasePool()
		if mem := b.MemoryStats(); mem.CachedBuffers != 0 || mem.CachedBytes != 0 || mem.ReservedBytes != 0 {
			t.Fatalf("pool leaked: %+v", mem)
		}
	})
}
