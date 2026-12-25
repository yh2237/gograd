//go:build (windows || (linux && !android)) && amd64

package vulkan

import (
	"testing"

	"github.com/yh2237/gograd/gpu"
)

func hazardAlloc(t *testing.T, b *Backend, n int) *gpu.Buffer {
	t.Helper()
	x, err := b.Alloc(n)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(x.Close)
	return x
}

func hazardUpload(t *testing.T, b *Backend, values []float32) *gpu.Buffer {
	t.Helper()
	x, err := b.Upload(values)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(x.Close)
	return x
}

func hazardHandle(t *testing.T, b *Backend, x *gpu.Buffer) uint64 {
	t.Helper()
	memory, err := b.native(x, x.Len())
	if err != nil {
		t.Fatal(err)
	}
	return memory.buffer
}

func computeBarriers(r *nativeRecorder) []nativeBarrier {
	var matched []nativeBarrier
	for _, barrier := range r.barriers {
		if barrier.SrcAccess == accessShaderWrite && barrier.srcStage == stageCompute && barrier.dstStage == stageCompute {
			matched = append(matched, barrier)
		}
	}
	return matched
}

func TestNativeHazardBarriers(t *testing.T) {
	tests := []struct {
		name  string
		sizes [6]int
		run   func(t *testing.T, b *Backend, bufs []*gpu.Buffer)
		want  []int
	}{
		{
			name: "independent_chains",
			run: func(t *testing.T, b *Backend, bufs []*gpu.Buffer) {
				if err := b.Add(bufs[4], bufs[0], bufs[1], 16); err != nil {
					t.Fatal(err)
				}
				if err := b.MulScalar(bufs[5], bufs[2], 16, 2); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "raw",
			run: func(t *testing.T, b *Backend, bufs []*gpu.Buffer) {
				if err := b.Add(bufs[4], bufs[0], bufs[1], 16); err != nil {
					t.Fatal(err)
				}
				if err := b.MulScalar(bufs[5], bufs[4], 16, 2); err != nil {
					t.Fatal(err)
				}
			},
			want: []int{4},
		},
		{
			name: "waw",
			run: func(t *testing.T, b *Backend, bufs []*gpu.Buffer) {
				if err := b.MulScalar(bufs[4], bufs[0], 16, 2); err != nil {
					t.Fatal(err)
				}
				if err := b.Add(bufs[4], bufs[1], bufs[2], 16); err != nil {
					t.Fatal(err)
				}
			},
			want: []int{4},
		},
		{
			name: "war",
			run: func(t *testing.T, b *Backend, bufs []*gpu.Buffer) {
				if err := b.Add(bufs[4], bufs[0], bufs[1], 16); err != nil {
					t.Fatal(err)
				}
				if err := b.MulScalar(bufs[0], bufs[3], 16, 2); err != nil {
					t.Fatal(err)
				}
			},
			want: []int{0},
		},
		{
			name:  "aliased_views_raw",
			sizes: [6]int{4, 16, 16, 16, 16, 4},
			run: func(t *testing.T, b *Backend, bufs []*gpu.Buffer) {
				dst := gpu.View{Buffer: bufs[4], Shape: []int{4}, Strides: []int{1}, Offset: 4}
				src := gpu.View{Buffer: bufs[4], Shape: []int{4}, Strides: []int{1}, Offset: 8}
				if err := b.Scatter(dst, bufs[0]); err != nil {
					t.Fatal(err)
				}
				if err := b.Gather(bufs[5], src); err != nil {
					t.Fatal(err)
				}
			},
			want: []int{4},
		},
		{
			name:  "aliased_views_war",
			sizes: [6]int{4, 16, 16, 16, 16, 4},
			run: func(t *testing.T, b *Backend, bufs []*gpu.Buffer) {
				src := gpu.View{Buffer: bufs[4], Shape: []int{4}, Strides: []int{1}, Offset: 4}
				dst := gpu.View{Buffer: bufs[4], Shape: []int{4}, Strides: []int{1}, Offset: 8}
				if err := b.Gather(bufs[5], src); err != nil {
					t.Fatal(err)
				}
				if err := b.Scatter(dst, bufs[0]); err != nil {
					t.Fatal(err)
				}
			},
			want: []int{4},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			d, r := newNativeRecorder()
			b := recorderBackend(d)
			t.Cleanup(func() {
				if err := b.Close(); err != nil {
					t.Error(err)
				}
			})
			bufs := make([]*gpu.Buffer, 6)
			for i := range bufs {
				n := tc.sizes[i]
				if n == 0 {
					n = 16
				}
				bufs[i] = hazardAlloc(t, b, n)
			}
			r.barriers = nil
			tc.run(t, b, bufs)
			if err := b.Synchronize(); err != nil {
				t.Fatal(err)
			}
			got := computeBarriers(r)
			if len(got) != len(tc.want) {
				t.Fatalf("compute barriers=%d, want %d: %+v", len(got), len(tc.want), got)
			}
			for i, barrier := range got {
				if barrier.SrcAccess != accessShaderWrite || barrier.DstAccess&accessShaderRead == 0 || barrier.DstAccess&accessShaderWrite == 0 {
					t.Fatalf("unexpected access masks: %+v", barrier)
				}
				wantHandle := hazardHandle(t, b, bufs[tc.want[i]])
				if barrier.Buffer != wantHandle {
					t.Fatalf("barrier %d buffer=%d, want %d", i, barrier.Buffer, wantHandle)
				}
			}
		})
	}
}

func TestVulkanHazardCorrectness(t *testing.T) {
	b := testBackend(t)
	a, c, d := make([]float32, 16), make([]float32, 16), make([]float32, 16)
	for i := range a {
		a[i] = float32(i%7 - 3)
		c[i] = float32(i%5 + 1)
		d[i] = float32(i%3 - 1)
	}
	x, y, z := hazardUpload(t, b, a), hazardUpload(t, b, c), hazardUpload(t, b, d)
	mid, out := hazardAlloc(t, b, 16), hazardAlloc(t, b, 16)

	// RAW: mid is written then read in the same command batch.
	if err := b.Add(mid, x, y, 16); err != nil {
		t.Fatal(err)
	}
	if err := b.MulScalar(out, mid, 16, 2); err != nil {
		t.Fatal(err)
	}
	want := make([]float32, 16)
	for i := range want {
		want[i] = (a[i] + c[i]) * 2
	}
	checkValues(t, b, out, want)

	// WAW: two writes to out in one batch.
	if err := b.MulScalar(out, x, 16, 3); err != nil {
		t.Fatal(err)
	}
	if err := b.Add(out, y, z, 16); err != nil {
		t.Fatal(err)
	}
	for i := range want {
		want[i] = c[i] + d[i]
	}
	checkValues(t, b, out, want)

	// WAR: read x, then overwrite x before the batch flushes.
	if err := b.Add(out, x, y, 16); err != nil {
		t.Fatal(err)
	}
	if err := b.MulScalar(x, y, 16, -1); err != nil {
		t.Fatal(err)
	}
	if err := b.Synchronize(); err != nil {
		t.Fatal(err)
	}
	for i := range want {
		want[i] = a[i] + c[i]
	}
	checkValues(t, b, out, want)
	negated := make([]float32, 16)
	for i := range negated {
		negated[i] = -c[i]
	}
	checkValues(t, b, x, negated)

	// Aliased views: operations target different offsets of the same VkBuffer.
	backing := hazardUpload(t, b, make([]float32, 16))
	src := hazardUpload(t, b, []float32{5, 6, 7, 8})
	out4 := hazardAlloc(t, b, 4)
	dstView := gpu.View{Buffer: backing, Shape: []int{4}, Strides: []int{1}, Offset: 4}
	srcView := gpu.View{Buffer: backing, Shape: []int{4}, Strides: []int{1}, Offset: 8}
	if err := b.Scatter(dstView, src); err != nil {
		t.Fatal(err)
	}
	if err := b.Gather(out4, srcView); err != nil {
		t.Fatal(err)
	}
	checkValues(t, b, out4, make([]float32, 4))
	if err := b.Scatter(srcView, src); err != nil {
		t.Fatal(err)
	}
	if err := b.Gather(out4, srcView); err != nil {
		t.Fatal(err)
	}
	checkValues(t, b, out4, []float32{5, 6, 7, 8})
}
