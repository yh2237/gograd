package data

import (
	"context"
	"testing"
)

func TestDatasetSubsetAndEdgeCoverage(t *testing.T) {
	ds := SliceDataset[int]{10, 20, 30, 40}
	if _, err := ds.Get(nil, 0); err == nil {
		t.Fatal("expected nil context error")
	}
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := ds.Get(cancelled, 0); err == nil {
		t.Fatal("expected cancelled context error")
	}
	if _, err := ds.Get(context.Background(), -1); err == nil {
		t.Fatal("expected out-of-range error")
	}

	if _, err := NewSubset[int](nil, []int{0}); err == nil {
		t.Fatal("expected nil dataset error")
	}
	if _, err := NewSubset[int](ds, []int{99}); err == nil {
		t.Fatal("expected out-of-range subset index error")
	}
	sub, err := NewSubset[int](ds, []int{3, 1})
	if err != nil {
		t.Fatal(err)
	}
	gotIdx := sub.Indices()
	if len(gotIdx) != 2 || gotIdx[0] != 3 || gotIdx[1] != 1 {
		t.Fatalf("Indices = %v, want [3 1]", gotIdx)
	}
	gotIdx[0] = 0
	if sub.Indices()[0] != 3 {
		t.Fatal("Indices returned aliased slice")
	}
	if _, err := sub.Get(nil, 0); err == nil {
		t.Fatal("expected subset nil context error")
	}
	if _, err := sub.Get(cancelled, 0); err == nil {
		t.Fatal("expected subset cancelled error")
	}
	if _, err := sub.Get(context.Background(), 5); err == nil {
		t.Fatal("expected subset out-of-range error")
	}

	if _, _, err := RandomSplit(-1, 0, 1); err == nil {
		t.Fatal("expected invalid split size error")
	}
	if _, _, err := RandomSplit(5, 6, 1); err == nil {
		t.Fatal("expected validation > size error")
	}
}

func TestVerticalFlipAndCollateValidation(t *testing.T) {
	// 1 channel, 2x2 image: [1, 2; 3, 4] -> vertical flip [3, 4; 1, 2]
	img := []float32{1, 2, 3, 4}
	if err := RandomVerticalFlipFloat32(img, 1, 2, 2, 1, 0, 1.0); err != nil {
		t.Fatal(err)
	}
	want := []float32{3, 4, 1, 2}
	for i := range want {
		if img[i] != want[i] {
			t.Fatalf("vflip[%d] = %g want %g", i, img[i], want[i])
		}
	}
	if err := FlipsVerticallyFloat32(img, 1, 2, 2); err != nil {
		t.Fatal(err)
	}
	if err := FlipsVerticallyFloat32(img, 0, 2, 2); err == nil {
		t.Fatal("expected error for invalid channels")
	}
	if err := RandomVerticalFlipFloat32(img, 1, 2, 2, 1, 0, -0.1); err == nil {
		t.Fatal("expected error for negative probability")
	}
	if err := RandomVerticalFlipFloat32(img, 0, 2, 2, 1, 0, 0.5); err == nil {
		t.Fatal("expected error for invalid channels")
	}
	if _, err := Stack([]FloatSample{{Values: []float32{1}, Shape: []int{2}}}); err == nil {
		t.Fatal("expected shape mismatch error in Stack")
	}
	if _, err := Stack([]FloatSample{{Values: []float32{1}, Shape: []int{-1}}}); err == nil {
		t.Fatal("expected negative shape error in Stack")
	}
}
