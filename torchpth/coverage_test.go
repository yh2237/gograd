package torchpth

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestHalfSpecialValues(t *testing.T) {
	if v := half(0x0000); v != 0 || math.Signbit(float64(v)) {
		t.Fatalf("half(+0) = %g", v)
	}
	if v := half(0x8000); v != 0 || !math.Signbit(float64(v)) {
		t.Fatalf("half(-0) = %g", v)
	}
	sub := float32(math.Ldexp(1, -24))
	if v := half(0x0001); v != sub {
		t.Fatalf("half(+min_subnormal) = %g want %g", v, sub)
	}
	if v := half(0x8001); v != -sub {
		t.Fatalf("half(-min_subnormal) = %g want %g", v, -sub)
	}
	if v := half(0x7c00); !math.IsInf(float64(v), 1) {
		t.Fatalf("half(+Inf) = %g", v)
	}
	if v := half(0xfc00); !math.IsInf(float64(v), -1) {
		t.Fatalf("half(-Inf) = %g", v)
	}
	if v := half(0x7e00); !math.IsNaN(float64(v)) {
		t.Fatalf("half(NaN) = %g", v)
	}
	if v := half(0x3c00); v != 1.0 {
		t.Fatalf("half(1.0) = %g", v)
	}
}

func makeZipForDecoder(t *testing.T, storageKey string, raw []byte) *decoder {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	w, err := zw.Create("archive/data/" + storageKey)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write(raw); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(t.TempDir(), "t.pt")
	if err := os.WriteFile(p, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	zr, err := zip.OpenReader(p)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = zr.Close() })
	files := map[string]*zip.File{}
	for _, f := range zr.File {
		files[f.Name] = f
	}
	return &decoder{prefix: "archive", files: files}
}

func TestDecoderTensorStridedAndEdgeCases(t *testing.T) {
	t.Run("strided_double", func(t *testing.T) {
		raw := make([]byte, 4*8)
		for i, v := range []float64{1, 2, 3, 4} {
			binary.LittleEndian.PutUint64(raw[i*8:], math.Float64bits(v))
		}
		d := makeZipForDecoder(t, "0", raw)
		got, err := d.tensor(storage{kind: "torch DoubleStorage", key: "0", count: 4}, 0, []int{2, 2}, []int{1, 2})
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{1, 3, 2, 4}
		for i := range want {
			if got.Data[i] != want[i] {
				t.Fatalf("data[%d] = %g want %g", i, got.Data[i], want[i])
			}
		}
	})

	t.Run("strided_bf16_and_half", func(t *testing.T) {
		rawBF := make([]byte, 4*2)
		for i, v := range []float32{1, 2, 3, 4} {
			binary.LittleEndian.PutUint16(rawBF[i*2:], uint16(math.Float32bits(v)>>16))
		}
		dBF := makeZipForDecoder(t, "0", rawBF)
		gotBF, err := dBF.tensor(storage{kind: "torch BFloat16Storage", key: "0", count: 4}, 0, []int{2, 2}, []int{1, 2})
		if err != nil {
			t.Fatal(err)
		}
		if gotBF.Data[1] != 3 || gotBF.Data[2] != 2 {
			t.Fatalf("bf16 strided = %v", gotBF.Data)
		}

		rawH := make([]byte, 4*2)
		for i, bits := range []uint16{0x3c00, 0x4000, 0x4200, 0x4400} {
			binary.LittleEndian.PutUint16(rawH[i*2:], bits)
		}
		dH := makeZipForDecoder(t, "0", rawH)
		gotH, err := dH.tensor(storage{kind: "torch HalfStorage", key: "0", count: 4}, 0, []int{2, 2}, []int{1, 2})
		if err != nil {
			t.Fatal(err)
		}
		if gotH.Data[1] != 3 || gotH.Data[2] != 2 {
			t.Fatalf("half strided = %v", gotH.Data)
		}
	})

	t.Run("empty_and_errors", func(t *testing.T) {
		d := makeZipForDecoder(t, "0", nil)
		empty, err := d.tensor(storage{kind: "torch FloatStorage", key: "0", count: 0}, 0, []int{0, 3}, []int{3, 1})
		if err != nil || len(empty.Data) != 0 {
			t.Fatalf("empty tensor err=%v len=%d", err, len(empty.Data))
		}
		if _, err := d.tensor(storage{kind: "torch IntStorage", key: "0", count: 0}, 0, []int{0}, []int{1}); err == nil {
			t.Fatal("expected unsupported storage error")
		}
		if _, err := d.tensor(storage{kind: "torch FloatStorage", key: "missing", count: 1}, 0, []int{1}, []int{1}); err == nil {
			t.Fatal("expected missing storage error")
		}
		if _, err := d.tensor(storage{kind: "torch FloatStorage", key: "0", count: 0}, -1, []int{1}, []int{1}); err == nil {
			t.Fatal("expected invalid shape/offset error")
		}
	})
}
