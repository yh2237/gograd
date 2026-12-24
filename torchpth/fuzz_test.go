package torchpth

import (
	"os"
	"path/filepath"
	"testing"
)

func FuzzTorchPthRead(f *testing.F) {
	if seed, err := os.ReadFile("testdata/tiny.pth"); err == nil {
		f.Add(seed)
	}
	if seed, err := os.ReadFile("testdata/tiny.json"); err == nil {
		f.Add(seed)
	}
	f.Add([]byte{})
	f.Add([]byte("PK\x03\x04"))
	f.Add([]byte("PK\x03\x04\x14\x00\x00\x00\x00\x00"))
	f.Add([]byte("not a zip"))
	f.Add([]byte{0x80, 0x02, 0x7d, 0x71, 0x00, 0x2e})

	dir, err := os.MkdirTemp("", "gograd-torchpth-fuzz-*")
	if err != nil {
		f.Fatal(err)
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "fuzz.pth")

	f.Fuzz(func(t *testing.T, input []byte) {
		if err := os.WriteFile(path, input, 0600); err != nil {
			t.Fatal(err)
		}
		_, _ = Read(path)
	})
}
