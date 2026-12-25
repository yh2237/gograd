//go:build linux && !android && amd64

package cuda

import (
	"path/filepath"
	"testing"
)

func TestLinuxLibraryCandidates(t *testing.T) {
	if currentThreadID() == 0 {
		t.Fatal("currentThreadID returned 0")
	}
	for name, names := range map[string][]string{
		"cudart": cudartLibraryCandidates(),
		"cublas": cublasLibraryCandidates(),
		"nvrtc":  nvrtcLibraryCandidates(),
		"driver": driverLibraryCandidates(),
	} {
		if len(names) == 0 {
			t.Fatalf("%s candidates are empty", name)
		}
	}
	if lib, err := openNativeLibrary([]string{filepath.Join(t.TempDir(), "missing.so")}); lib != nil || err == nil {
		t.Fatalf("library=%v err=%v", lib, err)
	}
}
