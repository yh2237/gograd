//go:build windows && amd64

package cuda

import (
	"fmt"
	"os"
	"path/filepath"
	"syscall"
)

type nativeLibrary struct{ dll *syscall.DLL }

type nativeProc struct{ proc *syscall.Proc }

//go:uintptrescapes
func (p *nativeProc) call(args ...uintptr) uintptr {
	r, _, _ := p.proc.Call(args...)
	return r
}

func openNativeLibrary(names []string) (*nativeLibrary, error) {
	var lastErr error
	for _, name := range names {
		dll, err := syscall.LoadDLL(name)
		if err == nil {
			return &nativeLibrary{dll: dll}, nil
		}
		lastErr = err
	}
	return nil, lastErr
}

func (l *nativeLibrary) findProc(name string) (*nativeProc, error) {
	if l == nil || l.dll == nil {
		return nil, fmt.Errorf("cuda: library is closed")
	}
	proc, err := l.dll.FindProc(name)
	if err != nil {
		return nil, err
	}
	return &nativeProc{proc: proc}, nil
}

func libraryCandidates(base string) []string {
	names := []string{base}
	if cudaPath := os.Getenv("CUDA_PATH"); cudaPath != "" {
		names = append(names,
			filepath.Join(cudaPath, "bin", "x64", base),
			filepath.Join(cudaPath, "bin", base),
		)
	}
	return names
}

func cudartLibraryCandidates() []string {
	names := libraryCandidates("cudart64_13.dll")
	names = append(names, libraryCandidates("cudart64_12.dll")...)
	names = append(names, libraryCandidates("cudart64_11.dll")...)
	return names
}

func cublasLibraryCandidates() []string {
	names := libraryCandidates("cublas64_13.dll")
	names = append(names, libraryCandidates("cublas64_12.dll")...)
	names = append(names, libraryCandidates("cublas64_11.dll")...)
	return names
}

func nvrtcLibraryCandidates() []string {
	var names []string
	for _, base := range []string{
		"nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll",
		"nvrtc64_111_0.dll", "nvrtc64_110_0.dll", "nvrtc64_102_0.dll",
		"nvrtc64_101_0.dll", "nvrtc64_100_0.dll",
	} {
		names = append(names, libraryCandidates(base)...)
	}
	return names
}

func driverLibraryCandidates() []string { return []string{"nvcuda.dll"} }

var currentThreadIDProc = syscall.NewLazyDLL("kernel32.dll").NewProc("GetCurrentThreadId")

func currentThreadID() uintptr {
	id, _, _ := currentThreadIDProc.Call()
	return id
}
