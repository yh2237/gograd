//go:build linux && !android && amd64

package cuda

import (
	"fmt"
	"syscall"

	"github.com/yh2237/gograd/internal/linuxdl"
)

type nativeLibrary struct{ lib *linuxdl.Library }

type nativeProc struct{ addr uintptr }

//go:uintptrescapes
func (p *nativeProc) call(args ...uintptr) uintptr {
	return linuxdl.Call(p.addr, args...)
}

func openNativeLibrary(names []string) (*nativeLibrary, error) {
	var lastErr error
	for _, name := range names {
		lib, err := linuxdl.Open(name)
		if err == nil {
			return &nativeLibrary{lib: lib}, nil
		}
		lastErr = err
	}
	return nil, lastErr
}

func (l *nativeLibrary) findProc(name string) (*nativeProc, error) {
	if l == nil || l.lib == nil {
		return nil, fmt.Errorf("cuda: library is closed")
	}
	addr, err := l.lib.Lookup(name)
	if err != nil {
		return nil, err
	}
	return &nativeProc{addr: addr}, nil
}

func cudartLibraryCandidates() []string {
	return []string{"libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0", "libcudart.so"}
}

func cublasLibraryCandidates() []string {
	return []string{"libcublas.so.13", "libcublas.so.12", "libcublas.so.11", "libcublas.so"}
}

func nvrtcLibraryCandidates() []string {
	return []string{"libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so"}
}

func driverLibraryCandidates() []string {
	return []string{"libcuda.so.1", "libcuda.so"}
}

func currentThreadID() uintptr { return uintptr(syscall.Gettid()) }
