//go:build linux && !android && amd64

package vulkan

import (
	"errors"
	"fmt"

	"github.com/yh2237/gograd/gpu"
	"github.com/yh2237/gograd/internal/linuxdl"
)

type vkLibrary struct{ lib *linuxdl.Library }

func openVulkanLibrary() (*vkLibrary, error) { return openLinuxLibrary("libvulkan.so.1") }

func openLinuxLibrary(name string) (*vkLibrary, error) {
	lib, err := linuxdl.Open(name)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", gpu.ErrUnavailable, err)
	}
	return &vkLibrary{lib: lib}, nil
}

func (l *vkLibrary) lookup(name string) (uintptr, error) {
	if l == nil || l.lib == nil {
		return 0, gpu.ErrClosed
	}
	sym, err := l.lib.Lookup(name)
	if errors.Is(err, linuxdl.ErrClosed) {
		return 0, gpu.ErrClosed
	}
	return sym, err
}

func (l *vkLibrary) close() {
	if l != nil && l.lib != nil {
		l.lib.Close()
		l.lib = nil
	}
}

//go:uintptrescapes
func callNative(proc uintptr, args ...uintptr) uintptr {
	return linuxdl.Call(proc, args...)
}
