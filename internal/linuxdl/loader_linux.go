//go:build linux && !android && amd64

package linuxdl

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"
)

//go:cgo_import_dynamic x_dlopen dlopen "libdl.so.2"
//go:cgo_import_dynamic x_dlsym dlsym "libdl.so.2"
//go:cgo_import_dynamic x_dlclose dlclose "libdl.so.2"
//go:cgo_import_dynamic x_dlerror dlerror "libdl.so.2"

//go:linkname cgocall runtime.cgocall
func cgocall(fn, arg unsafe.Pointer) int32

var ErrClosed = errors.New("linuxdl: library is closed")

const (
	rtldLocal = 0x00000
	rtldNow   = 0x00002
	maxArgs   = 24
)

// sysvFrame layout consumed by sysvCall: fn at 0, args at 8..199, ret at 200.
type sysvFrame struct {
	fn   uintptr
	args [maxArgs]uintptr
	ret  uintptr
}

func sysvCallPC() unsafe.Pointer
func dlopenAddr() uintptr
func dlsymAddr() uintptr
func dlcloseAddr() uintptr
func dlerrorAddr() uintptr

// CopyCString copies up to dstCap bytes from a NUL-terminated C string at src.
func CopyCString(dst *byte, dstCap int, src uintptr) int

type Library struct{ handle uintptr }

func Open(name string) (*Library, error) {
	cname, err := cStringBytes(name)
	if err != nil {
		return nil, fmt.Errorf("dlopen(%s): %v", name, err)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	handle := Call(dlopenAddr(), uintptr(unsafe.Pointer(&cname[0])), rtldNow|rtldLocal)
	runtime.KeepAlive(cname)
	if handle == 0 {
		return nil, fmt.Errorf("dlopen(%s): %s", name, dlErrorString())
	}
	return &Library{handle: handle}, nil
}

func (l *Library) Lookup(name string) (uintptr, error) {
	if l == nil || l.handle == 0 {
		return 0, ErrClosed
	}
	cname, err := cStringBytes(name)
	if err != nil {
		return 0, fmt.Errorf("dlsym(%s): %v", name, err)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	Call(dlerrorAddr())
	sym := Call(dlsymAddr(), l.handle, uintptr(unsafe.Pointer(&cname[0])))
	runtime.KeepAlive(cname)
	if msg := dlErrorOptional(); msg != "" {
		return 0, fmt.Errorf("dlsym(%s): %s", name, msg)
	}
	if sym == 0 {
		return 0, fmt.Errorf("dlsym(%s): symbol resolved to null", name)
	}
	return sym, nil
}

func (l *Library) Close() {
	if l != nil && l.handle != 0 {
		Call(dlcloseAddr(), l.handle)
		l.handle = 0
	}
}

//go:uintptrescapes
func Call(proc uintptr, args ...uintptr) uintptr {
	if len(args) > maxArgs {
		panic("linuxdl: too many native call arguments")
	}
	var f sysvFrame
	f.fn = proc
	copy(f.args[:], args)
	cgocall(sysvCallPC(), unsafe.Pointer(&f))
	runtime.KeepAlive(args)
	return f.ret
}

func cStringBytes(s string) ([]byte, error) {
	for i := 0; i < len(s); i++ {
		if s[i] == 0 {
			return nil, fmt.Errorf("contains NUL byte")
		}
	}
	b := make([]byte, len(s)+1)
	copy(b, s)
	return b, nil
}

func dlErrorOptional() string {
	p := Call(dlerrorAddr())
	if p == 0 {
		return ""
	}
	var buf [512]byte
	n := CopyCString(&buf[0], len(buf), p)
	return string(buf[:n])
}

func dlErrorString() string {
	if msg := dlErrorOptional(); msg != "" {
		return msg
	}
	return "unknown dl error"
}
