//go:build linux && !android && amd64

package linuxdl

import (
	"errors"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"unsafe"
)

func TestOpenMissingLibrary(t *testing.T) {
	lib, err := Open(filepath.Join(t.TempDir(), "gograd-missing.so"))
	if lib != nil || err == nil {
		t.Fatalf("library=%v err=%v", lib, err)
	}
}

func TestLibraryLifetime(t *testing.T) {
	lib, err := Open("libc.so.6")
	if err != nil {
		t.Skip(err)
	}
	proc, err := lib.Lookup("strlen")
	if err != nil {
		t.Fatal(err)
	}
	if proc == 0 {
		t.Fatal("null strlen")
	}
	if _, err := lib.Lookup("gograd_linuxdl_missing_symbol"); err == nil {
		t.Fatal("missing symbol resolved")
	}
	lib.Close()
	lib.Close()
	if _, err := lib.Lookup("strlen"); !errors.Is(err, ErrClosed) {
		t.Fatalf("lookup after close: %v", err)
	}
}

// snprintf has three fixed parameters and exercises all 18 stack argument
// slots as variadic arguments.
func TestCallTwentyFourArguments(t *testing.T) {
	lib, err := Open("libc.so.6")
	if err != nil {
		t.Skip(err)
	}
	defer lib.Close()
	proc, err := lib.Lookup("snprintf")
	if err != nil {
		t.Fatal(err)
	}
	var format, expected strings.Builder
	var buf [512]byte
	args := make([]uintptr, 0, 24)
	args = append(args, uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)))
	args = append(args, 0)
	for i := 1; i <= 21; i++ {
		value := int64(1<<40 + i)
		if i > 1 {
			format.WriteByte(' ')
			expected.WriteByte(' ')
		}
		format.WriteString("%ld")
		expected.WriteString(strconv.FormatInt(value, 10))
		args = append(args, uintptr(value))
	}
	cformat := append([]byte(format.String()), 0)
	args[2] = uintptr(unsafe.Pointer(&cformat[0]))
	n := Call(proc, args...)
	if int(n) < 0 || int(n) >= len(buf) {
		t.Fatalf("snprintf returned %d", n)
	}
	if got := string(buf[:int(n)]); int(n) != expected.Len() || got != expected.String() {
		t.Fatalf("snprintf returned %d %q, want %q", n, got, expected.String())
	}
}
