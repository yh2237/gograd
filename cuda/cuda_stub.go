//go:build !(windows && amd64) && !(linux && !android && amd64)

// Package cuda binds the CUDA runtime and cuBLAS on supported native platforms.
// Elsewhere the API exists but every call reports ErrUnavailable.
package cuda

import (
	"errors"
	"unsafe"
)

// ErrUnavailable reports that this platform has no CUDA binding.
var ErrUnavailable = errors.New("cuda: runtime binding is unavailable on this platform")

// Error is a CUDA or cuBLAS failure.
type Error struct {
	Op      string
	Code    int
	Message string
}

func (e *Error) Error() string { return "cuda: " + e.Op + ": " + e.Message }

// Available always reports false on this platform.
func Available() bool { return false }

// DeviceCount returns ErrUnavailable.
func DeviceCount() (int, error) { return 0, ErrUnavailable }

// SetDevice returns ErrUnavailable.
func SetDevice(device int) error { return ErrUnavailable }

// CurrentDevice returns ErrUnavailable.
func CurrentDevice() (int, error) { return 0, ErrUnavailable }

// Synchronize returns ErrUnavailable.
func InitializeContext() error { return ErrUnavailable }

func Synchronize() error { return ErrUnavailable }

// LastError returns ErrUnavailable.
func LastError() error { return ErrUnavailable }

// Buffer is a device allocation.
type Buffer struct {
	pointer uintptr
	size    int
}

// Alloc returns ErrUnavailable.
func Alloc(size int) (*Buffer, error) { return nil, ErrUnavailable }

// Free returns ErrUnavailable.
func (b *Buffer) Free() error { return ErrUnavailable }

// ReleasePool returns nil on this platform.
func ReleasePool() error { return nil }

type AllocationStats struct {
	LiveBytes, PeakLiveBytes         int
	CachedBytes, CachedBuffers       int
	ReservedBytes, PeakReservedBytes int
	CacheLimitBytes                  int
}

func MemoryStats() AllocationStats      { return AllocationStats{} }
func ResetAllocationPeak()              {}
func SetPoolCacheLimit(bytes int) error { return ErrUnavailable }

// SetCurrentStream does nothing on this platform.
func SetCurrentStream(s *Stream) {}

// CurrentStreamHandle always reports the default stream here.
func CurrentStreamHandle() uintptr { return 0 }

// CurrentStream reports no stream on this platform.
func CurrentStream() *Stream { return nil }

// WithStream returns ErrUnavailable.
func WithStream(stream *Stream, fn func() error) error { return ErrUnavailable }

// ThreadID reports 0 on this platform; there is no CUDA thread state.
func ThreadID() uintptr { return 0 }

// InCapture always reports false on this platform.
func InCapture() bool { return false }

func CaptureID() uint64 { return 0 }

// Graph is a captured sequence of GPU work.
type Graph struct{ exec uintptr }

// Capture returns ErrUnavailable.
func Capture(stream *Stream, fn func() error) (*Graph, error) { return nil, ErrUnavailable }

// Launch returns ErrUnavailable.
func (g *Graph) Launch() error { return ErrUnavailable }

// Close returns ErrUnavailable.
func (g *Graph) Close() error { return ErrUnavailable }

// Pointer returns the raw device address.
func (b *Buffer) Pointer() uintptr { return 0 }

// Device returns the device index; there is no device here.
func (b *Buffer) Device() int { return 0 }

// Size returns the allocation size in bytes.
func (b *Buffer) Size() int { return 0 }

// CopyFromHost returns ErrUnavailable.
func (b *Buffer) CopyFromHost(data []byte) error { return ErrUnavailable }

// CopyToHost returns ErrUnavailable.
func (b *Buffer) CopyToHost(data []byte) error { return ErrUnavailable }

// CopyFromHostAsync returns ErrUnavailable.
func (b *Buffer) CopyFromHostAsync(data []byte) error { return ErrUnavailable }

// CopyToHostAsync returns ErrUnavailable.
func (b *Buffer) CopyToHostAsync(data []byte) error { return ErrUnavailable }

// CopyFromBuffer returns ErrUnavailable.
func (b *Buffer) CopyFromBuffer(src *Buffer) error { return ErrUnavailable }

// Memset returns ErrUnavailable.
func (b *Buffer) Memset(value byte, size int) error { return ErrUnavailable }

// MemsetAsync returns ErrUnavailable.
func (b *Buffer) MemsetAsync(value byte, size int) error { return ErrUnavailable }

// Stream is a CUDA stream.
type Stream struct{ handle uintptr }

// NewStream returns ErrUnavailable.
func NewStream() (*Stream, error) { return nil, ErrUnavailable }

// Synchronize returns ErrUnavailable.
func (s *Stream) Synchronize() error { return ErrUnavailable }

// Destroy returns ErrUnavailable.
func (s *Stream) Destroy() error { return ErrUnavailable }

// Event is a CUDA event.
type Event struct{ handle uintptr }

// NewEvent returns ErrUnavailable.
func NewEvent(timing bool) (*Event, error) { return nil, ErrUnavailable }

// Record returns ErrUnavailable.
func (e *Event) Record(stream *Stream) error { return ErrUnavailable }

// WaitEvent returns ErrUnavailable.
func (s *Stream) WaitEvent(event *Event) error { return ErrUnavailable }

// WaitOn returns ErrUnavailable.
func (e *Event) WaitOn(stream *Stream) error { return ErrUnavailable }

// Synchronize returns ErrUnavailable.
func (e *Event) Synchronize() error { return ErrUnavailable }

// ElapsedTime returns ErrUnavailable.
func ElapsedTime(start, end *Event) (float32, error) { return 0, ErrUnavailable }

// Destroy returns ErrUnavailable.
func (e *Event) Destroy() error { return ErrUnavailable }

// Blas is a cuBLAS handle.
type Blas struct{ handle uintptr }

// NewBlas returns ErrUnavailable.
func NewBlas() (*Blas, error) { return nil, ErrUnavailable }

// SetStream returns ErrUnavailable.
func (b *Blas) SetStream(stream *Stream) error { return ErrUnavailable }

// Destroy returns ErrUnavailable.
func (b *Blas) Destroy() error { return ErrUnavailable }

// SgemmRowMajor returns ErrUnavailable.
func (b *Blas) SgemmRowMajor(m, n, k int, alpha float32, a uintptr, lda int, bPtr uintptr, ldb int, beta float32, c uintptr, ldc int) error {
	return ErrUnavailable
}

// SgemmRowMajorNT returns ErrUnavailable.
func (b *Blas) SgemmRowMajorNT(m, n, k int, alpha float32, a uintptr, lda int, bPtr uintptr, ldb int, beta float32, c uintptr, ldc int) error {
	return ErrUnavailable
}

// SgemmRowMajorTransposeA returns ErrUnavailable.
func (b *Blas) SgemmRowMajorTransposeA(m, n, k int, alpha float32, a uintptr, lda int, bPtr uintptr, ldb int, beta float32, c uintptr, ldc int) error {
	return ErrUnavailable
}
func (b *Blas) SgemmRowMajorStridedBatched(m, n, k int, transA, transB bool, alpha float32, a uintptr, strideA int64, bPtr uintptr, strideB int64, beta float32, c uintptr, strideC int64, batch int) error {
	return ErrUnavailable
}
func (b *Blas) GemmRowMajorBF16(m, n, k int, transA, transB bool, alpha float32, a uintptr, bPtr uintptr, beta float32, c uintptr) error {
	return ErrUnavailable
}
func (b *Blas) GemmRowMajorStridedBF16(m, n, k int, transA, transB bool, alpha float32, a uintptr, strideA int64, bPtr uintptr, strideB int64, beta float32, c uintptr, strideC int64, batch int) error {
	return ErrUnavailable
}

// DeviceAttribute returns ErrUnavailable.
func DeviceAttribute(attribute, device int) (int, error) { return 0, ErrUnavailable }

// Kernel is a compiled device function.
type Kernel struct{ module, function uintptr }

// Program is a compiled module.
type Program struct{ module uintptr }

// Compile returns ErrUnavailable.
func Compile(source string) (*Program, error) { return nil, ErrUnavailable }

// Function returns ErrUnavailable.
func (p *Program) Function(name string) (*Kernel, error) { return nil, ErrUnavailable }

// Close returns ErrUnavailable.
func (p *Program) Close() error { return ErrUnavailable }

// LoadKernel returns ErrUnavailable.
func LoadKernel(source, name string) (*Kernel, error) { return nil, ErrUnavailable }

// Launch returns ErrUnavailable.
func (k *Kernel) Launch(grid, block [3]int, sharedMemory int, stream *Stream, args []unsafe.Pointer) error {
	return ErrUnavailable
}

// Close returns ErrUnavailable.
func (k *Kernel) Close() error { return ErrUnavailable }
