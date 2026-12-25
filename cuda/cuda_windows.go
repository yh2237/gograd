//go:build windows

// Package cuda binds the CUDA runtime and cuBLAS DLLs through the Windows
// loader. No C compiler or cgo is required: the DLLs are resolved lazily and
// their C entry points are called directly.
package cuda

import (
	"container/list"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"syscall"
	"unsafe"
)

// ErrUnavailable reports that the CUDA runtime or cuBLAS DLL could not be
// loaded.
var ErrUnavailable = errors.New("cuda: runtime is not available")

// Error is a CUDA or cuBLAS failure with the API name and status text.
type Error struct {
	Op      string
	Code    int
	Message string
}

func (e *Error) Error() string {
	if e.Message == "" {
		return fmt.Sprintf("cuda: %s failed (code %d)", e.Op, e.Code)
	}
	return fmt.Sprintf("cuda: %s failed (code %d): %s", e.Op, e.Code, e.Message)
}

type api struct {
	cudart *syscall.DLL
	cublas *syscall.DLL

	getDeviceCount     *syscall.Proc
	getDevice          *syscall.Proc
	setDevice          *syscall.Proc
	deviceSynchronize  *syscall.Proc
	getLastError       *syscall.Proc
	getDeviceAttribute *syscall.Proc
	malloc             *syscall.Proc
	free               *syscall.Proc
	memcpy             *syscall.Proc
	memcpyAsync        *syscall.Proc
	memset             *syscall.Proc
	memsetAsync        *syscall.Proc
	streamCreate       *syscall.Proc
	streamDestroy      *syscall.Proc
	streamSynchronize  *syscall.Proc
	streamWaitEvent    *syscall.Proc
	eventCreate        *syscall.Proc
	eventDestroy       *syscall.Proc
	eventRecord        *syscall.Proc
	eventSynchronize   *syscall.Proc
	eventElapsedTime   *syscall.Proc

	cublasCreate               *syscall.Proc
	cublasDestroy              *syscall.Proc
	cublasSetStream            *syscall.Proc
	cublasSgemm                *syscall.Proc
	cublasSgemmStridedBatched  *syscall.Proc
	cublasGemmEx               *syscall.Proc
	cublasGemmStridedBatchedEx *syscall.Proc
}

var (
	loadOnce sync.Once
	loaded   *api
	loadErr  error
)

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

func loadLibrary(names []string) (*syscall.DLL, error) {
	var lastErr error
	for _, name := range names {
		dll, err := syscall.LoadDLL(name)
		if err == nil {
			return dll, nil
		}
		lastErr = err
	}
	return nil, lastErr
}

func findProcs(dll *syscall.DLL, names ...string) ([]*syscall.Proc, error) {
	procs := make([]*syscall.Proc, len(names))
	for i, name := range names {
		proc, err := dll.FindProc(name)
		if err != nil {
			return nil, err
		}
		procs[i] = proc
	}
	return procs, nil
}

// findProcsAny resolves each entry to the first available of its alternative
// symbol names, which handles APIs that changed suffix across CUDA versions.
func findProcsAny(dll *syscall.DLL, alternatives [][]string) ([]*syscall.Proc, error) {
	procs := make([]*syscall.Proc, len(alternatives))
	for i, names := range alternatives {
		var found *syscall.Proc
		var lastErr error
		for _, name := range names {
			proc, err := dll.FindProc(name)
			if err == nil {
				found = proc
				break
			}
			lastErr = err
		}
		if found == nil {
			return nil, lastErr
		}
		procs[i] = found
	}
	return procs, nil
}

func load() (*api, error) {
	loadOnce.Do(func() {
		runtimeNames := libraryCandidates("cudart64_13.dll")
		runtimeNames = append(runtimeNames,
			libraryCandidates("cudart64_12.dll")...,
		)
		runtimeNames = append(runtimeNames,
			libraryCandidates("cudart64_11.dll")...,
		)
		cudart, err := loadLibrary(runtimeNames)
		if err != nil {
			loadErr = fmt.Errorf("%w: %v", ErrUnavailable, err)
			return
		}
		blasNames := libraryCandidates("cublas64_13.dll")
		blasNames = append(blasNames, libraryCandidates("cublas64_12.dll")...)
		blasNames = append(blasNames, libraryCandidates("cublas64_11.dll")...)
		cublas, err := loadLibrary(blasNames)
		if err != nil {
			loadErr = fmt.Errorf("%w: %v", ErrUnavailable, err)
			return
		}

		runtime, err := findProcs(cudart,
			"cudaGetDeviceCount", "cudaGetDevice", "cudaSetDevice",
			"cudaDeviceSynchronize", "cudaGetLastError", "cudaDeviceGetAttribute",
			"cudaMalloc", "cudaFree", "cudaMemcpy", "cudaMemcpyAsync", "cudaMemset", "cudaMemsetAsync",
			"cudaStreamCreate", "cudaStreamDestroy", "cudaStreamSynchronize",
			"cudaStreamWaitEvent", "cudaEventCreate", "cudaEventDestroy",
			"cudaEventRecord", "cudaEventSynchronize", "cudaEventElapsedTime",
		)
		if err != nil {
			loadErr = fmt.Errorf("%w: %v", ErrUnavailable, err)
			return
		}
		blas, err := findProcs(cublas,
			"cublasCreate_v2", "cublasDestroy_v2", "cublasSetStream_v2", "cublasSgemm_v2", "cublasSgemmStridedBatched",
		)
		if err != nil {
			loadErr = fmt.Errorf("%w: %v", ErrUnavailable, err)
			return
		}
		gemmEx, _ := cublas.FindProc("cublasGemmEx")
		stridedEx, _ := cublas.FindProc("cublasGemmStridedBatchedEx")
		loaded = &api{
			cudart: cudart, cublas: cublas,
			getDeviceCount: runtime[0], getDevice: runtime[1], setDevice: runtime[2],
			deviceSynchronize: runtime[3], getLastError: runtime[4], getDeviceAttribute: runtime[5],
			malloc: runtime[6], free: runtime[7], memcpy: runtime[8], memcpyAsync: runtime[9],
			memset: runtime[10], memsetAsync: runtime[11],
			streamCreate: runtime[12], streamDestroy: runtime[13], streamSynchronize: runtime[14],
			streamWaitEvent: runtime[15], eventCreate: runtime[16], eventDestroy: runtime[17],
			eventRecord: runtime[18], eventSynchronize: runtime[19], eventElapsedTime: runtime[20],
			cublasCreate: blas[0], cublasDestroy: blas[1], cublasSetStream: blas[2],
			cublasSgemm:               blas[3],
			cublasSgemmStridedBatched: blas[4],
			cublasGemmEx:              gemmEx, cublasGemmStridedBatchedEx: stridedEx,
		}
	})
	return loaded, loadErr
}

// Available reports whether the CUDA runtime and cuBLAS DLLs loaded.
func Available() bool {
	_, err := load()
	return err == nil
}

// runtimeMessages names the runtime errors most likely to surface here. The
// numeric code is always reported; unknown codes have no text.
var runtimeMessages = map[int]string{
	1:   "invalid value",
	2:   "out of memory",
	3:   "initialization error",
	4:   "dll not found",
	100: "no CUDA-capable device is detected",
	101: "invalid device ordinal",
	201: "invalid device pointer",
	209: "no kernel image is available for execution on the device",
	700: "illegal memory access",
	701: "launch out of resources",
	719: "unspecified launch failure",
}

func runtimeError(op string, code uintptr) error {
	if code == 0 {
		return nil
	}
	return &Error{Op: op, Code: int(code), Message: runtimeMessages[int(code)]}
}

func blasError(op string, status uintptr) error {
	if status == 0 {
		return nil
	}
	return &Error{Op: op, Code: int(status)}
}

// DeviceCount returns the number of CUDA devices.
func DeviceCount() (int, error) {
	a, err := load()
	if err != nil {
		return 0, err
	}
	var count int32
	code, _, _ := a.getDeviceCount.Call(uintptr(unsafe.Pointer(&count)))
	if err := runtimeError("cudaGetDeviceCount", code); err != nil {
		return 0, err
	}
	return int(count), nil
}

// SetDevice makes the given device current on the calling goroutine.
func SetDevice(device int) error {
	a, err := load()
	if err != nil {
		return err
	}
	code, _, _ := a.setDevice.Call(uintptr(int32(device)))
	return runtimeError("cudaSetDevice", code)
}

// CurrentDevice returns the current device index.
func CurrentDevice() (int, error) {
	a, err := load()
	if err != nil {
		return 0, err
	}
	var device int32
	code, _, _ := a.getDevice.Call(uintptr(unsafe.Pointer(&device)))
	if err := runtimeError("cudaGetDevice", code); err != nil {
		return 0, err
	}
	return int(device), nil
}

// DeviceAttribute returns an integer device attribute. Attribute 75 is the
// compute capability major version and 76 is the minor version.
func DeviceAttribute(attribute, device int) (int, error) {
	a, err := load()
	if err != nil {
		return 0, err
	}
	var value int32
	code, _, _ := a.getDeviceAttribute.Call(uintptr(unsafe.Pointer(&value)), uintptr(int32(attribute)), uintptr(int32(device)))
	if err := runtimeError("cudaDeviceGetAttribute", code); err != nil {
		return 0, err
	}
	return int(value), nil
}

// initializeContext creates the primary context on the current device via the
// documented cudaFree(0) idiom.
func initializeContext() error {
	a, err := load()
	if err != nil {
		return err
	}
	code, _, _ := a.free.Call(0)
	return runtimeError("cudaFree", code)
}

// InitializeContext creates the primary context on the current device when the
// calling thread has none. cudaSetDevice normally does this, but a thread that
// inherited a device index without a context needs the explicit cudaFree(0)
// idiom before driver calls such as cuLaunchKernel can succeed.
func InitializeContext() error { return initializeContext() }

// Synchronize blocks until all preceding work on the current device finishes
// and clears the sticky error state.
func Synchronize() error {
	a, err := load()
	if err != nil {
		return err
	}
	code, _, _ := a.deviceSynchronize.Call()
	return runtimeError("cudaDeviceSynchronize", code)
}

// LastError returns the last asynchronous error recorded by the runtime.
func LastError() error {
	a, err := load()
	if err != nil {
		return err
	}
	code, _, _ := a.getLastError.Call()
	return runtimeError("cudaGetLastError", code)
}

// Buffer is a device allocation. Callers must Free it explicitly; no finalizer
// is used because release order matters.
type Buffer struct {
	pointer  uintptr
	size     int // requested size
	capacity int // physical allocation and pool class
	device   int // device the allocation belongs to
	stream   uintptr
	freed    bool
}

type cachedPointer struct {
	pointer uintptr
	size    int
	device  int
	stream  uintptr
}

// poolKey keeps cached blocks separate per device and per stream. A block freed
// while its stream may still be reading it must not be reused by work on another
// stream, because only the owning stream orders the later write after that read.
// The default stream (0) is ordered process-wide, so it is a safe shared key.
type poolKey struct {
	device int
	stream uintptr
	size   int
}

// withDevice runs fn with device current and restores the previous device of the
// calling thread, so buffer operations never depend on ambient device state.
// The device is restored even when fn panics, and the error of fn wins over a
// failed restore.
func withDevice(device int, fn func() error) error {
	previous, err := CurrentDevice()
	if err != nil {
		return err
	}
	if previous == device {
		return fn()
	}
	if err := SetDevice(device); err != nil {
		return err
	}
	runErr := func() (err error) {
		defer func() {
			if recovered := recover(); recovered != nil {
				// Restore the device before the panic continues.
				_ = SetDevice(previous)
				panic(recovered)
			}
		}()
		return fn()
	}()
	if runErr != nil {
		return runErr
	}
	return SetDevice(previous)
}

const defaultPoolCacheLimit int64 = 2 << 30

// initialPoolCacheLimit keeps the documented 2 GiB default on 64-bit while
// clamping it to the largest int on 32-bit builds, where the constant itself
// does not fit in an int.
func initialPoolCacheLimit() int {
	limit := defaultPoolCacheLimit
	maximum := int64(^uint(0) >> 1)
	if limit > maximum {
		limit = maximum
	}
	return int(limit)
}

var (
	poolMu                           sync.Mutex
	poolTable                        = map[poolKey][]uintptr{}
	poolLRU                          list.List
	poolNodes                        = map[uintptr]*list.Element{}
	cachedBytes, poolCacheLimit      = 0, initialPoolCacheLimit()
	liveBytes, peakLiveBytes         int
	reservedBytes, peakReservedBytes int
)

// AllocationStats reports active buffers and driver allocations owned by the
// pool. Reserved includes live, cached and CUDA graph-reserved allocations.
type AllocationStats struct {
	LiveBytes, PeakLiveBytes         int
	CachedBytes, CachedBuffers       int
	ReservedBytes, PeakReservedBytes int
	CacheLimitBytes                  int
}

func MemoryStats() AllocationStats {
	poolMu.Lock()
	defer poolMu.Unlock()
	stats := AllocationStats{LiveBytes: liveBytes, PeakLiveBytes: peakLiveBytes,
		CachedBytes: cachedBytes, CachedBuffers: len(poolNodes),
		ReservedBytes: reservedBytes, PeakReservedBytes: peakReservedBytes,
		CacheLimitBytes: poolCacheLimit}
	return stats
}
func ResetAllocationPeak() {
	poolMu.Lock()
	peakLiveBytes = liveBytes
	peakReservedBytes = reservedBytes
	poolMu.Unlock()
}
func addLiveBytes(size int) {
	liveBytes += size
	if liveBytes > peakLiveBytes {
		peakLiveBytes = liveBytes
	}
}

func poolSizeClass(size int) int {
	if size == 0 {
		return 0
	}
	quantum := 256
	switch {
	case size > 1<<20:
		quantum = 1 << 20
	case size > 64<<10:
		quantum = 64 << 10
	case size > 4<<10:
		quantum = 4 << 10
	}
	return (size + quantum - 1) / quantum * quantum
}

func cachePointerLocked(pointer uintptr, size, device int, stream uintptr) {
	key := poolKey{device: device, stream: stream, size: size}
	poolTable[key] = append(poolTable[key], pointer)
	poolNodes[pointer] = poolLRU.PushBack(cachedPointer{pointer, size, device, stream})
	cachedBytes += size
}
func uncacheAccountingLocked(pointer uintptr, size int) {
	if node := poolNodes[pointer]; node != nil {
		poolLRU.Remove(node)
		delete(poolNodes, pointer)
		cachedBytes -= size
	}
}
func trimPoolLocked() []cachedPointer {
	if InCapture() {
		return nil
	} // A captured graph may still reference these pointers.
	var victims []cachedPointer
	for cachedBytes > poolCacheLimit {
		oldest := poolLRU.Front()
		if oldest == nil {
			break
		}
		victim := oldest.Value.(cachedPointer)
		key := poolKey{device: victim.device, stream: victim.stream, size: victim.size}
		list := poolTable[key]
		for i, pointer := range list {
			if pointer == victim.pointer {
				list[i] = list[len(list)-1]
				list = list[:len(list)-1]
				break
			}
		}
		if len(list) == 0 {
			delete(poolTable, key)
		} else {
			poolTable[key] = list
		}
		uncacheAccountingLocked(victim.pointer, victim.size)
		victims = append(victims, victim)
	}
	return victims
}
func freeCachedPointers(victims []cachedPointer) error {
	if len(victims) == 0 {
		return nil
	}
	a, err := load()
	if err != nil {
		return err
	}
	var firstErr error
	for _, victim := range victims {
		if err := withDevice(victim.device, func() error {
			code, _, _ := a.free.Call(victim.pointer)
			return runtimeError("cudaFree", code)
		}); err != nil {
			if firstErr == nil {
				firstErr = err
			}
			continue
		}
		poolMu.Lock()
		reservedBytes -= victim.size
		poolMu.Unlock()
	}
	return firstErr
}

// SetPoolCacheLimit changes the maximum bytes held in the reusable cache.
// Active buffers and buffers reserved by a CUDA graph are unaffected.
func SetPoolCacheLimit(bytes int) error {
	if bytes < 0 {
		return fmt.Errorf("cuda: negative pool cache limit")
	}
	poolMu.Lock()
	if InCapture() {
		poolMu.Unlock()
		return fmt.Errorf("cuda: cannot trim pool during capture")
	}
	poolCacheLimit = bytes
	victims := trimPoolLocked()
	poolMu.Unlock()
	return freeCachedPointers(victims)
}

// Alloc reserves size bytes on the current device. Freed buffers of the same
// size on the same device are reused from an internal pool, which avoids the
// cost of repeated cudaMalloc/cudaFree pairs.
func Alloc(size int) (*Buffer, error) {
	if size < 0 {
		return nil, fmt.Errorf("cuda: negative allocation size %d", size)
	}
	capacity := poolSizeClass(size)
	a, err := load()
	if err != nil {
		return nil, err
	}
	device, err := CurrentDevice()
	if err != nil {
		return nil, err
	}
	// The block stays bound to the stream that was current when it was
	// allocated. Freeing it on another stream must not let that stream reuse
	// memory the owning stream may still be reading.
	stream := currentStreamHandle()
	if size == 0 {
		return &Buffer{device: device, stream: stream}, nil
	}
	key := poolKey{device: device, stream: stream, size: capacity}
	poolMu.Lock()
	list := poolTable[key]
	if len(list) > 0 {
		pointer := list[len(list)-1]
		if len(list) == 1 {
			delete(poolTable, key)
		} else {
			poolTable[key] = list[:len(list)-1]
		}
		uncacheAccountingLocked(pointer, capacity)
		if state := launchStateForThread(); state.capturing && state.touched != nil {
			state.touched[pointer] = capacity
		}
		addLiveBytes(capacity)
		poolMu.Unlock()
		return &Buffer{pointer: pointer, size: size, capacity: capacity, device: device, stream: stream}, nil
	}
	poolMu.Unlock()
	var pointer uintptr
	code, _, _ := a.malloc.Call(uintptr(unsafe.Pointer(&pointer)), uintptr(capacity))
	if code == 2 && !InCapture() { // cudaErrorMemoryAllocation: cached blocks may be reclaimable.
		if releaseErr := ReleasePool(); releaseErr == nil {
			if setErr := SetDevice(device); setErr != nil {
				return nil, setErr
			}
			code, _, _ = a.malloc.Call(uintptr(unsafe.Pointer(&pointer)), uintptr(capacity))
		}
	}
	if err := runtimeError("cudaMalloc", code); err != nil {
		return nil, err
	}
	if InCapture() {
		state := launchStateForThread()
		poolMu.Lock()
		if state.touched != nil {
			state.touched[pointer] = capacity
		}
		poolMu.Unlock()
	}
	poolMu.Lock()
	reservedBytes += capacity
	if reservedBytes > peakReservedBytes {
		peakReservedBytes = reservedBytes
	}
	addLiveBytes(capacity)
	poolMu.Unlock()
	return &Buffer{pointer: pointer, size: size, capacity: capacity, device: device, stream: stream}, nil
}

// Free returns the allocation to the internal pool on its own device. It is safe
// to call more than once. Use ReleasePool to release pooled memory to the driver.
func (b *Buffer) Free() error {
	if b == nil || b.freed {
		return nil
	}
	b.freed = true
	if b.capacity == 0 {
		return nil
	}
	poolMu.Lock()
	liveBytes -= b.capacity
	if state := launchStateForThread(); state.capturing && state.touched != nil {
		state.touched[b.pointer] = b.capacity
	}
	cachePointerLocked(b.pointer, b.capacity, b.device, b.stream)
	victims := trimPoolLocked()
	poolMu.Unlock()
	b.pointer = 0
	return freeCachedPointers(victims)
}

// ReleasePool frees every buffer currently held by the internal pool, freeing
// each block on the device it was allocated on.
func ReleasePool() error {
	if InCapture() {
		// A captured graph may still reference these blocks.
		return fmt.Errorf("cuda: cannot release the pool during capture")
	}
	a, err := load()
	if err != nil {
		return err
	}
	poolMu.Lock()
	defer poolMu.Unlock()
	var firstErr error
	for key, list := range poolTable {
		for _, pointer := range list {
			if err := withDevice(key.device, func() error {
				code, _, _ := a.free.Call(pointer)
				return runtimeError("cudaFree", code)
			}); err != nil {
				if firstErr == nil {
					firstErr = err
				}
				continue
			}
			reservedBytes -= key.size
		}
		// Every pointer of this key leaves the pool, including one whose free
		// failed: handing it out again could reuse memory that is already gone.
		delete(poolTable, key)
		for _, pointer := range list {
			uncacheAccountingLocked(pointer, key.size)
		}
	}
	poolLRU.Init()
	poolNodes = map[uintptr]*list.Element{}
	cachedBytes = 0
	return firstErr
}

// Pointer returns the raw device address.
func (b *Buffer) Pointer() uintptr { return b.pointer }

// Size returns the allocation size in bytes.
func (b *Buffer) Size() int { return b.size }

// Device returns the device index the allocation belongs to.
func (b *Buffer) Device() int { return b.device }

const (
	cudaMemcpyHostToDevice   = 1
	cudaMemcpyDeviceToHost   = 2
	cudaMemcpyDeviceToDevice = 3
)

// copyStream picks the stream that orders buffer operations on this device.
func (b *Buffer) copyStream() uintptr {
	if selected := CurrentStream(); selected != nil && selected.device == b.device {
		return selected.handle
	}
	return 0
}

// CopyFromHost uploads len(data) bytes to the start of the buffer and waits
// for that stream before returning.
func (b *Buffer) CopyFromHost(data []byte) error {
	return b.copyHost(cudaMemcpyHostToDevice, data, true)
}

// CopyToHost downloads len(data) bytes from the start of the buffer and waits
// for that stream before returning.
func (b *Buffer) CopyToHost(data []byte) error {
	return b.copyHost(cudaMemcpyDeviceToHost, data, true)
}

// CopyFromHostAsync queues the upload on the current stream. Go slices are
// pageable, so CUDA stages the source before returning; the device read is
// ordered after earlier work on the stream.
func (b *Buffer) CopyFromHostAsync(data []byte) error {
	return b.copyHost(cudaMemcpyHostToDevice, data, false)
}

// CopyToHostAsync queues the download on the current stream. Pageable host
// memory blocks until the copy completes; streams ordering still applies.
func (b *Buffer) CopyToHostAsync(data []byte) error {
	return b.copyHost(cudaMemcpyDeviceToHost, data, false)
}

func (b *Buffer) copyHost(kind int, data []byte, sync bool) error {
	if len(data) > b.size {
		return fmt.Errorf("cuda: copy range [0,%d) exceeds buffer size %d", len(data), b.size)
	}
	if len(data) == 0 {
		return nil
	}
	a, err := load()
	if err != nil {
		return err
	}
	var source, destination uintptr
	if kind == cudaMemcpyHostToDevice {
		source, destination = uintptr(unsafe.Pointer(&data[0])), b.pointer
	} else {
		destination, source = uintptr(unsafe.Pointer(&data[0])), b.pointer
	}
	return withDevice(b.device, func() error {
		stream := b.copyStream()
		code, _, _ := a.memcpyAsync.Call(destination, source, uintptr(len(data)), uintptr(kind), stream)
		runtime.KeepAlive(data)
		if err := runtimeError("cudaMemcpyAsync", code); err != nil {
			return err
		}
		if sync {
			code, _, _ = a.streamSynchronize.Call(stream)
			return runtimeError("cudaStreamSynchronize", code)
		}
		return nil
	})
}

// CopyFromBuffer copies the source buffer into the start of this buffer with
// a device-to-device asynchronous copy on the current stream.
func (b *Buffer) CopyFromBuffer(src *Buffer) error {
	if src == nil {
		return fmt.Errorf("cuda: nil copy source")
	}
	if b.device != src.device {
		return fmt.Errorf("cuda: copy between devices %d and %d", src.device, b.device)
	}
	if src.size > b.size {
		return fmt.Errorf("cuda: copy range [0,%d) exceeds buffer size %d", src.size, b.size)
	}
	if src.size == 0 {
		return nil
	}
	a, err := load()
	if err != nil {
		return err
	}
	return withDevice(b.device, func() error {
		stream := b.copyStream()
		code, _, _ := a.memcpyAsync.Call(b.pointer, src.pointer, uintptr(src.size), cudaMemcpyDeviceToDevice, stream)
		return runtimeError("cudaMemcpyAsync", code)
	})
}

// Memset fills the first size bytes with a byte value on the current stream.
// It uses the asynchronous form so it is also valid during graph capture.
func (b *Buffer) Memset(value byte, size int) error {
	return b.memsetAsync(value, size)
}

// MemsetAsync fills the first size bytes with a byte value on the current
// stream without blocking the host. It is safe to use during graph capture.
func (b *Buffer) MemsetAsync(value byte, size int) error {
	return b.memsetAsync(value, size)
}

func (b *Buffer) memsetAsync(value byte, size int) error {
	if size < 0 || size > b.size {
		return fmt.Errorf("cuda: memset size %d exceeds buffer size %d", size, b.size)
	}
	if size == 0 {
		return nil
	}
	a, err := load()
	if err != nil {
		return err
	}
	return withDevice(b.device, func() error {
		// A stream belongs to the context of the device that created it, so it
		// can only order work for a buffer on that device. Otherwise the
		// default stream of the buffer's device is used.
		stream := b.copyStream()
		code, _, _ := a.memsetAsync.Call(b.pointer, uintptr(value), uintptr(size), stream)
		return runtimeError("cudaMemsetAsync", code)
	})
}

// Stream is a non-default CUDA stream.
type Stream struct {
	handle uintptr
	device int
}

// NewStream creates a stream on the current device.
func NewStream() (*Stream, error) {
	a, err := load()
	if err != nil {
		return nil, err
	}
	device, err := CurrentDevice()
	if err != nil {
		return nil, err
	}
	var handle uintptr
	code, _, _ := a.streamCreate.Call(uintptr(unsafe.Pointer(&handle)))
	if err := runtimeError("cudaStreamCreate", code); err != nil {
		return nil, err
	}
	return &Stream{handle: handle, device: device}, nil
}

// Synchronize waits for all work on the stream.
func (s *Stream) Synchronize() error {
	a, err := load()
	if err != nil {
		return err
	}
	code, _, _ := a.streamSynchronize.Call(s.handle)
	return runtimeError("cudaStreamSynchronize", code)
}

// Destroy releases the stream.
func (s *Stream) Destroy() error {
	a, err := load()
	if err != nil {
		return err
	}
	code, _, _ := a.streamDestroy.Call(s.handle)
	s.handle = 0
	return runtimeError("cudaStreamDestroy", code)
}

// Event is a CUDA event used for ordering and timing.
type Event struct {
	handle uintptr
}

// NewEvent creates an event with the given timing flag.
func NewEvent(timing bool) (*Event, error) {
	a, err := load()
	if err != nil {
		return nil, err
	}
	flags := uintptr(0)
	if !timing {
		flags = 2 // cudaEventDisableTiming
	}
	var handle uintptr
	code, _, _ := a.eventCreate.Call(uintptr(unsafe.Pointer(&handle)), flags)
	if err := runtimeError("cudaEventCreate", code); err != nil {
		return nil, err
	}
	return &Event{handle: handle}, nil
}

// Record marks the event on the stream, or on the calling thread's implicit
// stream when stream is nil. A later WaitEvent on another stream then orders its
// work after everything recorded before this point.
func (e *Event) Record(stream *Stream) error {
	if e == nil || e.handle == 0 {
		return fmt.Errorf("cuda: record needs a live event")
	}
	a, err := load()
	if err != nil {
		return err
	}
	streamHandle := currentStreamHandle()
	if stream != nil {
		streamHandle = stream.handle
	}
	code, _, _ := a.eventRecord.Call(e.handle, streamHandle)
	return runtimeError("cudaEventRecord", code)
}

// WaitOn makes stream wait for this event, or the default stream when stream is
// nil. WaitEvent on a Stream is the object form of the same call; the
// package-level nil form exists because the default stream has no Stream value.
func (e *Event) WaitOn(stream *Stream) error {
	if e == nil || e.handle == 0 {
		return fmt.Errorf("cuda: wait needs a live event")
	}
	streamHandle := uintptr(0)
	if stream != nil {
		streamHandle = stream.handle
	}
	a, err := load()
	if err != nil {
		return err
	}
	code, _, _ := a.streamWaitEvent.Call(streamHandle, e.handle, 0)
	return runtimeError("cudaStreamWaitEvent", code)
}

// WaitEvent makes everything the caller enqueues on this stream afterwards wait
// for event. It is how one stream consumes a value produced on another stream:
// record an event on the producer, then wait on it before enqueuing consumers.
func (s *Stream) WaitEvent(event *Event) error {
	if s == nil || s.handle == 0 {
		return fmt.Errorf("cuda: wait needs a live stream")
	}
	return event.WaitOn(s)
}

// Synchronize waits for the event.
func (e *Event) Synchronize() error {
	a, err := load()
	if err != nil {
		return err
	}
	code, _, _ := a.eventSynchronize.Call(e.handle)
	return runtimeError("cudaEventSynchronize", code)
}

// ElapsedTime returns the milliseconds between two recorded timing events.
func ElapsedTime(start, end *Event) (float32, error) {
	a, err := load()
	if err != nil {
		return 0, err
	}
	var milliseconds float32
	code, _, _ := a.eventElapsedTime.Call(uintptr(unsafe.Pointer(&milliseconds)), start.handle, end.handle)
	if err := runtimeError("cudaEventElapsedTime", code); err != nil {
		return 0, err
	}
	return milliseconds, nil
}

// Destroy releases the event.
func (e *Event) Destroy() error {
	a, err := load()
	if err != nil {
		return err
	}
	code, _, _ := a.eventDestroy.Call(e.handle)
	e.handle = 0
	return runtimeError("cudaEventDestroy", code)
}

// Blas is a cuBLAS handle. Operations are issued in column-major order, the
// native cuBLAS convention; use SgemmRowMajor for row-major inputs.
type Blas struct {
	handle uintptr
}

// NewBlas creates a cuBLAS handle.
func NewBlas() (*Blas, error) {
	a, err := load()
	if err != nil {
		return nil, err
	}
	var handle uintptr
	status, _, _ := a.cublasCreate.Call(uintptr(unsafe.Pointer(&handle)))
	if err := blasError("cublasCreate", status); err != nil {
		return nil, err
	}
	return &Blas{handle: handle}, nil
}

// SetStream binds the handle to a stream.
func (b *Blas) SetStream(stream *Stream) error {
	a, err := load()
	if err != nil {
		return err
	}
	handle := uintptr(0)
	if stream != nil {
		handle = stream.handle
	}
	status, _, _ := a.cublasSetStream.Call(b.handle, handle)
	return blasError("cublasSetStream", status)
}

// Destroy releases the handle.
func (b *Blas) Destroy() error {
	a, err := load()
	if err != nil {
		return err
	}
	status, _, _ := a.cublasDestroy.Call(b.handle)
	b.handle = 0
	return blasError("cublasDestroy", status)
}

// SgemmRowMajorNT computes c = alpha*a*b^T + beta*c for row-major float32
// matrices a [m,k], b [n,k] and c [m,n]. Leading dimensions must be at least
// the corresponding row width.
func (b *Blas) SgemmRowMajorNT(m, n, k int, alpha float32, a uintptr, lda int, bPtr uintptr, ldb int, beta float32, c uintptr, ldc int) error {
	aAPI, err := load()
	if err != nil {
		return err
	}
	// Column-major cublasSgemm with the weight operand transposed produces the
	// row-major product a * b^T.
	status, _, _ := aAPI.cublasSgemm.Call(
		b.handle,
		1, 0, // CUBLAS_OP_T, CUBLAS_OP_N
		uintptr(int32(n)), uintptr(int32(m)), uintptr(int32(k)),
		uintptr(unsafe.Pointer(&alpha)),
		bPtr, uintptr(int32(ldb)),
		a, uintptr(int32(lda)),
		uintptr(unsafe.Pointer(&beta)),
		c, uintptr(int32(ldc)),
	)
	return blasError("cublasSgemm", status)
}

// SgemmRowMajorTransposeA computes c = alpha*a^T*b + beta*c for row-major
// float32 matrices a [k,m], b [k,n] and c [m,n]. Leading dimensions must be at
// least the corresponding row width.
func (b *Blas) SgemmRowMajorTransposeA(m, n, k int, alpha float32, a uintptr, lda int, bPtr uintptr, ldb int, beta float32, c uintptr, ldc int) error {
	aAPI, err := load()
	if err != nil {
		return err
	}
	status, _, _ := aAPI.cublasSgemm.Call(
		b.handle,
		0, 1, // CUBLAS_OP_N, CUBLAS_OP_T
		uintptr(int32(n)), uintptr(int32(m)), uintptr(int32(k)),
		uintptr(unsafe.Pointer(&alpha)),
		bPtr, uintptr(int32(ldb)),
		a, uintptr(int32(lda)),
		uintptr(unsafe.Pointer(&beta)),
		c, uintptr(int32(ldc)),
	)
	return blasError("cublasSgemm", status)
}

// SgemmRowMajor computes c = alpha*a*b + beta*c for row-major float32 matrices
// a [m,k], b [k,n] and c [m,n]. Leading dimensions must be at least the
// corresponding row width.
func (b *Blas) SgemmRowMajor(m, n, k int, alpha float32, a uintptr, lda int, bPtr uintptr, ldb int, beta float32, c uintptr, ldc int) error {
	aAPI, err := load()
	if err != nil {
		return err
	}
	// cublasSgemm is column-major. Passing the operands swapped computes the
	// row-major product with the same memory.
	status, _, _ := aAPI.cublasSgemm.Call(
		b.handle,
		0, 0, // CUBLAS_OP_N
		uintptr(int32(n)), uintptr(int32(m)), uintptr(int32(k)),
		uintptr(unsafe.Pointer(&alpha)),
		bPtr, uintptr(int32(ldb)),
		a, uintptr(int32(lda)),
		uintptr(unsafe.Pointer(&beta)),
		c, uintptr(int32(ldc)),
	)
	return blasError("cublasSgemm", status)
}

// SgemmRowMajorStridedBatched computes a batch of row-major matrix products.
// Strides count float32 elements; a zero stride broadcasts one matrix.
func (b *Blas) SgemmRowMajorStridedBatched(m, n, k int, transA, transB bool, alpha float32, a uintptr, strideA int64, bPtr uintptr, strideB int64, beta float32, c uintptr, strideC int64, batch int) error {
	api, err := load()
	if err != nil {
		return err
	}
	opB, opA := uintptr(0), uintptr(0)
	lda, ldb := n, k
	if transB {
		opB = 1
		lda = k
	}
	if transA {
		opA = 1
		ldb = m
	}
	status, _, _ := api.cublasSgemmStridedBatched.Call(
		b.handle, opB, opA, uintptr(int32(n)), uintptr(int32(m)), uintptr(int32(k)),
		uintptr(unsafe.Pointer(&alpha)), bPtr, uintptr(int32(lda)), uintptr(strideB),
		a, uintptr(int32(ldb)), uintptr(strideA), uintptr(unsafe.Pointer(&beta)),
		c, uintptr(int32(n)), uintptr(strideC), uintptr(int32(batch)),
	)
	return blasError("cublasSgemmStridedBatched", status)
}

// GemmRowMajorBF16 accepts BF16 A/B and writes FP32 C with FP32 accumulation.
func (b *Blas) GemmRowMajorBF16(m, n, k int, transA, transB bool, alpha float32, a uintptr, bPtr uintptr, beta float32, c uintptr) error {
	api, err := load()
	if err != nil {
		return err
	}
	if api.cublasGemmEx == nil {
		return fmt.Errorf("cuda: cublasGemmEx unavailable")
	}
	opB, opA := uintptr(0), uintptr(0)
	lda, ldb := n, k
	if transB {
		opB = 1
		lda = k
	}
	if transA {
		opA = 1
		ldb = m
	}
	status, _, _ := api.cublasGemmEx.Call(b.handle, opB, opA, uintptr(int32(n)), uintptr(int32(m)), uintptr(int32(k)), uintptr(unsafe.Pointer(&alpha)), bPtr, 14, uintptr(int32(lda)), a, 14, uintptr(int32(ldb)), uintptr(unsafe.Pointer(&beta)), c, 0, uintptr(int32(n)), 68, uintptr(^uint(0)))
	return blasError("cublasGemmEx", status)
}

// GemmRowMajorStridedBF16 applies the same computation to regular batches.
func (b *Blas) GemmRowMajorStridedBF16(m, n, k int, transA, transB bool, alpha float32, a uintptr, strideA int64, bPtr uintptr, strideB int64, beta float32, c uintptr, strideC int64, batch int) error {
	api, err := load()
	if err != nil {
		return err
	}
	if api.cublasGemmStridedBatchedEx == nil {
		return fmt.Errorf("cuda: cublasGemmStridedBatchedEx unavailable")
	}
	opB, opA := uintptr(0), uintptr(0)
	lda, ldb := n, k
	if transB {
		opB = 1
		lda = k
	}
	if transA {
		opA = 1
		ldb = m
	}
	status, _, _ := api.cublasGemmStridedBatchedEx.Call(b.handle, opB, opA, uintptr(int32(n)), uintptr(int32(m)), uintptr(int32(k)), uintptr(unsafe.Pointer(&alpha)), bPtr, 14, uintptr(int32(lda)), uintptr(strideB), a, 14, uintptr(int32(ldb)), uintptr(strideA), uintptr(unsafe.Pointer(&beta)), c, 0, uintptr(int32(n)), uintptr(strideC), uintptr(int32(batch)), 68, uintptr(^uint(0)))
	return blasError("cublasGemmStridedBatchedEx", status)
}
