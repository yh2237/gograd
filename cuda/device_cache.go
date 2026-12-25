package cuda

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// DeviceCache lazily builds context-owned resources once per CUDA device.
// Callers launching device work keep their OS thread pinned across lookup and
// use, as they do for other current-device CUDA operations.
type DeviceCache[T any] struct {
	mu      sync.RWMutex
	entries map[int]*deviceCacheEntry[T]
	last    atomic.Pointer[cachedDevice[T]]
}

type cachedDevice[T any] struct {
	device int
	entry  *deviceCacheEntry[T]
}

type deviceCacheEntry[T any] struct {
	once  sync.Once
	done  atomic.Bool
	value T
	err   error
}

func (c *DeviceCache[T]) ready(device int) *deviceCacheEntry[T] {
	if last := c.last.Load(); last != nil && last.device == device {
		if last.entry.done.Load() {
			return last.entry
		}
	}
	c.mu.RLock()
	entry := c.entries[device]
	c.mu.RUnlock()
	if entry != nil && entry.done.Load() {
		c.last.Store(&cachedDevice[T]{device: device, entry: entry})
		return entry
	}
	return nil
}

// Lookup returns the already-built value for the current device.
func (c *DeviceCache[T]) Lookup() (value T, ok bool, err error) {
	device, err := CurrentDevice()
	if err != nil {
		return value, true, err
	}
	if entry := c.ready(device); entry != nil {
		return entry.value, true, nil
	}
	return value, false, nil
}

func (c *DeviceCache[T]) Get(build func() (T, error)) (T, error) {
	device, err := CurrentDevice()
	if err != nil {
		var zero T
		return zero, err
	}
	if entry := c.ready(device); entry != nil {
		return entry.value, entry.err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	device, err = CurrentDevice()
	if err != nil {
		var zero T
		return zero, err
	}
	c.mu.Lock()
	if c.entries == nil {
		c.entries = make(map[int]*deviceCacheEntry[T])
	}
	entry := c.entries[device]
	if entry == nil {
		entry = &deviceCacheEntry[T]{}
		c.entries[device] = entry
	}
	c.mu.Unlock()
	entry.once.Do(func() {
		entry.value, entry.err = build()
		entry.done.Store(true)
	})
	if entry.done.Load() {
		c.last.Store(&cachedDevice[T]{device: device, entry: entry})
	}
	return entry.value, entry.err
}

// KernelCache owns one compiled module and its named functions per device.
type KernelCache struct {
	devices DeviceCache[map[string]*Kernel]
}

func (c *KernelCache) Get(source string, names ...string) (map[string]*Kernel, error) {
	if functions, ok, err := c.devices.Lookup(); ok {
		return functions, err
	}
	return c.devices.Get(func() (map[string]*Kernel, error) {
		program, err := Compile(source)
		if err != nil {
			return nil, err
		}
		functions := make(map[string]*Kernel, len(names))
		for _, name := range names {
			function, err := program.Function(name)
			if err != nil {
				_ = program.Close()
				return nil, err
			}
			functions[name] = function
		}
		// Kernels retain the module handle; successful modules live with the cache.
		return functions, nil
	})
}
