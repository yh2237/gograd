//go:build windows && amd64

package directml

import (
	"fmt"
	"unsafe"
)

// Layouts and COM slots follow Windows SDK d3d12.h, dxgi.h and DirectML.h.
// In particular, COM methods returning structs use a hidden result pointer
// immediately after this, even for an eight-byte descriptor handle.
type adapterDesc struct {
	Name                             [128]uint16
	Vendor, Device, Subsys, Revision uint32
	Video, System, Shared            uint64
	LUID                             uint64
	Flags                            uint32
}
type queueDesc struct {
	Type        uint32
	Priority    int32
	Flags, Node uint32
}
type heapProperties struct{ Type, CPUPage, MemoryPool, CreationNode, VisibleNode uint32 }
type resourceDesc struct {
	Dimension                                         uint32
	Alignment, Width                                  uint64
	Height                                            uint32
	Depth, Mips                                       uint16
	Format, SampleCount, SampleQuality, Layout, Flags uint32
}
type resourceBarrier struct {
	Type, Flags                         uint32
	Resource                            *object
	Subresource, Before, After, Padding uint32
}
type descriptorHeapDesc struct{ Type, Count, Flags, Node uint32 }
type memoryRange struct{ Begin, End uintptr }
type resourceAllocationInfo struct{ Size, Alignment uint64 }
type tensorDesc struct {
	Type uint32
	Desc *bufferTensorDesc
}
type bufferTensorDesc struct {
	DataType, Flags, Dimensions uint32
	Sizes, Strides              *uint32
	Bytes                       uint64
	Alignment                   uint32
}
type operatorDesc struct {
	Type uint32
	Desc unsafe.Pointer
}
type binaryDesc struct{ A, B, Out *tensorDesc }
type identityDesc struct {
	In, Out   *tensorDesc
	ScaleBias *scaleBias
}
type unaryDesc struct{ In, Out *tensorDesc }
type softplusDesc struct {
	In, Out   *tensorDesc
	Steepness float32
	_         uint32
}
type reduceDesc struct {
	Function  uint32
	_         uint32
	In, Out   *tensorDesc
	AxisCount uint32
	_         uint32
	Axes      *uint32
}
type avgPoolDesc struct {
	In, Out                           *tensorDesc
	Dimensions                        uint32
	_                                 uint32
	Strides, Window, StartPad, EndPad *uint32
	IncludePad                        uint32
	_                                 uint32
}
type maxPoolDesc struct {
	In, Out                           *tensorDesc
	Dimensions                        uint32
	_                                 uint32
	Strides, Window, StartPad, EndPad *uint32
}
type maxPool2Desc struct {
	In, Out, OutIndices                          *tensorDesc
	Dimensions                                   uint32
	_                                            uint32
	Strides, Window, StartPad, EndPad, Dilations *uint32
}
type batchNormDesc struct {
	In, Mean, Variance, Scale, Bias, Out *tensorDesc
	Spatial                              uint32
	Epsilon                              float32
	Fused                                *operatorDesc
}
type normDesc struct {
	In, Scale, Bias, Out            *tensorDesc
	CrossChannel, NormalizeVariance uint32
	Epsilon                         float32
	Fused                           *operatorDesc
}
type convDesc struct {
	In, Filter, Bias, Out                         *tensorDesc
	Mode, Direction, Dimensions                   uint32
	Strides, Dilations, Start, End, OutputPadding *uint32
	Groups                                        uint32
	Fused                                         *operatorDesc
}
type scaleBias struct{ Scale, Bias float32 }
type gemmDesc struct {
	A, B, C, Out   *tensorDesc
	TransA, TransB uint32
	Alpha, Beta    float32
	Fused          *operatorDesc
}

// bindingProperties mirrors DML_BINDING_PROPERTIES: a descriptor count
// followed by the temporary and persistent resource sizes.
type bindingProperties struct {
	Descriptors           uint32
	Temporary, Persistent uint64
}
type bindingTableDesc struct {
	Dispatchable *object
	CPU, GPU     uint64
	Count        uint32
}
type bufferBinding struct {
	Resource     *object
	Offset, Size uint64
}
type bindingDesc struct {
	Type uint32
	Desc *bufferBinding
}
type featureQuery struct {
	Count  uint32
	Levels *uint32
}

// id3d12Fence wraps the ID3D12Fence vtable slots used by the driver.
type id3d12Fence struct{ object *object }

func (f id3d12Fence) completedValue() uint64 { return uint64(call(f.object, 8)) }

func (f id3d12Fence) SetEventOnCompletion(value uint64, event uintptr) error {
	return hresult("SetEventOnCompletion", call(f.object, 9, uintptr(value), event))
}

func checkABI() error {
	for _, c := range []struct {
		name      string
		got, want uintptr
	}{
		{"GUID", unsafe.Sizeof(guid{}), 16}, {"adapter", unsafe.Sizeof(adapterDesc{}), 312},
		{"queue", unsafe.Sizeof(queueDesc{}), 16}, {"heap properties", unsafe.Sizeof(heapProperties{}), 20},
		{"resource", unsafe.Sizeof(resourceDesc{}), 56}, {"barrier", unsafe.Sizeof(resourceBarrier{}), 32},
		{"resource allocation info", unsafe.Sizeof(resourceAllocationInfo{}), 16},
		{"tensor", unsafe.Sizeof(tensorDesc{}), 16}, {"buffer tensor", unsafe.Sizeof(bufferTensorDesc{}), 48},
		{"operator", unsafe.Sizeof(operatorDesc{}), 16}, {"GEMM", unsafe.Sizeof(gemmDesc{}), 56},
		{"normalization", unsafe.Sizeof(normDesc{}), 56}, {"convolution", unsafe.Sizeof(convDesc{}), 104},
		{"binding properties", unsafe.Sizeof(bindingProperties{}), 24}, {"binding table", unsafe.Sizeof(bindingTableDesc{}), 32},
		{"buffer binding", unsafe.Sizeof(bufferBinding{}), 24}, {"binding", unsafe.Sizeof(bindingDesc{}), 16},
		{"feature query", unsafe.Sizeof(featureQuery{}), 16},
		{"identity", unsafe.Sizeof(identityDesc{}), 24}, {"binary", unsafe.Sizeof(binaryDesc{}), 24},
		{"unary", unsafe.Sizeof(unaryDesc{}), 16}, {"compute pipeline state", unsafe.Sizeof(computePipelineDesc{}), 56},
		{"softplus", unsafe.Sizeof(softplusDesc{}), 24},
		{"reduce", unsafe.Sizeof(reduceDesc{}), 40}, {"average pooling", unsafe.Sizeof(avgPoolDesc{}), 64},
		{"max pooling", unsafe.Sizeof(maxPoolDesc{}), 56}, {"max pooling 2", unsafe.Sizeof(maxPool2Desc{}), 72},
		{"batch normalization", unsafe.Sizeof(batchNormDesc{}), 64},
	} {
		if c.got != c.want {
			return fmt.Errorf("directml: ABI mismatch for %s: %d != %d", c.name, c.got, c.want)
		}
	}
	return nil
}
