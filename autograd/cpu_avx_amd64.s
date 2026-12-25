//go:build amd64

#include "textflag.h"

DATA fInvLn2<>(SB)/4, $0x3fb8aa3b    // 1.44269504
GLOBL fInvLn2<>(SB), RODATA|NOPTR, $4

DATA fLn2Hi<>(SB)/4, $0x3f317200     // 0.693145751953125
GLOBL fLn2Hi<>(SB), RODATA|NOPTR, $4

DATA fLn2Lo<>(SB)/4, $0x35bfbe8e     // 1.428606765330187e-06
GLOBL fLn2Lo<>(SB), RODATA|NOPTR, $4

DATA fExpMin<>(SB)/4, $0xc2aeac50    // -87.336548
GLOBL fExpMin<>(SB), RODATA|NOPTR, $4

DATA fExpMax<>(SB)/4, $0x42b17218    // 88.722839
GLOBL fExpMax<>(SB), RODATA|NOPTR, $4

DATA fPosInf<>(SB)/4, $0x7f800000    // +Inf
GLOBL fPosInf<>(SB), RODATA|NOPTR, $4

DATA fNegTwo<>(SB)/4, $0xc0000000    // -2.0
GLOBL fNegTwo<>(SB), RODATA|NOPTR, $4

DATA fOne<>(SB)/4, $0x3f800000       // 1.0
GLOBL fOne<>(SB), RODATA|NOPTR, $4

DATA fHalf<>(SB)/4, $0x3f000000      // 0.5
GLOBL fHalf<>(SB), RODATA|NOPTR, $4

DATA fNegHalf<>(SB)/4, $0xbf000000   // -0.5
GLOBL fNegHalf<>(SB), RODATA|NOPTR, $4

DATA fExpC3<>(SB)/4, $0x3e2aaaab     // 1/6
GLOBL fExpC3<>(SB), RODATA|NOPTR, $4

DATA fExpC4<>(SB)/4, $0x3d2aaaab     // 1/24
GLOBL fExpC4<>(SB), RODATA|NOPTR, $4

DATA fExpC5<>(SB)/4, $0x3c088889     // 1/120
GLOBL fExpC5<>(SB), RODATA|NOPTR, $4

DATA fExpC6<>(SB)/4, $0x3ab60b61     // 1/720
GLOBL fExpC6<>(SB), RODATA|NOPTR, $4

DATA i127<>(SB)/4, $127
GLOBL i127<>(SB), RODATA|NOPTR, $4

DATA fAbsMask<>(SB)/4, $0x7fffffff
GLOBL fAbsMask<>(SB), RODATA|NOPTR, $4

DATA fSignMask<>(SB)/4, $0x80000000
GLOBL fSignMask<>(SB), RODATA|NOPTR, $4

DATA fInvSqrt2<>(SB)/4, $0x3f3504f3  // 0.70710678
GLOBL fInvSqrt2<>(SB), RODATA|NOPTR, $4

DATA fInvSqrt2Pi<>(SB)/4, $0x3ecc422a // 0.39894228
GLOBL fInvSqrt2Pi<>(SB), RODATA|NOPTR, $4

DATA fTen<>(SB)/4, $0x41200000       // 10.0
GLOBL fTen<>(SB), RODATA|NOPTR, $4

DATA fNegTen<>(SB)/4, $0xc1200000    // -10.0
GLOBL fNegTen<>(SB), RODATA|NOPTR, $4

DATA fErfP<>(SB)/4, $0x3ea7ba05      // 0.3275911
GLOBL fErfP<>(SB), RODATA|NOPTR, $4

DATA fErfA1<>(SB)/4, $0x3e827906     // 0.254829592
GLOBL fErfA1<>(SB), RODATA|NOPTR, $4

DATA fErfA2<>(SB)/4, $0xbe91a98e     // -0.284496736
GLOBL fErfA2<>(SB), RODATA|NOPTR, $4

DATA fErfA3<>(SB)/4, $0x3fb5f0e3     // 1.421413741
GLOBL fErfA3<>(SB), RODATA|NOPTR, $4

DATA fErfA4<>(SB)/4, $0xbfba00e3     // -1.453152027
GLOBL fErfA4<>(SB), RODATA|NOPTR, $4

DATA fErfA5<>(SB)/4, $0x3f87dc22     // 1.061405429
GLOBL fErfA5<>(SB), RODATA|NOPTR, $4

DATA fSqrt2OverPi<>(SB)/4, $0x3f4c422a // 0.79788456
GLOBL fSqrt2OverPi<>(SB), RODATA|NOPTR, $4

DATA fGeluCoeff<>(SB)/4, $0x3d372713   // 0.044715
GLOBL fGeluCoeff<>(SB), RODATA|NOPTR, $4

DATA fGelu3Coeff<>(SB)/4, $0x3e097539  // 0.134145
GLOBL fGelu3Coeff<>(SB), RODATA|NOPTR, $4

DATA iDropMul1<>(SB)/4, $0x7feb352d
GLOBL iDropMul1<>(SB), RODATA|NOPTR, $4

DATA iDropMul2<>(SB)/4, $0x846ca68b
GLOBL iDropMul2<>(SB), RODATA|NOPTR, $4

DATA iEight<>(SB)/4, $8
GLOBL iEight<>(SB), RODATA|NOPTR, $4

DATA iNibbleMask<>(SB)/4, $0x0f
GLOBL iNibbleMask<>(SB), RODATA|NOPTR, $4

DATA iStep07<>(SB)/4, $0
DATA iStep07<>+4(SB)/4, $1
DATA iStep07<>+8(SB)/4, $2
DATA iStep07<>+12(SB)/4, $3
DATA iStep07<>+16(SB)/4, $4
DATA iStep07<>+20(SB)/4, $5
DATA iStep07<>+24(SB)/4, $6
DATA iStep07<>+28(SB)/4, $7
GLOBL iStep07<>(SB), RODATA|NOPTR, $32

DATA fExpC6Vec<>(SB)/4, $0x3ab60b61
DATA fExpC6Vec<>+4(SB)/4, $0x3ab60b61
DATA fExpC6Vec<>+8(SB)/4, $0x3ab60b61
DATA fExpC6Vec<>+12(SB)/4, $0x3ab60b61
DATA fExpC6Vec<>+16(SB)/4, $0x3ab60b61
DATA fExpC6Vec<>+20(SB)/4, $0x3ab60b61
DATA fExpC6Vec<>+24(SB)/4, $0x3ab60b61
DATA fExpC6Vec<>+28(SB)/4, $0x3ab60b61
GLOBL fExpC6Vec<>(SB), RODATA|NOPTR, $32

DATA fExpC5Vec<>(SB)/4, $0x3c088889
DATA fExpC5Vec<>+4(SB)/4, $0x3c088889
DATA fExpC5Vec<>+8(SB)/4, $0x3c088889
DATA fExpC5Vec<>+12(SB)/4, $0x3c088889
DATA fExpC5Vec<>+16(SB)/4, $0x3c088889
DATA fExpC5Vec<>+20(SB)/4, $0x3c088889
DATA fExpC5Vec<>+24(SB)/4, $0x3c088889
DATA fExpC5Vec<>+28(SB)/4, $0x3c088889
GLOBL fExpC5Vec<>(SB), RODATA|NOPTR, $32

DATA fExpC4Vec<>(SB)/4, $0x3d2aaaab
DATA fExpC4Vec<>+4(SB)/4, $0x3d2aaaab
DATA fExpC4Vec<>+8(SB)/4, $0x3d2aaaab
DATA fExpC4Vec<>+12(SB)/4, $0x3d2aaaab
DATA fExpC4Vec<>+16(SB)/4, $0x3d2aaaab
DATA fExpC4Vec<>+20(SB)/4, $0x3d2aaaab
DATA fExpC4Vec<>+24(SB)/4, $0x3d2aaaab
DATA fExpC4Vec<>+28(SB)/4, $0x3d2aaaab
GLOBL fExpC4Vec<>(SB), RODATA|NOPTR, $32

DATA fExpC3Vec<>(SB)/4, $0x3e2aaaab
DATA fExpC3Vec<>+4(SB)/4, $0x3e2aaaab
DATA fExpC3Vec<>+8(SB)/4, $0x3e2aaaab
DATA fExpC3Vec<>+12(SB)/4, $0x3e2aaaab
DATA fExpC3Vec<>+16(SB)/4, $0x3e2aaaab
DATA fExpC3Vec<>+20(SB)/4, $0x3e2aaaab
DATA fExpC3Vec<>+24(SB)/4, $0x3e2aaaab
DATA fExpC3Vec<>+28(SB)/4, $0x3e2aaaab
GLOBL fExpC3Vec<>(SB), RODATA|NOPTR, $32

DATA fThree<>(SB)/4, $0x40400000      // 3.0
GLOBL fThree<>(SB), RODATA|NOPTR, $4

DATA fSix<>(SB)/4, $0x40c00000        // 6.0
GLOBL fSix<>(SB), RODATA|NOPTR, $4

DATA fInv6<>(SB)/4, $0x3e2aaaab       // 1/6
GLOBL fInv6<>(SB), RODATA|NOPTR, $4

DATA fHalfVec<>(SB)/4, $0x3f000000
DATA fHalfVec<>+4(SB)/4, $0x3f000000
DATA fHalfVec<>+8(SB)/4, $0x3f000000
DATA fHalfVec<>+12(SB)/4, $0x3f000000
DATA fHalfVec<>+16(SB)/4, $0x3f000000
DATA fHalfVec<>+20(SB)/4, $0x3f000000
DATA fHalfVec<>+24(SB)/4, $0x3f000000
DATA fHalfVec<>+28(SB)/4, $0x3f000000
GLOBL fHalfVec<>(SB), RODATA|NOPTR, $32

DATA fTwoVec<>(SB)/4, $0x40000000
DATA fTwoVec<>+4(SB)/4, $0x40000000
DATA fTwoVec<>+8(SB)/4, $0x40000000
DATA fTwoVec<>+12(SB)/4, $0x40000000
DATA fTwoVec<>+16(SB)/4, $0x40000000
DATA fTwoVec<>+20(SB)/4, $0x40000000
DATA fTwoVec<>+24(SB)/4, $0x40000000
DATA fTwoVec<>+28(SB)/4, $0x40000000
GLOBL fTwoVec<>(SB), RODATA|NOPTR, $32

DATA fAbsMaskVec<>(SB)/4, $0x7fffffff
DATA fAbsMaskVec<>+4(SB)/4, $0x7fffffff
DATA fAbsMaskVec<>+8(SB)/4, $0x7fffffff
DATA fAbsMaskVec<>+12(SB)/4, $0x7fffffff
DATA fAbsMaskVec<>+16(SB)/4, $0x7fffffff
DATA fAbsMaskVec<>+20(SB)/4, $0x7fffffff
DATA fAbsMaskVec<>+24(SB)/4, $0x7fffffff
DATA fAbsMaskVec<>+28(SB)/4, $0x7fffffff
GLOBL fAbsMaskVec<>(SB), RODATA|NOPTR, $32

DATA fLog1pC11Vec<>(SB)/4, $0x3dba2e8c
DATA fLog1pC11Vec<>+4(SB)/4, $0x3dba2e8c
DATA fLog1pC11Vec<>+8(SB)/4, $0x3dba2e8c
DATA fLog1pC11Vec<>+12(SB)/4, $0x3dba2e8c
DATA fLog1pC11Vec<>+16(SB)/4, $0x3dba2e8c
DATA fLog1pC11Vec<>+20(SB)/4, $0x3dba2e8c
DATA fLog1pC11Vec<>+24(SB)/4, $0x3dba2e8c
DATA fLog1pC11Vec<>+28(SB)/4, $0x3dba2e8c
GLOBL fLog1pC11Vec<>(SB), RODATA|NOPTR, $32

DATA fLog1pC9Vec<>(SB)/4, $0x3de38e39
DATA fLog1pC9Vec<>+4(SB)/4, $0x3de38e39
DATA fLog1pC9Vec<>+8(SB)/4, $0x3de38e39
DATA fLog1pC9Vec<>+12(SB)/4, $0x3de38e39
DATA fLog1pC9Vec<>+16(SB)/4, $0x3de38e39
DATA fLog1pC9Vec<>+20(SB)/4, $0x3de38e39
DATA fLog1pC9Vec<>+24(SB)/4, $0x3de38e39
DATA fLog1pC9Vec<>+28(SB)/4, $0x3de38e39
GLOBL fLog1pC9Vec<>(SB), RODATA|NOPTR, $32

DATA fLog1pC7Vec<>(SB)/4, $0x3e124925
DATA fLog1pC7Vec<>+4(SB)/4, $0x3e124925
DATA fLog1pC7Vec<>+8(SB)/4, $0x3e124925
DATA fLog1pC7Vec<>+12(SB)/4, $0x3e124925
DATA fLog1pC7Vec<>+16(SB)/4, $0x3e124925
DATA fLog1pC7Vec<>+20(SB)/4, $0x3e124925
DATA fLog1pC7Vec<>+24(SB)/4, $0x3e124925
DATA fLog1pC7Vec<>+28(SB)/4, $0x3e124925
GLOBL fLog1pC7Vec<>(SB), RODATA|NOPTR, $32

DATA fLog1pC5Vec<>(SB)/4, $0x3e4ccccd
DATA fLog1pC5Vec<>+4(SB)/4, $0x3e4ccccd
DATA fLog1pC5Vec<>+8(SB)/4, $0x3e4ccccd
DATA fLog1pC5Vec<>+12(SB)/4, $0x3e4ccccd
DATA fLog1pC5Vec<>+16(SB)/4, $0x3e4ccccd
DATA fLog1pC5Vec<>+20(SB)/4, $0x3e4ccccd
DATA fLog1pC5Vec<>+24(SB)/4, $0x3e4ccccd
DATA fLog1pC5Vec<>+28(SB)/4, $0x3e4ccccd
GLOBL fLog1pC5Vec<>(SB), RODATA|NOPTR, $32

DATA fLog1pC3Vec<>(SB)/4, $0x3eaaaaab
DATA fLog1pC3Vec<>+4(SB)/4, $0x3eaaaaab
DATA fLog1pC3Vec<>+8(SB)/4, $0x3eaaaaab
DATA fLog1pC3Vec<>+12(SB)/4, $0x3eaaaaab
DATA fLog1pC3Vec<>+16(SB)/4, $0x3eaaaaab
DATA fLog1pC3Vec<>+20(SB)/4, $0x3eaaaaab
DATA fLog1pC3Vec<>+24(SB)/4, $0x3eaaaaab
DATA fLog1pC3Vec<>+28(SB)/4, $0x3eaaaaab
GLOBL fLog1pC3Vec<>(SB), RODATA|NOPTR, $32

// Constants for unary math kernels.
DATA fPow2_24<>(SB)/4, $0x4b800000
GLOBL fPow2_24<>(SB), RODATA|NOPTR, $4

DATA fSqrt2<>(SB)/4, $0x3fb504f3
GLOBL fSqrt2<>(SB), RODATA|NOPTR, $4

DATA fMinNormal<>(SB)/4, $0x00800000
GLOBL fMinNormal<>(SB), RODATA|NOPTR, $4

DATA fNegInf<>(SB)/4, $0xff800000
GLOBL fNegInf<>(SB), RODATA|NOPTR, $4

DATA fNaN<>(SB)/4, $0x7fc00000
GLOBL fNaN<>(SB), RODATA|NOPTR, $4

DATA i24<>(SB)/4, $24
GLOBL i24<>(SB), RODATA|NOPTR, $4

DATA iMantMask<>(SB)/4, $0x007fffff
GLOBL iMantMask<>(SB), RODATA|NOPTR, $4

DATA iOneBits<>(SB)/4, $0x3f800000
GLOBL iOneBits<>(SB), RODATA|NOPTR, $4

DATA fQuarter<>(SB)/4, $0x3e800000
GLOBL fQuarter<>(SB), RODATA|NOPTR, $4

DATA fTwo<>(SB)/4, $0x40000000
GLOBL fTwo<>(SB), RODATA|NOPTR, $4

DATA fInvPio2<>(SB)/4, $0x3f22f983
GLOBL fInvPio2<>(SB), RODATA|NOPTR, $4

DATA fPio2_1<>(SB)/4, $0x3fc90fdb
GLOBL fPio2_1<>(SB), RODATA|NOPTR, $4

DATA fPio2_2<>(SB)/4, $0xb33bbd2e
GLOBL fPio2_2<>(SB), RODATA|NOPTR, $4

DATA fPio2_3<>(SB)/4, $0xa7000000
GLOBL fPio2_3<>(SB), RODATA|NOPTR, $4

DATA fTenThousand<>(SB)/4, $0x461c4000
GLOBL fTenThousand<>(SB), RODATA|NOPTR, $4

DATA fTwoOverSqrtPi<>(SB)/4, $0x3f906ebb
GLOBL fTwoOverSqrtPi<>(SB), RODATA|NOPTR, $4

DATA fOneVec<>(SB)/4, $0x3f800000
DATA fOneVec<>+4(SB)/4, $0x3f800000
DATA fOneVec<>+8(SB)/4, $0x3f800000
DATA fOneVec<>+12(SB)/4, $0x3f800000
DATA fOneVec<>+16(SB)/4, $0x3f800000
DATA fOneVec<>+20(SB)/4, $0x3f800000
DATA fOneVec<>+24(SB)/4, $0x3f800000
DATA fOneVec<>+28(SB)/4, $0x3f800000
GLOBL fOneVec<>(SB), RODATA|NOPTR, $32

DATA fSinC1Vec<>(SB)/4, $0xb94ca1f9
DATA fSinC1Vec<>+4(SB)/4, $0xb94ca1f9
DATA fSinC1Vec<>+8(SB)/4, $0xb94ca1f9
DATA fSinC1Vec<>+12(SB)/4, $0xb94ca1f9
DATA fSinC1Vec<>+16(SB)/4, $0xb94ca1f9
DATA fSinC1Vec<>+20(SB)/4, $0xb94ca1f9
DATA fSinC1Vec<>+24(SB)/4, $0xb94ca1f9
DATA fSinC1Vec<>+28(SB)/4, $0xb94ca1f9
GLOBL fSinC1Vec<>(SB), RODATA|NOPTR, $32

DATA fSinC2Vec<>(SB)/4, $0x3c08839e
DATA fSinC2Vec<>+4(SB)/4, $0x3c08839e
DATA fSinC2Vec<>+8(SB)/4, $0x3c08839e
DATA fSinC2Vec<>+12(SB)/4, $0x3c08839e
DATA fSinC2Vec<>+16(SB)/4, $0x3c08839e
DATA fSinC2Vec<>+20(SB)/4, $0x3c08839e
DATA fSinC2Vec<>+24(SB)/4, $0x3c08839e
DATA fSinC2Vec<>+28(SB)/4, $0x3c08839e
GLOBL fSinC2Vec<>(SB), RODATA|NOPTR, $32

DATA fSinC3Vec<>(SB)/4, $0xbe2aaaa3
DATA fSinC3Vec<>+4(SB)/4, $0xbe2aaaa3
DATA fSinC3Vec<>+8(SB)/4, $0xbe2aaaa3
DATA fSinC3Vec<>+12(SB)/4, $0xbe2aaaa3
DATA fSinC3Vec<>+16(SB)/4, $0xbe2aaaa3
DATA fSinC3Vec<>+20(SB)/4, $0xbe2aaaa3
DATA fSinC3Vec<>+24(SB)/4, $0xbe2aaaa3
DATA fSinC3Vec<>+28(SB)/4, $0xbe2aaaa3
GLOBL fSinC3Vec<>(SB), RODATA|NOPTR, $32

DATA fCosC1Vec<>(SB)/4, $0x37ccf5ce
DATA fCosC1Vec<>+4(SB)/4, $0x37ccf5ce
DATA fCosC1Vec<>+8(SB)/4, $0x37ccf5ce
DATA fCosC1Vec<>+12(SB)/4, $0x37ccf5ce
DATA fCosC1Vec<>+16(SB)/4, $0x37ccf5ce
DATA fCosC1Vec<>+20(SB)/4, $0x37ccf5ce
DATA fCosC1Vec<>+24(SB)/4, $0x37ccf5ce
DATA fCosC1Vec<>+28(SB)/4, $0x37ccf5ce
GLOBL fCosC1Vec<>(SB), RODATA|NOPTR, $32

DATA fCosC2Vec<>(SB)/4, $0xbab6061a
DATA fCosC2Vec<>+4(SB)/4, $0xbab6061a
DATA fCosC2Vec<>+8(SB)/4, $0xbab6061a
DATA fCosC2Vec<>+12(SB)/4, $0xbab6061a
DATA fCosC2Vec<>+16(SB)/4, $0xbab6061a
DATA fCosC2Vec<>+20(SB)/4, $0xbab6061a
DATA fCosC2Vec<>+24(SB)/4, $0xbab6061a
DATA fCosC2Vec<>+28(SB)/4, $0xbab6061a
GLOBL fCosC2Vec<>(SB), RODATA|NOPTR, $32

DATA fCosC3Vec<>(SB)/4, $0x3d2aaaa5
DATA fCosC3Vec<>+4(SB)/4, $0x3d2aaaa5
DATA fCosC3Vec<>+8(SB)/4, $0x3d2aaaa5
DATA fCosC3Vec<>+12(SB)/4, $0x3d2aaaa5
DATA fCosC3Vec<>+16(SB)/4, $0x3d2aaaa5
DATA fCosC3Vec<>+20(SB)/4, $0x3d2aaaa5
DATA fCosC3Vec<>+24(SB)/4, $0x3d2aaaa5
DATA fCosC3Vec<>+28(SB)/4, $0x3d2aaaa5
GLOBL fCosC3Vec<>(SB), RODATA|NOPTR, $32

DATA fInv7FactVec<>(SB)/4, $0x39500d01
DATA fInv7FactVec<>+4(SB)/4, $0x39500d01
DATA fInv7FactVec<>+8(SB)/4, $0x39500d01
DATA fInv7FactVec<>+12(SB)/4, $0x39500d01
DATA fInv7FactVec<>+16(SB)/4, $0x39500d01
DATA fInv7FactVec<>+20(SB)/4, $0x39500d01
DATA fInv7FactVec<>+24(SB)/4, $0x39500d01
DATA fInv7FactVec<>+28(SB)/4, $0x39500d01
GLOBL fInv7FactVec<>(SB), RODATA|NOPTR, $32

DATA fInv8FactVec<>(SB)/4, $0x37d00d01
DATA fInv8FactVec<>+4(SB)/4, $0x37d00d01
DATA fInv8FactVec<>+8(SB)/4, $0x37d00d01
DATA fInv8FactVec<>+12(SB)/4, $0x37d00d01
DATA fInv8FactVec<>+16(SB)/4, $0x37d00d01
DATA fInv8FactVec<>+20(SB)/4, $0x37d00d01
DATA fInv8FactVec<>+24(SB)/4, $0x37d00d01
DATA fInv8FactVec<>+28(SB)/4, $0x37d00d01
GLOBL fInv8FactVec<>(SB), RODATA|NOPTR, $32

DATA fInv9FactVec<>(SB)/4, $0x3638ef1d
DATA fInv9FactVec<>+4(SB)/4, $0x3638ef1d
DATA fInv9FactVec<>+8(SB)/4, $0x3638ef1d
DATA fInv9FactVec<>+12(SB)/4, $0x3638ef1d
DATA fInv9FactVec<>+16(SB)/4, $0x3638ef1d
DATA fInv9FactVec<>+20(SB)/4, $0x3638ef1d
DATA fInv9FactVec<>+24(SB)/4, $0x3638ef1d
DATA fInv9FactVec<>+28(SB)/4, $0x3638ef1d
GLOBL fInv9FactVec<>(SB), RODATA|NOPTR, $32

DATA fInv10FactVec<>(SB)/4, $0x3493f27e
DATA fInv10FactVec<>+4(SB)/4, $0x3493f27e
DATA fInv10FactVec<>+8(SB)/4, $0x3493f27e
DATA fInv10FactVec<>+12(SB)/4, $0x3493f27e
DATA fInv10FactVec<>+16(SB)/4, $0x3493f27e
DATA fInv10FactVec<>+20(SB)/4, $0x3493f27e
DATA fInv10FactVec<>+24(SB)/4, $0x3493f27e
DATA fInv10FactVec<>+28(SB)/4, $0x3493f27e
GLOBL fInv10FactVec<>(SB), RODATA|NOPTR, $32

TEXT ·hasAVX2FMA(SB), NOSPLIT, $0-1
	MOVL $1, AX
	CPUID
	MOVL CX, R8
	ANDL $(1<<12 | 1<<27 | 1<<28), R8
	CMPL R8, $(1<<12 | 1<<27 | 1<<28)
	JNE noavx
	XORL CX, CX
	XGETBV
	ANDL $6, AX
	CMPL AX, $6
	JNE noavx
	MOVL $7, AX
	XORL CX, CX
	CPUID
	TESTL $(1<<5), BX
	JZ noavx
	MOVB $1, ret+0(FP)
	RET
noavx:
	MOVB $0, ret+0(FP)
	RET

// expSubMaxAVX computes dst[i] = exp(src[i] - maxVal) for 8*floor(n/8) elements
// and returns their partial sum. Caller handles any tail elements (< 8).
TEXT ·expSubMaxAVX(SB), NOSPLIT, $0-36
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	VBROADCASTSS maxVal+24(FP), Y15

	VXORPS Y0, Y0, Y0 // accumulator
	SHRQ $3, CX
	JZ exp_done

	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fOne<>(SB), Y12
	VBROADCASTSS fHalf<>(SB), Y13
	VPBROADCASTD i127<>(SB), Y14

exp_loop:
	VMOVUPS (SI), Y1
	VSUBPS Y15, Y1, Y1                // x = src - maxVal (<= 0)
	VCMPPS $5, Y11, Y1, Y7            // mask: !(x < -87.336548), preserves NaN
	VMAXPS Y1, Y11, Y1                // clamp x (propagating NaN)

	VMULPS Y8, Y1, Y2                 // scaled = x * invLn2
	VROUNDPS $0, Y2, Y2               // kf = round(scaled)
	VCVTPS2DQ Y2, Y6                  // k = int32(kf)

	VFNMADD231PS Y9, Y2, Y1           // r = x - kf*ln2Hi
	VFNMADD231PS Y10, Y2, Y1          // r -= kf*ln2Lo

	// p = 1 + r*(1 + r*(0.5 + r*(c3 + r*(c4 + r*c5))))
	VBROADCASTSS fExpC5<>(SB), Y3
	VBROADCASTSS fExpC4<>(SB), Y4
	VBROADCASTSS fExpC3<>(SB), Y5
	VFMADD213PS Y4, Y1, Y3            // c5*r + c4
	VFMADD213PS Y5, Y1, Y3            // *r + c3
	VFMADD213PS Y13, Y1, Y3           // *r + 0.5
	VFMADD213PS Y12, Y1, Y3           // *r + 1.0
	VFMADD213PS Y12, Y1, Y3           // *r + 1.0

	VPADDD Y14, Y6, Y6                // k + 127
	VPSLLD $23, Y6, Y6                // 2^k
	VMULPS Y6, Y3, Y3                 // p * 2^k
	VANDPS Y7, Y3, Y3                 // zero underflowed lanes

	VMOVUPS Y3, (DI)
	VADDPS Y3, Y0, Y0

	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ exp_loop

exp_done:
	// Horizontal sum of Y0 -> X0
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, ret+32(FP)
	VZEROUPPER
	RET

// geluFwdAVX computes exact-form GELU (via A&S erf approximation) for 8*floor(n/8) elements.
TEXT ·geluFwdAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ geluf_done

	VBROADCASTSS fInvLn2<>(SB), Y10
	VBROADCASTSS fLn2Hi<>(SB), Y11
	VBROADCASTSS fLn2Lo<>(SB), Y12
	VBROADCASTSS fOne<>(SB), Y13
	VBROADCASTSS fHalf<>(SB), Y14
	VPBROADCASTD i127<>(SB), Y15

geluf_loop:
	VMOVUPS (SI), Y0                  // x
	// Clamp x to [-10, 10] for polynomial evaluation so -0.5*x^2 stays in [-50, 0].
	VBROADCASTSS fTen<>(SB), Y8
	VBROADCASTSS fNegTen<>(SB), Y9
	VMINPS Y0, Y8, Y1
	VMAXPS Y1, Y9, Y1                 // xc = clamp(x, -10, 10)

	// e = exp(-0.5 * xc^2)
	VMULPS Y1, Y1, Y2
	VBROADCASTSS fNegHalf<>(SB), Y3
	VMULPS Y3, Y2, Y2                 // z = -0.5 * xc^2 in [-50, 0]

	VMULPS Y10, Y2, Y3
	VROUNDPS $0, Y3, Y3               // kf
	VCVTPS2DQ Y3, Y6                  // k
	VFNMADD231PS Y11, Y3, Y2          // r
	VFNMADD231PS Y12, Y3, Y2

	VMOVUPS fExpC5Vec<>(SB), Y4
	VFMADD213PS fExpC4Vec<>(SB), Y2, Y4
	VFMADD213PS fExpC3Vec<>(SB), Y2, Y4
	VFMADD213PS Y14, Y2, Y4
	VFMADD213PS Y13, Y2, Y4
	VFMADD213PS Y13, Y2, Y4
	VPADDD Y15, Y6, Y6
	VPSLLD $23, Y6, Y6
	VMULPS Y6, Y4, Y4                 // Y4 = e = exp(-0.5 * xc^2)

	// ax = |xc| * invSqrt2
	VBROADCASTSS fAbsMask<>(SB), Y5
	VANDPS Y5, Y1, Y2                 // |xc|
	VBROADCASTSS fInvSqrt2<>(SB), Y6
	VMULPS Y6, Y2, Y2                 // ax

	// t = 1 / (1 + p*ax)
	VBROADCASTSS fErfP<>(SB), Y3
	VFMADD213PS Y13, Y2, Y3           // 1 + p*ax
	VDIVPS Y3, Y13, Y3                // t

	// poly = ((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t * e
	VBROADCASTSS fErfA5<>(SB), Y5
	VBROADCASTSS fErfA4<>(SB), Y6
	VBROADCASTSS fErfA3<>(SB), Y7
	VFMADD213PS Y6, Y3, Y5
	VFMADD213PS Y7, Y3, Y5
	VBROADCASTSS fErfA2<>(SB), Y6
	VBROADCASTSS fErfA1<>(SB), Y7
	VFMADD213PS Y6, Y3, Y5
	VFMADD213PS Y7, Y3, Y5
	VMULPS Y3, Y5, Y5
	VMULPS Y4, Y5, Y5
	VSUBPS Y5, Y13, Y5                // 1 - poly

	// Apply sign of xc -> erf(xc/sqrt2)
	VBROADCASTSS fSignMask<>(SB), Y6
	VANDPS Y6, Y1, Y6                 // sign bit of xc
	VXORPS Y6, Y5, Y5                 // erf

	// y = 0.5 * xc * (1 + erf)
	VADDPS Y13, Y5, Y5
	VMULPS Y14, Y5, Y5
	VMULPS Y1, Y5, Y5

	// Handle saturation: x > 10 -> x, x < -10 -> 0
	VCMPPS $14, Y8, Y0, Y6            // mask: x > 10
	VBLENDVPS Y6, Y0, Y5, Y5
	VCMPPS $1, Y9, Y0, Y7             // mask: x < -10
	VXORPS Y2, Y2, Y2
	VBLENDVPS Y7, Y2, Y5, Y5

	VMOVUPS Y5, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ geluf_loop

geluf_done:
	VZEROUPPER
	RET

// geluBwdAVX accumulates dst[i] += grad[i] * dGELU(src[i]) for 8*floor(n/8) elements.
TEXT ·geluBwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ gelub_done

	VBROADCASTSS fInvLn2<>(SB), Y10
	VBROADCASTSS fLn2Hi<>(SB), Y11
	VBROADCASTSS fLn2Lo<>(SB), Y12
	VBROADCASTSS fOne<>(SB), Y13
	VBROADCASTSS fHalf<>(SB), Y14
	VPBROADCASTD i127<>(SB), Y15

gelub_loop:
	VMOVUPS (SI), Y0                  // x
	VBROADCASTSS fTen<>(SB), Y8
	VBROADCASTSS fNegTen<>(SB), Y9
	VMINPS Y0, Y8, Y1
	VMAXPS Y1, Y9, Y1                 // xc

	// e = exp(-0.5 * xc^2)
	VMULPS Y1, Y1, Y2
	VBROADCASTSS fNegHalf<>(SB), Y3
	VMULPS Y3, Y2, Y2

	VMULPS Y10, Y2, Y3
	VROUNDPS $0, Y3, Y3
	VCVTPS2DQ Y3, Y6
	VFNMADD231PS Y11, Y3, Y2
	VFNMADD231PS Y12, Y3, Y2

	VMOVUPS fExpC5Vec<>(SB), Y4
	VFMADD213PS fExpC4Vec<>(SB), Y2, Y4
	VFMADD213PS fExpC3Vec<>(SB), Y2, Y4
	VFMADD213PS Y14, Y2, Y4
	VFMADD213PS Y13, Y2, Y4
	VFMADD213PS Y13, Y2, Y4
	VPADDD Y15, Y6, Y6
	VPSLLD $23, Y6, Y6
	VMULPS Y6, Y4, Y4                 // Y4 = e = exp(-0.5 * xc^2)

	// ax = |xc| * invSqrt2
	VBROADCASTSS fAbsMask<>(SB), Y5
	VANDPS Y5, Y1, Y2
	VBROADCASTSS fInvSqrt2<>(SB), Y6
	VMULPS Y6, Y2, Y2

	// t = 1 / (1 + p*ax)
	VBROADCASTSS fErfP<>(SB), Y3
	VFMADD213PS Y13, Y2, Y3
	VDIVPS Y3, Y13, Y3

	VBROADCASTSS fErfA5<>(SB), Y5
	VBROADCASTSS fErfA4<>(SB), Y6
	VBROADCASTSS fErfA3<>(SB), Y7
	VFMADD213PS Y6, Y3, Y5
	VFMADD213PS Y7, Y3, Y5
	VBROADCASTSS fErfA2<>(SB), Y6
	VBROADCASTSS fErfA1<>(SB), Y7
	VFMADD213PS Y6, Y3, Y5
	VFMADD213PS Y7, Y3, Y5
	VMULPS Y3, Y5, Y5
	VMULPS Y4, Y5, Y5
	VSUBPS Y5, Y13, Y5

	VBROADCASTSS fSignMask<>(SB), Y6
	VANDPS Y6, Y1, Y6
	VXORPS Y6, Y5, Y5                 // erf

	// dgelu = 0.5*(1 + erf) + xc * e * invSqrt2Pi
	VADDPS Y13, Y5, Y5
	VMULPS Y14, Y5, Y5
	VBROADCASTSS fInvSqrt2Pi<>(SB), Y6
	VMULPS Y6, Y4, Y4
	VFMADD231PS Y4, Y1, Y5            // Y5 = dgelu

	// Saturation: x > 10 -> 1.0, x < -10 -> 0.0
	VCMPPS $14, Y8, Y0, Y6            // x > 10
	VBLENDVPS Y6, Y13, Y5, Y5
	VCMPPS $1, Y9, Y0, Y7             // x < -10
	VXORPS Y2, Y2, Y2
	VBLENDVPS Y7, Y2, Y5, Y5

	VMOVUPS (DX), Y3                  // grad
	VMOVUPS (DI), Y2                  // dst
	VFMADD231PS Y3, Y5, Y2            // dst += grad * dgelu
	VMOVUPS Y2, (DI)

	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ gelub_loop

gelub_done:
	VZEROUPPER
	RET

// addAVX: dst[i] = a[i] + b[i]
TEXT ·addAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ b+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ add_done
add_loop:
	VMOVUPS (SI), Y0
	VADDPS (DX), Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ add_loop
add_done:
	VZEROUPPER
	RET

// subAVX: dst[i] = a[i] - b[i]
TEXT ·subAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ b+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ sub_done
sub_loop:
	VMOVUPS (SI), Y0
	VSUBPS (DX), Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ sub_loop
sub_done:
	VZEROUPPER
	RET

// mulAVX: dst[i] = a[i] * b[i]
TEXT ·mulAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ b+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ mul_done
mul_loop:
	VMOVUPS (SI), Y0
	VMULPS (DX), Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ mul_loop
mul_done:
	VZEROUPPER
	RET

// divAVX: dst[i] = a[i] / b[i]
TEXT ·divAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ b+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ div_done
div_loop:
	VMOVUPS (SI), Y0
	VDIVPS (DX), Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ div_loop
div_done:
	VZEROUPPER
	RET

// addAccumAVX: dst[i] += src[i]
TEXT ·addAccumAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ addacc_done
addacc_loop:
	VMOVUPS (DI), Y0
	VADDPS (SI), Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ addacc_loop
addacc_done:
	VZEROUPPER
	RET

// subAccumAVX: dst[i] -= src[i]
TEXT ·subAccumAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ subacc_done
subacc_loop:
	VMOVUPS (DI), Y0
	VSUBPS (SI), Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ subacc_loop
subacc_done:
	VZEROUPPER
	RET

// mulAccumAVX: dst[i] += a[i] * b[i]
TEXT ·mulAccumAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ b+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ mulacc_done
mulacc_loop:
	VMOVUPS (DI), Y0
	VMOVUPS (SI), Y1
	VFMADD231PS (DX), Y1, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ mulacc_loop
mulacc_done:
	VZEROUPPER
	RET

// axpyAVX: dst[i] += alpha * src[i]
TEXT ·axpyAVX(SB), NOSPLIT, $0-28
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	VBROADCASTSS alpha+24(FP), Y1
	SHRQ $3, CX
	JZ axpy_done
axpy_loop:
	VMOVUPS (DI), Y0
	VFMADD231PS (SI), Y1, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ axpy_loop
axpy_done:
	VZEROUPPER
	RET

// scaleAVX: dst[i] = alpha * src[i]
TEXT ·scaleAVX(SB), NOSPLIT, $0-28
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	VBROADCASTSS alpha+24(FP), Y1
	SHRQ $3, CX
	JZ scale_done
scale_loop:
	VMULPS (SI), Y1, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ scale_loop
scale_done:
	VZEROUPPER
	RET

// addScalarAVX: dst[i] = src[i] + alpha
TEXT ·addScalarAVX(SB), NOSPLIT, $0-28
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	VBROADCASTSS alpha+24(FP), Y1
	SHRQ $3, CX
	JZ addsc_done
addsc_loop:
	VADDPS (SI), Y1, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ addsc_loop
addsc_done:
	VZEROUPPER
	RET

// affineAVX: dst[i] = src[i]*scale + shift
TEXT ·affineAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	VBROADCASTSS scale+24(FP), Y1
	VBROADCASTSS shift+28(FP), Y2
	SHRQ $3, CX
	JZ affine_done
affine_loop:
	VMOVUPS (SI), Y0
	VFMADD213PS Y2, Y1, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ affine_loop
affine_done:
	VZEROUPPER
	RET

// expAVX: dst[i] = exp(src[i])
TEXT ·expAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ expv_done

	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fOne<>(SB), Y12
	VBROADCASTSS fHalf<>(SB), Y13
	VPBROADCASTD i127<>(SB), Y14
	VBROADCASTSS fExpMax<>(SB), Y15

	CMPQ CX, $2
	JB expv_loop
expv_loop2:
	VMOVUPS (SI), Y0
	VMOVUPS 32(SI), Y1
	VMAXPS Y0, Y11, Y0
	VMAXPS Y1, Y11, Y1
	VMINPS Y0, Y15, Y0
	VMINPS Y1, Y15, Y1

	VMULPS Y8, Y0, Y2
	VMULPS Y8, Y1, Y3
	VROUNDPS $0, Y2, Y2
	VROUNDPS $0, Y3, Y3
	VCVTPS2DQ Y2, Y4
	VCVTPS2DQ Y3, Y5
	VFNMADD231PS Y9, Y2, Y0
	VFNMADD231PS Y9, Y3, Y1
	VFNMADD231PS Y10, Y2, Y0
	VFNMADD231PS Y10, Y3, Y1

	VMOVUPS fExpC6Vec<>(SB), Y2
	VMOVUPS Y2, Y3
	VFMADD213PS fExpC5Vec<>(SB), Y0, Y2
	VFMADD213PS fExpC5Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC4Vec<>(SB), Y0, Y2
	VFMADD213PS fExpC4Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC3Vec<>(SB), Y0, Y2
	VFMADD213PS fExpC3Vec<>(SB), Y1, Y3
	VFMADD213PS Y13, Y0, Y2
	VFMADD213PS Y13, Y1, Y3
	VFMADD213PS Y12, Y0, Y2
	VFMADD213PS Y12, Y1, Y3
	VFMADD213PS Y12, Y0, Y2
	VFMADD213PS Y12, Y1, Y3

	VPADDD Y14, Y4, Y4
	VPADDD Y14, Y5, Y5
	VPSLLD $23, Y4, Y4
	VPSLLD $23, Y5, Y5
	VMULPS Y4, Y2, Y2
	VMULPS Y5, Y3, Y3

	VXORPS Y6, Y6, Y6
	VBROADCASTSS fPosInf<>(SB), Y7
	VMOVUPS (SI), Y0
	VMOVUPS 32(SI), Y1
	VCMPPS $1, Y11, Y0, Y4
	VCMPPS $1, Y11, Y1, Y5
	VBLENDVPS Y4, Y6, Y2, Y2
	VBLENDVPS Y5, Y6, Y3, Y3
	VCMPPS $14, Y15, Y0, Y4
	VCMPPS $14, Y15, Y1, Y5
	VBLENDVPS Y4, Y7, Y2, Y2
	VBLENDVPS Y5, Y7, Y3, Y3

	VMOVUPS Y2, (DI)
	VMOVUPS Y3, 32(DI)
	ADDQ $64, SI
	ADDQ $64, DI
	SUBQ $2, CX
	CMPQ CX, $2
	JAE expv_loop2
	TESTQ CX, CX
	JZ expv_done

expv_loop:
	VMOVUPS (SI), Y0
	VMAXPS Y0, Y11, Y1
	VMINPS Y1, Y15, Y1

	VMULPS Y8, Y1, Y2
	VROUNDPS $0, Y2, Y2
	VCVTPS2DQ Y2, Y6
	VFNMADD231PS Y9, Y2, Y1
	VFNMADD231PS Y10, Y2, Y1

	VMOVUPS fExpC6Vec<>(SB), Y3
	VFMADD213PS fExpC5Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC4Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC3Vec<>(SB), Y1, Y3
	VFMADD213PS Y13, Y1, Y3
	VFMADD213PS Y12, Y1, Y3
	VFMADD213PS Y12, Y1, Y3

	VPADDD Y14, Y6, Y6
	VPSLLD $23, Y6, Y6
	VMULPS Y6, Y3, Y3

	VCMPPS $1, Y11, Y0, Y7
	VXORPS Y4, Y4, Y4
	VBLENDVPS Y7, Y4, Y3, Y3
	VCMPPS $14, Y15, Y0, Y6
	VBROADCASTSS fPosInf<>(SB), Y5
	VBLENDVPS Y6, Y5, Y3, Y3

	VMOVUPS Y3, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ expv_loop
expv_done:
	VZEROUPPER
	RET

// reluFwdAVX: dst[i] = src[i] > 0 ? src[i] : 0
TEXT ·reluFwdAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ reluf_done
	VXORPS Y1, Y1, Y1
reluf_loop:
	VMOVUPS (SI), Y0
	VMAXPS Y1, Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ reluf_loop
reluf_done:
	VZEROUPPER
	RET

// reluBwdAVX: dst[i] += (src[i] > 0) ? grad[i] : 0
TEXT ·reluBwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ relub_done
	VXORPS Y3, Y3, Y3
relub_loop:
	VMOVUPS (SI), Y0
	VCMPPS $14, Y3, Y0, Y1            // src > 0
	VANDPS (DX), Y1, Y1
	VADDPS (DI), Y1, Y1
	VMOVUPS Y1, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ relub_loop
relub_done:
	VZEROUPPER
	RET

// sigmoidFwdAVX: dst[i] = 1 / (1 + exp(-src[i]))
TEXT ·sigmoidFwdAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ sigf_done

	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fOne<>(SB), Y12
	VBROADCASTSS fHalf<>(SB), Y13
	VPBROADCASTD i127<>(SB), Y14
	VBROADCASTSS fExpMax<>(SB), Y15

	CMPQ CX, $2
	JB sigf_loop
sigf_loop2:
	VBROADCASTSS fSignMask<>(SB), Y6
	VMOVUPS (SI), Y0
	VMOVUPS 32(SI), Y1
	VXORPS Y6, Y0, Y0
	VXORPS Y6, Y1, Y1
	VMAXPS Y0, Y11, Y0
	VMAXPS Y1, Y11, Y1
	VMINPS Y0, Y15, Y0
	VMINPS Y1, Y15, Y1

	VMULPS Y8, Y0, Y2
	VMULPS Y8, Y1, Y3
	VROUNDPS $0, Y2, Y2
	VROUNDPS $0, Y3, Y3
	VCVTPS2DQ Y2, Y4
	VCVTPS2DQ Y3, Y5
	VFNMADD231PS Y9, Y2, Y0
	VFNMADD231PS Y9, Y3, Y1
	VFNMADD231PS Y10, Y2, Y0
	VFNMADD231PS Y10, Y3, Y1

	VMOVUPS fExpC6Vec<>(SB), Y2
	VMOVUPS Y2, Y3
	VFMADD213PS fExpC5Vec<>(SB), Y0, Y2
	VFMADD213PS fExpC5Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC4Vec<>(SB), Y0, Y2
	VFMADD213PS fExpC4Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC3Vec<>(SB), Y0, Y2
	VFMADD213PS fExpC3Vec<>(SB), Y1, Y3
	VFMADD213PS Y13, Y0, Y2
	VFMADD213PS Y13, Y1, Y3
	VFMADD213PS Y12, Y0, Y2
	VFMADD213PS Y12, Y1, Y3
	VFMADD213PS Y12, Y0, Y2
	VFMADD213PS Y12, Y1, Y3

	VPADDD Y14, Y4, Y4
	VPADDD Y14, Y5, Y5
	VPSLLD $23, Y4, Y4
	VPSLLD $23, Y5, Y5
	VMULPS Y4, Y2, Y2
	VMULPS Y5, Y3, Y3

	VADDPS Y12, Y2, Y2
	VADDPS Y12, Y3, Y3
	VDIVPS Y2, Y12, Y2
	VDIVPS Y3, Y12, Y3

	VMOVUPS (SI), Y0
	VMOVUPS 32(SI), Y1
	VXORPS Y6, Y0, Y0
	VXORPS Y6, Y1, Y1
	VXORPS Y7, Y7, Y7
	VCMPPS $1, Y11, Y0, Y4
	VCMPPS $1, Y11, Y1, Y5
	VBLENDVPS Y4, Y12, Y2, Y2
	VBLENDVPS Y5, Y12, Y3, Y3
	VCMPPS $14, Y15, Y0, Y4
	VCMPPS $14, Y15, Y1, Y5
	VBLENDVPS Y4, Y7, Y2, Y2
	VBLENDVPS Y5, Y7, Y3, Y3

	VMOVUPS Y2, (DI)
	VMOVUPS Y3, 32(DI)
	ADDQ $64, SI
	ADDQ $64, DI
	SUBQ $2, CX
	CMPQ CX, $2
	JAE sigf_loop2
	TESTQ CX, CX
	JZ sigf_done

sigf_loop:
	VMOVUPS (SI), Y0
	VBROADCASTSS fSignMask<>(SB), Y4
	VXORPS Y4, Y0, Y0
	VMAXPS Y0, Y11, Y1
	VMINPS Y1, Y15, Y1

	VMULPS Y8, Y1, Y2
	VROUNDPS $0, Y2, Y2
	VCVTPS2DQ Y2, Y6
	VFNMADD231PS Y9, Y2, Y1
	VFNMADD231PS Y10, Y2, Y1

	VMOVUPS fExpC6Vec<>(SB), Y3
	VFMADD213PS fExpC5Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC4Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC3Vec<>(SB), Y1, Y3
	VFMADD213PS Y13, Y1, Y3
	VFMADD213PS Y12, Y1, Y3
	VFMADD213PS Y12, Y1, Y3

	VPADDD Y14, Y6, Y6
	VPSLLD $23, Y6, Y6
	VMULPS Y6, Y3, Y3

	VADDPS Y12, Y3, Y3
	VDIVPS Y3, Y12, Y3

	VCMPPS $1, Y11, Y0, Y7
	VBLENDVPS Y7, Y12, Y3, Y3
	VCMPPS $14, Y15, Y0, Y6
	VXORPS Y4, Y4, Y4
	VBLENDVPS Y6, Y4, Y3, Y3

	VMOVUPS Y3, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ sigf_loop
sigf_done:
	VZEROUPPER
	RET

// sigmoidBwdAVX: dst[i] += grad[i] * y[i] * (1 - y[i])
TEXT ·sigmoidBwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ y+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ sigb_done
	VBROADCASTSS fOne<>(SB), Y3
sigb_loop:
	VMOVUPS (SI), Y0                  // y
	VSUBPS Y0, Y3, Y1                 // 1 - y
	VMULPS Y1, Y0, Y0                 // y*(1 - y)
	VMOVUPS (DI), Y2
	VFMADD231PS (DX), Y0, Y2
	VMOVUPS Y2, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ sigb_loop
sigb_done:
	VZEROUPPER
	RET

// siluFwdAVX: dst[i] = src[i] / (1 + exp(-src[i]))
TEXT ·siluFwdAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ siluf_done

	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fOne<>(SB), Y12
	VBROADCASTSS fHalf<>(SB), Y13
	VPBROADCASTD i127<>(SB), Y14
	VBROADCASTSS fExpMax<>(SB), Y15

	CMPQ CX, $2
	JB siluf_loop
siluf_loop2:
	VBROADCASTSS fSignMask<>(SB), Y6
	VMOVUPS (SI), Y0
	VMOVUPS 32(SI), Y1
	VXORPS Y6, Y0, Y0
	VXORPS Y6, Y1, Y1
	VMAXPS Y0, Y11, Y0
	VMAXPS Y1, Y11, Y1
	VMINPS Y0, Y15, Y0
	VMINPS Y1, Y15, Y1

	VMULPS Y8, Y0, Y2
	VMULPS Y8, Y1, Y3
	VROUNDPS $0, Y2, Y2
	VROUNDPS $0, Y3, Y3
	VCVTPS2DQ Y2, Y4
	VCVTPS2DQ Y3, Y5
	VFNMADD231PS Y9, Y2, Y0
	VFNMADD231PS Y9, Y3, Y1
	VFNMADD231PS Y10, Y2, Y0
	VFNMADD231PS Y10, Y3, Y1

	VMOVUPS fExpC6Vec<>(SB), Y2
	VMOVUPS Y2, Y3
	VFMADD213PS fExpC5Vec<>(SB), Y0, Y2
	VFMADD213PS fExpC5Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC4Vec<>(SB), Y0, Y2
	VFMADD213PS fExpC4Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC3Vec<>(SB), Y0, Y2
	VFMADD213PS fExpC3Vec<>(SB), Y1, Y3
	VFMADD213PS Y13, Y0, Y2
	VFMADD213PS Y13, Y1, Y3
	VFMADD213PS Y12, Y0, Y2
	VFMADD213PS Y12, Y1, Y3
	VFMADD213PS Y12, Y0, Y2
	VFMADD213PS Y12, Y1, Y3

	VPADDD Y14, Y4, Y4
	VPADDD Y14, Y5, Y5
	VPSLLD $23, Y4, Y4
	VPSLLD $23, Y5, Y5
	VMULPS Y4, Y2, Y2
	VMULPS Y5, Y3, Y3

	VADDPS Y12, Y2, Y2
	VADDPS Y12, Y3, Y3
	VDIVPS Y2, Y12, Y2
	VDIVPS Y3, Y12, Y3

	VMOVUPS (SI), Y0
	VMOVUPS 32(SI), Y1
	VXORPS Y6, Y0, Y4
	VXORPS Y6, Y1, Y5
	VXORPS Y7, Y7, Y7
	VCMPPS $1, Y11, Y4, Y6
	VBLENDVPS Y6, Y12, Y2, Y2
	VCMPPS $14, Y15, Y4, Y6
	VBLENDVPS Y6, Y7, Y2, Y2
	VCMPPS $1, Y11, Y5, Y6
	VBLENDVPS Y6, Y12, Y3, Y3
	VCMPPS $14, Y15, Y5, Y6
	VBLENDVPS Y6, Y7, Y3, Y3

	VMULPS Y0, Y2, Y2
	VMULPS Y1, Y3, Y3
	VMOVUPS Y2, (DI)
	VMOVUPS Y3, 32(DI)
	ADDQ $64, SI
	ADDQ $64, DI
	SUBQ $2, CX
	CMPQ CX, $2
	JAE siluf_loop2
	TESTQ CX, CX
	JZ siluf_done

siluf_loop:
	VMOVUPS (SI), Y7
	VBROADCASTSS fSignMask<>(SB), Y4
	VXORPS Y4, Y7, Y0
	VMAXPS Y0, Y11, Y1
	VMINPS Y1, Y15, Y1

	VMULPS Y8, Y1, Y2
	VROUNDPS $0, Y2, Y2
	VCVTPS2DQ Y2, Y6
	VFNMADD231PS Y9, Y2, Y1
	VFNMADD231PS Y10, Y2, Y1

	VMOVUPS fExpC6Vec<>(SB), Y3
	VFMADD213PS fExpC5Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC4Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC3Vec<>(SB), Y1, Y3
	VFMADD213PS Y13, Y1, Y3
	VFMADD213PS Y12, Y1, Y3
	VFMADD213PS Y12, Y1, Y3

	VPADDD Y14, Y6, Y6
	VPSLLD $23, Y6, Y6
	VMULPS Y6, Y3, Y3

	VADDPS Y12, Y3, Y3
	VDIVPS Y3, Y12, Y3

	VCMPPS $1, Y11, Y0, Y5
	VBLENDVPS Y5, Y12, Y3, Y3
	VCMPPS $14, Y15, Y0, Y6
	VXORPS Y4, Y4, Y4
	VBLENDVPS Y6, Y4, Y3, Y3

	VMULPS Y7, Y3, Y3
	VMOVUPS Y3, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ siluf_loop
siluf_done:
	VZEROUPPER
	RET

// siluBwdAVX: s = sigmoid(x); dst[i] += grad[i] * s * (1 + x*(1 - s))
TEXT ·siluBwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ silub_done

	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fOne<>(SB), Y12
	VBROADCASTSS fHalf<>(SB), Y13
	VPBROADCASTD i127<>(SB), Y14
	VBROADCASTSS fExpMax<>(SB), Y15

silub_loop:
	VMOVUPS (SI), Y7                  // x
	VBROADCASTSS fSignMask<>(SB), Y4
	VXORPS Y4, Y7, Y0                 // z = -x
	VMAXPS Y0, Y11, Y1
	VMINPS Y1, Y15, Y1

	VMULPS Y8, Y1, Y2
	VROUNDPS $0, Y2, Y2
	VCVTPS2DQ Y2, Y6
	VFNMADD231PS Y9, Y2, Y1
	VFNMADD231PS Y10, Y2, Y1

	VBROADCASTSS fExpC6<>(SB), Y3
	VBROADCASTSS fExpC5<>(SB), Y4
	VBROADCASTSS fExpC4<>(SB), Y5
	VFMADD213PS Y4, Y1, Y3
	VFMADD213PS Y5, Y1, Y3
	VBROADCASTSS fExpC3<>(SB), Y5
	VFMADD213PS Y5, Y1, Y3
	VFMADD213PS Y13, Y1, Y3
	VFMADD213PS Y12, Y1, Y3
	VFMADD213PS Y12, Y1, Y3

	VPADDD Y14, Y6, Y6
	VPSLLD $23, Y6, Y6
	VMULPS Y6, Y3, Y3

	VADDPS Y12, Y3, Y3
	VDIVPS Y3, Y12, Y3                // s

	VCMPPS $1, Y11, Y0, Y5
	VBLENDVPS Y5, Y12, Y3, Y3
	VCMPPS $14, Y15, Y0, Y6
	VXORPS Y4, Y4, Y4
	VBLENDVPS Y6, Y4, Y3, Y3

	// deriv = s * (1 + x*(1 - s))
	VSUBPS Y3, Y12, Y1                // 1 - s
	VFMADD213PS Y12, Y7, Y1           // x*(1 - s) + 1
	VMULPS Y3, Y1, Y1                 // deriv
	VMOVUPS (DI), Y2
	VFMADD231PS (DX), Y1, Y2
	VMOVUPS Y2, (DI)

	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ silub_loop
silub_done:
	VZEROUPPER
	RET

// tanhFwdAVX: dst[i] = sign(x) * (1 - exp(-2|x|)) / (1 + exp(-2|x|))
TEXT ·tanhFwdAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ tanhf_done

	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fOne<>(SB), Y12
	VBROADCASTSS fHalf<>(SB), Y13
	VPBROADCASTD i127<>(SB), Y14
	VBROADCASTSS fNegTwo<>(SB), Y15

	CMPQ CX, $2
	JB tanhf_loop
tanhf_loop2:
	VBROADCASTSS fAbsMask<>(SB), Y6
	VMOVUPS (SI), Y0
	VMOVUPS 32(SI), Y1
	VANDPS Y6, Y0, Y0
	VANDPS Y6, Y1, Y1
	VMULPS Y15, Y0, Y0
	VMULPS Y15, Y1, Y1
	VMAXPS Y0, Y11, Y0
	VMAXPS Y1, Y11, Y1

	VMULPS Y8, Y0, Y2
	VMULPS Y8, Y1, Y3
	VROUNDPS $0, Y2, Y2
	VROUNDPS $0, Y3, Y3
	VCVTPS2DQ Y2, Y4
	VCVTPS2DQ Y3, Y5
	VFNMADD231PS Y9, Y2, Y0
	VFNMADD231PS Y9, Y3, Y1
	VFNMADD231PS Y10, Y2, Y0
	VFNMADD231PS Y10, Y3, Y1

	VMOVUPS fExpC6Vec<>(SB), Y2
	VMOVUPS Y2, Y3
	VFMADD213PS fExpC5Vec<>(SB), Y0, Y2
	VFMADD213PS fExpC5Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC4Vec<>(SB), Y0, Y2
	VFMADD213PS fExpC4Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC3Vec<>(SB), Y0, Y2
	VFMADD213PS fExpC3Vec<>(SB), Y1, Y3
	VFMADD213PS Y13, Y0, Y2
	VFMADD213PS Y13, Y1, Y3
	VFMADD213PS Y12, Y0, Y2
	VFMADD213PS Y12, Y1, Y3
	VFMADD213PS Y12, Y0, Y2
	VFMADD213PS Y12, Y1, Y3

	VPADDD Y14, Y4, Y4
	VPADDD Y14, Y5, Y5
	VPSLLD $23, Y4, Y4
	VPSLLD $23, Y5, Y5
	VMULPS Y4, Y2, Y2
	VMULPS Y5, Y3, Y3

	VMOVUPS (SI), Y0
	VMOVUPS 32(SI), Y1
	VANDPS Y6, Y0, Y4
	VANDPS Y6, Y1, Y5
	VMULPS Y15, Y4, Y4
	VMULPS Y15, Y5, Y5
	VCMPPS $5, Y11, Y4, Y4
	VCMPPS $5, Y11, Y5, Y5
	VANDPS Y4, Y2, Y2
	VANDPS Y5, Y3, Y3

	VSUBPS Y2, Y12, Y4
	VSUBPS Y3, Y12, Y5
	VADDPS Y2, Y12, Y2
	VADDPS Y3, Y12, Y3
	VDIVPS Y2, Y4, Y4
	VDIVPS Y3, Y5, Y5

	VBROADCASTSS fSignMask<>(SB), Y7
	VANDPS Y7, Y0, Y0
	VANDPS Y7, Y1, Y1
	VXORPS Y0, Y4, Y4
	VXORPS Y1, Y5, Y5

	VMOVUPS Y4, (DI)
	VMOVUPS Y5, 32(DI)
	ADDQ $64, SI
	ADDQ $64, DI
	SUBQ $2, CX
	CMPQ CX, $2
	JAE tanhf_loop2
	TESTQ CX, CX
	JZ tanhf_done

tanhf_loop:
	VMOVUPS (SI), Y0
	VBROADCASTSS fAbsMask<>(SB), Y4
	VANDPS Y4, Y0, Y1
	VMULPS Y15, Y1, Y1
	VCMPPS $5, Y11, Y1, Y7
	VMAXPS Y1, Y11, Y1

	VMULPS Y8, Y1, Y2
	VROUNDPS $0, Y2, Y2
	VCVTPS2DQ Y2, Y6
	VFNMADD231PS Y9, Y2, Y1
	VFNMADD231PS Y10, Y2, Y1

	VMOVUPS fExpC6Vec<>(SB), Y3
	VFMADD213PS fExpC5Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC4Vec<>(SB), Y1, Y3
	VFMADD213PS fExpC3Vec<>(SB), Y1, Y3
	VFMADD213PS Y13, Y1, Y3
	VFMADD213PS Y12, Y1, Y3
	VFMADD213PS Y12, Y1, Y3

	VPADDD Y14, Y6, Y6
	VPSLLD $23, Y6, Y6
	VMULPS Y6, Y3, Y3
	VANDPS Y7, Y3, Y3

	VSUBPS Y3, Y12, Y4
	VADDPS Y3, Y12, Y5
	VDIVPS Y5, Y4, Y4

	VBROADCASTSS fSignMask<>(SB), Y6
	VANDPS Y6, Y0, Y6
	VXORPS Y6, Y4, Y4

	VMOVUPS Y4, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ tanhf_loop
tanhf_done:
	VZEROUPPER
	RET

// tanhBwdAVX: dst[i] += grad[i] * (1 - y[i]*y[i])
TEXT ·tanhBwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ y+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ tanhb_done
	VBROADCASTSS fOne<>(SB), Y3
tanhb_loop:
	VMOVUPS (SI), Y0                  // y
	VMOVAPS Y3, Y1
	VFNMADD231PS Y0, Y0, Y1           // 1 - y*y
	VMOVUPS (DI), Y2
	VFMADD231PS (DX), Y1, Y2
	VMOVUPS Y2, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ tanhb_loop
tanhb_done:
	VZEROUPPER
	RET

// sqrtFwdAVX: dst[i] = sqrt(src[i])
TEXT ·sqrtFwdAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ sqrtf_done
sqrtf_loop:
	VSQRTPS (SI), Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ sqrtf_loop
sqrtf_done:
	VZEROUPPER
	RET

// absFwdAVX: dst[i] = |src[i]|
TEXT ·absFwdAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ absf_done
	VBROADCASTSS fAbsMask<>(SB), Y1
absf_loop:
	VANDPS (SI), Y1, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ absf_loop
absf_done:
	VZEROUPPER
	RET

// dotAVX: returns sum(a[i] * b[i]) for 8*floor(n/8) elements
TEXT ·dotAVX(SB), NOSPLIT, $0-28
	MOVQ a+0(FP), SI
	MOVQ b+8(FP), DX
	MOVQ n+16(FP), CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	SHRQ $3, CX
	JZ dot_done
	CMPQ CX, $2
	JB dot_tail
dot_loop2:
	VMOVUPS (SI), Y2
	VFMADD231PS (DX), Y2, Y0
	VMOVUPS 32(SI), Y3
	VFMADD231PS 32(DX), Y3, Y1
	ADDQ $64, SI
	ADDQ $64, DX
	SUBQ $2, CX
	CMPQ CX, $2
	JAE dot_loop2
	VADDPS Y1, Y0, Y0
	TESTQ CX, CX
	JZ dot_done
dot_tail:
	VMOVUPS (SI), Y2
	VFMADD231PS (DX), Y2, Y0
dot_done:
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, ret+24(FP)
	VZEROUPPER
	RET

// sumAVX: returns sum(a[i]) for 8*floor(n/8) elements
TEXT ·sumAVX(SB), NOSPLIT, $0-20
	MOVQ a+0(FP), SI
	MOVQ n+8(FP), CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	SHRQ $3, CX
	JZ sum_done
	CMPQ CX, $2
	JB sum_tail
sum_loop2:
	VADDPS (SI), Y0, Y0
	VADDPS 32(SI), Y1, Y1
	ADDQ $64, SI
	SUBQ $2, CX
	CMPQ CX, $2
	JAE sum_loop2
	VADDPS Y1, Y0, Y0
	TESTQ CX, CX
	JZ sum_done
sum_tail:
	VADDPS (SI), Y0, Y0
sum_done:
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, ret+16(FP)
	VZEROUPPER
	RET

// sumSqDiffAVX: returns sum((a[i] - mean)^2) for 8*floor(n/8) elements
TEXT ·sumSqDiffAVX(SB), NOSPLIT, $0-28
	MOVQ a+0(FP), SI
	MOVQ n+8(FP), CX
	VBROADCASTSS mean+16(FP), Y4
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	SHRQ $3, CX
	JZ ssd_done
	CMPQ CX, $2
	JB ssd_tail
ssd_loop2:
	VMOVUPS (SI), Y2
	VSUBPS Y4, Y2, Y2
	VFMADD231PS Y2, Y2, Y0
	VMOVUPS 32(SI), Y3
	VSUBPS Y4, Y3, Y3
	VFMADD231PS Y3, Y3, Y1
	ADDQ $64, SI
	SUBQ $2, CX
	CMPQ CX, $2
	JAE ssd_loop2
	VADDPS Y1, Y0, Y0
	TESTQ CX, CX
	JZ ssd_done
ssd_tail:
	VMOVUPS (SI), Y2
	VSUBPS Y4, Y2, Y2
	VFMADD231PS Y2, Y2, Y0
ssd_done:
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, ret+24(FP)
	VZEROUPPER
	RET

// logSoftmaxBwdAVX: dst[i] += grad[i] - exp(y[i]) * dot (where y[i] <= 0)
TEXT ·logSoftmaxBwdAVX(SB), NOSPLIT, $0-36
	MOVQ dst+0(FP), DI
	MOVQ y+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	VBROADCASTSS dot+32(FP), Y15
	SHRQ $3, CX
	JZ lsb_done

	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fOne<>(SB), Y12
	VBROADCASTSS fHalf<>(SB), Y13
	VPBROADCASTD i127<>(SB), Y14

lsb_loop:
	VMOVUPS (SI), Y1
	VCMPPS $5, Y11, Y1, Y7
	VMAXPS Y1, Y11, Y1

	VMULPS Y8, Y1, Y2
	VROUNDPS $0, Y2, Y2
	VCVTPS2DQ Y2, Y6
	VFNMADD231PS Y9, Y2, Y1
	VFNMADD231PS Y10, Y2, Y1

	VBROADCASTSS fExpC6<>(SB), Y3
	VBROADCASTSS fExpC5<>(SB), Y4
	VBROADCASTSS fExpC4<>(SB), Y5
	VFMADD213PS Y4, Y1, Y3
	VFMADD213PS Y5, Y1, Y3
	VBROADCASTSS fExpC3<>(SB), Y5
	VFMADD213PS Y5, Y1, Y3
	VFMADD213PS Y13, Y1, Y3
	VFMADD213PS Y12, Y1, Y3
	VFMADD213PS Y12, Y1, Y3

	VPADDD Y14, Y6, Y6
	VPSLLD $23, Y6, Y6
	VMULPS Y6, Y3, Y3
	VANDPS Y7, Y3, Y3                 // exp(y)

	VMOVUPS (DX), Y4                  // grad
	VFNMADD231PS Y15, Y3, Y4          // grad - exp(y)*dot
	VADDPS (DI), Y4, Y4               // dst += ...
	VMOVUPS Y4, (DI)

	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ lsb_loop
lsb_done:
	VZEROUPPER
	RET

// adamwStepAVX updates p, m, v in-place for 8*floor(n/8) elements.
// params = [b1, 1-b1, b2, 1-b2, invBC1, invBC2, 1-decay, eps]
TEXT ·adamwStepAVX(SB), NOSPLIT, $0-48
	MOVQ p+0(FP), DI
	MOVQ grad+8(FP), SI
	MOVQ m+16(FP), DX
	MOVQ v+24(FP), R8
	MOVQ n+32(FP), CX
	MOVQ params+40(FP), R9
	SHRQ $3, CX
	JZ adamw_done

	VBROADCASTSS 0(R9), Y8            // b1
	VBROADCASTSS 4(R9), Y9            // 1-b1
	VBROADCASTSS 8(R9), Y10           // b2
	VBROADCASTSS 12(R9), Y11          // 1-b2
	VBROADCASTSS 16(R9), Y12          // invBC1
	VBROADCASTSS 20(R9), Y13          // invBC2
	VBROADCASTSS 24(R9), Y14          // 1-decay
	VBROADCASTSS 28(R9), Y15          // eps

adamw_loop:
	VMOVUPS (SI), Y0                  // g
	VMOVUPS (DX), Y1                  // m
	VMULPS Y8, Y1, Y1                 // b1*m
	VFMADD231PS Y9, Y0, Y1            // m' = b1*m + (1-b1)*g
	VMOVUPS Y1, (DX)

	VMOVUPS (R8), Y2                  // v
	VMULPS Y10, Y2, Y2                // b2*v
	VMULPS Y0, Y0, Y3                 // g*g
	VFMADD231PS Y11, Y3, Y2           // v' = b2*v + (1-b2)*g*g
	VMOVUPS Y2, (R8)

	VMULPS Y13, Y2, Y3                // v'*invBC2
	VSQRTPS Y3, Y3                    // sqrt(v'*invBC2)
	VADDPS Y15, Y3, Y3                // + eps
	VMULPS Y12, Y1, Y4                // invBC1*m'
	VDIVPS Y3, Y4, Y4                 // invBC1*m' / (sqrt + eps)

	VMOVUPS (DI), Y5                  // p
	VMULPS Y14, Y5, Y5                // p*(1-decay)
	VSUBPS Y4, Y5, Y5                 // p' = p*(1-decay) - step
	VMOVUPS Y5, (DI)

	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, R8
	DECQ CX
	JNZ adamw_loop
adamw_done:
	VZEROUPPER
	RET

// layerNormFwdAVX: dst[i] = ((x[i] - mean) * inv) * w[i] + b[i]
TEXT ·layerNormFwdAVX(SB), NOSPLIT, $0-48
	MOVQ dst+0(FP), DI
	MOVQ x+8(FP), SI
	MOVQ w+16(FP), DX
	MOVQ b+24(FP), R8
	MOVQ n+32(FP), CX
	VBROADCASTSS mean+40(FP), Y4
	VBROADCASTSS inv+44(FP), Y5
	SHRQ $3, CX
	JZ lnf_done
lnf_loop:
	VMOVUPS (SI), Y0
	VSUBPS Y4, Y0, Y0
	VMULPS Y5, Y0, Y0
	VMOVUPS (R8), Y1
	VFMADD231PS (DX), Y0, Y1
	VMOVUPS Y1, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, R8
	DECQ CX
	JNZ lnf_loop
lnf_done:
	VZEROUPPER
	RET

// layerNormBwdDxAVX: dx[i] += inv * (grad[i]*w[i] - sg - ((x[i]-mean)*inv)*sgn)
TEXT ·layerNormBwdDxAVX(SB), NOSPLIT, $0-56
	MOVQ dx+0(FP), DI
	MOVQ x+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ w+24(FP), R8
	MOVQ n+32(FP), CX
	VBROADCASTSS mean+40(FP), Y4
	VBROADCASTSS inv+44(FP), Y5
	VBROADCASTSS sg+48(FP), Y6
	VBROADCASTSS sgn+52(FP), Y7
	SHRQ $3, CX
	JZ lnb_done
lnb_loop:
	VMOVUPS (SI), Y0
	VSUBPS Y4, Y0, Y0
	VMULPS Y5, Y0, Y0
	VMOVUPS (DX), Y1
	VMULPS (R8), Y1, Y1
	VSUBPS Y6, Y1, Y1
	VFNMADD231PS Y7, Y0, Y1
	VMOVUPS (DI), Y2
	VFMADD231PS Y5, Y1, Y2
	VMOVUPS Y2, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, R8
	DECQ CX
	JNZ lnb_loop
lnb_done:
	VZEROUPPER
	RET

// rmsNormFwdAVX: dst[i] = x[i] * inv * w[i]
TEXT ·rmsNormFwdAVX(SB), NOSPLIT, $0-36
	MOVQ dst+0(FP), DI
	MOVQ x+8(FP), SI
	MOVQ w+16(FP), DX
	MOVQ n+24(FP), CX
	VBROADCASTSS inv+32(FP), Y4
	SHRQ $3, CX
	JZ rmsf_done
rmsf_loop:
	VMOVUPS (SI), Y0
	VMULPS Y4, Y0, Y0
	VMULPS (DX), Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, DX
	DECQ CX
	JNZ rmsf_loop
rmsf_done:
	VZEROUPPER
	RET

// rmsNormBwdDxAVX: dx[i] += grad[i]*w[i]*inv - x[i]*coeff
TEXT ·rmsNormBwdDxAVX(SB), NOSPLIT, $0-48
	MOVQ dx+0(FP), DI
	MOVQ x+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ w+24(FP), R8
	MOVQ n+32(FP), CX
	VBROADCASTSS inv+40(FP), Y4
	VBROADCASTSS coeff+44(FP), Y5
	SHRQ $3, CX
	JZ rmsb_done
rmsb_loop:
	VMOVUPS (DX), Y0
	VMULPS (R8), Y0, Y0
	VMULPS Y4, Y0, Y0
	VFNMADD231PS (SI), Y5, Y0
	VADDPS (DI), Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, R8
	DECQ CX
	JNZ rmsb_loop
rmsb_done:
	VZEROUPPER
	RET

// dotInt8F32AVX: returns sum(x[i] * float32(q[i])) for 8*floor(n/8) elements
TEXT ·dotInt8F32AVX(SB), NOSPLIT, $0-28
	MOVQ x+0(FP), SI
	MOVQ q+8(FP), DX
	MOVQ n+16(FP), CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	SHRQ $3, CX
	JZ di8_done
	CMPQ CX, $2
	JB di8_tail
di8_loop2:
	VPMOVSXBD (DX), Y2
	VCVTDQ2PS Y2, Y2
	VFMADD231PS (SI), Y2, Y0
	VPMOVSXBD 8(DX), Y3
	VCVTDQ2PS Y3, Y3
	VFMADD231PS 32(SI), Y3, Y1
	ADDQ $64, SI
	ADDQ $16, DX
	SUBQ $2, CX
	CMPQ CX, $2
	JAE di8_loop2
	VADDPS Y1, Y0, Y0
	TESTQ CX, CX
	JZ di8_done
di8_tail:
	VPMOVSXBD (DX), Y2
	VCVTDQ2PS Y2, Y2
	VFMADD231PS (SI), Y2, Y0
di8_done:
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, ret+24(FP)
	VZEROUPPER
	RET

TEXT ·softmaxBwdAVX(SB), NOSPLIT, $0-36
	MOVQ dst+0(FP), DI
	MOVQ y+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	VBROADCASTSS dot+32(FP), Y4
	SHRQ $3, CX
	JZ sb_done
sb_loop:
	VMOVUPS (DX), Y0
	VSUBPS Y4, Y0, Y0
	VMOVUPS (DI), Y1
	VFMADD231PS (SI), Y0, Y1
	VMOVUPS Y1, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, DX
	DECQ CX
	JNZ sb_loop
sb_done:
	VZEROUPPER
	RET

TEXT ·maxAVX(SB), NOSPLIT, $0-20
	MOVQ a+0(FP), SI
	MOVQ n+8(FP), CX
	SHRQ $3, CX
	JZ max_empty
	VMOVUPS (SI), Y0
	ADDQ $32, SI
	DECQ CX
	JZ max_reduce
max_loop:
	VMAXPS (SI), Y0, Y0
	ADDQ $32, SI
	DECQ CX
	JNZ max_loop
max_reduce:
	VEXTRACTF128 $1, Y0, X1
	VMAXPS X1, X0, X0
	VSHUFPS $0x0E, X0, X0, X1
	VMAXPS X1, X0, X0
	VSHUFPS $0x01, X0, X0, X1
	VMAXPS X1, X0, X0
	VMOVSS X0, ret+16(FP)
	VZEROUPPER
	RET
max_empty:
	MOVL $0xFF800000, AX
	MOVL AX, ret+16(FP)
	RET

TEXT ·layerNormBwdStatsAVX(SB), NOSPLIT, $0-64
	MOVQ x+0(FP), SI
	MOVQ grad+8(FP), DX
	MOVQ w+16(FP), DI
	MOVQ localW+24(FP), R8
	MOVQ localB+32(FP), R9
	MOVQ n+40(FP), CX
	VBROADCASTSS mean+48(FP), Y4
	VBROADCASTSS inv+52(FP), Y5
	MOVQ outStats+56(FP), R10
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	SHRQ $3, CX
	JZ lns_done
lns_loop:
	VMOVUPS (SI), Y2
	VSUBPS Y4, Y2, Y2
	VMULPS Y5, Y2, Y2
	VMOVUPS (DX), Y3
	VMULPS (DI), Y3, Y6
	VADDPS Y6, Y0, Y0
	VFMADD231PS Y2, Y6, Y1
	TESTQ R8, R8
	JZ lns_skip_w
	VMOVUPS (R8), Y7
	VFMADD231PS Y2, Y3, Y7
	VMOVUPS Y7, (R8)
	ADDQ $32, R8
lns_skip_w:
	TESTQ R9, R9
	JZ lns_skip_b
	VADDPS (R9), Y3, Y7
	VMOVUPS Y7, (R9)
	ADDQ $32, R9
lns_skip_b:
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ lns_loop
lns_done:
	VEXTRACTF128 $1, Y0, X2
	VADDPS X2, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, 0(R10)
	VEXTRACTF128 $1, Y1, X2
	VADDPS X2, X1, X1
	VHADDPS X1, X1, X1
	VHADDPS X1, X1, X1
	VMOVSS X1, 4(R10)
	VZEROUPPER
	RET

TEXT ·rmsNormBwdStatsAVX(SB), NOSPLIT, $0-52
	MOVQ x+0(FP), SI
	MOVQ grad+8(FP), DX
	MOVQ w+16(FP), DI
	MOVQ localW+24(FP), R8
	MOVQ n+32(FP), CX
	VBROADCASTSS inv+40(FP), Y4
	VXORPS Y0, Y0, Y0
	SHRQ $3, CX
	JZ rmsbs_done
rmsbs_loop:
	VMOVUPS (SI), Y1
	VMOVUPS (DX), Y2
	VMULPS (DI), Y2, Y3
	VFMADD231PS Y1, Y3, Y0
	TESTQ R8, R8
	JZ rmsbs_skip_w
	VMULPS Y1, Y2, Y3
	VMOVUPS (R8), Y5
	VFMADD231PS Y4, Y3, Y5
	VMOVUPS Y5, (R8)
	ADDQ $32, R8
rmsbs_skip_w:
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ rmsbs_loop
rmsbs_done:
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, ret+48(FP)
	VZEROUPPER
	RET

TEXT ·biasResidualFwdAVX(SB), NOSPLIT, $0-40
	MOVQ dst+0(FP), DI
	MOVQ x+8(FP), SI
	MOVQ b+16(FP), DX
	MOVQ r+24(FP), R8
	MOVQ n+32(FP), CX
	SHRQ $3, CX
	JZ brf_done
brf_loop:
	VMOVUPS (SI), Y0
	VADDPS (DX), Y0, Y0
	VADDPS (R8), Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, R8
	DECQ CX
	JNZ brf_loop
brf_done:
	VZEROUPPER
	RET

TEXT ·addFillAVX(SB), NOSPLIT, $0-20
	MOVQ dst+0(FP), DI
	MOVQ n+8(FP), CX
	VBROADCASTSS fill+16(FP), Y0
	SHRQ $3, CX
	JZ af_done
af_loop:
	VADDPS (DI), Y0, Y1
	VMOVUPS Y1, (DI)
	ADDQ $32, DI
	DECQ CX
	JNZ af_loop
af_done:
	VZEROUPPER
	RET

TEXT ·clampFwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	VBROADCASTSS lo+24(FP), Y4
	VBROADCASTSS hi+28(FP), Y5
	SHRQ $3, CX
	JZ cf_done
cf_loop:
	VMOVUPS (SI), Y0
	VMAXPS Y0, Y4, Y0
	VMINPS Y0, Y5, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ cf_loop
cf_done:
	VZEROUPPER
	RET

TEXT ·clampBwdAVX(SB), NOSPLIT, $0-40
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	VBROADCASTSS lo+32(FP), Y4
	VBROADCASTSS hi+36(FP), Y5
	SHRQ $3, CX
	JZ cb_done
cb_loop:
	VMOVUPS (SI), Y0
	VCMPPS $13, Y4, Y0, Y1
	VCMPPS $2, Y5, Y0, Y2
	VANDPS Y1, Y2, Y1
	VANDPS (DX), Y1, Y1
	VADDPS (DI), Y1, Y1
	VMOVUPS Y1, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ cb_loop
cb_done:
	VZEROUPPER
	RET

TEXT ·leakyReluFwdAVX(SB), NOSPLIT, $0-28
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	VBROADCASTSS slope+24(FP), Y4
	VXORPS Y5, Y5, Y5
	SHRQ $3, CX
	JZ lrf_done
lrf_loop:
	VMOVUPS (SI), Y0
	VMULPS Y4, Y0, Y1
	VCMPPS $14, Y5, Y0, Y2
	VBLENDVPS Y2, Y0, Y1, Y1
	VMOVUPS Y1, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ lrf_loop
lrf_done:
	VZEROUPPER
	RET

TEXT ·leakyReluBwdAVX(SB), NOSPLIT, $0-36
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	VBROADCASTSS slope+32(FP), Y4
	VXORPS Y5, Y5, Y5
	SHRQ $3, CX
	JZ lrb_done
lrb_loop:
	VMOVUPS (SI), Y0
	VMOVUPS (DX), Y1
	VMULPS Y4, Y1, Y2
	VCMPPS $14, Y5, Y0, Y3
	VBLENDVPS Y3, Y1, Y2, Y2
	VADDPS (DI), Y2, Y2
	VMOVUPS Y2, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ lrb_loop
lrb_done:
	VZEROUPPER
	RET

TEXT ·absBwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	VXORPS Y5, Y5, Y5
	SHRQ $3, CX
	JZ ab_done
ab_loop:
	VMOVUPS (SI), Y0
	VMOVUPS (DX), Y1
	VCMPPS $14, Y5, Y0, Y2
	VCMPPS $1, Y5, Y0, Y3
	VANDPS Y1, Y2, Y2
	VANDPS Y1, Y3, Y3
	VMOVUPS (DI), Y4
	VADDPS Y2, Y4, Y4
	VSUBPS Y3, Y4, Y4
	VMOVUPS Y4, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ ab_loop
ab_done:
	VZEROUPPER
	RET

TEXT ·sqrtBwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ y+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	VBROADCASTSS fHalf<>(SB), Y4
	SHRQ $3, CX
	JZ sqb_done
sqb_loop:
	VMOVUPS (SI), Y0
	VDIVPS Y0, Y4, Y1
	VMOVUPS (DI), Y2
	VFMADD231PS (DX), Y1, Y2
	VMOVUPS Y2, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ sqb_loop
sqb_done:
	VZEROUPPER
	RET

TEXT ·dropoutFwdAVX(SB), NOSPLIT, $0-40
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ df_done

	MOVL startIdx+24(FP), AX
	VMOVD AX, X10
	VPBROADCASTD X10, Y10
	VPADDD iStep07<>(SB), Y10, Y10
	VPBROADCASTD iEight<>(SB), Y11
	MOVL seed+28(FP), AX
	VMOVD AX, X12
	VPBROADCASTD X12, Y12
	VPBROADCASTD fSignMask<>(SB), Y15
	MOVL cutoff+32(FP), AX
	VMOVD AX, X13
	VPBROADCASTD X13, Y13
	VPXOR Y15, Y13, Y13
	VBROADCASTSS invKeep+36(FP), Y14
	VPBROADCASTD iDropMul1<>(SB), Y8
	VPBROADCASTD iDropMul2<>(SB), Y9

df_loop:
	VPXOR Y12, Y10, Y0
	VPSRLD $16, Y0, Y1
	VPXOR Y1, Y0, Y0
	VPMULLD Y8, Y0, Y0
	VPSRLD $15, Y0, Y1
	VPXOR Y1, Y0, Y0
	VPMULLD Y9, Y0, Y0
	VPSRLD $16, Y0, Y1
	VPXOR Y1, Y0, Y0
	VPXOR Y15, Y0, Y0
	VPCMPGTD Y0, Y13, Y1
	VANDNPS (SI), Y1, Y2
	VMULPS Y14, Y2, Y2
	VMOVUPS Y2, (DI)

	VPADDD Y11, Y10, Y10
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ df_loop
df_done:
	VZEROUPPER
	RET

TEXT ·dropoutBwdAVX(SB), NOSPLIT, $0-40
	MOVQ dst+0(FP), DI
	MOVQ grad+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ db_done

	MOVL startIdx+24(FP), AX
	VMOVD AX, X10
	VPBROADCASTD X10, Y10
	VPADDD iStep07<>(SB), Y10, Y10
	VPBROADCASTD iEight<>(SB), Y11
	MOVL seed+28(FP), AX
	VMOVD AX, X12
	VPBROADCASTD X12, Y12
	VPBROADCASTD fSignMask<>(SB), Y15
	MOVL cutoff+32(FP), AX
	VMOVD AX, X13
	VPBROADCASTD X13, Y13
	VPXOR Y15, Y13, Y13
	VBROADCASTSS invKeep+36(FP), Y14
	VPBROADCASTD iDropMul1<>(SB), Y8
	VPBROADCASTD iDropMul2<>(SB), Y9

db_loop:
	VPXOR Y12, Y10, Y0
	VPSRLD $16, Y0, Y1
	VPXOR Y1, Y0, Y0
	VPMULLD Y8, Y0, Y0
	VPSRLD $15, Y0, Y1
	VPXOR Y1, Y0, Y0
	VPMULLD Y9, Y0, Y0
	VPSRLD $16, Y0, Y1
	VPXOR Y1, Y0, Y0
	VPXOR Y15, Y0, Y0
	VPCMPGTD Y0, Y13, Y1
	VANDNPS (SI), Y1, Y2
	VMOVUPS (DI), Y3
	VFMADD231PS Y14, Y2, Y3
	VMOVUPS Y3, (DI)

	VPADDD Y11, Y10, Y10
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ db_loop
db_done:
	VZEROUPPER
	RET

TEXT ·eluFwdAVX(SB), NOSPLIT, $0-28
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	VBROADCASTSS alpha+24(FP), Y15
	SHRQ $3, CX
	JZ ef_done

	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fOne<>(SB), Y12
	VBROADCASTSS fHalf<>(SB), Y13
	VPBROADCASTD i127<>(SB), Y14

ef_loop:
	VMOVUPS (SI), Y0
	VXORPS Y7, Y7, Y7
	VMINPS Y0, Y7, Y1
	VCMPPS $5, Y11, Y1, Y6
	VMAXPS Y1, Y11, Y1

	VMULPS Y8, Y1, Y2
	VROUNDPS $0, Y2, Y2
	VCVTPS2DQ Y2, Y5
	VFNMADD231PS Y9, Y2, Y1
	VFNMADD231PS Y10, Y2, Y1

	VBROADCASTSS fExpC6<>(SB), Y3
	VBROADCASTSS fExpC5<>(SB), Y4
	VFMADD213PS Y4, Y1, Y3
	VBROADCASTSS fExpC4<>(SB), Y4
	VFMADD213PS Y4, Y1, Y3
	VBROADCASTSS fExpC3<>(SB), Y4
	VFMADD213PS Y4, Y1, Y3
	VFMADD213PS Y13, Y1, Y3
	VFMADD213PS Y12, Y1, Y3
	VFMADD213PS Y12, Y1, Y3

	VPADDD Y14, Y5, Y5
	VPSLLD $23, Y5, Y5
	VMULPS Y5, Y3, Y3
	VANDPS Y6, Y3, Y3
	VSUBPS Y12, Y3, Y3
	VMULPS Y15, Y3, Y3

	VCMPPS $14, Y7, Y0, Y2
	VBLENDVPS Y2, Y0, Y3, Y3
	VMOVUPS Y3, (DI)

	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ ef_loop
ef_done:
	VZEROUPPER
	RET

TEXT ·eluBwdAVX(SB), NOSPLIT, $0-44
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ y+16(FP), DX
	MOVQ grad+24(FP), R8
	MOVQ n+32(FP), CX
	VBROADCASTSS alpha+40(FP), Y4
	VXORPS Y5, Y5, Y5
	SHRQ $3, CX
	JZ eb_done
eb_loop:
	VMOVUPS (SI), Y0
	VMOVUPS (R8), Y1
	VMOVUPS (DX), Y2
	VADDPS Y4, Y2, Y2
	VMULPS Y1, Y2, Y2
	VCMPPS $14, Y5, Y0, Y3
	VBLENDVPS Y3, Y1, Y2, Y2
	VADDPS (DI), Y2, Y2
	VMOVUPS Y2, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, R8
	ADDQ $32, DI
	DECQ CX
	JNZ eb_loop
eb_done:
	VZEROUPPER
	RET

TEXT ·geluApproxFwdAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ gaf_done

	VBROADCASTSS fInvLn2<>(SB), Y10
	VBROADCASTSS fLn2Hi<>(SB), Y11
	VBROADCASTSS fLn2Lo<>(SB), Y12
	VBROADCASTSS fOne<>(SB), Y13
	VBROADCASTSS fHalf<>(SB), Y14
	VPBROADCASTD i127<>(SB), Y15

gaf_loop:
	VMOVUPS (SI), Y0
	VMULPS Y0, Y0, Y1
	VBROADCASTSS fGeluCoeff<>(SB), Y2
	VFMADD213PS Y13, Y1, Y2
	VMULPS Y0, Y2, Y2
	VBROADCASTSS fSqrt2OverPi<>(SB), Y3
	VMULPS Y3, Y2, Y2

	VBROADCASTSS fAbsMask<>(SB), Y4
	VANDPS Y4, Y2, Y1
	VBROADCASTSS fNegTwo<>(SB), Y5
	VMULPS Y5, Y1, Y1
	VBROADCASTSS fExpMin<>(SB), Y6
	VCMPPS $13, Y6, Y1, Y7
	VMAXPS Y1, Y6, Y1

	VMULPS Y10, Y1, Y3
	VROUNDPS $0, Y3, Y3
	VCVTPS2DQ Y3, Y8
	VFNMADD231PS Y11, Y3, Y1
	VFNMADD231PS Y12, Y3, Y1

	VBROADCASTSS fExpC5<>(SB), Y4
	VBROADCASTSS fExpC4<>(SB), Y5
	VBROADCASTSS fExpC3<>(SB), Y6
	VFMADD213PS Y5, Y1, Y4
	VFMADD213PS Y6, Y1, Y4
	VFMADD213PS Y14, Y1, Y4
	VFMADD213PS Y13, Y1, Y4
	VFMADD213PS Y13, Y1, Y4
	VPADDD Y15, Y8, Y8
	VPSLLD $23, Y8, Y8
	VMULPS Y8, Y4, Y4
	VANDPS Y7, Y4, Y4

	VSUBPS Y4, Y13, Y5
	VADDPS Y4, Y13, Y6
	VDIVPS Y6, Y5, Y5
	VBROADCASTSS fSignMask<>(SB), Y7
	VANDPS Y7, Y2, Y7
	VXORPS Y7, Y5, Y5

	VADDPS Y13, Y5, Y5
	VMULPS Y14, Y5, Y5
	VMULPS Y0, Y5, Y5
	VMOVUPS Y5, (DI)

	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ gaf_loop
gaf_done:
	VZEROUPPER
	RET

TEXT ·geluApproxBwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ gab_done

	VBROADCASTSS fInvLn2<>(SB), Y10
	VBROADCASTSS fLn2Hi<>(SB), Y11
	VBROADCASTSS fLn2Lo<>(SB), Y12
	VBROADCASTSS fOne<>(SB), Y13
	VBROADCASTSS fHalf<>(SB), Y14
	VPBROADCASTD i127<>(SB), Y15

gab_loop:
	VMOVUPS (SI), Y0
	VMULPS Y0, Y0, Y9
	VBROADCASTSS fGeluCoeff<>(SB), Y2
	VFMADD213PS Y13, Y9, Y2
	VMULPS Y0, Y2, Y2
	VBROADCASTSS fSqrt2OverPi<>(SB), Y3
	VMULPS Y3, Y2, Y2

	VBROADCASTSS fAbsMask<>(SB), Y4
	VANDPS Y4, Y2, Y1
	VBROADCASTSS fNegTwo<>(SB), Y5
	VMULPS Y5, Y1, Y1
	VBROADCASTSS fExpMin<>(SB), Y6
	VCMPPS $13, Y6, Y1, Y7
	VMAXPS Y1, Y6, Y1

	VMULPS Y10, Y1, Y3
	VROUNDPS $0, Y3, Y3
	VCVTPS2DQ Y3, Y8
	VFNMADD231PS Y11, Y3, Y1
	VFNMADD231PS Y12, Y3, Y1

	VBROADCASTSS fExpC5<>(SB), Y4
	VBROADCASTSS fExpC4<>(SB), Y5
	VBROADCASTSS fExpC3<>(SB), Y6
	VFMADD213PS Y5, Y1, Y4
	VFMADD213PS Y6, Y1, Y4
	VFMADD213PS Y14, Y1, Y4
	VFMADD213PS Y13, Y1, Y4
	VFMADD213PS Y13, Y1, Y4
	VPADDD Y15, Y8, Y8
	VPSLLD $23, Y8, Y8
	VMULPS Y8, Y4, Y4
	VANDPS Y7, Y4, Y4

	VSUBPS Y4, Y13, Y5
	VADDPS Y4, Y13, Y6
	VDIVPS Y6, Y5, Y5
	VBROADCASTSS fSignMask<>(SB), Y7
	VANDPS Y7, Y2, Y7
	VXORPS Y7, Y5, Y5

	// 0.5*(1+th) + 0.5*x*(1-th^2)*sqrt2OverPi*(1+3*0.044715*x^2)
	VMULPS Y5, Y5, Y6
	VSUBPS Y6, Y13, Y6
	VBROADCASTSS fGelu3Coeff<>(SB), Y7
	VFMADD213PS Y13, Y9, Y7
	VBROADCASTSS fSqrt2OverPi<>(SB), Y8
	VMULPS Y8, Y7, Y7
	VMULPS Y6, Y7, Y7
	VMULPS Y0, Y7, Y7
	VADDPS Y13, Y5, Y5
	VADDPS Y7, Y5, Y5
	VMULPS Y14, Y5, Y5

	VMOVUPS (DI), Y1
	VFMADD231PS (DX), Y5, Y1
	VMOVUPS Y1, (DI)

	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ gab_loop
gab_done:
	VZEROUPPER
	RET

TEXT ·dotInt8F32x4AVX(SB), NOSPLIT, $0-56
	MOVQ x0+0(FP), SI
	MOVQ x1+8(FP), DX
	MOVQ x2+16(FP), DI
	MOVQ x3+24(FP), R9
	MOVQ q+32(FP), R8
	MOVQ n+40(FP), CX
	MOVQ out+48(FP), R10
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	SHRQ $3, CX
	JZ di8x4_done
di8x4_loop:
	VPMOVSXBD (R8), Y4
	VCVTDQ2PS Y4, Y4
	VFMADD231PS (SI), Y4, Y0
	VFMADD231PS (DX), Y4, Y1
	VFMADD231PS (DI), Y4, Y2
	VFMADD231PS (R9), Y4, Y3
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	ADDQ $32, R9
	ADDQ $8, R8
	DECQ CX
	JNZ di8x4_loop
di8x4_done:
	VEXTRACTF128 $1, Y0, X4
	VADDPS X4, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, 0(R10)

	VEXTRACTF128 $1, Y1, X4
	VADDPS X4, X1, X1
	VHADDPS X1, X1, X1
	VHADDPS X1, X1, X1
	VMOVSS X1, 4(R10)

	VEXTRACTF128 $1, Y2, X4
	VADDPS X4, X2, X2
	VHADDPS X2, X2, X2
	VHADDPS X2, X2, X2
	VMOVSS X2, 8(R10)

	VEXTRACTF128 $1, Y3, X4
	VADDPS X4, X3, X3
	VHADDPS X3, X3, X3
	VHADDPS X3, X3, X3
	VMOVSS X3, 12(R10)

	VZEROUPPER
	RET
TEXT ·transpose8x8AVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ dstStride+16(FP), R8
	MOVQ srcStride+24(FP), R9
	SHLQ $2, R8
	SHLQ $2, R9

	VMOVUPS (SI), Y0
	ADDQ R9, SI
	VMOVUPS (SI), Y1
	ADDQ R9, SI
	VMOVUPS (SI), Y2
	ADDQ R9, SI
	VMOVUPS (SI), Y3
	ADDQ R9, SI
	VMOVUPS (SI), Y4
	ADDQ R9, SI
	VMOVUPS (SI), Y5
	ADDQ R9, SI
	VMOVUPS (SI), Y6
	ADDQ R9, SI
	VMOVUPS (SI), Y7

	VUNPCKLPS Y1, Y0, Y8
	VUNPCKHPS Y1, Y0, Y9
	VUNPCKLPS Y3, Y2, Y10
	VUNPCKHPS Y3, Y2, Y11
	VUNPCKLPS Y5, Y4, Y12
	VUNPCKHPS Y5, Y4, Y13
	VUNPCKLPS Y7, Y6, Y14
	VUNPCKHPS Y7, Y6, Y15

	VSHUFPS $0x44, Y10, Y8, Y0
	VSHUFPS $0xEE, Y10, Y8, Y1
	VSHUFPS $0x44, Y11, Y9, Y2
	VSHUFPS $0xEE, Y11, Y9, Y3
	VSHUFPS $0x44, Y14, Y12, Y4
	VSHUFPS $0xEE, Y14, Y12, Y5
	VSHUFPS $0x44, Y15, Y13, Y6
	VSHUFPS $0xEE, Y15, Y13, Y7

	VPERM2F128 $0x20, Y4, Y0, Y8
	VPERM2F128 $0x20, Y5, Y1, Y9
	VPERM2F128 $0x20, Y6, Y2, Y10
	VPERM2F128 $0x20, Y7, Y3, Y11
	VPERM2F128 $0x31, Y4, Y0, Y12
	VPERM2F128 $0x31, Y5, Y1, Y13
	VPERM2F128 $0x31, Y6, Y2, Y14
	VPERM2F128 $0x31, Y7, Y3, Y15

	VMOVUPS Y8, (DI)
	ADDQ R8, DI
	VMOVUPS Y9, (DI)
	ADDQ R8, DI
	VMOVUPS Y10, (DI)
	ADDQ R8, DI
	VMOVUPS Y11, (DI)
	ADDQ R8, DI
	VMOVUPS Y12, (DI)
	ADDQ R8, DI
	VMOVUPS Y13, (DI)
	ADDQ R8, DI
	VMOVUPS Y14, (DI)
	ADDQ R8, DI
	VMOVUPS Y15, (DI)

	VZEROUPPER
	RET

TEXT ·transpose8x8AddAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ dstStride+16(FP), R8
	MOVQ srcStride+24(FP), R9
	SHLQ $2, R8
	SHLQ $2, R9

	VMOVUPS (SI), Y0
	ADDQ R9, SI
	VMOVUPS (SI), Y1
	ADDQ R9, SI
	VMOVUPS (SI), Y2
	ADDQ R9, SI
	VMOVUPS (SI), Y3
	ADDQ R9, SI
	VMOVUPS (SI), Y4
	ADDQ R9, SI
	VMOVUPS (SI), Y5
	ADDQ R9, SI
	VMOVUPS (SI), Y6
	ADDQ R9, SI
	VMOVUPS (SI), Y7

	VUNPCKLPS Y1, Y0, Y8
	VUNPCKHPS Y1, Y0, Y9
	VUNPCKLPS Y3, Y2, Y10
	VUNPCKHPS Y3, Y2, Y11
	VUNPCKLPS Y5, Y4, Y12
	VUNPCKHPS Y5, Y4, Y13
	VUNPCKLPS Y7, Y6, Y14
	VUNPCKHPS Y7, Y6, Y15

	VSHUFPS $0x44, Y10, Y8, Y0
	VSHUFPS $0xEE, Y10, Y8, Y1
	VSHUFPS $0x44, Y11, Y9, Y2
	VSHUFPS $0xEE, Y11, Y9, Y3
	VSHUFPS $0x44, Y14, Y12, Y4
	VSHUFPS $0xEE, Y14, Y12, Y5
	VSHUFPS $0x44, Y15, Y13, Y6
	VSHUFPS $0xEE, Y15, Y13, Y7

	VPERM2F128 $0x20, Y4, Y0, Y8
	VPERM2F128 $0x20, Y5, Y1, Y9
	VPERM2F128 $0x20, Y6, Y2, Y10
	VPERM2F128 $0x20, Y7, Y3, Y11
	VPERM2F128 $0x31, Y4, Y0, Y12
	VPERM2F128 $0x31, Y5, Y1, Y13
	VPERM2F128 $0x31, Y6, Y2, Y14
	VPERM2F128 $0x31, Y7, Y3, Y15

	VADDPS (DI), Y8, Y8
	VMOVUPS Y8, (DI)
	ADDQ R8, DI
	VADDPS (DI), Y9, Y9
	VMOVUPS Y9, (DI)
	ADDQ R8, DI
	VADDPS (DI), Y10, Y10
	VMOVUPS Y10, (DI)
	ADDQ R8, DI
	VADDPS (DI), Y11, Y11
	VMOVUPS Y11, (DI)
	ADDQ R8, DI
	VADDPS (DI), Y12, Y12
	VMOVUPS Y12, (DI)
	ADDQ R8, DI
	VADDPS (DI), Y13, Y13
	VMOVUPS Y13, (DI)
	ADDQ R8, DI
	VADDPS (DI), Y14, Y14
	VMOVUPS Y14, (DI)
	ADDQ R8, DI
	VADDPS (DI), Y15, Y15
	VMOVUPS Y15, (DI)

	VZEROUPPER
	RET

TEXT ·dotInt8F32o4AVX(SB), NOSPLIT, $0-56
	MOVQ x+0(FP), SI
	MOVQ q0+8(FP), R8
	MOVQ q1+16(FP), DX
	MOVQ q2+24(FP), DI
	MOVQ q3+32(FP), R9
	MOVQ n+40(FP), CX
	MOVQ out+48(FP), R10
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	SHRQ $3, CX
	JZ di8o4_done
di8o4_loop:
	VMOVUPS (SI), Y4
	VPMOVSXBD (R8), Y5
	VCVTDQ2PS Y5, Y5
	VFMADD231PS Y4, Y5, Y0
	VPMOVSXBD (DX), Y5
	VCVTDQ2PS Y5, Y5
	VFMADD231PS Y4, Y5, Y1
	VPMOVSXBD (DI), Y5
	VCVTDQ2PS Y5, Y5
	VFMADD231PS Y4, Y5, Y2
	VPMOVSXBD (R9), Y5
	VCVTDQ2PS Y5, Y5
	VFMADD231PS Y4, Y5, Y3
	ADDQ $32, SI
	ADDQ $8, R8
	ADDQ $8, DX
	ADDQ $8, DI
	ADDQ $8, R9
	DECQ CX
	JNZ di8o4_loop
di8o4_done:
	VEXTRACTF128 $1, Y0, X4
	VADDPS X4, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, 0(R10)

	VEXTRACTF128 $1, Y1, X4
	VADDPS X4, X1, X1
	VHADDPS X1, X1, X1
	VHADDPS X1, X1, X1
	VMOVSS X1, 4(R10)

	VEXTRACTF128 $1, Y2, X4
	VADDPS X4, X2, X2
	VHADDPS X2, X2, X2
	VHADDPS X2, X2, X2
	VMOVSS X2, 8(R10)

	VEXTRACTF128 $1, Y3, X4
	VADDPS X4, X3, X3
	VHADDPS X3, X3, X3
	VHADDPS X3, X3, X3
	VMOVSS X3, 12(R10)

	VZEROUPPER
	RET
TEXT ·dotInt4F32AVX(SB), NOSPLIT, $0-28
	MOVQ x+0(FP), SI
	MOVQ packed+8(FP), DX
	MOVQ n+16(FP), CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	SHRQ $4, CX
	JZ di4_done
	VPBROADCASTD iNibbleMask<>(SB), Y14
	VPBROADCASTD iEight<>(SB), Y15
di4_loop:
	VPMOVZXBD (DX), Y4
	VPAND Y14, Y4, Y5
	VPSRLD $4, Y4, Y6
	VPSUBD Y15, Y5, Y5
	VPSUBD Y15, Y6, Y6
	VCVTDQ2PS Y5, Y5
	VCVTDQ2PS Y6, Y6
	VFMADD231PS (SI), Y5, Y0
	VFMADD231PS 32(SI), Y6, Y1
	ADDQ $64, SI
	ADDQ $8, DX
	DECQ CX
	JNZ di4_loop
	VADDPS Y1, Y0, Y0
di4_done:
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, ret+24(FP)
	VZEROUPPER
	RET

TEXT ·dotInt4F32o4AVX(SB), NOSPLIT, $0-56
	MOVQ x+0(FP), SI
	MOVQ p0+8(FP), R8
	MOVQ p1+16(FP), DX
	MOVQ p2+24(FP), DI
	MOVQ p3+32(FP), R9
	MOVQ n+40(FP), CX
	MOVQ out+48(FP), R10
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	SHRQ $4, CX
	JZ di4o4_done
	VPBROADCASTD iNibbleMask<>(SB), Y14
	VPBROADCASTD iEight<>(SB), Y15
di4o4_loop:
	VMOVUPS (SI), Y8
	VMOVUPS 32(SI), Y9

	VPMOVZXBD (R8), Y4
	VPAND Y14, Y4, Y5
	VPSRLD $4, Y4, Y6
	VPSUBD Y15, Y5, Y5
	VPSUBD Y15, Y6, Y6
	VCVTDQ2PS Y5, Y5
	VCVTDQ2PS Y6, Y6
	VFMADD231PS Y8, Y5, Y0
	VFMADD231PS Y9, Y6, Y0

	VPMOVZXBD (DX), Y4
	VPAND Y14, Y4, Y5
	VPSRLD $4, Y4, Y6
	VPSUBD Y15, Y5, Y5
	VPSUBD Y15, Y6, Y6
	VCVTDQ2PS Y5, Y5
	VCVTDQ2PS Y6, Y6
	VFMADD231PS Y8, Y5, Y1
	VFMADD231PS Y9, Y6, Y1

	VPMOVZXBD (DI), Y4
	VPAND Y14, Y4, Y5
	VPSRLD $4, Y4, Y6
	VPSUBD Y15, Y5, Y5
	VPSUBD Y15, Y6, Y6
	VCVTDQ2PS Y5, Y5
	VCVTDQ2PS Y6, Y6
	VFMADD231PS Y8, Y5, Y2
	VFMADD231PS Y9, Y6, Y2

	VPMOVZXBD (R9), Y4
	VPAND Y14, Y4, Y5
	VPSRLD $4, Y4, Y6
	VPSUBD Y15, Y5, Y5
	VPSUBD Y15, Y6, Y6
	VCVTDQ2PS Y5, Y5
	VCVTDQ2PS Y6, Y6
	VFMADD231PS Y8, Y5, Y3
	VFMADD231PS Y9, Y6, Y3

	ADDQ $64, SI
	ADDQ $8, R8
	ADDQ $8, DX
	ADDQ $8, DI
	ADDQ $8, R9
	DECQ CX
	JNZ di4o4_loop
di4o4_done:
	VEXTRACTF128 $1, Y0, X4
	VADDPS X4, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, 0(R10)

	VEXTRACTF128 $1, Y1, X4
	VADDPS X4, X1, X1
	VHADDPS X1, X1, X1
	VHADDPS X1, X1, X1
	VMOVSS X1, 4(R10)

	VEXTRACTF128 $1, Y2, X4
	VADDPS X4, X2, X2
	VHADDPS X2, X2, X2
	VHADDPS X2, X2, X2
	VMOVSS X2, 8(R10)

	VEXTRACTF128 $1, Y3, X4
	VADDPS X4, X3, X3
	VHADDPS X3, X3, X3
	VHADDPS X3, X3, X3
	VMOVSS X3, 12(R10)

	VZEROUPPER
	RET
TEXT ·dotInt4F32x4AVX(SB), NOSPLIT, $0-56
	MOVQ x0+0(FP), SI
	MOVQ x1+8(FP), DX
	MOVQ x2+16(FP), DI
	MOVQ x3+24(FP), R9
	MOVQ packed+32(FP), R8
	MOVQ n+40(FP), CX
	MOVQ out+48(FP), R10
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	SHRQ $4, CX
	JZ di4x4_done
	VPBROADCASTD iNibbleMask<>(SB), Y14
	VPBROADCASTD iEight<>(SB), Y15
di4x4_loop:
	VPMOVZXBD (R8), Y4
	VPAND Y14, Y4, Y5
	VPSRLD $4, Y4, Y6
	VPSUBD Y15, Y5, Y5
	VPSUBD Y15, Y6, Y6
	VCVTDQ2PS Y5, Y5
	VCVTDQ2PS Y6, Y6
	VFMADD231PS (SI), Y5, Y0
	VFMADD231PS 32(SI), Y6, Y0
	VFMADD231PS (DX), Y5, Y1
	VFMADD231PS 32(DX), Y6, Y1
	VFMADD231PS (DI), Y5, Y2
	VFMADD231PS 32(DI), Y6, Y2
	VFMADD231PS (R9), Y5, Y3
	VFMADD231PS 32(R9), Y6, Y3
	ADDQ $64, SI
	ADDQ $64, DX
	ADDQ $64, DI
	ADDQ $64, R9
	ADDQ $8, R8
	DECQ CX
	JNZ di4x4_loop
di4x4_done:
	VEXTRACTF128 $1, Y0, X4
	VADDPS X4, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, 0(R10)

	VEXTRACTF128 $1, Y1, X4
	VADDPS X4, X1, X1
	VHADDPS X1, X1, X1
	VHADDPS X1, X1, X1
	VMOVSS X1, 4(R10)

	VEXTRACTF128 $1, Y2, X4
	VADDPS X4, X2, X2
	VHADDPS X2, X2, X2
	VHADDPS X2, X2, X2
	VMOVSS X2, 8(R10)

	VEXTRACTF128 $1, Y3, X4
	VADDPS X4, X3, X3
	VHADDPS X3, X3, X3
	VHADDPS X3, X3, X3
	VMOVSS X3, 12(R10)

	VZEROUPPER
	RET

// dotInt4GroupsF32o4AVX accumulates all full groups of 1 x row against 4 int4 rows.
// args layout: 0:x, 8..32:p0..p3, 40..64:sc0..sc3, 72:out, 80:groupBlocks, 88:numGroups.
TEXT ·dotInt4GroupsF32o4AVX(SB), NOSPLIT, $0-8
	MOVQ args+0(FP), R11
	MOVQ 0(R11), SI
	MOVQ 8(R11), R8
	MOVQ 16(R11), DX
	MOVQ 24(R11), DI
	MOVQ 32(R11), R9
	MOVQ 80(R11), R10
	MOVQ 88(R11), R13
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	TESTQ R13, R13
	JZ di4go4_done
	SHLQ $2, R13
	XORQ R12, R12
	VPBROADCASTD iNibbleMask<>(SB), Y14
	VPBROADCASTD iEight<>(SB), Y15
di4go4_group:
	VXORPS Y10, Y10, Y10
	VXORPS Y11, Y11, Y11
	VXORPS Y12, Y12, Y12
	VXORPS Y13, Y13, Y13
	MOVQ R10, CX
di4go4_inner:
	VMOVUPS (SI), Y8
	VMOVUPS 32(SI), Y9

	VPMOVZXBD (R8), Y4
	VPAND Y14, Y4, Y5
	VPSRLD $4, Y4, Y6
	VPSUBD Y15, Y5, Y5
	VPSUBD Y15, Y6, Y6
	VCVTDQ2PS Y5, Y5
	VCVTDQ2PS Y6, Y6
	VFMADD231PS Y8, Y5, Y10
	VFMADD231PS Y9, Y6, Y10

	VPMOVZXBD (DX), Y4
	VPAND Y14, Y4, Y5
	VPSRLD $4, Y4, Y6
	VPSUBD Y15, Y5, Y5
	VPSUBD Y15, Y6, Y6
	VCVTDQ2PS Y5, Y5
	VCVTDQ2PS Y6, Y6
	VFMADD231PS Y8, Y5, Y11
	VFMADD231PS Y9, Y6, Y11

	VPMOVZXBD (DI), Y4
	VPAND Y14, Y4, Y5
	VPSRLD $4, Y4, Y6
	VPSUBD Y15, Y5, Y5
	VPSUBD Y15, Y6, Y6
	VCVTDQ2PS Y5, Y5
	VCVTDQ2PS Y6, Y6
	VFMADD231PS Y8, Y5, Y12
	VFMADD231PS Y9, Y6, Y12

	VPMOVZXBD (R9), Y4
	VPAND Y14, Y4, Y5
	VPSRLD $4, Y4, Y6
	VPSUBD Y15, Y5, Y5
	VPSUBD Y15, Y6, Y6
	VCVTDQ2PS Y5, Y5
	VCVTDQ2PS Y6, Y6
	VFMADD231PS Y8, Y5, Y13
	VFMADD231PS Y9, Y6, Y13

	ADDQ $64, SI
	ADDQ $8, R8
	ADDQ $8, DX
	ADDQ $8, DI
	ADDQ $8, R9
	DECQ CX
	JNZ di4go4_inner

	MOVQ 40(R11), AX
	VBROADCASTSS (AX)(R12*1), Y7
	VFMADD231PS Y7, Y10, Y0
	MOVQ 48(R11), AX
	VBROADCASTSS (AX)(R12*1), Y7
	VFMADD231PS Y7, Y11, Y1
	MOVQ 56(R11), AX
	VBROADCASTSS (AX)(R12*1), Y7
	VFMADD231PS Y7, Y12, Y2
	MOVQ 64(R11), AX
	VBROADCASTSS (AX)(R12*1), Y7
	VFMADD231PS Y7, Y13, Y3

	ADDQ $4, R12
	CMPQ R12, R13
	JB di4go4_group
di4go4_done:
	MOVQ 72(R11), R10
	VEXTRACTF128 $1, Y0, X4
	VADDPS X4, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, 0(R10)

	VEXTRACTF128 $1, Y1, X4
	VADDPS X4, X1, X1
	VHADDPS X1, X1, X1
	VHADDPS X1, X1, X1
	VMOVSS X1, 4(R10)

	VEXTRACTF128 $1, Y2, X4
	VADDPS X4, X2, X2
	VHADDPS X2, X2, X2
	VHADDPS X2, X2, X2
	VMOVSS X2, 8(R10)

	VEXTRACTF128 $1, Y3, X4
	VADDPS X4, X3, X3
	VHADDPS X3, X3, X3
	VHADDPS X3, X3, X3
	VMOVSS X3, 12(R10)

	VZEROUPPER
	RET

// dotInt4GroupsF32x4AVX accumulates all full groups of 4 x rows against 1 int4 row.
TEXT ·dotInt4GroupsF32x4AVX(SB), NOSPLIT, $0-72
	MOVQ x0+0(FP), SI
	MOVQ x1+8(FP), DX
	MOVQ x2+16(FP), DI
	MOVQ x3+24(FP), R9
	MOVQ packed+32(FP), R8
	MOVQ scales+40(FP), R10
	MOVQ groupBlocks+48(FP), R11
	MOVQ numGroups+56(FP), R12
	MOVQ out+64(FP), R13
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	TESTQ R12, R12
	JZ di4gx4_done
	VPBROADCASTD iNibbleMask<>(SB), Y14
	VPBROADCASTD iEight<>(SB), Y15
di4gx4_group:
	VXORPS Y10, Y10, Y10
	VXORPS Y11, Y11, Y11
	VXORPS Y12, Y12, Y12
	VXORPS Y13, Y13, Y13
	MOVQ R11, CX
di4gx4_inner:
	VPMOVZXBD (R8), Y4
	VPAND Y14, Y4, Y5
	VPSRLD $4, Y4, Y6
	VPSUBD Y15, Y5, Y5
	VPSUBD Y15, Y6, Y6
	VCVTDQ2PS Y5, Y5
	VCVTDQ2PS Y6, Y6
	VFMADD231PS (SI), Y5, Y10
	VFMADD231PS 32(SI), Y6, Y10
	VFMADD231PS (DX), Y5, Y11
	VFMADD231PS 32(DX), Y6, Y11
	VFMADD231PS (DI), Y5, Y12
	VFMADD231PS 32(DI), Y6, Y12
	VFMADD231PS (R9), Y5, Y13
	VFMADD231PS 32(R9), Y6, Y13
	ADDQ $64, SI
	ADDQ $64, DX
	ADDQ $64, DI
	ADDQ $64, R9
	ADDQ $8, R8
	DECQ CX
	JNZ di4gx4_inner

	VBROADCASTSS (R10), Y7
	VFMADD231PS Y7, Y10, Y0
	VFMADD231PS Y7, Y11, Y1
	VFMADD231PS Y7, Y12, Y2
	VFMADD231PS Y7, Y13, Y3
	ADDQ $4, R10
	DECQ R12
	JNZ di4gx4_group
di4gx4_done:
	VEXTRACTF128 $1, Y0, X4
	VADDPS X4, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, 0(R13)

	VEXTRACTF128 $1, Y1, X4
	VADDPS X4, X1, X1
	VHADDPS X1, X1, X1
	VHADDPS X1, X1, X1
	VMOVSS X1, 4(R13)

	VEXTRACTF128 $1, Y2, X4
	VADDPS X4, X2, X2
	VHADDPS X2, X2, X2
	VHADDPS X2, X2, X2
	VMOVSS X2, 8(R13)

	VEXTRACTF128 $1, Y3, X4
	VADDPS X4, X3, X3
	VHADDPS X3, X3, X3
	VHADDPS X3, X3, X3
	VMOVSS X3, 12(R13)

	VZEROUPPER
	RET

// binMaxAVX: dst[i] = max(a[i], b[i]) with NaN propagation and +0 for mixed zeros.
TEXT ·binMaxAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ b+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ bmax_done
	VXORPS Y8, Y8, Y8
	CMPQ CX, $2
	JB bmax_tail
bmax_loop2:
	VMOVUPS (SI), Y0
	VMOVUPS (DX), Y1
	VMAXPS Y1, Y0, Y2
	VCMPPS $0, Y8, Y0, Y3
	VCMPPS $0, Y8, Y1, Y4
	VANDPS Y4, Y3, Y3
	VANDPS Y1, Y0, Y5
	VBLENDVPS Y3, Y5, Y2, Y2
	VCMPPS $3, Y0, Y0, Y6
	VCMPPS $3, Y1, Y1, Y7
	VORPS Y7, Y6, Y6
	VADDPS Y1, Y0, Y5
	VBLENDVPS Y6, Y5, Y2, Y2
	VMOVUPS Y2, (DI)

	VMOVUPS 32(SI), Y0
	VMOVUPS 32(DX), Y1
	VMAXPS Y1, Y0, Y2
	VCMPPS $0, Y8, Y0, Y3
	VCMPPS $0, Y8, Y1, Y4
	VANDPS Y4, Y3, Y3
	VANDPS Y1, Y0, Y5
	VBLENDVPS Y3, Y5, Y2, Y2
	VCMPPS $3, Y0, Y0, Y6
	VCMPPS $3, Y1, Y1, Y7
	VORPS Y7, Y6, Y6
	VADDPS Y1, Y0, Y5
	VBLENDVPS Y6, Y5, Y2, Y2
	VMOVUPS Y2, 32(DI)

	ADDQ $64, SI
	ADDQ $64, DX
	ADDQ $64, DI
	SUBQ $2, CX
	CMPQ CX, $2
	JAE bmax_loop2
	TESTQ CX, CX
	JZ bmax_done
bmax_tail:
	VMOVUPS (SI), Y0
	VMOVUPS (DX), Y1
	VMAXPS Y1, Y0, Y2
	VCMPPS $0, Y8, Y0, Y3
	VCMPPS $0, Y8, Y1, Y4
	VANDPS Y4, Y3, Y3
	VANDPS Y1, Y0, Y5
	VBLENDVPS Y3, Y5, Y2, Y2
	VCMPPS $3, Y0, Y0, Y6
	VCMPPS $3, Y1, Y1, Y7
	VORPS Y7, Y6, Y6
	VADDPS Y1, Y0, Y5
	VBLENDVPS Y6, Y5, Y2, Y2
	VMOVUPS Y2, (DI)
bmax_done:
	VZEROUPPER
	RET

// binMinAVX: dst[i] = min(a[i], b[i]) with NaN propagation and -0 for mixed zeros.
TEXT ·binMinAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ b+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ bmin_done
	VXORPS Y8, Y8, Y8
	CMPQ CX, $2
	JB bmin_tail
bmin_loop2:
	VMOVUPS (SI), Y0
	VMOVUPS (DX), Y1
	VMINPS Y1, Y0, Y2
	VCMPPS $0, Y8, Y0, Y3
	VCMPPS $0, Y8, Y1, Y4
	VANDPS Y4, Y3, Y3
	VORPS Y1, Y0, Y5
	VBLENDVPS Y3, Y5, Y2, Y2
	VCMPPS $3, Y0, Y0, Y6
	VCMPPS $3, Y1, Y1, Y7
	VORPS Y7, Y6, Y6
	VADDPS Y1, Y0, Y5
	VBLENDVPS Y6, Y5, Y2, Y2
	VMOVUPS Y2, (DI)

	VMOVUPS 32(SI), Y0
	VMOVUPS 32(DX), Y1
	VMINPS Y1, Y0, Y2
	VCMPPS $0, Y8, Y0, Y3
	VCMPPS $0, Y8, Y1, Y4
	VANDPS Y4, Y3, Y3
	VORPS Y1, Y0, Y5
	VBLENDVPS Y3, Y5, Y2, Y2
	VCMPPS $3, Y0, Y0, Y6
	VCMPPS $3, Y1, Y1, Y7
	VORPS Y7, Y6, Y6
	VADDPS Y1, Y0, Y5
	VBLENDVPS Y6, Y5, Y2, Y2
	VMOVUPS Y2, 32(DI)

	ADDQ $64, SI
	ADDQ $64, DX
	ADDQ $64, DI
	SUBQ $2, CX
	CMPQ CX, $2
	JAE bmin_loop2
	TESTQ CX, CX
	JZ bmin_done
bmin_tail:
	VMOVUPS (SI), Y0
	VMOVUPS (DX), Y1
	VMINPS Y1, Y0, Y2
	VCMPPS $0, Y8, Y0, Y3
	VCMPPS $0, Y8, Y1, Y4
	VANDPS Y4, Y3, Y3
	VORPS Y1, Y0, Y5
	VBLENDVPS Y3, Y5, Y2, Y2
	VCMPPS $3, Y0, Y0, Y6
	VCMPPS $3, Y1, Y1, Y7
	VORPS Y7, Y6, Y6
	VADDPS Y1, Y0, Y5
	VBLENDVPS Y6, Y5, Y2, Y2
	VMOVUPS Y2, (DI)
bmin_done:
	VZEROUPPER
	RET

// mseLossFwdAVX: returns sum((pred-target)^2) over 8*floor(n/8) elements.
TEXT ·mseLossFwdAVX(SB), NOSPLIT, $0-28
	MOVQ pred+0(FP), SI
	MOVQ target+8(FP), DX
	MOVQ n+16(FP), CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	SHRQ $3, CX
	JZ msef_done
	CMPQ CX, $2
	JB msef_tail
msef_loop2:
	VMOVUPS (SI), Y2
	VSUBPS (DX), Y2, Y2
	VFMADD231PS Y2, Y2, Y0
	VMOVUPS 32(SI), Y3
	VSUBPS 32(DX), Y3, Y3
	VFMADD231PS Y3, Y3, Y1
	ADDQ $64, SI
	ADDQ $64, DX
	SUBQ $2, CX
	CMPQ CX, $2
	JAE msef_loop2
	VADDPS Y1, Y0, Y0
	TESTQ CX, CX
	JZ msef_done
msef_tail:
	VMOVUPS (SI), Y2
	VSUBPS (DX), Y2, Y2
	VFMADD231PS Y2, Y2, Y0
msef_done:
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, ret+24(FP)
	VZEROUPPER
	RET

// mseLossBwdAVX: dx[i] += scale*(pred[i]-target[i]) over 8*floor(n/8) elements.
TEXT ·mseLossBwdAVX(SB), NOSPLIT, $0-36
	MOVQ dx+0(FP), DI
	MOVQ pred+8(FP), SI
	MOVQ target+16(FP), DX
	MOVQ n+24(FP), CX
	VBROADCASTSS scale+32(FP), Y1
	SHRQ $3, CX
	JZ mseb_done
mseb_loop:
	VMOVUPS (SI), Y0
	VSUBPS (DX), Y0, Y0
	VMULPS Y1, Y0, Y0
	VADDPS (DI), Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ mseb_loop
mseb_done:
	VZEROUPPER
	RET

// l1LossFwdAVX: returns sum(|pred-target|) over 8*floor(n/8) elements.
TEXT ·l1LossFwdAVX(SB), NOSPLIT, $0-28
	MOVQ pred+0(FP), SI
	MOVQ target+8(FP), DX
	MOVQ n+16(FP), CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VBROADCASTSS fAbsMask<>(SB), Y5
	SHRQ $3, CX
	JZ l1f_done
	CMPQ CX, $2
	JB l1f_tail
l1f_loop2:
	VMOVUPS (SI), Y2
	VSUBPS (DX), Y2, Y2
	VANDPS Y5, Y2, Y2
	VADDPS Y2, Y0, Y0
	VMOVUPS 32(SI), Y3
	VSUBPS 32(DX), Y3, Y3
	VANDPS Y5, Y3, Y3
	VADDPS Y3, Y1, Y1
	ADDQ $64, SI
	ADDQ $64, DX
	SUBQ $2, CX
	CMPQ CX, $2
	JAE l1f_loop2
	VADDPS Y1, Y0, Y0
	TESTQ CX, CX
	JZ l1f_done
l1f_tail:
	VMOVUPS (SI), Y2
	VSUBPS (DX), Y2, Y2
	VANDPS Y5, Y2, Y2
	VADDPS Y2, Y0, Y0
l1f_done:
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, ret+24(FP)
	VZEROUPPER
	RET

// l1LossBwdAVX: dx[i] += sign(pred-target)*scale over 8*floor(n/8) elements.
TEXT ·l1LossBwdAVX(SB), NOSPLIT, $0-36
	MOVQ dx+0(FP), DI
	MOVQ pred+8(FP), SI
	MOVQ target+16(FP), DX
	MOVQ n+24(FP), CX
	VBROADCASTSS scale+32(FP), Y4
	VBROADCASTSS fSignMask<>(SB), Y5
	VXORPS Y5, Y4, Y5
	VXORPS Y6, Y6, Y6
	SHRQ $3, CX
	JZ l1b_done
l1b_loop:
	VMOVUPS (SI), Y0
	VSUBPS (DX), Y0, Y0
	VCMPPS $14, Y6, Y0, Y1
	VCMPPS $1, Y6, Y0, Y2
	VANDPS Y4, Y1, Y1
	VANDPS Y5, Y2, Y2
	VORPS Y2, Y1, Y1
	VADDPS (DI), Y1, Y1
	VMOVUPS Y1, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ l1b_loop
l1b_done:
	VZEROUPPER
	RET

// smoothL1FwdAVX: dst[i] = |d|<1 ? .5*d*d : |d|-.5, d=pred-target.
TEXT ·smoothL1FwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ pred+8(FP), SI
	MOVQ target+16(FP), DX
	MOVQ n+24(FP), CX
	VBROADCASTSS fAbsMask<>(SB), Y4
	VBROADCASTSS fHalf<>(SB), Y5
	VBROADCASTSS fOne<>(SB), Y6
	SHRQ $3, CX
	JZ sl1f_done
sl1f_loop:
	VMOVUPS (SI), Y0
	VSUBPS (DX), Y0, Y0
	VANDPS Y4, Y0, Y1
	VCMPPS $1, Y6, Y1, Y2
	VMULPS Y5, Y0, Y3
	VMULPS Y0, Y3, Y3
	VSUBPS Y5, Y1, Y7
	VBLENDVPS Y2, Y3, Y7, Y7
	VMOVUPS Y7, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ sl1f_loop
sl1f_done:
	VZEROUPPER
	RET

// smoothL1BwdAVX: dst[i] += sign*grad[i]*smoothL1'(pred-target).
TEXT ·smoothL1BwdAVX(SB), NOSPLIT, $0-44
	MOVQ dst+0(FP), DI
	MOVQ pred+8(FP), SI
	MOVQ target+16(FP), DX
	MOVQ grad+24(FP), R8
	MOVQ n+32(FP), CX
	VBROADCASTSS sign+40(FP), Y13
	VBROADCASTSS fAbsMask<>(SB), Y10
	VBROADCASTSS fOne<>(SB), Y11
	VBROADCASTSS fSignMask<>(SB), Y12
	SHRQ $3, CX
	JZ sl1b_done
sl1b_loop:
	VMOVUPS (SI), Y0
	VSUBPS (DX), Y0, Y0
	VANDPS Y10, Y0, Y1
	VCMPPS $14, Y11, Y1, Y2
	VANDPS Y12, Y0, Y3
	VORPS Y11, Y3, Y3
	VBLENDVPS Y2, Y3, Y0, Y0
	VMOVUPS (R8), Y4
	VMULPS Y13, Y4, Y4
	VMULPS Y0, Y4, Y4
	VMOVUPS (DI), Y5
	VADDPS Y4, Y5, Y5
	VMOVUPS Y5, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, R8
	ADDQ $32, DI
	DECQ CX
	JNZ sl1b_loop
sl1b_done:
	VZEROUPPER
	RET

// rmspropStepAVX: general RMSprop update; ga/buf nil when unused.
// params = [alpha, 1-alpha, decay, eps, lr, momentum]
TEXT ·rmspropStepAVX(SB), NOSPLIT, $0-56
	MOVQ p+0(FP), DI
	MOVQ grad+8(FP), SI
	MOVQ sq+16(FP), DX
	MOVQ ga+24(FP), R8
	MOVQ buf+32(FP), R9
	MOVQ n+40(FP), CX
	MOVQ params+48(FP), R10
	SHRQ $3, CX
	JZ rmsp_done
	VBROADCASTSS 0(R10), Y15
	VBROADCASTSS 4(R10), Y14
	VBROADCASTSS 8(R10), Y13
	VBROADCASTSS 12(R10), Y12
	VBROADCASTSS 16(R10), Y11
	VBROADCASTSS 20(R10), Y10
	MOVL 8(R10), AX
rmsp_loop:
	VMOVUPS (SI), Y0
	TESTL $0x7fffffff, AX
	JZ rmsp_no_decay
	VMOVUPS (DI), Y1
	VMULPS Y13, Y1, Y1
	VADDPS Y1, Y0, Y0
rmsp_no_decay:
	VMOVUPS (DX), Y2
	VMULPS Y15, Y2, Y3
	VMULPS Y14, Y0, Y4
	VMULPS Y0, Y4, Y4
	VADDPS Y4, Y3, Y3
	VMOVUPS Y3, (DX)
	TESTQ R8, R8
	JZ rmsp_no_centered
	VMOVUPS (R8), Y1
	VMULPS Y15, Y1, Y1
	VMULPS Y14, Y0, Y5
	VADDPS Y5, Y1, Y1
	VMOVUPS Y1, (R8)
	VMULPS Y1, Y1, Y5
	VSUBPS Y5, Y3, Y4
	VXORPS Y6, Y6, Y6
	VCMPPS $1, Y6, Y4, Y7
	VBLENDVPS Y7, Y6, Y4, Y4
	VSQRTPS Y4, Y4
	JMP rmsp_have_avg
rmsp_no_centered:
	VSQRTPS Y3, Y4
rmsp_have_avg:
	VADDPS Y12, Y4, Y4
	TESTQ R9, R9
	JZ rmsp_no_mom
	VMOVUPS (R9), Y5
	VMULPS Y10, Y5, Y5
	VDIVPS Y4, Y0, Y6
	VADDPS Y6, Y5, Y5
	VMOVUPS Y5, (R9)
	VMULPS Y11, Y5, Y5
	VMOVUPS (DI), Y7
	VSUBPS Y5, Y7, Y7
	VMOVUPS Y7, (DI)
	JMP rmsp_next
rmsp_no_mom:
	VMULPS Y11, Y0, Y6
	VDIVPS Y4, Y6, Y6
	VMOVUPS (DI), Y7
	VSUBPS Y6, Y7, Y7
	VMOVUPS Y7, (DI)
rmsp_next:
	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, DX
	TESTQ R8, R8
	JZ rmsp_skip_ga
	ADDQ $32, R8
rmsp_skip_ga:
	TESTQ R9, R9
	JZ rmsp_skip_buf
	ADDQ $32, R9
rmsp_skip_buf:
	DECQ CX
	JNZ rmsp_loop
rmsp_done:
	VZEROUPPER
	RET

// sgdMomentumStepAVX: momentum SGD update with decay, dampening and Nesterov.
// params = [lr, decay, momentum, 1-dampening, sign, firstFlag, nesterovFlag]
TEXT ·sgdMomentumStepAVX(SB), NOSPLIT, $0-40
	MOVQ p+0(FP), DI
	MOVQ grad+8(FP), SI
	MOVQ buf+16(FP), R8
	MOVQ n+24(FP), CX
	MOVQ params+32(FP), R10
	SHRQ $3, CX
	JZ sgd_done
	VBROADCASTSS 0(R10), Y15
	VBROADCASTSS 4(R10), Y14
	VBROADCASTSS 8(R10), Y13
	VBROADCASTSS 12(R10), Y12
	VBROADCASTSS 16(R10), Y11
	MOVL 20(R10), AX
	MOVL 24(R10), R11
sgd_loop:
	VMOVUPS (SI), Y0
	VMULPS Y11, Y0, Y0
	VMOVUPS (DI), Y7
	VMULPS Y14, Y7, Y1
	VADDPS Y1, Y0, Y0
	TESTL AX, AX
	JZ sgd_not_first
	VMOVUPS Y0, (R8)
	TESTL R11, R11
	JZ sgd_update
	VMULPS Y13, Y0, Y2
	VADDPS Y2, Y0, Y0
	JMP sgd_update
sgd_not_first:
	VMOVUPS (R8), Y1
	VMULPS Y13, Y1, Y1
	VMULPS Y12, Y0, Y2
	VADDPS Y2, Y1, Y1
	VMOVUPS Y1, (R8)
	TESTL R11, R11
	JZ sgd_not_nesterov
	VMULPS Y13, Y1, Y2
	VADDPS Y2, Y0, Y0
	JMP sgd_update
sgd_not_nesterov:
	VMOVUPS Y1, Y0
sgd_update:
	VMULPS Y15, Y0, Y3
	VSUBPS Y3, Y7, Y7
	VMOVUPS Y7, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, R8
	DECQ CX
	JNZ sgd_loop
sgd_done:
	VZEROUPPER
	RET

// bceLogitsFwdElemAVX: dst[i] = max(x,0) - x*y + log1p(exp(-|x|)) for 8*floor(n/8) elements.
TEXT ·bceLogitsFwdElemAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ logits+8(FP), SI
	MOVQ target+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ bcefe_done

	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fOne<>(SB), Y12
	VPBROADCASTD i127<>(SB), Y14
	VXORPS Y15, Y15, Y15

bcefe_loop:
	VMOVUPS (SI), Y0
	VMOVUPS (DX), Y1
	VMAXPS Y0, Y15, Y2            // max(0, x)
	VMULPS Y1, Y0, Y3             // x*y
	VSUBPS Y3, Y2, Y2             // base = max(0,x) - x*y
	VANDPS fAbsMaskVec<>(SB), Y0, Y3
	VSUBPS Y3, Y15, Y3            // z = -|x|
	VCMPPS $5, Y11, Y3, Y4        // mask: z >= expMin
	VMAXPS Y3, Y11, Y3            // clamp z

	VMULPS Y8, Y3, Y5
	VROUNDPS $0, Y5, Y5
	VCVTPS2DQ Y5, Y6
	VFNMADD231PS Y9, Y5, Y3
	VFNMADD231PS Y10, Y5, Y3

	VMOVUPS fExpC6Vec<>(SB), Y5
	VFMADD213PS fExpC5Vec<>(SB), Y3, Y5
	VFMADD213PS fExpC4Vec<>(SB), Y3, Y5
	VFMADD213PS fExpC3Vec<>(SB), Y3, Y5
	VFMADD213PS fHalfVec<>(SB), Y3, Y5
	VFMADD213PS Y12, Y3, Y5
	VFMADD213PS Y12, Y3, Y5
	VPADDD Y14, Y6, Y6
	VPSLLD $23, Y6, Y6
	VMULPS Y6, Y5, Y5
	VANDPS Y4, Y5, Y5             // e = exp(-|x|)

	VADDPS fTwoVec<>(SB), Y5, Y6  // 2 + e
	VDIVPS Y6, Y5, Y5             // z = e / (2 + e)
	VMULPS Y5, Y5, Y6             // z^2
	VMOVUPS fLog1pC11Vec<>(SB), Y7
	VFMADD213PS fLog1pC9Vec<>(SB), Y6, Y7
	VFMADD213PS fLog1pC7Vec<>(SB), Y6, Y7
	VFMADD213PS fLog1pC5Vec<>(SB), Y6, Y7
	VFMADD213PS fLog1pC3Vec<>(SB), Y6, Y7
	VFMADD213PS Y12, Y6, Y7
	VMULPS fTwoVec<>(SB), Y7, Y7
	VMULPS Y5, Y7, Y7             // 2*z*poly = log1p(e)
	VADDPS Y7, Y2, Y2
	VMOVUPS Y2, (DI)

	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ bcefe_loop
bcefe_done:
	VZEROUPPER
	RET

// bceLogitsFwdAVX: returns sum of max(x,0) - x*y + log1p(exp(-|x|)) for 8*floor(n/8) elements.
TEXT ·bceLogitsFwdAVX(SB), NOSPLIT, $0-28
	MOVQ logits+0(FP), SI
	MOVQ target+8(FP), DX
	MOVQ n+16(FP), CX
	VXORPS Y13, Y13, Y13
	SHRQ $3, CX
	JZ bcef_done

	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fOne<>(SB), Y12
	VPBROADCASTD i127<>(SB), Y14
	VXORPS Y15, Y15, Y15

bcef_loop:
	VMOVUPS (SI), Y0
	VMOVUPS (DX), Y1
	VMAXPS Y0, Y15, Y2
	VMULPS Y1, Y0, Y3
	VSUBPS Y3, Y2, Y2
	VANDPS fAbsMaskVec<>(SB), Y0, Y3
	VSUBPS Y3, Y15, Y3
	VCMPPS $5, Y11, Y3, Y4
	VMAXPS Y3, Y11, Y3

	VMULPS Y8, Y3, Y5
	VROUNDPS $0, Y5, Y5
	VCVTPS2DQ Y5, Y6
	VFNMADD231PS Y9, Y5, Y3
	VFNMADD231PS Y10, Y5, Y3

	VMOVUPS fExpC6Vec<>(SB), Y5
	VFMADD213PS fExpC5Vec<>(SB), Y3, Y5
	VFMADD213PS fExpC4Vec<>(SB), Y3, Y5
	VFMADD213PS fExpC3Vec<>(SB), Y3, Y5
	VFMADD213PS fHalfVec<>(SB), Y3, Y5
	VFMADD213PS Y12, Y3, Y5
	VFMADD213PS Y12, Y3, Y5
	VPADDD Y14, Y6, Y6
	VPSLLD $23, Y6, Y6
	VMULPS Y6, Y5, Y5
	VANDPS Y4, Y5, Y5

	VADDPS fTwoVec<>(SB), Y5, Y6
	VDIVPS Y6, Y5, Y5
	VMULPS Y5, Y5, Y6
	VMOVUPS fLog1pC11Vec<>(SB), Y7
	VFMADD213PS fLog1pC9Vec<>(SB), Y6, Y7
	VFMADD213PS fLog1pC7Vec<>(SB), Y6, Y7
	VFMADD213PS fLog1pC5Vec<>(SB), Y6, Y7
	VFMADD213PS fLog1pC3Vec<>(SB), Y6, Y7
	VFMADD213PS Y12, Y6, Y7
	VMULPS fTwoVec<>(SB), Y7, Y7
	VMULPS Y5, Y7, Y7
	VADDPS Y7, Y2, Y2
	VADDPS Y2, Y13, Y13

	ADDQ $32, SI
	ADDQ $32, DX
	DECQ CX
	JNZ bcef_loop
bcef_done:
	VEXTRACTF128 $1, Y13, X1
	VADDPS X1, X13, X13
	VHADDPS X13, X13, X13
	VHADDPS X13, X13, X13
	VMOVSS X13, ret+24(FP)
	VZEROUPPER
	RET

// bceLogitsBwdDtAVX: dt[i] += negScale * logits[i] for 8*floor(n/8) elements.
TEXT ·bceLogitsBwdDtAVX(SB), NOSPLIT, $0-28
	MOVQ dt+0(FP), DI
	MOVQ logits+8(FP), SI
	MOVQ n+16(FP), CX
	VBROADCASTSS negScale+24(FP), Y1
	SHRQ $3, CX
	JZ bced_done
bced_loop:
	VMOVUPS (DI), Y0
	VFMADD231PS (SI), Y1, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ bced_loop
bced_done:
	VZEROUPPER
	RET

// hardSigmoidFwdAVX: dst[i] = clamp(src[i]+3, 0, 6) / 6 for 8*floor(n/8) elements.
TEXT ·hardSigmoidFwdAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	VBROADCASTSS fThree<>(SB), Y4
	VBROADCASTSS fInv6<>(SB), Y5
	VXORPS Y6, Y6, Y6
	VBROADCASTSS fSix<>(SB), Y7
	SHRQ $3, CX
	JZ hsf_done
hsf_loop:
	VMOVUPS (SI), Y0
	VADDPS Y4, Y0, Y0
	VMAXPS Y0, Y6, Y0
	VMINPS Y0, Y7, Y0
	VMULPS Y5, Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ hsf_loop
hsf_done:
	VZEROUPPER
	RET

// hardSigmoidBwdAVX: dst[i] += grad[i]/6 where src[i]+3 in [0,6] for 8*floor(n/8) elements.
TEXT ·hardSigmoidBwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	VBROADCASTSS fThree<>(SB), Y4
	VBROADCASTSS fInv6<>(SB), Y5
	VXORPS Y6, Y6, Y6
	VBROADCASTSS fSix<>(SB), Y7
	SHRQ $3, CX
	JZ hsb_done
hsb_loop:
	VMOVUPS (SI), Y0
	VADDPS Y4, Y0, Y0
	VCMPPS $13, Y6, Y0, Y1
	VCMPPS $2, Y7, Y0, Y2
	VANDPS Y2, Y1, Y1
	VMOVUPS (DX), Y3
	VMULPS Y5, Y3, Y3
	VANDPS Y1, Y3, Y3
	VMOVUPS (DI), Y2
	VADDPS Y3, Y2, Y2
	VMOVUPS Y2, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ hsb_loop
hsb_done:
	VZEROUPPER
	RET

// hardSwishFwdAVX: dst[i] = src[i] * clamp(src[i]+3, 0, 6) / 6 for 8*floor(n/8) elements.
TEXT ·hardSwishFwdAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	VBROADCASTSS fThree<>(SB), Y4
	VBROADCASTSS fInv6<>(SB), Y5
	VXORPS Y6, Y6, Y6
	VBROADCASTSS fSix<>(SB), Y7
	SHRQ $3, CX
	JZ hwf_done
hwf_loop:
	VMOVUPS (SI), Y0
	VADDPS Y4, Y0, Y1
	VMAXPS Y1, Y6, Y1
	VMINPS Y1, Y7, Y1
	VMULPS Y0, Y1, Y1
	VMULPS Y5, Y1, Y1
	VMOVUPS Y1, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ hwf_loop
hwf_done:
	VZEROUPPER
	RET

// hardSwishBwdAVX: dst[i] += grad[i]*(clamp(src+3,0,6) + src*I[-3,3])/6 for 8*floor(n/8).
TEXT ·hardSwishBwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	VBROADCASTSS fThree<>(SB), Y4
	VBROADCASTSS fInv6<>(SB), Y5
	VXORPS Y6, Y6, Y6
	VBROADCASTSS fSix<>(SB), Y7
	SHRQ $3, CX
	JZ hwb_done
hwb_loop:
	VMOVUPS (SI), Y0
	VADDPS Y4, Y0, Y1
	VCMPPS $13, Y6, Y1, Y2
	VCMPPS $2, Y7, Y1, Y3
	VANDPS Y3, Y2, Y2
	VMAXPS Y1, Y6, Y3
	VMINPS Y3, Y7, Y3
	VANDPS Y2, Y0, Y0
	VADDPS Y0, Y3, Y3
	VMULPS Y5, Y3, Y3
	VMOVUPS (DX), Y1
	VMOVUPS (DI), Y2
	VFMADD231PS Y1, Y3, Y2
	VMOVUPS Y2, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ hwb_loop
hwb_done:
	VZEROUPPER
	RET

// mishFwdAVX: dst[i] = x*tanh(softplus(x)) using q=sigmoid(-x), tanh(sp)=(1-q^2)/(1+q^2).
TEXT ·mishFwdAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ mishf_done

	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fOne<>(SB), Y12
	VBROADCASTSS fHalf<>(SB), Y13
	VPBROADCASTD i127<>(SB), Y14
	VBROADCASTSS fExpMax<>(SB), Y15

mishf_loop:
	VMOVUPS (SI), Y0
	VMAXPS Y0, Y11, Y1
	VMINPS Y1, Y15, Y1

	VMULPS Y8, Y1, Y2
	VROUNDPS $0, Y2, Y2
	VCVTPS2DQ Y2, Y3
	VFNMADD231PS Y9, Y2, Y1
	VFNMADD231PS Y10, Y2, Y1

	VMOVUPS fExpC6Vec<>(SB), Y4
	VFMADD213PS fExpC5Vec<>(SB), Y1, Y4
	VFMADD213PS fExpC4Vec<>(SB), Y1, Y4
	VFMADD213PS fExpC3Vec<>(SB), Y1, Y4
	VFMADD213PS Y13, Y1, Y4
	VFMADD213PS Y12, Y1, Y4
	VFMADD213PS Y12, Y1, Y4
	VPADDD Y14, Y3, Y3
	VPSLLD $23, Y3, Y3
	VMULPS Y3, Y4, Y4             // exp(x)

	VADDPS Y12, Y4, Y5
	VDIVPS Y5, Y12, Y4            // q = 1/(1+exp(x))
	VMULPS Y4, Y4, Y5             // q^2
	VSUBPS Y5, Y12, Y6            // 1 - q^2
	VADDPS Y5, Y12, Y5            // 1 + q^2
	VDIVPS Y5, Y6, Y6             // tanh(softplus(x))
	VMULPS Y0, Y6, Y6
	VMOVUPS Y6, (DI)

	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ mishf_loop
mishf_done:
	VZEROUPPER
	RET

// mishBwdAVX: dst[i] += grad[i]*(th + x*sigmoid(x)*(1-th^2)) for 8*floor(n/8) elements.
TEXT ·mishBwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ mishb_done

	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fOne<>(SB), Y12
	VBROADCASTSS fHalf<>(SB), Y13
	VPBROADCASTD i127<>(SB), Y14
	VBROADCASTSS fExpMax<>(SB), Y15

mishb_loop:
	VMOVUPS (SI), Y0
	VMAXPS Y0, Y11, Y1
	VMINPS Y1, Y15, Y1

	VMULPS Y8, Y1, Y2
	VROUNDPS $0, Y2, Y2
	VCVTPS2DQ Y2, Y3
	VFNMADD231PS Y9, Y2, Y1
	VFNMADD231PS Y10, Y2, Y1

	VMOVUPS fExpC6Vec<>(SB), Y4
	VFMADD213PS fExpC5Vec<>(SB), Y1, Y4
	VFMADD213PS fExpC4Vec<>(SB), Y1, Y4
	VFMADD213PS fExpC3Vec<>(SB), Y1, Y4
	VFMADD213PS Y13, Y1, Y4
	VFMADD213PS Y12, Y1, Y4
	VFMADD213PS Y12, Y1, Y4
	VPADDD Y14, Y3, Y3
	VPSLLD $23, Y3, Y3
	VMULPS Y3, Y4, Y4

	VADDPS Y12, Y4, Y5
	VDIVPS Y5, Y12, Y4            // q
	VMULPS Y4, Y4, Y5             // q^2
	VSUBPS Y5, Y12, Y6            // 1 - q^2
	VADDPS Y5, Y12, Y5            // 1 + q^2
	VDIVPS Y5, Y6, Y6             // th

	VSUBPS Y4, Y12, Y7            // sigmoid(x) = 1 - q
	VMULPS Y6, Y6, Y5             // th^2
	VSUBPS Y5, Y12, Y5            // 1 - th^2
	VMULPS Y7, Y0, Y7             // x*sigmoid(x)
	VMULPS Y5, Y7, Y7
	VADDPS Y7, Y6, Y6             // deriv
	VMOVUPS (DX), Y1
	VMOVUPS (DI), Y2
	VFMADD231PS Y1, Y6, Y2
	VMOVUPS Y2, (DI)

	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ mishb_loop
mishb_done:
	VZEROUPPER
	RET

// logAVX: dst[i] = log(src[i])
TEXT ·logAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ log_done
	VBROADCASTSS fPow2_24<>(SB), Y8
	VPBROADCASTD iMantMask<>(SB), Y9
	VPBROADCASTD iOneBits<>(SB), Y10
	VBROADCASTSS fLn2Hi<>(SB), Y11
	VBROADCASTSS fLn2Lo<>(SB), Y12
	VPBROADCASTD i127<>(SB), Y13
	VBROADCASTSS fSqrt2<>(SB), Y14
	VBROADCASTSS fMinNormal<>(SB), Y15

log_loop:
	VMOVUPS (SI), Y0
	VCMPPS $1, Y15, Y0, Y6
	VMULPS Y8, Y0, Y1
	VBLENDVPS Y6, Y1, Y0, Y1
	VPSRLD $23, Y1, Y2
	VPAND Y9, Y1, Y3
	VPOR Y10, Y3, Y3
	VPSUBD Y13, Y2, Y2
	VPBROADCASTD i24<>(SB), Y4
	VPAND Y6, Y4, Y4
	VPSUBD Y4, Y2, Y2
	VCMPPS $14, Y14, Y3, Y5
	VBROADCASTSS fHalf<>(SB), Y4
	VMULPS Y4, Y3, Y4
	VBLENDVPS Y5, Y4, Y3, Y3
	VPSUBD Y5, Y2, Y2
	VSUBPS Y10, Y3, Y1
	VADDPS Y10, Y3, Y4
	VDIVPS Y4, Y1, Y1
	VMULPS Y1, Y1, Y3
	VMOVUPS fLog1pC11Vec<>(SB), Y4
	VFMADD213PS fLog1pC9Vec<>(SB), Y3, Y4
	VFMADD213PS fLog1pC7Vec<>(SB), Y3, Y4
	VFMADD213PS fLog1pC5Vec<>(SB), Y3, Y4
	VFMADD213PS fLog1pC3Vec<>(SB), Y3, Y4
	VFMADD213PS Y10, Y3, Y4
	VMULPS Y1, Y4, Y4
	VADDPS Y4, Y4, Y4
	VCVTDQ2PS Y2, Y2
	VMULPS Y11, Y2, Y5
	VFMADD231PS Y12, Y2, Y5
	VADDPS Y4, Y5, Y5

	VXORPS Y6, Y6, Y6
	VCMPPS $0, Y6, Y0, Y1
	VCMPPS $1, Y6, Y0, Y2
	VBROADCASTSS fNegInf<>(SB), Y3
	VBLENDVPS Y1, Y3, Y5, Y5
	VBROADCASTSS fNaN<>(SB), Y3
	VBLENDVPS Y2, Y3, Y5, Y5
	VBROADCASTSS fPosInf<>(SB), Y3
	VCMPPS $0, Y3, Y0, Y4
	VBROADCASTSS fPosInf<>(SB), Y3
	VBLENDVPS Y4, Y3, Y5, Y5
	VCMPPS $3, Y0, Y0, Y7
	VBLENDVPS Y7, Y0, Y5, Y5
	VMOVUPS Y5, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ log_loop
log_done:
	VZEROUPPER
	RET

// logBwdAVX: dst[i] += grad[i] / src[i]
TEXT ·logBwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ logb_done
logb_loop:
	VMOVUPS (SI), Y0
	VMOVUPS (DX), Y1
	VDIVPS Y0, Y1, Y2
	VMOVUPS (DI), Y3
	VADDPS Y2, Y3, Y3
	VMOVUPS Y3, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ logb_loop
logb_done:
	VZEROUPPER
	RET

// log1pAVX: dst[i] = log1p(src[i])
TEXT ·log1pAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ log1p_done
	VBROADCASTSS fPow2_24<>(SB), Y8
	VPBROADCASTD iMantMask<>(SB), Y9
	VPBROADCASTD iOneBits<>(SB), Y10
	VBROADCASTSS fLn2Hi<>(SB), Y11
	VBROADCASTSS fLn2Lo<>(SB), Y12
	VPBROADCASTD i127<>(SB), Y13
	VBROADCASTSS fSqrt2<>(SB), Y14
	VBROADCASTSS fMinNormal<>(SB), Y15

log1p_loop:
	VMOVUPS (SI), Y0
	VADDPS Y10, Y0, Y1
	VCMPPS $1, Y15, Y1, Y6
	VMULPS Y8, Y1, Y2
	VBLENDVPS Y6, Y2, Y1, Y2
	VPSRLD $23, Y2, Y3
	VPAND Y9, Y2, Y4
	VPOR Y10, Y4, Y4
	VPSUBD Y13, Y3, Y3
	VPBROADCASTD i24<>(SB), Y5
	VPAND Y6, Y5, Y5
	VPSUBD Y5, Y3, Y3
	VCMPPS $14, Y14, Y4, Y6
	VBROADCASTSS fHalf<>(SB), Y5
	VMULPS Y5, Y4, Y2
	VBLENDVPS Y6, Y2, Y4, Y4
	VPSUBD Y6, Y3, Y3
	VSUBPS Y10, Y4, Y1
	VADDPS Y10, Y4, Y5
	VDIVPS Y5, Y1, Y1
	VMULPS Y1, Y1, Y4
	VMOVUPS fLog1pC11Vec<>(SB), Y5
	VFMADD213PS fLog1pC9Vec<>(SB), Y4, Y5
	VFMADD213PS fLog1pC7Vec<>(SB), Y4, Y5
	VFMADD213PS fLog1pC5Vec<>(SB), Y4, Y5
	VFMADD213PS fLog1pC3Vec<>(SB), Y4, Y5
	VFMADD213PS Y10, Y4, Y5
	VMULPS Y1, Y5, Y5
	VADDPS Y5, Y5, Y5
	VCVTDQ2PS Y3, Y3
	VMULPS Y11, Y3, Y2
	VFMADD231PS Y12, Y3, Y2
	VADDPS Y5, Y2, Y2

	VADDPS Y10, Y0, Y1
	VXORPS Y3, Y3, Y3
	VCMPPS $0, Y3, Y1, Y4
	VCMPPS $1, Y3, Y1, Y5
	VBROADCASTSS fNegInf<>(SB), Y6
	VBLENDVPS Y4, Y6, Y2, Y2
	VBROADCASTSS fNaN<>(SB), Y6
	VBLENDVPS Y5, Y6, Y2, Y2
	VBROADCASTSS fPosInf<>(SB), Y6
	VCMPPS $0, Y6, Y1, Y4
	VBROADCASTSS fPosInf<>(SB), Y6
	VBLENDVPS Y4, Y6, Y2, Y2
	VCMPPS $3, Y1, Y1, Y7
	VBLENDVPS Y7, Y1, Y2, Y2

	VBROADCASTSS fTwo<>(SB), Y3
	VADDPS Y3, Y0, Y4
	VDIVPS Y4, Y0, Y1
	VMULPS Y1, Y1, Y4
	VMOVUPS fLog1pC11Vec<>(SB), Y5
	VFMADD213PS fLog1pC9Vec<>(SB), Y4, Y5
	VFMADD213PS fLog1pC7Vec<>(SB), Y4, Y5
	VFMADD213PS fLog1pC5Vec<>(SB), Y4, Y5
	VFMADD213PS fLog1pC3Vec<>(SB), Y4, Y5
	VFMADD213PS Y10, Y4, Y5
	VMULPS Y1, Y5, Y5
	VADDPS Y5, Y5, Y5
	VBROADCASTSS fQuarter<>(SB), Y3
	VBROADCASTSS fAbsMask<>(SB), Y4
	VANDPS Y4, Y0, Y4
	VCMPPS $1, Y3, Y4, Y6
	VBLENDVPS Y6, Y5, Y2, Y2
	VMOVUPS Y2, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ log1p_loop
log1p_done:
	VZEROUPPER
	RET

// log1pBwdAVX: dst[i] += grad[i] / (1 + src[i])
TEXT ·log1pBwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	VBROADCASTSS fOne<>(SB), Y2
	SHRQ $3, CX
	JZ log1pb_done
log1pb_loop:
	VMOVUPS (SI), Y0
	VADDPS Y2, Y0, Y0
	VMOVUPS (DX), Y1
	VDIVPS Y0, Y1, Y1
	VMOVUPS (DI), Y3
	VADDPS Y1, Y3, Y3
	VMOVUPS Y3, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ log1pb_loop
log1pb_done:
	VZEROUPPER
	RET

// expm1AVX: dst[i] = expm1(src[i])
TEXT ·expm1AVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ expm1_done
	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fExpMax<>(SB), Y12
	VPBROADCASTD i127<>(SB), Y13
	VBROADCASTSS fOne<>(SB), Y14
	VBROADCASTSS fHalf<>(SB), Y15

expm1_loop:
	VMOVUPS (SI), Y0
	VMAXPS Y0, Y11, Y1
	VMINPS Y1, Y12, Y1
	VMULPS Y8, Y1, Y2
	VROUNDPS $0, Y2, Y2
	VCVTPS2DQ Y2, Y3
	VFNMADD231PS Y9, Y2, Y1
	VFNMADD231PS Y10, Y2, Y1
	VMOVUPS fExpC6Vec<>(SB), Y4
	VFMADD213PS fExpC5Vec<>(SB), Y1, Y4
	VFMADD213PS fExpC4Vec<>(SB), Y1, Y4
	VFMADD213PS fExpC3Vec<>(SB), Y1, Y4
	VFMADD213PS Y15, Y1, Y4
	VFMADD213PS Y14, Y1, Y4
	VFMADD213PS Y14, Y1, Y4
	VPADDD Y13, Y3, Y3
	VPSLLD $23, Y3, Y3
	VMULPS Y3, Y4, Y4
	VCMPPS $1, Y11, Y0, Y5
	VXORPS Y6, Y6, Y6
	VBLENDVPS Y5, Y6, Y4, Y4
	VCMPPS $14, Y12, Y0, Y5
	VBROADCASTSS fPosInf<>(SB), Y6
	VBLENDVPS Y5, Y6, Y4, Y4
	VSUBPS Y14, Y4, Y4

	VMOVUPS fInv10FactVec<>(SB), Y5
	VFMADD213PS fInv9FactVec<>(SB), Y0, Y5
	VFMADD213PS fInv8FactVec<>(SB), Y0, Y5
	VFMADD213PS fInv7FactVec<>(SB), Y0, Y5
	VFMADD213PS fExpC6Vec<>(SB), Y0, Y5
	VFMADD213PS fExpC5Vec<>(SB), Y0, Y5
	VFMADD213PS fExpC4Vec<>(SB), Y0, Y5
	VFMADD213PS fExpC3Vec<>(SB), Y0, Y5
	VFMADD213PS Y15, Y0, Y5
	VFMADD213PS Y14, Y0, Y5
	VMULPS Y0, Y5, Y5
	VBROADCASTSS fAbsMask<>(SB), Y6
	VANDPS Y6, Y0, Y6
	VCMPPS $1, Y15, Y6, Y7
	VBLENDVPS Y7, Y5, Y4, Y4
	VCMPPS $3, Y0, Y0, Y7
	VBLENDVPS Y7, Y0, Y4, Y4
	VMOVUPS Y4, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ expm1_loop
expm1_done:
	VZEROUPPER
	RET

// expm1BwdAVX: dst[i] += grad[i] * (y[i] + 1)
TEXT ·expm1BwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ y+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	VBROADCASTSS fOne<>(SB), Y2
	SHRQ $3, CX
	JZ expm1b_done
expm1b_loop:
	VMOVUPS (SI), Y0
	VADDPS Y2, Y0, Y0
	VMOVUPS (DX), Y1
	VMULPS Y0, Y1, Y1
	VMOVUPS (DI), Y3
	VADDPS Y1, Y3, Y3
	VMOVUPS Y3, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ expm1b_loop
expm1b_done:
	VZEROUPPER
	RET

// softplusAVX: dst[i] = max(x,0) + log1p(exp(-|x|))
TEXT ·softplusAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ sp_done
	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fOne<>(SB), Y12
	VPBROADCASTD i127<>(SB), Y13
	VBROADCASTSS fHalf<>(SB), Y14

sp_loop:
	VMOVUPS (SI), Y0
	VBROADCASTSS fAbsMask<>(SB), Y1
	VANDPS Y1, Y0, Y1
	VXORPS Y2, Y2, Y2
	VSUBPS Y1, Y2, Y1
	VCMPPS $5, Y11, Y1, Y6
	VMAXPS Y1, Y11, Y1
	VMULPS Y8, Y1, Y2
	VROUNDPS $0, Y2, Y2
	VCVTPS2DQ Y2, Y3
	VFNMADD231PS Y9, Y2, Y1
	VFNMADD231PS Y10, Y2, Y1
	VMOVUPS fExpC6Vec<>(SB), Y4
	VFMADD213PS fExpC5Vec<>(SB), Y1, Y4
	VFMADD213PS fExpC4Vec<>(SB), Y1, Y4
	VFMADD213PS fExpC3Vec<>(SB), Y1, Y4
	VFMADD213PS Y14, Y1, Y4
	VFMADD213PS Y12, Y1, Y4
	VFMADD213PS Y12, Y1, Y4
	VPADDD Y13, Y3, Y3
	VPSLLD $23, Y3, Y3
	VMULPS Y3, Y4, Y4
	VANDPS Y6, Y4, Y4
	VBROADCASTSS fTwo<>(SB), Y2
	VADDPS Y2, Y4, Y3
	VDIVPS Y3, Y4, Y5
	VMULPS Y5, Y5, Y6
	VMOVUPS fLog1pC11Vec<>(SB), Y7
	VFMADD213PS fLog1pC9Vec<>(SB), Y6, Y7
	VFMADD213PS fLog1pC7Vec<>(SB), Y6, Y7
	VFMADD213PS fLog1pC5Vec<>(SB), Y6, Y7
	VFMADD213PS fLog1pC3Vec<>(SB), Y6, Y7
	VFMADD213PS Y12, Y6, Y7
	VMULPS Y5, Y7, Y7
	VADDPS Y7, Y7, Y7
	VXORPS Y2, Y2, Y2
	VMAXPS Y2, Y0, Y3
	VADDPS Y7, Y3, Y3
	VCMPPS $3, Y0, Y0, Y7
	VBLENDVPS Y7, Y0, Y3, Y3
	VMOVUPS Y3, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ sp_loop
sp_done:
	VZEROUPPER
	RET

// softplusBwdAVX: dst[i] += grad[i] * sigmoid(src[i])
TEXT ·softplusBwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ spb_done
	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fOne<>(SB), Y12
	VPBROADCASTD i127<>(SB), Y13
	VBROADCASTSS fHalf<>(SB), Y14
	VBROADCASTSS fExpMax<>(SB), Y15

spb_loop:
	VMOVUPS (SI), Y0
	VBROADCASTSS fSignMask<>(SB), Y2
	VXORPS Y2, Y0, Y1
	VMAXPS Y1, Y11, Y2
	VMINPS Y2, Y15, Y2
	VMULPS Y8, Y2, Y3
	VROUNDPS $0, Y3, Y3
	VCVTPS2DQ Y3, Y4
	VFNMADD231PS Y9, Y3, Y2
	VFNMADD231PS Y10, Y3, Y2
	VMOVUPS fExpC6Vec<>(SB), Y5
	VFMADD213PS fExpC5Vec<>(SB), Y2, Y5
	VFMADD213PS fExpC4Vec<>(SB), Y2, Y5
	VFMADD213PS fExpC3Vec<>(SB), Y2, Y5
	VFMADD213PS Y14, Y2, Y5
	VFMADD213PS Y12, Y2, Y5
	VFMADD213PS Y12, Y2, Y5
	VPADDD Y13, Y4, Y4
	VPSLLD $23, Y4, Y4
	VMULPS Y4, Y5, Y5
	VADDPS Y12, Y5, Y5
	VDIVPS Y5, Y12, Y5
	VCMPPS $1, Y11, Y1, Y3
	VBLENDVPS Y3, Y12, Y5, Y5
	VCMPPS $14, Y15, Y1, Y3
	VXORPS Y6, Y6, Y6
	VBLENDVPS Y3, Y6, Y5, Y5
	VCMPPS $3, Y0, Y0, Y7
	VBLENDVPS Y7, Y0, Y5, Y5
	VMOVUPS (DX), Y3
	VMOVUPS (DI), Y4
	VFMADD231PS Y3, Y5, Y4
	VMOVUPS Y4, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ spb_loop
spb_done:
	VZEROUPPER
	RET

// erfAVX: dst[i] = erf(src[i]) using Abramowitz-Stegun 7.1.26
TEXT ·erfAVX(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ erf_done
	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fOne<>(SB), Y11
	VBROADCASTSS fHalf<>(SB), Y12
	VPBROADCASTD i127<>(SB), Y13
	VBROADCASTSS fSix<>(SB), Y14
	VBROADCASTSS fAbsMask<>(SB), Y15

erf_loop:
	VMOVUPS (SI), Y0
	VANDPS Y15, Y0, Y1
	VMINPS Y1, Y14, Y2
	VMULPS Y2, Y2, Y3
	VBROADCASTSS fSignMask<>(SB), Y4
	VXORPS Y4, Y3, Y3
	VMULPS Y8, Y3, Y4
	VROUNDPS $0, Y4, Y4
	VCVTPS2DQ Y4, Y6
	VFNMADD231PS Y9, Y4, Y3
	VFNMADD231PS Y10, Y4, Y3
	VMOVUPS fExpC6Vec<>(SB), Y5
	VFMADD213PS fExpC5Vec<>(SB), Y3, Y5
	VFMADD213PS fExpC4Vec<>(SB), Y3, Y5
	VFMADD213PS fExpC3Vec<>(SB), Y3, Y5
	VFMADD213PS Y12, Y3, Y5
	VFMADD213PS Y11, Y3, Y5
	VFMADD213PS Y11, Y3, Y5
	VPADDD Y13, Y6, Y6
	VPSLLD $23, Y6, Y6
	VMULPS Y6, Y5, Y5
	VBROADCASTSS fErfP<>(SB), Y3
	VFMADD213PS Y11, Y1, Y3
	VDIVPS Y3, Y11, Y3
	VBROADCASTSS fErfA5<>(SB), Y4
	VBROADCASTSS fErfA4<>(SB), Y6
	VFMADD213PS Y6, Y3, Y4
	VBROADCASTSS fErfA3<>(SB), Y6
	VFMADD213PS Y6, Y3, Y4
	VBROADCASTSS fErfA2<>(SB), Y6
	VFMADD213PS Y6, Y3, Y4
	VBROADCASTSS fErfA1<>(SB), Y6
	VFMADD213PS Y6, Y3, Y4
	VMULPS Y3, Y4, Y4
	VMULPS Y5, Y4, Y4
	VSUBPS Y4, Y11, Y4
	VPBROADCASTD fSignMask<>(SB), Y5
	VANDPS Y5, Y0, Y5
	VXORPS Y5, Y4, Y4
	VXORPS Y6, Y6, Y6
	VCMPPS $0, Y6, Y0, Y7
	VBLENDVPS Y7, Y0, Y4, Y4
	VCMPPS $3, Y0, Y0, Y7
	VBLENDVPS Y7, Y0, Y4, Y4
	VMOVUPS Y4, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ erf_loop
erf_done:
	VZEROUPPER
	RET

// erfBwdAVX: dst[i] += grad[i] * (2/sqrt(pi)) * exp(-src[i]^2)
TEXT ·erfBwdAVX(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ erfb_done
	VBROADCASTSS fInvLn2<>(SB), Y8
	VBROADCASTSS fLn2Hi<>(SB), Y9
	VBROADCASTSS fLn2Lo<>(SB), Y10
	VBROADCASTSS fExpMin<>(SB), Y11
	VBROADCASTSS fOne<>(SB), Y12
	VPBROADCASTD i127<>(SB), Y13
	VBROADCASTSS fHalf<>(SB), Y14
	VBROADCASTSS fTwoOverSqrtPi<>(SB), Y15

erfb_loop:
	VMOVUPS (SI), Y0
	VMULPS Y0, Y0, Y1
	VBROADCASTSS fSignMask<>(SB), Y2
	VXORPS Y2, Y1, Y1
	VCMPPS $5, Y11, Y1, Y6
	VMAXPS Y1, Y11, Y1
	VMULPS Y8, Y1, Y2
	VROUNDPS $0, Y2, Y2
	VCVTPS2DQ Y2, Y3
	VFNMADD231PS Y9, Y2, Y1
	VFNMADD231PS Y10, Y2, Y1
	VMOVUPS fExpC6Vec<>(SB), Y4
	VFMADD213PS fExpC5Vec<>(SB), Y1, Y4
	VFMADD213PS fExpC4Vec<>(SB), Y1, Y4
	VFMADD213PS fExpC3Vec<>(SB), Y1, Y4
	VFMADD213PS Y14, Y1, Y4
	VFMADD213PS Y12, Y1, Y4
	VFMADD213PS Y12, Y1, Y4
	VPADDD Y13, Y3, Y3
	VPSLLD $23, Y3, Y3
	VMULPS Y3, Y4, Y4
	VANDPS Y6, Y4, Y4
	VMULPS Y15, Y4, Y4
	VCMPPS $3, Y0, Y0, Y5
	VBLENDVPS Y5, Y0, Y4, Y4
	VMOVUPS (DX), Y1
	VMOVUPS (DI), Y2
	VFMADD231PS Y1, Y4, Y2
	VMOVUPS Y2, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ erfb_loop
erfb_done:
	VZEROUPPER
	RET

// sinCosAVX: dst[i] = sin(src[i]) or cos(src[i]) when isCos != 0.
// Returns nonzero if any lane needs the scalar math fallback.
TEXT ·sinCosAVX(SB), NOSPLIT, $0-40
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	SHRQ $3, CX
	JZ sc_empty
	MOVQ isCos+24(FP), AX
	ANDQ $1, AX
	VMOVD AX, X14
	VPBROADCASTD X14, Y14
	VBROADCASTSS fInvPio2<>(SB), Y8
	VBROADCASTSS fPio2_1<>(SB), Y9
	VBROADCASTSS fPio2_2<>(SB), Y10
	VBROADCASTSS fPio2_3<>(SB), Y11
	VBROADCASTSS fAbsMask<>(SB), Y12
	VBROADCASTSS fTenThousand<>(SB), Y13
	VXORPS Y15, Y15, Y15

sc_loop:
	VMOVUPS (SI), Y0
	VANDPS Y12, Y0, Y1
	VCMPPS $14, Y13, Y1, Y2
	VCMPPS $3, Y0, Y0, Y3
	VORPS Y3, Y2, Y2
	VORPS Y2, Y15, Y15
	VMULPS Y8, Y0, Y1
	VROUNDPS $0, Y1, Y1
	VCVTPS2DQ Y1, Y2
	VMOVAPS Y0, Y3
	VFNMADD231PS Y9, Y1, Y3
	VFNMADD231PS Y10, Y1, Y3
	VFNMADD231PS Y11, Y1, Y3
	VMULPS Y3, Y3, Y4
	VMOVUPS fSinC1Vec<>(SB), Y5
	VFMADD213PS fSinC2Vec<>(SB), Y4, Y5
	VFMADD213PS fSinC3Vec<>(SB), Y4, Y5
	VMULPS Y4, Y3, Y6
	VFMADD231PS Y6, Y5, Y3
	VMOVUPS fCosC1Vec<>(SB), Y5
	VFMADD213PS fCosC2Vec<>(SB), Y4, Y5
	VFMADD213PS fCosC3Vec<>(SB), Y4, Y5
	VMULPS Y4, Y4, Y7
	VMULPS fHalfVec<>(SB), Y4, Y0
	VMOVUPS fOneVec<>(SB), Y6
	VSUBPS Y0, Y6, Y6
	VFMADD231PS Y7, Y5, Y6
	VPADDD Y14, Y2, Y2
	VPSLLD $31, Y2, Y1
	VPSRAD $31, Y1, Y1
	VBLENDVPS Y1, Y6, Y3, Y0
	VPSLLD $30, Y2, Y1
	VPBROADCASTD fSignMask<>(SB), Y4
	VPAND Y4, Y1, Y1
	VXORPS Y1, Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ sc_loop
	VMOVMSKPS Y15, AX
	MOVQ AX, ret+32(FP)
	VZEROUPPER
	RET
sc_empty:
	MOVQ $0, ret+32(FP)
	RET

// sinCosBwdAVX: dx[i] += grad[i]*cos(x[i]) (isCos=0) or -grad[i]*sin(x[i]) (isCos=1).
// Returns nonzero if any lane needs the scalar math fallback.
TEXT ·sinCosBwdAVX(SB), NOSPLIT, $0-48
	MOVQ dx+0(FP), DI
	MOVQ x+8(FP), SI
	MOVQ grad+16(FP), DX
	MOVQ n+24(FP), CX
	SHRQ $3, CX
	JZ scb_empty
	MOVQ isCos+32(FP), AX
	ANDQ $1, AX
	MOVL $1, R8
	SUBL AX, R8
	VMOVD R8, X14
	VPBROADCASTD X14, Y14
	SHLL $31, AX
	VMOVD AX, X12
	VPBROADCASTD X12, Y12
	VBROADCASTSS fInvPio2<>(SB), Y8
	VBROADCASTSS fPio2_1<>(SB), Y9
	VBROADCASTSS fPio2_2<>(SB), Y10
	VBROADCASTSS fPio2_3<>(SB), Y11
	VBROADCASTSS fTenThousand<>(SB), Y13
	VXORPS Y15, Y15, Y15

scb_loop:
	VMOVUPS (SI), Y0
	VBROADCASTSS fAbsMask<>(SB), Y1
	VANDPS Y1, Y0, Y1
	VCMPPS $14, Y13, Y1, Y2
	VCMPPS $3, Y0, Y0, Y3
	VORPS Y3, Y2, Y2
	VORPS Y2, Y15, Y15
	VMULPS Y8, Y0, Y1
	VROUNDPS $0, Y1, Y1
	VCVTPS2DQ Y1, Y2
	VMOVAPS Y0, Y3
	VFNMADD231PS Y9, Y1, Y3
	VFNMADD231PS Y10, Y1, Y3
	VFNMADD231PS Y11, Y1, Y3
	VMULPS Y3, Y3, Y4
	VMOVUPS fSinC1Vec<>(SB), Y5
	VFMADD213PS fSinC2Vec<>(SB), Y4, Y5
	VFMADD213PS fSinC3Vec<>(SB), Y4, Y5
	VMULPS Y4, Y3, Y6
	VFMADD231PS Y6, Y5, Y3
	VMOVUPS fCosC1Vec<>(SB), Y5
	VFMADD213PS fCosC2Vec<>(SB), Y4, Y5
	VFMADD213PS fCosC3Vec<>(SB), Y4, Y5
	VMULPS Y4, Y4, Y7
	VMULPS fHalfVec<>(SB), Y4, Y0
	VMOVUPS fOneVec<>(SB), Y6
	VSUBPS Y0, Y6, Y6
	VFMADD231PS Y7, Y5, Y6
	VPADDD Y14, Y2, Y2
	VPSLLD $31, Y2, Y1
	VPSRAD $31, Y1, Y1
	VBLENDVPS Y1, Y6, Y3, Y0
	VPSLLD $30, Y2, Y1
	VPBROADCASTD fSignMask<>(SB), Y4
	VPAND Y4, Y1, Y1
	VXORPS Y12, Y1, Y1
	VXORPS Y1, Y0, Y0
	VMOVUPS (DX), Y1
	VMOVUPS (DI), Y2
	VFMADD231PS Y1, Y0, Y2
	VMOVUPS Y2, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $32, DI
	DECQ CX
	JNZ scb_loop
	VMOVMSKPS Y15, AX
	MOVQ AX, ret+40(FP)
	VZEROUPPER
	RET
scb_empty:
	MOVQ $0, ret+40(FP)
	RET
