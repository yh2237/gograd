//go:build arm64

#include "textflag.h"

// 4x8 microkernel: V0-V7 hold the 4 rows of 8 accumulators (two S4 vectors
// per row), V8-V9 hold the packed B panel, V10-V13 hold broadcast A values.
TEXT ·kernel4x8AVX(SB), NOSPLIT, $0-41
	MOVD c+0(FP), R0
	MOVD a+8(FP), R1
	MOVD b+16(FP), R2
	MOVD stride+24(FP), R3
	LSL  $2, R3, R3
	MOVD k+32(FP), R4
	MOVBU add+40(FP), R5
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	ADD  R0, R3, R6
	ADD  R3, R6, R7
	ADD  R3, R7, R8
	CBZ  R5, zero_done4x8
	VLD1 (R0), [V0.S4, V1.S4]
	VLD1 (R6), [V2.S4, V3.S4]
	VLD1 (R7), [V4.S4, V5.S4]
	VLD1 (R8), [V6.S4, V7.S4]
zero_done4x8:
	CBZ R4, finish4x8
loop4x8:
	VLD1.P   32(R2), [V8.S4, V9.S4]
	VLD1R.P  4(R1), [V10.S4]
	VLD1R.P  4(R1), [V11.S4]
	VLD1R.P  4(R1), [V12.S4]
	VLD1R.P  4(R1), [V13.S4]
	VFMLA V8.S4, V10.S4, V0.S4
	VFMLA V9.S4, V10.S4, V1.S4
	VFMLA V8.S4, V11.S4, V2.S4
	VFMLA V9.S4, V11.S4, V3.S4
	VFMLA V8.S4, V12.S4, V4.S4
	VFMLA V9.S4, V12.S4, V5.S4
	VFMLA V8.S4, V13.S4, V6.S4
	VFMLA V9.S4, V13.S4, V7.S4
	SUB  $1, R4, R4
	CBNZ R4, loop4x8
finish4x8:
	VST1 [V0.S4, V1.S4], (R0)
	VST1 [V2.S4, V3.S4], (R6)
	VST1 [V4.S4, V5.S4], (R7)
	VST1 [V6.S4, V7.S4], (R8)
	RET

// Skinny NT: one column of C per outer iteration. V0..V3 hold per-row dot
// product accumulators, V8 broadcasts B elements, V10..V13 broadcast A rows.
TEXT ·kernelSkinnyNTAVX(SB), NOSPLIT, $0-57
	MOVD  c+0(FP), R0
	MOVD  a+8(FP), R1
	MOVD  b+16(FP), R2
	MOVD  n+24(FP), R3
	MOVD  ncols+32(FP), R4
	MOVD  k+40(FP), R5
	MOVD  m+48(FP), R6
	MOVBU add+56(FP), R7
	LSL   $2, R3, R3
	LSL   $2, R5, R8
	ADD   R8, R1, R10
	ADD   R8, R10, R11
	ADD   R8, R11, R12
	CBZ   R4, nt_done
	CMP   $1, R6
	BEQ   nt_m1_loop
	CMP   $2, R6
	BEQ   nt_m2_loop
	CMP   $3, R6
	BEQ   nt_m3_loop
	JMP   nt_m4_loop

nt_m1_loop:
	VEOR V0.B16, V0.B16, V0.B16
	MOVD R1, R13
	MOVD R5, R20
	CMP  $4, R20
	BLT  nt_m1_tailcheck
nt_m1_vec:
	VLD1.P  16(R13), [V10.S4]
	VLD1.P  16(R2), [V8.S4]
	VFMLA   V8.S4, V10.S4, V0.S4
	SUB     $4, R20, R20
	CMP     $4, R20
	BGE     nt_m1_vec
nt_m1_tailcheck:
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4
	CBZ    R20, nt_m1_store
nt_m1_tail:
	VLD1R.P 4(R13), [V10.S4]
	VLD1R.P 4(R2), [V8.S4]
	VFMLA   V8.S4, V10.S4, V0.S4
	SUB     $1, R20, R20
	CBNZ    R20, nt_m1_tail
nt_m1_store:
	CBZ    R7, nt_m1_st0
	VLD1R  (R0), [V10.S4]
	VFADD   V10.S4, V0.S4, V0.S4
nt_m1_st0:
	VST1 V0.S[0], (R0)
	ADD  $4, R0, R0
	SUB  $1, R4, R4
	CBNZ R4, nt_m1_loop
	B    nt_done

nt_m2_loop:
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	MOVD R1, R13
	MOVD R10, R14
	MOVD R5, R20
	CMP  $4, R20
	BLT  nt_m2_tailcheck
nt_m2_vec:
	VLD1.P  16(R13), [V10.S4]
	VLD1.P  16(R14), [V11.S4]
	VLD1.P  16(R2), [V8.S4]
	VFMLA   V8.S4, V10.S4, V0.S4
	VFMLA   V8.S4, V11.S4, V1.S4
	SUB     $4, R20, R20
	CMP     $4, R20
	BGE     nt_m2_vec
nt_m2_tailcheck:
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V1.S4, V1.S4, V1.S4
	VFADDP V1.S4, V1.S4, V1.S4
	CBZ    R20, nt_m2_store
nt_m2_tail:
	VLD1R.P 4(R13), [V10.S4]
	VLD1R.P 4(R14), [V11.S4]
	VLD1R.P 4(R2), [V8.S4]
	VFMLA   V8.S4, V10.S4, V0.S4
	VFMLA   V8.S4, V11.S4, V1.S4
	SUB     $1, R20, R20
	CBNZ    R20, nt_m2_tail
nt_m2_store:
	MOVD   R0, R17
	CBZ    R7, nt_m2_st0
	VLD1R  (R17), [V10.S4]
	VFADD   V10.S4, V0.S4, V0.S4
nt_m2_st0:
	VST1 V0.S[0], (R17)
	ADD  R3, R17, R17
	CBZ  R7, nt_m2_st1
	VLD1R (R17), [V10.S4]
	VFADD  V10.S4, V1.S4, V1.S4
nt_m2_st1:
	VST1 V1.S[0], (R17)
	ADD  $4, R0, R0
	SUB  $1, R4, R4
	CBNZ R4, nt_m2_loop
	B    nt_done

nt_m3_loop:
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	MOVD R1, R13
	MOVD R10, R14
	MOVD R11, R15
	MOVD R5, R20
	CMP  $4, R20
	BLT  nt_m3_tailcheck
nt_m3_vec:
	VLD1.P  16(R13), [V10.S4]
	VLD1.P  16(R14), [V11.S4]
	VLD1.P  16(R15), [V12.S4]
	VLD1.P  16(R2), [V8.S4]
	VFMLA   V8.S4, V10.S4, V0.S4
	VFMLA   V8.S4, V11.S4, V1.S4
	VFMLA   V8.S4, V12.S4, V2.S4
	SUB     $4, R20, R20
	CMP     $4, R20
	BGE     nt_m3_vec
nt_m3_tailcheck:
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V1.S4, V1.S4, V1.S4
	VFADDP V1.S4, V1.S4, V1.S4
	VFADDP V2.S4, V2.S4, V2.S4
	VFADDP V2.S4, V2.S4, V2.S4
	CBZ    R20, nt_m3_store
nt_m3_tail:
	VLD1R.P 4(R13), [V10.S4]
	VLD1R.P 4(R14), [V11.S4]
	VLD1R.P 4(R15), [V12.S4]
	VLD1R.P 4(R2), [V8.S4]
	VFMLA   V8.S4, V10.S4, V0.S4
	VFMLA   V8.S4, V11.S4, V1.S4
	VFMLA   V8.S4, V12.S4, V2.S4
	SUB     $1, R20, R20
	CBNZ    R20, nt_m3_tail
nt_m3_store:
	MOVD   R0, R17
	CBZ    R7, nt_m3_st0
	VLD1R  (R17), [V10.S4]
	VFADD   V10.S4, V0.S4, V0.S4
nt_m3_st0:
	VST1 V0.S[0], (R17)
	ADD  R3, R17, R17
	CBZ  R7, nt_m3_st1
	VLD1R (R17), [V10.S4]
	VFADD  V10.S4, V1.S4, V1.S4
nt_m3_st1:
	VST1 V1.S[0], (R17)
	ADD  R3, R17, R17
	CBZ  R7, nt_m3_st2
	VLD1R (R17), [V10.S4]
	VFADD  V10.S4, V2.S4, V2.S4
nt_m3_st2:
	VST1 V2.S[0], (R17)
	ADD  $4, R0, R0
	SUB  $1, R4, R4
	CBNZ R4, nt_m3_loop
	B    nt_done

nt_m4_loop:
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	MOVD R1, R13
	MOVD R10, R14
	MOVD R11, R15
	MOVD R12, R16
	MOVD R5, R20
	CMP  $4, R20
	BLT  nt_m4_tailcheck
nt_m4_vec:
	VLD1.P  16(R13), [V10.S4]
	VLD1.P  16(R14), [V11.S4]
	VLD1.P  16(R15), [V12.S4]
	VLD1.P  16(R16), [V13.S4]
	VLD1.P  16(R2), [V8.S4]
	VFMLA   V8.S4, V10.S4, V0.S4
	VFMLA   V8.S4, V11.S4, V1.S4
	VFMLA   V8.S4, V12.S4, V2.S4
	VFMLA   V8.S4, V13.S4, V3.S4
	SUB     $4, R20, R20
	CMP     $4, R20
	BGE     nt_m4_vec
nt_m4_tailcheck:
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V1.S4, V1.S4, V1.S4
	VFADDP V1.S4, V1.S4, V1.S4
	VFADDP V2.S4, V2.S4, V2.S4
	VFADDP V2.S4, V2.S4, V2.S4
	VFADDP V3.S4, V3.S4, V3.S4
	VFADDP V3.S4, V3.S4, V3.S4
	CBZ    R20, nt_m4_store
nt_m4_tail:
	VLD1R.P 4(R13), [V10.S4]
	VLD1R.P 4(R14), [V11.S4]
	VLD1R.P 4(R15), [V12.S4]
	VLD1R.P 4(R16), [V13.S4]
	VLD1R.P 4(R2), [V8.S4]
	VFMLA   V8.S4, V10.S4, V0.S4
	VFMLA   V8.S4, V11.S4, V1.S4
	VFMLA   V8.S4, V12.S4, V2.S4
	VFMLA   V8.S4, V13.S4, V3.S4
	SUB     $1, R20, R20
	CBNZ    R20, nt_m4_tail
nt_m4_store:
	MOVD   R0, R17
	CBZ    R7, nt_m4_st0
	VLD1R  (R17), [V10.S4]
	VFADD   V10.S4, V0.S4, V0.S4
nt_m4_st0:
	VST1 V0.S[0], (R17)
	ADD  R3, R17, R17
	CBZ  R7, nt_m4_st1
	VLD1R (R17), [V10.S4]
	VFADD  V10.S4, V1.S4, V1.S4
nt_m4_st1:
	VST1 V1.S[0], (R17)
	ADD  R3, R17, R17
	CBZ  R7, nt_m4_st2
	VLD1R (R17), [V10.S4]
	VFADD  V10.S4, V2.S4, V2.S4
nt_m4_st2:
	VST1 V2.S[0], (R17)
	ADD  R3, R17, R17
	CBZ  R7, nt_m4_st3
	VLD1R (R17), [V10.S4]
	VFADD  V10.S4, V3.S4, V3.S4
nt_m4_st3:
	VST1 V3.S[0], (R17)
	ADD  $4, R0, R0
	SUB  $1, R4, R4
	CBNZ R4, nt_m4_loop

nt_done:
	RET

// Skinny NN: eight columns per outer iteration. V0-V7 hold the 8-column
// accumulators for up to 4 rows, V8-V9 load B, V10-V13 broadcast A rows.
TEXT ·kernelSkinnyNNAVX(SB), NOSPLIT, $0-65
	MOVD  c+0(FP), R0
	MOVD  a+8(FP), R1
	MOVD  b+16(FP), R2
	MOVD  n+24(FP), R3
	MOVD  ncols+32(FP), R4
	MOVD  k+40(FP), R5
	MOVD  astride+48(FP), R6
	MOVD  m+56(FP), R7
	MOVBU add+64(FP), R8
	LSL   $2, R3, R3
	LSL   $2, R6, R6
	SUB   $32, R3, R9
	CBZ   R4, nn_done
	CMP   $8, R4
	BLT   nn_done
	CMP   $1, R7
	BEQ   nn_m1_loop
	CMP   $2, R7
	BEQ   nn_m2_loop
	CMP   $3, R7
	BEQ   nn_m3_loop
	JMP   nn_m4_loop

nn_m1_loop:
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	CBZ  R8, nn_m1_init_done
	VLD1 (R0), [V0.S4, V1.S4]
nn_m1_init_done:
	MOVD R1, R11
	MOVD R2, R16
	MOVD R5, R10
	CBZ  R10, nn_m1_store
nn_m1_d:
	VLD1.P  16(R16), [V8.S4]
	VLD1.P  16(R16), [V9.S4]
	ADD     R9, R16, R16
	VLD1R.P 4(R11), [V10.S4]
	VFMLA   V8.S4, V10.S4, V0.S4
	VFMLA   V9.S4, V10.S4, V1.S4
	SUB     $1, R10, R10
	CBNZ    R10, nn_m1_d
nn_m1_store:
	VST1 [V0.S4, V1.S4], (R0)
	ADD  $32, R0, R0
	ADD  $32, R2, R2
	SUB  $8, R4, R4
	CMP  $8, R4
	BGE  nn_m1_loop
	B    nn_done

nn_m2_loop:
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	CBZ  R8, nn_m2_init_done
	MOVD R0, R17
	VLD1 (R17), [V0.S4, V1.S4]
	ADD  R3, R17, R17
	VLD1 (R17), [V2.S4, V3.S4]
nn_m2_init_done:
	MOVD R1, R11
	ADD  R6, R1, R12
	MOVD R2, R16
	MOVD R5, R10
	CBZ  R10, nn_m2_store
nn_m2_d:
	VLD1.P  16(R16), [V8.S4]
	VLD1.P  16(R16), [V9.S4]
	ADD     R9, R16, R16
	VLD1R.P 4(R11), [V10.S4]
	VLD1R.P 4(R12), [V11.S4]
	VFMLA   V8.S4, V10.S4, V0.S4
	VFMLA   V9.S4, V10.S4, V1.S4
	VFMLA   V8.S4, V11.S4, V2.S4
	VFMLA   V9.S4, V11.S4, V3.S4
	SUB     $1, R10, R10
	CBNZ    R10, nn_m2_d
nn_m2_store:
	MOVD R0, R17
	VST1 [V0.S4, V1.S4], (R17)
	ADD  R3, R17, R17
	VST1 [V2.S4, V3.S4], (R17)
	ADD  $32, R0, R0
	ADD  $32, R2, R2
	SUB  $8, R4, R4
	CMP  $8, R4
	BGE  nn_m2_loop
	B    nn_done

nn_m3_loop:
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	CBZ  R8, nn_m3_init_done
	MOVD R0, R17
	VLD1 (R17), [V0.S4, V1.S4]
	ADD  R3, R17, R17
	VLD1 (R17), [V2.S4, V3.S4]
	ADD  R3, R17, R17
	VLD1 (R17), [V4.S4, V5.S4]
nn_m3_init_done:
	MOVD R1, R11
	ADD  R6, R1, R12
	ADD  R6, R12, R13
	MOVD R2, R16
	MOVD R5, R10
	CBZ  R10, nn_m3_store
nn_m3_d:
	VLD1.P  16(R16), [V8.S4]
	VLD1.P  16(R16), [V9.S4]
	ADD     R9, R16, R16
	VLD1R.P 4(R11), [V10.S4]
	VLD1R.P 4(R12), [V11.S4]
	VLD1R.P 4(R13), [V12.S4]
	VFMLA   V8.S4, V10.S4, V0.S4
	VFMLA   V9.S4, V10.S4, V1.S4
	VFMLA   V8.S4, V11.S4, V2.S4
	VFMLA   V9.S4, V11.S4, V3.S4
	VFMLA   V8.S4, V12.S4, V4.S4
	VFMLA   V9.S4, V12.S4, V5.S4
	SUB     $1, R10, R10
	CBNZ    R10, nn_m3_d
nn_m3_store:
	MOVD R0, R17
	VST1 [V0.S4, V1.S4], (R17)
	ADD  R3, R17, R17
	VST1 [V2.S4, V3.S4], (R17)
	ADD  R3, R17, R17
	VST1 [V4.S4, V5.S4], (R17)
	ADD  $32, R0, R0
	ADD  $32, R2, R2
	SUB  $8, R4, R4
	CMP  $8, R4
	BGE  nn_m3_loop
	B    nn_done

nn_m4_loop:
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	CBZ  R8, nn_m4_init_done
	MOVD R0, R17
	VLD1 (R17), [V0.S4, V1.S4]
	ADD  R3, R17, R17
	VLD1 (R17), [V2.S4, V3.S4]
	ADD  R3, R17, R17
	VLD1 (R17), [V4.S4, V5.S4]
	ADD  R3, R17, R17
	VLD1 (R17), [V6.S4, V7.S4]
nn_m4_init_done:
	MOVD R1, R11
	ADD  R6, R1, R12
	ADD  R6, R12, R13
	ADD  R6, R13, R14
	MOVD R2, R16
	MOVD R5, R10
	CBZ  R10, nn_m4_store
nn_m4_d:
	VLD1.P  16(R16), [V8.S4]
	VLD1.P  16(R16), [V9.S4]
	ADD     R9, R16, R16
	VLD1R.P 4(R11), [V10.S4]
	VLD1R.P 4(R12), [V11.S4]
	VLD1R.P 4(R13), [V12.S4]
	VLD1R.P 4(R14), [V13.S4]
	VFMLA   V8.S4, V10.S4, V0.S4
	VFMLA   V9.S4, V10.S4, V1.S4
	VFMLA   V8.S4, V11.S4, V2.S4
	VFMLA   V9.S4, V11.S4, V3.S4
	VFMLA   V8.S4, V12.S4, V4.S4
	VFMLA   V9.S4, V12.S4, V5.S4
	VFMLA   V8.S4, V13.S4, V6.S4
	VFMLA   V9.S4, V13.S4, V7.S4
	SUB     $1, R10, R10
	CBNZ    R10, nn_m4_d
nn_m4_store:
	MOVD R0, R17
	VST1 [V0.S4, V1.S4], (R17)
	ADD  R3, R17, R17
	VST1 [V2.S4, V3.S4], (R17)
	ADD  R3, R17, R17
	VST1 [V4.S4, V5.S4], (R17)
	ADD  R3, R17, R17
	VST1 [V6.S4, V7.S4], (R17)
	ADD  $32, R0, R0
	ADD  $32, R2, R2
	SUB  $8, R4, R4
	CMP  $8, R4
	BGE  nn_m4_loop

nn_done:
	RET

// packTransB8NEON transposes 8 rows of B (src[q*k+d]) into [k,8]
// panels dst[d*8+q], four depths per iteration via a 4x4 NEON transpose.
TEXT ·packTransB8NEON(SB), NOSPLIT, $0-24
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD k+16(FP), R3
	LSL  $2, R3, R2
	LSR  $2, R3, R5
	AND  $3, R3, R6
	CBZ  R5, packtb8_tail
packtb8_loop:
	MOVD R1, R4
	VLD1 (R4), [V0.S4]
	ADD  R2, R4, R4
	VLD1 (R4), [V1.S4]
	ADD  R2, R4, R4
	VLD1 (R4), [V2.S4]
	ADD  R2, R4, R4
	VLD1 (R4), [V3.S4]
	ADD  R2, R4, R4
	VLD1 (R4), [V4.S4]
	ADD  R2, R4, R4
	VLD1 (R4), [V5.S4]
	ADD  R2, R4, R4
	VLD1 (R4), [V6.S4]
	ADD  R2, R4, R4
	VLD1 (R4), [V7.S4]

	VTRN1 V1.S4, V0.S4, V8.S4
	VTRN2 V1.S4, V0.S4, V9.S4
	VTRN1 V3.S4, V2.S4, V10.S4
	VTRN2 V3.S4, V2.S4, V11.S4
	VZIP1 V10.D2, V8.D2, V12.D2
	VZIP2 V10.D2, V8.D2, V16.D2
	VZIP1 V11.D2, V9.D2, V14.D2
	VZIP2 V11.D2, V9.D2, V18.D2

	VTRN1 V5.S4, V4.S4, V8.S4
	VTRN2 V5.S4, V4.S4, V9.S4
	VTRN1 V7.S4, V6.S4, V10.S4
	VTRN2 V7.S4, V6.S4, V11.S4
	VZIP1 V10.D2, V8.D2, V13.D2
	VZIP2 V10.D2, V8.D2, V17.D2
	VZIP1 V11.D2, V9.D2, V15.D2
	VZIP2 V11.D2, V9.D2, V19.D2

	VST1 [V12.S4, V13.S4], (R0)
	ADD  $32, R0, R0
	VST1 [V14.S4, V15.S4], (R0)
	ADD  $32, R0, R0
	VST1 [V16.S4, V17.S4], (R0)
	ADD  $32, R0, R0
	VST1 [V18.S4, V19.S4], (R0)
	ADD  $32, R0, R0
	ADD  $16, R1, R1
	SUB  $1, R5, R5
	CBNZ R5, packtb8_loop
packtb8_tail:
	CBZ R6, packtb8_done
packtb8_tail_depth:
	MOVD R1, R4
	MOVD $8, R5
packtb8_tail_q:
	FMOVS (R4), F0
	FMOVS F0, (R0)
	ADD  R2, R4, R4
	ADD  $4, R0, R0
	SUB  $1, R5, R5
	CBNZ R5, packtb8_tail_q
	ADD  $4, R1, R1
	SUB  $1, R6, R6
	CBNZ R6, packtb8_tail_depth
packtb8_done:
	RET
