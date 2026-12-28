#ifndef NML_ORDERED_STEP_H
#define NML_ORDERED_STEP_H

#define SELECT(V,U,mask,a,b) ((V)(((U)(a)&(mask))|((U)(b)&~(mask))))
#define ORDER_PORTABLE(V,U,hi,lo,a,b) do { \
    U absmask = (U){0}; \
    absmask = ~absmask >> 1; \
    V as = (V)((U)(a)&absmask), ax = (V)((U)(b)&absmask); \
    U mask = (U)(as >= ax); \
    (hi) = SELECT(V,U,mask,a,b); (lo) = SELECT(V,U,mask,b,a); \
} while (0)

/* Register-only magnitude ordering for Neumaier's correction. The sum,
 * residual and K traversal stay in the same order. No memory operand,
 * clobber or compiler barrier between independent accumulators. */
#if defined(NML_FREEZE_72) || defined(NML_OLD_ORDER) || \
    (defined(NML_EXTENDED_ORDER) && (defined(NML_FREEZE_73) || !defined(__x86_64__)))
#define ORDER_PAIR ORDER_PORTABLE
#else
#define ORDER_PAIR(V,U,hi,lo,a,b) ORDER_##V(V,U,hi,lo,a,b)
#if defined(__x86_64__)
#define ORDER_f8 ORDER_PORTABLE
#define ORDER_tailf ORDER_PORTABLE
#define ORDER_taild ORDER_PORTABLE
#define ORDER_sf8 ORDER_PORTABLE
#define ORDER_d4 ORDER_PORTABLE
/* AVX-512DQ is checked together with OS ZMM state. 7 selects the operand
 * of greater magnitude WITH its sign. XOR3 (truth table 0x96) recovers
 * the other operand exactly. Opposite-sign ties cancel exactly in either
 * order. A nonfinite operand poisons t and still triggers scalar replay.
 * Early clobber protects both inputs until the second instruction. */
#define ORDER_INTRINSIC(op,hi,lo,a,b) do { \
    (hi)=_mm512_range_##op((a),(b),7); \
    (lo)=(__typeof__(lo))_mm512_ternarylogic_epi32((__m512i)(a),(__m512i)(b),(__m512i)(hi),0x96); \
} while (0)
#define ORDER_512(suffix,hi,lo,a,b) do { \
    (lo)=(a); \
    __asm__("vrange" #suffix " {$7, %2, %1, %0|%0, %1, %2, 7}\n\t" \
            "vpternlogd {$0x96, %2, %0, %1|%1, %0, %2, 0x96}" \
            : "=&v"(hi), "+v"(lo) : "v"(b)); \
} while (0)
#if defined(NML_EXTENDED_ORDER)
#define ORDER_f16(V,U,hi,lo,a,b) ORDER_INTRINSIC(ps,hi,lo,a,b)
#define ORDER_d8(V,U,hi,lo,a,b)  ORDER_INTRINSIC(pd,hi,lo,a,b)
/* Register order is pinned only in GCC's compensated attention backward
 * kernels. Use the same two operations as intrinsics in the C control. */
#if !defined(__clang__) && !defined(NML_INTRINSICS74)
#define GRAD_ORDER(V,U,hi,lo,a,b) GRAD_##V(V,U,hi,lo,a,b)
#define GRAD_f16(V,U,hi,lo,a,b) ORDER_512(ps,hi,lo,a,b)
#define GRAD_d8(V,U,hi,lo,a,b)  ORDER_512(pd,hi,lo,a,b)
#define GRAD_f8 ORDER_PORTABLE
#define GRAD_d4 ORDER_PORTABLE
#endif
#else
#define ORDER_sf16(V,U,hi,lo,a,b) ORDER_512(ps,hi,lo,a,b)
#define ORDER_d8(V,U,hi,lo,a,b)   ORDER_512(pd,hi,lo,a,b)
#endif
#elif defined(__aarch64__)
/* FACGE compares absolute values directly. Select the original bits,
 * including the sign of zero, and recover the complement by XOR. */
#define ORDER_ARM(shape,hi,lo,a,b) \
    __asm__("facge %0." shape ", %2." shape ", %3." shape "\n\t" \
            "eor %1.16b, %2.16b, %3.16b\n\t" \
            "bsl %0.16b, %2.16b, %3.16b\n\t" \
            "eor %1.16b, %1.16b, %0.16b" \
            : "=&w"(hi), "=&w"(lo) : "w"(a), "w"(b))
#define ORDER_sf4(V,U,hi,lo,a,b) ORDER_ARM("4s",hi,lo,a,b)
#define ORDER_d2(V,U,hi,lo,a,b)  ORDER_ARM("2d",hi,lo,a,b)
#endif
#endif

#ifndef GRAD_ORDER
#define GRAD_ORDER ORDER_PAIR
#endif
#define STEP(V,U,sum,corr,x) ORDERED_STEP(ORDER_PAIR,V,U,sum,corr,x)
#define GRAD_STEP(V,U,sum,corr,x) ORDERED_STEP(GRAD_ORDER,V,U,sum,corr,x)
#define ORDERED_STEP(order,V,U,sum,corr,x) do { \
    V t = (sum) + (x), hi, lo; \
    order(V,U,hi,lo,sum,x); \
    (corr) += (hi-t)+lo; \
    (sum) = t; \
} while (0)

#endif
