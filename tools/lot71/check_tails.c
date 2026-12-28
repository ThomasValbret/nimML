/* Compare the two real kernels. Each input and output ends at a guard
 * page, including every row of W. No padding before the protected page.
 * Build with -DNML_COMPARE_TAIL71 and link with ordered_contract.c. */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static size_t page;

static char *guarded(size_t rows) {
    char *p = mmap(NULL, 2 * rows * page, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(p != MAP_FAILED);
    for (size_t i = 0; i < rows; ++i)
        assert(mprotect(p + (2*i+1)*page, page, PROT_NONE) == 0);
    return p;
}

#define CHECK(T, name) do { \
    extern uint64_t name(T*,const T*,const T*,int,int,int); \
    extern uint64_t name##_lot70(T*,const T*,const T*,int,int,int); \
    const int depth=9, pitch=2*page/sizeof(T); \
    char *weights=guarded(depth), *inputs=guarded(1), *outputs=guarded(1); \
    T *x=(T*)(inputs+page)-depth; \
    for(int p=0;p<depth;p++) x[p]=(T)(p-4)/(T)7; \
    for(int n=1;n<=64;n++){ \
        T *w=(T*)(weights+page)-n, *y=(T*)(outputs+page)-n, old[64]; \
        for(int p=0;p<depth;p++) for(int j=0;j<n;j++) \
            w[p*pitch+j]=(T)((p*31+j*19)%89-42)/(T)11; \
        for(int bad=-1;bad<n;bad++){ \
            for(int j=0;j<n;j++) old[j]=y[j]=(T)-123; \
            if(bad>=0) w[bad]=(T)INFINITY; \
            uint64_t mask=n==64?UINT64_MAX:(UINT64_C(1)<<n)-1; \
            if(bad>=0) mask^=UINT64_C(1)<<bad; \
            assert(name##_lot70(old,x,w,depth,pitch,n)==mask); \
            assert(name(y,x,w,depth,pitch,n)==mask); \
            assert(!memcmp(old,y,n*sizeof(T))); \
            if(bad>=0){ \
                assert(y[bad]==(T)-123); \
                w[bad]=(T)((bad*19)%89-42)/(T)11; \
            } \
        } \
    } \
    munmap(weights,2*depth*page); munmap(inputs,2*page); munmap(outputs,2*page); \
    puts("PASS guard pages and finite masks 1..64 " #name); \
} while(0)

#if defined(NDEBUG)
#error assertions must be enabled
#endif
int main(void) {
    page = sysconf(_SC_PAGESIZE);
    assert(page >= 512 && page < (1u<<24));
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        CHECK(float, nml_small_avx2_wide);
        CHECK(double, nml_small_avx2_residual);
    }
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma")) {
        CHECK(float, nml_small_avx512_wide);
        CHECK(double, nml_small_avx512_residual);
    }
#elif defined(__aarch64__)
    CHECK(float, nml_small_neon_wide);
    CHECK(double, nml_small_neon_residual);
#endif
    return 0;
}
