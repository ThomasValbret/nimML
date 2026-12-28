/* Linux: an inaccessible page follows each query, output, and key row.
 * The next key after the last live row is also mapped inaccessible. */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(NDEBUG) || defined(__FAST_MATH__)
#error requires assertions and strict IEEE arithmetic
#endif
static size_t page;
static char *guarded(size_t rows) {
    char *p=mmap(NULL,(2*rows+1)*page,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    assert(p!=MAP_FAILED);
    for(size_t i=0;i<rows;i++)
        assert(mprotect(p+2*i*page,page,PROT_READ|PROT_WRITE)==0);
    return p;
}

#define CHECK(T,NAME,LANES) do { \
    extern uint64_t NAME(T*,const T*,const T*,int64_t,int64_t,int64_t,double); \
    char *keys=guarded(64), *query=guarded(1), *out=guarded(1); \
    int stride=2*page/sizeof(T); \
    for(int d=16;d<=256;d++){ \
        T *q=(T*)(query+page)-d; \
        for(int p=0;p<d;p++)q[p]=(T)1; \
        for(int n=(d==29||d==137)?1:64;n<=64;n++){ \
            int live=n/LANES*LANES; \
            T *k=(T*)(keys+(2*(64-n)+1)*page)-d, *y=(T*)(out+page)-n; \
            for(int j=0;j<n;j++){ \
                for(int p=0;p<d;p++)k[j*stride+p]=(T)(j+1); \
                y[j]=(T)-1; \
            } \
            uint64_t mask=live==64?UINT64_MAX:(UINT64_C(1)<<live)-1; \
            assert(NAME(y,q,k,n,d,stride,0.5)==mask); \
            for(int j=0;j<n;j++)assert(y[j]==(j<live?(T)(d*(j+1)*0.5):(T)-1)); \
            if(n==64 && (d==30||d==128||d==255))for(int j=0;j<n;j++){ \
                k[j*stride+d-1]=INFINITY; y[j]=(T)-1; \
                assert(NAME(y,q,k,n,d,stride,0.5)==(mask^(UINT64_C(1)<<j))); \
                assert(y[j]==(T)-1); k[j*stride+d-1]=(T)(j+1); \
            } \
        } \
    } \
    assert(!NAME(NULL,NULL,NULL,64,15,stride,1)); \
    assert(!NAME(NULL,NULL,NULL,64,257,stride,1)); \
    assert(!NAME(NULL,NULL,NULL,65,64,stride,1)); \
    assert(!NAME(NULL,NULL,NULL,64,64,63,1)); \
    assert(!munmap(keys,129*page) && !munmap(query,3*page) && !munmap(out,3*page)); \
    puts("PASS guarded features 16..256 and keys 1..64 " #NAME); \
} while(0)

int main(void) {
    page=sysconf(_SC_PAGESIZE);
    assert(page>=2048 && page<(1u<<24));
#if defined(__x86_64__)
    if(__builtin_cpu_supports("avx2")){
        CHECK(float,nml_attn_scores_avx2_f32,8);
        CHECK(double,nml_attn_scores_avx2_f64,4);
    }
    if(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
       __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl")){
        CHECK(float,nml_attn_scores_avx512_f32,16);
        CHECK(double,nml_attn_scores_avx512_f64,8);
    }
#elif defined(__aarch64__)
    CHECK(float,nml_attn_scores_neon_f32,4);
    CHECK(double,nml_attn_scores_neon_f64,2);
#endif
#if defined(__x86_64__) || defined(__aarch64__)
    CHECK(float,nml_attn_scores_tail_f32,1);
    CHECK(double,nml_attn_scores_tail_f64,1);
#endif
    return 0;
}
