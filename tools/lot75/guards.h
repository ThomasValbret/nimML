/* Linux only. End both operands directly against an inaccessible page.
 * The first float before the live range is never a valid destination. */
#include <sys/mman.h>
#include <unistd.h>

static void check_edges(const char *isa, int grad) {
  const size_t page=(size_t)sysconf(_SC_PAGESIZE);
  const size_t bytes=((width*maxRows+1)*sizeof(float)+page-1)/page*page;
  char *base[2];
  for(int i=0;i<2;i++){
    base[i]=mmap(NULL,bytes+page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if(base[i]==MAP_FAILED || mprotect(base[i]+bytes,page,PROT_NONE))abort();
  }
  float *end=(float*)(base[0]+bytes), *dst=(float*)(base[1]+bytes);
  for(int i=1;i<=width*maxRows;i++)end[-i]=(float)(i%29-12)/13;
  if(mprotect(base[0],bytes,PROT_READ))abort();
  char name[96];
  snprintf(name,sizeof(name),"nml_%s_add_bias_rows%s_ps",isa,grad?"_grad":"");
  int checked=0;
  int heights[]={1,2,3,4,9,512,513};
  for(size_t h=0;h<sizeof(heights)/sizeof(*heights);h++){
    int rows=heights[h];
    for(int n=32;n<=1025;n++){
      /* All tail masks in both the first and the last block. Limit
       * the large page-crossing inputs to the dispatch boundaries. */
      if(n>161 && n<1008 && !(n>=510 && n<=513))continue;
      if(rows>9 && n!=65 && n!=128 && n!=511 && n!=1024 && n!=1025)continue;
      int written=grad?n:rows*n;
      const float *b=end-(grad?rows*n:n);
      float *a=dst-written, *want=reference[0]+1;
      memcpy(want-1,src,(written+1)*sizeof(float));
      for(int r=0;r<rows;r++)
        for(int j=0;j<n;j++)
          want[grad?j:r*n+j]+=b[grad?r*n+j:j];
      for(int v=0;v<count;v++){
        op fn=dlsym(libs[v],name);
        if(!fn){fprintf(stderr,"%s\n",dlerror());exit(1);}
        memcpy(a-1,src,(written+1)*sizeof(float));
        fn(a,b,rows,n);
        if(memcmp(a-1,want-1,(written+1)*sizeof(float))){
          fprintf(stderr,"mismatch %s %dx%d version %d\n",name,rows,n,v);exit(1);
        }
        checked++;
      }
    }
  }
  for(int i=0;i<2;i++)if(munmap(base[i],bytes+page))abort();
  fprintf(stderr,"%s guard page PASS %d calls\n",isa,checked);
}
