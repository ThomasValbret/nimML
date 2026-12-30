#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/checkpoint_publish.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>
int main(void) {
  char root[]="/tmp/nimml-publish-XXXXXX";
  assert(mkdtemp(root));
  char a[256],b[256],dest[256],marker[256];
  assert(snprintf(a,sizeof(a),"%s/a",root)>0);
  assert(snprintf(b,sizeof(b),"%s/b",root)>0);
  assert(snprintf(dest,sizeof(dest),"%s/state",root)>0);
  assert(snprintf(marker,sizeof(marker),"%s/state/keep",root)>0);
  assert(mkdir(a,0700)==0 && mkdir(b,0700)==0);
  FILE *f=fopen(dest,"w"); assert(f); fputs("existing",f); assert(fclose(f)==0);
  assert(nml_cl_publish_checkpoint(a,dest)==EEXIST);
  assert(unlink(dest)==0);
  assert(nml_cl_publish_checkpoint(a,dest)==0);
  assert(access(a,F_OK)!=0 && access(dest,F_OK)==0);
  f=fopen(marker,"w"); assert(f); fputs("keep",f); assert(fclose(f)==0);
  assert(nml_cl_publish_checkpoint(b,dest)==EEXIST);
  assert(access(b,F_OK)==0 && access(marker,F_OK)==0);
  assert(unlink(marker)==0 && rmdir(dest)==0 && rmdir(b)==0 && rmdir(root)==0);
  puts("PASS checkpoint atomic no-replace publication");
  return 0;
}
