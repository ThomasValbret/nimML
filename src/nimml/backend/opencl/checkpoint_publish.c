#define _GNU_SOURCE
#include "checkpoint_publish.h"
#include <errno.h>
#include <fcntl.h>
#include <sys/syscall.h>
#include <unistd.h>
int nml_cl_publish_checkpoint(const char *staging, const char *destination) {
  if (!staging || !destination) return EINVAL;
#ifdef SYS_renameat2
  if (syscall(SYS_renameat2,AT_FDCWD,staging,AT_FDCWD,destination,1U)==0) return 0;
  return errno; /* RENAME_NOREPLACE=1; fail closed if kernel/FS unsupported. */
#else
  return ENOSYS;
#endif
}
