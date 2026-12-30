#ifndef NIMML_OPENCL_CHECKPOINT_PUBLISH_H
#define NIMML_OPENCL_CHECKPOINT_PUBLISH_H
/* Linux: publish a sibling staging directory atomically, without replacing
 * ANY existing file/directory/symlink. Returns errno; no copying fallback. */
int nml_cl_publish_checkpoint(const char *staging, const char *destination);
#endif
