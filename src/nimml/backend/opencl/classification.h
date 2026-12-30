#ifndef NML_CL_CLASSIFICATION_H
#define NML_CL_CLASSIFICATION_H
#include "bridge.h"
/* op: 0 softmax, 1 per-row mean-CE contribution, 2 mean-CE gradient,
 * 3 per-row accuracy contribution. Inputs are never changed. Labels are
 * FP32 exact class IDs (not probabilities), one per row. */
int nml_cl_classify(nml_cl_buffer *logits,nml_cl_buffer *labels,
                    int rows,int cols,int op,nml_cl_buffer **out,
                    char *err,size_t cap);
#endif
