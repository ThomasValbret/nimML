#ifndef NIMML_OPENCL_ADAM_H
#define NIMML_OPENCL_ADAM_H
#include "bridge.h"
/* All inputs remain immutable. Publish THREE fresh outputs together or none.
 * m/v both NULL means zero initial moments. Corrections are 1-beta^step,
 * computed in host float64 and rounded to FP32, not device pow(). */
int nml_cl_adam(nml_cl_buffer *value, nml_cl_buffer *gradient,
                nml_cl_buffer *moment, nml_cl_buffer *variance,
                float rate, float beta1, float beta2, float epsilon,
                float decay, float correction1, float correction2,
                int decoupled, nml_cl_buffer **next_value,
                nml_cl_buffer **next_moment, nml_cl_buffer **next_variance,
                char *err, size_t cap);
#endif
