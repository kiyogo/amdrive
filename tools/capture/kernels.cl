// Reference OpenCL C kernels for AMD Polaris (gfx803) golden capture.
// Uses identical deterministic inputs and element semantics as CUDA/SPIR-V backends.

__kernel void vector_add_i32(__global const int *a, __global const int *b, __global int *out, const unsigned int n) {
    unsigned int idx = get_global_id(0);
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

__kernel void vector_sub_i32(__global const int *a, __global const int *b, __global int *out, const unsigned int n) {
    unsigned int idx = get_global_id(0);
    if (idx < n) {
        out[idx] = a[idx] - b[idx];
    }
}

__kernel void vector_mul_i32(__global const int *a, __global const int *b, __global int *out, const unsigned int n) {
    unsigned int idx = get_global_id(0);
    if (idx < n) {
        out[idx] = a[idx] * b[idx];
    }
}

__kernel void vector_add_f32(__global const float *a, __global const float *b, __global float *out, const unsigned int n) {
    unsigned int idx = get_global_id(0);
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}
