/*
 * Real Standalone C End-to-End ABI Verification Program for `amdrive`.
 *
 * Compiled with system `gcc` and dynamically linked against `libamdrive_cuda.so`
 * and `libamdrive_cudart.so` (ZERO Rust code in this test client!).
 *
 * Verifies:
 *  1. Pure C CUDA Driver API (`cuInit`, `cuDeviceGetName`, `cuCtxCreate_v2`,
 *     `cuModuleLoad` from disk `.ptx`, `cuLaunchKernel`, `cuMemcpyDtoH_v2`)
 *     executing `vector_add_i32` (65,536 elements, 262,144 bytes) on real
 *     AMD Radeon RX 590 GME with 0 differing bytes vs golden reference!
 *  2. Authentic nvcc/clang Fatbinary Registration ABI (`__fatBinC_Wrapper_t`
 *     0x466243b1 -> `0xba55ed50` FatbinHeader -> `FATBIN_KIND_PTX` ->
 *     `__cudaRegisterFatBinary`, `__cudaRegisterFunction`, `cudaLaunchKernel`)
 *     executing `vector_mul_i32` (65,536 elements, 262,144 bytes) on real
 *     AMD Radeon RX 590 GME with 0 differing bytes vs golden reference!
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUdevice;
typedef uint64_t CUdeviceptr;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef uint32_t CUresult;

typedef void *cudaStream_t;
typedef void *cudaEvent_t;
typedef uint32_t cudaError_t;

typedef struct {
    unsigned int x, y, z;
} dim3;

typedef struct {
    uint32_t magic;
    uint32_t version;
    const void *data;
    const void *filename_or_fatbins;
} FatbinWrapper;

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint16_t version;
    uint16_t header_size;
    uint64_t fat_size;
} FatbinHeader;

typedef struct __attribute__((packed)) {
    uint16_t kind;
    uint16_t unknown0;
    uint32_t header_size;
    uint64_t size;
    uint32_t compressed_size;
    uint32_t unknown1;
    uint16_t minor;
    uint16_t major;
    uint32_t arch;
    uint32_t obj_name_offset;
    uint32_t obj_name_len;
    uint64_t flags;
    uint64_t zero;
    uint64_t decompressed_size;
} FatbinEntryHeader;

/* Driver API symbols imported from libamdrive_cuda.so */
extern CUresult cuInit(unsigned int flags);
extern CUresult cuDeviceGet(CUdevice *dev, int ordinal);
extern CUresult cuDeviceGetName(char *name, int len, CUdevice dev);
extern CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev);
extern CUresult cuCtxDestroy_v2(CUcontext ctx);
extern CUresult cuCtxSynchronize(void);
extern CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize);
extern CUresult cuMemFree_v2(CUdeviceptr dptr);
extern CUresult cuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t bytes);
extern CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t bytes);
extern CUresult cuModuleLoad(CUmodule *module, const char *fname);
extern CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name);
extern CUresult cuModuleUnload(CUmodule hmod);
extern CUresult cuLaunchKernel(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz,
                               unsigned int bx, unsigned int by, unsigned int bz,
                               unsigned int shared_mem, CUstream stream, void **params,
                               void **extra);

/* Runtime API & nvcc fatbinary registration symbols imported from libamdrive_cudart.so */
extern void **__cudaRegisterFatBinary(const void *fat_cubin);
extern void __cudaRegisterFatBinaryEnd(void **handle);
extern void __cudaUnregisterFatBinary(void **handle);
extern void __cudaRegisterFunction(void **handle, const char *host_fun, char *device_fun,
                                   const char *device_name, int thread_limit, void *tid,
                                   void *bid, void *bdim, void *gdim, int *wsize);
extern cudaError_t cudaSetDevice(int dev);
extern cudaError_t cudaMalloc(void **ptr, size_t size);
extern cudaError_t cudaFree(void *ptr);
extern cudaError_t cudaMemcpy(void *dst, const void *src, size_t count, uint32_t kind);
extern cudaError_t cudaDeviceSynchronize(void);
extern cudaError_t cudaDeviceReset(void);
extern cudaError_t cudaEventCreate(cudaEvent_t *ev);
extern cudaError_t cudaEventDestroy(cudaEvent_t ev);
extern cudaError_t cudaEventRecord(cudaEvent_t ev, cudaStream_t stream);
extern cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t end);
extern cudaError_t cudaLaunchKernel(const void *func, dim3 grid, dim3 block, void **args,
                                    size_t shared_mem, cudaStream_t stream);

static void check_cu(CUresult r, const char *msg) {
    if (r != 0) {
        fprintf(stderr, "FAIL CU (%u): %s\n", r, msg);
        exit(1);
    }
}

static void check_rt(cudaError_t r, const char *msg) {
    if (r != 0) {
        fprintf(stderr, "FAIL RT (%u): %s\n", r, msg);
        exit(1);
    }
}

static uint8_t *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Cannot open %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "Read error on %s\n", path);
        exit(1);
    }
    buf[sz] = 0;
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static void make_inputs(int32_t *a, int32_t *b, size_t n) {
    uint32_t xa = 0x20260590u;
    uint32_t xb = 0x20260590u ^ 0xA5A55A5Au;
    for (size_t i = 0; i < n; i++) {
        xa = xa * 1664525u + 1013904223u;
        xb = xb * 1664525u + 1013904223u;
        a[i] = (int32_t)(xa & 0xFFFFu) - 32768;
        b[i] = (int32_t)((xb >> 8) & 0xFFFFu) - 32768;
    }
}

static void host_stub_vector_mul_i32(void) {}

int main(void) {
    const size_t N = 65536;
    const size_t BYTES = N * sizeof(int32_t);
    int32_t *a = (int32_t *)malloc(BYTES);
    int32_t *b = (int32_t *)malloc(BYTES);
    int32_t *out = (int32_t *)calloc(N, sizeof(int32_t));
    make_inputs(a, b, N);

    /* === Part 1: Pure C Driver API (cuModuleLoad from disk -> RX 590 GME) === */
    check_cu(cuInit(0), "cuInit");
    CUdevice dev = -1;
    check_cu(cuDeviceGet(&dev, 0), "cuDeviceGet");
    char name[128] = {0};
    check_cu(cuDeviceGetName(name, sizeof(name), dev), "cuDeviceGetName");
    printf("[C-ABI Driver] Device 0: %s\n", name);

    CUcontext ctx = NULL;
    check_cu(cuCtxCreate_v2(&ctx, 0, dev), "cuCtxCreate_v2");
    CUmodule mod = NULL;
    CUfunction fn = NULL;
    check_cu(cuModuleLoad(&mod, "tests/cuda-api/vector_add_i32.ptx"), "cuModuleLoad");
    check_cu(cuModuleGetFunction(&fn, mod, "vector_add_i32"), "cuModuleGetFunction");

    CUdeviceptr d_a = 0, d_b = 0, d_out = 0;
    check_cu(cuMemAlloc_v2(&d_a, BYTES), "cuMemAlloc d_a");
    check_cu(cuMemAlloc_v2(&d_b, BYTES), "cuMemAlloc d_b");
    check_cu(cuMemAlloc_v2(&d_out, BYTES), "cuMemAlloc d_out");
    check_cu(cuMemcpyHtoD_v2(d_a, a, BYTES), "HtoD a");
    check_cu(cuMemcpyHtoD_v2(d_b, b, BYTES), "HtoD b");

    uint32_t n32 = (uint32_t)N;
    void *params[4] = { &d_a, &d_b, &d_out, &n32 };
    check_cu(cuLaunchKernel(fn, (uint32_t)(N / 64), 1, 1, 64, 1, 1, 0, NULL, params, NULL),
             "cuLaunchKernel vector_add_i32");
    check_cu(cuCtxSynchronize(), "cuCtxSynchronize");
    check_cu(cuMemcpyDtoH_v2(out, d_out, BYTES), "DtoH out");

    size_t ref_len = 0;
    uint8_t *ref_add = read_file("artifacts/reference/vector_add_i32/output.bin", &ref_len);
    if (ref_len != BYTES || memcmp(out, ref_add, BYTES) != 0) {
        fprintf(stderr, "FAIL: C-ABI Driver vector_add_i32 differed from golden!\n");
        return 1;
    }
    printf("[C-ABI Driver] vector_add_i32 (cuModuleLoad): 262144 bytes, diff=0 -> STRICT PASS\n");
    free(ref_add);
    check_cu(cuModuleUnload(mod), "cuModuleUnload");
    check_cu(cuMemFree_v2(d_out), "cuMemFree d_out");
    check_cu(cuMemFree_v2(d_b), "cuMemFree d_b");
    check_cu(cuMemFree_v2(d_a), "cuMemFree d_a");
    check_cu(cuCtxDestroy_v2(ctx), "cuCtxDestroy_v2");

    /* === Part 2: Pure C Runtime API + Authentic NVIDIA Fatbinary Registration ABI === */
    size_t ptx_len = 0;
    uint8_t *ptx_mul = read_file("tests/cuda-api/vector_mul_i32.ptx", &ptx_len);
    size_t padded_ptx = ((ptx_len + 1) + 7u) & ~7u;
    size_t fat_total = sizeof(FatbinHeader) + sizeof(FatbinEntryHeader) + padded_ptx;
    uint8_t *fat_buf = (uint8_t *)calloc(1, fat_total);

    FatbinHeader *fh = (FatbinHeader *)fat_buf;
    fh->magic = 0xBA55ED50u;
    fh->version = 1;
    fh->header_size = (uint16_t)sizeof(FatbinHeader);
    fh->fat_size = (uint64_t)(sizeof(FatbinEntryHeader) + padded_ptx);

    FatbinEntryHeader *eh = (FatbinEntryHeader *)(fat_buf + sizeof(FatbinHeader));
    eh->kind = 1; /* FATBIN_KIND_PTX */
    eh->header_size = (uint32_t)sizeof(FatbinEntryHeader);
    eh->size = (uint64_t)padded_ptx;
    eh->major = 7;
    eh->minor = 0;
    eh->arch = 61;
    eh->flags = 0; /* uncompressed PTX */
    memcpy(fat_buf + sizeof(FatbinHeader) + sizeof(FatbinEntryHeader), ptx_mul, ptx_len + 1);

    FatbinWrapper wrapper = { 0x466243B1u, 1, fat_buf, NULL };
    void **fb_handle = __cudaRegisterFatBinary(&wrapper);
    __cudaRegisterFunction(fb_handle, (const char *)(uintptr_t)&host_stub_vector_mul_i32,
                           (char *)"vector_mul_i32", "vector_mul_i32", -1,
                           NULL, NULL, NULL, NULL, NULL);
    __cudaRegisterFatBinaryEnd(fb_handle);

    check_rt(cudaSetDevice(0), "cudaSetDevice");
    void *rt_a = NULL, *rt_b = NULL, *rt_out = NULL;
    check_rt(cudaMalloc(&rt_a, BYTES), "cudaMalloc rt_a");
    check_rt(cudaMalloc(&rt_b, BYTES), "cudaMalloc rt_b");
    check_rt(cudaMalloc(&rt_out, BYTES), "cudaMalloc rt_out");
    check_rt(cudaMemcpy(rt_a, a, BYTES, 1 /* H2D */), "cudaMemcpy H2D a");
    check_rt(cudaMemcpy(rt_b, b, BYTES, 1 /* H2D */), "cudaMemcpy H2D b");

    cudaEvent_t ev0 = NULL, ev1 = NULL;
    check_rt(cudaEventCreate(&ev0), "cudaEventCreate 0");
    check_rt(cudaEventCreate(&ev1), "cudaEventCreate 1");
    check_rt(cudaEventRecord(ev0, NULL), "cudaEventRecord 0");

    uint64_t p_a = (uint64_t)(uintptr_t)rt_a;
    uint64_t p_b = (uint64_t)(uintptr_t)rt_b;
    uint64_t p_o = (uint64_t)(uintptr_t)rt_out;
    void *rt_args[4] = { &p_a, &p_b, &p_o, &n32 };
    dim3 grid = { (unsigned int)(N / 64), 1, 1 };
    dim3 block = { 64, 1, 1 };
    check_rt(cudaLaunchKernel((const void *)(uintptr_t)&host_stub_vector_mul_i32,
                              grid, block, rt_args, 0, NULL),
             "cudaLaunchKernel via __cudaRegisterFatBinary");
    check_rt(cudaEventRecord(ev1, NULL), "cudaEventRecord 1");
    check_rt(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    float ms = -1.0f;
    check_rt(cudaEventElapsedTime(&ms, ev0, ev1), "cudaEventElapsedTime");

    memset(out, 0, BYTES);
    check_rt(cudaMemcpy(out, rt_out, BYTES, 2 /* D2H */), "cudaMemcpy D2H out");
    uint8_t *ref_mul = read_file("artifacts/reference/vector_mul_i32/output.bin", &ref_len);
    if (ref_len != BYTES || memcmp(out, ref_mul, BYTES) != 0) {
        fprintf(stderr, "FAIL: C-ABI Fatbin Runtime vector_mul_i32 differed from golden!\n");
        return 1;
    }
    printf("[C-ABI Runtime+Fatbin] vector_mul_i32: 262144 bytes, diff=0, gpu=%.4f ms -> STRICT PASS\n", ms);

    free(ref_mul);
    check_rt(cudaEventDestroy(ev1), "cudaEventDestroy 1");
    check_rt(cudaEventDestroy(ev0), "cudaEventDestroy 0");
    check_rt(cudaFree(rt_out), "cudaFree rt_out");
    check_rt(cudaFree(rt_b), "cudaFree rt_b");
    check_rt(cudaFree(rt_a), "cudaFree rt_a");
    __cudaUnregisterFatBinary(fb_handle);
    check_rt(cudaDeviceReset(), "cudaDeviceReset");

    free(fat_buf);
    free(ptx_mul);
    free(out);
    free(b);
    free(a);
    printf("ALL STANDALONE C-ABI DYNAMIC-LINK TESTS PASSED ON REAL RX 590 GME!\n");
    return 0;
}
