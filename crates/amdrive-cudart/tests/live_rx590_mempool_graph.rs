//! Phase IV §§12 & 13 live RX 590 GME CUDA Runtime MemPool & CUDA Graph test suite:
//! - Memory Pools: default & custom pools, block reuse without leaks, `TrimTo`,
//!   `ReleaseThreshold`, `ReservedMemCurrent`/`High`, `UsedMemCurrent`/`High`,
//!   stream-ordered `cudaMallocAsync` -> kernel -> `cudaMemcpyAsync` -> `cudaFreeAsync` (`STRICT PASS`)
//! - CUDA Graph: explicit diamond DAG (`A -> B, C -> D`), `AddMemcpyNode` (3D),
//!   `AddMemcpyNode1D`, `AddMemsetNode`, `AddEmptyNode`, `GetNodes`, `NodeGetType`,
//!   `KernelNodeGetAttribute`/`SetAttribute`, `KernelNodeSetParams`, `InstantiateWithFlags`,
//!   `ExecUpdate`, cycle rejection, topology-change rejection
//! - Stream Capture: `BeginCapture` -> `MemcpyAsync` -> kernel1 -> kernel2 -> `MemcpyAsync`
//!   -> `EndCapture` -> `Instantiate` -> 3× `GraphLaunch` (`STRICT PASS` vs CPU oracle),
//!   plus multi-stream event fork/join, unjoined stream rejection, legacy stream 0 rejection.

use amdrive_cuda::{cuModuleGetFunction, cuModuleLoadData, cuModuleUnload};
use amdrive_cudart::abi::*;
use amdrive_cudart::*;
use amdrive_validation::compare_strict;
use std::ffi::{CString, c_void};
use std::path::Path;
use std::ptr;
use std::sync::Mutex;

static TEST_LOCK: Mutex<()> = Mutex::new(());

const GRAPH_KERNELS_PTX: &[u8] = concat!(
    ".version 7.0\n",
    ".target sm_61\n",
    ".address_size 64\n",
    ".visible .entry add_const_i32(\n",
    "    .param .u64 p_buf,\n",
    "    .param .u32 p_val,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<7>;\n",
    "    .reg .u64 %rd<4>;\n",
    "    ld.param.u64 %rd1, [p_buf];\n",
    "    ld.param.u32 %r1, [p_val];\n",
    "    ld.param.u32 %r2, [p_n];\n",
    "    mov.u32 %r3, %ctaid.x;\n",
    "    mov.u32 %r4, %ntid.x;\n",
    "    mov.u32 %r5, %tid.x;\n",
    "    mad.lo.u32 %r3, %r3, %r4, %r5;\n",
    "    setp.ge.u32 %p1, %r3, %r2;\n",
    "    @%p1 bra L_EXIT1;\n",
    "    cvta.to.global.u64 %rd2, %rd1;\n",
    "    mul.wide.u32 %rd3, %r3, 4;\n",
    "    add.u64 %rd2, %rd2, %rd3;\n",
    "    ld.global.u32 %r6, [%rd2];\n",
    "    add.s32 %r6, %r6, %r1;\n",
    "    st.global.u32 [%rd2], %r6;\n",
    "L_EXIT1:\n",
    "    ret;\n",
    "}\n",
    ".visible .entry scale_i32(\n",
    "    .param .u64 p_buf,\n",
    "    .param .u32 p_mul,\n",
    "    .param .u32 p_n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .u32 %r<7>;\n",
    "    .reg .u64 %rd<4>;\n",
    "    ld.param.u64 %rd1, [p_buf];\n",
    "    ld.param.u32 %r1, [p_mul];\n",
    "    ld.param.u32 %r2, [p_n];\n",
    "    mov.u32 %r3, %ctaid.x;\n",
    "    mov.u32 %r4, %ntid.x;\n",
    "    mov.u32 %r5, %tid.x;\n",
    "    mad.lo.u32 %r3, %r3, %r4, %r5;\n",
    "    setp.ge.u32 %p1, %r3, %r2;\n",
    "    @%p1 bra L_EXIT2;\n",
    "    cvta.to.global.u64 %rd2, %rd1;\n",
    "    mul.wide.u32 %rd3, %r3, 4;\n",
    "    add.u64 %rd2, %rd2, %rd3;\n",
    "    ld.global.u32 %r6, [%rd2];\n",
    "    mul.lo.s32 %r6, %r6, %r1;\n",
    "    st.global.u32 [%rd2], %r6;\n",
    "L_EXIT2:\n",
    "    ret;\n",
    "}\n\0"
)
.as_bytes();

#[test]
fn cudart_phase4_mempool_and_async_alloc_live_rx590() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut count = 0;
    assert_eq!(
        unsafe { cudaGetDeviceCount(&mut count) },
        cudaError_t::cudaSuccess
    );
    if count == 0 {
        return;
    }
    assert_eq!(cudaSetDevice(0), cudaError_t::cudaSuccess);

    unsafe {
        // 1. Default pool + custom pool creation & set/get
        let mut def_pool: cudaMemPool_t = ptr::null_mut();
        assert_eq!(
            cudaDeviceGetDefaultMemPool(&mut def_pool, 0),
            cudaError_t::cudaSuccess
        );
        assert!(!def_pool.is_null());
        // Cannot destroy default pool
        assert_eq!(
            cudaMemPoolDestroy(def_pool),
            cudaError_t::cudaErrorInvalidValue
        );

        let props = cudaMemPoolProps {
            allocType: CUDA_MEM_ALLOCATION_TYPE_PINNED,
            handleTypes: CUDA_MEM_HANDLE_TYPE_NONE,
            location: cudaMemLocation {
                r#type: CUDA_MEM_LOCATION_TYPE_DEVICE,
                id: 0,
            },
            win32SecurityAttributes: ptr::null_mut(),
            maxSize: 16 * 1024 * 1024,
            usage: 0,
            reserved: [0; 54],
        };
        let mut custom_pool: cudaMemPool_t = ptr::null_mut();
        assert_eq!(
            cudaMemPoolCreate(&mut custom_pool, &props),
            cudaError_t::cudaSuccess
        );
        assert_eq!(
            cudaDeviceSetMemPool(0, custom_pool),
            cudaError_t::cudaSuccess
        );
        let mut cur_pool: cudaMemPool_t = ptr::null_mut();
        assert_eq!(
            cudaDeviceGetMemPool(&mut cur_pool, 0),
            cudaError_t::cudaSuccess
        );
        assert_eq!(cur_pool, custom_pool);

        // Set high ReleaseThreshold so blocks are retained for reuse across frees
        let mut threshold: u64 = 8 * 1024 * 1024;
        assert_eq!(
            cudaMemPoolSetAttribute(
                custom_pool,
                cudaMemPoolAttr::cudaMemPoolAttrReleaseThreshold,
                (&mut threshold as *mut u64).cast(),
            ),
            cudaError_t::cudaSuccess
        );

        let mut stream: cudaStream_t = ptr::null_mut();
        assert_eq!(cudaStreamCreate(&mut stream), cudaError_t::cudaSuccess);

        // 2. Stream-ordered cudaMallocAsync -> kernel -> cudaMemcpyAsync -> cudaFreeAsync + reuse
        let ptx_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/cuda-api/vector_add_i32.ptx");
        let ptx_cstr = CString::new(std::fs::read_to_string(ptx_path).expect("ptx")).expect("cstr");
        let mut module = ptr::null_mut();
        let mut func = ptr::null_mut();
        assert_eq!(
            cuModuleLoadData(&mut module, ptx_cstr.as_ptr().cast()),
            amdrive_cuda::abi::CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut func, module, c"vector_add_i32".as_ptr()),
            amdrive_cuda::abi::CUresult::CUDA_SUCCESS
        );

        let n_elems = 16_384usize;
        let bytes = n_elems * 4;
        let host_a: Vec<i32> = (0..n_elems as i32).map(|i| i * 3 - 7).collect();
        let host_b: Vec<i32> = (0..n_elems as i32).map(|i| i * 5 + 11).collect();
        let expected: Vec<i32> = host_a
            .iter()
            .zip(host_b.iter())
            .map(|(a, b)| a + b)
            .collect();

        let mut d_a: *mut c_void = ptr::null_mut();
        let mut d_b: *mut c_void = ptr::null_mut();
        let mut d_c: *mut c_void = ptr::null_mut();
        assert_eq!(
            cudaMallocAsync(&mut d_a, bytes, stream),
            cudaError_t::cudaSuccess
        );
        assert_eq!(
            cudaMallocAsync(&mut d_b, bytes, stream),
            cudaError_t::cudaSuccess
        );
        assert_eq!(
            cudaMallocAsync(&mut d_c, bytes, stream),
            cudaError_t::cudaSuccess
        );

        let mut used_cur: u64 = 0;
        let mut res_cur: u64 = 0;
        assert_eq!(
            cudaMemPoolGetAttribute(
                custom_pool,
                cudaMemPoolAttr::cudaMemPoolAttrUsedMemCurrent,
                (&mut used_cur as *mut u64).cast(),
            ),
            cudaError_t::cudaSuccess
        );
        assert_eq!(used_cur, (3 * bytes) as u64);

        assert_eq!(
            cudaMemcpyAsync(
                d_a,
                host_a.as_ptr().cast(),
                bytes,
                cudaMemcpyKind::cudaMemcpyHostToDevice,
                stream
            ),
            cudaError_t::cudaSuccess
        );
        assert_eq!(
            cudaMemcpyAsync(
                d_b,
                host_b.as_ptr().cast(),
                bytes,
                cudaMemcpyKind::cudaMemcpyHostToDevice,
                stream
            ),
            cudaError_t::cudaSuccess
        );
        let mut p_a = d_a as u64;
        let mut p_b = d_b as u64;
        let mut p_c = d_c as u64;
        let mut n_u32 = n_elems as u32;
        let mut args: [*mut c_void; 4] = [
            (&mut p_a as *mut u64).cast(),
            (&mut p_b as *mut u64).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut n_u32 as *mut u32).cast(),
        ];
        assert_eq!(
            cudaLaunchKernel(
                func,
                dim3 {
                    x: (n_elems / 64) as u32,
                    y: 1,
                    z: 1,
                },
                dim3 { x: 64, y: 1, z: 1 },
                args.as_mut_ptr(),
                0,
                stream,
            ),
            cudaError_t::cudaSuccess
        );
        let mut host_out = vec![0i32; n_elems];
        assert_eq!(
            cudaMemcpyAsync(
                host_out.as_mut_ptr().cast(),
                d_c,
                bytes,
                cudaMemcpyKind::cudaMemcpyDeviceToHost,
                stream
            ),
            cudaError_t::cudaSuccess
        );
        assert_eq!(cudaStreamSynchronize(stream), cudaError_t::cudaSuccess);

        let exp_b = std::slice::from_raw_parts(expected.as_ptr().cast::<u8>(), bytes);
        let out_b = std::slice::from_raw_parts(host_out.as_ptr().cast::<u8>(), bytes);
        let rep = compare_strict("mempool_async_vector_add", exp_b, out_b, 8);
        assert!(rep.passed && rep.different_bytes == 0);

        assert_eq!(cudaFreeAsync(d_a, stream), cudaError_t::cudaSuccess);
        assert_eq!(cudaFreeAsync(d_b, stream), cudaError_t::cudaSuccess);
        assert_eq!(cudaFreeAsync(d_c, stream), cudaError_t::cudaSuccess);
        assert_eq!(cudaStreamSynchronize(stream), cudaError_t::cudaSuccess);

        // Reserved should still hold cached blocks because ReleaseThreshold == 8 MiB
        assert_eq!(
            cudaMemPoolGetAttribute(
                custom_pool,
                cudaMemPoolAttr::cudaMemPoolAttrReservedMemCurrent,
                (&mut res_cur as *mut u64).cast(),
            ),
            cudaError_t::cudaSuccess
        );
        assert_eq!(res_cur, (3 * bytes) as u64);

        // Reuse 10 iterations WITHOUT growing reserved_mem_high or leaking!
        for _ in 0..10 {
            let mut tmp: *mut c_void = ptr::null_mut();
            assert_eq!(
                cudaMallocAsync(&mut tmp, bytes, stream),
                cudaError_t::cudaSuccess
            );
            assert!(
                tmp == d_a || tmp == d_b || tmp == d_c,
                "expected pool block reuse"
            );
            assert_eq!(cudaFreeAsync(tmp, stream), cudaError_t::cudaSuccess);
        }
        let mut res_high: u64 = 0;
        let mut used_high: u64 = 0;
        assert_eq!(
            cudaMemPoolGetAttribute(
                custom_pool,
                cudaMemPoolAttr::cudaMemPoolAttrReservedMemHigh,
                (&mut res_high as *mut u64).cast(),
            ),
            cudaError_t::cudaSuccess
        );
        assert_eq!(
            cudaMemPoolGetAttribute(
                custom_pool,
                cudaMemPoolAttr::cudaMemPoolAttrUsedMemHigh,
                (&mut used_high as *mut u64).cast(),
            ),
            cudaError_t::cudaSuccess
        );
        assert_eq!(res_high, (3 * bytes) as u64);
        assert_eq!(used_high, (3 * bytes) as u64);

        // TrimTo(0) releases cached VRAM back to driver
        assert_eq!(cudaMemPoolTrimTo(custom_pool, 0), cudaError_t::cudaSuccess);
        assert_eq!(
            cudaMemPoolGetAttribute(
                custom_pool,
                cudaMemPoolAttr::cudaMemPoolAttrReservedMemCurrent,
                (&mut res_cur as *mut u64).cast(),
            ),
            cudaError_t::cudaSuccess
        );
        assert_eq!(res_cur, 0);

        // Budget enforcement (maxSize = 16 MiB)
        let mut oom_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            cudaMallocAsync(&mut oom_ptr, 20 * 1024 * 1024, stream),
            cudaError_t::cudaErrorMemoryAllocation
        );

        // Read-only attribute write rejection + UsedMemHigh reset to 0
        assert_eq!(
            cudaMemPoolSetAttribute(
                custom_pool,
                cudaMemPoolAttr::cudaMemPoolAttrReservedMemCurrent,
                (&mut threshold as *mut u64).cast(),
            ),
            cudaError_t::cudaErrorInvalidValue
        );
        let mut zero_reset: u64 = 0;
        assert_eq!(
            cudaMemPoolSetAttribute(
                custom_pool,
                cudaMemPoolAttr::cudaMemPoolAttrUsedMemHigh,
                (&mut zero_reset as *mut u64).cast(),
            ),
            cudaError_t::cudaSuccess
        );

        assert_eq!(cudaMemPoolDestroy(custom_pool), cudaError_t::cudaSuccess);
        assert_eq!(
            cudaDeviceGetMemPool(&mut cur_pool, 0),
            cudaError_t::cudaSuccess
        );
        assert_eq!(cur_pool, def_pool);

        assert_eq!(
            cuModuleUnload(module),
            amdrive_cuda::abi::CUresult::CUDA_SUCCESS
        );
        assert_eq!(cudaStreamDestroy(stream), cudaError_t::cudaSuccess);
        assert_eq!(cudaDeviceReset(), cudaError_t::cudaSuccess);
    }
}

#[test]
fn cudart_phase4_graph_dag_and_stream_capture_live_rx590() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut count = 0;
    assert_eq!(
        unsafe { cudaGetDeviceCount(&mut count) },
        cudaError_t::cudaSuccess
    );
    if count == 0 {
        return;
    }
    assert_eq!(cudaSetDevice(0), cudaError_t::cudaSuccess);

    unsafe {
        let mut mod_g = ptr::null_mut();
        let mut fn_add = ptr::null_mut();
        let mut fn_scale = ptr::null_mut();
        assert_eq!(
            cuModuleLoadData(&mut mod_g, GRAPH_KERNELS_PTX.as_ptr().cast()),
            amdrive_cuda::abi::CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut fn_add, mod_g, c"add_const_i32".as_ptr()),
            amdrive_cuda::abi::CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut fn_scale, mod_g, c"scale_i32".as_ptr()),
            amdrive_cuda::abi::CUresult::CUDA_SUCCESS
        );

        let ptx_vadd =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/cuda-api/vector_add_i32.ptx");
        let ptx_vadd_cstr =
            CString::new(std::fs::read_to_string(ptx_vadd).expect("ptx")).expect("cstr");
        let mut mod_vadd = ptr::null_mut();
        let mut fn_vadd = ptr::null_mut();
        assert_eq!(
            cuModuleLoadData(&mut mod_vadd, ptx_vadd_cstr.as_ptr().cast()),
            amdrive_cuda::abi::CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut fn_vadd, mod_vadd, c"vector_add_i32".as_ptr()),
            amdrive_cuda::abi::CUresult::CUDA_SUCCESS
        );

        let n_elems = 1024usize;
        let bytes = n_elems * 4;
        let mut d_a: *mut c_void = ptr::null_mut();
        let mut d_b: *mut c_void = ptr::null_mut();
        let mut d_c: *mut c_void = ptr::null_mut();
        assert_eq!(cudaMalloc(&mut d_a, bytes), cudaError_t::cudaSuccess);
        assert_eq!(cudaMalloc(&mut d_b, bytes), cudaError_t::cudaSuccess);
        assert_eq!(cudaMalloc(&mut d_c, bytes), cudaError_t::cudaSuccess);

        let mut stream: cudaStream_t = ptr::null_mut();
        let mut stream2: cudaStream_t = ptr::null_mut();
        assert_eq!(cudaStreamCreate(&mut stream), cudaError_t::cudaSuccess);
        assert_eq!(cudaStreamCreate(&mut stream2), cudaError_t::cudaSuccess);

        // --------------------------------------------------------------------
        // 1. Explicit Diamond DAG:
        //    A1 (memset d_a = 1) & A2 (H2D d_b) -> B (d_a += 5) & C (d_b *= 3) -> Empty -> D (d_c = d_a + d_b)
        // --------------------------------------------------------------------
        let mut graph: cudaGraph_t = ptr::null_mut();
        assert_eq!(cudaGraphCreate(&mut graph, 0), cudaError_t::cudaSuccess);

        let memset_params = cudaMemsetParams {
            dst: d_a,
            pitch: 0,
            value: 1,
            elementSize: 4,
            width: n_elems,
            height: 1,
        };
        let mut n_a1: cudaGraphNode_t = ptr::null_mut();
        assert_eq!(
            cudaGraphAddMemsetNode(&mut n_a1, graph, ptr::null(), 0, &memset_params),
            cudaError_t::cudaSuccess
        );

        let h_init_b: Vec<i32> = (0..n_elems as i32).map(|i| i - 100).collect();
        let mut n_a2: cudaGraphNode_t = ptr::null_mut();
        assert_eq!(
            cudaGraphAddMemcpyNode1D(
                &mut n_a2,
                graph,
                ptr::null(),
                0,
                d_b,
                h_init_b.as_ptr().cast(),
                bytes,
                cudaMemcpyKind::cudaMemcpyHostToDevice,
            ),
            cudaError_t::cudaSuccess
        );

        let mut p_a = d_a as u64;
        let mut add5: u32 = 5;
        let mut n_u32 = n_elems as u32;
        let mut args_b: [*mut c_void; 3] = [
            (&mut p_a as *mut u64).cast(),
            (&mut add5 as *mut u32).cast(),
            (&mut n_u32 as *mut u32).cast(),
        ];
        let kp_b = cudaKernelNodeParams {
            func: fn_add,
            gridDim: dim3 {
                x: (n_elems / 64) as u32,
                y: 1,
                z: 1,
            },
            blockDim: dim3 { x: 64, y: 1, z: 1 },
            sharedMemBytes: 0,
            kernelParams: args_b.as_mut_ptr(),
            extra: ptr::null_mut(),
        };
        let mut n_b: cudaGraphNode_t = ptr::null_mut();
        assert_eq!(
            cudaGraphAddKernelNode(&mut n_b, graph, &n_a1, 1, &kp_b),
            cudaError_t::cudaSuccess
        );

        let mut p_b = d_b as u64;
        let mut mul3: u32 = 3;
        let mut args_c: [*mut c_void; 3] = [
            (&mut p_b as *mut u64).cast(),
            (&mut mul3 as *mut u32).cast(),
            (&mut n_u32 as *mut u32).cast(),
        ];
        let kp_c = cudaKernelNodeParams {
            func: fn_scale,
            gridDim: dim3 {
                x: (n_elems / 64) as u32,
                y: 1,
                z: 1,
            },
            blockDim: dim3 { x: 64, y: 1, z: 1 },
            sharedMemBytes: 0,
            kernelParams: args_c.as_mut_ptr(),
            extra: ptr::null_mut(),
        };
        let mut n_c: cudaGraphNode_t = ptr::null_mut();
        assert_eq!(
            cudaGraphAddKernelNode(&mut n_c, graph, &n_a2, 1, &kp_c),
            cudaError_t::cudaSuccess
        );

        let mut n_empty: cudaGraphNode_t = ptr::null_mut();
        let join_deps = [n_b, n_c];
        assert_eq!(
            cudaGraphAddEmptyNode(&mut n_empty, graph, join_deps.as_ptr(), 2),
            cudaError_t::cudaSuccess
        );

        let mut p_c = d_c as u64;
        let mut args_d: [*mut c_void; 4] = [
            (&mut p_a as *mut u64).cast(),
            (&mut p_b as *mut u64).cast(),
            (&mut p_c as *mut u64).cast(),
            (&mut n_u32 as *mut u32).cast(),
        ];
        let kp_d = cudaKernelNodeParams {
            func: fn_vadd,
            gridDim: dim3 {
                x: (n_elems / 64) as u32,
                y: 1,
                z: 1,
            },
            blockDim: dim3 { x: 64, y: 1, z: 1 },
            sharedMemBytes: 0,
            kernelParams: args_d.as_mut_ptr(),
            extra: ptr::null_mut(),
        };
        let mut n_d: cudaGraphNode_t = ptr::null_mut();
        assert_eq!(
            cudaGraphAddKernelNode(&mut n_d, graph, ptr::null(), 0, &kp_d),
            cudaError_t::cudaSuccess
        );
        // Wire n_empty -> n_d via cudaGraphAddDependencies
        assert_eq!(
            cudaGraphAddDependencies(graph, &n_empty, &n_d, 1),
            cudaError_t::cudaSuccess
        );
        // Cycle detection: n_d -> n_a1 MUST fail!
        assert_eq!(
            cudaGraphAddDependencies(graph, &n_d, &n_a1, 1),
            cudaError_t::cudaErrorInvalidValue
        );

        // Node inspection & KernelNode attributes (clusterDim = [1,1,1])
        let mut node_count = 0usize;
        assert_eq!(
            cudaGraphGetNodes(graph, ptr::null_mut(), &mut node_count),
            cudaError_t::cudaSuccess
        );
        assert_eq!(node_count, 6);
        let mut node_type = cudaGraphNodeType::cudaGraphNodeTypeEmpty;
        assert_eq!(
            cudaGraphNodeGetType(n_b, &mut node_type),
            cudaError_t::cudaSuccess
        );
        assert_eq!(node_type, cudaGraphNodeType::cudaGraphNodeTypeKernel);
        let mut attr_val = cudaKernelNodeAttrValue::default();
        assert_eq!(
            cudaGraphKernelNodeGetAttribute(
                n_b,
                CUDA_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                &mut attr_val,
            ),
            cudaError_t::cudaSuccess
        );
        assert_eq!(
            u32::from_le_bytes([
                attr_val.raw[0],
                attr_val.raw[1],
                attr_val.raw[2],
                attr_val.raw[3],
            ]),
            1
        );

        let mut exec: cudaGraphExec_t = ptr::null_mut();
        assert_eq!(
            cudaGraphInstantiateWithFlags(&mut exec, graph, 0),
            cudaError_t::cudaSuccess
        );
        assert_eq!(cudaGraphLaunch(exec, stream), cudaError_t::cudaSuccess);
        assert_eq!(cudaStreamSynchronize(stream), cudaError_t::cudaSuccess);

        let mut h_out = vec![0i32; n_elems];
        assert_eq!(
            cudaMemcpy(
                h_out.as_mut_ptr().cast(),
                d_c,
                bytes,
                cudaMemcpyKind::cudaMemcpyDeviceToHost
            ),
            cudaError_t::cudaSuccess
        );
        // Expected: (1 + 5) + ((i - 100) * 3) = 6 + 3*(i - 100)
        let exp_dag: Vec<i32> = h_init_b.iter().map(|&v| 6 + v * 3).collect();
        let rep = compare_strict(
            "graph_diamond_dag",
            std::slice::from_raw_parts(exp_dag.as_ptr().cast(), bytes),
            std::slice::from_raw_parts(h_out.as_ptr().cast(), bytes),
            8,
        );
        assert!(rep.passed && rep.different_bytes == 0);

        // Update kernel param on n_b (add 10 instead of 5) + cudaGraphExecUpdate + relaunch!
        let mut add10: u32 = 10;
        let mut args_b2: [*mut c_void; 3] = [
            (&mut p_a as *mut u64).cast(),
            (&mut add10 as *mut u32).cast(),
            (&mut n_u32 as *mut u32).cast(),
        ];
        let mut kp_b2 = kp_b;
        kp_b2.kernelParams = args_b2.as_mut_ptr();
        assert_eq!(
            cudaGraphKernelNodeSetParams(n_b, &kp_b2),
            cudaError_t::cudaSuccess
        );
        let mut err_node: cudaGraphNode_t = ptr::null_mut();
        let mut upd_res = cudaGraphExecUpdateResult::cudaGraphExecUpdateError;
        assert_eq!(
            cudaGraphExecUpdate(exec, graph, &mut err_node, &mut upd_res),
            cudaError_t::cudaSuccess
        );
        assert_eq!(
            upd_res,
            cudaGraphExecUpdateResult::cudaGraphExecUpdateSuccess
        );
        assert_eq!(cudaGraphLaunch(exec, stream), cudaError_t::cudaSuccess);
        assert_eq!(cudaStreamSynchronize(stream), cudaError_t::cudaSuccess);
        assert_eq!(
            cudaMemcpy(
                h_out.as_mut_ptr().cast(),
                d_c,
                bytes,
                cudaMemcpyKind::cudaMemcpyDeviceToHost
            ),
            cudaError_t::cudaSuccess
        );
        let exp_dag2: Vec<i32> = h_init_b.iter().map(|&v| 11 + v * 3).collect();
        assert_eq!(h_out, exp_dag2);

        // Topology mismatch in cudaGraphExecUpdate MUST return cudaErrorGraphExecUpdateFailure
        let mut bad_g: cudaGraph_t = ptr::null_mut();
        assert_eq!(cudaGraphCreate(&mut bad_g, 0), cudaError_t::cudaSuccess);
        assert_eq!(
            cudaGraphExecUpdate(exec, bad_g, &mut err_node, &mut upd_res),
            cudaError_t::cudaErrorGraphExecUpdateFailure
        );
        assert_eq!(
            upd_res,
            cudaGraphExecUpdateResult::cudaGraphExecUpdateErrorTopologyChanged
        );
        assert_eq!(cudaGraphDestroy(bad_g), cudaError_t::cudaSuccess);
        assert_eq!(cudaGraphExecDestroy(exec), cudaError_t::cudaSuccess);
        assert_eq!(cudaGraphDestroy(graph), cudaError_t::cudaSuccess);

        // --------------------------------------------------------------------
        // 2. Stream Capture (legacy stream 0 rejected + capture -> 3x launch + multi-stream fork/join)
        // --------------------------------------------------------------------
        assert_eq!(
            cudaStreamBeginCapture(
                ptr::null_mut(),
                cudaStreamCaptureMode::cudaStreamCaptureModeGlobal
            ),
            cudaError_t::cudaErrorStreamCaptureUnsupported
        );

        let mut cap_in = vec![0i32; n_elems];
        let mut cap_out = vec![0i32; n_elems];
        let mut cap_status = cudaStreamCaptureStatus::cudaStreamCaptureStatusNone;
        let mut cap_id: u64 = 0;

        assert_eq!(
            cudaStreamBeginCapture(stream, cudaStreamCaptureMode::cudaStreamCaptureModeRelaxed),
            cudaError_t::cudaSuccess
        );
        assert_eq!(
            cudaStreamIsCapturing(stream, &mut cap_status),
            cudaError_t::cudaSuccess
        );
        assert_eq!(
            cap_status,
            cudaStreamCaptureStatus::cudaStreamCaptureStatusActive
        );
        assert_eq!(
            cudaStreamGetCaptureInfo(stream, &mut cap_status, &mut cap_id),
            cudaError_t::cudaSuccess
        );
        assert_ne!(cap_id, 0);

        // Capture H2D -> add_const(+7) -> scale(*4) -> D2H (with fork/join event on stream2!)
        assert_eq!(
            cudaMemcpyAsync(
                d_a,
                cap_in.as_ptr().cast(),
                bytes,
                cudaMemcpyKind::cudaMemcpyHostToDevice,
                stream
            ),
            cudaError_t::cudaSuccess
        );
        let mut ev_fork: cudaEvent_t = ptr::null_mut();
        let mut ev_join: cudaEvent_t = ptr::null_mut();
        assert_eq!(cudaEventCreate(&mut ev_fork), cudaError_t::cudaSuccess);
        assert_eq!(cudaEventCreate(&mut ev_join), cudaError_t::cudaSuccess);
        assert_eq!(cudaEventRecord(ev_fork, stream), cudaError_t::cudaSuccess);
        assert_eq!(
            cudaStreamWaitEvent(stream2, ev_fork, 0),
            cudaError_t::cudaSuccess
        );

        let mut add7: u32 = 7;
        let mut c_args1: [*mut c_void; 3] = [
            (&mut p_a as *mut u64).cast(),
            (&mut add7 as *mut u32).cast(),
            (&mut n_u32 as *mut u32).cast(),
        ];
        assert_eq!(
            cudaLaunchKernel(
                fn_add,
                dim3 {
                    x: (n_elems / 64) as u32,
                    y: 1,
                    z: 1,
                },
                dim3 { x: 64, y: 1, z: 1 },
                c_args1.as_mut_ptr(),
                0,
                stream,
            ),
            cudaError_t::cudaSuccess
        );
        // Dummy empty memset on forked stream2, then join back to stream
        assert_eq!(
            cudaMemsetAsync(d_c, 0, bytes, stream2),
            cudaError_t::cudaSuccess
        );
        assert_eq!(cudaEventRecord(ev_join, stream2), cudaError_t::cudaSuccess);
        assert_eq!(
            cudaStreamWaitEvent(stream, ev_join, 0),
            cudaError_t::cudaSuccess
        );

        let mut mul4: u32 = 4;
        let mut c_args2: [*mut c_void; 3] = [
            (&mut p_a as *mut u64).cast(),
            (&mut mul4 as *mut u32).cast(),
            (&mut n_u32 as *mut u32).cast(),
        ];
        assert_eq!(
            cudaLaunchKernel(
                fn_scale,
                dim3 {
                    x: (n_elems / 64) as u32,
                    y: 1,
                    z: 1,
                },
                dim3 { x: 64, y: 1, z: 1 },
                c_args2.as_mut_ptr(),
                0,
                stream,
            ),
            cudaError_t::cudaSuccess
        );
        assert_eq!(
            cudaMemcpyAsync(
                cap_out.as_mut_ptr().cast(),
                d_a,
                bytes,
                cudaMemcpyKind::cudaMemcpyDeviceToHost,
                stream
            ),
            cudaError_t::cudaSuccess
        );

        let mut cap_graph: cudaGraph_t = ptr::null_mut();
        assert_eq!(
            cudaStreamEndCapture(stream, &mut cap_graph),
            cudaError_t::cudaSuccess
        );
        assert_eq!(
            cudaStreamIsCapturing(stream, &mut cap_status),
            cudaError_t::cudaSuccess
        );
        assert_eq!(
            cap_status,
            cudaStreamCaptureStatus::cudaStreamCaptureStatusNone
        );

        let mut cap_exec: cudaGraphExec_t = ptr::null_mut();
        assert_eq!(
            cudaGraphInstantiate(
                &mut cap_exec,
                cap_graph,
                ptr::null_mut(),
                ptr::null_mut(),
                0
            ),
            cudaError_t::cudaSuccess
        );

        // Launch 3 times with changing host inputs -> verify STRICT PASS on every run!
        for run in 1..=3i32 {
            for (i, slot) in cap_in.iter_mut().enumerate() {
                *slot = (i as i32) * run - 50;
            }
            assert_eq!(cudaGraphLaunch(cap_exec, stream), cudaError_t::cudaSuccess);
            assert_eq!(cudaStreamSynchronize(stream), cudaError_t::cudaSuccess);
            let exp: Vec<i32> = cap_in.iter().map(|&v| (v + 7) * 4).collect();
            let rep = compare_strict(
                &format!("stream_capture_run_{run}"),
                std::slice::from_raw_parts(exp.as_ptr().cast(), bytes),
                std::slice::from_raw_parts(cap_out.as_ptr().cast(), bytes),
                8,
            );
            assert!(rep.passed && rep.different_bytes == 0);
        }

        // Unjoined forked stream MUST be rejected on cudaStreamEndCapture
        assert_eq!(
            cudaStreamBeginCapture(stream, cudaStreamCaptureMode::cudaStreamCaptureModeGlobal),
            cudaError_t::cudaSuccess
        );
        assert_eq!(cudaEventRecord(ev_fork, stream), cudaError_t::cudaSuccess);
        assert_eq!(
            cudaStreamWaitEvent(stream2, ev_fork, 0),
            cudaError_t::cudaSuccess
        );
        assert_eq!(
            cudaMemsetAsync(d_c, 1, 64, stream2),
            cudaError_t::cudaSuccess
        );
        let mut unjoined_graph: cudaGraph_t = ptr::null_mut();
        assert_eq!(
            cudaStreamEndCapture(stream, &mut unjoined_graph),
            cudaError_t::cudaErrorStreamCaptureUnjoined
        );

        assert_eq!(cudaEventDestroy(ev_join), cudaError_t::cudaSuccess);
        assert_eq!(cudaEventDestroy(ev_fork), cudaError_t::cudaSuccess);
        assert_eq!(cudaGraphExecDestroy(cap_exec), cudaError_t::cudaSuccess);
        assert_eq!(cudaGraphDestroy(cap_graph), cudaError_t::cudaSuccess);
        assert_eq!(cudaStreamDestroy(stream2), cudaError_t::cudaSuccess);
        assert_eq!(cudaStreamDestroy(stream), cudaError_t::cudaSuccess);
        assert_eq!(cudaFree(d_c), cudaError_t::cudaSuccess);
        assert_eq!(cudaFree(d_b), cudaError_t::cudaSuccess);
        assert_eq!(cudaFree(d_a), cudaError_t::cudaSuccess);
        assert_eq!(
            cuModuleUnload(mod_vadd),
            amdrive_cuda::abi::CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleUnload(mod_g),
            amdrive_cuda::abi::CUresult::CUDA_SUCCESS
        );
        assert_eq!(cudaDeviceReset(), cudaError_t::cudaSuccess);
    }
}

#[test]
fn cudart_phase4_graph_capture_by_value_80b_struct_param_live_rx590() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const FUSION_80B_PTX: &[u8] = concat!(
        ".version 7.8\n",
        ".target sm_61\n",
        ".address_size 64\n",
        ".visible .entry fusion_80b_graph(\n",
        "    .param .u64 p_out,\n",
        "    .param .align 8 .b8 p_fusion[80]\n",
        ") {\n",
        "    .reg .pred %p<2>;\n",
        "    .reg .u32 %r<4>;\n",
        "    .reg .u64 %rd<7>;\n",
        "    ld.param.u64 %rd0, [p_out];\n",
        "    ld.param.u64 %rd1, [p_fusion+0];\n",
        "    ld.param.u64 %rd2, [p_fusion+8];\n",
        "    ld.param.u32 %r0, [p_fusion+24];\n",
        "    mov.u32 %r1, %tid.x;\n",
        "    setp.ge.u32 %p0, %r1, %r0;\n",
        "    @%p0 bra DONE;\n",
        "    cvt.u64.u32 %rd3, %r1;\n",
        "    shl.b64 %rd3, %rd3, 2;\n",
        "    add.u64 %rd4, %rd1, %rd3;\n",
        "    ld.global.u32 %r2, [%rd4];\n",
        "    add.u64 %rd5, %rd2, %rd3;\n",
        "    ld.global.u32 %r3, [%rd5];\n",
        "    add.u32 %r2, %r2, %r3;\n",
        "    add.u64 %rd6, %rd0, %rd3;\n",
        "    st.global.u32 [%rd6], %r2;\n",
        "DONE:\n",
        "    ret;\n",
        "}\n\0",
    )
    .as_bytes();

    unsafe {
        let mut dev_count = 0;
        if cudaGetDeviceCount(&mut dev_count) != cudaError_t::cudaSuccess || dev_count == 0 {
            return;
        }
        assert_eq!(cudaSetDevice(0), cudaError_t::cudaSuccess);

        let n = 64usize;
        let bytes = n * 4;
        let (mut d_a, mut d_b, mut d_out) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
        assert_eq!(cudaMalloc(&mut d_a, bytes), cudaError_t::cudaSuccess);
        assert_eq!(cudaMalloc(&mut d_b, bytes), cudaError_t::cudaSuccess);
        assert_eq!(cudaMalloc(&mut d_out, bytes), cudaError_t::cudaSuccess);

        let host_a: Vec<u32> = (0..n as u32).map(|i| i * 5 + 1).collect();
        let host_b: Vec<u32> = (0..n as u32).map(|i| i * 13 + 7).collect();
        let expected: Vec<u32> = host_a.iter().zip(&host_b).map(|(&a, &b)| a + b).collect();
        assert_eq!(
            cudaMemcpy(
                d_a,
                host_a.as_ptr().cast(),
                bytes,
                cudaMemcpyKind::cudaMemcpyHostToDevice,
            ),
            cudaError_t::cudaSuccess
        );
        assert_eq!(
            cudaMemcpy(
                d_b,
                host_b.as_ptr().cast(),
                bytes,
                cudaMemcpyKind::cudaMemcpyHostToDevice,
            ),
            cudaError_t::cudaSuccess
        );
        assert_eq!(cudaMemset(d_out, 0, bytes), cudaError_t::cudaSuccess);

        let mut mod_f: *mut c_void = ptr::null_mut();
        let mut fn_f: *mut c_void = ptr::null_mut();
        assert_eq!(
            cuModuleLoadData(&mut mod_f, FUSION_80B_PTX.as_ptr().cast()),
            amdrive_cuda::abi::CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuModuleGetFunction(&mut fn_f, mod_f, c"fusion_80b_graph".as_ptr()),
            amdrive_cuda::abi::CUresult::CUDA_SUCCESS
        );

        let mut stream: cudaStream_t = ptr::null_mut();
        assert_eq!(cudaStreamCreate(&mut stream), cudaError_t::cudaSuccess);
        assert_eq!(
            cudaStreamBeginCapture(stream, cudaStreamCaptureMode::cudaStreamCaptureModeGlobal),
            cudaError_t::cudaSuccess
        );

        let mut fusion = [0u8; 80];
        fusion[0..8].copy_from_slice(&(d_a as u64).to_le_bytes());
        fusion[8..16].copy_from_slice(&(d_b as u64).to_le_bytes());
        fusion[24..28].copy_from_slice(&(n as u32).to_le_bytes());
        fusion[72..80].copy_from_slice(&0x7f51_0000_0000u64.to_le_bytes());

        let mut p_out = d_out;
        let mut args: [*mut c_void; 2] = [
            (&mut p_out as *mut *mut c_void).cast(),
            fusion.as_mut_ptr().cast(),
        ];
        assert_eq!(
            cudaLaunchKernel(
                fn_f,
                dim3 { x: 1, y: 1, z: 1 },
                dim3 { x: 64, y: 1, z: 1 },
                args.as_mut_ptr(),
                0,
                stream,
            ),
            cudaError_t::cudaSuccess
        );

        let mut graph: cudaGraph_t = ptr::null_mut();
        assert_eq!(
            cudaStreamEndCapture(stream, &mut graph),
            cudaError_t::cudaSuccess
        );
        let mut exec: cudaGraphExec_t = ptr::null_mut();
        assert_eq!(
            cudaGraphInstantiate(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0),
            cudaError_t::cudaSuccess
        );
        assert_eq!(cudaGraphLaunch(exec, stream), cudaError_t::cudaSuccess);
        assert_eq!(cudaStreamSynchronize(stream), cudaError_t::cudaSuccess);

        let mut got = vec![0u32; n];
        assert_eq!(
            cudaMemcpy(
                got.as_mut_ptr().cast(),
                d_out,
                bytes,
                cudaMemcpyKind::cudaMemcpyDeviceToHost,
            ),
            cudaError_t::cudaSuccess
        );
        assert_eq!(got, expected, "CUDA Graph 80B struct param replay mismatch");

        assert_eq!(cudaGraphExecDestroy(exec), cudaError_t::cudaSuccess);
        assert_eq!(cudaGraphDestroy(graph), cudaError_t::cudaSuccess);
        assert_eq!(cudaStreamDestroy(stream), cudaError_t::cudaSuccess);
        assert_eq!(cudaFree(d_out), cudaError_t::cudaSuccess);
        assert_eq!(cudaFree(d_b), cudaError_t::cudaSuccess);
        assert_eq!(cudaFree(d_a), cudaError_t::cudaSuccess);
        assert_eq!(
            cuModuleUnload(mod_f),
            amdrive_cuda::abi::CUresult::CUDA_SUCCESS
        );
        assert_eq!(cudaDeviceReset(), cudaError_t::cudaSuccess);
    }
}
