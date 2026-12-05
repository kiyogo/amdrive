use super::*;
use amdrive_validation::{NumericalConfig, compare_f32_numerical};

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let half_exp = exp - 112;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - half_exp);
        let round_bit = (m >> 12) & 1;
        return sign | (((m >> 13) + round_bit) as u16);
    }
    let round_bit = (mant >> 12) & 1;
    let rounded = (((half_exp as u32) << 10) | (mant >> 13)) + round_bit;
    sign | (rounded as u16)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let exp_f32 = ((e + 127) as u32) << 23;
            f32::from_bits(sign | exp_f32 | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

fn lcg_vals(seed: u32, count: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        let v = (((s >> 16) & 0xFF) as i32) - 128;
        out.push((v as f32) / scale);
    }
    out
}

fn assert_oracle(label: &str, gpu: &[f32], oracle: &[f64], max_abs: f64, max_rel: f64) {
    let ref_f32: Vec<f32> = oracle.iter().map(|&v| v as f32).collect();
    let report = compare_f32_numerical(
        label,
        &ref_f32,
        gpu,
        NumericalConfig {
            max_abs_error: max_abs,
            max_rel_error: max_rel,
            max_ulp_diff: 1_000_000,
            require_signed_zero_match: false,
        },
    );
    assert!(
        report.numerical_passed,
        "{label} oracle mismatch: max_abs={} (limit {max_abs}), max_rel={} (limit {max_rel}), exceeding={}",
        report.max_abs_error, report.max_rel_error, report.exceeding_elements
    );
    eprintln!(
        "[NUMERICAL PASS] {label} | n={} | max_abs={:.2e} | max_rel={:.2e} | exceeding={}",
        gpu.len(),
        report.max_abs_error,
        report.max_rel_error,
        report.exceeding_elements
    );
}

#[test]
fn cudnn_version_error_and_descriptors() {
    assert_eq!(cudnnGetVersion(), CUDNN_VERSION);
    assert_eq!(cudnnGetCudartVersion(), 12000);
    // SAFETY: `cudnnGetErrorString` returns static NUL-terminated strings.
    let s = unsafe { CStr::from_ptr(cudnnGetErrorString(cudnnStatus_t::CUDNN_STATUS_SUCCESS)) };
    assert_eq!(s.to_str(), Ok("CUDNN_STATUS_SUCCESS"));
    let ns = unsafe {
        CStr::from_ptr(cudnnGetErrorString(
            cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED,
        ))
    };
    assert_eq!(ns.to_str(), Ok("CUDNN_STATUS_NOT_SUPPORTED"));

    let mut td: cudnnTensorDescriptor_t = ptr::null_mut();
    // SAFETY: Stack pointers and valid descriptor API calls.
    unsafe {
        assert_eq!(
            cudnnCreateTensorDescriptor(&mut td),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnSetTensor4dDescriptor(
                td,
                cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                cudnnDataType_t::CUDNN_DATA_FLOAT,
                2,
                3,
                4,
                5
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        let mut dt = cudnnDataType_t::CUDNN_DATA_HALF;
        let (mut n, mut c, mut h, mut w) = (0, 0, 0, 0);
        let (mut ns, mut cs, mut hs, mut ws) = (0, 0, 0, 0);
        assert_eq!(
            cudnnGetTensor4dDescriptor(
                td, &mut dt, &mut n, &mut c, &mut h, &mut w, &mut ns, &mut cs, &mut hs, &mut ws
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(dt, cudnnDataType_t::CUDNN_DATA_FLOAT);
        assert_eq!((n, c, h, w), (2, 3, 4, 5));
        assert_eq!((ns, cs, hs, ws), (60, 20, 5, 1));

        // NHWC descriptor check
        assert_eq!(
            cudnnSetTensor4dDescriptor(
                td,
                cudnnTensorFormat_t::CUDNN_TENSOR_NHWC,
                cudnnDataType_t::CUDNN_DATA_HALF,
                2,
                3,
                4,
                5
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnGetTensor4dDescriptor(
                td, &mut dt, &mut n, &mut c, &mut h, &mut w, &mut ns, &mut cs, &mut hs, &mut ws
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(dt, cudnnDataType_t::CUDNN_DATA_HALF);
        assert_eq!((ns, cs, hs, ws), (60, 1, 15, 3));

        // Nd descriptor check
        let dims = [2, 3, 4, 5];
        let strides = [60, 20, 5, 1];
        assert_eq!(
            cudnnSetTensorNdDescriptor(
                td,
                cudnnDataType_t::CUDNN_DATA_FLOAT,
                4,
                dims.as_ptr(),
                strides.as_ptr()
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnDestroyTensorDescriptor(td),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
    }
}

#[test]
fn cudnn_live_rx590_all_operators_vs_f64_oracle() {
    if ensure_cuda_context().is_err() {
        eprintln!("SKIPPED live RX 590 test: no CUDA/Vulkan GPU available");
        return;
    }

    // SAFETY: Exercises complete C-ABI cuDNN surface against live RX 590 GME and CPU f64 oracle.
    unsafe {
        let mut handle: cudnnHandle_t = ptr::null_mut();
        assert_eq!(
            cudnnCreate(&mut handle),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        let mut stream: cudaStream_t = ptr::null_mut();
        assert_eq!(
            cudnnGetStream(handle, &mut stream),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnSetStream(handle, stream),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );

        // 1. Activation Forward (RELU, CLIPPED_RELU, SIGMOID, TANH, ELU, IDENTITY) + alpha/beta
        let act_n = 128usize;
        let x_act = lcg_vals(101, act_n, 48.0);
        let y_init = lcg_vals(202, act_n, 64.0);
        let mut d_x: CUdeviceptr = 0;
        let mut d_y: CUdeviceptr = 0;
        assert_eq!(cu_mem_alloc(&mut d_x, act_n * 4), CUDA_SUCCESS);
        assert_eq!(cu_mem_alloc(&mut d_y, act_n * 4), CUDA_SUCCESS);
        assert_eq!(
            cu_memcpy_htod(d_x, x_act.as_ptr().cast(), act_n * 4),
            CUDA_SUCCESS
        );

        let mut td_act: cudnnTensorDescriptor_t = ptr::null_mut();
        let mut ad: cudnnActivationDescriptor_t = ptr::null_mut();
        assert_eq!(
            cudnnCreateTensorDescriptor(&mut td_act),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnSetTensor4dDescriptor(
                td_act,
                cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                cudnnDataType_t::CUDNN_DATA_FLOAT,
                2,
                4,
                4,
                4
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnCreateActivationDescriptor(&mut ad),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );

        let modes = [
            (cudnnActivationMode_t::CUDNN_ACTIVATION_RELU, 0.0f64, "RELU"),
            (
                cudnnActivationMode_t::CUDNN_ACTIVATION_CLIPPED_RELU,
                1.25,
                "CLIPPED_RELU",
            ),
            (
                cudnnActivationMode_t::CUDNN_ACTIVATION_SIGMOID,
                0.0,
                "SIGMOID",
            ),
            (cudnnActivationMode_t::CUDNN_ACTIVATION_TANH, 0.0, "TANH"),
            (cudnnActivationMode_t::CUDNN_ACTIVATION_ELU, 1.0, "ELU"),
            (
                cudnnActivationMode_t::CUDNN_ACTIVATION_IDENTITY,
                0.0,
                "IDENTITY",
            ),
        ];
        let alpha_act = 1.5f32;
        let beta_act = 0.25f32;
        for (mode, coef, name) in modes {
            assert_eq!(
                cudnnSetActivationDescriptor(
                    ad,
                    mode,
                    cudnnNanPropagation_t::CUDNN_PROPAGATE_NAN,
                    coef
                ),
                cudnnStatus_t::CUDNN_STATUS_SUCCESS
            );
            assert_eq!(
                cu_memcpy_htod(d_y, y_init.as_ptr().cast(), act_n * 4),
                CUDA_SUCCESS
            );
            assert_eq!(
                cudnnActivationForward(
                    handle,
                    ad,
                    (&alpha_act as *const f32).cast(),
                    td_act,
                    d_x as *const c_void,
                    (&beta_act as *const f32).cast(),
                    td_act,
                    d_y as *mut c_void
                ),
                cudnnStatus_t::CUDNN_STATUS_SUCCESS
            );
            assert_eq!(cu_ctx_synchronize(), CUDA_SUCCESS);
            let mut gpu_y = vec![0.0f32; act_n];
            assert_eq!(
                cu_memcpy_dtoh(gpu_y.as_mut_ptr().cast(), d_y, act_n * 4),
                CUDA_SUCCESS
            );
            let oracle: Vec<f64> = x_act
                .iter()
                .zip(y_init.iter())
                .map(|(&xv, &yv)| {
                    let xf = f64::from(xv);
                    let act_v = match mode {
                        cudnnActivationMode_t::CUDNN_ACTIVATION_RELU => xf.max(0.0),
                        cudnnActivationMode_t::CUDNN_ACTIVATION_CLIPPED_RELU => {
                            xf.max(0.0).min(coef)
                        }
                        cudnnActivationMode_t::CUDNN_ACTIVATION_SIGMOID => {
                            1.0 / (1.0 + (-xf).exp())
                        }
                        cudnnActivationMode_t::CUDNN_ACTIVATION_TANH => xf.tanh(),
                        cudnnActivationMode_t::CUDNN_ACTIVATION_ELU => {
                            if xf >= 0.0 {
                                xf
                            } else {
                                coef * (xf.exp() - 1.0)
                            }
                        }
                        _ => xf,
                    };
                    f64::from(alpha_act) * act_v + f64::from(beta_act) * f64::from(yv)
                })
                .collect();
            assert_oracle(&format!("Activation {name}"), &gpu_y, &oracle, 1e-4, 1e-3);
        }
        assert_eq!(
            cudnnDestroyActivationDescriptor(ad),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnDestroyTensorDescriptor(td_act),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        let _ = cu_mem_free(d_x);
        let _ = cu_mem_free(d_y);

        // 2. Conv2d Forward (NCHW, padding, stride, dilation, alpha/beta) + unsupported groups>1
        let (n_b, c_in, h_in, w_in) = (2usize, 3usize, 7usize, 6usize);
        let (k_out, r_flt, s_flt) = (4usize, 3usize, 3usize);
        let (pad_h, pad_w, sh, sw, dh, dw) = (1usize, 1usize, 2usize, 1usize, 1usize, 2usize);
        let mut td_x: cudnnTensorDescriptor_t = ptr::null_mut();
        let mut td_y: cudnnTensorDescriptor_t = ptr::null_mut();
        let mut fd: cudnnFilterDescriptor_t = ptr::null_mut();
        let mut cd: cudnnConvolutionDescriptor_t = ptr::null_mut();
        assert_eq!(
            cudnnCreateTensorDescriptor(&mut td_x),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnCreateTensorDescriptor(&mut td_y),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnCreateFilterDescriptor(&mut fd),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnCreateConvolutionDescriptor(&mut cd),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnSetTensor4dDescriptor(
                td_x,
                cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                cudnnDataType_t::CUDNN_DATA_FLOAT,
                n_b as c_int,
                c_in as c_int,
                h_in as c_int,
                w_in as c_int
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnSetFilter4dDescriptor(
                fd,
                cudnnDataType_t::CUDNN_DATA_FLOAT,
                cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                k_out as c_int,
                c_in as c_int,
                r_flt as c_int,
                s_flt as c_int
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnSetConvolution2dDescriptor(
                cd,
                pad_h as c_int,
                pad_w as c_int,
                sh as c_int,
                sw as c_int,
                dh as c_int,
                dw as c_int,
                cudnnConvolutionMode_t::CUDNN_CROSS_CORRELATION,
                cudnnDataType_t::CUDNN_DATA_FLOAT
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        let (mut on, mut oc, mut oh, mut ow) = (0, 0, 0, 0);
        assert_eq!(
            cudnnGetConvolution2dForwardOutputDim(cd, td_x, fd, &mut on, &mut oc, &mut oh, &mut ow),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        let (h_out, w_out) = (oh as usize, ow as usize);
        assert_eq!((on as usize, oc as usize), (n_b, k_out));
        assert_eq!(
            cudnnSetTensor4dDescriptor(
                td_y,
                cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                cudnnDataType_t::CUDNN_DATA_FLOAT,
                on,
                oc,
                oh,
                ow
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        let mut perf = cudnnConvolutionFwdAlgoPerf_t {
            algo: cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM,
            status: cudnnStatus_t::CUDNN_STATUS_NOT_INITIALIZED,
            time: 0.0,
            memory: 0,
            determinism: cudnnDeterminism_t::CUDNN_NON_DETERMINISTIC,
            mathType: cudnnMathType_t::CUDNN_DEFAULT_MATH,
            reserved: [0; 3],
        };
        let mut ret_cnt = 0;
        assert_eq!(
            cudnnGetConvolutionForwardAlgorithm_v7(
                handle,
                td_x,
                fd,
                cd,
                td_y,
                1,
                &mut ret_cnt,
                &mut perf
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(ret_cnt, 1);
        let mut ws_bytes = 0usize;
        assert_eq!(
            cudnnGetConvolutionForwardWorkspaceSize(
                handle,
                td_x,
                fd,
                cd,
                td_y,
                perf.algo,
                &mut ws_bytes
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(ws_bytes, perf.memory);

        let x_conv = lcg_vals(303, n_b * c_in * h_in * w_in, 64.0);
        let w_conv = lcg_vals(404, k_out * c_in * r_flt * s_flt, 64.0);
        let y_conv_init = lcg_vals(505, n_b * k_out * h_out * w_out, 64.0);
        let mut d_xc: CUdeviceptr = 0;
        let mut d_wc: CUdeviceptr = 0;
        let mut d_yc: CUdeviceptr = 0;
        let mut d_ws: CUdeviceptr = 0;
        assert_eq!(cu_mem_alloc(&mut d_xc, x_conv.len() * 4), CUDA_SUCCESS);
        assert_eq!(cu_mem_alloc(&mut d_wc, w_conv.len() * 4), CUDA_SUCCESS);
        assert_eq!(cu_mem_alloc(&mut d_yc, y_conv_init.len() * 4), CUDA_SUCCESS);
        assert_eq!(cu_mem_alloc(&mut d_ws, ws_bytes), CUDA_SUCCESS);
        assert_eq!(
            cu_memcpy_htod(d_xc, x_conv.as_ptr().cast(), x_conv.len() * 4),
            CUDA_SUCCESS
        );
        assert_eq!(
            cu_memcpy_htod(d_wc, w_conv.as_ptr().cast(), w_conv.len() * 4),
            CUDA_SUCCESS
        );
        assert_eq!(
            cu_memcpy_htod(d_yc, y_conv_init.as_ptr().cast(), y_conv_init.len() * 4),
            CUDA_SUCCESS
        );
        let alpha_c = 1.25f32;
        let beta_c = 0.5f32;
        assert_eq!(
            cudnnConvolutionForward(
                handle,
                (&alpha_c as *const f32).cast(),
                td_x,
                d_xc as *const c_void,
                fd,
                d_wc as *const c_void,
                cd,
                perf.algo,
                d_ws as *mut c_void,
                ws_bytes,
                (&beta_c as *const f32).cast(),
                td_y,
                d_yc as *mut c_void
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(cu_ctx_synchronize(), CUDA_SUCCESS);
        let mut gpu_yc = vec![0.0f32; y_conv_init.len()];
        assert_eq!(
            cu_memcpy_dtoh(gpu_yc.as_mut_ptr().cast(), d_yc, y_conv_init.len() * 4),
            CUDA_SUCCESS
        );
        let mut oracle_yc = vec![0.0f64; y_conv_init.len()];
        for b in 0..n_b {
            for k in 0..k_out {
                for oy in 0..h_out {
                    for ox in 0..w_out {
                        let mut acc = 0.0f64;
                        for ci in 0..c_in {
                            for ky in 0..r_flt {
                                for kx in 0..s_flt {
                                    let iy = (oy * sh + ky * dh) as isize - (pad_h as isize);
                                    let ix = (ox * sw + kx * dw) as isize - (pad_w as isize);
                                    if iy >= 0
                                        && iy < h_in as isize
                                        && ix >= 0
                                        && ix < w_in as isize
                                    {
                                        let x_idx = ((b * c_in + ci) * h_in + (iy as usize)) * w_in
                                            + (ix as usize);
                                        let w_idx = ((k * c_in + ci) * r_flt + ky) * s_flt + kx;
                                        acc += f64::from(x_conv[x_idx]) * f64::from(w_conv[w_idx]);
                                    }
                                }
                            }
                        }
                        let y_idx = ((b * k_out + k) * h_out + oy) * w_out + ox;
                        oracle_yc[y_idx] = f64::from(alpha_c) * acc
                            + f64::from(beta_c) * f64::from(y_conv_init[y_idx]);
                    }
                }
            }
        }
        assert_oracle(
            "Conv2d NCHW dilation/stride/pad",
            &gpu_yc,
            &oracle_yc,
            1e-4,
            1e-3,
        );

        // Honest NOT_SUPPORTED check for groups > 1
        assert_eq!(
            cudnnSetConvolutionGroupCount(cd, 2),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnConvolutionForward(
                handle,
                (&alpha_c as *const f32).cast(),
                td_x,
                d_xc as *const c_void,
                fd,
                d_wc as *const c_void,
                cd,
                perf.algo,
                d_ws as *mut c_void,
                ws_bytes,
                (&beta_c as *const f32).cast(),
                td_y,
                d_yc as *mut c_void
            ),
            cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED
        );
        assert_eq!(
            cudnnDestroyConvolutionDescriptor(cd),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnDestroyFilterDescriptor(fd),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnDestroyTensorDescriptor(td_x),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnDestroyTensorDescriptor(td_y),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        let _ = cu_mem_free(d_xc);
        let _ = cu_mem_free(d_wc);
        let _ = cu_mem_free(d_yc);
        let _ = cu_mem_free(d_ws);

        // 3. Pooling (MAX, AVG_INCLUDE_PADDING, AVG_EXCLUDE_PADDING) + FP16 round-trip check
        let (pn, pc, ph, pw) = (2usize, 2usize, 5usize, 5usize);
        let x_pool = lcg_vals(606, pn * pc * ph * pw, 32.0);
        let mut td_px: cudnnTensorDescriptor_t = ptr::null_mut();
        let mut td_py: cudnnTensorDescriptor_t = ptr::null_mut();
        let mut pd: cudnnPoolingDescriptor_t = ptr::null_mut();
        assert_eq!(
            cudnnCreateTensorDescriptor(&mut td_px),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnCreateTensorDescriptor(&mut td_py),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnCreatePoolingDescriptor(&mut pd),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnSetTensor4dDescriptor(
                td_px,
                cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                cudnnDataType_t::CUDNN_DATA_FLOAT,
                pn as c_int,
                pc as c_int,
                ph as c_int,
                pw as c_int
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        for (pmode, pname) in [
            (cudnnPoolingMode_t::CUDNN_POOLING_MAX, "POOL_MAX"),
            (
                cudnnPoolingMode_t::CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING,
                "POOL_AVG_INC",
            ),
            (
                cudnnPoolingMode_t::CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING,
                "POOL_AVG_EXC",
            ),
        ] {
            assert_eq!(
                cudnnSetPooling2dDescriptor(
                    pd,
                    pmode,
                    cudnnNanPropagation_t::CUDNN_PROPAGATE_NAN,
                    3,
                    3,
                    1,
                    1,
                    2,
                    2
                ),
                cudnnStatus_t::CUDNN_STATUS_SUCCESS
            );
            let (mut pon, mut poc, mut poh, mut pow) = (0, 0, 0, 0);
            assert_eq!(
                cudnnGetPooling2dForwardOutputDim(
                    pd, td_px, &mut pon, &mut poc, &mut poh, &mut pow
                ),
                cudnnStatus_t::CUDNN_STATUS_SUCCESS
            );
            assert_eq!(
                cudnnSetTensor4dDescriptor(
                    td_py,
                    cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                    cudnnDataType_t::CUDNN_DATA_FLOAT,
                    pon,
                    poc,
                    poh,
                    pow
                ),
                cudnnStatus_t::CUDNN_STATUS_SUCCESS
            );
            let (ho, wo) = (poh as usize, pow as usize);
            let out_len = pn * pc * ho * wo;
            let mut d_px: CUdeviceptr = 0;
            let mut d_py: CUdeviceptr = 0;
            assert_eq!(cu_mem_alloc(&mut d_px, x_pool.len() * 4), CUDA_SUCCESS);
            assert_eq!(cu_mem_alloc(&mut d_py, out_len * 4), CUDA_SUCCESS);
            assert_eq!(
                cu_memcpy_htod(d_px, x_pool.as_ptr().cast(), x_pool.len() * 4),
                CUDA_SUCCESS
            );
            let a1 = 1.0f32;
            let b0 = 0.0f32;
            assert_eq!(
                cudnnPoolingForward(
                    handle,
                    pd,
                    (&a1 as *const f32).cast(),
                    td_px,
                    d_px as *const c_void,
                    (&b0 as *const f32).cast(),
                    td_py,
                    d_py as *mut c_void
                ),
                cudnnStatus_t::CUDNN_STATUS_SUCCESS
            );
            assert_eq!(cu_ctx_synchronize(), CUDA_SUCCESS);
            let mut gpu_py = vec![0.0f32; out_len];
            assert_eq!(
                cu_memcpy_dtoh(gpu_py.as_mut_ptr().cast(), d_py, out_len * 4),
                CUDA_SUCCESS
            );
            let mut oracle_py = vec![0.0f64; out_len];
            for b in 0..pn {
                for c in 0..pc {
                    for oy in 0..ho {
                        for ox in 0..wo {
                            let mut max_v = f64::NEG_INFINITY;
                            let mut sum_v = 0.0f64;
                            let mut cnt = 0usize;
                            for ky in 0..3 {
                                for kx in 0..3 {
                                    let iy = (oy * 2 + ky) as isize - 1;
                                    let ix = (ox * 2 + kx) as isize - 1;
                                    if iy >= 0 && iy < ph as isize && ix >= 0 && ix < pw as isize {
                                        let v = f64::from(
                                            x_pool[((b * pc + c) * ph + (iy as usize)) * pw
                                                + (ix as usize)],
                                        );
                                        if v > max_v {
                                            max_v = v;
                                        }
                                        sum_v += v;
                                        cnt += 1;
                                    }
                                }
                            }
                            let idx = ((b * pc + c) * ho + oy) * wo + ox;
                            oracle_py[idx] = match pmode {
                                cudnnPoolingMode_t::CUDNN_POOLING_MAX => max_v,
                                cudnnPoolingMode_t::CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING => {
                                    sum_v / 9.0
                                }
                                _ => sum_v / (cnt as f64),
                            };
                        }
                    }
                }
            }
            assert_oracle(pname, &gpu_py, &oracle_py, 1e-4, 1e-4);
            let _ = cu_mem_free(d_px);
            let _ = cu_mem_free(d_py);
        }
        assert_eq!(
            cudnnDestroyPoolingDescriptor(pd),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnDestroyTensorDescriptor(td_px),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnDestroyTensorDescriptor(td_py),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );

        // 4. BatchNorm Inference (SPATIAL) + Softmax (CHANNEL/ACCURATE, INSTANCE/LOG) + FP16 test
        let (bn, bc, bh, bw) = (2usize, 4usize, 3usize, 3usize);
        let bn_total = bn * bc * bh * bw;
        let x_bn = lcg_vals(707, bn_total, 40.0);
        let scale = lcg_vals(808, bc, 64.0);
        let bias = lcg_vals(909, bc, 64.0);
        let mean = lcg_vals(1010, bc, 64.0);
        let var: Vec<f32> = lcg_vals(1111, bc, 64.0)
            .into_iter()
            .map(|v| v.abs() + 0.25)
            .collect();
        let eps = 1e-5f64;

        let mut td_bnx: cudnnTensorDescriptor_t = ptr::null_mut();
        let mut td_bnp: cudnnTensorDescriptor_t = ptr::null_mut();
        assert_eq!(
            cudnnCreateTensorDescriptor(&mut td_bnx),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnCreateTensorDescriptor(&mut td_bnp),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnSetTensor4dDescriptor(
                td_bnx,
                cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                cudnnDataType_t::CUDNN_DATA_FLOAT,
                bn as c_int,
                bc as c_int,
                bh as c_int,
                bw as c_int
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnSetTensor4dDescriptor(
                td_bnp,
                cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                cudnnDataType_t::CUDNN_DATA_FLOAT,
                1,
                bc as c_int,
                1,
                1
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );

        let mut d_bx: CUdeviceptr = 0;
        let mut d_by: CUdeviceptr = 0;
        let mut d_sc: CUdeviceptr = 0;
        let mut d_bi: CUdeviceptr = 0;
        let mut d_mn: CUdeviceptr = 0;
        let mut d_vr: CUdeviceptr = 0;
        assert_eq!(cu_mem_alloc(&mut d_bx, bn_total * 4), CUDA_SUCCESS);
        assert_eq!(cu_mem_alloc(&mut d_by, bn_total * 4), CUDA_SUCCESS);
        assert_eq!(cu_mem_alloc(&mut d_sc, bc * 4), CUDA_SUCCESS);
        assert_eq!(cu_mem_alloc(&mut d_bi, bc * 4), CUDA_SUCCESS);
        assert_eq!(cu_mem_alloc(&mut d_mn, bc * 4), CUDA_SUCCESS);
        assert_eq!(cu_mem_alloc(&mut d_vr, bc * 4), CUDA_SUCCESS);
        assert_eq!(
            cu_memcpy_htod(d_bx, x_bn.as_ptr().cast(), bn_total * 4),
            CUDA_SUCCESS
        );
        assert_eq!(
            cu_memcpy_htod(d_sc, scale.as_ptr().cast(), bc * 4),
            CUDA_SUCCESS
        );
        assert_eq!(
            cu_memcpy_htod(d_bi, bias.as_ptr().cast(), bc * 4),
            CUDA_SUCCESS
        );
        assert_eq!(
            cu_memcpy_htod(d_mn, mean.as_ptr().cast(), bc * 4),
            CUDA_SUCCESS
        );
        assert_eq!(
            cu_memcpy_htod(d_vr, var.as_ptr().cast(), bc * 4),
            CUDA_SUCCESS
        );

        let a1 = 1.0f32;
        let b0 = 0.0f32;
        assert_eq!(
            cudnnBatchNormalizationForwardInference(
                handle,
                cudnnBatchNormMode_t::CUDNN_BATCHNORM_SPATIAL,
                (&a1 as *const f32).cast(),
                (&b0 as *const f32).cast(),
                td_bnx,
                d_bx as *const c_void,
                td_bnx,
                d_by as *mut c_void,
                td_bnp,
                d_sc as *const c_void,
                d_bi as *const c_void,
                d_mn as *const c_void,
                d_vr as *const c_void,
                eps
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(cu_ctx_synchronize(), CUDA_SUCCESS);
        let mut gpu_by = vec![0.0f32; bn_total];
        assert_eq!(
            cu_memcpy_dtoh(gpu_by.as_mut_ptr().cast(), d_by, bn_total * 4),
            CUDA_SUCCESS
        );
        let mut oracle_by = vec![0.0f64; bn_total];
        for n in 0..bn {
            for c in 0..bc {
                for hw in 0..(bh * bw) {
                    let idx = (n * bc + c) * (bh * bw) + hw;
                    let norm = (f64::from(x_bn[idx]) - f64::from(mean[c]))
                        / (f64::from(var[c]) + eps).sqrt();
                    oracle_by[idx] = f64::from(scale[c]) * norm + f64::from(bias[c]);
                }
            }
        }
        assert_oracle(
            "BatchNormInference SPATIAL",
            &gpu_by,
            &oracle_by,
            1e-4,
            1e-3,
        );

        // Softmax CHANNEL + ACCURATE
        assert_eq!(
            cudnnSoftmaxForward(
                handle,
                cudnnSoftmaxAlgorithm_t::CUDNN_SOFTMAX_ACCURATE,
                cudnnSoftmaxMode_t::CUDNN_SOFTMAX_MODE_CHANNEL,
                (&a1 as *const f32).cast(),
                td_bnx,
                d_bx as *const c_void,
                (&b0 as *const f32).cast(),
                td_bnx,
                d_by as *mut c_void
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(cu_ctx_synchronize(), CUDA_SUCCESS);
        assert_eq!(
            cu_memcpy_dtoh(gpu_by.as_mut_ptr().cast(), d_by, bn_total * 4),
            CUDA_SUCCESS
        );
        let mut oracle_sm_ch = vec![0.0f64; bn_total];
        let hw_len = bh * bw;
        for n in 0..bn {
            for hw in 0..hw_len {
                let mut m = f64::NEG_INFINITY;
                for c in 0..bc {
                    let v = f64::from(x_bn[(n * bc + c) * hw_len + hw]);
                    if v > m {
                        m = v;
                    }
                }
                let mut s = 0.0f64;
                for c in 0..bc {
                    s += (f64::from(x_bn[(n * bc + c) * hw_len + hw]) - m).exp();
                }
                for c in 0..bc {
                    let idx = (n * bc + c) * hw_len + hw;
                    oracle_sm_ch[idx] = (f64::from(x_bn[idx]) - m).exp() / s;
                }
            }
        }
        assert_oracle(
            "Softmax CHANNEL ACCURATE",
            &gpu_by,
            &oracle_sm_ch,
            1e-4,
            1e-4,
        );

        // Softmax INSTANCE + LOG
        assert_eq!(
            cudnnSoftmaxForward(
                handle,
                cudnnSoftmaxAlgorithm_t::CUDNN_SOFTMAX_LOG,
                cudnnSoftmaxMode_t::CUDNN_SOFTMAX_MODE_INSTANCE,
                (&a1 as *const f32).cast(),
                td_bnx,
                d_bx as *const c_void,
                (&b0 as *const f32).cast(),
                td_bnx,
                d_by as *mut c_void
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(cu_ctx_synchronize(), CUDA_SUCCESS);
        assert_eq!(
            cu_memcpy_dtoh(gpu_by.as_mut_ptr().cast(), d_by, bn_total * 4),
            CUDA_SUCCESS
        );
        let mut oracle_sm_log = vec![0.0f64; bn_total];
        let chw = bc * hw_len;
        for n in 0..bn {
            let base = n * chw;
            let mut m = f64::NEG_INFINITY;
            for i in 0..chw {
                let v = f64::from(x_bn[base + i]);
                if v > m {
                    m = v;
                }
            }
            let mut s = 0.0f64;
            for i in 0..chw {
                s += (f64::from(x_bn[base + i]) - m).exp();
            }
            let lse = m + s.ln();
            for i in 0..chw {
                oracle_sm_log[base + i] = f64::from(x_bn[base + i]) - lse;
            }
        }
        assert_oracle("Softmax INSTANCE LOG", &gpu_by, &oracle_sm_log, 1e-4, 1e-4);

        // NHWC + FP16 Activation ReLU check
        let mut td_nhwc16: cudnnTensorDescriptor_t = ptr::null_mut();
        let mut ad_relu: cudnnActivationDescriptor_t = ptr::null_mut();
        assert_eq!(
            cudnnCreateTensorDescriptor(&mut td_nhwc16),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnSetTensor4dDescriptor(
                td_nhwc16,
                cudnnTensorFormat_t::CUDNN_TENSOR_NHWC,
                cudnnDataType_t::CUDNN_DATA_HALF,
                bn as c_int,
                bc as c_int,
                bh as c_int,
                bw as c_int
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnCreateActivationDescriptor(&mut ad_relu),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnSetActivationDescriptor(
                ad_relu,
                cudnnActivationMode_t::CUDNN_ACTIVATION_RELU,
                cudnnNanPropagation_t::CUDNN_PROPAGATE_NAN,
                0.0
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        let x_h16: Vec<u16> = x_bn.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let mut d_hx: CUdeviceptr = 0;
        let mut d_hy: CUdeviceptr = 0;
        assert_eq!(cu_mem_alloc(&mut d_hx, bn_total * 2), CUDA_SUCCESS);
        assert_eq!(cu_mem_alloc(&mut d_hy, bn_total * 2), CUDA_SUCCESS);
        assert_eq!(
            cu_memcpy_htod(d_hx, x_h16.as_ptr().cast(), bn_total * 2),
            CUDA_SUCCESS
        );
        assert_eq!(
            cudnnActivationForward(
                handle,
                ad_relu,
                (&a1 as *const f32).cast(),
                td_nhwc16,
                d_hx as *const c_void,
                (&b0 as *const f32).cast(),
                td_nhwc16,
                d_hy as *mut c_void
            ),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(cu_ctx_synchronize(), CUDA_SUCCESS);
        let mut y_h16 = vec![0u16; bn_total];
        assert_eq!(
            cu_memcpy_dtoh(y_h16.as_mut_ptr().cast(), d_hy, bn_total * 2),
            CUDA_SUCCESS
        );
        let gpu_h16_as_f32: Vec<f32> = y_h16.iter().map(|&h| f16_bits_to_f32(h)).collect();
        let oracle_h16: Vec<f64> = x_h16
            .iter()
            .map(|&h| f64::from(f16_bits_to_f32(h).max(0.0)))
            .collect();
        assert_oracle("NHWC FP16 ReLU", &gpu_h16_as_f32, &oracle_h16, 1e-4, 1e-4);

        let _ = cu_mem_free(d_hx);
        let _ = cu_mem_free(d_hy);
        assert_eq!(
            cudnnDestroyActivationDescriptor(ad_relu),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnDestroyTensorDescriptor(td_nhwc16),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );

        let _ = cu_mem_free(d_bx);
        let _ = cu_mem_free(d_by);
        let _ = cu_mem_free(d_sc);
        let _ = cu_mem_free(d_bi);
        let _ = cu_mem_free(d_mn);
        let _ = cu_mem_free(d_vr);
        assert_eq!(
            cudnnDestroyTensorDescriptor(td_bnx),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnDestroyTensorDescriptor(td_bnp),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        // Honest error handling checks (NULL, INT8, SWISH, insufficient workspace)
        let mut td_bad: cudnnTensorDescriptor_t = ptr::null_mut();
        assert_eq!(
            cudnnCreateTensorDescriptor(&mut td_bad),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnSetTensor4dDescriptor(
                td_bad,
                cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                cudnnDataType_t::CUDNN_DATA_INT8,
                1,
                1,
                2,
                2
            ),
            cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE
        );
        assert_eq!(
            cudnnDestroyTensorDescriptor(td_bad),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        let mut ad_bad: cudnnActivationDescriptor_t = ptr::null_mut();
        assert_eq!(
            cudnnCreateActivationDescriptor(&mut ad_bad),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnSetActivationDescriptor(
                ad_bad,
                cudnnActivationMode_t::CUDNN_ACTIVATION_SWISH,
                cudnnNanPropagation_t::CUDNN_PROPAGATE_NAN,
                0.0
            ),
            cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED
        );
        assert_eq!(
            cudnnDestroyActivationDescriptor(ad_bad),
            cudnnStatus_t::CUDNN_STATUS_SUCCESS
        );
        assert_eq!(
            cudnnCreate(ptr::null_mut()),
            cudnnStatus_t::CUDNN_STATUS_BAD_PARAM_NULL_POINTER
        );

        assert_eq!(cudnnDestroy(handle), cudnnStatus_t::CUDNN_STATUS_SUCCESS);
    }
}
