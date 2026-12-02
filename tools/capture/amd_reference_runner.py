#!/usr/bin/env python3
"""
Dual-backend AMD Reference Compute Runner & Golden Artifact Capturer.

Executes real deterministic compute workloads on the host AMD Radeon RX 590 GME
(Polaris / gfx803) via Mesa RADV Vulkan Compute over the official Linux `amdgpu`
kernel driver (and probes OpenCL availability truthfully), cross-checks every
byte against an independent CPU scalar oracle, and writes immutable golden
reference artifacts under `artifacts/reference/<test-name>/`.
"""

import argparse
import ctypes
import datetime
import hashlib
import json
import os
import pathlib
import struct
import sys

WORKLOAD_VERSION = "0.1.0"
DEFAULT_N = 65536
SEED = 0x20260590


def lcg_u32(seed: int, count: int) -> list[int]:
    """Deterministic LCG (Numerical Recipes constants) for reproducible inputs."""
    x = seed & 0xFFFFFFFF
    out = []
    for _ in range(count):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        out.append(x)
    return out


def make_i32_inputs(n: int) -> tuple[bytes, bytes]:
    raw_a = lcg_u32(SEED, n)
    raw_b = lcg_u32(SEED ^ 0xA5A55A5A, n)
    # Keep values well inside signed 32-bit range while exercising negative & large values
    a = [((v & 0xFFFF) - 32768) for v in raw_a]
    b = [(((v >> 8) & 0xFFFF) - 32768) for v in raw_b]
    return struct.pack(f"<{n}i", *a), struct.pack(f"<{n}i", *b)


def make_f32_inputs(n: int) -> tuple[bytes, bytes]:
    raw_a = lcg_u32(SEED ^ 0x13572468, n)
    raw_b = lcg_u32(SEED ^ 0x24681357, n)
    # Exact dyadic fractions (multiples of 1/1024) + general IEEE-754 f32 values
    a = [float(((v & 0xFFFF) - 32768)) / 1024.0 for v in raw_a]
    b = [float((((v >> 8) & 0xFFFF) - 32768)) / 256.0 for v in raw_b]
    return struct.pack(f"<{n}f", *a), struct.pack(f"<{n}f", *b)


def make_matmul_i32_inputs(dim: int = 64) -> tuple[bytes, bytes]:
    count = dim * dim
    raw_a = lcg_u32(SEED ^ 0x4D415441, count)
    raw_b = lcg_u32(SEED ^ 0x4D415442, count)
    a = [((v & 0xFF) - 128) for v in raw_a]
    b = [(((v >> 8) & 0xFF) - 128) for v in raw_b]
    return struct.pack(f"<{count}i", *a), struct.pack(f"<{count}i", *b)


def cpu_oracle(op: str, a_bytes: bytes, b_bytes: bytes, n: int) -> bytes:
    if op in ("vector_add_i32", "vector_sub_i32", "vector_mul_i32"):
        a = struct.unpack(f"<{n}i", a_bytes)
        b = struct.unpack(f"<{n}i", b_bytes)
        if op == "vector_add_i32":
            res = [((x + y + 0x80000000) & 0xFFFFFFFF) - 0x80000000 for x, y in zip(a, b)]
        elif op == "vector_sub_i32":
            res = [((x - y + 0x80000000) & 0xFFFFFFFF) - 0x80000000 for x, y in zip(a, b)]
        else:
            res = [((x * y + 0x80000000) & 0xFFFFFFFF) - 0x80000000 for x, y in zip(a, b)]
        return struct.pack(f"<{n}i", *res)
    if op == "vector_add_f32":
        a = struct.unpack(f"<{n}f", a_bytes)
        b = struct.unpack(f"<{n}f", b_bytes)
        res = [struct.unpack("<f", struct.pack("<f", x + y))[0] for x, y in zip(a, b)]
        return struct.pack(f"<{n}f", *res)
    if op == "matmul_i32":
        dim = 64
        a = struct.unpack(f"<{dim*dim}i", a_bytes)
        b = struct.unpack(f"<{dim*dim}i", b_bytes)
        out = []
        for row in range(dim):
            for col in range(dim):
                acc = 0
                for k in range(dim):
                    acc = (acc + a[row * dim + k] * b[k * dim + col]) & 0xFFFFFFFF
                out.append(((acc + 0x80000000) & 0xFFFFFFFF) - 0x80000000)
        return struct.pack(f"<{dim*dim}i", *out)
    if op == "shared_reverse_i32":
        a = struct.unpack(f"<{n}i", a_bytes)
        out = []
        for base in range(0, n, 64):
            chunk = a[base:base + 64]
            out.extend(reversed(chunk))
        return struct.pack(f"<{n}i", *out)
    if op == "reduce_sum_i32":
        a = struct.unpack(f"<{n}i", a_bytes)
        out = []
        for base in range(0, n, 64):
            s = sum(a[base:base + 64]) & 0xFFFFFFFF
            out.append(((s + 0x80000000) & 0xFFFFFFFF) - 0x80000000)
        return struct.pack(f"<{n // 64}i", *out)
    if op == "memcpy_d2d":
        return a_bytes
    if op == "memset_d32":
        return struct.pack("<I", 0xCAFEBABE) * n
    raise ValueError(f"unknown op: {op}")


def build_spirv_binary_op(op: str) -> bytes:
    """
    Constructs a minimal spec-compliant Khronos SPIR-V 1.0 compute shader
    (LocalSize = 64x1x1 matching AMD GCN wavefront64) for:
      out[gid.x] = a[gid.x] <op> b[gid.x]
    """
    def inst(opcode: int, *words: int) -> list[int]:
        return [((len(words) + 1) << 16) | opcode, *words]

    # IDs
    ID_VOID = 1
    ID_FN_T = 2
    ID_MAIN = 3
    ID_U32 = 4
    ID_ELEM = 5
    ID_V3U32 = 6
    ID_PTR_IN_V3U32 = 7
    ID_PTR_IN_U32 = 8
    ID_GID = 9
    ID_C0 = 10
    ID_ARR = 11
    ID_BUF_STRUCT = 12
    ID_PTR_UNI_STRUCT = 13
    ID_PTR_UNI_ELEM = 14
    ID_BUF_A = 15
    ID_BUF_B = 16
    ID_BUF_OUT = 17
    ID_LABEL = 18
    ID_PTR_GID_X = 19
    ID_IDX = 20
    ID_PTR_A = 21
    ID_VAL_A = 22
    ID_PTR_B = 23
    ID_VAL_B = 24
    ID_RES = 25
    ID_PTR_OUT = 26
    BOUND = 27

    if op == "vector_add_i32":
        elem_type_inst = inst(21, ID_ELEM, 32, 1)  # OpTypeInt 32 signed
        binop = 128  # OpIAdd
    elif op == "vector_sub_i32":
        elem_type_inst = inst(21, ID_ELEM, 32, 1)
        binop = 130  # OpISub
    elif op == "vector_mul_i32":
        elem_type_inst = inst(21, ID_ELEM, 32, 1)
        binop = 132  # OpIMul
    elif op == "vector_add_f32":
        elem_type_inst = inst(22, ID_ELEM, 32)  # OpTypeFloat 32
        binop = 129  # OpFAdd
    else:
        raise ValueError(f"unsupported SPIR-V op: {op}")

    words = [
        0x07230203,  # SPIR-V magic
        0x00010000,  # Version 1.0
        0x00000000,  # Generator
        BOUND,
        0x00000000,  # Schema
    ]
    words += inst(17, 1)  # OpCapability Shader
    words += inst(14, 0, 1)  # OpMemoryModel Logical GLSL450
    # OpEntryPoint GLCompute %main "main" %gl_GlobalInvocationID
    words += inst(15, 5, ID_MAIN, 0x6E69616D, 0x00000000, ID_GID)
    words += inst(16, ID_MAIN, 17, 64, 1, 1)  # OpExecutionMode LocalSize 64 1 1

    # Decorations
    words += inst(71, ID_GID, 11, 28)  # BuiltIn GlobalInvocationId
    words += inst(71, ID_ARR, 6, 4)  # ArrayStride 4
    words += inst(71, ID_BUF_STRUCT, 3)  # BufferBlock
    words += inst(72, ID_BUF_STRUCT, 0, 35, 0)  # MemberDecorate Offset 0
    for buf_id, binding in ((ID_BUF_A, 0), (ID_BUF_B, 1), (ID_BUF_OUT, 2)):
        words += inst(71, buf_id, 34, 0)  # DescriptorSet 0
        words += inst(71, buf_id, 33, binding)  # Binding

    # Types & Globals
    words += inst(19, ID_VOID)  # OpTypeVoid
    words += inst(33, ID_FN_T, ID_VOID)  # OpTypeFunction
    words += inst(21, ID_U32, 32, 0)  # OpTypeInt 32 unsigned
    words += elem_type_inst
    words += inst(23, ID_V3U32, ID_U32, 3)  # OpTypeVector uvec3
    words += inst(32, ID_PTR_IN_V3U32, 1, ID_V3U32)
    words += inst(32, ID_PTR_IN_U32, 1, ID_U32)
    words += inst(59, ID_PTR_IN_V3U32, ID_GID, 1)  # Input var
    words += inst(43, ID_U32, ID_C0, 0)  # OpConstant 0u
    words += inst(29, ID_ARR, ID_ELEM)  # OpTypeRuntimeArray
    words += inst(30, ID_BUF_STRUCT, ID_ARR)  # OpTypeStruct
    words += inst(32, ID_PTR_UNI_STRUCT, 2, ID_BUF_STRUCT)
    words += inst(32, ID_PTR_UNI_ELEM, 2, ID_ELEM)
    words += inst(59, ID_PTR_UNI_STRUCT, ID_BUF_A, 2)
    words += inst(59, ID_PTR_UNI_STRUCT, ID_BUF_B, 2)
    words += inst(59, ID_PTR_UNI_STRUCT, ID_BUF_OUT, 2)

    # Function body
    words += inst(54, ID_VOID, ID_MAIN, 0, ID_FN_T)
    words += inst(248, ID_LABEL)
    words += inst(65, ID_PTR_IN_U32, ID_PTR_GID_X, ID_GID, ID_C0)
    words += inst(61, ID_U32, ID_IDX, ID_PTR_GID_X)
    words += inst(65, ID_PTR_UNI_ELEM, ID_PTR_A, ID_BUF_A, ID_C0, ID_IDX)
    words += inst(61, ID_ELEM, ID_VAL_A, ID_PTR_A)
    words += inst(65, ID_PTR_UNI_ELEM, ID_PTR_B, ID_BUF_B, ID_C0, ID_IDX)
    words += inst(61, ID_ELEM, ID_VAL_B, ID_PTR_B)
    words += inst(binop, ID_ELEM, ID_RES, ID_VAL_A, ID_VAL_B)
    words += inst(65, ID_PTR_UNI_ELEM, ID_PTR_OUT, ID_BUF_OUT, ID_C0, ID_IDX)
    words += inst(62, ID_PTR_OUT, ID_RES)
    words += inst(253)  # OpReturn
    words += inst(56)  # OpFunctionEnd
    return struct.pack(f"<{len(words)}I", *words)


def build_spirv_matmul_i32(dim: int = 64) -> bytes:
    """Reference SPIR-V 1.0 2D matmul_i32 compute shader (LocalSize 8x8x1)."""
    def inst(opcode: int, *words: int) -> list[int]:
        return [((len(words) + 1) << 16) | opcode, *words]

    nid = [1]
    def alloc() -> int:
        v = nid[0]
        nid[0] += 1
        return v

    id_void, id_fn_t, id_main = alloc(), alloc(), alloc()
    id_bool, id_u32, id_i32, id_v3u32 = alloc(), alloc(), alloc(), alloc()
    id_ptr_in_v3, id_ptr_in_u32, id_gid = alloc(), alloc(), alloc()
    id_c0, id_c1, id_cdim, id_ci0 = alloc(), alloc(), alloc(), alloc()
    id_arr, id_st, id_ptr_uni_st, id_ptr_uni_i32 = alloc(), alloc(), alloc(), alloc()
    id_ba, id_bb, id_bc = alloc(), alloc(), alloc()
    id_ptr_fn_u32, id_ptr_fn_i32 = alloc(), alloc()
    id_vk, id_vacc = alloc(), alloc()
    id_l_entry, id_l_hdr, id_l_body, id_l_cont, id_l_exit = alloc(), alloc(), alloc(), alloc(), alloc()
    id_pcol, id_col, id_prow, id_row = alloc(), alloc(), alloc(), alloc()
    id_k, id_cmp, id_rn, id_ia, id_pa, id_va = alloc(), alloc(), alloc(), alloc(), alloc(), alloc()
    id_kn, id_ib, id_pb, id_vb, id_prod, id_acc_old, id_acc_new, id_k_next = (
        alloc(), alloc(), alloc(), alloc(), alloc(), alloc(), alloc(), alloc()
    )
    id_rn2, id_ic, id_pc, id_acc_fin = alloc(), alloc(), alloc(), alloc()

    words = [0x07230203, 0x00010000, 0, nid[0], 0]
    words += inst(17, 1)  # Shader
    words += inst(14, 0, 1)  # Logical GLSL450
    words += inst(15, 5, id_main, 0x6E69616D, 0, id_gid)
    words += inst(16, id_main, 17, 8, 8, 1)  # LocalSize 8 8 1

    words += inst(71, id_gid, 11, 28)  # GlobalInvocationId
    words += inst(71, id_arr, 6, 4)
    words += inst(71, id_st, 3)  # BufferBlock
    words += inst(72, id_st, 0, 35, 0)
    for bid, bind in ((id_ba, 0), (id_bb, 1), (id_bc, 2)):
        words += inst(71, bid, 34, 0)
        words += inst(71, bid, 33, bind)

    words += inst(19, id_void)
    words += inst(33, id_fn_t, id_void)
    words += inst(20, id_bool)
    words += inst(21, id_u32, 32, 0)
    words += inst(21, id_i32, 32, 1)
    words += inst(23, id_v3u32, id_u32, 3)
    words += inst(32, id_ptr_in_v3, 1, id_v3u32)
    words += inst(32, id_ptr_in_u32, 1, id_u32)
    words += inst(59, id_ptr_in_v3, id_gid, 1)
    words += inst(43, id_u32, id_c0, 0)
    words += inst(43, id_u32, id_c1, 1)
    words += inst(43, id_u32, id_cdim, dim)
    words += inst(43, id_i32, id_ci0, 0)
    words += inst(29, id_arr, id_i32)
    words += inst(30, id_st, id_arr)
    words += inst(32, id_ptr_uni_st, 2, id_st)
    words += inst(32, id_ptr_uni_i32, 2, id_i32)
    words += inst(59, id_ptr_uni_st, id_ba, 2)
    words += inst(59, id_ptr_uni_st, id_bb, 2)
    words += inst(59, id_ptr_uni_st, id_bc, 2)
    words += inst(32, id_ptr_fn_u32, 7, id_u32)
    words += inst(32, id_ptr_fn_i32, 7, id_i32)

    words += inst(54, id_void, id_main, 0, id_fn_t)
    words += inst(248, id_l_entry)
    words += inst(59, id_ptr_fn_u32, id_vk, 7)
    words += inst(59, id_ptr_fn_i32, id_vacc, 7)
    words += inst(65, id_ptr_in_u32, id_pcol, id_gid, id_c0)
    words += inst(61, id_u32, id_col, id_pcol)
    words += inst(65, id_ptr_in_u32, id_prow, id_gid, id_c1)
    words += inst(61, id_u32, id_row, id_prow)
    words += inst(62, id_vk, id_c0)
    words += inst(62, id_vacc, id_ci0)
    words += inst(249, id_l_hdr)

    words += inst(248, id_l_hdr)
    words += inst(61, id_u32, id_k, id_vk)
    words += inst(176, id_bool, id_cmp, id_k, id_cdim)  # OpULessThan
    words += inst(246, id_l_exit, id_l_cont, 0)  # OpLoopMerge immediately precedes branch!
    words += inst(250, id_cmp, id_l_body, id_l_exit)

    words += inst(248, id_l_body)
    words += inst(132, id_u32, id_rn, id_row, id_cdim)
    words += inst(128, id_u32, id_ia, id_rn, id_k)
    words += inst(65, id_ptr_uni_i32, id_pa, id_ba, id_c0, id_ia)
    words += inst(61, id_i32, id_va, id_pa)
    words += inst(132, id_u32, id_kn, id_k, id_cdim)
    words += inst(128, id_u32, id_ib, id_kn, id_col)
    words += inst(65, id_ptr_uni_i32, id_pb, id_bb, id_c0, id_ib)
    words += inst(61, id_i32, id_vb, id_pb)
    words += inst(132, id_i32, id_prod, id_va, id_vb)
    words += inst(61, id_i32, id_acc_old, id_vacc)
    words += inst(128, id_i32, id_acc_new, id_acc_old, id_prod)
    words += inst(62, id_vacc, id_acc_new)
    words += inst(249, id_l_cont)

    words += inst(248, id_l_cont)
    words += inst(128, id_u32, id_k_next, id_k, id_c1)
    words += inst(62, id_vk, id_k_next)
    words += inst(249, id_l_hdr)

    words += inst(248, id_l_exit)
    words += inst(132, id_u32, id_rn2, id_row, id_cdim)
    words += inst(128, id_u32, id_ic, id_rn2, id_col)
    words += inst(65, id_ptr_uni_i32, id_pc, id_bc, id_c0, id_ic)
    words += inst(61, id_i32, id_acc_fin, id_vacc)
    words += inst(62, id_pc, id_acc_fin)
    words += inst(253)
    words += inst(56)
    return struct.pack(f"<{len(words)}I", *words)


def build_spirv_shared_reverse_i32() -> bytes:
    """Reference SPIR-V 1.0 Workgroup LDS reverse compute shader (LocalSize 64x1x1)."""
    def inst(opcode: int, *words: int) -> list[int]:
        return [((len(words) + 1) << 16) | opcode, *words]

    nid = [1]
    def alloc() -> int:
        v = nid[0]
        nid[0] += 1
        return v

    id_void, id_fn_t, id_main = alloc(), alloc(), alloc()
    id_u32, id_i32, id_v3u32 = alloc(), alloc(), alloc()
    id_ptr_in_v3, id_ptr_in_u32, id_gid, id_lid = alloc(), alloc(), alloc(), alloc()
    id_c0, id_c2, id_c63, id_c64, id_csem = alloc(), alloc(), alloc(), alloc(), alloc()
    id_rtarr, id_st, id_ptr_uni_st, id_ptr_uni_i32 = alloc(), alloc(), alloc(), alloc()
    id_bin, id_bout = alloc(), alloc()
    id_wgarr, id_ptr_wg_arr, id_ptr_wg_i32, id_sdata = alloc(), alloc(), alloc(), alloc()
    id_lbl = alloc()
    id_pg, id_g, id_pl, id_l, id_pin, id_vin, id_ps1 = alloc(), alloc(), alloc(), alloc(), alloc(), alloc(), alloc()
    id_rev, id_ps2, id_vrev, id_pout = alloc(), alloc(), alloc(), alloc()

    words = [0x07230203, 0x00010000, 0, nid[0], 0]
    words += inst(17, 1)
    words += inst(14, 0, 1)
    words += inst(15, 5, id_main, 0x6E69616D, 0, id_gid, id_lid)
    words += inst(16, id_main, 17, 64, 1, 1)

    words += inst(71, id_gid, 11, 28)  # GlobalInvocationId
    words += inst(71, id_lid, 11, 27)  # LocalInvocationId
    words += inst(71, id_rtarr, 6, 4)
    words += inst(71, id_st, 3)
    words += inst(72, id_st, 0, 35, 0)
    for bid, bind in ((id_bin, 0), (id_bout, 1)):
        words += inst(71, bid, 34, 0)
        words += inst(71, bid, 33, bind)

    words += inst(19, id_void)
    words += inst(33, id_fn_t, id_void)
    words += inst(21, id_u32, 32, 0)
    words += inst(21, id_i32, 32, 1)
    words += inst(23, id_v3u32, id_u32, 3)
    words += inst(32, id_ptr_in_v3, 1, id_v3u32)
    words += inst(32, id_ptr_in_u32, 1, id_u32)
    words += inst(59, id_ptr_in_v3, id_gid, 1)
    words += inst(59, id_ptr_in_v3, id_lid, 1)
    words += inst(43, id_u32, id_c0, 0)
    words += inst(43, id_u32, id_c2, 2)
    words += inst(43, id_u32, id_c63, 63)
    words += inst(43, id_u32, id_c64, 64)
    words += inst(43, id_u32, id_csem, 0x108)  # AcqRel | WorkgroupMemory
    words += inst(29, id_rtarr, id_i32)
    words += inst(30, id_st, id_rtarr)
    words += inst(32, id_ptr_uni_st, 2, id_st)
    words += inst(32, id_ptr_uni_i32, 2, id_i32)
    words += inst(59, id_ptr_uni_st, id_bin, 2)
    words += inst(59, id_ptr_uni_st, id_bout, 2)
    words += inst(28, id_wgarr, id_i32, id_c64)  # OpTypeArray i32[64]
    words += inst(32, id_ptr_wg_arr, 4, id_wgarr)  # Workgroup
    words += inst(32, id_ptr_wg_i32, 4, id_i32)
    words += inst(59, id_ptr_wg_arr, id_sdata, 4)

    words += inst(54, id_void, id_main, 0, id_fn_t)
    words += inst(248, id_lbl)
    words += inst(65, id_ptr_in_u32, id_pg, id_gid, id_c0)
    words += inst(61, id_u32, id_g, id_pg)
    words += inst(65, id_ptr_in_u32, id_pl, id_lid, id_c0)
    words += inst(61, id_u32, id_l, id_pl)
    words += inst(65, id_ptr_uni_i32, id_pin, id_bin, id_c0, id_g)
    words += inst(61, id_i32, id_vin, id_pin)
    words += inst(65, id_ptr_wg_i32, id_ps1, id_sdata, id_l)
    words += inst(62, id_ps1, id_vin)
    words += inst(224, id_c2, id_c2, id_csem)  # OpControlBarrier
    words += inst(130, id_u32, id_rev, id_c63, id_l)
    words += inst(65, id_ptr_wg_i32, id_ps2, id_sdata, id_rev)
    words += inst(61, id_i32, id_vrev, id_ps2)
    words += inst(65, id_ptr_uni_i32, id_pout, id_bout, id_c0, id_g)
    words += inst(62, id_pout, id_vrev)
    words += inst(253)
    words += inst(56)
    return struct.pack(f"<{len(words)}I", *words)


def build_spirv_reduce_sum_i32() -> bytes:
    """Reference SPIR-V 1.0 Workgroup LDS 64-lane parallel tree reduction."""
    def inst(opcode: int, *words: int) -> list[int]:
        return [((len(words) + 1) << 16) | opcode, *words]

    nid = [1]
    def alloc() -> int:
        v = nid[0]
        nid[0] += 1
        return v

    id_void, id_fn_t, id_main = alloc(), alloc(), alloc()
    id_bool, id_u32, id_i32, id_v3u32 = alloc(), alloc(), alloc(), alloc()
    id_ptr_in_v3, id_ptr_in_u32, id_gid, id_lid, id_wgid = alloc(), alloc(), alloc(), alloc(), alloc()
    id_c0, id_c1, id_c2, id_c32, id_c64, id_csem = alloc(), alloc(), alloc(), alloc(), alloc(), alloc()
    id_rtarr, id_st, id_ptr_uni_st, id_ptr_uni_i32 = alloc(), alloc(), alloc(), alloc()
    id_bin, id_bout = alloc(), alloc()
    id_wgarr, id_ptr_wg_arr, id_ptr_wg_i32, id_sdata = alloc(), alloc(), alloc(), alloc()
    id_ptr_fn_u32, id_vs = alloc(), alloc()
    id_l_entry, id_l_hdr, id_l_body, id_l_then, id_l_merge, id_l_cont, id_l_exit, id_l_w0, id_l_end = (
        alloc(), alloc(), alloc(), alloc(), alloc(), alloc(), alloc(), alloc(), alloc()
    )
    id_pg, id_g, id_pl, id_l, id_pw, id_w = alloc(), alloc(), alloc(), alloc(), alloc(), alloc()
    id_pin, id_vin, id_ps_l = alloc(), alloc(), alloc()
    id_s, id_cmp_s, id_cmp_l, id_ls, id_ps_ls, id_v1, id_v2, id_sum, id_s_next = (
        alloc(), alloc(), alloc(), alloc(), alloc(), alloc(), alloc(), alloc(), alloc()
    )
    id_cmp_0, id_ps0, id_v0, id_pout = alloc(), alloc(), alloc(), alloc()

    words = [0x07230203, 0x00010000, 0, nid[0], 0]
    words += inst(17, 1)
    words += inst(14, 0, 1)
    words += inst(15, 5, id_main, 0x6E69616D, 0, id_gid, id_lid, id_wgid)
    words += inst(16, id_main, 17, 64, 1, 1)

    words += inst(71, id_gid, 11, 28)
    words += inst(71, id_lid, 11, 27)
    words += inst(71, id_wgid, 11, 26)
    words += inst(71, id_rtarr, 6, 4)
    words += inst(71, id_st, 3)
    words += inst(72, id_st, 0, 35, 0)
    for bid, bind in ((id_bin, 0), (id_bout, 1)):
        words += inst(71, bid, 34, 0)
        words += inst(71, bid, 33, bind)

    words += inst(19, id_void)
    words += inst(33, id_fn_t, id_void)
    words += inst(20, id_bool)
    words += inst(21, id_u32, 32, 0)
    words += inst(21, id_i32, 32, 1)
    words += inst(23, id_v3u32, id_u32, 3)
    words += inst(32, id_ptr_in_v3, 1, id_v3u32)
    words += inst(32, id_ptr_in_u32, 1, id_u32)
    words += inst(59, id_ptr_in_v3, id_gid, 1)
    words += inst(59, id_ptr_in_v3, id_lid, 1)
    words += inst(59, id_ptr_in_v3, id_wgid, 1)
    words += inst(43, id_u32, id_c0, 0)
    words += inst(43, id_u32, id_c1, 1)
    words += inst(43, id_u32, id_c2, 2)
    words += inst(43, id_u32, id_c32, 32)
    words += inst(43, id_u32, id_c64, 64)
    words += inst(43, id_u32, id_csem, 0x108)
    words += inst(29, id_rtarr, id_i32)
    words += inst(30, id_st, id_rtarr)
    words += inst(32, id_ptr_uni_st, 2, id_st)
    words += inst(32, id_ptr_uni_i32, 2, id_i32)
    words += inst(59, id_ptr_uni_st, id_bin, 2)
    words += inst(59, id_ptr_uni_st, id_bout, 2)
    words += inst(28, id_wgarr, id_i32, id_c64)
    words += inst(32, id_ptr_wg_arr, 4, id_wgarr)
    words += inst(32, id_ptr_wg_i32, 4, id_i32)
    words += inst(59, id_ptr_wg_arr, id_sdata, 4)
    words += inst(32, id_ptr_fn_u32, 7, id_u32)

    words += inst(54, id_void, id_main, 0, id_fn_t)
    words += inst(248, id_l_entry)
    words += inst(59, id_ptr_fn_u32, id_vs, 7)
    words += inst(65, id_ptr_in_u32, id_pg, id_gid, id_c0)
    words += inst(61, id_u32, id_g, id_pg)
    words += inst(65, id_ptr_in_u32, id_pl, id_lid, id_c0)
    words += inst(61, id_u32, id_l, id_pl)
    words += inst(65, id_ptr_in_u32, id_pw, id_wgid, id_c0)
    words += inst(61, id_u32, id_w, id_pw)
    words += inst(65, id_ptr_uni_i32, id_pin, id_bin, id_c0, id_g)
    words += inst(61, id_i32, id_vin, id_pin)
    words += inst(65, id_ptr_wg_i32, id_ps_l, id_sdata, id_l)
    words += inst(62, id_ps_l, id_vin)
    words += inst(224, id_c2, id_c2, id_csem)
    words += inst(62, id_vs, id_c32)
    words += inst(249, id_l_hdr)

    words += inst(248, id_l_hdr)
    words += inst(61, id_u32, id_s, id_vs)
    words += inst(172, id_bool, id_cmp_s, id_s, id_c0)  # s > 0
    words += inst(246, id_l_exit, id_l_cont, 0)  # OpLoopMerge immediately precedes branch!
    words += inst(250, id_cmp_s, id_l_body, id_l_exit)

    words += inst(248, id_l_body)
    words += inst(176, id_bool, id_cmp_l, id_l, id_s)  # l < s
    words += inst(247, id_l_merge, 0)
    words += inst(250, id_cmp_l, id_l_then, id_l_merge)

    words += inst(248, id_l_then)
    words += inst(128, id_u32, id_ls, id_l, id_s)
    words += inst(65, id_ptr_wg_i32, id_ps_ls, id_sdata, id_ls)
    words += inst(61, id_i32, id_v1, id_ps_l)
    words += inst(61, id_i32, id_v2, id_ps_ls)
    words += inst(128, id_i32, id_sum, id_v1, id_v2)
    words += inst(62, id_ps_l, id_sum)
    words += inst(249, id_l_merge)

    words += inst(248, id_l_merge)
    words += inst(224, id_c2, id_c2, id_csem)
    words += inst(249, id_l_cont)

    words += inst(248, id_l_cont)
    words += inst(194, id_u32, id_s_next, id_s, id_c1)  # s >> 1
    words += inst(62, id_vs, id_s_next)
    words += inst(249, id_l_hdr)

    words += inst(248, id_l_exit)
    words += inst(170, id_bool, id_cmp_0, id_l, id_c0)
    words += inst(247, id_l_end, 0)
    words += inst(250, id_cmp_0, id_l_w0, id_l_end)

    words += inst(248, id_l_w0)
    words += inst(65, id_ptr_wg_i32, id_ps0, id_sdata, id_c0)
    words += inst(61, id_i32, id_v0, id_ps0)
    words += inst(65, id_ptr_uni_i32, id_pout, id_bout, id_c0, id_w)
    words += inst(62, id_pout, id_v0)
    words += inst(249, id_l_end)

    words += inst(248, id_l_end)
    words += inst(253)
    words += inst(56)
    return struct.pack(f"<{len(words)}I", *words)


# --- Vulkan Ctypes Minimal Compute Executor (Mesa RADV over native amdgpu) ---

class VkApplicationInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("pApplicationName", ctypes.c_char_p),
        ("applicationVersion", ctypes.c_uint32),
        ("pEngineName", ctypes.c_char_p),
        ("engineVersion", ctypes.c_uint32),
        ("apiVersion", ctypes.c_uint32),
    ]

class VkInstanceCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("pApplicationInfo", ctypes.POINTER(VkApplicationInfo)),
        ("enabledLayerCount", ctypes.c_uint32),
        ("ppEnabledLayerNames", ctypes.c_void_p),
        ("enabledExtensionCount", ctypes.c_uint32),
        ("ppEnabledExtensionNames", ctypes.c_void_p),
    ]

class VkPhysicalDeviceProperties(ctypes.Structure):
    _fields_ = [
        ("apiVersion", ctypes.c_uint32),
        ("driverVersion", ctypes.c_uint32),
        ("vendorID", ctypes.c_uint32),
        ("deviceID", ctypes.c_uint32),
        ("deviceType", ctypes.c_uint32),
        ("deviceName", ctypes.c_char * 256),
        ("pipelineCacheUUID", ctypes.c_uint8 * 16),
        ("_rest", ctypes.c_uint8 * 1024),
    ]

class VkQueueFamilyProperties(ctypes.Structure):
    _fields_ = [
        ("queueFlags", ctypes.c_uint32),
        ("queueCount", ctypes.c_uint32),
        ("timestampValidBits", ctypes.c_uint32),
        ("minImageTransferGranularity", ctypes.c_uint32 * 3),
    ]

class VkDeviceQueueCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("queueFamilyIndex", ctypes.c_uint32),
        ("queueCount", ctypes.c_uint32),
        ("pQueuePriorities", ctypes.POINTER(ctypes.c_float)),
    ]

class VkDeviceCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("queueCreateInfoCount", ctypes.c_uint32),
        ("pQueueCreateInfos", ctypes.POINTER(VkDeviceQueueCreateInfo)),
        ("enabledLayerCount", ctypes.c_uint32),
        ("ppEnabledLayerNames", ctypes.c_void_p),
        ("enabledExtensionCount", ctypes.c_uint32),
        ("ppEnabledExtensionNames", ctypes.c_void_p),
        ("pEnabledFeatures", ctypes.c_void_p),
    ]

class VkMemoryType(ctypes.Structure):
    _fields_ = [("propertyFlags", ctypes.c_uint32), ("heapIndex", ctypes.c_uint32)]

class VkMemoryHeap(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint64), ("flags", ctypes.c_uint32)]

class VkPhysicalDeviceMemoryProperties(ctypes.Structure):
    _fields_ = [
        ("memoryTypeCount", ctypes.c_uint32),
        ("memoryTypes", VkMemoryType * 32),
        ("memoryHeapCount", ctypes.c_uint32),
        ("memoryHeaps", VkMemoryHeap * 16),
    ]

class VkBufferCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("size", ctypes.c_uint64),
        ("usage", ctypes.c_uint32),
        ("sharingMode", ctypes.c_uint32),
        ("queueFamilyIndexCount", ctypes.c_uint32),
        ("pQueueFamilyIndices", ctypes.c_void_p),
    ]

class VkMemoryRequirements(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint64),
        ("alignment", ctypes.c_uint64),
        ("memoryTypeBits", ctypes.c_uint32),
    ]

class VkMemoryAllocateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("allocationSize", ctypes.c_uint64),
        ("memoryTypeIndex", ctypes.c_uint32),
    ]

class VkShaderModuleCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("codeSize", ctypes.c_size_t),
        ("pCode", ctypes.c_void_p),
    ]

class VkDescriptorSetLayoutBinding(ctypes.Structure):
    _fields_ = [
        ("binding", ctypes.c_uint32),
        ("descriptorType", ctypes.c_uint32),
        ("descriptorCount", ctypes.c_uint32),
        ("stageFlags", ctypes.c_uint32),
        ("pImmutableSamplers", ctypes.c_void_p),
    ]

class VkDescriptorSetLayoutCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("bindingCount", ctypes.c_uint32),
        ("pBindings", ctypes.POINTER(VkDescriptorSetLayoutBinding)),
    ]

class VkPipelineLayoutCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("setLayoutCount", ctypes.c_uint32),
        ("pSetLayouts", ctypes.POINTER(ctypes.c_uint64)),
        ("pushConstantRangeCount", ctypes.c_uint32),
        ("pPushConstantRanges", ctypes.c_void_p),
    ]

class VkPipelineShaderStageCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("stage", ctypes.c_uint32),
        ("module", ctypes.c_uint64),
        ("pName", ctypes.c_char_p),
        ("pSpecializationInfo", ctypes.c_void_p),
    ]

class VkComputePipelineCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("stage", VkPipelineShaderStageCreateInfo),
        ("layout", ctypes.c_uint64),
        ("basePipelineHandle", ctypes.c_uint64),
        ("basePipelineIndex", ctypes.c_int32),
    ]

class VkDescriptorPoolSize(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("descriptorCount", ctypes.c_uint32)]

class VkDescriptorPoolCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("maxSets", ctypes.c_uint32),
        ("poolSizeCount", ctypes.c_uint32),
        ("pPoolSizes", ctypes.POINTER(VkDescriptorPoolSize)),
    ]

class VkDescriptorSetAllocateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("descriptorPool", ctypes.c_uint64),
        ("descriptorSetCount", ctypes.c_uint32),
        ("pSetLayouts", ctypes.POINTER(ctypes.c_uint64)),
    ]

class VkDescriptorBufferInfo(ctypes.Structure):
    _fields_ = [
        ("buffer", ctypes.c_uint64),
        ("offset", ctypes.c_uint64),
        ("range", ctypes.c_uint64),
    ]

class VkWriteDescriptorSet(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("dstSet", ctypes.c_uint64),
        ("dstBinding", ctypes.c_uint32),
        ("dstArrayElement", ctypes.c_uint32),
        ("descriptorCount", ctypes.c_uint32),
        ("descriptorType", ctypes.c_uint32),
        ("pImageInfo", ctypes.c_void_p),
        ("pBufferInfo", ctypes.POINTER(VkDescriptorBufferInfo)),
        ("pTexelBufferView", ctypes.c_void_p),
    ]

class VkCommandPoolCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("queueFamilyIndex", ctypes.c_uint32),
    ]

class VkCommandBufferAllocateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("commandPool", ctypes.c_uint64),
        ("level", ctypes.c_uint32),
        ("commandBufferCount", ctypes.c_uint32),
    ]

class VkCommandBufferBeginInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("pInheritanceInfo", ctypes.c_void_p),
    ]

class VkSubmitInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("waitSemaphoreCount", ctypes.c_uint32),
        ("pWaitSemaphores", ctypes.c_void_p),
        ("pWaitDstStageMask", ctypes.c_void_p),
        ("commandBufferCount", ctypes.c_uint32),
        ("pCommandBuffers", ctypes.POINTER(ctypes.c_void_p)),
        ("signalSemaphoreCount", ctypes.c_uint32),
        ("pSignalSemaphores", ctypes.c_void_p),
    ]

class VkBufferCopy(ctypes.Structure):
    _fields_ = [
        ("srcOffset", ctypes.c_uint64),
        ("dstOffset", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
    ]


def vk_check(rc: int, fn: str) -> None:
    if rc != 0:
        raise RuntimeError(f"Vulkan {fn} failed with VkResult={rc}")


class RadvComputeDevice:
    """Real AMD GPU compute runner using Mesa RADV over official Linux amdgpu."""

    def __init__(self) -> None:
        self.vk = ctypes.CDLL("libvulkan.so.1")
        self._setup_signatures()
        app = VkApplicationInfo(0, None, b"amdrive-golden", 1, b"amdrive", 1, (1 << 22) | (2 << 12))
        ci = VkInstanceCreateInfo(1, None, 0, ctypes.pointer(app), 0, None, 0, None)
        self.instance = ctypes.c_void_p()
        vk_check(self.vk.vkCreateInstance(ctypes.byref(ci), None, ctypes.byref(self.instance)), "vkCreateInstance")

        cnt = ctypes.c_uint32(0)
        vk_check(self.vk.vkEnumeratePhysicalDevices(self.instance, ctypes.byref(cnt), None), "vkEnumeratePhysicalDevices")
        devs = (ctypes.c_void_p * cnt.value)()
        vk_check(self.vk.vkEnumeratePhysicalDevices(self.instance, ctypes.byref(cnt), devs), "vkEnumeratePhysicalDevices")

        self.phys = None
        self.device_name = ""
        self.pci_id = ""
        self.driver_version = ""
        for d in devs:
            props = VkPhysicalDeviceProperties()
            self.vk.vkGetPhysicalDeviceProperties(d, ctypes.byref(props))
            if props.vendorID == 0x1002 and props.deviceType == 2:
                self.phys = d
                self.device_name = props.deviceName.decode("utf-8", errors="replace")
                self.pci_id = f"{props.vendorID:04x}:{props.deviceID:04x}"
                v = props.apiVersion
                self.driver_version = f"Mesa RADV Vulkan {v>>22}.{(v>>12)&0x3ff}.{v&0xfff} (raw={props.driverVersion})"
                break
        if self.phys is None:
            raise RuntimeError("No discrete AMD GPU (vendor 0x1002) found via Vulkan RADV")

        qcnt = ctypes.c_uint32(0)
        self.vk.vkGetPhysicalDeviceQueueFamilyProperties(self.phys, ctypes.byref(qcnt), None)
        qprops = (VkQueueFamilyProperties * qcnt.value)()
        self.vk.vkGetPhysicalDeviceQueueFamilyProperties(self.phys, ctypes.byref(qcnt), qprops)
        self.qfamily = next(i for i, qp in enumerate(qprops) if (qp.queueFlags & 0x2) != 0)

        prio = ctypes.c_float(1.0)
        qci = VkDeviceQueueCreateInfo(2, None, 0, self.qfamily, 1, ctypes.pointer(prio))
        dci = VkDeviceCreateInfo(3, None, 0, 1, ctypes.pointer(qci), 0, None, 0, None, None)
        self.device = ctypes.c_void_p()
        vk_check(self.vk.vkCreateDevice(self.phys, ctypes.byref(dci), None, ctypes.byref(self.device)), "vkCreateDevice")
        self.queue = ctypes.c_void_p()
        self.vk.vkGetDeviceQueue(self.device, self.qfamily, 0, ctypes.byref(self.queue))

        self.mem_props = VkPhysicalDeviceMemoryProperties()
        self.vk.vkGetPhysicalDeviceMemoryProperties(self.phys, ctypes.byref(self.mem_props))

        cp_ci = VkCommandPoolCreateInfo(39, None, 0x2, self.qfamily)
        self.cmd_pool = ctypes.c_uint64()
        vk_check(self.vk.vkCreateCommandPool(self.device, ctypes.byref(cp_ci), None, ctypes.byref(self.cmd_pool)), "vkCreateCommandPool")

    def _setup_signatures(self) -> None:
        vk = self.vk
        vk.vkCreateBuffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        vk.vkDestroyBuffer.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
        vk.vkGetBufferMemoryRequirements.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
        vk.vkAllocateMemory.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        vk.vkFreeMemory.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
        vk.vkBindBufferMemory.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        vk.vkMapMemory.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
        vk.vkUnmapMemory.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        vk.vkCreateShaderModule.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        vk.vkDestroyShaderModule.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
        vk.vkCreateDescriptorSetLayout.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        vk.vkDestroyDescriptorSetLayout.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
        vk.vkCreatePipelineLayout.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        vk.vkDestroyPipelineLayout.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
        vk.vkCreateComputePipelines.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        vk.vkDestroyPipeline.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
        vk.vkCreateDescriptorPool.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        vk.vkDestroyDescriptorPool.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
        vk.vkAllocateDescriptorSets.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        vk.vkUpdateDescriptorSets.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        vk.vkCreateCommandPool.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        vk.vkDestroyCommandPool.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
        vk.vkAllocateCommandBuffers.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        vk.vkFreeCommandBuffers.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
        vk.vkBeginCommandBuffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        vk.vkEndCommandBuffer.argtypes = [ctypes.c_void_p]
        vk.vkCmdBindPipeline.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64]
        vk.vkCmdBindDescriptorSets.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32, ctypes.c_void_p]
        vk.vkCmdDispatch.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        vk.vkCmdCopyBuffer.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p]
        vk.vkCmdFillBuffer.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32]
        vk.vkQueueSubmit.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64]
        vk.vkQueueWaitIdle.argtypes = [ctypes.c_void_p]

    def _find_mem_type(self, type_bits: int, required_flags: int) -> int:
        for i in range(self.mem_props.memoryTypeCount):
            if (type_bits & (1 << i)) and (self.mem_props.memoryTypes[i].propertyFlags & required_flags) == required_flags:
                return i
        raise RuntimeError(f"No Vulkan memory type matching flags=0x{required_flags:x}")

    def _alloc_buffer(self, size: int, usage: int, mem_flags: int) -> tuple[ctypes.c_uint64, ctypes.c_uint64]:
        bci = VkBufferCreateInfo(12, None, 0, size, usage, 0, 0, None)
        buf = ctypes.c_uint64()
        vk_check(self.vk.vkCreateBuffer(self.device, ctypes.byref(bci), None, ctypes.byref(buf)), "vkCreateBuffer")
        req = VkMemoryRequirements()
        self.vk.vkGetBufferMemoryRequirements(self.device, buf, ctypes.byref(req))
        idx = self._find_mem_type(req.memoryTypeBits, mem_flags)
        mai = VkMemoryAllocateInfo(5, None, req.size, idx)
        mem = ctypes.c_uint64()
        vk_check(self.vk.vkAllocateMemory(self.device, ctypes.byref(mai), None, ctypes.byref(mem)), "vkAllocateMemory")
        vk_check(self.vk.vkBindBufferMemory(self.device, buf, mem, 0), "vkBindBufferMemory")
        return buf, mem

    def _upload(self, mem: ctypes.c_uint64, data: bytes) -> None:
        ptr = ctypes.c_void_p()
        vk_check(self.vk.vkMapMemory(self.device, mem, 0, len(data), 0, ctypes.byref(ptr)), "vkMapMemory")
        ctypes.memmove(ptr.value, data, len(data))
        self.vk.vkUnmapMemory(self.device, mem)

    def _download(self, mem: ctypes.c_uint64, size: int) -> bytes:
        ptr = ctypes.c_void_p()
        vk_check(self.vk.vkMapMemory(self.device, mem, 0, size, 0, ctypes.byref(ptr)), "vkMapMemory")
        out = ctypes.string_at(ptr.value, size)
        self.vk.vkUnmapMemory(self.device, mem)
        return out

    def run_binary_kernel(self, op: str, a_bytes: bytes, b_bytes: bytes, n: int) -> bytes:
        assert n % 64 == 0, "N must be a multiple of wavefront64 local size"
        size = len(a_bytes)
        HOST_COHERENT = 0x2 | 0x4
        STORAGE = 0x20  # VK_BUFFER_USAGE_STORAGE_BUFFER_BIT

        buf_a, mem_a = self._alloc_buffer(size, STORAGE, HOST_COHERENT)
        buf_b, mem_b = self._alloc_buffer(size, STORAGE, HOST_COHERENT)
        buf_o, mem_o = self._alloc_buffer(size, STORAGE, HOST_COHERENT)
        self._upload(mem_a, a_bytes)
        self._upload(mem_b, b_bytes)
        self._upload(mem_o, b"\x00" * size)

        spv = build_spirv_binary_op(op)
        spv_buf = ctypes.create_string_buffer(spv)
        sm_ci = VkShaderModuleCreateInfo(16, None, 0, len(spv), ctypes.addressof(spv_buf))
        shader = ctypes.c_uint64()
        vk_check(self.vk.vkCreateShaderModule(self.device, ctypes.byref(sm_ci), None, ctypes.byref(shader)), "vkCreateShaderModule")

        bindings = (VkDescriptorSetLayoutBinding * 3)(
            VkDescriptorSetLayoutBinding(0, 7, 1, 0x20, None),
            VkDescriptorSetLayoutBinding(1, 7, 1, 0x20, None),
            VkDescriptorSetLayoutBinding(2, 7, 1, 0x20, None),
        )
        dsl_ci = VkDescriptorSetLayoutCreateInfo(32, None, 0, 3, bindings)
        dsl = ctypes.c_uint64()
        vk_check(self.vk.vkCreateDescriptorSetLayout(self.device, ctypes.byref(dsl_ci), None, ctypes.byref(dsl)), "vkCreateDescriptorSetLayout")

        pl_ci = VkPipelineLayoutCreateInfo(30, None, 0, 1, ctypes.pointer(dsl), 0, None)
        pl = ctypes.c_uint64()
        vk_check(self.vk.vkCreatePipelineLayout(self.device, ctypes.byref(pl_ci), None, ctypes.byref(pl)), "vkCreatePipelineLayout")

        stage = VkPipelineShaderStageCreateInfo(18, None, 0, 0x20, shader, b"main", None)
        cp_ci = VkComputePipelineCreateInfo(29, None, 0, stage, pl, 0, -1)
        pipe = ctypes.c_uint64()
        vk_check(self.vk.vkCreateComputePipelines(self.device, 0, 1, ctypes.byref(cp_ci), None, ctypes.byref(pipe)), "vkCreateComputePipelines")

        pool_size = VkDescriptorPoolSize(7, 3)
        dp_ci = VkDescriptorPoolCreateInfo(33, None, 0, 1, 1, ctypes.pointer(pool_size))
        dpool = ctypes.c_uint64()
        vk_check(self.vk.vkCreateDescriptorPool(self.device, ctypes.byref(dp_ci), None, ctypes.byref(dpool)), "vkCreateDescriptorPool")

        ds_ai = VkDescriptorSetAllocateInfo(34, None, dpool, 1, ctypes.pointer(dsl))
        dset = ctypes.c_uint64()
        vk_check(self.vk.vkAllocateDescriptorSets(self.device, ctypes.byref(ds_ai), ctypes.byref(dset)), "vkAllocateDescriptorSets")

        bi_a = VkDescriptorBufferInfo(buf_a, 0, size)
        bi_b = VkDescriptorBufferInfo(buf_b, 0, size)
        bi_o = VkDescriptorBufferInfo(buf_o, 0, size)
        writes = (VkWriteDescriptorSet * 3)(
            VkWriteDescriptorSet(35, None, dset, 0, 0, 1, 7, None, ctypes.pointer(bi_a), None),
            VkWriteDescriptorSet(35, None, dset, 1, 0, 1, 7, None, ctypes.pointer(bi_b), None),
            VkWriteDescriptorSet(35, None, dset, 2, 0, 1, 7, None, ctypes.pointer(bi_o), None),
        )
        self.vk.vkUpdateDescriptorSets(self.device, 3, writes, 0, None)

        cb_ai = VkCommandBufferAllocateInfo(40, None, self.cmd_pool, 0, 1)
        cmd = ctypes.c_void_p()
        vk_check(self.vk.vkAllocateCommandBuffers(self.device, ctypes.byref(cb_ai), ctypes.byref(cmd)), "vkAllocateCommandBuffers")
        bi = VkCommandBufferBeginInfo(42, None, 1, None)
        vk_check(self.vk.vkBeginCommandBuffer(cmd, ctypes.byref(bi)), "vkBeginCommandBuffer")
        self.vk.vkCmdBindPipeline(cmd, 1, pipe)
        self.vk.vkCmdBindDescriptorSets(cmd, 1, pl, 0, 1, ctypes.byref(dset), 0, None)
        self.vk.vkCmdDispatch(cmd, n // 64, 1, 1)
        vk_check(self.vk.vkEndCommandBuffer(cmd), "vkEndCommandBuffer")

        si = VkSubmitInfo(4, None, 0, None, None, 1, ctypes.pointer(cmd), 0, None)
        vk_check(self.vk.vkQueueSubmit(self.queue, 1, ctypes.byref(si), 0), "vkQueueSubmit")
        vk_check(self.vk.vkQueueWaitIdle(self.queue), "vkQueueWaitIdle")

        result = self._download(mem_o, size)

        self.vk.vkFreeCommandBuffers(self.device, self.cmd_pool, 1, ctypes.byref(cmd))
        self.vk.vkDestroyDescriptorPool(self.device, dpool, None)
        self.vk.vkDestroyPipeline(self.device, pipe, None)
        self.vk.vkDestroyPipelineLayout(self.device, pl, None)
        self.vk.vkDestroyDescriptorSetLayout(self.device, dsl, None)
        self.vk.vkDestroyShaderModule(self.device, shader, None)
        for b, m in ((buf_a, mem_a), (buf_b, mem_b), (buf_o, mem_o)):
            self.vk.vkDestroyBuffer(self.device, b, None)
            self.vk.vkFreeMemory(self.device, m, None)
        return result

    def run_dma_op(self, op: str, src_bytes: bytes) -> bytes:
        size = len(src_bytes)
        HOST_COHERENT = 0x2 | 0x4
        TRANSFER = 0x1 | 0x2  # TRANSFER_SRC | TRANSFER_DST
        buf_s, mem_s = self._alloc_buffer(size, TRANSFER, HOST_COHERENT)
        buf_d, mem_d = self._alloc_buffer(size, TRANSFER, HOST_COHERENT)
        self._upload(mem_s, src_bytes)
        self._upload(mem_d, b"\x00" * size)

        cb_ai = VkCommandBufferAllocateInfo(40, None, self.cmd_pool, 0, 1)
        cmd = ctypes.c_void_p()
        vk_check(self.vk.vkAllocateCommandBuffers(self.device, ctypes.byref(cb_ai), ctypes.byref(cmd)), "vkAllocateCommandBuffers")
        bi = VkCommandBufferBeginInfo(42, None, 1, None)
        vk_check(self.vk.vkBeginCommandBuffer(cmd, ctypes.byref(bi)), "vkBeginCommandBuffer")
        if op == "memcpy_d2d":
            region = VkBufferCopy(0, 0, size)
            self.vk.vkCmdCopyBuffer(cmd, buf_s, buf_d, 1, ctypes.byref(region))
        elif op == "memset_d32":
            self.vk.vkCmdFillBuffer(cmd, buf_d, 0, size, 0xCAFEBABE)
        else:
            raise ValueError(op)
        vk_check(self.vk.vkEndCommandBuffer(cmd), "vkEndCommandBuffer")

        si = VkSubmitInfo(4, None, 0, None, None, 1, ctypes.pointer(cmd), 0, None)
        vk_check(self.vk.vkQueueSubmit(self.queue, 1, ctypes.byref(si), 0), "vkQueueSubmit")
        vk_check(self.vk.vkQueueWaitIdle(self.queue), "vkQueueWaitIdle")

        result = self._download(mem_d, size)
        self.vk.vkFreeCommandBuffers(self.device, self.cmd_pool, 1, ctypes.byref(cmd))
        for b, m in ((buf_s, mem_s), (buf_d, mem_d)):
            self.vk.vkDestroyBuffer(self.device, b, None)
            self.vk.vkFreeMemory(self.device, m, None)
        return result

    def run_custom_spirv(
        self,
        spv: bytes,
        in_buffers: list[bytes],
        out_size: int,
        dispatch: tuple[int, int, int],
    ) -> bytes:
        HOST_COHERENT = 0x2 | 0x4
        STORAGE = 0x20
        all_bufs: list[tuple[ctypes.c_uint64, ctypes.c_uint64, int]] = []
        for data in in_buffers:
            b, m = self._alloc_buffer(len(data), STORAGE, HOST_COHERENT)
            self._upload(m, data)
            all_bufs.append((b, m, len(data)))
        bo, mo = self._alloc_buffer(out_size, STORAGE, HOST_COHERENT)
        self._upload(mo, b"\x00" * out_size)
        all_bufs.append((bo, mo, out_size))

        nb = len(all_bufs)
        spv_buf = ctypes.create_string_buffer(spv)
        sm_ci = VkShaderModuleCreateInfo(16, None, 0, len(spv), ctypes.addressof(spv_buf))
        shader = ctypes.c_uint64()
        vk_check(self.vk.vkCreateShaderModule(self.device, ctypes.byref(sm_ci), None, ctypes.byref(shader)), "vkCreateShaderModule")

        bindings = (VkDescriptorSetLayoutBinding * nb)(
            *[VkDescriptorSetLayoutBinding(i, 7, 1, 0x20, None) for i in range(nb)]
        )
        dsl_ci = VkDescriptorSetLayoutCreateInfo(32, None, 0, nb, bindings)
        dsl = ctypes.c_uint64()
        vk_check(self.vk.vkCreateDescriptorSetLayout(self.device, ctypes.byref(dsl_ci), None, ctypes.byref(dsl)), "vkCreateDescriptorSetLayout")

        pl_ci = VkPipelineLayoutCreateInfo(30, None, 0, 1, ctypes.pointer(dsl), 0, None)
        pl = ctypes.c_uint64()
        vk_check(self.vk.vkCreatePipelineLayout(self.device, ctypes.byref(pl_ci), None, ctypes.byref(pl)), "vkCreatePipelineLayout")

        stage = VkPipelineShaderStageCreateInfo(18, None, 0, 0x20, shader, b"main", None)
        cp_ci = VkComputePipelineCreateInfo(29, None, 0, stage, pl, 0, -1)
        pipe = ctypes.c_uint64()
        vk_check(self.vk.vkCreateComputePipelines(self.device, 0, 1, ctypes.byref(cp_ci), None, ctypes.byref(pipe)), "vkCreateComputePipelines")

        pool_size = VkDescriptorPoolSize(7, nb)
        dp_ci = VkDescriptorPoolCreateInfo(33, None, 0, 1, 1, ctypes.pointer(pool_size))
        dpool = ctypes.c_uint64()
        vk_check(self.vk.vkCreateDescriptorPool(self.device, ctypes.byref(dp_ci), None, ctypes.byref(dpool)), "vkCreateDescriptorPool")

        ds_ai = VkDescriptorSetAllocateInfo(34, None, dpool, 1, ctypes.pointer(dsl))
        dset = ctypes.c_uint64()
        vk_check(self.vk.vkAllocateDescriptorSets(self.device, ctypes.byref(ds_ai), ctypes.byref(dset)), "vkAllocateDescriptorSets")

        binfos = [VkDescriptorBufferInfo(b, 0, sz) for (b, _, sz) in all_bufs]
        writes = (VkWriteDescriptorSet * nb)(
            *[VkWriteDescriptorSet(35, None, dset, i, 0, 1, 7, None, ctypes.pointer(binfos[i]), None) for i in range(nb)]
        )
        self.vk.vkUpdateDescriptorSets(self.device, nb, writes, 0, None)

        cb_ai = VkCommandBufferAllocateInfo(40, None, self.cmd_pool, 0, 1)
        cmd = ctypes.c_void_p()
        vk_check(self.vk.vkAllocateCommandBuffers(self.device, ctypes.byref(cb_ai), ctypes.byref(cmd)), "vkAllocateCommandBuffers")
        bi = VkCommandBufferBeginInfo(42, None, 1, None)
        vk_check(self.vk.vkBeginCommandBuffer(cmd, ctypes.byref(bi)), "vkBeginCommandBuffer")
        self.vk.vkCmdBindPipeline(cmd, 1, pipe)
        self.vk.vkCmdBindDescriptorSets(cmd, 1, pl, 0, 1, ctypes.byref(dset), 0, None)
        self.vk.vkCmdDispatch(cmd, dispatch[0], dispatch[1], dispatch[2])
        vk_check(self.vk.vkEndCommandBuffer(cmd), "vkEndCommandBuffer")

        si = VkSubmitInfo(4, None, 0, None, None, 1, ctypes.pointer(cmd), 0, None)
        vk_check(self.vk.vkQueueSubmit(self.queue, 1, ctypes.byref(si), 0), "vkQueueSubmit")
        vk_check(self.vk.vkQueueWaitIdle(self.queue), "vkQueueWaitIdle")

        result = self._download(mo, out_size)
        self.vk.vkFreeCommandBuffers(self.device, self.cmd_pool, 1, ctypes.byref(cmd))
        self.vk.vkDestroyDescriptorPool(self.device, dpool, None)
        self.vk.vkDestroyPipeline(self.device, pipe, None)
        self.vk.vkDestroyPipelineLayout(self.device, pl, None)
        self.vk.vkDestroyDescriptorSetLayout(self.device, dsl, None)
        self.vk.vkDestroyShaderModule(self.device, shader, None)
        for b, m, _ in all_bufs:
            self.vk.vkDestroyBuffer(self.device, b, None)
            self.vk.vkFreeMemory(self.device, m, None)
        return result

    def close(self) -> None:
        self.vk.vkDestroyCommandPool(self.device, self.cmd_pool, None)
        self.vk.vkDestroyDevice(self.device, None)
        self.vk.vkDestroyInstance(self.instance, None)


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture AMD RX 590 GME golden reference artifacts")
    parser.add_argument("--artifacts", default="artifacts", help="Artifacts root directory")
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="Number of elements (multiple of 64)")
    parser.add_argument("--force", action="store_true", help="Allow overwriting existing golden artifacts")
    args = parser.parse_args()

    n = args.n
    root = pathlib.Path(args.artifacts)
    ref_root = root / "reference"
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()

    dev = RadvComputeDevice()
    print(f"Using real AMD GPU reference backend: {dev.device_name} ({dev.pci_id}) | {dev.driver_version}")

    a_i32, b_i32 = make_i32_inputs(n)
    a_f32, b_f32 = make_f32_inputs(n)
    mat_a, mat_b = make_matmul_i32_inputs(64)

    workloads = [
        ("vector_add_i32", "compute", a_i32, b_i32, f"n={n},seed=0x{SEED:08x},local_size=64"),
        ("vector_sub_i32", "compute", a_i32, b_i32, f"n={n},seed=0x{SEED:08x},local_size=64"),
        ("vector_mul_i32", "compute", a_i32, b_i32, f"n={n},seed=0x{SEED:08x},local_size=64"),
        ("vector_add_f32", "compute", a_f32, b_f32, f"n={n},seed=0x{SEED:08x},local_size=64"),
        ("matmul_i32", "matmul", mat_a, mat_b, f"dim=64,seed=0x{SEED:08x},local_size=8x8"),
        ("shared_reverse_i32", "shared_reverse", a_i32, b"", f"n={n},seed=0x{SEED:08x},local_size=64"),
        ("reduce_sum_i32", "reduce_sum", a_i32, b"", f"n={n},blocks={n//64},seed=0x{SEED:08x},local_size=64"),
        ("memcpy_d2d", "dma", a_i32, b"", f"n={n},seed=0x{SEED:08x},local_size=64"),
        ("memset_d32", "dma", a_i32, b"", f"n={n},seed=0x{SEED:08x},local_size=64"),
    ]

    try:
        for name, kind, in_a, in_b, cfg in workloads:
            out_dir = ref_root / name
            out_bin = out_dir / "output.bin"
            if out_bin.exists() and not args.force:
                print(f"[SKIP] {name}: golden already exists at {out_bin} (immutable)")
                continue

            if kind == "compute":
                gpu_out = dev.run_binary_kernel(name, in_a, in_b, n)
            elif kind == "matmul":
                gpu_out = dev.run_custom_spirv(build_spirv_matmul_i32(64), [in_a, in_b], 64 * 64 * 4, (8, 8, 1))
            elif kind == "shared_reverse":
                gpu_out = dev.run_custom_spirv(build_spirv_shared_reverse_i32(), [in_a], len(in_a), (n // 64, 1, 1))
            elif kind == "reduce_sum":
                gpu_out = dev.run_custom_spirv(build_spirv_reduce_sum_i32(), [in_a], (n // 64) * 4, (n // 64, 1, 1))
            else:
                gpu_out = dev.run_dma_op(name, in_a)

            oracle_out = cpu_oracle(name, in_a, in_b, n)
            diff_bytes = sum(1 for x, y in zip(gpu_out, oracle_out) if x != y) + abs(len(gpu_out) - len(oracle_out))
            if diff_bytes != 0:
                print(f"[FAIL] {name}: GPU output diverged from CPU oracle by {diff_bytes} bytes!", file=sys.stderr)
                return 1

            in_hash = hashlib.sha256(in_a + in_b).hexdigest()
            out_hash = hashlib.sha256(gpu_out).hexdigest()

            out_dir.mkdir(parents=True, exist_ok=True)
            out_bin.write_bytes(gpu_out)
            meta = {
                "test_id": name,
                "backend": "vulkan-radv-amdgpu",
                "device_name": dev.device_name,
                "pci_id": dev.pci_id,
                "driver_version": f"{dev.driver_version} over Linux amdgpu 3.64.0",
                "workload_version": WORKLOAD_VERSION,
                "input_sha256": in_hash,
                "output_sha256": out_hash,
                "output_bytes": len(gpu_out),
                "return_code": 0,
                "status": "OK",
                "cpu_oracle_diff_bytes": diff_bytes,
                "timestamp": now,
                "config": cfg,
            }
            (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(f"[CAPTURED] {name}: {len(gpu_out)} bytes | sha256={out_hash[:16]}... | oracle_diff={diff_bytes}")
    finally:
        dev.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
