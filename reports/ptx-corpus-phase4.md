# Phase IV PTX Corpus Audit (`libggml-cuda.so` sm_61 PTX 7.8 + Repo MIT Fixtures)

**Target:** AMD Radeon RX 590 GME (`gfx803` / RADV `POLARIS10`)  
**Branch:** `phase4/compiler-ptx`  
**Host Corpus (Read-Only External Verification):** `/home/ngson/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.83.0/libggml-cuda.so` (150 `.nv_fatbin` LZ4-compressed `sm_61` PTX 7.8 modules, **never copied into git**).

## Summary Gates

| Suite | Modules | Kernel-Bearing | Gate A (`PARSE_PASS`) | Gate B (`LLVM_IR_PASS`) | Gate C (`SPIRV_PASS` Mods) | Gate C (`SPIRV_PASS` Kernels) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| Repo MIT Fixtures (`tests/cuda-api/*.ptx`) | 10 | 10 | 10/10 | 10/10 | 10/10 | 10/10 | `UNIT_PASS` |
| Real `libggml-cuda.so` (all 150 modules) | 150 | 146 | 150/150 | 146/146 (`146/150`) | 146/146 (`146/150`) | 7839/7839 | `UNIT_PASS` |

### Notes on Gates B, C, D & E

- **Empty-Kernel Translation Units (`4/150`):** Modules `mod_023`, `mod_036`, `mod_039`, and `mod_056` are valid parsed PTX modules (`PARSE_PASS`) whose `.entry` count is `0` (compile-time `#ifdef`-disabled CUDA translation units in `libggml-cuda.so`). `lower_module_to_amdgpu_llvm_ir` and per-module `SPIRV_PASS` honestly report `0` `.entry` kernels instead of emitting fake pass.
- **Gate D (`libLLVM 21` `amdgcn-amd-amdhsa` `gfx803` ELF64 Codegen):** Verified first 40 modules via `cargo run --release -p amdrive-llvm --example llvm_corpus_audit -- --limit 40 ...`: **37/37** kernel-bearing modules (`37/40`, excluding the 3 empty modules in range) compiled cleanly to verified `EM_AMDGPU` (`gfx803`) ELF64 objects. Full 150-module `--check-llvm` run and live RX 590 GPU execution (**Gate E**, Wave-2 `amdrive-cuda` `PushConstant`/`StorageBuffer`/`global_base_ptr`/`SpecId=0` dynamic `.shared` binding) remain staged for Wave 2 integration (`BLOCKED` on Wave-2 runtime binding in `amdrive-cuda`).
- **`SmolLM2` Operator Coverage:** All `71/71` primary kernel-tag matches (`146/146` kernel-bearing modules overall, `7,839/7,839` `.entry` kernels) pass Gate A (`PARSE_PASS`), Gate B (`LLVM_IR_PASS`), and Gate C (`SPIRV_PASS`).
- **ELF `.rela.text` Observation (`amdrive-llvm`):** When compiling `.global`/`.const` LUTs through `libLLVM 21`, `amdgcn` produces standard `ET_REL` `.rela.text` relocations (`compile_llvm_ir_to_gfx803_object` passes cleanly; standalone `parse_gfx803_code_object` in `amdrive-codeobject` intentionally rejects unrelocated `.rela.text` fixups). Meanwhile SPIR-V 1.5 lowering embeds packed `.global`/`.const` `ModuleGlobalLayout` bytes directly in `CompiledSpirvKernel.global_init_data` for zero-relocation VRAM upload.
- **Corpus Breakdown:** `150/150` LZ4 `sm_61` PTX 7.8 fatbins; `114/150` use `.extern .func` (`vprintf`), and all `3,284/3,284` `vprintf` call sites appear inside assert/trap paths; zero `.const` variables in `libggml-cuda.so` (still implemented & unit-tested across `.global`/`.const` spaces); `ArgAbi::StorageBuffer` triggered when params `>120/128B`, array/sub-word aligned, or register/address-taken.

## MIT Fixtures Table

| Fixture | Bytes | SHA-256 (16 hex) | PTX | Target | Funcs | Kernels | Gate A | Gate B | Gate C |
|---|---:|---|---|---|---|---:|---|---|---|
| `atomic_sum_i32.ptx` | 802 | `5ee907fab5fb0733` | 7.0 | `sm_61` | 0 | 1 | `PASS` | `PASS` | `PASS` (1/1) |
| `gemm_f32.ptx` | 2118 | `db3fdde0e2a0ff7d` | 7.0 | `sm_61` | 0 | 1 | `PASS` | `PASS` | `PASS` (1/1) |
| `matmul_i32.ptx` | 1762 | `ab8fd7f7277d723d` | 7.0 | `sm_61` | 0 | 1 | `PASS` | `PASS` | `PASS` (1/1) |
| `reduce_sum_i32.ptx` | 1741 | `e4762512f86487ed` | 7.0 | `sm_61` | 0 | 1 | `PASS` | `PASS` | `PASS` (1/1) |
| `rmsnorm_f32.ptx` | 2069 | `a51395fb5fa9ea99` | 7.0 | `sm_61` | 0 | 1 | `PASS` | `PASS` | `PASS` (1/1) |
| `shared_reverse_i32.ptx` | 1274 | `7347c624871cab95` | 7.0 | `sm_61` | 0 | 1 | `PASS` | `PASS` | `PASS` (1/1) |
| `vector_add_f32.ptx` | 996 | `98bf382d927c83ad` | 7.0 | `sm_61` | 0 | 1 | `PASS` | `PASS` | `PASS` (1/1) |
| `vector_add_i32.ptx` | 975 | `8cdacd48e507764f` | 7.0 | `sm_61` | 0 | 1 | `PASS` | `PASS` | `PASS` (1/1) |
| `vector_mul_i32.ptx` | 978 | `10867c7b9d1bdc2b` | 7.0 | `sm_61` | 0 | 1 | `PASS` | `PASS` | `PASS` (1/1) |
| `vector_sub_i32.ptx` | 975 | `69a24e01381eea0b` | 7.0 | `sm_61` | 0 | 1 | `PASS` | `PASS` | `PASS` (1/1) |

## Complete 150-Module `libggml-cuda.so` Matrix

| Mod ID | SHA-256 (16 hex) | PTX | Target | Funcs | Kernels | Globals | DynLDS | ExtFns | Gate A | Gate B | Gate C (Kernels) | Representative Kernel / Note |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|
| `mod_000` | `319e113097eff854` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z7acc_f32PKfS0_Pflllllllll` |
| `mod_001` | `88ae0a5d3ac19081` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z13add_id_kernelPKfS0_PKiPfllmmmm` |
| `mod_002` | `af36adffe51525f5` | 7.8 | `sm_61` | 0 | 8 | 19 | 0 | 1 | `PASS` | `PASS` | `PASS (8/8)` | `_Z19ggml_cuda_ar_kernelIf13__nv_bfloat16EvPKT_PS1_PT0_PKS5_iP...` |
| `mod_003` | `9e55c69ce752819d` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z10arange_f32Pfiff` |
| `mod_004` | `9c61ae52e31d4f06` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z10argmax_f32PKfPil` |
| `mod_005` | `286a2d24bdebd57d` | 7.8 | `sm_61` | 0 | 34 | 23 | 1 | 0 | `PASS` | `PASS` | `PASS (34/34)` | `_Z12init_indicesPiii` |
| `mod_006` | `9dde723037a837e2` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z27ggml_cuda_batch_copy_kernelPK31ggml_cuda_batch_copy_descr...` |
| `mod_007` | `d9d9237d59a50007` | 7.8 | `sm_61` | 0 | 229 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (229/229)` | `_Z19k_bin_bcast_unravelIXadL_ZN42_INTERNAL_74baebc0_11_binbca...` |
| `mod_008` | `ea07817e6ed8e965` | 7.8 | `sm_61` | 0 | 2 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (2/2)` | `_Z15op_clamp_kernelI6__halfEvPKT_PS1_S1_S1_j5uint3S5_S5_jjjjjj` |
| `mod_009` | `5ff201fbdbd76397` | 7.8 | `sm_61` | 0 | 3 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (3/3)` | `_Z16col2im_1d_kernelIfEvPKT_PS0_i5uint3iiiiii` |
| `mod_010` | `a200f301b2d2975f` | 7.8 | `sm_61` | 0 | 28 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (28/28)` | `_Z11concat_contIhLi0EEvPKT_S2_PS0_llllll` |
| `mod_011` | `1ed224729557ffc5` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z24conv_transpose_1d_kerneliiiiiiiiiiiiiiiiPKfS0_Pf` |
| `mod_012` | `7e795768bd9da5de` | 7.8 | `sm_61` | 0 | 4 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (4/4)` | `_Z16conv2d_dw_kernelI6__half11whcn_layoutEvPKfPKT_Pfiiiiiiiii...` |
| `mod_013` | `af577072a823f356` | 7.8 | `sm_61` | 0 | 2 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (2/2)` | `_Z23conv2d_transpose_kernelI6__halfEvPKfPKT_Pfiiiiiiiiii` |
| `mod_014` | `976affc93f7aa0b7` | 7.8 | `sm_61` | 0 | 10 | 18 | 0 | 1 | `PASS` | `PASS` | `PASS (10/10)` | `_Z14conv2d_pad_f16PKfP6__halfiiiiiii` |
| `mod_015` | `af076c3683fb9330` | 7.8 | `sm_61` | 0 | 12 | 16 | 0 | 1 | `PASS` | `PASS` | `PASS (12/12)` | `_Z14conv3d_pad_f16PKfP6__halfiiiiiiiiii` |
| `mod_016` | `9c1a23201deb348d` | 7.8 | `sm_61` | 0 | 95 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (95/95)` | `_Z25dequantize_block_q8_0_f16ILb0EEvPKvP6__halfl` |
| `mod_017` | `1a018417911bc94b` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z11count_equalIiEvPKT_S2_Plll` |
| `mod_018` | `ee93af22820da030` | 7.8 | `sm_61` | 0 | 48 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (48/48)` | `_Z9cpy_f32_qIXadL_ZN36_INTERNAL_442f622b_6_cpy_cu_bfba63e217c...` |
| `mod_019` | `941bde1fef2f7b70` | 7.8 | `sm_61` | 0 | 4 | 12 | 1 | 0 | `PASS` | `PASS` | `PASS (4/4)` | `_Z22cross_entropy_loss_f32ILb1EEvPKfS1_Pfii` |
| `mod_020` | `c024c81fd958f4c7` | 7.8 | `sm_61` | 0 | 5 | 23 | 1 | 0 | `PASS` | `PASS` | `PASS (5/5)` | `_Z17cumsum_cub_kernelIfLi256EEvPKT_PS0_llllllllll` |
| `mod_021` | `15509446197de5d3` | 7.8 | `sm_61` | 0 | 2 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (2/2)` | `_Z11diag_kernelIfEvPT_PKS0_lllll` |
| `mod_022` | `47e35eb996722173` | 7.8 | `sm_61` | 0 | 7 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (7/7)` | `_Z16dsv4_hc_comb_f32PKfS0_S0_Pfllllllllfi` |
| `mod_023` | `d60061350bee7034` | 7.8 | `sm_61` | 0 | 0 | 12 | 0 | 0 | `PASS` | `EMPTY_0_ENTRY` | `EMPTY_0_ENTRY` | `(no .entry kernels)` |
| `mod_024` | `b60ac9d98216513b` | 7.8 | `sm_61` | 0 | 41 | 31 | 1 | 1 | `PASS` | `PASS` | `PASS (41/41)` | `_Z33flash_attn_mask_to_sparse_indicesILi8ELb1EEvPK6__halfPiS3...` |
| `mod_025` | `04d76c0d5867f600` | 7.8 | `sm_61` | 0 | 2 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (2/2)` | `_Z11fill_kernelIfEvPT_lS0_` |
| `mod_026` | `4dcfc872ed279246` | 7.8 | `sm_61` | 0 | 3 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (3/3)` | `_Z17fp8_amax_partials11fp8_abs_srclPf` |
| `mod_027` | `ae7c458d803ff545` | 7.8 | `sm_61` | 0 | 16 | 20 | 0 | 0 | `PASS` | `PASS` | `PASS (16/16)` | `_Z9fwht_cudaILi64EfEvPKT0_Pflf` |
| `mod_028` | `e0a66b8263b035ca` | 7.8 | `sm_61` | 0 | 3 | 18 | 0 | 1 | `PASS` | `PASS` | `PASS (3/3)` | `_ZN29ggml_cuda_gated_delta_net_mma10gdn_singleILi16ELi32ELi2E...` |
| `mod_029` | `053d97b72df01aa2` | 7.8 | `sm_61` | 0 | 24 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (24/24)` | `_Z20gated_delta_net_cudaILi16ELb0ELb0ELb1ELi4EEvPKfS1_S1_S1_S...` |
| `mod_030` | `fa0cd9814a6aaa45` | 7.8 | `sm_61` | 0 | 113 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (113/113)` | `_Z21k_get_rows_back_floatIffEvPKT_PKiPT0_lll` |
| `mod_031` | `62044851e1debaf3` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z22k_compute_batched_ptrsPKvS0_PcPS0_PPvlllmmmmmmll` |
| `mod_032` | `c0214cfd9826d70b` | 7.8 | `sm_61` | 0 | 2 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (2/2)` | `_Z21gated_linear_attn_f32ILi64EEviiiifPKfS1_S1_S1_S1_Pf` |
| `mod_033` | `c034d036eed36f62` | 7.8 | `sm_61` | 0 | 4 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (4/4)` | `_Z13im2col_kernelI6__halfEvPKfPT_llllllllllllliiiiii` |
| `mod_034` | `2406b636c79cfe9f` | 7.8 | `sm_61` | 0 | 44 | 16 | 0 | 1 | `PASS` | `PASS` | `PASS (44/44)` | `_Z28lightning_indexer_kernel_mmaILi4ELi32ELl128ELl64EL9ggml_t...` |
| `mod_035` | `e3b38faa7e77eae5` | 7.8 | `sm_61` | 0 | 7 | 23 | 0 | 0 | `PASS` | `PASS` | `PASS (7/7)` | `_Z15divide_by_countIfEvPT_m` |
| `mod_036` | `d60061350bee7034` | 7.8 | `sm_61` | 0 | 0 | 12 | 0 | 0 | `PASS` | `EMPTY_0_ENTRY` | `EMPTY_0_ENTRY` | `(no .entry kernels)` |
| `mod_037` | `8515c4460ac05668` | 7.8 | `sm_61` | 0 | 8 | 12 | 1 | 0 | `PASS` | `PASS` | `PASS (8/8)` | `_Z13mm_ids_helperILi2EEvPKiPiS2_P25ggml_cuda_mm_id_tile_speci...` |
| `mod_038` | `a3e50d2f3f7175cb` | 7.8 | `sm_61` | 0 | 38 | 53 | 0 | 1 | `PASS` | `PASS` | `PASS (38/38)` | `_Z13mul_mat_q_fewIL9ggml_type8ELi1ELi1ELb1EEvPKcPK4int4Pfiiil...` |
| `mod_039` | `d60061350bee7034` | 7.8 | `sm_61` | 0 | 0 | 12 | 0 | 0 | `PASS` | `EMPTY_0_ENTRY` | `EMPTY_0_ENTRY` | `(no .entry kernels)` |
| `mod_040` | `1c02fdb33ecb19b4` | 7.8 | `sm_61` | 0 | 440 | 12 | 1 | 0 | `PASS` | `PASS` | `PASS (440/440)` | `_Z13mul_mat_vec_fIffLi1ELi32ELb1ELb1EEvPKT_PKfPKi31ggml_cuda_...` |
| `mod_041` | `dd56dae78bec6ab9` | 7.8 | `sm_61` | 0 | 317 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (317/317)` | `_Z17mul_mat_vec_q_moeIL9ggml_type41ELi2ELb1EEvPKvS2_PKi31ggml...` |
| `mod_042` | `68b1742f1f415645` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z26moe_weighted_reduction_f32PKfS0_S0_Pfli` |
| `mod_043` | `220c05d2d02b0c7d` | 7.8 | `sm_61` | 0 | 79 | 12 | 2 | 0 | `PASS` | `PASS` | `PASS (79/79)` | `_Z14group_norm_f32ILi32EEvPKfPfiif` |
| `mod_044` | `dd95e980bbc5bbaf` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z18opt_step_adamw_f32PfPKfS_S_S1_l` |
| `mod_045` | `d13a7a3dc5530763` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z16opt_step_sgd_f32PfPKfS1_l` |
| `mod_046` | `fc1b35939e41337c` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z23k_compute_out_prod_ptrsPKfS0_PfPS0_S2_PS1_llllmmmmmm` |
| `mod_047` | `cdbd35b7321d5658` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z7pad_f32PKfmmmmPfiiiiiiiiiiiib` |
| `mod_048` | `5ab609fdf6f6b470` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z25pad_reflect_1d_kernel_f32PKvPvll5uint3lllllllllliij` |
| `mod_049` | `695c4e7fb5d779f5` | 7.8 | `sm_61` | 0 | 3 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (3/3)` | `_Z18pool1d_nchw_kerneliiiiiiPKfPf12ggml_op_pool` |
| `mod_050` | `8a75e8ad3d09c91c` | 7.8 | `sm_61` | 0 | 2 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (2/2)` | `_Z23pool2d_nchw_kernel_warpIffEviiiiiiiiiiiPKT_PT0_12ggml_op_...` |
| `mod_051` | `578774458af47a83` | 7.8 | `sm_61` | 0 | 17 | 19 | 1 | 1 | `PASS` | `PASS` | `PASS (17/17)` | `_Z13quantize_q8_1PKfPvlllllj5uint3` |
| `mod_052` | `e22bc4174d8a6a1f` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z13roll_f32_cudaPKfPflllllllliiii` |
| `mod_053` | `33cab59fee645c5b` | 7.8 | `sm_61` | 0 | 92 | 12 | 1 | 0 | `PASS` | `PASS` | `PASS (92/92)` | `_Z9rope_neoxILb1ELb0EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_cor...` |
| `mod_054` | `71bc6087e570b418` | 7.8 | `sm_61` | 0 | 2 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (2/2)` | `_Z9scale_f32I13__nv_bfloat16EvPKT_PS1_ffj5uint3S5_S5_jjjjjj` |
| `mod_055` | `f896667cb90a0f95` | 7.8 | `sm_61` | 0 | 42 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (42/42)` | `_Z10k_set_rowsI6__halfiS0_EvPKT_PKT0_PT1_llllllllllllll5uint3...` |
| `mod_056` | `d60061350bee7034` | 7.8 | `sm_61` | 0 | 0 | 12 | 0 | 0 | `PASS` | `EMPTY_0_ENTRY` | `EMPTY_0_ENTRY` | `(no .entry kernels)` |
| `mod_057` | `6b45dd6b6f3aa1cb` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z8sleep_nsm` |
| `mod_058` | `c00d49d076a8771a` | 7.8 | `sm_61` | 0 | 3 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (3/3)` | `_Z12snake_kernelIfEvPKT_PKfS4_PS0_i5uint3` |
| `mod_059` | `a4306c44b0a9000b` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z11softcap_f32PKfPfffi` |
| `mod_060` | `3aa11067f9cd6de3` | 7.8 | `sm_61` | 0 | 28 | 13 | 1 | 0 | `PASS` | `PASS` | `PASS (28/28)` | `_Z17soft_max_back_f32PKfS0_Pfif` |
| `mod_061` | `6ed72eae899fc57d` | 7.8 | `sm_61` | 0 | 12 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (12/12)` | `_Z18get_batch_pointersPKfPfPS0_PS1_llmmmm` |
| `mod_062` | `f862c17b3fd33fca` | 7.8 | `sm_61` | 0 | 28 | 12 | 1 | 0 | `PASS` | `PASS` | `PASS (28/28)` | `_Z12ssm_conv_f32ILb1ELm128ELm2EEvPKfS1_S1_iiiiPfiiil` |
| `mod_063` | `3c797771e663396c` | 7.8 | `sm_61` | 0 | 18 | 23 | 0 | 0 | `PASS` | `PASS` | `PASS (18/18)` | `_Z18ssm_scan_f32_groupILi2ELi64EEvPKfS1_S1_S1_S1_S1_PKiPfiiii...` |
| `mod_064` | `9820d03d6dc33739` | 7.8 | `sm_61` | 0 | 4 | 23 | 0 | 0 | `PASS` | `PASS` | `PASS (4/4)` | `_ZN3cub11EmptyKernelIvEEvv` |
| `mod_065` | `f4287d5dd8d92794` | 7.8 | `sm_61` | 0 | 2 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (2/2)` | `_Z15reduce_rows_f32ILb0EEvPKfPfi` |
| `mod_066` | `d4f2430a6eac4511` | 7.8 | `sm_61` | 0 | 2 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (2/2)` | `_Z17top_k_mask_kernelI6__halfEvPKT_PKiPKfS5_S5_PS1_llllllllll...` |
| `mod_067` | `31b4b9692e166848` | 7.8 | `sm_61` | 0 | 5 | 23 | 0 | 0 | `PASS` | `PASS` | `PASS (5/5)` | `_Z16top_k_radix_initP17top_k_radix_stateii` |
| `mod_068` | `0c8b93a4c3260cb3` | 7.8 | `sm_61` | 0 | 26 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (26/26)` | `_Z13topk_moe_cudaILi1ELb1EEvPKfPfPiS2_iiff15topk_moe_config` |
| `mod_069` | `593ba47209bea376` | 7.8 | `sm_61` | 0 | 12 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (12/12)` | `_Z10tri_kernelIfLb1ELi0EEvPKT_PS0_llllllllllll` |
| `mod_070` | `ea2b70c9c0f3fc0a` | 7.8 | `sm_61` | 0 | 1 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (1/1)` | `_Z22timestep_embedding_f32PKfPfiii` |
| `mod_071` | `fd24818b9eb5a374` | 7.8 | `sm_61` | 0 | 189 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (189/189)` | `_Z15unary_op_kernelIXadL_ZN38_INTERNAL_3ab41db3_8_unary_cu_eb...` |
| `mod_072` | `8eacc3363a240b0e` | 7.8 | `sm_61` | 0 | 4 | 13 | 0 | 0 | `PASS` | `PASS` | `PASS (4/4)` | `_Z11upscale_f32PKfPfiiiiiiiiffff` |
| `mod_073` | `619fe5a91f61de35` | 7.8 | `sm_61` | 0 | 5 | 12 | 0 | 0 | `PASS` | `PASS` | `PASS (5/5)` | `_Z12rwkv_wkv_f32ILi64EEviiiiPKfS1_S1_S1_S1_S1_Pf` |
| `mod_074` | `6c3049bf7aa0e48f` | 7.8 | `sm_61` | 0 | 75 | 32 | 1 | 1 | `PASS` | `PASS` | `PASS (75/75)` | `_Z15flash_attn_tileILi112ELi112ELi4ELi8ELb0EEvPKcS1_S1_S1_S1_...` |
| `mod_075` | `80ecefd7135f608f` | 7.8 | `sm_61` | 0 | 75 | 12 | 1 | 0 | `PASS` | `PASS` | `PASS (75/75)` | `_Z15flash_attn_tileILi128ELi128ELi4ELi8ELb0EEvPKcS1_S1_S1_S1_...` |
| `mod_076` | `bb469a65b265c6b1` | 7.8 | `sm_61` | 0 | 24 | 12 | 1 | 0 | `PASS` | `PASS` | `PASS (24/24)` | `_Z15flash_attn_tileILi192ELi128ELi2ELi16ELb0EEvPKcS1_S1_S1_S1...` |
| `mod_077` | `995551b6c782c6d8` | 7.8 | `sm_61` | 0 | 75 | 12 | 1 | 0 | `PASS` | `PASS` | `PASS (75/75)` | `_Z15flash_attn_tileILi256ELi256ELi4ELi8ELb0EEvPKcS1_S1_S1_S1_...` |
| `mod_078` | `ee7d7fce76bcf54a` | 7.8 | `sm_61` | 0 | 6 | 12 | 1 | 0 | `PASS` | `PASS` | `PASS (6/6)` | `_Z15flash_attn_tileILi320ELi256ELi1ELi16ELb0EEvPKcS1_S1_S1_S1...` |
| `mod_079` | `07292e066823739c` | 7.8 | `sm_61` | 0 | 75 | 32 | 1 | 1 | `PASS` | `PASS` | `PASS (75/75)` | `_Z15flash_attn_tileILi40ELi40ELi4ELi8ELb0EEvPKcS1_S1_S1_S1_PK...` |
| `mod_080` | `86dcfbe997a59149` | 7.8 | `sm_61` | 0 | 41 | 12 | 1 | 0 | `PASS` | `PASS` | `PASS (41/41)` | `_Z15flash_attn_tileILi512ELi512ELi2ELi8ELb0EEvPKcS1_S1_S1_S1_...` |
| `mod_081` | `884e2122aa9f75af` | 7.8 | `sm_61` | 0 | 20 | 12 | 1 | 0 | `PASS` | `PASS` | `PASS (20/20)` | `_Z15flash_attn_tileILi576ELi512ELi1ELi16ELb0EEvPKcS1_S1_S1_S1...` |
| `mod_082` | `d959b6662c6aae38` | 7.8 | `sm_61` | 0 | 75 | 32 | 1 | 1 | `PASS` | `PASS` | `PASS (75/75)` | `_Z15flash_attn_tileILi64ELi64ELi4ELi8ELb0EEvPKcS1_S1_S1_S1_PK...` |
| `mod_083` | `e82a5724f3fdec7e` | 7.8 | `sm_61` | 0 | 75 | 32 | 1 | 1 | `PASS` | `PASS` | `PASS (75/75)` | `_Z15flash_attn_tileILi72ELi72ELi4ELi8ELb0EEvPKcS1_S1_S1_S1_PK...` |
| `mod_084` | `d1b757d5036aeb96` | 7.8 | `sm_61` | 0 | 75 | 32 | 1 | 1 | `PASS` | `PASS` | `PASS (75/75)` | `_Z15flash_attn_tileILi80ELi80ELi4ELi8ELb0EEvPKcS1_S1_S1_S1_PK...` |
| `mod_085` | `216ff0cae2eb12a0` | 7.8 | `sm_61` | 0 | 75 | 32 | 1 | 1 | `PASS` | `PASS` | `PASS (75/75)` | `_Z15flash_attn_tileILi96ELi96ELi4ELi8ELb0EEvPKcS1_S1_S1_S1_PK...` |
| `mod_086` | `6067d699d3ecc13f` | 7.8 | `sm_61` | 0 | 12 | 20 | 1 | 1 | `PASS` | `PASS` | `PASS (12/12)` | `_Z18flash_attn_ext_f16ILi576ELi512ELi1ELi16ELb0ELb1ELb1EEvPKc...` |
| `mod_087` | `43dc43443dbb375c` | 7.8 | `sm_61` | 0 | 11 | 19 | 1 | 1 | `PASS` | `PASS` | `PASS (11/11)` | `_Z18flash_attn_ext_f16ILi320ELi256ELi1ELi32ELb0ELb0ELb0EEvPKc...` |
| `mod_088` | `da7cb91b80bc2bfb` | 7.8 | `sm_61` | 0 | 50 | 37 | 1 | 1 | `PASS` | `PASS` | `PASS (50/50)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi1ELi8ELb0ELb0ELb0EEvPKcS1_...` |
| `mod_089` | `f9731fb3e427df3c` | 7.8 | `sm_61` | 0 | 41 | 31 | 1 | 1 | `PASS` | `PASS` | `PASS (41/41)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi16ELi1ELb0ELb0ELb0EEvPKcS1...` |
| `mod_090` | `9c04571ac43e588c` | 7.8 | `sm_61` | 0 | 46 | 33 | 1 | 1 | `PASS` | `PASS` | `PASS (46/46)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi16ELi2ELb0ELb0ELb0EEvPKcS1...` |
| `mod_091` | `378439dd191d90b0` | 7.8 | `sm_61` | 0 | 48 | 35 | 1 | 1 | `PASS` | `PASS` | `PASS (48/48)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi16ELi4ELb0ELb0ELb0EEvPKcS1...` |
| `mod_092` | `ed86809c8a12b854` | 7.8 | `sm_61` | 0 | 11 | 19 | 1 | 1 | `PASS` | `PASS` | `PASS (11/11)` | `_Z18flash_attn_ext_f16ILi576ELi512ELi2ELi16ELb0ELb1ELb0EEvPKc...` |
| `mod_093` | `f7b94aeec79bd2e8` | 7.8 | `sm_61` | 0 | 11 | 19 | 1 | 1 | `PASS` | `PASS` | `PASS (11/11)` | `_Z18flash_attn_ext_f16ILi320ELi256ELi2ELi32ELb0ELb0ELb0EEvPKc...` |
| `mod_094` | `0324649ac9b08e6b` | 7.8 | `sm_61` | 0 | 48 | 35 | 1 | 1 | `PASS` | `PASS` | `PASS (48/48)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi2ELi4ELb0ELb0ELb0EEvPKcS1_...` |
| `mod_095` | `6102c93a8afe4762` | 7.8 | `sm_61` | 0 | 48 | 35 | 1 | 1 | `PASS` | `PASS` | `PASS (48/48)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi2ELi8ELb0ELb0ELb0EEvPKcS1_...` |
| `mod_096` | `538947dc435a94ab` | 7.8 | `sm_61` | 0 | 41 | 31 | 1 | 1 | `PASS` | `PASS` | `PASS (41/41)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi32ELi1ELb0ELb0ELb0EEvPKcS1...` |
| `mod_097` | `863b22fe47b0a7d6` | 7.8 | `sm_61` | 0 | 46 | 33 | 1 | 1 | `PASS` | `PASS` | `PASS (46/46)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi32ELi2ELb0ELb0ELb0EEvPKcS1...` |
| `mod_098` | `de873d162ed1d717` | 7.8 | `sm_61` | 0 | 11 | 19 | 1 | 1 | `PASS` | `PASS` | `PASS (11/11)` | `_Z18flash_attn_ext_f16ILi576ELi512ELi4ELi16ELb0ELb1ELb0EEvPKc...` |
| `mod_099` | `8d6b5f30ebeb247b` | 7.8 | `sm_61` | 0 | 46 | 33 | 1 | 1 | `PASS` | `PASS` | `PASS (46/46)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi4ELi2ELb0ELb0ELb0EEvPKcS1_...` |
| `mod_100` | `48699526385288ee` | 7.8 | `sm_61` | 0 | 48 | 35 | 1 | 1 | `PASS` | `PASS` | `PASS (48/48)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi4ELi4ELb0ELb0ELb0EEvPKcS1_...` |
| `mod_101` | `3faf2b9669634af4` | 7.8 | `sm_61` | 0 | 48 | 35 | 1 | 1 | `PASS` | `PASS` | `PASS (48/48)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi4ELi8ELb0ELb0ELb0EEvPKcS1_...` |
| `mod_102` | `be242bbabec1a018` | 7.8 | `sm_61` | 0 | 41 | 31 | 1 | 1 | `PASS` | `PASS` | `PASS (41/41)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi64ELi1ELb0ELb0ELb0EEvPKcS1...` |
| `mod_103` | `cc7d926bcc0f53ba` | 7.8 | `sm_61` | 0 | 41 | 31 | 1 | 1 | `PASS` | `PASS` | `PASS (41/41)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi8ELi1ELb0ELb0ELb0EEvPKcS1_...` |
| `mod_104` | `83cba719d44031f5` | 7.8 | `sm_61` | 0 | 46 | 33 | 1 | 1 | `PASS` | `PASS` | `PASS (46/46)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi8ELi2ELb0ELb0ELb0EEvPKcS1_...` |
| `mod_105` | `fdbadccb3066e216` | 7.8 | `sm_61` | 0 | 48 | 35 | 1 | 1 | `PASS` | `PASS` | `PASS (48/48)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi8ELi4ELb0ELb0ELb0EEvPKcS1_...` |
| `mod_106` | `dc9eabaebba3c9b8` | 7.8 | `sm_61` | 0 | 49 | 36 | 1 | 1 | `PASS` | `PASS` | `PASS (49/49)` | `_Z18flash_attn_ext_f16ILi40ELi40ELi8ELi8ELb0ELb0ELb0EEvPKcS1_...` |
| `mod_107` | `3468a595ec98d0a0` | 7.8 | `sm_61` | 0 | 96 | 57 | 2 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z9mul_mat_qIL9ggml_type19ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_108` | `304a017ef39cb2c2` | 7.8 | `sm_61` | 0 | 96 | 57 | 2 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z9mul_mat_qIL9ggml_type22ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_109` | `b4e3e6ba281473e0` | 7.8 | `sm_61` | 0 | 96 | 57 | 2 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z9mul_mat_qIL9ggml_type17ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_110` | `2a08728e5bf923cb` | 7.8 | `sm_61` | 0 | 96 | 57 | 2 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z9mul_mat_qIL9ggml_type16ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_111` | `ab6aebfc97f2b697` | 7.8 | `sm_61` | 0 | 96 | 57 | 2 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z9mul_mat_qIL9ggml_type21ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_112` | `9d941225b826dbdc` | 7.8 | `sm_61` | 0 | 96 | 57 | 2 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z9mul_mat_qIL9ggml_type18ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_113` | `44aee0ad9f93cdf3` | 7.8 | `sm_61` | 0 | 96 | 57 | 2 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z9mul_mat_qIL9ggml_type20ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_114` | `85f1b05b50147193` | 7.8 | `sm_61` | 0 | 128 | 89 | 2 | 1 | `PASS` | `PASS` | `PASS (128/128)` | `_Z9mul_mat_qIL9ggml_type23ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_115` | `ac354242efb72511` | 7.8 | `sm_61` | 0 | 192 | 99 | 2 | 1 | `PASS` | `PASS` | `PASS (192/192)` | `_Z9mul_mat_qIL9ggml_type39ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_116` | `ad477143f6e6ef53` | 7.8 | `sm_61` | 0 | 256 | 163 | 2 | 1 | `PASS` | `PASS` | `PASS (256/256)` | `_Z9mul_mat_qIL9ggml_type40ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_117` | `539dffb38a98d2d7` | 7.8 | `sm_61` | 0 | 96 | 57 | 2 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z9mul_mat_qIL9ggml_type41ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_118` | `bc0aa9fc625343b7` | 7.8 | `sm_61` | 0 | 96 | 57 | 2 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z9mul_mat_qIL9ggml_type42ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_119` | `5b4a9252d43030a0` | 7.8 | `sm_61` | 0 | 96 | 57 | 2 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z9mul_mat_qIL9ggml_type10ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_120` | `e08b46ac230f8e42` | 7.8 | `sm_61` | 0 | 96 | 57 | 2 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z9mul_mat_qIL9ggml_type11ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_121` | `88f014a9d0793650` | 7.8 | `sm_61` | 0 | 96 | 57 | 2 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z9mul_mat_qIL9ggml_type2ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPKc...` |
| `mod_122` | `3d44dc0beda87a67` | 7.8 | `sm_61` | 0 | 96 | 57 | 2 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z9mul_mat_qIL9ggml_type3ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPKc...` |
| `mod_123` | `75a7b80d51c63d84` | 7.8 | `sm_61` | 0 | 128 | 89 | 2 | 1 | `PASS` | `PASS` | `PASS (128/128)` | `_Z9mul_mat_qIL9ggml_type12ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_124` | `eafe259eb911eaaf` | 7.8 | `sm_61` | 0 | 96 | 57 | 2 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z9mul_mat_qIL9ggml_type6ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPKc...` |
| `mod_125` | `3d2fbe7f79df711a` | 7.8 | `sm_61` | 0 | 96 | 57 | 2 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z9mul_mat_qIL9ggml_type7ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPKc...` |
| `mod_126` | `3869803b3dbfb3c1` | 7.8 | `sm_61` | 0 | 128 | 89 | 2 | 1 | `PASS` | `PASS` | `PASS (128/128)` | `_Z9mul_mat_qIL9ggml_type13ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_127` | `fefe8ed4246b01bd` | 7.8 | `sm_61` | 0 | 128 | 89 | 2 | 1 | `PASS` | `PASS` | `PASS (128/128)` | `_Z9mul_mat_qIL9ggml_type14ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPK...` |
| `mod_128` | `4772ee9eb6fd857e` | 7.8 | `sm_61` | 0 | 128 | 89 | 2 | 1 | `PASS` | `PASS` | `PASS (128/128)` | `_Z9mul_mat_qIL9ggml_type8ELi8ELb1EL9ggml_prec30ELb0ELb0EEvPKc...` |
| `mod_129` | `cd1aae8dad5f2ee7` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi1ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda_...` |
| `mod_130` | `fbd483eabb41b5f9` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi10ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda...` |
| `mod_131` | `c6025dbd62f44d2f` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi11ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda...` |
| `mod_132` | `2844a0b4ee0d09f5` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi12ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda...` |
| `mod_133` | `a56882e96f0d2f91` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi13ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda...` |
| `mod_134` | `d55f074dbe3d24f0` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi14ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda...` |
| `mod_135` | `a840fc78ceb76f4e` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi15ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda...` |
| `mod_136` | `a471b46ddd5675f9` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi16ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda...` |
| `mod_137` | `ffabce78ecf0762c` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi2ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda_...` |
| `mod_138` | `b938c6cf0bdcb400` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi3ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda_...` |
| `mod_139` | `d21e651a4e621aef` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi4ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda_...` |
| `mod_140` | `f6aa549d56f906ef` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi5ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda_...` |
| `mod_141` | `52a1f07be7039f30` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi6ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda_...` |
| `mod_142` | `aad1aae828e9a116` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi7ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda_...` |
| `mod_143` | `dfea1789a1fd6b18` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi8ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda_...` |
| `mod_144` | `6a664db059c896a8` | 7.8 | `sm_61` | 0 | 96 | 111 | 0 | 1 | `PASS` | `PASS` | `PASS (96/96)` | `_Z13mul_mat_f_idsIfLi32ELi9ELi1EEvPKT_PKfPKiS6_PK25ggml_cuda_...` |
| `mod_145` | `41aa0e115c96d3f6` | 7.8 | `sm_61` | 0 | 29 | 17 | 1 | 1 | `PASS` | `PASS` | `PASS (29/29)` | `_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS...` |
| `mod_146` | `6d45edd7c89a578d` | 7.8 | `sm_61` | 0 | 29 | 17 | 1 | 1 | `PASS` | `PASS` | `PASS (29/29)` | `_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type2ELS0_2ELb0EEvPKcS...` |
| `mod_147` | `1d51b45acdc51d82` | 7.8 | `sm_61` | 0 | 29 | 17 | 1 | 1 | `PASS` | `PASS` | `PASS (29/29)` | `_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type8ELS0_8ELb0EEvPKcS...` |
| `mod_148` | `ddbcce2727866c7e` | 7.8 | `sm_61` | 0 | 29 | 17 | 1 | 1 | `PASS` | `PASS` | `PASS (29/29)` | `_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type30ELS0_30ELb0EEvPK...` |
| `mod_149` | `bece00d5890e9a16` | 7.8 | `sm_61` | 0 | 29 | 17 | 1 | 1 | `PASS` | `PASS` | `PASS (29/29)` | `_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type43ELS0_43ELb0EEvPK...` |
