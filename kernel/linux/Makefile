KDIR ?= /lib/modules/$(shell uname -r)/build
PWD := $(shell pwd)
REPO_ROOT := $(abspath $(PWD)/../..)
RUST_LIB := $(REPO_ROOT)/target/kmod/release/libamdrive_kmod.a
KMOD_RUSTFLAGS := -C code-model=kernel -C relocation-model=static -C no-redzone=y -C panic=abort -C force-unwind-tables=no -C opt-level=2 -C embed-bitcode=no -C target-feature=-mmx,-sse,-sse2,-sse3,-ssse3,-sse4.1,-sse4.2,-avx,-avx2

.PHONY: all rust-obj modules clean

all: modules

rust-obj:
	CARGO_TARGET_DIR=$(REPO_ROOT)/target/kmod \
	RUSTFLAGS="$(KMOD_RUSTFLAGS)" \
	cargo rustc \
		--manifest-path $(REPO_ROOT)/Cargo.toml \
		-p amdrive-kmod \
		--release \
		--features kernel-panic-handler \
		--crate-type=staticlib
	ld -r --gc-sections \
		-u amdrive_rust_classify_polaris10 \
		-u amdrive_rust_encode_gmc8_pte \
		-u amdrive_rust_validate_polaris_va \
		-u amdrive_rust_wavefronts_per_block \
		-u amdrive_rust_validate_compute_ib \
		-u amdrive_rust_validate_sdma_v3_ib \
		-u amdrive_rust_decode_ih_iv \
		-u amdrive_rust_decode_gmc8_fault_status \
		-u amdrive_rust_validate_ucode_common_hdr \
		-u amdrive_rust_recovery_self_test \
		-u amdrive_rust_device_lifecycle_self_test \
		-u amdrive_rust_bo_sync_self_test \
		-u amdrive_rust_queue_lifecycle_self_test \
		$(RUST_LIB) \
		-o $(PWD)/amdrive_kmod_rust.o_shipped
	objcopy --remove-section=.llvmbc --remove-section=.llvmcmd --remove-section=.eh_frame \
		$(PWD)/amdrive_kmod_rust.o_shipped
	rm -f $(PWD)/amdrive_kmod_rust.o $(PWD)/amdrive.o

modules: rust-obj
	$(MAKE) -C $(KDIR) M=$(PWD) modules

clean:
	$(MAKE) -C $(KDIR) M=$(PWD) clean
	rm -f $(PWD)/amdrive_kmod_rust.o $(PWD)/amdrive_kmod_rust.o_shipped $(PWD)/.amdrive_kmod_rust.o.cmd
