#![no_std]
#![allow(clippy::missing_safety_doc)]

//! `#![no_std]` Rust Kernel Core for `amdrive.ko` (Phase 4 Offline Kernel Integration).
//!
//! Exports C-ABI entry points called by the minimal Linux Kbuild shim
//! (`kernel/linux/amdrive_shim.c`), keeping all Polaris 10 (`gfx803`) PCI
//! classification, 40-bit GMC v8 PTE encoding, VA range validation, wave64
//! sizing, and PM4 IB validation logic 100% in Rust.

use amdrive_core::device::AMD_PCI_VENDOR_ID;
use amdrive_core::{DeviceCapabilities, DriverError, GpuArchitecture, IsaTarget};
use amdrive_core::{GpuVa, PciId, PhysAddr};
use amdrive_polaris::PolarisHal;
use amdrive_polaris::bo::{BoPlacement, BoTable};
use amdrive_polaris::fence::FenceTimeline;
use amdrive_polaris::gpuvm::Gmc8GpuVm;
use amdrive_polaris::ih::{
    VISLANDS30_IV_SRCID_CP_EOP, VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT,
    VISLANDS30_IV_SRCID_SDMA_TRAP, decode_vi_ih_iv,
};
use amdrive_polaris::lifecycle::{
    BringupFaultInjection, DeviceLifecycleState, IpBlockStatus, PolarisDeviceConfig,
    PolarisDeviceController, PolarisUcodeSet,
};
use amdrive_polaris::mmio::{
    BIF_FB_EN_READ_MASK, BIF_FB_EN_WRITE_MASK, Gmc8FaultAccess, MM_BIF_FB_EN,
    MM_VM_INVALIDATE_RESPONSE, MockMmioBus, decode_gmc8_fault_status,
};
use amdrive_polaris::pci::{PolarisVariant, classify_polaris10};
use amdrive_polaris::pm4_validator::validate_polaris_compute_ib;
use amdrive_polaris::queue::{
    PolarisQueueManager, QueueEngine, QueueFaultReason, QueueIrqOutcome, QueueState,
};
use amdrive_polaris::recovery::{RecoveryController, RecoveryEvent, RecoveryState};
use amdrive_polaris::ring::PolarisRingKind;
use amdrive_polaris::scheduler::ContextPriority;
use amdrive_polaris::sdma::validate_sdma_v3_ib;
use amdrive_polaris::sync::{SyncTimelineTable, TimelinePoint};
use amdrive_polaris::ucode::{crc32_ieee, parse_and_validate_common_header};
use amdrive_polaris::vm::{
    GPU_PAGE_SIZE, POLARIS_MAX_VA_BITS, PteFlags, encode_pte, validate_va_range,
};

#[cfg(all(not(test), feature = "kernel-panic-handler"))]
#[panic_handler]
fn amdrive_kernel_panic(_info: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

#[cfg(all(not(test), feature = "kernel-panic-handler"))]
#[unsafe(no_mangle)]
pub extern "C" fn rust_eh_personality() {}

/// Classifies a PCI device against verified AMD Polaris 10 / 20 (`gfx803`) IDs
/// including the `0x67FF` revision gate.
///
/// Returns:
/// - `1`: Polaris 10 (`0x67DF` — RX 480/580/590)
/// - `2`: Polaris 20 XL / RX 590 GME (`0x6FDF`)
/// - `3`: Polaris 11/10 revision-gated variant (`0x67FF`)
/// - `0`: Not a supported Polaris 10 (`gfx803`) device
#[unsafe(no_mangle)]
pub extern "C" fn amdrive_rust_classify_polaris10(
    vendor_id: u16,
    device_id: u16,
    revision_id: u8,
) -> i32 {
    let pci = PciId {
        vendor_id,
        device_id,
        revision_id,
        subsystem_vendor_id: 0,
        subsystem_device_id: 0,
    };
    match classify_polaris10(pci) {
        Some(PolarisVariant::Polaris10Standard) => 1,
        Some(PolarisVariant::Polaris20XlOrRx590Gme) => 2,
        Some(PolarisVariant::Polaris10RevGated67ff) => 3,
        None => 0,
    }
}

/// Encodes a 40-bit Polaris GMC v8 Page Table Entry (`PTE`).
/// Returns `0` on invalid alignment or out-of-range physical address.
#[unsafe(no_mangle)]
pub extern "C" fn amdrive_rust_encode_gmc8_pte(
    phys_addr: u64,
    readable: u8,
    writable: u8,
    executable: u8,
    system_mem: u8,
) -> u64 {
    let mut flags = PteFlags::VALID;
    if system_mem != 0 {
        flags = flags.with(PteFlags::SYSTEM).with(PteFlags::SNOOPED);
    }
    if readable != 0 {
        flags = flags.with(PteFlags::READABLE);
    }
    if writable != 0 {
        flags = flags.with(PteFlags::WRITEABLE);
    }
    if executable != 0 {
        flags = flags.with(PteFlags::EXECUTABLE);
    }
    encode_pte(PhysAddr::new(phys_addr), flags, 0).unwrap_or_default()
}

/// Validates a 40-bit Polaris GPU virtual address range `[va, va + len)`.
/// Returns `0` on success, `-22` (`-EINVAL`) on invalid/out-of-range VA.
#[unsafe(no_mangle)]
pub extern "C" fn amdrive_rust_validate_polaris_va(va: u64, len: u64) -> i32 {
    match validate_va_range(GpuVa::new(va), len, POLARIS_MAX_VA_BITS) {
        Ok(()) => 0,
        Err(_) => -22,
    }
}

/// Computes GCN 4.0 wavefront64 count for block dimensions `(bx, by, bz)`.
/// Returns `> 0` wavefront count on success, or `-22` (`-EINVAL`) on invalid dimensions.
#[unsafe(no_mangle)]
pub extern "C" fn amdrive_rust_wavefronts_per_block(bx: u32, by: u32, bz: u32) -> i32 {
    match PolarisHal::wavefronts_per_block(bx, by, bz) {
        Ok(w) => w as i32,
        Err(_) => -22,
    }
}

/// Validates a Polaris 10 PM4 Type-3 compute dispatch Indirect Buffer offline/in-kernel.
/// Returns `0` if valid, `-22` (`-EINVAL`) on structural or hardware-invariant violation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn amdrive_rust_validate_compute_ib(words: *const u32, len: usize) -> i32 {
    if words.is_null() || len == 0 {
        return -22;
    }
    // SAFETY: Caller passes a valid readable slice of `len` `u32` PM4 DWORDs.
    let slice = unsafe { core::slice::from_raw_parts(words, len) };
    match validate_polaris_compute_ib(slice) {
        Ok(_) => 0,
        Err(_) => -22,
    }
}

/// Decodes a Polaris 10 / VI IH v3.0 4-DWORD Interrupt Vector entry into a packed status word:
/// - bits `[7:0]`   = `src_id`
/// - bits `[15:8]`  = `vmid`
/// - bits `[31:16]` = `pasid`
/// - bit  `32`      = `1` if `is_vm_fault`, else `0`
/// - bit  `33`      = `1` if `is_fence_completion`, else `0`
#[unsafe(no_mangle)]
pub extern "C" fn amdrive_rust_decode_ih_iv(dw0: u32, dw1: u32, dw2: u32, dw3: u32) -> u64 {
    let iv = decode_vi_ih_iv([dw0, dw1, dw2, dw3]);
    let mut packed = u64::from(iv.src_id) | (u64::from(iv.vmid) << 8) | (u64::from(iv.pasid) << 16);
    if iv.source.is_vm_fault() {
        packed |= 1u64 << 32;
    }
    if iv.source.is_fence_completion() {
        packed |= 1u64 << 33;
    }
    packed
}

/// Validates an AMD Polaris microcode image's `common_firmware_header` and IEEE CRC-32.
/// Returns `0` on valid header + CRC-32 match, `-22` (`-EINVAL`) on invalid/corrupted blob.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn amdrive_rust_validate_ucode_common_hdr(
    data: *const u8,
    len: usize,
) -> i32 {
    if data.is_null() || len < 32 {
        return -22;
    }
    // SAFETY: Caller supplies a valid readable slice of `len` bytes.
    let slice = unsafe { core::slice::from_raw_parts(data, len) };
    match parse_and_validate_common_header(slice) {
        Ok(_) => 0,
        Err(_) => -22,
    }
}

/// Validates a Polaris 10 SDMA v3.0 Indirect Buffer offline/in-kernel.
/// Returns `0` if valid, `-22` (`-EINVAL`) on structural, count, alignment, or 40-bit VA violation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn amdrive_rust_validate_sdma_v3_ib(words: *const u32, len: usize) -> i32 {
    if words.is_null() || len == 0 {
        return -22;
    }
    // SAFETY: Caller passes a valid readable slice of `len` `u32` SDMA v3.0 DWORDs.
    let slice = unsafe { core::slice::from_raw_parts(words, len) };
    match validate_sdma_v3_ib(slice) {
        Ok(_) => 0,
        Err(_) => -22,
    }
}

/// Decodes Polaris 10 GMC v8 `MM_VM_CONTEXT1_PROTECTION_FAULT_{ADDR,STATUS}` into a packed word:
/// - bits `[7:0]`   = `protections`
/// - bits `[16:8]`  = `memory_client_id`
/// - bits `[20:17]` = `vmid`
/// - bit  `21`      = `rw` (`1` = write, `0` = read)
/// - bit  `22`      = `atomic`
/// - bit  `23`      = `prot_valid`
/// - bit  `24`      = `prot_read`
/// - bit  `25`      = `prot_write`
/// - bit  `26`      = `prot_exec`
/// - bits `[63:32]` = `addr_reg` (4 KiB page frame number; `fault_va = (packed >> 32) << 12`)
#[unsafe(no_mangle)]
pub extern "C" fn amdrive_rust_decode_gmc8_fault_status(addr_reg: u32, status_reg: u32) -> u64 {
    let info = decode_gmc8_fault_status(addr_reg, status_reg);
    let mut packed = u64::from(info.protections)
        | (u64::from(info.memory_client_id & 0x1FF) << 8)
        | (u64::from(info.vmid & 0xF) << 17)
        | (u64::from(info.raw_addr) << 32);
    if info.rw == Gmc8FaultAccess::Write {
        packed |= 1u64 << 21;
    }
    if info.atomic {
        packed |= 1u64 << 22;
    }
    if info.prot_valid {
        packed |= 1u64 << 23;
    }
    if info.prot_read {
        packed |= 1u64 << 24;
    }
    if info.prot_write {
        packed |= 1u64 << 25;
    }
    if info.prot_exec {
        packed |= 1u64 << 26;
    }
    packed
}

/// Executes an offline self-check of the `#![no_std]` Polaris 10 VM-fault -> Reset -> VRAM-lost
/// -> Recovered state machine. Returns `0` iff all transitions and guards hold.
#[unsafe(no_mangle)]
pub extern "C" fn amdrive_rust_recovery_self_test() -> i32 {
    let mut rc = RecoveryController::new(2);
    if rc.step(RecoveryEvent::Submit { context_id: 1 }).is_err() {
        return -22;
    }
    if rc.step(RecoveryEvent::BeginExecution).is_err() {
        return -22;
    }
    if rc
        .step(RecoveryEvent::VmFault {
            src_id: 146,
            vmid: 2,
            guilty_context_id: Some(1),
        })
        .is_err()
    {
        return -22;
    }
    if rc.can_accept_submission() {
        return -22;
    }
    if rc.step(RecoveryEvent::StartReset).is_err() {
        return -22;
    }
    if rc
        .step(RecoveryEvent::ResetComplete { vram_lost: true })
        .is_err()
    {
        return -22;
    }
    if rc.vram_lost_counter() != 1 || rc.step(RecoveryEvent::VramReinitialized).is_err() {
        return -22;
    }
    match rc.step(RecoveryEvent::AcknowledgeRecovered) {
        Ok(RecoveryState::Idle) => 0,
        _ => -22,
    }
}

fn kmod_fill_synth_fw(img: &mut [u8; 320], hdr_size: u32, maj: u16, ip_maj: u16, ip_min: u16) {
    img.fill(0);
    img[0..4].copy_from_slice(&320u32.to_le_bytes());
    img[4..8].copy_from_slice(&hdr_size.to_le_bytes());
    img[8..10].copy_from_slice(&maj.to_le_bytes());
    img[12..14].copy_from_slice(&ip_maj.to_le_bytes());
    img[14..16].copy_from_slice(&ip_min.to_le_bytes());
    img[20..24].copy_from_slice(&64u32.to_le_bytes());
    img[24..28].copy_from_slice(&256u32.to_le_bytes());
    let crc = crc32_ieee(&img[32..]);
    img[28..32].copy_from_slice(&crc.to_le_bytes());
}

#[repr(transparent)]
struct KmodBssCell<T>(core::cell::UnsafeCell<T>);

// SAFETY: Access to `KMOD_LIFECYCLE_SCRATCH` and `KMOD_BO_SYNC_SCRATCH` is serialized
// by `KMOD_SELF_TEST_LOCK` (`AtomicBool::compare_exchange`) during single-threaded `amdrive_init`.
unsafe impl<T> Sync for KmodBssCell<T> {}

struct KmodLifecycleScratch {
    dev: PolarisDeviceController<32, 64, 2, 8, 8, 4, 8>,
    bus: MockMmioBus<32, 64>,
    mec_fw: [u8; 320],
    sdma_fw: [u8; 320],
    rlc_fw: [u8; 320],
}

struct KmodBoSyncScratch {
    vm: Gmc8GpuVm<2>,
    bos: BoTable<4>,
    syncs: SyncTimelineTable<4, 8>,
    sdma_fences: FenceTimeline<4>,
    mec_fences: FenceTimeline<4>,
}

struct KmodQueueScratch {
    mgr: PolarisQueueManager<8>,
    bus: MockMmioBus<32, 64>,
}

static KMOD_SELF_TEST_LOCK: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

static KMOD_LIFECYCLE_SCRATCH: KmodBssCell<KmodLifecycleScratch> =
    KmodBssCell(core::cell::UnsafeCell::new(KmodLifecycleScratch {
        dev: PolarisDeviceController::new(),
        bus: MockMmioBus::new(),
        mec_fw: [0u8; 320],
        sdma_fw: [0u8; 320],
        rlc_fw: [0u8; 320],
    }));

static KMOD_BO_SYNC_SCRATCH: KmodBssCell<KmodBoSyncScratch> =
    KmodBssCell(core::cell::UnsafeCell::new(KmodBoSyncScratch {
        vm: Gmc8GpuVm::placeholder(),
        bos: BoTable::new(),
        syncs: SyncTimelineTable::new(),
        sdma_fences: FenceTimeline::new(0),
        mec_fences: FenceTimeline::new(0),
    }));

static KMOD_QUEUE_SCRATCH: KmodBssCell<KmodQueueScratch> =
    KmodBssCell(core::cell::UnsafeCell::new(KmodQueueScratch {
        mgr: PolarisQueueManager::with_fairness_burst(2),
        bus: MockMmioBus::new(),
    }));

struct LockGuard<'a>(&'a core::sync::atomic::AtomicBool);

impl Drop for LockGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, core::sync::atomic::Ordering::Release);
    }
}

fn acquire_self_test_lock() -> Option<LockGuard<'static>> {
    if KMOD_SELF_TEST_LOCK
        .compare_exchange(
            false,
            true,
            core::sync::atomic::Ordering::Acquire,
            core::sync::atomic::Ordering::Relaxed,
        )
        .is_ok()
    {
        Some(LockGuard(&KMOD_SELF_TEST_LOCK))
    } else {
        None
    }
}

/// Exercises the `#![no_std]` Polaris 10 `PolarisDeviceController` bring-up rollback,
/// full `Unprobed -> Operational` bring-up, `Suspending -> Operational` resume, and
/// `Stopped` shutdown over `MockMmioBus` (returns `0` on full pass, `-22` otherwise).
///
/// Uses `.bss`-backed state so Linux kernel stack frame stays well below 1024 bytes.
#[unsafe(no_mangle)]
pub extern "C" fn amdrive_rust_device_lifecycle_self_test() -> i32 {
    let Some(_guard) = acquire_self_test_lock() else {
        return -22;
    };
    let caps = DeviceCapabilities {
        pci: PciId {
            vendor_id: AMD_PCI_VENDOR_ID,
            device_id: 0x6FDF,
            revision_id: 0xE7,
            subsystem_vendor_id: 0x1DA2,
            subsystem_device_id: 0xE353,
        },
        architecture: GpuArchitecture::PolarisGcn4,
        isa: IsaTarget::Gfx803,
        compute_units: 36,
        shader_engines: 4,
        simds_per_cu: 4,
        wavefront_size: 64,
        max_waves_per_simd: 10,
        lds_bytes_per_cu: 65_536,
        vram_total_bytes: 8 * 1024 * 1024 * 1024,
        vis_vram_bytes: 256 * 1024 * 1024,
        gtt_total_bytes: 16 * 1024 * 1024 * 1024,
        max_engine_clock_mhz: 1380,
        max_memory_clock_mhz: 2000,
        vm_address_bits: 40,
        page_size_bytes: 4096,
        num_cp_queues: 24,
        num_sdma_engines: 2,
    };
    let cfg = PolarisDeviceConfig {
        vmid: 2,
        pd_phys_base: PhysAddr::new(0x0000_0000_1000_0000),
        pt_pool_phys_base: PhysAddr::new(0x0000_0000_2000_0000),
        ih_ring_gpu_addr: PhysAddr::new(0x0000_0000_3000_0000),
        sdma_ring_gpu_addr: PhysAddr::new(0x0000_0000_3100_0000),
        fence_writeback_va: GpuVa::new(0x0000_0001_0080_0000),
        max_consecutive_resets: 2,
    };

    // SAFETY: Protected exclusively by `KMOD_SELF_TEST_LOCK` (`_guard`).
    let scratch = unsafe { &mut *KMOD_LIFECYCLE_SCRATCH.0.get() };
    kmod_fill_synth_fw(&mut scratch.mec_fw, 44, 1, 8, 0);
    kmod_fill_synth_fw(&mut scratch.sdma_fw, 52, 1, 3, 1);
    kmod_fill_synth_fw(&mut scratch.rlc_fw, 104, 2, 8, 0);
    let ucode = PolarisUcodeSet {
        mec_fw: &scratch.mec_fw,
        sdma_fw: &scratch.sdma_fw,
        rlc_fw: &scratch.rlc_fw,
    };
    scratch.bus.reset();
    let dev = &mut scratch.dev;
    let bus = &mut scratch.bus;
    if bus
        .seed(MM_BIF_FB_EN, BIF_FB_EN_READ_MASK | BIF_FB_EN_WRITE_MASK)
        .is_err()
        || bus.seed(MM_VM_INVALIDATE_RESPONSE, 1u32 << 2).is_err()
    {
        return -22;
    }

    // Verify rollback on failure at Sdma stage leaves clean Stopped state
    if dev
        .bring_up(caps, cfg, ucode, bus, BringupFaultInjection::FailAtSdma)
        .is_ok()
        || dev.state() != DeviceLifecycleState::Stopped
        || dev.ip_status() != IpBlockStatus::EMPTY
    {
        return -22;
    }

    // Verify full bring-up -> suspend -> resume -> register context -> shutdown
    if dev
        .bring_up(caps, cfg, ucode, bus, BringupFaultInjection::None)
        .is_err()
        || dev.state() != DeviceLifecycleState::Operational
    {
        return -22;
    }
    if dev.register_context(10, ContextPriority::Normal).is_err() {
        return -22;
    }
    if dev.suspend(bus).is_err() || dev.state() != DeviceLifecycleState::Suspending {
        return -22;
    }
    if dev.resume(bus).is_err() || dev.state() != DeviceLifecycleState::Operational {
        return -22;
    }
    match dev.shutdown(bus) {
        Ok(_) if dev.state() == DeviceLifecycleState::Stopped => 0,
        _ => -22,
    }
}

/// Exercises the `#![no_std]` BO ownership/fence-residency table + timeline syncobj
/// cross-ring dependency gating (SDMA upload `SDMA_TRAP=224` -> Compute `CP_EOP=181`).
/// Returns `0` iff all invariants pass, `-22` otherwise.
///
/// Uses `.bss`-backed state so Linux kernel stack frame stays well below 1024 bytes.
#[unsafe(no_mangle)]
pub extern "C" fn amdrive_rust_bo_sync_self_test() -> i32 {
    let Some(_guard) = acquire_self_test_lock() else {
        return -22;
    };
    // SAFETY: Protected exclusively by `KMOD_SELF_TEST_LOCK` (`_guard`).
    let scratch = unsafe { &mut *KMOD_BO_SYNC_SCRATCH.0.get() };
    if scratch
        .vm
        .reinit(
            2,
            PhysAddr::new(0x0000_0000_1000_0000),
            PhysAddr::new(0x0000_0000_2000_0000),
        )
        .is_err()
    {
        return -22;
    }
    scratch.bos = BoTable::new();
    scratch.syncs = SyncTimelineTable::new();
    scratch.sdma_fences = FenceTimeline::new(0);
    scratch.mec_fences = FenceTimeline::new(0);

    let vm = &mut scratch.vm;
    let bos = &mut scratch.bos;
    let syncs = &mut scratch.syncs;
    let sdma_fences = &mut scratch.sdma_fences;
    let mec_fences = &mut scratch.mec_fences;

    let Ok(h_vram) = bos.create_bo(
        10,
        BoPlacement::Vram,
        PhysAddr::new(0x0000_0000_4000_0000),
        GPU_PAGE_SIZE,
    ) else {
        return -22;
    };
    let rw = PteFlags::VALID
        .with(PteFlags::READABLE)
        .with(PteFlags::WRITEABLE);
    if bos
        .map_bo(h_vram, 10, GpuVa::new(0x0000_0001_0000_0000), rw, vm)
        .is_err()
    {
        return -22;
    }
    let Ok(sem) = syncs.create(10, 0) else {
        return -22;
    };
    let wait_upload = [TimelinePoint::new(sem, 1)];
    if syncs.can_admit_job(&wait_upload) != Ok(false) {
        return -22;
    }
    let Ok(f_sdma) = sdma_fences.emit(10, 10, 1_000) else {
        return -22;
    };
    if bos
        .pin_to_fence(h_vram, 10, PolarisRingKind::Sdma(0), f_sdma.seq)
        .is_err()
        || syncs
            .bind_signal(sem, 1, PolarisRingKind::Sdma(0), f_sdma.seq)
            .is_err()
    {
        return -22;
    }
    // Premature free while SDMA fence pins BO must fail
    if bos.release_bo(h_vram, 10, vm) != Err(DriverError::PermissionDenied) {
        return -22;
    }
    // Deliver IH SDMA_TRAP (224)
    let iv_sdma = decode_vi_ih_iv([
        u32::from(VISLANDS30_IV_SRCID_SDMA_TRAP),
        f_sdma.seq,
        (10u32 << 16) | (2u32 << 8),
        0,
    ]);
    if syncs
        .process_ih_completion(iv_sdma, None, sdma_fences, mec_fences)
        .is_err()
    {
        return -22;
    }
    let _ = bos.retire_fences(PolarisRingKind::Sdma(0), f_sdma.seq);
    if syncs.can_admit_job(&wait_upload) != Ok(true) {
        return -22;
    }
    // Deliver IH CP_EOP (181) for a Compute fence
    let Ok(f_mec) = mec_fences.emit(10, 20, 1_000) else {
        return -22;
    };
    if syncs
        .bind_signal(sem, 2, PolarisRingKind::ComputeMec(0), f_mec.seq)
        .is_err()
    {
        return -22;
    }
    let iv_eop = decode_vi_ih_iv([
        u32::from(VISLANDS30_IV_SRCID_CP_EOP),
        f_mec.seq,
        (10u32 << 16) | (2u32 << 8) | 1,
        0,
    ]);
    if syncs
        .process_ih_completion(iv_eop, None, sdma_fences, mec_fences)
        .is_err()
        || syncs.can_admit_job(&[TimelinePoint::new(sem, 2)]) != Ok(true)
    {
        return -22;
    }
    if bos.release_bo(h_vram, 10, vm) != Ok(0) {
        return -22;
    }
    if syncs.destroy(sem, 10, false).is_err() {
        return -22;
    }
    0
}

/// Exercises the `#![no_std]` Polaris 10 Compute/SDMA queue lifecycle FSM
/// (`Created -> Mapped -> Active -> Draining -> Preempted / Faulted -> Destroyed`),
/// HQD doorbell ownership isolation, priority scheduling fairness, and isolated VM-fault
/// routing without poisoning unrelated contexts over `MockMmioBus`.
///
/// Uses `.bss`-backed state so Linux kernel stack frame stays well below 256 bytes.
#[unsafe(no_mangle)]
pub extern "C" fn amdrive_rust_queue_lifecycle_self_test() -> i32 {
    let Some(_guard) = acquire_self_test_lock() else {
        return -22;
    };
    // SAFETY: Protected exclusively by `KMOD_SELF_TEST_LOCK` (`_guard`).
    let scratch = unsafe { &mut *KMOD_QUEUE_SCRATCH.0.get() };
    scratch.mgr.reset();
    scratch.bus.reset();
    let mgr = &mut scratch.mgr;
    let bus = &mut scratch.bus;

    let Ok(q_hi) = mgr.create_queue(
        10,
        2,
        QueueEngine::ComputeMec,
        ContextPriority::High,
        PhysAddr::new(0x0000_0000_3200_0000),
        64,
    ) else {
        return -22;
    };
    let Ok(q_peer) = mgr.create_queue(
        20,
        3,
        QueueEngine::ComputeMec,
        ContextPriority::Normal,
        PhysAddr::new(0x0000_0000_3201_0000),
        64,
    ) else {
        return -22;
    };

    let Ok(slot_hi) = mgr.map_queue(q_hi, 10, bus) else {
        return -22;
    };
    let Ok(slot_peer) = mgr.map_queue(q_peer, 20, bus) else {
        return -22;
    };
    if slot_hi.doorbell_index == slot_peer.doorbell_index {
        return -22;
    }
    if mgr.activate_queue(q_hi, 10, bus).is_err() || mgr.activate_queue(q_peer, 20, bus).is_err() {
        return -22;
    }

    // Cross-context doorbell ring must be refused with PermissionDenied
    if mgr.ring_doorbell_direct(q_peer, 10, slot_peer.doorbell_index, 8, bus)
        != Err(DriverError::PermissionDenied)
    {
        return -22;
    }

    // Priority fairness (burst=2): 2 High dispatches then yield to Normal peer
    if mgr.enqueue_submission(q_hi, 10).is_err()
        || mgr.enqueue_submission(q_hi, 10).is_err()
        || mgr.enqueue_submission(q_hi, 10).is_err()
        || mgr.enqueue_submission(q_peer, 20).is_err()
    {
        return -22;
    }
    let Ok(Some(d1)) = mgr.schedule_next_dispatch(bus) else {
        return -22;
    };
    let Ok(Some(d2)) = mgr.schedule_next_dispatch(bus) else {
        return -22;
    };
    let Ok(Some(d3)) = mgr.schedule_next_dispatch(bus) else {
        return -22;
    };
    if d1.queue_id != q_hi || d2.queue_id != q_hi || d3.queue_id != q_peer {
        return -22;
    }

    // Inject VM page fault for ctx 10 / vmid 2 -> isolates ONLY q_hi; q_peer stays Active!
    let iv_fault = decode_vi_ih_iv([
        u32::from(VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT),
        0x40,
        (10u32 << 16) | (2u32 << 8),
        0,
    ]);
    let Ok(QueueIrqOutcome::FaultIsolated {
        faulted_queues: 1,
        unaffected_active_queues: 1,
        reason: QueueFaultReason::VmPageInvalidFault,
        ..
    }) = mgr.route_ih_interrupt(iv_fault, bus)
    else {
        return -22;
    };
    if mgr.queue_state(q_hi) != Some(QueueState::Faulted)
        || mgr.queue_state(q_peer) != Some(QueueState::Active)
    {
        return -22;
    }

    // Drain & complete peer via CP_EOP -> Preempted -> Destroyed; destroy faulted q_hi
    if mgr.begin_drain(q_peer, 20, bus) != Ok(QueueState::Draining) {
        return -22;
    }
    let iv_eop = decode_vi_ih_iv([
        u32::from(VISLANDS30_IV_SRCID_CP_EOP),
        d3.fence_seq,
        (20u32 << 16) | (3u32 << 8) | u32::from(slot_peer.slot_index),
        0,
    ]);
    let Ok(QueueIrqOutcome::Completed {
        drained_to_preempted: true,
        ..
    }) = mgr.route_ih_interrupt(iv_eop, bus)
    else {
        return -22;
    };
    if mgr.destroy_queue(q_hi, 10, bus) != Ok(QueueState::Destroyed)
        || mgr.destroy_queue(q_peer, 20, bus) != Ok(QueueState::Destroyed)
    {
        return -22;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use amdrive_polaris::pm4::{ComputeDispatchDesc, Pm4Builder};

    #[test]
    fn kernel_ffi_entry_points_match_polaris10_invariants() {
        assert_eq!(amdrive_rust_classify_polaris10(0x1002, 0x67df, 0xe7), 1);
        assert_eq!(amdrive_rust_classify_polaris10(0x1002, 0x6fdf, 0xe7), 2);
        assert_eq!(amdrive_rust_classify_polaris10(0x1002, 0x67ff, 0xe7), 3);
        assert_eq!(amdrive_rust_classify_polaris10(0x1002, 0x67ff, 0x00), 0);
        assert_eq!(amdrive_rust_classify_polaris10(0x10de, 0x1b06, 0xa1), 0);

        let pte = amdrive_rust_encode_gmc8_pte(0x0000_0001_0000_0000, 1, 1, 1, 0);
        assert_ne!(pte, 0);
        assert_eq!(amdrive_rust_encode_gmc8_pte(0x123, 1, 1, 0, 0), 0);

        assert_eq!(amdrive_rust_validate_polaris_va(0x10000, 4096), 0);
        assert_eq!(amdrive_rust_validate_polaris_va(1u64 << 40, 4096), -22);
        assert_eq!(amdrive_rust_wavefronts_per_block(64, 1, 1), 1);
        assert_eq!(amdrive_rust_wavefronts_per_block(256, 1, 1), 4);
        assert_eq!(amdrive_rust_wavefronts_per_block(1025, 1, 1), -22);

        let mut ib = [0u32; 128];
        let mut pm4 = Pm4Builder::new(&mut ib);
        let sgprs = [0u32; 14];
        pm4.emit_compute_dispatch_ib(&ComputeDispatchDesc {
            code_va: GpuVa::new(0x0001_0000_0100),
            pgm_rsrc1: 0x00af_0081,
            pgm_rsrc2: 0x0000_139c,
            total_lds_bytes: 0,
            user_sgprs: &sgprs,
            grid_dim: [1024, 1, 1],
            block_dim: [64, 1, 1],
        })
        .expect("emit IB");
        let dwords = pm4.as_dwords();
        assert_eq!(
            unsafe { amdrive_rust_validate_compute_ib(dwords.as_ptr(), dwords.len()) },
            0
        );

        // Verify IH v3.0 decoder & recovery FFI entry points
        let iv_fault = amdrive_rust_decode_ih_iv(146, 0x10, (0x0007u32 << 16) | (0x04u32 << 8), 0);
        assert_eq!(iv_fault & 0xFF, 146);
        assert_eq!((iv_fault >> 8) & 0xFF, 4);
        assert_eq!((iv_fault >> 16) & 0xFFFF, 7);
        assert_ne!(iv_fault & (1u64 << 32), 0); // is_vm_fault

        let iv_eop = amdrive_rust_decode_ih_iv(181, 0x99, 0x0001_0203, 0);
        assert_ne!(iv_eop & (1u64 << 33), 0); // is_fence_completion
        assert_eq!(amdrive_rust_recovery_self_test(), 0);
        assert_eq!(
            unsafe { amdrive_rust_validate_ucode_common_hdr(core::ptr::null(), 0) },
            -22
        );

        // Verify SDMA v3.0 IB validator & GMC8 VM fault decoder FFI entry points
        let sdma_ib = [
            0x0000_0001u32,
            4096,
            0,
            0x0001_0000,
            0x0000_0001,
            0x0002_0000,
            0x0000_0001,
            0,
        ];
        assert_eq!(
            unsafe { amdrive_rust_validate_sdma_v3_ib(sdma_ib.as_ptr(), sdma_ib.len()) },
            0
        );
        assert_eq!(
            unsafe { amdrive_rust_validate_sdma_v3_ib(core::ptr::null(), 0) },
            -22
        );

        let fault_packed = amdrive_rust_decode_gmc8_fault_status(0x005D_EAD0, 0x0504_8011);
        assert_eq!(fault_packed & 0xFF, 0x11);
        assert_eq!((fault_packed >> 8) & 0x1FF, 0x48);
        assert_eq!((fault_packed >> 17) & 0xF, 2);
        assert_ne!(fault_packed & (1u64 << 21), 0); // Write
        assert_ne!(fault_packed & (1u64 << 23), 0); // prot_valid
        assert_ne!(fault_packed & (1u64 << 25), 0); // prot_write
        assert_eq!(fault_packed >> 32, 0x005D_EAD0);

        assert_eq!(amdrive_rust_device_lifecycle_self_test(), 0);
        assert_eq!(amdrive_rust_bo_sync_self_test(), 0);
        assert_eq!(amdrive_rust_queue_lifecycle_self_test(), 0);
    }
}
