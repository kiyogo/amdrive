//! End-to-End Offline Polaris 10 (`gfx803`) Native Driver Lifecycle Simulation.
//!
//! Strictly offline (`MockMmioBus` + `#![forbid(unsafe_code)]` + zero `unwrap()`):
//! never touches host PCI BARs, `/dev/mem`, or live display GPU `0000:03:00.0`.
//!
//! Exercises the complete Track B native driver pipeline:
//! PCI classify -> HAL init -> microcode header & CRC-32 verify -> GPUVM 2-level
//! map + TLB flush -> SDMA v3.0 copy IB emit & validate -> PM4 compute IB emit &
//! validate -> Ring push + DoorbellCommit -> Fence emit -> IH v3.0 `SDMA_TRAP` &
//! `CP_EOP` completions -> simulated `GFX_PAGE_INV_FAULT` (`src_id=146`) +
//! `decode_gmc8_fault_status` -> `RecoveryController` reset & `VRAM_LOST` ->
//! guilty context ban & innocent survivor continuation in `QueueScheduler`.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use amdrive_core::device::AMD_PCI_VENDOR_ID;
use amdrive_core::{
    DeviceCapabilities, DriverError, GpuArchitecture, GpuHal, GpuVa, IsaTarget, PciId, PhysAddr,
};
use amdrive_polaris::PolarisHal;
use amdrive_polaris::fence::{FenceState, FenceTimeline};
use amdrive_polaris::gpuvm::Gmc8GpuVm;
use amdrive_polaris::ih::{
    IhRingCursor, PolarisIrqSource, VISLANDS30_IV_SRCID_CP_EOP,
    VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT, VISLANDS30_IV_SRCID_SDMA_TRAP,
};
use amdrive_polaris::mmio::{
    BIF_FB_EN_READ_MASK, BIF_FB_EN_WRITE_MASK, Gmc8FaultAccess, IH_RB_CNTL_ENABLE_INTR_MASK,
    IH_RB_CNTL_RB_ENABLE_MASK, MM_BIF_FB_EN, MM_GRBM_STATUS, MM_IH_RB_CNTL, MM_SRBM_STATUS,
    MM_VM_CONTEXT1_CNTL2, MM_VM_CONTEXT1_PROTECTION_FAULT_ADDR,
    MM_VM_CONTEXT1_PROTECTION_FAULT_STATUS, MM_VM_INVALIDATE_REQUEST, MM_VM_INVALIDATE_RESPONSE,
    MmioBus, MockMmioBus, RegOffset, SDMA_GFX_RB_CNTL_RB_ENABLE_MASK, encode_gmc8_fault_status,
    read_and_clear_gmc8_vm_fault, sdma_engine_reg,
};
use amdrive_polaris::pci::{PolarisVariant, classify_polaris10};
use amdrive_polaris::pm4::{ComputeDispatchDesc, Pm4Builder};
use amdrive_polaris::pm4_validator::validate_polaris_compute_ib;
use amdrive_polaris::recovery::{RecoveryController, RecoveryEvent, RecoveryState};
use amdrive_polaris::ring::{
    AMDGPU_DOORBELL_MEC_RING0, AMDGPU_DOORBELL_SDMA_ENGINE0, PolarisRing, PolarisRingKind,
};
use amdrive_polaris::scheduler::{ContextPriority, QueueScheduler};
use amdrive_polaris::sdma::{SdmaV3Builder, submit_sdma_indirect_job, validate_sdma_v3_ib};
use amdrive_polaris::ucode::{crc32_ieee, parse_gfx_v1_0, parse_sdma_v1};
use amdrive_polaris::vm::{GPU_PAGE_SIZE, PteFlags};

fn synthetic_rx590_gme_caps() -> DeviceCapabilities {
    DeviceCapabilities {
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
    }
}

fn build_synthetic_mec_fw() -> [u8; 320] {
    let mut img = [0u8; 320];
    img[0..4].copy_from_slice(&320u32.to_le_bytes());
    img[4..8].copy_from_slice(&44u32.to_le_bytes());
    img[8..10].copy_from_slice(&1u16.to_le_bytes());
    img[10..12].copy_from_slice(&0u16.to_le_bytes());
    img[12..14].copy_from_slice(&8u16.to_le_bytes());
    img[14..16].copy_from_slice(&0u16.to_le_bytes());
    img[16..20].copy_from_slice(&0x0190u32.to_le_bytes());
    img[20..24].copy_from_slice(&64u32.to_le_bytes());
    img[24..28].copy_from_slice(&256u32.to_le_bytes());
    img[32..36].copy_from_slice(&46u32.to_le_bytes());
    img[36..40].copy_from_slice(&12u32.to_le_bytes());
    img[40..44].copy_from_slice(&4u32.to_le_bytes());
    for (i, b) in img[256..320].iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(13).wrapping_add(7);
    }
    let crc = crc32_ieee(&img[32..]);
    img[28..32].copy_from_slice(&crc.to_le_bytes());
    img
}

fn build_synthetic_sdma_fw() -> [u8; 320] {
    let mut img = [0u8; 320];
    img[0..4].copy_from_slice(&320u32.to_le_bytes());
    img[4..8].copy_from_slice(&52u32.to_le_bytes());
    img[8..10].copy_from_slice(&1u16.to_le_bytes());
    img[10..12].copy_from_slice(&1u16.to_le_bytes());
    img[12..14].copy_from_slice(&3u16.to_le_bytes());
    img[14..16].copy_from_slice(&1u16.to_le_bytes());
    img[16..20].copy_from_slice(&0x0041u32.to_le_bytes());
    img[20..24].copy_from_slice(&64u32.to_le_bytes());
    img[24..28].copy_from_slice(&256u32.to_le_bytes());
    img[32..36].copy_from_slice(&22u32.to_le_bytes()); // feature >= 20
    img[36..40].copy_from_slice(&1u32.to_le_bytes());
    img[40..44].copy_from_slice(&8u32.to_le_bytes());
    img[44..48].copy_from_slice(&4u32.to_le_bytes());
    img[48..52].copy_from_slice(&32u32.to_le_bytes()); // digest_size
    for (i, b) in img[256..320].iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(29).wrapping_add(5);
    }
    let crc = crc32_ieee(&img[32..]);
    img[28..32].copy_from_slice(&crc.to_le_bytes());
    img
}

#[test]
fn polaris10_full_offline_driver_lifecycle_and_vm_fault_recovery() {
    // 1. PCI classification + Polaris HAL instantiation + MockMmioBus bring-up
    let caps = synthetic_rx590_gme_caps();
    assert_eq!(
        classify_polaris10(caps.pci),
        Some(PolarisVariant::Polaris20XlOrRx590Gme)
    );
    let hal = PolarisHal::new(caps).expect("RX 590 GME HAL must initialize");
    assert!(hal.is_supported_pci(caps.pci));

    let mut bus = MockMmioBus::<64, 128>::new();
    bus.seed(MM_BIF_FB_EN, BIF_FB_EN_READ_MASK | BIF_FB_EN_WRITE_MASK)
        .expect("seed FB enable");
    bus.seed(MM_GRBM_STATUS, 0).expect("seed GRBM idle");
    bus.seed(MM_SRBM_STATUS, 0).expect("seed SRBM idle");
    bus.seed(MM_VM_INVALIDATE_RESPONSE, 1u32 << 2)
        .expect("seed TLB ack");

    assert_eq!(
        bus.read32(MM_BIF_FB_EN).expect("read FB_EN")
            & (BIF_FB_EN_READ_MASK | BIF_FB_EN_WRITE_MASK),
        BIF_FB_EN_READ_MASK | BIF_FB_EN_WRITE_MASK
    );
    bus.write32(
        MM_IH_RB_CNTL,
        IH_RB_CNTL_RB_ENABLE_MASK | IH_RB_CNTL_ENABLE_INTR_MASK,
    )
    .expect("enable IH ring");
    let sdma0_cntl =
        sdma_engine_reg(0, amdrive_polaris::mmio::MM_SDMA0_GFX_RB_CNTL).expect("sdma0 rb cntl reg");
    bus.write32(sdma0_cntl, SDMA_GFX_RB_CNTL_RB_ENABLE_MASK)
        .expect("enable SDMA0 ring");

    // 2. Microcode header + IEEE CRC-32 verification
    let mec_fw = build_synthetic_mec_fw();
    let sdma_fw = build_synthetic_sdma_fw();
    let mec_hdr = parse_gfx_v1_0(&mec_fw).expect("valid MEC v1.0 ucode");
    let sdma_hdr = parse_sdma_v1(&sdma_fw).expect("valid SDMA v1.1 ucode");
    assert_eq!(mec_hdr.common.ip_version_major, 8);
    assert_eq!(sdma_hdr.common.ip_version_major, 3);
    assert_eq!(sdma_hdr.common.ip_version_minor, 1);

    // 3. GMC v8 2-level 40-bit GPUVM mapping & TLB invalidation on VMID 2
    let vmid: u8 = 2;
    let mut gpuvm = Gmc8GpuVm::<8>::new(
        vmid,
        PhysAddr::new(0x0000_0000_1000_0000),
        PhysAddr::new(0x0000_0000_2000_0000),
    )
    .expect("create GPUVM");

    let code_va = GpuVa::new(0x0000_0001_0000_0000);
    let src_va = GpuVa::new(0x0000_0001_0020_0000);
    let dst_va = GpuVa::new(0x0000_0001_0040_0000);
    let sdma_ib_va = GpuVa::new(0x0000_0001_0060_0000);
    let fence_va = GpuVa::new(0x0000_0001_0080_0000);

    let rw_flags = PteFlags::VALID
        .with(PteFlags::READABLE)
        .with(PteFlags::WRITEABLE);
    let rx_flags = PteFlags::VALID
        .with(PteFlags::READABLE)
        .with(PteFlags::EXECUTABLE);

    gpuvm
        .map_range(
            code_va,
            PhysAddr::new(0x0000_0000_4000_0000),
            GPU_PAGE_SIZE,
            rx_flags,
            0,
        )
        .expect("map code page");
    gpuvm
        .map_range(
            src_va,
            PhysAddr::new(0x0000_0000_4100_0000),
            GPU_PAGE_SIZE,
            rw_flags,
            0,
        )
        .expect("map src buffer");
    gpuvm
        .map_range(
            dst_va,
            PhysAddr::new(0x0000_0000_4200_0000),
            GPU_PAGE_SIZE,
            rw_flags,
            0,
        )
        .expect("map dst buffer");
    gpuvm
        .map_range(
            sdma_ib_va,
            PhysAddr::new(0x0000_0000_4300_0000),
            GPU_PAGE_SIZE,
            rw_flags,
            0,
        )
        .expect("map sdma ib");
    gpuvm
        .map_range(
            fence_va,
            PhysAddr::new(0x0000_0000_4400_0000),
            GPU_PAGE_SIZE,
            rw_flags,
            0,
        )
        .expect("map fence page");

    assert!(gpuvm.check_access(code_va, 256, true, false, true).is_ok());
    assert!(gpuvm.check_access(dst_va, 4096, true, true, false).is_ok());
    let flush = gpuvm
        .flush_tlb(&mut bus)
        .expect("flush TLB")
        .expect("dirty TLB flushed");
    assert_eq!(flush.vmid, vmid);
    assert_eq!(flush.invalidated_pages, 5);
    assert_eq!(bus.peek(RegOffset::new(0x0551)), 0x0001_0000);
    assert_eq!(bus.peek(MM_VM_INVALIDATE_REQUEST), 1u32 << 2);

    // 4. QueueScheduler context setup + RecoveryController + FenceTimeline + Rings
    let mut sched = QueueScheduler::<4, 16>::new();
    let ctx_guilty: u32 = 10;
    let ctx_innocent: u32 = 20;
    sched
        .register_context(ctx_guilty, vmid, ContextPriority::Normal)
        .expect("register ctx 10");
    sched
        .register_context(ctx_innocent, 3, ContextPriority::Normal)
        .expect("register ctx 20");

    let mut sdma_ring = PolarisRing::<128>::new(PolarisRingKind::Sdma(0)).expect("SDMA0 ring");
    let mut mec_ring = PolarisRing::<128>::new(PolarisRingKind::ComputeMec(0)).expect("MEC0 ring");
    let mut sdma_fences = FenceTimeline::<16>::new(0);
    let mut gfx_fences = FenceTimeline::<16>::new(0);
    let mut recovery = RecoveryController::new(2);
    let mut ih_ring = [0u32; 32]; // 128 bytes = 8 IV entries
    let mut ih_cursor = IhRingCursor::new(128).expect("IH cursor");

    // 5. Build, validate, schedule, and push SDMA v3.0 linear copy IB
    let mut sdma_ib_buf = [0u32; 16];
    let mut sdma_builder = SdmaV3Builder::new(&mut sdma_ib_buf);
    sdma_builder
        .emit_copy_linear(src_va, dst_va, 4096)
        .expect("emit copy");
    sdma_builder.pad_to_dwords(8, false).expect("pad sdma ib");
    let sdma_ib = sdma_builder.as_dwords();
    let decoded_sdma = validate_sdma_v3_ib(sdma_ib).expect("validate sdma ib");
    assert_eq!(decoded_sdma.total_copy_bytes, 4096);

    sched
        .enqueue(ctx_guilty, 0x1001, sdma_ib.len() as u32, 100)
        .expect("enqueue sdma job");
    let popped_sdma = sched.pop_next().expect("pop sdma job");
    assert_eq!(popped_sdma.context_id, ctx_guilty);

    let f_sdma = sdma_fences
        .emit(ctx_guilty, 100, 2_000)
        .expect("emit sdma fence");
    let (_, sdma_commit) = submit_sdma_indirect_job(
        &mut sdma_ring,
        vmid,
        sdma_ib_va,
        sdma_ib,
        fence_va,
        f_sdma.seq,
        0x11,
    )
    .expect("push sdma ring frame");
    assert_eq!(sdma_commit.doorbell_index, AMDGPU_DOORBELL_SDMA_ENGINE0);
    assert_eq!(sdma_commit.wptr_value, sdma_commit.dwords_emitted * 4);
    let sdma0_wptr_reg =
        sdma_engine_reg(0, amdrive_polaris::mmio::MM_SDMA0_GFX_RB_WPTR).expect("sdma0 wptr reg");
    bus.write32(sdma0_wptr_reg, sdma_commit.wptr_value)
        .expect("write SDMA0 wptr");

    // Simulate SDMA_TRAP completion via IH v3.0
    ih_ring[0] = u32::from(VISLANDS30_IV_SRCID_SDMA_TRAP);
    ih_ring[1] = 0x11;
    ih_ring[2] = (ctx_guilty << 16) | (u32::from(vmid) << 8);
    let iv0 = ih_cursor
        .pop_next(&ih_ring, 16)
        .expect("pop ih0")
        .expect("SDMA_TRAP IV");
    assert_eq!(iv0.source, PolarisIrqSource::SdmaTrap);
    assert!(iv0.source.is_fence_completion());
    assert_eq!(sdma_fences.process_hw_seq(f_sdma.seq), 1);
    assert_eq!(sdma_fences.query(f_sdma.seq), FenceState::Signaled);
    sdma_ring
        .update_hw_rptr(sdma_commit.dwords_emitted)
        .expect("advance sdma rptr");

    // 6. Build, validate, and push PM4 compute IB -> DoorbellCommit -> Fence -> CP_EOP
    let mut pm4_buf = [0u32; 128];
    let mut pm4 = Pm4Builder::new(&mut pm4_buf);
    let user_sgprs = [0u32; 14];
    pm4.emit_compute_dispatch_ib(&ComputeDispatchDesc {
        code_va,
        pgm_rsrc1: 0x00AF_0081,
        pgm_rsrc2: 0x0000_139C,
        total_lds_bytes: 512,
        user_sgprs: &user_sgprs,
        grid_dim: [256, 1, 1],
        block_dim: [64, 1, 1],
    })
    .expect("emit compute IB");
    let compute_ib = pm4.as_dwords();
    let decoded_pm4 = validate_polaris_compute_ib(compute_ib).expect("validate compute IB");
    assert_eq!(decoded_pm4.code_va, code_va.raw());

    assert!(recovery.can_accept_submission());
    recovery
        .step(RecoveryEvent::Submit {
            context_id: ctx_guilty,
        })
        .expect("submit state");
    recovery
        .step(RecoveryEvent::BeginExecution)
        .expect("running state");

    let f_gfx = gfx_fences
        .emit(ctx_guilty, 200, 2_000)
        .expect("emit gfx fence");
    let mec_commit = mec_ring
        .push_packet(compute_ib)
        .expect("push compute IB to MEC0");
    assert_eq!(mec_commit.doorbell_index, AMDGPU_DOORBELL_MEC_RING0);
    assert_eq!(mec_commit.doorbell_byte_offset, 0x40);
    assert_eq!(mec_commit.wptr_value, mec_commit.dwords_emitted);

    // Simulate CP_EOP completion via IH v3.0
    ih_ring[4] = u32::from(VISLANDS30_IV_SRCID_CP_EOP);
    ih_ring[5] = f_gfx.seq;
    ih_ring[6] = (ctx_guilty << 16) | (u32::from(vmid) << 8) | 0x01;
    let iv1 = ih_cursor
        .pop_next(&ih_ring, 32)
        .expect("pop ih1")
        .expect("CP_EOP IV");
    assert_eq!(iv1.source, PolarisIrqSource::CpEop);
    assert!(iv1.source.is_fence_completion());
    assert_eq!(gfx_fences.process_hw_seq(f_gfx.seq), 1);
    assert_eq!(gfx_fences.query(f_gfx.seq), FenceState::Signaled);
    mec_ring
        .update_hw_rptr(mec_commit.dwords_emitted)
        .expect("advance mec rptr");
    assert_eq!(
        recovery
            .step(RecoveryEvent::AllFencesSignaled)
            .expect("idle after EOP"),
        RecoveryState::Idle
    );

    // 7. Fault Simulation: ctx_guilty submits bad unmapped VA; while executing,
    // ctx_guilty queues a second job and ctx_innocent queues unrelated work.
    sched
        .enqueue(ctx_guilty, 0x2001, 32, 300)
        .expect("enqueue guilty job");
    let bad_job = sched.pop_next().expect("pop guilty job");
    assert_eq!(bad_job.context_id, ctx_guilty);

    sched
        .enqueue(ctx_guilty, 0x2002, 32, 301)
        .expect("enqueue second guilty job");
    sched
        .enqueue(ctx_innocent, 0x9001, 32, 302)
        .expect("enqueue innocent job");

    let fault_va = GpuVa::new(0x0000_0005_DEAD_0000);
    assert_eq!(gpuvm.translate(fault_va), Err(DriverError::OutOfBounds));

    recovery
        .step(RecoveryEvent::Submit {
            context_id: ctx_guilty,
        })
        .expect("submit 2");
    recovery.step(RecoveryEvent::BeginExecution).expect("run 2");
    let f_fault = gfx_fences
        .emit(ctx_guilty, 310, 2_000)
        .expect("emit faulted fence");
    let f_innocent_pending = gfx_fences
        .emit(ctx_innocent, 315, 2_000)
        .expect("emit innocent pending fence");

    // Hardware raises IH GFX_PAGE_INV_FAULT (src_id=146) + latches GMC8 fault regs
    ih_ring[8] = u32::from(VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT);
    ih_ring[9] = 0xDEAD;
    ih_ring[10] = (ctx_guilty << 16) | (u32::from(vmid) << 8);
    let fault_status_reg =
        encode_gmc8_fault_status(vmid, 0x11, Gmc8FaultAccess::Write, 0x048, false)
            .expect("encode fault status");
    bus.seed(
        MM_VM_CONTEXT1_PROTECTION_FAULT_ADDR,
        (fault_va.raw() >> 12) as u32,
    )
    .expect("seed fault addr");
    bus.seed(MM_VM_CONTEXT1_PROTECTION_FAULT_STATUS, fault_status_reg)
        .expect("seed fault status");

    let iv_fault = ih_cursor
        .pop_next(&ih_ring, 48)
        .expect("pop fault iv")
        .expect("fault iv present");
    assert_eq!(iv_fault.source, PolarisIrqSource::GfxPageInvalidFault);
    assert!(iv_fault.source.is_vm_fault());

    let decoded_fault = read_and_clear_gmc8_vm_fault(&mut bus)
        .expect("read gmc8 fault")
        .expect("non-zero fault");
    assert_eq!(decoded_fault.fault_va, fault_va);
    assert_eq!(decoded_fault.vmid, vmid);
    assert_eq!(decoded_fault.rw, Gmc8FaultAccess::Write);
    assert_eq!(decoded_fault.memory_client_id, 0x048);
    assert!(decoded_fault.prot_valid && decoded_fault.prot_write);
    assert_eq!(bus.peek(MM_VM_CONTEXT1_CNTL2) & 1, 1);

    // Trigger recovery FSM -> Reset -> VRAM_LOST -> Ban guilty ctx -> Reinit -> Idle
    assert_eq!(
        recovery
            .step(RecoveryEvent::VmFault {
                src_id: iv_fault.src_id,
                vmid: decoded_fault.vmid,
                guilty_context_id: Some(ctx_guilty),
            })
            .expect("enter VmFaulted"),
        RecoveryState::VmFaulted
    );
    assert!(!recovery.can_accept_submission());
    assert_eq!(
        recovery
            .step(RecoveryEvent::StartReset)
            .expect("enter Resetting"),
        RecoveryState::Resetting
    );
    assert_eq!(
        recovery
            .step(RecoveryEvent::ResetComplete { vram_lost: true })
            .expect("enter VramLost"),
        RecoveryState::VramLost
    );
    assert_eq!(recovery.vram_lost_counter(), 1);
    assert_eq!(
        recovery.step(RecoveryEvent::Submit {
            context_id: ctx_innocent
        }),
        Err(DriverError::InvalidArgument)
    );

    let canceled = gfx_fences.cancel_inflight_on_reset(Some(ctx_guilty));
    assert_eq!(canceled, 2);
    assert_eq!(
        gfx_fences.query(f_fault.seq),
        FenceState::Canceled { guilty: true }
    );
    assert_eq!(
        gfx_fences.query(f_innocent_pending.seq),
        FenceState::Canceled { guilty: false }
    );

    // Ban guilty context (purges remaining queued job 0x2002, preserves ctx_innocent 0x9001)
    let purged = sched.ban_context(ctx_guilty).expect("ban guilty ctx");
    assert_eq!(purged, 1);
    assert_eq!(
        sched.enqueue(ctx_guilty, 0x3333, 32, 400),
        Err(DriverError::DeviceLost)
    );

    // Rebuild GPUVM & rings after VRAM_LOST and finish recovery
    gpuvm.clear_all_on_vram_lost();
    assert_eq!(gpuvm.total_mapped_pages(), 0);
    assert!(gpuvm.needs_tlb_flush());
    sdma_ring.reset();
    mec_ring.reset();

    gpuvm
        .map_range(
            code_va,
            PhysAddr::new(0x0000_0000_5000_0000),
            GPU_PAGE_SIZE,
            rx_flags,
            0,
        )
        .expect("remap code page after vram_lost");
    let reinit_flush = gpuvm
        .flush_tlb(&mut bus)
        .expect("flush post-reset TLB")
        .expect("flush receipt");
    assert!(reinit_flush.flushed_epoch >= 2);

    assert_eq!(
        recovery
            .step(RecoveryEvent::VramReinitialized)
            .expect("vram reinit"),
        RecoveryState::Recovered
    );
    assert_eq!(
        recovery
            .step(RecoveryEvent::AcknowledgeRecovered)
            .expect("ack recovered"),
        RecoveryState::Idle
    );
    assert!(recovery.can_accept_submission());

    // Innocent context survives and dispatches cleanly after recovery
    let survivor = sched.pop_next().expect("innocent job must survive ban");
    assert_eq!(survivor.context_id, ctx_innocent);
    assert_eq!(survivor.ib_token, 0x9001);
}
