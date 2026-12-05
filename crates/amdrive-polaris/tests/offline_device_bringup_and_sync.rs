//! End-to-End Offline Polaris 10 (`gfx803`) Bring-Up, Cross-Ring Dependency,
//! BO Ownership, Fault Recovery & Clean Teardown Integration Test.
//!
//! Strictly offline (`MockMmioBus` + `#![forbid(unsafe_code)]` + zero `unwrap()`):
//! never touches host PCI BARs, `/dev/mem`, `amdrive.ko` load, or live display GPU `0000:03:00.0`.
//! Note: `MockMmioBus` tests verify offline state machines (`UNIT_PASS`), NEVER `NATIVE_HARDWARE_PASS`.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use amdrive_core::device::AMD_PCI_VENDOR_ID;
use amdrive_core::{
    DeviceCapabilities, DriverError, GpuArchitecture, GpuVa, IsaTarget, PciId, PhysAddr,
};
use amdrive_polaris::bo::BoPlacement;
use amdrive_polaris::fence::FenceState;
use amdrive_polaris::ih::{
    VISLANDS30_IV_SRCID_CP_EOP, VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT,
    VISLANDS30_IV_SRCID_SDMA_TRAP,
};
use amdrive_polaris::lifecycle::{
    BringupFaultInjection, DeviceLifecycleState, IpBlockStatus, PolarisDeviceConfig,
    PolarisDeviceController, PolarisUcodeSet,
};
use amdrive_polaris::mmio::{
    BIF_FB_EN_READ_MASK, BIF_FB_EN_WRITE_MASK, Gmc8FaultAccess, MM_BIF_FB_EN, MM_CP_MEC_CNTL,
    MM_IH_RB_CNTL, MM_SDMA0_GFX_RB_CNTL, MM_SDMA0_GFX_RB_WPTR, MM_VM_CONTEXT1_CNTL,
    MM_VM_CONTEXT1_PROTECTION_FAULT_ADDR, MM_VM_CONTEXT1_PROTECTION_FAULT_STATUS,
    MM_VM_INVALIDATE_REQUEST, MM_VM_INVALIDATE_RESPONSE, MockMmioBus, encode_gmc8_fault_status,
};
use amdrive_polaris::pm4::{ComputeDispatchDesc, Pm4Builder};
use amdrive_polaris::recovery::RecoveryState;
use amdrive_polaris::ring::PolarisRingKind;
use amdrive_polaris::scheduler::ContextPriority;
use amdrive_polaris::sdma::SdmaV3Builder;
use amdrive_polaris::sync::{SyncDependencyStatus, TimelinePoint};
use amdrive_polaris::ucode::crc32_ieee;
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

fn device_config() -> PolarisDeviceConfig {
    PolarisDeviceConfig {
        vmid: 2,
        pd_phys_base: PhysAddr::new(0x0000_0000_1000_0000),
        pt_pool_phys_base: PhysAddr::new(0x0000_0000_2000_0000),
        ih_ring_gpu_addr: PhysAddr::new(0x0000_0000_3000_0000),
        sdma_ring_gpu_addr: PhysAddr::new(0x0000_0000_3100_0000),
        fence_writeback_va: GpuVa::new(0x0000_0001_0080_0000),
        max_consecutive_resets: 2,
    }
}

fn build_synthetic_mec_fw() -> [u8; 320] {
    let mut img = [0u8; 320];
    img[0..4].copy_from_slice(&320u32.to_le_bytes());
    img[4..8].copy_from_slice(&44u32.to_le_bytes());
    img[8..10].copy_from_slice(&1u16.to_le_bytes());
    img[12..14].copy_from_slice(&8u16.to_le_bytes());
    img[16..20].copy_from_slice(&0x0190u32.to_le_bytes());
    img[20..24].copy_from_slice(&64u32.to_le_bytes());
    img[24..28].copy_from_slice(&256u32.to_le_bytes());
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
    img[20..24].copy_from_slice(&64u32.to_le_bytes());
    img[24..28].copy_from_slice(&256u32.to_le_bytes());
    let crc = crc32_ieee(&img[32..]);
    img[28..32].copy_from_slice(&crc.to_le_bytes());
    img
}

fn build_synthetic_rlc_fw() -> [u8; 320] {
    let mut img = [0u8; 320];
    img[0..4].copy_from_slice(&320u32.to_le_bytes());
    img[4..8].copy_from_slice(&104u32.to_le_bytes());
    img[8..10].copy_from_slice(&2u16.to_le_bytes());
    img[12..14].copy_from_slice(&8u16.to_le_bytes());
    img[20..24].copy_from_slice(&64u32.to_le_bytes());
    img[24..28].copy_from_slice(&256u32.to_le_bytes());
    let crc = crc32_ieee(&img[32..]);
    img[28..32].copy_from_slice(&crc.to_le_bytes());
    img
}

#[test]
fn offline_full_bringup_bo_cross_ring_sync_fault_recovery_and_teardown() {
    let caps = synthetic_rx590_gme_caps();
    let cfg = device_config();
    let mec_fw = build_synthetic_mec_fw();
    let sdma_fw = build_synthetic_sdma_fw();
    let rlc_fw = build_synthetic_rlc_fw();
    let ucode = PolarisUcodeSet {
        mec_fw: &mec_fw,
        sdma_fw: &sdma_fw,
        rlc_fw: &rlc_fw,
    };

    // 1. Verify bring-up rollback on failure leaves zero leaked MMIO/SW state
    let mut rollback_dev = PolarisDeviceController::<128, 128, 8, 32, 16, 8, 32>::new();
    let mut rollback_bus = MockMmioBus::<64, 128>::new();
    rollback_bus
        .seed(MM_BIF_FB_EN, BIF_FB_EN_READ_MASK | BIF_FB_EN_WRITE_MASK)
        .expect("seed fb_en");
    rollback_bus
        .seed(MM_VM_INVALIDATE_RESPONSE, 1u32 << cfg.vmid)
        .expect("seed inv resp");

    assert_eq!(
        rollback_dev.bring_up(
            caps,
            cfg,
            ucode,
            &mut rollback_bus,
            BringupFaultInjection::FailAtGfxMec
        ),
        Err(DriverError::IoFailure)
    );
    assert_eq!(rollback_dev.state(), DeviceLifecycleState::Stopped);
    assert_eq!(rollback_dev.ip_status(), IpBlockStatus::EMPTY);
    assert_eq!(rollback_bus.peek(MM_IH_RB_CNTL), 0);
    assert_eq!(rollback_bus.peek(MM_SDMA0_GFX_RB_CNTL), 0);
    assert_eq!(rollback_bus.peek(MM_VM_CONTEXT1_CNTL), 0);

    // 2. Full clean bring-up -> Operational
    let mut dev = PolarisDeviceController::<128, 128, 8, 32, 16, 8, 32>::new();
    let mut bus = MockMmioBus::<64, 128>::new();
    bus.seed(MM_BIF_FB_EN, BIF_FB_EN_READ_MASK | BIF_FB_EN_WRITE_MASK)
        .expect("seed fb_en");
    bus.seed(MM_VM_INVALIDATE_RESPONSE, 1u32 << cfg.vmid)
        .expect("seed inv resp");

    dev.bring_up(caps, cfg, ucode, &mut bus, BringupFaultInjection::None)
        .expect("bring_up");
    assert_eq!(dev.state(), DeviceLifecycleState::Operational);
    assert_eq!(bus.peek(MM_CP_MEC_CNTL), 0);
    assert_eq!(bus.peek(MM_VM_INVALIDATE_REQUEST), 1u32 << cfg.vmid);

    // 3. Register contexts, allocate BOs (GTT staging + VRAM dst + VRAM code + GTT SDMA IB),
    //    and map into GMC v8 GPUVM + TLB flush
    let ctx_work = 10u32;
    let ctx_innocent = 20u32;
    dev.register_context(ctx_work, ContextPriority::Normal)
        .expect("reg ctx 10");
    dev.register_context(ctx_innocent, ContextPriority::Low)
        .expect("reg ctx 20");

    let bo_src = dev
        .create_bo(
            ctx_work,
            BoPlacement::Gtt,
            PhysAddr::new(0x0000_0000_4100_0000),
            GPU_PAGE_SIZE,
        )
        .expect("src bo");
    let bo_dst = dev
        .create_bo(
            ctx_work,
            BoPlacement::Vram,
            PhysAddr::new(0x0000_0000_4200_0000),
            GPU_PAGE_SIZE,
        )
        .expect("dst bo");
    let bo_code = dev
        .create_bo(
            ctx_work,
            BoPlacement::Vram,
            PhysAddr::new(0x0000_0000_4000_0000),
            GPU_PAGE_SIZE,
        )
        .expect("code bo");
    let bo_sdma_ib = dev
        .create_bo(
            ctx_work,
            BoPlacement::Gtt,
            PhysAddr::new(0x0000_0000_4300_0000),
            GPU_PAGE_SIZE,
        )
        .expect("sdma ib bo");
    let bo_innocent = dev
        .create_bo(
            ctx_innocent,
            BoPlacement::Gtt,
            PhysAddr::new(0x0000_0000_4500_0000),
            GPU_PAGE_SIZE,
        )
        .expect("innocent gtt bo");

    let src_va = GpuVa::new(0x0000_0001_0020_0000);
    let dst_va = GpuVa::new(0x0000_0001_0040_0000);
    let code_va = GpuVa::new(0x0000_0001_0000_0000);
    let sdma_ib_va = GpuVa::new(0x0000_0001_0060_0000);
    let innocent_va = GpuVa::new(0x0000_0001_00A0_0000);

    let rw = PteFlags::VALID
        .with(PteFlags::READABLE)
        .with(PteFlags::WRITEABLE);
    let rx = PteFlags::VALID
        .with(PteFlags::READABLE)
        .with(PteFlags::EXECUTABLE);

    dev.map_bo_and_flush(bo_src, ctx_work, src_va, rw, &mut bus)
        .expect("map src");
    dev.map_bo_and_flush(bo_dst, ctx_work, dst_va, rw, &mut bus)
        .expect("map dst");
    dev.map_bo_and_flush(bo_code, ctx_work, code_va, rx, &mut bus)
        .expect("map code");
    dev.map_bo_and_flush(bo_sdma_ib, ctx_work, sdma_ib_va, rw, &mut bus)
        .expect("map sdma_ib");
    dev.map_bo_and_flush(bo_innocent, ctx_innocent, innocent_va, rw, &mut bus)
        .expect("map innocent");

    // 4. Create timeline syncobj: Compute job MUST wait for SDMA upload (point 1) before admission
    let timeline = dev.create_syncobj(ctx_work, 0).expect("syncobj");
    let wait_sdma = [TimelinePoint::new(timeline, 1)];
    let sig_sdma = TimelinePoint::new(timeline, 1);
    let sig_compute = TimelinePoint::new(timeline, 2);

    let mut sdma_ib_buf = [0u32; 16];
    let mut sdma_b = SdmaV3Builder::new(&mut sdma_ib_buf);
    sdma_b
        .emit_copy_linear(src_va, dst_va, 4096)
        .expect("sdma copy");
    sdma_b.pad_to_dwords(8, false).expect("pad sdma");
    let sdma_ib = sdma_b.as_dwords();

    let mut pm4_buf = [0u32; 128];
    let mut pm4 = Pm4Builder::new(&mut pm4_buf);
    let sgprs = [0u32; 14];
    let disp_desc = ComputeDispatchDesc {
        code_va,
        pgm_rsrc1: 0x00AF_0081,
        pgm_rsrc2: 0x0000_139C,
        total_lds_bytes: 512,
        user_sgprs: &sgprs,
        grid_dim: [256, 1, 1],
        block_dim: [64, 1, 1],
    };
    pm4.emit_compute_dispatch_ib(&disp_desc)
        .expect("emit compute");
    let compute_ib = pm4.as_dwords();

    // Premature Compute dispatch BEFORE SDMA upload completes must be refused
    assert_eq!(
        dev.dispatch_compute_ib(
            ctx_work,
            &disp_desc,
            compute_ib,
            &[bo_code, bo_dst],
            &wait_sdma,
            Some(sig_compute),
            100,
            2_000,
        ),
        Err(DriverError::PermissionDenied)
    );

    // 5. Dispatch SDMA upload job -> doorbell WPTR written -> BOs pinned by SDMA fence
    let sdma_receipt = dev
        .dispatch_sdma_ib(
            ctx_work,
            sdma_ib_va,
            sdma_ib,
            &[bo_src, bo_dst, bo_sdma_ib],
            &[],
            Some(sig_sdma),
            105,
            2_000,
            &mut bus,
        )
        .expect("dispatch sdma");
    assert_eq!(
        bus.peek(MM_SDMA0_GFX_RB_WPTR),
        sdma_receipt.doorbell.wptr_value
    );
    assert!(
        dev.bo_table()
            .get(bo_dst)
            .expect("dst bo")
            .has_active_fences()
    );

    // Premature BO free while SDMA fence is in-flight MUST be refused!
    assert_eq!(
        dev.release_bo_and_flush(bo_dst, ctx_work, &mut bus),
        Err(DriverError::PermissionDenied)
    );
    // Compute still blocked while SDMA_TRAP has not arrived
    assert_eq!(
        dev.sync_table().check_wait_dep(wait_sdma[0]),
        Ok(SyncDependencyStatus::Pending {
            ring: Some(PolarisRingKind::Sdma(0)),
            fence_seq: Some(sdma_receipt.fence.seq),
        })
    );

    // 6. Deliver IH SDMA_TRAP (224) -> retires SDMA fence, unblocks timeline point 1, releases SDMA BO pins
    let mut ih_ring = [0u32; 32];
    ih_ring[0] = u32::from(VISLANDS30_IV_SRCID_SDMA_TRAP);
    ih_ring[1] = sdma_receipt.fence.seq;
    ih_ring[2] = (ctx_work << 16) | (u32::from(cfg.vmid) << 8);
    let out0 = dev
        .poll_ih_event(&ih_ring, 16, &mut bus)
        .expect("poll ih0")
        .expect("sdma trap iv");
    assert_eq!(
        out0.completion.expect("summary0").timeline_points_advanced,
        1
    );
    assert_eq!(
        dev.sdma_fences().query(sdma_receipt.fence.seq),
        FenceState::Signaled
    );
    assert!(
        !dev.bo_table()
            .get(bo_src)
            .expect("src bo")
            .has_active_fences()
    );

    // Free bo_src now that SDMA upload finished
    assert_eq!(dev.release_bo_and_flush(bo_src, ctx_work, &mut bus), Ok(0));

    // 7. Now Compute dispatch passes cross-ring wait dependency!
    let mec_receipt = dev
        .dispatch_compute_ib(
            ctx_work,
            &disp_desc,
            compute_ib,
            &[bo_code, bo_dst],
            &wait_sdma,
            Some(sig_compute),
            120,
            2_000,
        )
        .expect("dispatch compute");

    // Deliver IH CP_EOP (181) -> signals Compute fence & timeline point 2
    ih_ring[4] = u32::from(VISLANDS30_IV_SRCID_CP_EOP);
    ih_ring[5] = mec_receipt.fence.seq;
    ih_ring[6] = (ctx_work << 16) | (u32::from(cfg.vmid) << 8) | 1;
    let out1 = dev
        .poll_ih_event(&ih_ring, 32, &mut bus)
        .expect("poll ih1")
        .expect("cp_eop iv");
    assert_eq!(
        out1.completion.expect("summary1").timeline_points_advanced,
        1
    );
    assert_eq!(
        dev.mec_fences().query(mec_receipt.fence.seq),
        FenceState::Signaled
    );
    assert_eq!(dev.recovery().state(), RecoveryState::Idle);

    // Free remaining ctx_work BOs cleanly before fault injection
    assert_eq!(dev.release_bo_and_flush(bo_dst, ctx_work, &mut bus), Ok(0));

    // 8. Inject VM_FAULT (src_id=146) + VRAM_LOST -> recover -> verify guilty banned & innocent survives
    dev.enqueue_job(ctx_innocent, 0x9001, 32, 200)
        .expect("innocent queued job");
    let fault_va = GpuVa::new(0x0000_0005_DEAD_0000);
    let fault_status =
        encode_gmc8_fault_status(cfg.vmid, 0x11, Gmc8FaultAccess::Write, 0x048, false)
            .expect("fault status");
    bus.seed(
        MM_VM_CONTEXT1_PROTECTION_FAULT_ADDR,
        (fault_va.raw() >> 12) as u32,
    )
    .expect("seed fault addr");
    bus.seed(MM_VM_CONTEXT1_PROTECTION_FAULT_STATUS, fault_status)
        .expect("seed fault status");

    ih_ring[8] = u32::from(VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT);
    ih_ring[9] = 0xDEAD;
    ih_ring[10] = (ctx_work << 16) | (u32::from(cfg.vmid) << 8);
    let out_fault = dev
        .poll_ih_event(&ih_ring, 48, &mut bus)
        .expect("poll fault")
        .expect("fault iv");
    assert!(out_fault.iv.source.is_vm_fault());
    assert_eq!(
        out_fault.vm_fault.expect("decoded fault").fault_va,
        fault_va
    );
    assert_eq!(dev.recovery().state(), RecoveryState::VmFaulted);
    assert!(!dev.recovery().can_accept_submission());

    dev.recover_from_fault(Some(ctx_work), true, &mut bus)
        .expect("recover from fault");
    assert_eq!(dev.state(), DeviceLifecycleState::Operational);
    assert_eq!(dev.recovery().state(), RecoveryState::Idle);
    assert_eq!(dev.recovery().vram_lost_counter(), 1);
    // Guilty context banned and its remaining BOs/syncobjs torn down; innocent GTT BO survives
    assert_eq!(
        dev.enqueue_job(ctx_work, 0xBAD, 16, 210),
        Err(DriverError::DeviceLost)
    );
    assert!(dev.bo_table().get(bo_code).is_none());
    assert!(dev.bo_table().get(bo_innocent).is_some());
    assert!(!dev.bo_table().get(bo_innocent).expect("innocent").vram_lost);
    assert_eq!(dev.scheduler().pending_jobs(), 1);

    // 9. Clean suspend -> resume -> shutdown releases all remaining resources
    dev.suspend(&mut bus).expect("suspend");
    dev.resume(&mut bus).expect("resume");
    let teardown = dev.shutdown(&mut bus).expect("shutdown");
    assert_eq!(teardown.bos_freed, 1); // bo_innocent
    assert_eq!(dev.state(), DeviceLifecycleState::Stopped);
    assert_eq!(dev.ip_status(), IpBlockStatus::EMPTY);
    assert_eq!(dev.bo_table().live_count(), 0);
    assert_eq!(dev.sync_table().live_count(), 0);
    assert_eq!(bus.peek(MM_IH_RB_CNTL), 0);
    assert_eq!(bus.peek(MM_SDMA0_GFX_RB_CNTL), 0);
    assert_eq!(bus.peek(MM_VM_CONTEXT1_CNTL), 0);
}
