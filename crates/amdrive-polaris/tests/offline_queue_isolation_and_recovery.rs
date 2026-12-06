//! Offline Multi-Context Polaris 10 (`gfx803`) Queue Lifecycle, HQD Doorbell Isolation,
//! Fair Priority Scheduling, Interrupt Routing & Fault Recovery Integration Test.
//!
//! Strictly offline (`MockMmioBus` + `#![forbid(unsafe_code)]` + zero `unwrap()`):
//! never touches host PCI BARs, `/dev/mem`, `amdrive.ko` load, or live display GPU `0000:03:00.0`.
//! Offline tests prove `UNIT_PASS`, NEVER `NATIVE_HARDWARE_PASS` (`AGENTS.md` §§5–6).

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use amdrive_core::{DriverError, PhysAddr};
use amdrive_polaris::ih::{
    IhRingCursor, VISLANDS30_IV_SRCID_CP_EOP, VISLANDS30_IV_SRCID_GFX_MEM_PROT_FAULT,
    VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT, VISLANDS30_IV_SRCID_SDMA_TRAP,
};
use amdrive_polaris::mmio::{
    CP_HQD_ACTIVE_MASK, MM_CP_HQD_ACTIVE, MM_CP_HQD_PQ_DOORBELL_CONTROL, MM_CP_HQD_VMID,
    MM_SDMA0_GFX_DOORBELL, MM_SDMA1_GFX_DOORBELL, MockMmioBus,
};
use amdrive_polaris::queue::{
    POLARIS_MEC_HQD_SLOTS, POLARIS_SDMA_QUEUE_SLOTS, PolarisQueueManager, QueueEngine,
    QueueFaultReason, QueueIrqOutcome, QueueState,
};
use amdrive_polaris::ring::{
    AMDGPU_DOORBELL_MEC_RING0, AMDGPU_DOORBELL_SDMA_ENGINE0, AMDGPU_DOORBELL_SDMA_ENGINE1,
    PolarisRingKind,
};
use amdrive_polaris::scheduler::ContextPriority;

#[test]
fn offline_multi_context_queue_lifecycle_preempt_remap_and_doorbell_isolation() {
    let mut mgr = PolarisQueueManager::<12>::new();
    let mut bus = MockMmioBus::<64, 256>::new();

    // Exhaust all 8 Compute MEC HQD slots across distinct contexts and verify unique doorbells.
    let mut mec_queues = [None; POLARIS_MEC_HQD_SLOTS];
    for (idx, slot_out) in mec_queues.iter_mut().enumerate() {
        let ctx_id = 100 + idx as u32;
        let vmid = 1 + (idx as u8);
        let qid = mgr
            .create_queue(
                ctx_id,
                vmid,
                QueueEngine::ComputeMec,
                ContextPriority::Normal,
                PhysAddr::new(0x0000_0000_3000_0000 + (idx as u64) * 0x1000),
                64,
            )
            .expect("create mec slot");
        let desc = mgr.queue(qid).expect("desc");
        assert_eq!(desc.slot.slot_index, idx as u8);
        assert_eq!(
            desc.slot.doorbell_index,
            AMDGPU_DOORBELL_MEC_RING0 + idx as u32
        );
        assert_eq!(
            mgr.doorbell_owner(QueueEngine::ComputeMec, idx as u8),
            Some((ctx_id, qid))
        );
        *slot_out = Some((ctx_id, qid));
    }

    // 9th Compute MEC queue must fail cleanly with OutOfMemory (all 8 HQDs occupied).
    assert_eq!(
        mgr.create_queue(
            999,
            10,
            QueueEngine::ComputeMec,
            ContextPriority::Normal,
            PhysAddr::new(0x0000_0000_3010_0000),
            64,
        ),
        Err(DriverError::OutOfMemory)
    );

    // Exhaust both SDMA engines (`SDMA0`, `SDMA1`) and verify unique doorbells.
    let q_sdma0 = mgr
        .create_queue(
            500,
            11,
            QueueEngine::Sdma,
            ContextPriority::High,
            PhysAddr::new(0x0000_0000_3100_0000),
            64,
        )
        .expect("sdma0");
    let q_sdma1 = mgr
        .create_queue(
            501,
            12,
            QueueEngine::Sdma,
            ContextPriority::Normal,
            PhysAddr::new(0x0000_0000_3101_0000),
            64,
        )
        .expect("sdma1");
    assert_eq!(
        mgr.create_queue(
            502,
            13,
            QueueEngine::Sdma,
            ContextPriority::Low,
            PhysAddr::new(0x0000_0000_3102_0000),
            64,
        ),
        Err(DriverError::OutOfMemory)
    );
    assert_eq!(
        mgr.queue(q_sdma0).expect("s0").slot.doorbell_index,
        AMDGPU_DOORBELL_SDMA_ENGINE0
    );
    assert_eq!(
        mgr.queue(q_sdma1).expect("s1").slot.doorbell_index,
        AMDGPU_DOORBELL_SDMA_ENGINE1
    );
    assert_eq!(POLARIS_SDMA_QUEUE_SLOTS, 2);

    // Map & activate MEC slot 0 (ctx 100) and MEC slot 1 (ctx 101) + both SDMA queues.
    let (ctx0, q0) = mec_queues[0].expect("q0");
    let (ctx1, q1) = mec_queues[1].expect("q1");
    let slot0 = mgr.map_queue(q0, ctx0, &mut bus).expect("map q0");
    mgr.activate_queue(q0, ctx0, &mut bus).expect("act q0");
    let slot1 = mgr.map_queue(q1, ctx1, &mut bus).expect("map q1");
    mgr.activate_queue(q1, ctx1, &mut bus).expect("act q1");
    mgr.map_queue(q_sdma0, 500, &mut bus).expect("map sdma0");
    mgr.activate_queue(q_sdma0, 500, &mut bus)
        .expect("act sdma0");
    mgr.map_queue(q_sdma1, 501, &mut bus).expect("map sdma1");
    mgr.activate_queue(q_sdma1, 501, &mut bus)
        .expect("act sdma1");

    assert_ne!(bus.peek(MM_SDMA0_GFX_DOORBELL), 0);
    assert_ne!(bus.peek(MM_SDMA1_GFX_DOORBELL), 0);

    // Doorbell isolation checks:
    // 1. ctx1 cannot ring ctx0's doorbell.
    assert_eq!(
        mgr.ring_doorbell_direct(q0, ctx1, slot0.doorbell_index, 16, &mut bus),
        Err(DriverError::PermissionDenied)
    );
    // 2. ctx0 cannot pass slot1's doorbell index against q0.
    assert_eq!(
        mgr.ring_doorbell_direct(q0, ctx0, slot1.doorbell_index, 16, &mut bus),
        Err(DriverError::PermissionDenied)
    );
    assert_eq!(mgr.doorbell_violation_count(), 2);

    // 3. Owner ctx0 ringing its own doorbell succeeds cleanly.
    let db_ok = mgr
        .ring_doorbell_direct(q0, ctx0, slot0.doorbell_index, 16, &mut bus)
        .expect("owner ring ok");
    assert_eq!(db_ok.doorbell_index, slot0.doorbell_index);
    assert_eq!(db_ok.wptr_value, 16);

    // Preempt q0 cleanly (`Active -> Preempted`), then re-map & re-activate (`Preempted -> Mapped -> Active`).
    assert_eq!(
        mgr.begin_drain(q0, ctx0, &mut bus),
        Ok(QueueState::Preempted)
    );
    assert_eq!(bus.peek(MM_CP_HQD_ACTIVE), 0);
    mgr.map_queue(q0, ctx0, &mut bus).expect("remap q0");
    assert_eq!(mgr.queue_state(q0), Some(QueueState::Mapped));
    mgr.activate_queue(q0, ctx0, &mut bus)
        .expect("reactivate q0");
    assert_eq!(mgr.queue_state(q0), Some(QueueState::Active));
    assert_eq!(bus.peek(MM_CP_HQD_ACTIVE), CP_HQD_ACTIVE_MASK);

    // Destroy q0 after preemption and verify slot 0 is immediately reusable by a new context.
    assert_eq!(
        mgr.begin_drain(q0, ctx0, &mut bus),
        Ok(QueueState::Preempted)
    );
    assert_eq!(
        mgr.destroy_queue(q0, ctx0, &mut bus),
        Ok(QueueState::Destroyed)
    );
    assert_eq!(bus.peek(MM_CP_HQD_PQ_DOORBELL_CONTROL), 0);
    assert_eq!(bus.peek(MM_CP_HQD_VMID), 0);

    let q_reused = mgr
        .create_queue(
            777,
            14,
            QueueEngine::ComputeMec,
            ContextPriority::High,
            PhysAddr::new(0x0000_0000_3400_0000),
            64,
        )
        .expect("reallocate freed slot 0");
    assert_eq!(mgr.queue(q_reused).expect("reused").slot.slot_index, 0);
    assert_eq!(
        mgr.doorbell_owner(QueueEngine::ComputeMec, 0),
        Some((777, q_reused))
    );
}

#[test]
fn offline_fault_isolation_ih_routing_and_priority_fairness_without_poisoning_peers() {
    let mut mgr = PolarisQueueManager::<10>::with_fairness_burst(2);
    let mut bus = MockMmioBus::<64, 256>::new();

    // Context A (ctx=10, vmid=2): High priority Compute + SDMA queues (will fault!)
    let q_a_mec = mgr
        .create_queue(
            10,
            2,
            QueueEngine::ComputeMec,
            ContextPriority::High,
            PhysAddr::new(0x0000_0000_3200_0000),
            128,
        )
        .expect("a mec");
    let q_a_sdma = mgr
        .create_queue(
            10,
            2,
            QueueEngine::Sdma,
            ContextPriority::High,
            PhysAddr::new(0x0000_0000_3201_0000),
            64,
        )
        .expect("a sdma");

    // Context B (ctx=20, vmid=3): Normal priority Compute queue (innocent peer!)
    let q_b_mec = mgr
        .create_queue(
            20,
            3,
            QueueEngine::ComputeMec,
            ContextPriority::Normal,
            PhysAddr::new(0x0000_0000_3202_0000),
            128,
        )
        .expect("b mec");

    // Context C (ctx=30, vmid=4): Low priority SDMA queue (innocent peer!)
    let q_c_sdma = mgr
        .create_queue(
            30,
            4,
            QueueEngine::Sdma,
            ContextPriority::Low,
            PhysAddr::new(0x0000_0000_3203_0000),
            64,
        )
        .expect("c sdma");

    for (qid, ctx) in [(q_a_mec, 10), (q_a_sdma, 10), (q_b_mec, 20), (q_c_sdma, 30)] {
        mgr.map_queue(qid, ctx, &mut bus).expect("map");
        mgr.activate_queue(qid, ctx, &mut bus).expect("act");
    }
    assert_eq!(mgr.active_queue_count(), 4);

    // Enqueue burst on High queues + pending work on Normal & Low peers.
    mgr.enqueue_submission(q_a_mec, 10).expect("a1");
    mgr.enqueue_submission(q_a_mec, 10).expect("a2");
    mgr.enqueue_submission(q_a_sdma, 10).expect("as1");
    mgr.enqueue_submission(q_b_mec, 20).expect("b1");
    mgr.enqueue_submission(q_b_mec, 20).expect("b2");
    mgr.enqueue_submission(q_c_sdma, 30).expect("c1");

    // Verify anti-starvation fairness: 2 High dispatches -> yields 1 turn to Normal Context B!
    let t1 = mgr
        .schedule_next_dispatch(&mut bus)
        .expect("s1")
        .expect("t1");
    let t2 = mgr
        .schedule_next_dispatch(&mut bus)
        .expect("s2")
        .expect("t2");
    let t3 = mgr
        .schedule_next_dispatch(&mut bus)
        .expect("s3")
        .expect("t3");
    assert_eq!(t1.priority, ContextPriority::High);
    assert_eq!(t2.priority, ContextPriority::High);
    assert_eq!(t3.queue_id, q_b_mec);
    assert_eq!(t3.context_id, 20);

    // Build an IH v3.0 ring with 4 entries:
    //  [0] GFX_MEM_PROT_FAULT (147) for guilty Context A (vmid=2, pasid=10)
    //  [1] CP_EOP (181) for innocent Context B (ring_id=1, vmid=3, pasid=20)
    //  [2] SDMA_TRAP (224) for innocent Context C (ring_id=1, vmid=4, pasid=30)
    //  [3] GFX_PAGE_INV_FAULT (146) for unmapped vmid=9 (ignored gracefully)
    let b_slot = mgr.queue(q_b_mec).expect("b desc").slot.slot_index;
    let c_slot = mgr.queue(q_c_sdma).expect("c desc").slot.slot_index;

    let mut ih_ring = [0u32; 16]; // 64 bytes = 4 IV entries
    ih_ring[0] = u32::from(VISLANDS30_IV_SRCID_GFX_MEM_PROT_FAULT);
    ih_ring[1] = 0xDEAD;
    ih_ring[2] = (10u32 << 16) | (2u32 << 8);

    ih_ring[4] = u32::from(VISLANDS30_IV_SRCID_CP_EOP);
    ih_ring[5] = t3.fence_seq;
    ih_ring[6] = (20u32 << 16) | (3u32 << 8) | u32::from(b_slot);

    ih_ring[8] = u32::from(VISLANDS30_IV_SRCID_SDMA_TRAP);
    ih_ring[9] = 1;
    ih_ring[10] = (30u32 << 16) | (4u32 << 8) | u32::from(c_slot);

    ih_ring[12] = u32::from(VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT);
    ih_ring[13] = 0x1;
    ih_ring[14] = (99u32 << 16) | (9u32 << 8);

    let mut ih_cursor = IhRingCursor::new(64).expect("ih cursor");

    // 1. Deliver Context A's VM protection fault -> isolates ONLY Context A's 2 queues!
    let iv0 = ih_cursor
        .pop_next(&ih_ring, 16)
        .expect("pop0")
        .expect("iv0");
    let fault_out = mgr.route_ih_interrupt(iv0, &mut bus).expect("route fault");
    assert_eq!(
        fault_out,
        QueueIrqOutcome::FaultIsolated {
            guilty_vmid: 2,
            guilty_pasid: 10,
            reason: QueueFaultReason::VmMemProtFault,
            faulted_queues: 2,
            unaffected_active_queues: 2,
        }
    );
    assert_eq!(mgr.queue_state(q_a_mec), Some(QueueState::Faulted));
    assert_eq!(mgr.queue_state(q_a_sdma), Some(QueueState::Faulted));
    assert_eq!(
        mgr.last_error(q_a_mec).map(|e| e.reason),
        Some(QueueFaultReason::VmMemProtFault)
    );
    assert_eq!(
        mgr.enqueue_submission(q_a_mec, 10),
        Err(DriverError::DeviceLost)
    );

    // Unrelated contexts B and C remain completely healthy and Active!
    assert_eq!(mgr.queue_state(q_b_mec), Some(QueueState::Active));
    assert_eq!(mgr.queue_state(q_c_sdma), Some(QueueState::Active));

    // Dispatch remaining work from Context B and Context C while Context A is faulted.
    let t_b2 = mgr
        .schedule_next_dispatch(&mut bus)
        .expect("sb2")
        .expect("tb2");
    assert_eq!(t_b2.queue_id, q_b_mec);
    let t_c1 = mgr
        .schedule_next_dispatch(&mut bus)
        .expect("sc1")
        .expect("tc1");
    assert_eq!(t_c1.queue_id, q_c_sdma);

    // 2. Deliver Context B CP_EOP & Context C SDMA_TRAP through IH cursor.
    let iv1 = ih_cursor
        .pop_next(&ih_ring, 32)
        .expect("pop1")
        .expect("iv1");
    assert_eq!(
        mgr.route_ih_interrupt(iv1, &mut bus).expect("route b eop"),
        QueueIrqOutcome::Completed {
            queue_id: q_b_mec,
            context_id: 20,
            ring_kind: PolarisRingKind::ComputeMec(b_slot),
            fence_seq: t3.fence_seq,
            drained_to_preempted: false,
        }
    );

    // Start draining Context C before its SDMA_TRAP arrives -> SDMA_TRAP completes drain to Preempted!
    assert_eq!(
        mgr.begin_drain(q_c_sdma, 30, &mut bus),
        Ok(QueueState::Draining)
    );
    let iv2 = ih_cursor
        .pop_next(&ih_ring, 48)
        .expect("pop2")
        .expect("iv2");
    assert_eq!(
        mgr.route_ih_interrupt(iv2, &mut bus).expect("route c sdma"),
        QueueIrqOutcome::Completed {
            queue_id: q_c_sdma,
            context_id: 30,
            ring_kind: PolarisRingKind::Sdma(c_slot),
            fence_seq: 1,
            drained_to_preempted: true,
        }
    );
    assert_eq!(mgr.queue_state(q_c_sdma), Some(QueueState::Preempted));

    // 3. Context A recovers by destroying its faulted queues and creating a fresh queue on slot 0.
    assert_eq!(
        mgr.destroy_queue(q_a_mec, 10, &mut bus),
        Ok(QueueState::Destroyed)
    );
    assert_eq!(
        mgr.destroy_queue(q_a_sdma, 10, &mut bus),
        Ok(QueueState::Destroyed)
    );
    let q_a_recovered = mgr
        .create_queue(
            10,
            2,
            QueueEngine::ComputeMec,
            ContextPriority::Normal,
            PhysAddr::new(0x0000_0000_3300_0000),
            64,
        )
        .expect("recreate a");
    mgr.map_queue(q_a_recovered, 10, &mut bus)
        .expect("map recovered");
    mgr.activate_queue(q_a_recovered, 10, &mut bus)
        .expect("act recovered");
    assert_eq!(mgr.queue_state(q_a_recovered), Some(QueueState::Active));
    assert_eq!(mgr.queue_state(q_b_mec), Some(QueueState::Active));

    // 4. Unmatched fault on vmid 9 leaves both Active queues untouched.
    let iv3 = ih_cursor.pop_next(&ih_ring, 0).expect("pop3").expect("iv3");
    assert_eq!(
        mgr.route_ih_interrupt(iv3, &mut bus).expect("route vmid9"),
        QueueIrqOutcome::FaultIsolated {
            guilty_vmid: 9,
            guilty_pasid: 99,
            reason: QueueFaultReason::VmPageInvalidFault,
            faulted_queues: 0,
            unaffected_active_queues: 2,
        }
    );
}
