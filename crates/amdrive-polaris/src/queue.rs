//! Polaris 10 (`gfx803`) Compute / SDMA Queue Lifecycle FSM, HQD Doorbell Isolation,
//! Fair Priority Scheduling & Fault Isolation (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Hardware references (`torvalds/linux@693c2e04e3f1d4c59af236e1211b7b8cb165a790`):
//! - `drivers/gpu/drm/amd/include/asic_reg/gca/gfx_8_0_d.h` & `gfx_8_0_sh_mask.h`:
//!   `mmCP_HQD_ACTIVE` (`0x3247`), `mmCP_HQD_VMID` (`0x3248`), `mmCP_HQD_PIPE_PRIORITY` (`0x324A`),
//!   `mmCP_HQD_QUEUE_PRIORITY` (`0x324B`), `mmCP_HQD_PQ_BASE` (`0x324D`), `mmCP_HQD_PQ_BASE_HI` (`0x324E`),
//!   `mmCP_HQD_PQ_RPTR` (`0x324F`), `mmCP_HQD_PQ_DOORBELL_CONTROL` (`0x3254`),
//!   `mmCP_HQD_PQ_WPTR` (`0x3255`), `mmCP_HQD_DEQUEUE_REQUEST` (`0x325D`).
//! - `drivers/gpu/drm/amd/include/asic_reg/oss/oss_3_0_d.h` & `oss_3_0_sh_mask.h`:
//!   `mmSRBM_GFX_CNTL` (`0x0391`), `mmSDMA{0,1}_GFX_RB_*`, `mmSDMA{0,1}_GFX_DOORBELL`.
//! - `drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gfx_v8.c`: `kgd_hqd_load()`, `kgd_hqd_destroy()`.
//! - `drivers/gpu/drm/amd/amdgpu/amdgpu_doorbell.h`: `AMDGPU_DOORBELL_MEC_RING0` (`0x010`),
//!   `AMDGPU_DOORBELL_SDMA_ENGINE0` (`0x1E0`), `AMDGPU_DOORBELL_SDMA_ENGINE1` (`0x1E1`).

use amdrive_core::{DriverError, DriverResult, PhysAddr};

use crate::ih::{PolarisIrqSource, PolarisIvEntry};
use crate::mmio::{
    CP_HQD_ACTIVE_MASK, CP_HQD_DEQUEUE_REQUEST_DRAIN_WAVES, CP_HQD_DEQUEUE_REQUEST_RESET_WAVES,
    CP_HQD_PIPE_PRIORITY_MASK, CP_HQD_PQ_DOORBELL_CONTROL_EN_MASK,
    CP_HQD_PQ_DOORBELL_CONTROL_OFFSET_MASK, CP_HQD_PQ_DOORBELL_CONTROL_OFFSET_SHIFT,
    CP_HQD_QUEUE_PRIORITY_MASK, CP_HQD_VMID_MASK, MM_CP_HQD_ACTIVE, MM_CP_HQD_DEQUEUE_REQUEST,
    MM_CP_HQD_PIPE_PRIORITY, MM_CP_HQD_PQ_BASE, MM_CP_HQD_PQ_BASE_HI,
    MM_CP_HQD_PQ_DOORBELL_CONTROL, MM_CP_HQD_PQ_RPTR, MM_CP_HQD_PQ_WPTR, MM_CP_HQD_QUEUE_PRIORITY,
    MM_CP_HQD_VMID, MM_SDMA0_GFX_DOORBELL, MM_SDMA0_GFX_IB_CNTL, MM_SDMA0_GFX_RB_BASE,
    MM_SDMA0_GFX_RB_BASE_HI, MM_SDMA0_GFX_RB_CNTL, MM_SDMA0_GFX_RB_RPTR, MM_SDMA0_GFX_RB_WPTR,
    MM_SRBM_GFX_CNTL, MmioBus, SDMA_GFX_DOORBELL_ENABLE_MASK, SDMA_GFX_IB_CNTL_IB_ENABLE_MASK,
    SDMA_GFX_RB_CNTL_RB_ENABLE_MASK, SDMA_GFX_RB_CNTL_RB_VMID_SHIFT, encode_srbm_gfx_cntl,
    sdma_engine_reg,
};
use crate::ring::{
    AMDGPU_DOORBELL_MEC_RING0, AMDGPU_DOORBELL_SDMA_ENGINE0, AMDGPU_DOORBELL_SDMA_ENGINE1,
    DoorbellCommit, PolarisRingKind,
};
use crate::scheduler::ContextPriority;
use crate::vm::GPU_PAGE_SIZE;

/// Maximum Compute MEC HQD slots managed on Polaris 10 ME1 (2 pipes x 4 queues = 8 slots).
pub const POLARIS_MEC_HQD_SLOTS: usize = 8;

/// Maximum SDMA v3.1 engine queue slots on Polaris 10 (`SDMA0`, `SDMA1`).
pub const POLARIS_SDMA_QUEUE_SLOTS: usize = 2;

/// Default maximum consecutive `High`-priority dispatches before yielding one turn
/// to waiting `Normal`/`Low` queues to prevent indefinite starvation.
pub const DEFAULT_MAX_HIGH_PRIORITY_BURST: u32 = 3;

/// Strongly-typed non-zero identifier for a Polaris Compute or SDMA hardware queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct QueueId(u32);

impl QueueId {
    #[inline]
    pub const fn new(raw: u32) -> Option<Self> {
        if raw == 0 { None } else { Some(Self(raw)) }
    }

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Hardware engine class backed by a Polaris 10 queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueueEngine {
    /// Compute MEC Hardware Queue Descriptor (`ME1`, `pipe 0..2`, `queue 0..4`).
    ComputeMec,
    /// System DMA v3.1 ring (`SDMA0` or `SDMA1`).
    Sdma,
}

/// Strict Polaris 10 Compute / SDMA queue lifecycle FSM state.
///
/// Legal lifecycle transitions:
/// `Created -> Mapped -> Active -> Draining -> Preempted -> Destroyed`
/// with re-map `Preempted -> Mapped`, fault path `Mapped | Active | Draining -> Faulted -> Destroyed`,
/// and early teardown `Created | Mapped -> Destroyed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum QueueState {
    /// Queue allocated with isolated HQD & doorbell slot; registers not yet programmed.
    Created = 0,
    /// HQD / SDMA ring registers programmed in MMIO while inactive (`ACTIVE = 0`).
    Mapped = 1,
    /// Queue active (`ACTIVE = 1`, doorbell enabled), eligible for scheduling & submission.
    Active = 2,
    /// Refusing new submissions while draining in-flight commands prior to preemption/teardown.
    Draining = 3,
    /// Cleanly deactivated (`ACTIVE = 0`), context remains healthy; may re-map or destroy.
    Preempted = 4,
    /// Queue latched an isolated fault; HQD torn down and work cancelled without poisoning peers.
    Faulted = 5,
    /// Queue destroyed and HQD/doorbell slot returned to free pool.
    Destroyed = 6,
}

/// Exclusive HQD and doorbell slot assignment owned by a single queue & context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HqdDoorbellSlot {
    pub engine: QueueEngine,
    pub slot_index: u8,
    pub me_id: u8,
    pub pipe_id: u8,
    pub hw_queue_id: u8,
    pub doorbell_index: u32,
    pub doorbell_byte_offset: u32,
    pub ring_kind: PolarisRingKind,
}

impl HqdDoorbellSlot {
    /// Constructs the verified Polaris 10 HQD + doorbell descriptor for a Compute MEC slot (`0..8`).
    pub const fn compute_mec(slot_index: u8) -> Option<Self> {
        if slot_index >= POLARIS_MEC_HQD_SLOTS as u8 {
            return None;
        }
        let pipe_id = slot_index / 4;
        let hw_queue_id = slot_index % 4;
        let doorbell_index = AMDGPU_DOORBELL_MEC_RING0 + slot_index as u32;
        Some(Self {
            engine: QueueEngine::ComputeMec,
            slot_index,
            me_id: 1,
            pipe_id,
            hw_queue_id,
            doorbell_index,
            doorbell_byte_offset: doorbell_index * 4,
            ring_kind: PolarisRingKind::ComputeMec(slot_index),
        })
    }

    /// Constructs the verified Polaris 10 SDMA v3.1 engine + doorbell descriptor (`0` or `1`).
    pub const fn sdma(engine_idx: u8) -> Option<Self> {
        let doorbell_index = match engine_idx {
            0 => AMDGPU_DOORBELL_SDMA_ENGINE0,
            1 => AMDGPU_DOORBELL_SDMA_ENGINE1,
            _ => return None,
        };
        Some(Self {
            engine: QueueEngine::Sdma,
            slot_index: engine_idx,
            me_id: 0,
            pipe_id: 0,
            hw_queue_id: engine_idx,
            doorbell_index,
            doorbell_byte_offset: doorbell_index * 4,
            ring_kind: PolarisRingKind::Sdma(engine_idx),
        })
    }
}

/// Root cause recorded when a queue enters [`QueueState::Faulted`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueueFaultReason {
    /// Polaris IH `GFX_PAGE_INV_FAULT` (`src_id = 146`).
    VmPageInvalidFault,
    /// Polaris IH `GFX_MEM_PROT_FAULT` (`src_id = 147`).
    VmMemProtFault,
    /// Polaris IH `SYS_MEM_PROT_FAULT` (`src_id = 141`).
    SysMemProtFault,
    /// Queue hardware fence watchdog expired.
    WatchdogTimeout,
    /// Submitted IB failed PM4 / SDMA v3.0 validation.
    InvalidCommandPacket,
    /// Unauthorized cross-context or mismatched doorbell ring attempt.
    DoorbellIsolationViolation,
    /// HQD failed to deactivate within poll budget during dequeue.
    HardwareDequeueTimeout,
}

/// Diagnostic error record propagated to callers when a queue faults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueErrorRecord {
    pub queue_id: QueueId,
    pub context_id: u32,
    pub vmid: u8,
    pub reason: QueueFaultReason,
    pub cancelled_pending: u16,
    pub cancelled_inflight: u16,
    pub fault_epoch: u64,
}

/// Ticket returned when the fair priority scheduler selects and dispatches a queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueDispatchTicket {
    pub queue_id: QueueId,
    pub context_id: u32,
    pub vmid: u8,
    pub priority: ContextPriority,
    pub slot: HqdDoorbellSlot,
    pub doorbell: DoorbellCommit,
    pub fence_seq: u32,
}

/// Outcome of routing a Polaris 10 IH v3.0 interrupt vector to the queue manager.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueIrqOutcome {
    /// Fence completion (`CP_EOP` or `SDMA_TRAP`) retired on the owning queue.
    Completed {
        queue_id: QueueId,
        context_id: u32,
        ring_kind: PolarisRingKind,
        fence_seq: u32,
        drained_to_preempted: bool,
    },
    /// GPUVM fault isolated strictly to queues owned by the guilty `(vmid, pasid)`.
    FaultIsolated {
        guilty_vmid: u8,
        guilty_pasid: u16,
        reason: QueueFaultReason,
        faulted_queues: usize,
        unaffected_active_queues: usize,
    },
    /// Interrupt did not match any active/draining queue.
    Ignored { src_id: u8, vmid: u8, ring_id: u8 },
}

/// Read-only descriptor of a managed Polaris 10 hardware queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueDescriptor {
    pub id: QueueId,
    pub context_id: u32,
    pub vmid: u8,
    pub priority: ContextPriority,
    pub state: QueueState,
    pub slot: HqdDoorbellSlot,
    pub ring_base: PhysAddr,
    pub ring_size_dwords: u32,
    pub wptr_dwords: u32,
    pub rptr_dwords: u32,
    pub pending_submissions: u16,
    pub inflight_submissions: u16,
    pub total_dispatched: u32,
    pub total_completed: u32,
    pub next_fence_seq: u32,
    pub last_error: Option<QueueErrorRecord>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DoorbellOwner {
    context_id: u32,
    queue_id: QueueId,
}

/// Fixed-capacity `#![no_std]` Polaris 10 Compute / SDMA Queue Manager.
///
/// Enforces:
/// - Strict queue lifecycle FSM (`Created -> Mapped -> Active -> Draining -> Preempted/Faulted -> Destroyed`),
/// - Exclusive HQD & doorbell slot ownership and per-context isolation,
/// - Weighted priority scheduling (`High > Normal > Low`) with round-robin within tiers and
///   anti-starvation fairness cap (`max_high_burst`),
/// - Per-queue / per-VMID fault isolation that never poisons unrelated healthy contexts.
#[derive(Debug)]
pub struct PolarisQueueManager<const MAX_QUEUES: usize = 10> {
    queues: [Option<QueueDescriptor>; MAX_QUEUES],
    mec_slot_owners: [Option<DoorbellOwner>; POLARIS_MEC_HQD_SLOTS],
    sdma_slot_owners: [Option<DoorbellOwner>; POLARIS_SDMA_QUEUE_SLOTS],
    next_queue_id: u32,
    rr_cursor: usize,
    consecutive_high_dispatches: u32,
    max_high_burst: u32,
    fault_epoch: u64,
    doorbell_violations: u32,
}

impl<const MAX_QUEUES: usize> PolarisQueueManager<MAX_QUEUES> {
    /// Creates an empty queue manager with the default anti-starvation fairness burst (`3`).
    pub const fn new() -> Self {
        Self::with_fairness_burst(DEFAULT_MAX_HIGH_PRIORITY_BURST)
    }

    /// Creates an empty queue manager with a custom `max_high_burst` anti-starvation cap
    /// (`0` is clamped to `1`).
    pub const fn with_fairness_burst(max_high_burst: u32) -> Self {
        let burst = if max_high_burst == 0 {
            1
        } else {
            max_high_burst
        };
        Self {
            queues: [None; MAX_QUEUES],
            mec_slot_owners: [None; POLARIS_MEC_HQD_SLOTS],
            sdma_slot_owners: [None; POLARIS_SDMA_QUEUE_SLOTS],
            next_queue_id: 1,
            rr_cursor: 0,
            consecutive_high_dispatches: 0,
            max_high_burst: burst,
            fault_epoch: 0,
            doorbell_violations: 0,
        }
    }

    /// Resets all queue slots, doorbell ownership, and counters in place (zero stack overhead).
    pub fn reset(&mut self) {
        self.queues = [None; MAX_QUEUES];
        self.mec_slot_owners = [None; POLARIS_MEC_HQD_SLOTS];
        self.sdma_slot_owners = [None; POLARIS_SDMA_QUEUE_SLOTS];
        self.next_queue_id = 1;
        self.rr_cursor = 0;
        self.consecutive_high_dispatches = 0;
        self.fault_epoch = 0;
        self.doorbell_violations = 0;
    }

    /// Allocates a new Compute MEC or SDMA queue in [`QueueState::Created`] with an exclusive
    /// HQD & doorbell slot bound to `(context_id, vmid)`.
    pub fn create_queue(
        &mut self,
        context_id: u32,
        vmid: u8,
        engine: QueueEngine,
        priority: ContextPriority,
        ring_base: PhysAddr,
        ring_size_dwords: u32,
    ) -> DriverResult<QueueId> {
        if context_id == 0
            || vmid == 0
            || vmid >= 16
            || ring_base.raw() == 0
            || !ring_base.raw().is_multiple_of(GPU_PAGE_SIZE)
            || ring_size_dwords < 16
            || !ring_size_dwords.is_power_of_two()
        {
            return Err(DriverError::InvalidArgument);
        }

        let table_idx = self
            .queues
            .iter()
            .position(|q| q.is_none())
            .ok_or(DriverError::OutOfMemory)?;

        let queue_id = QueueId::new(self.next_queue_id).ok_or(DriverError::OutOfMemory)?;
        let slot = self.alloc_doorbell_slot(engine, context_id, queue_id)?;

        self.next_queue_id = self.next_queue_id.wrapping_add(1);
        if self.next_queue_id == 0 {
            self.next_queue_id = 1;
        }

        self.queues[table_idx] = Some(QueueDescriptor {
            id: queue_id,
            context_id,
            vmid,
            priority,
            state: QueueState::Created,
            slot,
            ring_base,
            ring_size_dwords,
            wptr_dwords: 0,
            rptr_dwords: 0,
            pending_submissions: 0,
            inflight_submissions: 0,
            total_dispatched: 0,
            total_completed: 0,
            next_fence_seq: 1,
            last_error: None,
        });

        Ok(queue_id)
    }

    /// Programs the queue's HQD / SDMA ring registers in MMIO while keeping it inactive (`ACTIVE = 0`).
    /// Legal transitions: `Created -> Mapped` and `Preempted -> Mapped`.
    pub fn map_queue(
        &mut self,
        queue_id: QueueId,
        caller_context_id: u32,
        bus: &mut impl MmioBus,
    ) -> DriverResult<HqdDoorbellSlot> {
        let q = self.find_queue_mut(queue_id, caller_context_id)?;
        if !matches!(q.state, QueueState::Created | QueueState::Preempted) {
            return Err(DriverError::InvalidArgument);
        }
        let slot = q.slot;
        let vmid = q.vmid;
        let prio = q.priority;
        let ring_base = q.ring_base;
        let wptr = q.wptr_dwords;
        let rptr = q.rptr_dwords;

        Self::program_queue_mmio(slot, vmid, prio, ring_base, wptr, rptr, bus)?;
        q.state = QueueState::Mapped;
        Ok(slot)
    }

    /// Activates a mapped queue (`Mapped -> Active`), enabling its isolated doorbell and HQD.
    pub fn activate_queue(
        &mut self,
        queue_id: QueueId,
        caller_context_id: u32,
        bus: &mut impl MmioBus,
    ) -> DriverResult<()> {
        let q = self.find_queue_mut(queue_id, caller_context_id)?;
        if q.state != QueueState::Mapped {
            return Err(DriverError::InvalidArgument);
        }
        Self::set_queue_active_mmio(q.slot, q.vmid, true, bus)?;
        q.state = QueueState::Active;
        Ok(())
    }

    /// Enqueues a validated work item onto an `Active` queue owned by `caller_context_id`.
    /// Rejects non-owner contexts (`PermissionDenied`), faulted queues (`DeviceLost`), and
    /// inactive/draining queues (`InvalidArgument`).
    pub fn enqueue_submission(
        &mut self,
        queue_id: QueueId,
        caller_context_id: u32,
    ) -> DriverResult<u16> {
        let q = self.find_queue_mut(queue_id, caller_context_id)?;
        match q.state {
            QueueState::Active => {
                q.pending_submissions = q
                    .pending_submissions
                    .checked_add(1)
                    .ok_or(DriverError::OutOfMemory)?;
                Ok(q.pending_submissions)
            }
            QueueState::Faulted => Err(DriverError::DeviceLost),
            _ => Err(DriverError::InvalidArgument),
        }
    }

    /// Selects the next `Active` queue with pending submissions using fair priority scheduling:
    /// - Normally picks the highest priority tier (`High > Normal > Low`) with round-robin
    ///   across queues of the same tier.
    /// - Once `consecutive_high_dispatches >= max_high_burst` and a `Normal` or `Low` queue
    ///   is waiting, yields one dispatch turn to the highest waiting lower tier to guarantee
    ///   fairness and prevent starvation.
    /// - Advances `wptr`, updates the queue's isolated MMIO WPTR register, and returns the
    ///   [`QueueDispatchTicket`] with doorbell commit metadata.
    pub fn schedule_next_dispatch(
        &mut self,
        bus: &mut impl MmioBus,
    ) -> DriverResult<Option<QueueDispatchTicket>> {
        let has_high = self.has_ready_tier(ContextPriority::High);
        let has_normal = self.has_ready_tier(ContextPriority::Normal);
        let has_low = self.has_ready_tier(ContextPriority::Low);

        let chosen_tier = if has_high
            && self.consecutive_high_dispatches >= self.max_high_burst
            && (has_normal || has_low)
        {
            self.consecutive_high_dispatches = 0;
            if has_normal {
                ContextPriority::Normal
            } else {
                ContextPriority::Low
            }
        } else if has_high {
            self.consecutive_high_dispatches = self.consecutive_high_dispatches.saturating_add(1);
            ContextPriority::High
        } else if has_normal {
            self.consecutive_high_dispatches = 0;
            ContextPriority::Normal
        } else if has_low {
            self.consecutive_high_dispatches = 0;
            ContextPriority::Low
        } else {
            return Ok(None);
        };

        let mut chosen_idx: Option<usize> = None;
        for step in 0..MAX_QUEUES {
            let idx = (self.rr_cursor + step) % MAX_QUEUES;
            if let Some(q) = self.queues[idx]
                && q.state == QueueState::Active
                && q.priority == chosen_tier
                && q.pending_submissions > 0
            {
                chosen_idx = Some(idx);
                self.rr_cursor = (idx + 1) % MAX_QUEUES;
                break;
            }
        }
        let Some(idx) = chosen_idx else {
            return Ok(None);
        };

        let q = self.queues[idx]
            .as_mut()
            .ok_or(DriverError::InvalidHandle)?;
        let mask = q.ring_size_dwords - 1;
        q.wptr_dwords = q.wptr_dwords.wrapping_add(8) & mask;
        q.pending_submissions = q.pending_submissions.saturating_sub(1);
        q.inflight_submissions = q.inflight_submissions.saturating_add(1);
        q.total_dispatched = q.total_dispatched.saturating_add(1);
        let fence_seq = q.next_fence_seq;
        q.next_fence_seq = q.next_fence_seq.wrapping_add(1);
        if q.next_fence_seq == 0 {
            q.next_fence_seq = 1;
        }

        let wptr_value = match q.slot.engine {
            QueueEngine::ComputeMec => {
                Self::select_hqd_srbm(q.slot, q.vmid, bus)?;
                bus.write32(MM_CP_HQD_PQ_WPTR, q.wptr_dwords)?;
                q.wptr_dwords
            }
            QueueEngine::Sdma => {
                let bytes = q.wptr_dwords << 2;
                let wptr_reg = sdma_engine_reg(q.slot.slot_index, MM_SDMA0_GFX_RB_WPTR)?;
                bus.write32(wptr_reg, bytes)?;
                bytes
            }
        };

        Ok(Some(QueueDispatchTicket {
            queue_id: q.id,
            context_id: q.context_id,
            vmid: q.vmid,
            priority: q.priority,
            slot: q.slot,
            doorbell: DoorbellCommit {
                doorbell_index: q.slot.doorbell_index,
                doorbell_byte_offset: q.slot.doorbell_byte_offset,
                wptr_value,
                dwords_emitted: 8,
            },
            fence_seq,
        }))
    }

    /// Validates and performs an isolated doorbell ring on behalf of `caller_context_id`.
    ///
    /// Enforces strict per-context doorbell slot isolation:
    /// - Rejects cross-context doorbell ringing (`PermissionDenied`) and increments
    ///   `doorbell_violations` without disturbing the target queue's state.
    /// - Rejects ringing a mismatched `doorbell_index` (`PermissionDenied`).
    /// - Rejects ringing an inactive or faulted queue (`DeviceLost` / `InvalidArgument`).
    pub fn ring_doorbell_direct(
        &mut self,
        queue_id: QueueId,
        caller_context_id: u32,
        doorbell_index: u32,
        wptr_value: u32,
        bus: &mut impl MmioBus,
    ) -> DriverResult<DoorbellCommit> {
        let Some(q) = self.queues.iter().flatten().find(|q| q.id == queue_id) else {
            return Err(DriverError::InvalidHandle);
        };
        if q.context_id != caller_context_id || q.slot.doorbell_index != doorbell_index {
            self.doorbell_violations = self.doorbell_violations.saturating_add(1);
            return Err(DriverError::PermissionDenied);
        }
        if q.state == QueueState::Faulted {
            return Err(DriverError::DeviceLost);
        }
        if q.state != QueueState::Active {
            return Err(DriverError::InvalidArgument);
        }

        match q.slot.engine {
            QueueEngine::ComputeMec => {
                Self::select_hqd_srbm(q.slot, q.vmid, bus)?;
                bus.write32(MM_CP_HQD_PQ_WPTR, wptr_value)?;
            }
            QueueEngine::Sdma => {
                let wptr_reg = sdma_engine_reg(q.slot.slot_index, MM_SDMA0_GFX_RB_WPTR)?;
                bus.write32(wptr_reg, wptr_value)?;
            }
        }

        Ok(DoorbellCommit {
            doorbell_index: q.slot.doorbell_index,
            doorbell_byte_offset: q.slot.doorbell_byte_offset,
            wptr_value,
            dwords_emitted: 0,
        })
    }

    /// Initiates graceful draining of an `Active` queue (`Active -> Draining`, or directly
    /// `Active -> Preempted` if no submissions remain in flight).
    ///
    /// For Compute MEC queues, writes `CP_HQD_DEQUEUE_REQUEST` (`DRAIN_WAVES`) matching
    /// `amdgpu_amdkfd_gfx_v8.c:kgd_hqd_destroy()`.
    pub fn begin_drain(
        &mut self,
        queue_id: QueueId,
        caller_context_id: u32,
        bus: &mut impl MmioBus,
    ) -> DriverResult<QueueState> {
        let q = self.find_queue_mut(queue_id, caller_context_id)?;
        if q.state != QueueState::Active {
            return Err(DriverError::InvalidArgument);
        }

        if q.slot.engine == QueueEngine::ComputeMec {
            Self::select_hqd_srbm(q.slot, q.vmid, bus)?;
            bus.write32(
                MM_CP_HQD_DEQUEUE_REQUEST,
                CP_HQD_DEQUEUE_REQUEST_DRAIN_WAVES & 0x7,
            )?;
        }

        if q.inflight_submissions == 0 {
            Self::set_queue_active_mmio(q.slot, q.vmid, false, bus)?;
            q.state = QueueState::Preempted;
        } else {
            q.state = QueueState::Draining;
        }
        Ok(q.state)
    }

    /// Completes preemption of a `Draining` queue once all in-flight submissions have retired.
    pub fn complete_preempt(
        &mut self,
        queue_id: QueueId,
        caller_context_id: u32,
        bus: &mut impl MmioBus,
    ) -> DriverResult<()> {
        let q = self.find_queue_mut(queue_id, caller_context_id)?;
        if q.state != QueueState::Draining {
            return Err(DriverError::InvalidArgument);
        }
        if q.inflight_submissions > 0 {
            return Err(DriverError::PermissionDenied);
        }
        Self::set_queue_active_mmio(q.slot, q.vmid, false, bus)?;
        q.state = QueueState::Preempted;
        Ok(())
    }

    /// Faults a single queue (`Mapped | Active | Draining -> Faulted`) with full HQD teardown
    /// and cancellation of pending/in-flight work, strictly isolated so unrelated queues and
    /// contexts remain unaffected.
    pub fn fault_queue(
        &mut self,
        queue_id: QueueId,
        reason: QueueFaultReason,
        bus: &mut impl MmioBus,
    ) -> DriverResult<QueueErrorRecord> {
        self.fault_epoch = self.fault_epoch.saturating_add(1);
        let epoch = self.fault_epoch;

        let q = self
            .queues
            .iter_mut()
            .flatten()
            .find(|q| q.id == queue_id)
            .ok_or(DriverError::InvalidHandle)?;

        if !matches!(
            q.state,
            QueueState::Mapped | QueueState::Active | QueueState::Draining
        ) {
            return Err(DriverError::InvalidArgument);
        }

        Self::force_reset_queue_mmio(q.slot, q.vmid, bus)?;

        let record = QueueErrorRecord {
            queue_id: q.id,
            context_id: q.context_id,
            vmid: q.vmid,
            reason,
            cancelled_pending: q.pending_submissions,
            cancelled_inflight: q.inflight_submissions,
            fault_epoch: epoch,
        };
        q.pending_submissions = 0;
        q.inflight_submissions = 0;
        q.state = QueueState::Faulted;
        q.last_error = Some(record);
        Ok(record)
    }

    /// Routes a decoded Polaris 10 IH v3.0 interrupt vector to the matching hardware queue(s):
    /// - `CP_EOP` (`181`) / `SDMA_TRAP` (`224`): retires one in-flight submission on the matching
    ///   `(engine, slot, vmid)` queue, advances `rptr`, and automatically transitions
    ///   `Draining -> Preempted` when `inflight_submissions` hits `0`.
    /// - `GFX_PAGE_INV_FAULT` (`146`), `GFX_MEM_PROT_FAULT` (`147`), `SYS_MEM_PROT_FAULT` (`141`):
    ///   faults ONLY queues bound to the guilty `vmid` (and `pasid` if non-zero), tearing down
    ///   their HQDs while keeping unrelated contexts' queues `Active` and healthy!
    pub fn route_ih_interrupt(
        &mut self,
        iv: PolarisIvEntry,
        bus: &mut impl MmioBus,
    ) -> DriverResult<QueueIrqOutcome> {
        match iv.source {
            PolarisIrqSource::CpEop | PolarisIrqSource::SdmaTrap => {
                let target_engine = if iv.source == PolarisIrqSource::CpEop {
                    QueueEngine::ComputeMec
                } else {
                    QueueEngine::Sdma
                };
                let matched = self.queues.iter_mut().flatten().find(|q| {
                    q.slot.engine == target_engine
                        && q.slot.slot_index == iv.ring_id
                        && q.vmid == iv.vmid
                        && matches!(q.state, QueueState::Active | QueueState::Draining)
                });
                let Some(q) = matched else {
                    return Ok(QueueIrqOutcome::Ignored {
                        src_id: iv.src_id,
                        vmid: iv.vmid,
                        ring_id: iv.ring_id,
                    });
                };

                let mask = q.ring_size_dwords - 1;
                if q.inflight_submissions > 0 {
                    q.inflight_submissions -= 1;
                    q.total_completed = q.total_completed.saturating_add(1);
                    q.rptr_dwords = q.rptr_dwords.wrapping_add(8) & mask;
                }
                let mut drained_to_preempted = false;
                if q.state == QueueState::Draining && q.inflight_submissions == 0 {
                    Self::set_queue_active_mmio(q.slot, q.vmid, false, bus)?;
                    q.state = QueueState::Preempted;
                    drained_to_preempted = true;
                }
                Ok(QueueIrqOutcome::Completed {
                    queue_id: q.id,
                    context_id: q.context_id,
                    ring_kind: q.slot.ring_kind,
                    fence_seq: iv.src_data,
                    drained_to_preempted,
                })
            }
            PolarisIrqSource::GfxPageInvalidFault
            | PolarisIrqSource::GfxMemProtFault
            | PolarisIrqSource::SysMemProtFault => {
                let reason = match iv.source {
                    PolarisIrqSource::GfxPageInvalidFault => QueueFaultReason::VmPageInvalidFault,
                    PolarisIrqSource::GfxMemProtFault => QueueFaultReason::VmMemProtFault,
                    _ => QueueFaultReason::SysMemProtFault,
                };
                self.fault_epoch = self.fault_epoch.saturating_add(1);
                let epoch = self.fault_epoch;
                let mut faulted_queues = 0usize;
                let mut unaffected_active_queues = 0usize;

                for q in self.queues.iter_mut().flatten() {
                    let vmid_matches = q.vmid == iv.vmid;
                    let pasid_matches = iv.pasid == 0 || (q.context_id as u16) == iv.pasid;
                    if vmid_matches
                        && pasid_matches
                        && matches!(
                            q.state,
                            QueueState::Mapped | QueueState::Active | QueueState::Draining
                        )
                    {
                        Self::force_reset_queue_mmio(q.slot, q.vmid, bus)?;
                        let record = QueueErrorRecord {
                            queue_id: q.id,
                            context_id: q.context_id,
                            vmid: q.vmid,
                            reason,
                            cancelled_pending: q.pending_submissions,
                            cancelled_inflight: q.inflight_submissions,
                            fault_epoch: epoch,
                        };
                        q.pending_submissions = 0;
                        q.inflight_submissions = 0;
                        q.state = QueueState::Faulted;
                        q.last_error = Some(record);
                        faulted_queues += 1;
                    } else if q.state == QueueState::Active {
                        unaffected_active_queues += 1;
                    }
                }

                Ok(QueueIrqOutcome::FaultIsolated {
                    guilty_vmid: iv.vmid,
                    guilty_pasid: iv.pasid,
                    reason,
                    faulted_queues,
                    unaffected_active_queues,
                })
            }
            PolarisIrqSource::Other(_) => Ok(QueueIrqOutcome::Ignored {
                src_id: iv.src_id,
                vmid: iv.vmid,
                ring_id: iv.ring_id,
            }),
        }
    }

    /// Destroys a queue, zeroes its HQD/SDMA MMIO state, releases its isolated HQD & doorbell
    /// slot back to the allocator, and removes it from the queue table.
    ///
    /// Refuses destroying an `Active` queue (`PermissionDenied` — caller must drain/preempt or
    /// fault first) or a `Draining` queue that still has in-flight submissions.
    pub fn destroy_queue(
        &mut self,
        queue_id: QueueId,
        caller_context_id: u32,
        bus: &mut impl MmioBus,
    ) -> DriverResult<QueueState> {
        let idx = self
            .queues
            .iter()
            .position(|slot| matches!(slot, Some(q) if q.id == queue_id))
            .ok_or(DriverError::InvalidHandle)?;
        let q = self.queues[idx].ok_or(DriverError::InvalidHandle)?;
        if q.context_id != caller_context_id {
            return Err(DriverError::PermissionDenied);
        }
        if q.state == QueueState::Active
            || (q.state == QueueState::Draining && q.inflight_submissions > 0)
        {
            return Err(DriverError::PermissionDenied);
        }

        if q.state != QueueState::Created {
            Self::clear_queue_mmio(q.slot, q.vmid, bus)?;
        }
        self.release_doorbell_slot(q.slot, queue_id)?;
        self.queues[idx] = None;
        Ok(QueueState::Destroyed)
    }

    /// Returns a snapshot of the queue descriptor, if alive.
    pub fn queue(&self, queue_id: QueueId) -> Option<QueueDescriptor> {
        self.queues
            .iter()
            .flatten()
            .find(|q| q.id == queue_id)
            .copied()
    }

    /// Returns the lifecycle state of `queue_id`, or `None` if destroyed/unknown.
    pub fn queue_state(&self, queue_id: QueueId) -> Option<QueueState> {
        self.queue(queue_id).map(|q| q.state)
    }

    /// Returns the last latched [`QueueErrorRecord`] for `queue_id`, if faulted.
    pub fn last_error(&self, queue_id: QueueId) -> Option<QueueErrorRecord> {
        self.queue(queue_id).and_then(|q| q.last_error)
    }

    /// Counts queues currently in [`QueueState::Active`].
    pub fn active_queue_count(&self) -> usize {
        self.queues
            .iter()
            .flatten()
            .filter(|q| q.state == QueueState::Active)
            .count()
    }

    /// Counts live (non-destroyed) queues currently tracked by the manager.
    pub fn live_queue_count(&self) -> usize {
        self.queues.iter().filter(|q| q.is_some()).count()
    }

    /// Returns the `(context_id, queue_id)` currently owning `(engine, slot_index)`, if allocated.
    pub fn doorbell_owner(&self, engine: QueueEngine, slot_index: u8) -> Option<(u32, QueueId)> {
        let entry = match engine {
            QueueEngine::ComputeMec => self.mec_slot_owners.get(slot_index as usize).copied()?,
            QueueEngine::Sdma => self.sdma_slot_owners.get(slot_index as usize).copied()?,
        };
        entry.map(|o| (o.context_id, o.queue_id))
    }

    /// Number of unauthorized cross-context or mismatched doorbell ring attempts rejected.
    pub const fn doorbell_violation_count(&self) -> u32 {
        self.doorbell_violations
    }

    fn has_ready_tier(&self, tier: ContextPriority) -> bool {
        self.queues.iter().flatten().any(|q| {
            q.state == QueueState::Active && q.priority == tier && q.pending_submissions > 0
        })
    }

    fn find_queue_mut(
        &mut self,
        queue_id: QueueId,
        caller_context_id: u32,
    ) -> DriverResult<&mut QueueDescriptor> {
        let q = self
            .queues
            .iter_mut()
            .flatten()
            .find(|q| q.id == queue_id)
            .ok_or(DriverError::InvalidHandle)?;
        if q.context_id != caller_context_id {
            return Err(DriverError::PermissionDenied);
        }
        Ok(q)
    }

    fn alloc_doorbell_slot(
        &mut self,
        engine: QueueEngine,
        context_id: u32,
        queue_id: QueueId,
    ) -> DriverResult<HqdDoorbellSlot> {
        match engine {
            QueueEngine::ComputeMec => {
                let idx = self
                    .mec_slot_owners
                    .iter()
                    .position(|s| s.is_none())
                    .ok_or(DriverError::OutOfMemory)?;
                let slot =
                    HqdDoorbellSlot::compute_mec(idx as u8).ok_or(DriverError::InvalidArgument)?;
                self.mec_slot_owners[idx] = Some(DoorbellOwner {
                    context_id,
                    queue_id,
                });
                Ok(slot)
            }
            QueueEngine::Sdma => {
                let idx = self
                    .sdma_slot_owners
                    .iter()
                    .position(|s| s.is_none())
                    .ok_or(DriverError::OutOfMemory)?;
                let slot = HqdDoorbellSlot::sdma(idx as u8).ok_or(DriverError::InvalidArgument)?;
                self.sdma_slot_owners[idx] = Some(DoorbellOwner {
                    context_id,
                    queue_id,
                });
                Ok(slot)
            }
        }
    }

    fn release_doorbell_slot(
        &mut self,
        slot: HqdDoorbellSlot,
        queue_id: QueueId,
    ) -> DriverResult<()> {
        let target = match slot.engine {
            QueueEngine::ComputeMec => self
                .mec_slot_owners
                .get_mut(slot.slot_index as usize)
                .ok_or(DriverError::InvalidArgument)?,
            QueueEngine::Sdma => self
                .sdma_slot_owners
                .get_mut(slot.slot_index as usize)
                .ok_or(DriverError::InvalidArgument)?,
        };
        match *target {
            Some(owner) if owner.queue_id == queue_id => {
                *target = None;
                Ok(())
            }
            _ => Err(DriverError::InvalidHandle),
        }
    }

    fn select_hqd_srbm(
        slot: HqdDoorbellSlot,
        vmid: u8,
        bus: &mut impl MmioBus,
    ) -> DriverResult<()> {
        let srbm = encode_srbm_gfx_cntl(slot.me_id, slot.pipe_id, slot.hw_queue_id, vmid);
        bus.write32(MM_SRBM_GFX_CNTL, srbm)
    }

    fn program_queue_mmio(
        slot: HqdDoorbellSlot,
        vmid: u8,
        priority: ContextPriority,
        ring_base: PhysAddr,
        wptr: u32,
        rptr: u32,
        bus: &mut impl MmioBus,
    ) -> DriverResult<()> {
        match slot.engine {
            QueueEngine::ComputeMec => {
                Self::select_hqd_srbm(slot, vmid, bus)?;
                bus.write32(MM_CP_HQD_ACTIVE, 0)?;
                bus.write32(MM_CP_HQD_VMID, u32::from(vmid) & CP_HQD_VMID_MASK)?;
                let (pipe_prio, queue_prio) = match priority {
                    ContextPriority::Low => (0u32, 0u32),
                    ContextPriority::Normal => (1u32, 7u32),
                    ContextPriority::High => (2u32, 15u32),
                };
                bus.write32(
                    MM_CP_HQD_PIPE_PRIORITY,
                    pipe_prio & CP_HQD_PIPE_PRIORITY_MASK,
                )?;
                bus.write32(
                    MM_CP_HQD_QUEUE_PRIORITY,
                    queue_prio & CP_HQD_QUEUE_PRIORITY_MASK,
                )?;
                let shifted = ring_base.raw() >> 8;
                bus.write32(MM_CP_HQD_PQ_BASE, shifted as u32)?;
                bus.write32(MM_CP_HQD_PQ_BASE_HI, (shifted >> 32) as u32)?;
                bus.write32(MM_CP_HQD_PQ_RPTR, rptr)?;
                bus.write32(MM_CP_HQD_PQ_WPTR, wptr)?;
                let db_ctrl = (slot.doorbell_index << CP_HQD_PQ_DOORBELL_CONTROL_OFFSET_SHIFT)
                    & CP_HQD_PQ_DOORBELL_CONTROL_OFFSET_MASK;
                bus.write32(MM_CP_HQD_PQ_DOORBELL_CONTROL, db_ctrl)?;
                Ok(())
            }
            QueueEngine::Sdma => {
                let eng = slot.slot_index;
                let base_lo = (ring_base.raw() >> 8) as u32;
                let base_hi = (ring_base.raw() >> 40) as u32;
                bus.write32(sdma_engine_reg(eng, MM_SDMA0_GFX_RB_CNTL)?, 0)?;
                bus.write32(sdma_engine_reg(eng, MM_SDMA0_GFX_RB_BASE)?, base_lo)?;
                bus.write32(sdma_engine_reg(eng, MM_SDMA0_GFX_RB_BASE_HI)?, base_hi)?;
                bus.write32(sdma_engine_reg(eng, MM_SDMA0_GFX_RB_RPTR)?, rptr << 2)?;
                bus.write32(sdma_engine_reg(eng, MM_SDMA0_GFX_RB_WPTR)?, wptr << 2)?;
                bus.write32(
                    sdma_engine_reg(eng, MM_SDMA0_GFX_DOORBELL)?,
                    slot.doorbell_index & 0x0FFF_FFFF,
                )?;
                Ok(())
            }
        }
    }

    fn set_queue_active_mmio(
        slot: HqdDoorbellSlot,
        vmid: u8,
        enable: bool,
        bus: &mut impl MmioBus,
    ) -> DriverResult<()> {
        match slot.engine {
            QueueEngine::ComputeMec => {
                Self::select_hqd_srbm(slot, vmid, bus)?;
                let mut db_ctrl = (slot.doorbell_index << CP_HQD_PQ_DOORBELL_CONTROL_OFFSET_SHIFT)
                    & CP_HQD_PQ_DOORBELL_CONTROL_OFFSET_MASK;
                if enable {
                    db_ctrl |= CP_HQD_PQ_DOORBELL_CONTROL_EN_MASK;
                }
                bus.write32(MM_CP_HQD_PQ_DOORBELL_CONTROL, db_ctrl)?;
                bus.write32(
                    MM_CP_HQD_ACTIVE,
                    if enable { CP_HQD_ACTIVE_MASK } else { 0 },
                )?;
                Ok(())
            }
            QueueEngine::Sdma => {
                let eng = slot.slot_index;
                let rb_cntl = if enable {
                    SDMA_GFX_RB_CNTL_RB_ENABLE_MASK
                        | ((u32::from(vmid) & 0xF) << SDMA_GFX_RB_CNTL_RB_VMID_SHIFT)
                } else {
                    0
                };
                let ib_cntl = if enable {
                    SDMA_GFX_IB_CNTL_IB_ENABLE_MASK
                } else {
                    0
                };
                let db = (slot.doorbell_index & 0x0FFF_FFFF)
                    | if enable {
                        SDMA_GFX_DOORBELL_ENABLE_MASK
                    } else {
                        0
                    };
                bus.write32(sdma_engine_reg(eng, MM_SDMA0_GFX_DOORBELL)?, db)?;
                bus.write32(sdma_engine_reg(eng, MM_SDMA0_GFX_IB_CNTL)?, ib_cntl)?;
                bus.write32(sdma_engine_reg(eng, MM_SDMA0_GFX_RB_CNTL)?, rb_cntl)?;
                Ok(())
            }
        }
    }

    fn force_reset_queue_mmio(
        slot: HqdDoorbellSlot,
        vmid: u8,
        bus: &mut impl MmioBus,
    ) -> DriverResult<()> {
        if slot.engine == QueueEngine::ComputeMec {
            Self::select_hqd_srbm(slot, vmid, bus)?;
            bus.write32(
                MM_CP_HQD_DEQUEUE_REQUEST,
                CP_HQD_DEQUEUE_REQUEST_RESET_WAVES & 0x7,
            )?;
        }
        Self::set_queue_active_mmio(slot, vmid, false, bus)
    }

    fn clear_queue_mmio(
        slot: HqdDoorbellSlot,
        vmid: u8,
        bus: &mut impl MmioBus,
    ) -> DriverResult<()> {
        Self::set_queue_active_mmio(slot, vmid, false, bus)?;
        match slot.engine {
            QueueEngine::ComputeMec => {
                Self::select_hqd_srbm(slot, vmid, bus)?;
                bus.write32(MM_CP_HQD_PQ_DOORBELL_CONTROL, 0)?;
                bus.write32(MM_CP_HQD_PQ_BASE, 0)?;
                bus.write32(MM_CP_HQD_PQ_BASE_HI, 0)?;
                bus.write32(MM_CP_HQD_VMID, 0)?;
                Ok(())
            }
            QueueEngine::Sdma => {
                let eng = slot.slot_index;
                bus.write32(sdma_engine_reg(eng, MM_SDMA0_GFX_DOORBELL)?, 0)?;
                bus.write32(sdma_engine_reg(eng, MM_SDMA0_GFX_RB_BASE)?, 0)?;
                bus.write32(sdma_engine_reg(eng, MM_SDMA0_GFX_RB_BASE_HI)?, 0)?;
                Ok(())
            }
        }
    }
}

impl<const MAX_QUEUES: usize> Default for PolarisQueueManager<MAX_QUEUES> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ih::{
        VISLANDS30_IV_SRCID_CP_EOP, VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT,
        VISLANDS30_IV_SRCID_SDMA_TRAP, decode_vi_ih_iv,
    };
    use crate::mmio::MockMmioBus;

    #[test]
    fn compute_and_sdma_queue_full_fsm_lifecycle_and_slot_reuse() {
        let mut mgr = PolarisQueueManager::<10>::new();
        let mut bus = MockMmioBus::<64, 128>::new();

        let q_mec = mgr
            .create_queue(
                10,
                2,
                QueueEngine::ComputeMec,
                ContextPriority::Normal,
                PhysAddr::new(0x0000_0000_3200_0000),
                128,
            )
            .expect("create mec queue");
        assert_eq!(mgr.queue_state(q_mec), Some(QueueState::Created));
        assert_eq!(
            mgr.doorbell_owner(QueueEngine::ComputeMec, 0),
            Some((10, q_mec))
        );

        let slot = mgr.map_queue(q_mec, 10, &mut bus).expect("map");
        assert_eq!(slot.doorbell_index, AMDGPU_DOORBELL_MEC_RING0);
        assert_eq!(mgr.queue_state(q_mec), Some(QueueState::Mapped));
        assert_eq!(bus.peek(MM_CP_HQD_ACTIVE), 0);

        mgr.activate_queue(q_mec, 10, &mut bus).expect("activate");
        assert_eq!(mgr.queue_state(q_mec), Some(QueueState::Active));
        assert_eq!(bus.peek(MM_CP_HQD_ACTIVE), CP_HQD_ACTIVE_MASK);

        // Destroying an Active queue must be refused
        assert_eq!(
            mgr.destroy_queue(q_mec, 10, &mut bus),
            Err(DriverError::PermissionDenied)
        );

        // Submit, dispatch, begin drain (enters Draining), then complete via CP_EOP -> Preempted
        mgr.enqueue_submission(q_mec, 10).expect("enq");
        let ticket = mgr
            .schedule_next_dispatch(&mut bus)
            .expect("sched")
            .expect("ticket");
        assert_eq!(ticket.queue_id, q_mec);
        assert_eq!(ticket.doorbell.doorbell_index, AMDGPU_DOORBELL_MEC_RING0);

        assert_eq!(
            mgr.begin_drain(q_mec, 10, &mut bus),
            Ok(QueueState::Draining)
        );
        // Enqueue during Draining must be rejected
        assert_eq!(
            mgr.enqueue_submission(q_mec, 10),
            Err(DriverError::InvalidArgument)
        );
        // Complete via IH CP_EOP (181)
        let iv_eop = decode_vi_ih_iv([
            u32::from(VISLANDS30_IV_SRCID_CP_EOP),
            ticket.fence_seq,
            (10u32 << 16) | (2u32 << 8),
            0,
        ]);
        let outcome = mgr.route_ih_interrupt(iv_eop, &mut bus).expect("route eop");
        assert_eq!(
            outcome,
            QueueIrqOutcome::Completed {
                queue_id: q_mec,
                context_id: 10,
                ring_kind: PolarisRingKind::ComputeMec(0),
                fence_seq: ticket.fence_seq,
                drained_to_preempted: true,
            }
        );
        assert_eq!(mgr.queue_state(q_mec), Some(QueueState::Preempted));
        assert_eq!(bus.peek(MM_CP_HQD_ACTIVE), 0);

        // Destroy returns HQD & doorbell slot 0 to free pool
        assert_eq!(
            mgr.destroy_queue(q_mec, 10, &mut bus),
            Ok(QueueState::Destroyed)
        );
        assert_eq!(mgr.doorbell_owner(QueueEngine::ComputeMec, 0), None);
        assert_eq!(mgr.live_queue_count(), 0);

        // SDMA queue lifecycle + SDMA_TRAP completion
        let q_sdma = mgr
            .create_queue(
                20,
                3,
                QueueEngine::Sdma,
                ContextPriority::High,
                PhysAddr::new(0x0000_0000_3300_0000),
                64,
            )
            .expect("sdma queue");
        let sdma_slot = mgr.map_queue(q_sdma, 20, &mut bus).expect("map sdma");
        assert_eq!(sdma_slot.doorbell_index, AMDGPU_DOORBELL_SDMA_ENGINE0);
        mgr.activate_queue(q_sdma, 20, &mut bus)
            .expect("activate sdma");
        mgr.enqueue_submission(q_sdma, 20).expect("enq sdma");
        let sdma_ticket = mgr
            .schedule_next_dispatch(&mut bus)
            .expect("sched sdma")
            .expect("sdma ticket");
        assert_eq!(sdma_ticket.doorbell.wptr_value, 32); // 8 dwords * 4 bytes

        let iv_sdma = decode_vi_ih_iv([
            u32::from(VISLANDS30_IV_SRCID_SDMA_TRAP),
            sdma_ticket.fence_seq,
            (20u32 << 16) | (3u32 << 8),
            0,
        ]);
        let sdma_out = mgr
            .route_ih_interrupt(iv_sdma, &mut bus)
            .expect("route sdma");
        assert!(matches!(
            sdma_out,
            QueueIrqOutcome::Completed {
                ring_kind: PolarisRingKind::Sdma(0),
                drained_to_preempted: false,
                ..
            }
        ));
        assert_eq!(
            mgr.begin_drain(q_sdma, 20, &mut bus),
            Ok(QueueState::Preempted)
        );
        assert_eq!(
            mgr.destroy_queue(q_sdma, 20, &mut bus),
            Ok(QueueState::Destroyed)
        );
    }

    #[test]
    fn priority_scheduling_enforces_anti_starvation_fairness() {
        let mut mgr = PolarisQueueManager::<8>::with_fairness_burst(2);
        let mut bus = MockMmioBus::<64, 128>::new();

        let q_high = mgr
            .create_queue(
                1,
                1,
                QueueEngine::ComputeMec,
                ContextPriority::High,
                PhysAddr::new(0x0000_0000_3000_0000),
                64,
            )
            .expect("high");
        let q_norm = mgr
            .create_queue(
                2,
                2,
                QueueEngine::ComputeMec,
                ContextPriority::Normal,
                PhysAddr::new(0x0000_0000_3001_0000),
                64,
            )
            .expect("norm");
        mgr.map_queue(q_high, 1, &mut bus).expect("map h");
        mgr.activate_queue(q_high, 1, &mut bus).expect("act h");
        mgr.map_queue(q_norm, 2, &mut bus).expect("map n");
        mgr.activate_queue(q_norm, 2, &mut bus).expect("act n");

        for _ in 0..4 {
            mgr.enqueue_submission(q_high, 1).expect("enq h");
        }
        mgr.enqueue_submission(q_norm, 2).expect("enq n");

        // Burst=2: High, High, then Normal gets fair turn before High resumes!
        let d1 = mgr
            .schedule_next_dispatch(&mut bus)
            .expect("d1")
            .expect("t1");
        let d2 = mgr
            .schedule_next_dispatch(&mut bus)
            .expect("d2")
            .expect("t2");
        let d3 = mgr
            .schedule_next_dispatch(&mut bus)
            .expect("d3")
            .expect("t3");
        let d4 = mgr
            .schedule_next_dispatch(&mut bus)
            .expect("d4")
            .expect("t4");
        assert_eq!(d1.queue_id, q_high);
        assert_eq!(d2.queue_id, q_high);
        assert_eq!(d3.queue_id, q_norm);
        assert_eq!(d4.queue_id, q_high);
    }

    #[test]
    fn fault_isolation_and_doorbell_ownership_protect_unrelated_contexts() {
        let mut mgr = PolarisQueueManager::<8>::new();
        let mut bus = MockMmioBus::<64, 128>::new();

        let q_guilty = mgr
            .create_queue(
                100,
                4,
                QueueEngine::ComputeMec,
                ContextPriority::Normal,
                PhysAddr::new(0x0000_0000_3100_0000),
                64,
            )
            .expect("guilty");
        let q_innocent = mgr
            .create_queue(
                200,
                5,
                QueueEngine::ComputeMec,
                ContextPriority::Normal,
                PhysAddr::new(0x0000_0000_3101_0000),
                64,
            )
            .expect("innocent");
        let slot_g = mgr.map_queue(q_guilty, 100, &mut bus).expect("map g");
        let slot_i = mgr.map_queue(q_innocent, 200, &mut bus).expect("map i");
        assert_ne!(slot_g.doorbell_index, slot_i.doorbell_index);
        mgr.activate_queue(q_guilty, 100, &mut bus).expect("act g");
        mgr.activate_queue(q_innocent, 200, &mut bus)
            .expect("act i");

        // Cross-context doorbell ring MUST fail with PermissionDenied without affecting victim
        assert_eq!(
            mgr.ring_doorbell_direct(q_innocent, 100, slot_i.doorbell_index, 8, &mut bus),
            Err(DriverError::PermissionDenied)
        );
        assert_eq!(mgr.doorbell_violation_count(), 1);
        assert_eq!(mgr.queue_state(q_innocent), Some(QueueState::Active));

        // Enqueue work on both, then inject VM page fault for VMID 4 / PASID 100
        mgr.enqueue_submission(q_guilty, 100).expect("enq g");
        mgr.enqueue_submission(q_innocent, 200).expect("enq i");

        let iv_fault = decode_vi_ih_iv([
            u32::from(VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT),
            0x40,
            (100u32 << 16) | (4u32 << 8),
            0,
        ]);
        let res = mgr
            .route_ih_interrupt(iv_fault, &mut bus)
            .expect("route fault");
        assert_eq!(
            res,
            QueueIrqOutcome::FaultIsolated {
                guilty_vmid: 4,
                guilty_pasid: 100,
                reason: QueueFaultReason::VmPageInvalidFault,
                faulted_queues: 1,
                unaffected_active_queues: 1,
            }
        );

        // Guilty queue is Faulted with error report; innocent queue keeps running!
        assert_eq!(mgr.queue_state(q_guilty), Some(QueueState::Faulted));
        assert_eq!(
            mgr.last_error(q_guilty).map(|e| e.reason),
            Some(QueueFaultReason::VmPageInvalidFault)
        );
        assert_eq!(
            mgr.enqueue_submission(q_guilty, 100),
            Err(DriverError::DeviceLost)
        );

        assert_eq!(mgr.queue_state(q_innocent), Some(QueueState::Active));
        let survivor = mgr
            .schedule_next_dispatch(&mut bus)
            .expect("sched survivor")
            .expect("innocent ticket");
        assert_eq!(survivor.queue_id, q_innocent);
        assert_eq!(survivor.context_id, 200);
    }
}
