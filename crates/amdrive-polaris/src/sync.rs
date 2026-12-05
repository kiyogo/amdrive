//! `#![no_std]` DRM-style Syncobj & Timeline Semaphore Model for Polaris 10 (`gfx803`).
//!
//! Connects `QueueScheduler` job admission -> `FenceTimeline` hardware sequence numbers ->
//! `IhRingCursor` interrupt completions (`CP_EOP = 181`, `SDMA_TRAP = 224`) to enforce
//! cross-ring wait dependencies (for example, gating a Compute MEC PM4 job on an SDMA v3.0
//! upload fence before ring admission).
//!
//! Upstream references (`torvalds/linux@693c2e04e3f1d4c59af236e1211b7b8cb165a790`):
//! - `include/uapi/drm/amdgpu_drm.h`:
//!   - `AMDGPU_CHUNK_ID_SYNCOBJ_IN = 0x04`
//!   - `AMDGPU_CHUNK_ID_SYNCOBJ_OUT = 0x05`
//!   - `AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_WAIT = 0x08`
//!   - `AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL = 0x09`
//! - `drivers/gpu/drm/amd/amdgpu/amdgpu_cs.c`:
//!   - `amdgpu_cs_process_syncobj_timeline_in_dep()`
//!   - `amdgpu_cs_process_syncobj_timeline_out_dep()`
//! - `drivers/gpu/drm/drm_syncobj.c`: timeline point monotonicity & fence chain advancement

use amdrive_core::{DriverError, DriverResult};

use crate::fence::{FenceTimeline, is_seq_signaled};
use crate::ih::{PolarisIrqSource, PolarisIvEntry};
use crate::ring::PolarisRingKind;

/// Opaque `#![no_std]` handle to a timeline synchronization object.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct SyncObjHandle(u32);

impl SyncObjHandle {
    pub const INVALID: Self = Self(0);

    #[inline]
    pub const fn new(id: u32) -> DriverResult<Self> {
        if id == 0 {
            Err(DriverError::InvalidHandle)
        } else {
            Ok(Self(id))
        }
    }

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// A `(syncobj, timeline_point)` wait or signal point (DRM timeline semaphore semantics).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimelinePoint {
    pub handle: SyncObjHandle,
    pub point: u64,
}

impl TimelinePoint {
    #[inline]
    pub const fn new(handle: SyncObjHandle, point: u64) -> Self {
        Self { handle, point }
    }
}

/// Evaluation state of a timeline wait dependency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncDependencyStatus {
    /// Target timeline point has already been signaled (`completed_point >= wait_point`).
    Ready,
    /// Target timeline point is still awaiting GPU completion (optionally bound to a ring fence).
    Pending {
        ring: Option<PolarisRingKind>,
        fence_seq: Option<u32>,
    },
    /// The producing GPU fence was canceled due to hang/VM-fault reset; waiters must abort.
    Faulted,
}

/// Single timeline synchronization object slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyncObjSlot {
    pub handle: SyncObjHandle,
    pub owner_context_id: u32,
    /// Highest timeline point already observed complete by GPU IH or host signal.
    pub completed_point: u64,
    /// Highest timeline point bound to an in-flight GPU submission.
    pub submitted_point: u64,
    /// Latched to `true` if a bound hardware fence was canceled on GPU reset.
    pub faulted: bool,
}

/// Binding from an in-flight hardware ring fence `(ring, fence_seq)` to a timeline signal point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingSignalBinding {
    pub handle: SyncObjHandle,
    pub signal_point: u64,
    pub ring: PolarisRingKind,
    pub fence_seq: u32,
}

/// Summary of an IH interrupt completion dispatch across `FenceTimeline` and `SyncTimelineTable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IhCompletionSummary {
    pub ring: PolarisRingKind,
    pub hw_seq: u32,
    pub fences_signaled: usize,
    pub timeline_points_advanced: usize,
}

/// Fixed-capacity `#![no_std]` timeline syncobj table managing cross-ring dependencies.
#[derive(Debug)]
pub struct SyncTimelineTable<const MAX_SYNCS: usize, const MAX_BINDINGS: usize = 32> {
    slots: [Option<SyncObjSlot>; MAX_SYNCS],
    bindings: [Option<PendingSignalBinding>; MAX_BINDINGS],
    next_id: u32,
}

impl<const MAX_SYNCS: usize, const MAX_BINDINGS: usize> SyncTimelineTable<MAX_SYNCS, MAX_BINDINGS> {
    /// Creates an empty timeline syncobj table.
    pub const fn new() -> Self {
        Self {
            slots: [None; MAX_SYNCS],
            bindings: [None; MAX_BINDINGS],
            next_id: 1,
        }
    }

    pub fn live_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    pub fn pending_binding_count(&self) -> usize {
        self.bindings.iter().filter(|b| b.is_some()).count()
    }

    pub fn get(&self, handle: SyncObjHandle) -> Option<&SyncObjSlot> {
        self.slots
            .iter()
            .flatten()
            .find(|slot| slot.handle == handle)
    }

    fn find_slot_index(&self, handle: SyncObjHandle) -> Option<usize> {
        self.slots
            .iter()
            .position(|slot| matches!(slot, Some(s) if s.handle == handle))
    }

    /// Creates a new timeline syncobj owned by `owner_context_id`, initialized to `initial_point`.
    pub fn create(
        &mut self,
        owner_context_id: u32,
        initial_point: u64,
    ) -> DriverResult<SyncObjHandle> {
        if owner_context_id == 0 {
            return Err(DriverError::InvalidContext);
        }
        let free_idx = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or(DriverError::OutOfMemory)?;
        let handle = SyncObjHandle::new(self.next_id)?;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or(DriverError::AddressOverflow)?;

        self.slots[free_idx] = Some(SyncObjSlot {
            handle,
            owner_context_id,
            completed_point: initial_point,
            submitted_point: initial_point,
            faulted: false,
        });
        Ok(handle)
    }

    /// Destroys a timeline syncobj if owned by `caller_context_id` and not referenced by any
    /// pending GPU signal binding (unless `force` is set during reset/shutdown teardown).
    pub fn destroy(
        &mut self,
        handle: SyncObjHandle,
        caller_context_id: u32,
        force: bool,
    ) -> DriverResult<()> {
        let idx = self
            .find_slot_index(handle)
            .ok_or(DriverError::InvalidHandle)?;
        let slot = self.slots[idx].as_ref().ok_or(DriverError::InvalidHandle)?;
        if slot.owner_context_id != caller_context_id {
            return Err(DriverError::PermissionDenied);
        }
        let has_binding = self.bindings.iter().flatten().any(|b| b.handle == handle);
        if has_binding && !force {
            return Err(DriverError::PermissionDenied);
        }
        if force {
            for b in &mut self.bindings {
                if matches!(b, Some(entry) if entry.handle == handle) {
                    *b = None;
                }
            }
        }
        self.slots[idx] = None;
        Ok(())
    }

    /// Directly signals `handle` from the host to a strictly greater monotonic `point`.
    pub fn host_signal(
        &mut self,
        handle: SyncObjHandle,
        caller_context_id: u32,
        point: u64,
    ) -> DriverResult<()> {
        let idx = self
            .find_slot_index(handle)
            .ok_or(DriverError::InvalidHandle)?;
        let slot = self.slots[idx].as_mut().ok_or(DriverError::InvalidHandle)?;
        if slot.owner_context_id != caller_context_id {
            return Err(DriverError::PermissionDenied);
        }
        if slot.faulted {
            return Err(DriverError::DeviceLost);
        }
        if point <= slot.completed_point {
            return Err(DriverError::InvalidArgument);
        }
        slot.completed_point = point;
        if point > slot.submitted_point {
            slot.submitted_point = point;
        }
        Ok(())
    }

    /// Binds an in-flight GPU ring fence `(ring, fence_seq)` as the producer that will advance
    /// `handle` to `signal_point` upon IH completion (`AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL`).
    pub fn bind_signal(
        &mut self,
        handle: SyncObjHandle,
        signal_point: u64,
        ring: PolarisRingKind,
        fence_seq: u32,
    ) -> DriverResult<()> {
        let idx = self
            .find_slot_index(handle)
            .ok_or(DriverError::InvalidHandle)?;
        let slot = self.slots[idx].as_mut().ok_or(DriverError::InvalidHandle)?;
        if slot.faulted {
            return Err(DriverError::DeviceLost);
        }
        // DRM timeline semaphores require strictly increasing signal points.
        if signal_point <= slot.submitted_point {
            return Err(DriverError::InvalidArgument);
        }
        let bslot = self
            .bindings
            .iter_mut()
            .find(|b| b.is_none())
            .ok_or(DriverError::OutOfMemory)?;
        slot.submitted_point = signal_point;
        *bslot = Some(PendingSignalBinding {
            handle,
            signal_point,
            ring,
            fence_seq,
        });
        Ok(())
    }

    /// Evaluates whether a wait dependency `(handle, wait_point)` is ready, pending, or faulted.
    pub fn check_wait_dep(&self, dep: TimelinePoint) -> DriverResult<SyncDependencyStatus> {
        let slot = self.get(dep.handle).ok_or(DriverError::InvalidHandle)?;
        if slot.faulted {
            return Ok(SyncDependencyStatus::Faulted);
        }
        if slot.completed_point >= dep.point {
            return Ok(SyncDependencyStatus::Ready);
        }
        // Locate the earliest pending binding covering `dep.point`, if already submitted.
        let mut best: Option<PendingSignalBinding> = None;
        for b in self.bindings.iter().flatten() {
            if b.handle == dep.handle && b.signal_point >= dep.point {
                let take = match best {
                    None => true,
                    Some(prev) => b.signal_point < prev.signal_point,
                };
                if take {
                    best = Some(*b);
                }
            }
        }
        Ok(match best {
            Some(b) => SyncDependencyStatus::Pending {
                ring: Some(b.ring),
                fence_seq: Some(b.fence_seq),
            },
            None => SyncDependencyStatus::Pending {
                ring: None,
                fence_seq: None,
            },
        })
    }

    /// Gates hardware ring admission for a scheduled job (`AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_WAIT`):
    /// - `Ok(true)` iff **all** wait dependencies have been signaled (`Ready`).
    /// - `Ok(false)` if one or more dependencies are still `Pending` (job must remain queued!).
    /// - `Err(DriverError::DeviceLost)` if any dependency's producing fence faulted/canceled.
    pub fn can_admit_job(&self, wait_deps: &[TimelinePoint]) -> DriverResult<bool> {
        for &dep in wait_deps {
            match self.check_wait_dep(dep)? {
                SyncDependencyStatus::Ready => {}
                SyncDependencyStatus::Pending { .. } => return Ok(false),
                SyncDependencyStatus::Faulted => return Err(DriverError::DeviceLost),
            }
        }
        Ok(true)
    }

    /// Advances all timeline bindings on `ring` whose hardware fence sequence has been reached
    /// by `hw_seq`. Returns the number of timeline bindings retired.
    pub fn on_ring_fence_signaled(&mut self, ring: PolarisRingKind, hw_seq: u32) -> usize {
        let mut advanced = 0usize;
        for i in 0..MAX_BINDINGS {
            if let Some(binding) = self.bindings[i]
                && binding.ring == ring
                && is_seq_signaled(hw_seq, binding.fence_seq)
            {
                if let Some(idx) = self.find_slot_index(binding.handle)
                    && let Some(sync_slot) = self.slots[idx].as_mut()
                    && binding.signal_point > sync_slot.completed_point
                {
                    sync_slot.completed_point = binding.signal_point;
                }
                self.bindings[i] = None;
                advanced += 1;
            }
        }
        advanced
    }

    /// Processes a Polaris 10 IH v3.0 completion interrupt (`SDMA_TRAP = 224` or `CP_EOP = 181`),
    /// advancing the corresponding ring's `FenceTimeline` and signaling any bound timeline points.
    ///
    /// `hw_seq_override` allows callers with a host-visible fence writeback slot to pass the exact
    /// 32-bit sequence number written by hardware (falling back to `iv.src_data` when `None`).
    pub fn process_ih_completion<const MAX_INFLIGHT: usize>(
        &mut self,
        iv: PolarisIvEntry,
        hw_seq_override: Option<u32>,
        sdma_fences: &mut FenceTimeline<MAX_INFLIGHT>,
        mec_fences: &mut FenceTimeline<MAX_INFLIGHT>,
    ) -> DriverResult<Option<IhCompletionSummary>> {
        let hw_seq = hw_seq_override.unwrap_or(iv.src_data);
        match iv.source {
            PolarisIrqSource::SdmaTrap => {
                let ring = PolarisRingKind::Sdma(0);
                let fences_signaled = sdma_fences.process_hw_seq(hw_seq);
                let timeline_points_advanced = self.on_ring_fence_signaled(ring, hw_seq);
                Ok(Some(IhCompletionSummary {
                    ring,
                    hw_seq,
                    fences_signaled,
                    timeline_points_advanced,
                }))
            }
            PolarisIrqSource::CpEop => {
                let ring = PolarisRingKind::ComputeMec(0);
                let fences_signaled = mec_fences.process_hw_seq(hw_seq);
                let timeline_points_advanced = self.on_ring_fence_signaled(ring, hw_seq);
                Ok(Some(IhCompletionSummary {
                    ring,
                    hw_seq,
                    fences_signaled,
                    timeline_points_advanced,
                }))
            }
            _ => Ok(None),
        }
    }

    /// Marks every syncobj with pending bindings on `ring` as `faulted` when a GPU reset cancels
    /// in-flight work, and clears those canceled bindings so waiters unblock with `DeviceLost`.
    pub fn cancel_ring_bindings_on_reset(&mut self, ring: PolarisRingKind) -> usize {
        let mut faulted_count = 0usize;
        for i in 0..MAX_BINDINGS {
            if let Some(binding) = self.bindings[i]
                && binding.ring == ring
            {
                if let Some(idx) = self.find_slot_index(binding.handle)
                    && let Some(sync_slot) = self.slots[idx].as_mut()
                {
                    sync_slot.faulted = true;
                }
                self.bindings[i] = None;
                faulted_count += 1;
            }
        }
        faulted_count
    }

    /// Destroys all syncobjs (and their bindings) owned by `context_id`.
    pub fn teardown_context(&mut self, context_id: u32) -> usize {
        let mut removed = 0usize;
        for slot in &mut self.slots {
            if let Some(s) = *slot
                && s.owner_context_id == context_id
            {
                for b in &mut self.bindings {
                    if matches!(b, Some(entry) if entry.handle == s.handle) {
                        *b = None;
                    }
                }
                *slot = None;
                removed += 1;
            }
        }
        removed
    }

    /// Clears all syncobjs and pending bindings during full device shutdown.
    pub fn teardown_all(&mut self) -> usize {
        let mut removed = 0usize;
        for slot in &mut self.slots {
            if slot.take().is_some() {
                removed += 1;
            }
        }
        self.bindings.fill(None);
        removed
    }
}

impl<const MAX_SYNCS: usize, const MAX_BINDINGS: usize> Default
    for SyncTimelineTable<MAX_SYNCS, MAX_BINDINGS>
{
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ih::{VISLANDS30_IV_SRCID_CP_EOP, VISLANDS30_IV_SRCID_SDMA_TRAP, decode_vi_ih_iv};

    #[test]
    fn cross_ring_sdma_upload_gates_compute_dispatch_until_ih_trap_completion() {
        let mut syncs = SyncTimelineTable::<8, 16>::new();
        let mut sdma_fences = FenceTimeline::<8>::new(0);
        let mut mec_fences = FenceTimeline::<8>::new(0);

        let sem = syncs.create(10, 0).expect("create timeline sem");
        let wait_upload = [TimelinePoint::new(sem, 1)];

        // Before SDMA upload signals point 1, compute job MUST NOT be admitted to MEC ring!
        assert_eq!(syncs.can_admit_job(&wait_upload), Ok(false));

        // Emit SDMA upload fence seq=1 and bind it to signal timeline point 1
        let f_sdma = sdma_fences.emit(10, 100, 1_000).expect("sdma fence");
        syncs
            .bind_signal(sem, 1, PolarisRingKind::Sdma(0), f_sdma.seq)
            .expect("bind sdma signal");

        // Still pending until SDMA_TRAP (src_id=224) arrives via IH v3.0
        assert_eq!(
            syncs.check_wait_dep(wait_upload[0]),
            Ok(SyncDependencyStatus::Pending {
                ring: Some(PolarisRingKind::Sdma(0)),
                fence_seq: Some(f_sdma.seq),
            })
        );
        assert_eq!(syncs.can_admit_job(&wait_upload), Ok(false));

        // Deliver IH SDMA_TRAP (224) -> advances sdma_fences & timeline point 1 -> Compute unblocked!
        let iv_sdma = decode_vi_ih_iv([
            u32::from(VISLANDS30_IV_SRCID_SDMA_TRAP),
            f_sdma.seq,
            (10u32 << 16) | (2u32 << 8),
            0,
        ]);
        let summary = syncs
            .process_ih_completion(iv_sdma, None, &mut sdma_fences, &mut mec_fences)
            .expect("process sdma trap")
            .expect("summary");
        assert_eq!(summary.ring, PolarisRingKind::Sdma(0));
        assert_eq!(summary.fences_signaled, 1);
        assert_eq!(summary.timeline_points_advanced, 1);

        // Compute job is now admitted and signals timeline point 2 via CP_EOP (181)
        assert_eq!(syncs.can_admit_job(&wait_upload), Ok(true));
        let f_mec = mec_fences.emit(10, 120, 1_000).expect("mec fence");
        syncs
            .bind_signal(sem, 2, PolarisRingKind::ComputeMec(0), f_mec.seq)
            .expect("bind mec signal");
        assert_eq!(
            syncs.can_admit_job(&[TimelinePoint::new(sem, 2)]),
            Ok(false)
        );

        let iv_eop = decode_vi_ih_iv([
            u32::from(VISLANDS30_IV_SRCID_CP_EOP),
            f_mec.seq,
            (10u32 << 16) | (2u32 << 8) | 1,
            0,
        ]);
        let summary2 = syncs
            .process_ih_completion(iv_eop, None, &mut sdma_fences, &mut mec_fences)
            .expect("process cp_eop")
            .expect("summary2");
        assert_eq!(summary2.ring, PolarisRingKind::ComputeMec(0));
        assert_eq!(summary2.timeline_points_advanced, 1);
        assert_eq!(syncs.can_admit_job(&[TimelinePoint::new(sem, 2)]), Ok(true));
        assert_eq!(syncs.get(sem).expect("sem").completed_point, 2);
    }

    #[test]
    fn reset_cancellation_faults_pending_timeline_waiters_and_prevents_hang() {
        let mut syncs = SyncTimelineTable::<4, 8>::new();
        let sem = syncs.create(7, 0).expect("sem");
        syncs
            .bind_signal(sem, 1, PolarisRingKind::ComputeMec(0), 9)
            .expect("bind");
        // Refuses non-force destroy while bound
        assert_eq!(
            syncs.destroy(sem, 7, false),
            Err(DriverError::PermissionDenied)
        );
        // Reset cancels MEC bindings -> timeline becomes faulted -> waiters observe DeviceLost
        assert_eq!(
            syncs.cancel_ring_bindings_on_reset(PolarisRingKind::ComputeMec(0)),
            1
        );
        assert_eq!(
            syncs.check_wait_dep(TimelinePoint::new(sem, 1)),
            Ok(SyncDependencyStatus::Faulted)
        );
        assert_eq!(
            syncs.can_admit_job(&[TimelinePoint::new(sem, 1)]),
            Err(DriverError::DeviceLost)
        );
        assert_eq!(syncs.destroy(sem, 7, false), Ok(()));
    }
}
