//! Polaris 10 (`gfx803`) hardware fence & monotonic timeline tracker (`#![no_std]`).
//!
//! Modeled after `torvalds/linux@693c2e04`: `drivers/gpu/drm/amd/amdgpu/amdgpu_fence.c`.
//! Polaris CP `EVENT_WRITE_EOP` and SDMA `FENCE` write a 32-bit sequence number to a
//! host-visible fence slot; wrap-around is handled via signed 32-bit modular arithmetic.

use amdrive_core::{DriverError, DriverResult};

/// Outcome of a hardware fence slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FenceState {
    /// Emitted to a ring and waiting for GPU completion.
    Pending,
    /// Signaled normally by GPU hardware sequence writeback.
    Signaled,
    /// Exceeded hardware watchdog timeout (triggers GPU recovery).
    TimedOut,
    /// Canceled after GPU hang / VM-fault reset (`guilty` or `innocent` victim).
    Canceled { guilty: bool },
}

/// Individual in-flight fence record tracked without heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FenceRecord {
    pub seq: u32,
    pub context_id: u32,
    pub submitted_at_ms: u64,
    pub timeout_ms: u64,
    pub state: FenceState,
}

/// Returns `true` iff `hw_seq` has reached or passed `target_seq` under 32-bit modular wrap.
///
/// Matches Linux kernel `time_after_eq` / `dma_fence_is_later` signed difference semantics.
#[inline]
pub const fn is_seq_signaled(hw_seq: u32, target_seq: u32) -> bool {
    (hw_seq.wrapping_sub(target_seq) as i32) >= 0
}

/// Fixed-capacity `#![no_std]` fence timeline for a single hardware ring.
#[derive(Debug)]
pub struct FenceTimeline<const MAX_INFLIGHT: usize> {
    next_seq: u32,
    last_hw_seq: u32,
    slots: [Option<FenceRecord>; MAX_INFLIGHT],
}

impl<const MAX_INFLIGHT: usize> FenceTimeline<MAX_INFLIGHT> {
    /// Creates a new timeline starting at initial sequence `initial_seq` (usually `0`).
    pub const fn new(initial_seq: u32) -> Self {
        Self {
            next_seq: initial_seq,
            last_hw_seq: initial_seq,
            slots: [None; MAX_INFLIGHT],
        }
    }

    pub const fn last_emitted_seq(&self) -> u32 {
        self.next_seq
    }

    pub const fn last_hw_seq(&self) -> u32 {
        self.last_hw_seq
    }

    /// Number of currently `Pending` fences on this ring.
    pub fn pending_count(&self) -> usize {
        let mut n = 0;
        for s in &self.slots {
            if matches!(
                s,
                Some(FenceRecord {
                    state: FenceState::Pending,
                    ..
                })
            ) {
                n += 1;
            }
        }
        n
    }

    /// Allocates the next monotonic 32-bit sequence number and records it in-flight.
    pub fn emit(
        &mut self,
        context_id: u32,
        now_ms: u64,
        timeout_ms: u64,
    ) -> DriverResult<FenceRecord> {
        if timeout_ms == 0 {
            return Err(DriverError::InvalidArgument);
        }
        let slot = self
            .slots
            .iter_mut()
            .find(|s| s.is_none() || !matches!(s, Some(r) if r.state == FenceState::Pending))
            .ok_or(DriverError::OutOfMemory)?;

        self.next_seq = self.next_seq.wrapping_add(1);
        let rec = FenceRecord {
            seq: self.next_seq,
            context_id,
            submitted_at_ms: now_ms,
            timeout_ms,
            state: FenceState::Pending,
        };
        *slot = Some(rec);
        Ok(rec)
    }

    /// Processes a hardware fence writeback value (e.g. after `VISLANDS30_IV_SRCID_CP_EOP`).
    ///
    /// Returns the number of newly signaled fences.
    pub fn process_hw_seq(&mut self, hw_seq: u32) -> usize {
        if is_seq_signaled(hw_seq, self.last_hw_seq) {
            self.last_hw_seq = hw_seq;
        }
        let mut newly_signaled = 0usize;
        for slot in &mut self.slots {
            if let Some(rec) = slot
                && rec.state == FenceState::Pending
                && is_seq_signaled(self.last_hw_seq, rec.seq)
            {
                rec.state = FenceState::Signaled;
                newly_signaled += 1;
            }
        }
        newly_signaled
    }

    /// Checks whether the oldest pending fence has exceeded its watchdog deadline at `now_ms`.
    ///
    /// If timed out, marks that fence `TimedOut` and returns its record for recovery triage.
    pub fn poll_timeout(&mut self, now_ms: u64) -> Option<FenceRecord> {
        let mut oldest: Option<(usize, u32)> = None;
        for (i, slot) in self.slots.iter().enumerate() {
            if let Some(rec) = slot
                && rec.state == FenceState::Pending
            {
                let is_older = match oldest {
                    None => true,
                    Some((_, prev_seq)) => !is_seq_signaled(rec.seq, prev_seq),
                };
                if is_older {
                    oldest = Some((i, rec.seq));
                }
            }
        }
        let (idx, _) = oldest?;
        let rec = self.slots[idx].as_mut()?;
        if now_ms.saturating_sub(rec.submitted_at_ms) >= rec.timeout_ms {
            rec.state = FenceState::TimedOut;
            Some(*rec)
        } else {
            None
        }
    }

    /// Queries the latest known state of `seq`.
    pub fn query(&self, seq: u32) -> FenceState {
        for rec in self.slots.iter().flatten() {
            if rec.seq == seq {
                return rec.state;
            }
        }
        if is_seq_signaled(self.last_hw_seq, seq) {
            FenceState::Signaled
        } else {
            FenceState::Pending
        }
    }

    /// Cancels all remaining pending/timed-out fences during GPU reset, tagging `guilty_ctx`.
    pub fn cancel_inflight_on_reset(&mut self, guilty_ctx: Option<u32>) -> usize {
        let mut canceled = 0usize;
        for rec in self.slots.iter_mut().flatten() {
            if matches!(rec.state, FenceState::Pending | FenceState::TimedOut) {
                rec.state = FenceState::Canceled {
                    guilty: guilty_ctx == Some(rec.context_id),
                };
                canceled += 1;
            }
        }
        self.last_hw_seq = self.next_seq;
        canceled
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequence_wraparound_and_signaling_work_across_u32_max() {
        let mut tl = FenceTimeline::<8>::new(u32::MAX - 1);
        let f1 = tl.emit(10, 100, 500).expect("f1");
        let f2 = tl.emit(10, 110, 500).expect("f2");
        let f3 = tl.emit(20, 120, 500).expect("f3");

        assert_eq!(f1.seq, u32::MAX);
        assert_eq!(f2.seq, 0);
        assert_eq!(f3.seq, 1);
        assert_eq!(tl.pending_count(), 3);

        // Signal up to wrapped seq 0 -> f1 & f2 complete, f3 still pending
        assert_eq!(tl.process_hw_seq(0), 2);
        assert_eq!(tl.query(f1.seq), FenceState::Signaled);
        assert_eq!(tl.query(f2.seq), FenceState::Signaled);
        assert_eq!(tl.query(f3.seq), FenceState::Pending);
        assert_eq!(tl.pending_count(), 1);
    }

    #[test]
    fn timeout_detection_and_reset_cancellation_tag_guilty_context() {
        let mut tl = FenceTimeline::<8>::new(0);
        let f1 = tl.emit(42, 1_000, 2_000).expect("f1");
        let f2 = tl.emit(99, 1_100, 2_000).expect("f2");

        assert!(tl.poll_timeout(2_500).is_none());
        let culprit = tl.poll_timeout(3_000).expect("f1 must time out");
        assert_eq!(culprit.seq, f1.seq);
        assert_eq!(culprit.context_id, 42);
        assert_eq!(tl.query(f1.seq), FenceState::TimedOut);

        let canceled = tl.cancel_inflight_on_reset(Some(42));
        assert_eq!(canceled, 2);
        assert_eq!(tl.query(f1.seq), FenceState::Canceled { guilty: true });
        assert_eq!(tl.query(f2.seq), FenceState::Canceled { guilty: false });
        assert_eq!(tl.pending_count(), 0);
    }
}
