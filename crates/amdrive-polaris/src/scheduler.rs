//! Fixed-capacity `#![no_std]` per-context priority/FIFO GPU queue scheduler.
//!
//! Models Linux `drm_sched` / `amdgpu_ctx` priority tiers (`High`, `Normal`, `Low`)
//! with deterministic round-robin selection within each tier, context guilty-ban
//! enforcement after GPU hang / VM-fault recovery, and zero heap allocation.

use amdrive_core::{DriverError, DriverResult};

/// Context scheduling priority tier (matches `AMDGPU_CTX_PRIORITY_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ContextPriority {
    Low = 0,
    Normal = 1,
    High = 2,
}

/// Registered compute / DMA submission context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextSlot {
    pub context_id: u32,
    pub vmid_hint: u8,
    pub priority: ContextPriority,
    /// Set to `true` after this context causes a GPU hang or VM fault (`VRAM_LOST` / ban).
    pub banned: bool,
    /// Number of queued jobs belonging to this context.
    pub queued_jobs: u16,
}

/// Scheduled submission job queued for dispatch to a Polaris 10 hardware ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScheduledJob {
    pub job_id: u64,
    pub context_id: u32,
    pub priority: ContextPriority,
    /// Logical Indirect Buffer identifier / token supplied by upper layers.
    pub ib_token: u64,
    pub ib_dwords: u32,
    pub submitted_at_ms: u64,
}

/// Fixed-capacity `#![no_std]` GPU queue scheduler (`MAX_CTX` contexts, `MAX_JOBS` pending jobs).
#[derive(Debug)]
pub struct QueueScheduler<const MAX_CTX: usize, const MAX_JOBS: usize> {
    contexts: [Option<ContextSlot>; MAX_CTX],
    jobs: [Option<ScheduledJob>; MAX_JOBS],
    next_job_id: u64,
    rr_cursor: usize,
}

impl<const MAX_CTX: usize, const MAX_JOBS: usize> QueueScheduler<MAX_CTX, MAX_JOBS> {
    pub const fn new() -> Self {
        Self {
            contexts: [None; MAX_CTX],
            jobs: [None; MAX_JOBS],
            next_job_id: 1,
            rr_cursor: 0,
        }
    }

    /// Registers a new scheduling context (`context_id` must be non-zero and unique).
    pub fn register_context(
        &mut self,
        context_id: u32,
        vmid_hint: u8,
        priority: ContextPriority,
    ) -> DriverResult<()> {
        if context_id == 0 || vmid_hint >= 16 {
            return Err(DriverError::InvalidArgument);
        }
        if self
            .contexts
            .iter()
            .flatten()
            .any(|c| c.context_id == context_id)
        {
            return Err(DriverError::InvalidArgument);
        }
        let slot = self
            .contexts
            .iter_mut()
            .find(|s| s.is_none())
            .ok_or(DriverError::OutOfMemory)?;
        *slot = Some(ContextSlot {
            context_id,
            vmid_hint,
            priority,
            banned: false,
            queued_jobs: 0,
        });
        Ok(())
    }

    /// Marks `context_id` as guilty/banned and purges all its un-dispatched jobs.
    /// Returns the number of dropped queued jobs.
    pub fn ban_context(&mut self, context_id: u32) -> DriverResult<usize> {
        let ctx = self
            .contexts
            .iter_mut()
            .flatten()
            .find(|c| c.context_id == context_id)
            .ok_or(DriverError::InvalidHandle)?;
        ctx.banned = true;
        ctx.queued_jobs = 0;

        let mut purged = 0usize;
        for slot in &mut self.jobs {
            if let Some(j) = slot
                && j.context_id == context_id
            {
                *slot = None;
                purged += 1;
            }
        }
        Ok(purged)
    }

    /// Unregisters a context if it has no remaining queued jobs (or after ban/purge).
    pub fn unregister_context(&mut self, context_id: u32) -> DriverResult<()> {
        let slot = self
            .contexts
            .iter_mut()
            .find(|s| matches!(s, Some(c) if c.context_id == context_id))
            .ok_or(DriverError::InvalidHandle)?;
        if let Some(c) = slot
            && c.queued_jobs > 0
        {
            return Err(DriverError::PermissionDenied);
        }
        *slot = None;
        Ok(())
    }

    /// Enqueues a validated job for `context_id`. Rejects banned or unknown contexts.
    pub fn enqueue(
        &mut self,
        context_id: u32,
        ib_token: u64,
        ib_dwords: u32,
        submitted_at_ms: u64,
    ) -> DriverResult<ScheduledJob> {
        if ib_dwords == 0 {
            return Err(DriverError::InvalidArgument);
        }
        let ctx = self
            .contexts
            .iter_mut()
            .flatten()
            .find(|c| c.context_id == context_id)
            .ok_or(DriverError::InvalidHandle)?;
        if ctx.banned {
            return Err(DriverError::DeviceLost);
        }

        let job_slot = self
            .jobs
            .iter_mut()
            .find(|j| j.is_none())
            .ok_or(DriverError::OutOfMemory)?;

        let job = ScheduledJob {
            job_id: self.next_job_id,
            context_id,
            priority: ctx.priority,
            ib_token,
            ib_dwords,
            submitted_at_ms,
        };
        self.next_job_id += 1;
        ctx.queued_jobs = ctx.queued_jobs.saturating_add(1);
        *job_slot = Some(job);
        Ok(job)
    }

    /// Pops the next job to submit to the hardware ring:
    /// highest priority tier first (`High > Normal > Low`), FIFO (`job_id`) within each tier
    /// with round-robin tie-breaking across distinct contexts of the same priority.
    pub fn pop_next(&mut self) -> Option<ScheduledJob> {
        let mut best_tier: Option<ContextPriority> = None;
        for j in self.jobs.iter().flatten() {
            best_tier = Some(match best_tier {
                None => j.priority,
                Some(t) => {
                    if j.priority > t {
                        j.priority
                    } else {
                        t
                    }
                }
            });
        }
        let tier = best_tier?;

        // Find the next context in round-robin order that has a pending job in `tier`.
        let mut chosen_ctx: Option<u32> = None;
        for step in 0..MAX_CTX {
            let idx = (self.rr_cursor + step) % MAX_CTX;
            if let Some(c) = self.contexts[idx]
                && !c.banned
                && c.priority == tier
                && c.queued_jobs > 0
            {
                chosen_ctx = Some(c.context_id);
                self.rr_cursor = (idx + 1) % MAX_CTX;
                break;
            }
        }
        let target_ctx = chosen_ctx?;

        // Pick oldest FIFO job (`min job_id`) belonging to `target_ctx`.
        let mut best_slot: Option<(usize, u64)> = None;
        for (i, slot) in self.jobs.iter().enumerate() {
            if let Some(j) = slot
                && j.context_id == target_ctx
            {
                let is_earlier = match best_slot {
                    None => true,
                    Some((_, best_id)) => j.job_id < best_id,
                };
                if is_earlier {
                    best_slot = Some((i, j.job_id));
                }
            }
        }
        let (idx, _) = best_slot?;
        let job = self.jobs[idx].take()?;
        if let Some(c) = self
            .contexts
            .iter_mut()
            .flatten()
            .find(|c| c.context_id == job.context_id)
        {
            c.queued_jobs = c.queued_jobs.saturating_sub(1);
        }
        Some(job)
    }

    pub fn pending_jobs(&self) -> usize {
        self.jobs.iter().filter(|j| j.is_some()).count()
    }
}

impl<const MAX_CTX: usize, const MAX_JOBS: usize> Default for QueueScheduler<MAX_CTX, MAX_JOBS> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedules_high_priority_first_and_round_robins_equal_tiers() {
        let mut sched = QueueScheduler::<8, 16>::new();
        sched
            .register_context(1, 1, ContextPriority::Normal)
            .expect("ctx1");
        sched
            .register_context(2, 2, ContextPriority::Normal)
            .expect("ctx2");
        sched
            .register_context(3, 3, ContextPriority::High)
            .expect("ctx3");

        let j1 = sched.enqueue(1, 0x101, 32, 10).expect("j1");
        let j2 = sched.enqueue(1, 0x102, 32, 11).expect("j2");
        let j3 = sched.enqueue(2, 0x201, 32, 12).expect("j3");
        let j4 = sched.enqueue(3, 0x301, 32, 13).expect("j4");

        // High priority ctx3 always runs first
        assert_eq!(sched.pop_next().expect("high job").job_id, j4.job_id);
        // Then equal-priority Normal contexts alternate fairly (ctx1, ctx2, ctx1)
        let p1 = sched.pop_next().expect("p1");
        let p2 = sched.pop_next().expect("p2");
        let p3 = sched.pop_next().expect("p3");
        assert_ne!(p1.context_id, p2.context_id);
        assert_eq!(p1.job_id, j1.job_id);
        assert_eq!(p2.job_id, j3.job_id);
        assert_eq!(p3.job_id, j2.job_id);
        assert!(sched.pop_next().is_none());
    }

    #[test]
    fn banning_guilty_context_purges_its_jobs_and_rejects_new_ones() {
        let mut sched = QueueScheduler::<4, 8>::new();
        sched
            .register_context(10, 1, ContextPriority::Normal)
            .expect("ctx10");
        sched
            .register_context(20, 2, ContextPriority::Normal)
            .expect("ctx20");
        sched.enqueue(10, 1, 16, 0).expect("e1");
        sched.enqueue(10, 2, 16, 1).expect("e2");
        sched.enqueue(20, 3, 16, 2).expect("e3");

        let purged = sched.ban_context(10).expect("ban");
        assert_eq!(purged, 2);
        assert_eq!(sched.pending_jobs(), 1);
        assert_eq!(sched.enqueue(10, 4, 16, 3), Err(DriverError::DeviceLost));

        // Innocent ctx20 job survives intact
        let survivor = sched.pop_next().expect("ctx20 job");
        assert_eq!(survivor.context_id, 20);
        assert_eq!(survivor.ib_token, 3);
    }
}
