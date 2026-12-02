//! Polaris 10 (`gfx803`) GPU Hang & VM-Fault Recovery State Machine (`#![no_std]`).
//!
//! Directly modeled on:
//! - `torvalds/linux@693c2e04`: `amdgpu_device_gpu_recover()` & `vram_lost_counter`
//! - `amdrive` forensic postmortem `reverse-engineering/findings/incident-pm4-001.md`:
//!   when a compute dispatch triggers `GFX_PAGE_INV_FAULT` (`src_id = 146`),
//!   `GFX_MEM_PROT_FAULT` (`src_id = 147`), or a ring watchdog timeout, the driver
//!   must halt submission, tag the guilty context, reset the GPU engine, increment
//!   `vram_lost_counter`, and refuse new work until VRAM & page tables are rebuilt.

use amdrive_core::{DriverError, DriverResult};

/// Lifecycle state of the native Polaris 10 compute engine & recovery pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum RecoveryState {
    /// Engine healthy and idle, accepting submissions.
    Idle = 0,
    /// One or more jobs submitted to the hardware ring.
    Submitted = 1,
    /// GPU actively executing queued work.
    Running = 2,
    /// Hardware watchdog expired on an in-flight fence.
    TimedOut = 3,
    /// Polaris IH v3.0 reported a GPUVM page/protection fault (`src_id = 141/146/147`).
    VmFaulted = 4,
    /// Hardware soft/hard reset (PCI/BACO/mode1) in progress; submissions blocked.
    Resetting = 5,
    /// Reset completed with VRAM contents lost; awaits explicit VRAM/page-table re-init.
    VramLost = 6,
    /// Engine re-initialized and verified after recovery; transitions to `Idle` on next clear.
    Recovered = 7,
    /// Reset retry budget exhausted; device permanently wedged until cold reboot.
    UnrecoverableFatal = 8,
}

/// Fault trigger event fed into [`RecoveryController::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryEvent {
    /// Job pushed to ring for `context_id`.
    Submit { context_id: u32 },
    /// Ring doorbell rung / GPU began execution.
    BeginExecution,
    /// All in-flight fences completed cleanly.
    AllFencesSignaled,
    /// Watchdog detected hung fence for `guilty_context_id`.
    WatchdogTimeout { guilty_context_id: u32 },
    /// Polaris IH v3.0 reported a VM fault (`src_id`, `vmid`, optional `guilty_context_id`).
    VmFault {
        src_id: u8,
        vmid: u8,
        guilty_context_id: Option<u32>,
    },
    /// Driver initiates engine/GPU reset.
    StartReset,
    /// Hardware reset finished (`vram_lost = true` if GDDR5/VRAM contents were invalidated).
    ResetComplete { vram_lost: bool },
    /// Driver finished rebuilding page tables, firmware rings, and VRAM allocator state.
    VramReinitialized,
    /// Hardware reset failed (e.g. PCI link lost or SMU unresponsive).
    ResetFailed,
    /// Acknowledge `Recovered` state and return to `Idle`.
    AcknowledgeRecovered,
}

/// Deterministic `#![no_std]` GPU hang / VM-fault recovery controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoveryController {
    state: RecoveryState,
    max_consecutive_resets: u32,
    consecutive_resets: u32,
    total_resets: u32,
    vram_lost_counter: u64,
    last_guilty_context: Option<u32>,
    last_fault_src_id: Option<u8>,
    last_fault_vmid: Option<u8>,
}

impl RecoveryController {
    /// Creates a new controller in `Idle` state with a strict consecutive reset budget.
    pub const fn new(max_consecutive_resets: u32) -> Self {
        Self {
            state: RecoveryState::Idle,
            max_consecutive_resets,
            consecutive_resets: 0,
            total_resets: 0,
            vram_lost_counter: 0,
            last_guilty_context: None,
            last_fault_src_id: None,
            last_fault_vmid: None,
        }
    }

    pub const fn state(&self) -> RecoveryState {
        self.state
    }

    pub const fn vram_lost_counter(&self) -> u64 {
        self.vram_lost_counter
    }

    pub const fn total_resets(&self) -> u32 {
        self.total_resets
    }

    pub const fn last_guilty_context(&self) -> Option<u32> {
        self.last_guilty_context
    }

    pub const fn last_fault_src_id(&self) -> Option<u8> {
        self.last_fault_src_id
    }

    pub const fn last_fault_vmid(&self) -> Option<u8> {
        self.last_fault_vmid
    }

    /// Returns `true` iff new command submissions may safely enter the hardware ring.
    pub const fn can_accept_submission(&self) -> bool {
        matches!(
            self.state,
            RecoveryState::Idle | RecoveryState::Submitted | RecoveryState::Running
        )
    }

    /// Advances the recovery state machine strictly along legal transitions.
    pub fn step(&mut self, event: RecoveryEvent) -> DriverResult<RecoveryState> {
        use RecoveryEvent as E;
        use RecoveryState as S;

        match (self.state, event) {
            // Normal healthy execution path
            (S::Idle | S::Submitted | S::Running, E::Submit { .. }) => {
                if self.state == S::Idle {
                    self.state = S::Submitted;
                }
                Ok(self.state)
            }
            (S::Submitted, E::BeginExecution) => {
                self.state = S::Running;
                Ok(self.state)
            }
            (S::Submitted | S::Running, E::AllFencesSignaled) => {
                self.consecutive_resets = 0;
                self.state = S::Idle;
                Ok(self.state)
            }

            // Fault / hang detection from active execution
            (S::Submitted | S::Running, E::WatchdogTimeout { guilty_context_id }) => {
                self.last_guilty_context = Some(guilty_context_id);
                self.state = S::TimedOut;
                Ok(self.state)
            }
            (
                S::Idle | S::Submitted | S::Running,
                E::VmFault {
                    src_id,
                    vmid,
                    guilty_context_id,
                },
            ) => {
                self.last_fault_src_id = Some(src_id);
                self.last_fault_vmid = Some(vmid);
                self.last_guilty_context = guilty_context_id;
                self.state = S::VmFaulted;
                Ok(self.state)
            }

            // Initiate reset
            (S::TimedOut | S::VmFaulted, E::StartReset) => {
                if self.consecutive_resets >= self.max_consecutive_resets {
                    self.state = S::UnrecoverableFatal;
                    return Err(DriverError::DeviceLost);
                }
                self.consecutive_resets += 1;
                self.total_resets += 1;
                self.state = S::Resetting;
                Ok(self.state)
            }

            // Reset outcomes
            (S::Resetting, E::ResetComplete { vram_lost: true }) => {
                self.vram_lost_counter += 1;
                self.state = S::VramLost;
                Ok(self.state)
            }
            (S::Resetting, E::ResetComplete { vram_lost: false }) => {
                self.state = S::Recovered;
                Ok(self.state)
            }
            (S::Resetting, E::ResetFailed) => {
                self.state = S::UnrecoverableFatal;
                Err(DriverError::DeviceLost)
            }

            // Post-reset VRAM re-initialization and return to Idle
            (S::VramLost, E::VramReinitialized) => {
                self.state = S::Recovered;
                Ok(self.state)
            }
            (S::Recovered, E::AcknowledgeRecovered) => {
                self.state = S::Idle;
                Ok(self.state)
            }

            // Any illegal transition (e.g. submitting during VramLost/Resetting/UnrecoverableFatal)
            (S::UnrecoverableFatal, _) => Err(DriverError::DeviceLost),
            _ => Err(DriverError::InvalidArgument),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ih::VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT;

    #[test]
    fn full_vm_fault_reset_vram_lost_recovery_cycle() {
        let mut rc = RecoveryController::new(3);
        assert!(rc.can_accept_submission());
        assert_eq!(
            rc.step(RecoveryEvent::Submit { context_id: 7 }),
            Ok(RecoveryState::Submitted)
        );
        assert_eq!(
            rc.step(RecoveryEvent::BeginExecution),
            Ok(RecoveryState::Running)
        );
        // Simulate incident-pm4-001 style GFX_PAGE_INV_FAULT (src_id=146)
        assert_eq!(
            rc.step(RecoveryEvent::VmFault {
                src_id: VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT,
                vmid: 4,
                guilty_context_id: Some(7),
            }),
            Ok(RecoveryState::VmFaulted)
        );
        assert!(!rc.can_accept_submission());
        assert_eq!(rc.last_guilty_context(), Some(7));
        assert_eq!(
            rc.last_fault_src_id(),
            Some(VISLANDS30_IV_SRCID_GFX_PAGE_INV_FAULT)
        );
        assert_eq!(rc.last_fault_vmid(), Some(4));

        // Submissions MUST be blocked until reset + VRAM reinit + ack
        assert_eq!(
            rc.step(RecoveryEvent::Submit { context_id: 8 }),
            Err(DriverError::InvalidArgument)
        );
        assert_eq!(
            rc.step(RecoveryEvent::StartReset),
            Ok(RecoveryState::Resetting)
        );
        assert_eq!(
            rc.step(RecoveryEvent::ResetComplete { vram_lost: true }),
            Ok(RecoveryState::VramLost)
        );
        assert_eq!(rc.vram_lost_counter(), 1);
        assert_eq!(
            rc.step(RecoveryEvent::Submit { context_id: 8 }),
            Err(DriverError::InvalidArgument)
        );
        assert_eq!(
            rc.step(RecoveryEvent::VramReinitialized),
            Ok(RecoveryState::Recovered)
        );
        assert_eq!(
            rc.step(RecoveryEvent::AcknowledgeRecovered),
            Ok(RecoveryState::Idle)
        );
        assert!(rc.can_accept_submission());
    }

    #[test]
    fn exhausting_consecutive_reset_budget_latches_unrecoverable_fatal() {
        let mut rc = RecoveryController::new(1);
        rc.step(RecoveryEvent::Submit { context_id: 1 })
            .expect("submit 1");
        rc.step(RecoveryEvent::WatchdogTimeout {
            guilty_context_id: 1,
        })
        .expect("timeout 1");
        rc.step(RecoveryEvent::StartReset).expect("reset 1");
        rc.step(RecoveryEvent::ResetComplete { vram_lost: false })
            .expect("complete 1");
        rc.step(RecoveryEvent::AcknowledgeRecovered).expect("ack 1");

        // Immediate second timeout without a clean completion exhausts budget (1)
        rc.step(RecoveryEvent::Submit { context_id: 2 })
            .expect("submit 2");
        rc.step(RecoveryEvent::WatchdogTimeout {
            guilty_context_id: 2,
        })
        .expect("timeout 2");
        assert_eq!(
            rc.step(RecoveryEvent::StartReset),
            Err(DriverError::DeviceLost)
        );
        assert_eq!(rc.state(), RecoveryState::UnrecoverableFatal);
        assert_eq!(
            rc.step(RecoveryEvent::AcknowledgeRecovered),
            Err(DriverError::DeviceLost)
        );
    }
}
