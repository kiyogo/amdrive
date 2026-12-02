//! Polaris 10 / 20 PCI Device ID identification table.
//!
//! Source: `torvalds/linux/drivers/gpu/drm/amd/amdgpu/amdgpu_drv.c`
//! (`commit 693c2e04e3f1d4c59af236e1211b7b8cb165a790`).

use amdrive_core::PciId;
use amdrive_core::device::AMD_PCI_VENDOR_ID;

/// Unconditional `CHIP_POLARIS10` PCI Device IDs from Linux `amdgpu_drv.c`.
pub const POLARIS10_PCI_IDS: &[u16] = &[
    0x67C0, 0x67C1, 0x67C2, 0x67C4, 0x67C7, 0x67C8, 0x67C9, 0x67CA, 0x67CC, 0x67CF, 0x67D0, 0x67D4,
    0x67DF, // Standard RX 470 / 480 / 570 / 580 / 590 (Polaris 10 / 20 / 30)
    0x6FDF, // Polaris 20 XL: RX 580 2048SP / RX 590 GME (observed live rev 0xe7)
];

/// PCI revisions of device ID `0x67FF` classified as `CHIP_POLARIS10` in Linux `amdgpu_drv.c`.
pub const POLARIS10_67FF_REVISIONS: &[u8] = &[0xE3, 0xE7, 0xF3, 0xF7];

/// Polaris SKU classification (advisory label only; never infer CU count from this).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PolarisVariant {
    Polaris10Standard,
    Polaris20XlOrRx590Gme,
    Polaris10RevGated67ff,
}

/// Returns `true` if `pci` matches an upstream Linux `CHIP_POLARIS10` entry.
pub fn is_polaris10_pci(pci: PciId) -> bool {
    classify_polaris10(pci).is_some()
}

/// Classifies a PCI ID if it belongs to `CHIP_POLARIS10`.
pub fn classify_polaris10(pci: PciId) -> Option<PolarisVariant> {
    if pci.vendor_id != AMD_PCI_VENDOR_ID {
        return None;
    }
    if pci.device_id == 0x6FDF {
        return Some(PolarisVariant::Polaris20XlOrRx590Gme);
    }
    if POLARIS10_PCI_IDS.contains(&pci.device_id) {
        return Some(PolarisVariant::Polaris10Standard);
    }
    if pci.device_id == 0x67FF && POLARIS10_67FF_REVISIONS.contains(&pci.revision_id) {
        return Some(PolarisVariant::Polaris10RevGated67ff);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(vendor: u16, device: u16, rev: u8) -> PciId {
        PciId {
            vendor_id: vendor,
            device_id: device,
            revision_id: rev,
            subsystem_vendor_id: 0,
            subsystem_device_id: 0,
        }
    }

    #[test]
    fn matches_standard_rx590_and_rx590_gme() {
        assert_eq!(
            classify_polaris10(mk(0x1002, 0x67DF, 0xE1)),
            Some(PolarisVariant::Polaris10Standard)
        );
        assert_eq!(
            classify_polaris10(mk(0x1002, 0x6FDF, 0xE7)),
            Some(PolarisVariant::Polaris20XlOrRx590Gme)
        );
    }

    #[test]
    fn enforces_67ff_revision_gate() {
        for &rev in &[0xE3, 0xE7, 0xF3, 0xF7] {
            assert_eq!(
                classify_polaris10(mk(0x1002, 0x67FF, rev)),
                Some(PolarisVariant::Polaris10RevGated67ff)
            );
        }
        assert_eq!(classify_polaris10(mk(0x1002, 0x67FF, 0xCF)), None);
        assert_eq!(classify_polaris10(mk(0x10DE, 0x67DF, 0xE1)), None);
    }
}
