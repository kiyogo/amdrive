/*
 * Minimal Linux Kbuild PCI glue shim for `amdrive.ko` (Phase 4 Offline Kernel Build).
 *
 * SAFETY GUARD (Rule #6 & #24):
 * - All Polaris 10 (`gfx803`) driver logic lives in `#![no_std]` Rust (`amdrive-kmod`).
 * - `allow_unsafe_bind` defaults to `false`: even if loaded inside a VM, `amdrive_probe()`
 *   will NOT bind to any GPU unless explicitly opted in via `allow_unsafe_bind=1`.
 * - NEVER load this module on a host where `amdgpu` drives the primary display GPU.
 */

#include <linux/errno.h>
#include <linux/init.h>
#include <linux/kernel.h>
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/types.h>

/* Rust `#![no_std]` driver logic imported from `crates/amdrive-kmod` */
extern int amdrive_rust_classify_polaris10(u16 vendor_id, u16 device_id, u8 revision_id);
extern u64 amdrive_rust_encode_gmc8_pte(u64 phys_addr, u8 readable, u8 writable, u8 executable,
                                        u8 system_mem);
extern int amdrive_rust_validate_polaris_va(u64 va, u64 len);
extern int amdrive_rust_wavefronts_per_block(u32 bx, u32 by, u32 bz);
extern int amdrive_rust_validate_compute_ib(const u32 *words, size_t len);
extern int amdrive_rust_validate_sdma_v3_ib(const u32 *words, size_t len);
extern u64 amdrive_rust_decode_ih_iv(u32 dw0, u32 dw1, u32 dw2, u32 dw3);
extern u64 amdrive_rust_decode_gmc8_fault_status(u32 addr_reg, u32 status_reg);
extern int amdrive_rust_validate_ucode_common_hdr(const u8 *data, size_t len);
extern int amdrive_rust_recovery_self_test(void);
extern int amdrive_rust_device_lifecycle_self_test(void);
extern int amdrive_rust_bo_sync_self_test(void);
extern int amdrive_rust_queue_lifecycle_self_test(void);

static bool allow_unsafe_bind = false;
module_param(allow_unsafe_bind, bool, 0444);
MODULE_PARM_DESC(allow_unsafe_bind,
                 "Safety gate: must be set to 1 in an isolated secondary-GPU/VFIO VM to permit PCI probe");

static int amdrive_pci_probe(struct pci_dev *pdev, const struct pci_device_id *id)
{
    int variant;
    (void)id;

    if (!allow_unsafe_bind) {
        dev_info(&pdev->dev,
                 "amdrive: refusing live PCI bind because allow_unsafe_bind=0 (host safety gate)\n");
        return -ENODEV;
    }

    variant = amdrive_rust_classify_polaris10(pdev->vendor, pdev->device, pdev->revision);
    if (variant <= 0) {
        return -ENODEV;
    }

    dev_info(&pdev->dev,
             "amdrive: Rust Polaris10 HAL matched %04x:%04x rev 0x%02x (variant=%d) in safe read-only stub\n",
             pdev->vendor, pdev->device, pdev->revision, variant);
    return -ENODEV; /* Phase 4 skeleton: never claim ownership from stock amdgpu yet */
}

static void amdrive_pci_remove(struct pci_dev *pdev)
{
    dev_info(&pdev->dev, "amdrive: pci_remove\n");
}

static const struct pci_device_id amdrive_pci_ids[] = {
    { PCI_DEVICE(0x1002, 0x67df) }, /* Polaris 10 (RX 480/580/590) */
    { PCI_DEVICE(0x1002, 0x6fdf) }, /* Polaris 20 XL / RX 590 GME */
    { PCI_DEVICE(0x1002, 0x67ff) }, /* Revision-gated Polaris 10/11 */
    { 0, }
};
/* Intentionally omit MODULE_DEVICE_TABLE(pci, ...) so udev never auto-loads amdrive.ko over amdgpu. */

static struct pci_driver amdrive_pci_driver = {
    .name = "amdrive",
    .id_table = amdrive_pci_ids,
    .probe = amdrive_pci_probe,
    .remove = amdrive_pci_remove,
};

static int __init amdrive_init(void)
{
    static const u32 sdma_copy_ib[8] = {
        0x00000001U, /* SDMA_OP_COPY | SDMA_SUBOP_COPY_LINEAR */
        4096U,       /* SDMA v3.0 raw byte_count */
        0U,
        0x00010000U, 0x00000001U,
        0x00020000U, 0x00000001U,
        0x00000000U,
    };
    int cls = amdrive_rust_classify_polaris10(0x1002, 0x6fdf, 0xe7);
    u64 pte = amdrive_rust_encode_gmc8_pte(0x100000000ULL, 1, 1, 1, 0);
    int va_ok = amdrive_rust_validate_polaris_va(0x10000ULL, 4096ULL);
    int waves = amdrive_rust_wavefronts_per_block(256, 1, 1);
    u64 iv_eop = amdrive_rust_decode_ih_iv(181U, 0x1U, 0x00010203U, 0U);
    int sdma_ok = amdrive_rust_validate_sdma_v3_ib(sdma_copy_ib, ARRAY_SIZE(sdma_copy_ib));
    u64 gmc_fault = amdrive_rust_decode_gmc8_fault_status(0x005DEAD0U, 0x05048011U);
    int rec_ok = amdrive_rust_recovery_self_test();
    int dev_ok = amdrive_rust_device_lifecycle_self_test();
    int bo_sync_ok = amdrive_rust_bo_sync_self_test();
    int queue_ok = amdrive_rust_queue_lifecycle_self_test();

    if (cls != 2 || pte == 0 || va_ok != 0 || waves != 4 || (iv_eop & (1ULL << 33)) == 0 ||
        sdma_ok != 0 || (gmc_fault >> 32) != 0x005DEAD0ULL ||
        ((gmc_fault >> 17) & 0xFULL) != 2ULL || (gmc_fault & (1ULL << 21)) == 0 ||
        rec_ok != 0 || dev_ok != 0 || bo_sync_ok != 0 || queue_ok != 0) {
        pr_err("amdrive: Rust no_std HAL self-check failed (cls=%d pte=%#llx va=%d waves=%d iv=%#llx sdma=%d fault=%#llx rec=%d dev=%d bosync=%d queue=%d)\n",
               cls, (unsigned long long)pte, va_ok, waves, (unsigned long long)iv_eop,
               sdma_ok, (unsigned long long)gmc_fault, rec_ok, dev_ok, bo_sync_ok, queue_ok);
        return -EINVAL;
    }

    pr_info("amdrive: Rust Polaris10 (gfx803) kernel core initialized (waves256=%d, allow_unsafe_bind=%d)\n",
            waves, allow_unsafe_bind ? 1 : 0);
    return pci_register_driver(&amdrive_pci_driver);
}

static void __exit amdrive_exit(void)
{
    pci_unregister_driver(&amdrive_pci_driver);
    pr_info("amdrive: unloaded\n");
}

module_init(amdrive_init);
module_exit(amdrive_exit);

MODULE_LICENSE("Dual MIT/GPL");
MODULE_AUTHOR("amdrive contributors");
MODULE_DESCRIPTION("amdrive — Native Rust AMD Polaris (gfx803) GPU Driver (Phase 4 Offline Kernel Build)");
MODULE_VERSION("0.1.0");
