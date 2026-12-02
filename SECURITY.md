# Security & Hardware Safety Policy

## Hardware & Host Safety Rules

1. **No tampering with hardware protections:** `amdrive` must never disable thermal throttling, modify voltages, overclock/undervolt, alter fan curves, or disable hardware/firmware security boundaries.
2. **No unauthorized firmware redistribution:** `amdrive` never commits or redistributes proprietary AMD microcode blobs. Linux systems load vendor-signed firmware from `/lib/firmware/amdgpu/` provided by the OS distribution.
3. **No unattended kernel driver replacement:** Build and test commands must never automatically unload `amdgpu`, bind `amdrive.ko` to a live display GPU, or reboot the machine.
4. **Process memory isolation:** GPU memory allocators and virtual memory managers must strictly isolate allocations per context/process, validate bounds, prevent double-free and use-after-free, and avoid leaking device memory across processes.
5. **No secret leakage:** Never commit credentials, tokens, private keys, or host-identifying personal data to the repository.

## Safe Hardware Bring-Up Requirements

Any future kernel driver hardware test (`amdrive.ko`) requires:
- Explicit operator approval.
- A secondary GPU or VFIO passthrough VM isolated from the host display.
- Verified rollback to stock `amdgpu` and bounded command timeouts.
