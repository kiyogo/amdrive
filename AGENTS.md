# AGENTS.md

Mandatory engineering rules for every AI agent working on **amdrive** — Native Rust AMD GPU Driver with CUDA Compatibility (primary target: AMD Radeon RX 590 / Polaris `gfx803` on Linux x86_64).

---

## 1. Quy tắc Git & GitHub (Đẩy code ngay, chia nhỏ nhiều lần)

- **Repository GitHub:** `https://github.com/kiyogo/amdrive`
- **Đẩy code ngay khi làm xong:** Mỗi lần hoàn thành một phần code/thay đổi, phải `git commit` và `git push` lên GitHub ngay lập tức.
- **Đẩy nhiều lần trong cùng một prompt:** Trong một prompt có thể commit và push lên GitHub nhiều lần theo từng phần việc nhỏ đã hoàn thiện — **không** dồn tất cả thay đổi thành một cục lớn rồi mới đẩy ở cuối.
- **Nguyên tắc mỗi lần push:**
  - Mỗi commit tập trung vào một đơn vị thay đổi rõ ràng, ghi rõ: chức năng, nguyên nhân thay đổi, bằng chứng kỹ thuật, test đã chạy, test chưa chạy và giới hạn còn tồn tại.
  - Không commit file rác, file tạm, binary độc quyền, firmware độc quyền hoặc secrets.
  - Kiểm tra `git status` và đảm bảo đồng bộ với `origin/main` trước khi push.

---

## 2. Nghiên cứu mã nguồn mở trước khi làm chức năng mới/chưa quen

- Đối với các chức năng chưa quen thuộc, **không tự viết từ con số 0 ngay lập tức**.
- Trước khi bắt tay vào triển khai, hãy **tìm kiếm các dự án mã nguồn mở trên GitHub** (và các nguồn tham chiếu bắt buộc trong `reference/manifest.toml`) để:
  - So sánh ý tưởng, kiến trúc, cách tổ chức code và hướng tiếp cận.
  - Rút ra ưu/nhược điểm, các edge case quan trọng, ABI thực tế và giải pháp tối ưu phù hợp với `amdrive`.
- Chỉ bắt đầu thiết kế và code sau khi đã tham khảo và ghi nhận bằng chứng rõ ràng.

---

## 3. Phương pháp phát triển (nvdriver Evidence-First Loop)

Mỗi subsystem phải đi qua chu trình:

`RESEARCH -> EVIDENCE -> SPECIFICATION -> RUST IMPLEMENTATION -> ORACLE TEST -> GOLDEN CAPTURE -> DIFFERENTIAL TEST -> REGRESSION TEST -> HARDWARE VALIDATION`

1. **Research first:** Đọc mã nguồn Linux AMDGPU (`torvalds/linux/drivers/gpu/drm/amd`), Mesa, libdrm, LLVM AMDGPU, ZLUDA, và dùng REA (`rea` CLI/MCP) + binutils/Ghidra khi cần phân tích binary hợp pháp.
2. **Evidence before code:** Không đoán giá trị thanh ghi, bitfield, kích thước struct, mã lỗi hay quy ước ABI. Mọi hằng số phần cứng phải trích dẫn nguồn và commit SHA.
3. **Minimal, real crates:** Không tạo hàng loạt crate rỗng để phô trương cấu trúc. Chỉ thêm crate khi có mã nguồn thực, unit tests và mục đích rõ ràng.
4. **Rust primary language:** Toàn bộ logic driver, HAL, quản lý bộ nhớ, PTX compiler, CUDA Driver/Runtime API phải viết bằng Rust. Các ngoại lệ (Kbuild/C shim tối thiểu, FFI tới `libLLVM`, test harness) chỉ dùng khi thực sự cần thiết.
5. **No fake success:** Không hardcode kết quả, không giả mạo GPU NVIDIA, không CPU fallback âm thầm cho phép tính GPU, không trả `CUDA_SUCCESS` cho API chưa thực thi, không sửa golden reference để che lỗi.

---

## 4. Coding Standards (Rust)

- Tách biệt rõ `no_std` kernel-safe core (`amdrive-core`, `amdrive-polaris`, `amdrive-memory`, `amdrive-command`) khỏi userspace runtime/compiler (`amdrive-ptx`, `amdrive-llvm`, `amdrive-cuda`, `amdrive-validation`, `amdrive-cli`).
- Phân biệt rõ các kiểu địa chỉ bằng Rust newtype — cấm ép kiểu tùy tiện:
  - `HostAddr`, `GpuVa`, `PhysAddr`, `BufferHandle`, `CuDevicePtr`.
- Hạn chế tối đa `unsafe`; mọi `unsafe` block bắt buộc có comment `// SAFETY:` nêu rõ invariant và điều kiện an toàn.
- Mọi công việc phải vượt qua offline gate trước khi đẩy:
  - `cargo fmt --all --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo test --workspace`

---

## 5. Testing Gates & Honest Reporting

Chỉ sử dụng các trạng thái chuẩn:
`NOT_STARTED`, `RESEARCHING`, `SPECIFIED`, `IMPLEMENTED`, `BUILD_PASS`, `UNIT_PASS`, `ORACLE_PASS`, `DIFFERENTIAL_PASS`, `HARDWARE_PASS`, `BLOCKED`, `FAILED`.

- **STRICT MODE:** So sánh byte-by-byte + SHA-256 cho phép tính số nguyên, memory copy, API status và phép toán xác định. Sai 1 byte = `FAIL`.
- **NUMERICAL MODE:** Kiểm tra sai số tuyệt đối, tương đối, ULP, NaN, Inf, signed zero, denormal. Không bao giờ gộp `NUMERICAL PASS` thành `STRICT PASS`.
- Không bao giờ đánh đồng `UNIT_PASS` / offline test / QEMU test với `HARDWARE_PASS`.

---

## 6. Quy tắc an toàn phần cứng & hệ thống (Hardware Safety)

- **Tuyệt đối không** gỡ hoặc thay thế driver `amdgpu` đang điều khiển màn hình chính của host (`0000:03:00.0`).
- **Tuyệt đối không** tự ý chạy `reboot`, `shutdown`, `poweroff`, hoặc reset PCI bus (`.../reset`).
- **Tuyệt đối không** vô hiệu hóa bảo vệ nhiệt độ, thay đổi điện áp, xung nhịp, fan curve, hay phân phối firmware độc quyền.
- Chỉ thực hiện native kernel driver hardware bind (`amdrive.ko`) trong môi trường cách ly được người vận hành cho phép (GPU phụ hoặc VFIO VM có phương án khôi phục).

---

## 7. Definition of Done (DoD)

Một tính năng chỉ được xem là hoàn thành trong phạm vi công bố khi có đủ:
1. Tài liệu kỹ thuật + nguồn tham chiếu có commit SHA.
2. Triển khai bằng Rust (hoặc ngoại lệ có lý do).
3. Build sạch (`fmt`, `clippy -D warnings`, `test`).
4. Unit tests + differential tests (đạt `STRICT` hoặc `NUMERICAL` theo đặc tả).
5. Không hồi quy, quản lý tài nguyên & xử lý lỗi đầy đủ.
6. Báo cáo kiểm thử thực tế, ghi rõ giới hạn còn tồn tại, và cập nhật `STATUS.md` + `HANDOFF.md`.
7. Kiểm thử GPU thật (`HARDWARE_PASS`) nếu chức năng phụ thuộc phần cứng; nếu bị chặn thì ghi rõ `BLOCKED`.

---

## 8. Nguồn tham chiếu bắt buộc

Chi tiết commit SHA và giấy phép được quản lý trong `reference/manifest.toml`:
- `QuixiAI/nvdriver` — phương pháp phát triển & validation gates.
- `morluto/rea` — reverse engineering tooling.
- `torvalds/linux/drivers/gpu/drm/amd` — tài liệu nguồn mở phần cứng AMD Polaris / `gfx803`.
- `vosen/ZLUDA` — tham chiếu kiến trúc tương thích CUDA & PTX compiler.
- `ROCm/rocm-systems`, `llvm/llvm-project`, `mesa/mesa`, `mesa/drm`, `Rust-for-Linux/linux`.
