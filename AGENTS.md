# AGENTS.md

Hướng dẫn bắt buộc dành cho mọi AI agent khi làm việc với dự án **amdrive**.

## 1. Quy tắc Git & GitHub (Đẩy code ngay, chia nhỏ nhiều lần)

- **Repository GitHub:** `https://github.com/kiyogo/amdrive`
- **Đẩy code ngay khi làm xong:** Mỗi lần hoàn thành một phần code/thay đổi, phải `git commit` và `git push` lên GitHub ngay lập tức.
- **Đẩy nhiều lần trong cùng một prompt:** Trong một prompt có thể commit và push lên GitHub nhiều lần theo từng phần việc nhỏ đã hoàn thiện — **không** dồn tất cả thay đổi thành một cục lớn rồi mới đẩy ở cuối.
- **Nguyên tắc mỗi lần push:**
  - Mỗi commit tập trung vào một đơn vị thay đổi rõ ràng, có commit message ngắn gọn, mô tả đúng nội dung vừa làm.
  - Không commit file rác, file tạm hoặc secrets.
  - Kiểm tra nhanh trạng thái (`git status`) và đảm bảo đồng bộ với remote (`origin`) trước khi push.

## 2. Nghiên cứu mã nguồn mở trước khi làm chức năng mới/chưa quen

- Đối với các chức năng chưa quen thuộc, **không tự viết từ con số 0 ngay lập tức**.
- Trước khi bắt tay vào triển khai, hãy **tìm kiếm các dự án mã nguồn mở trên GitHub** có cùng bài toán hoặc chức năng tương tự để:
  - So sánh ý tưởng, kiến trúc, cách tổ chức code và hướng tiếp cận.
  - Rút ra ưu/nhược điểm, các edge case quan trọng và giải pháp tối ưu phù hợp với `amdrive`.
- Chỉ bắt đầu thiết kế và code sau khi đã tham khảo và so sánh đủ rõ ràng.
