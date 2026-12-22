# Kiểm tra Synthetic_10k.csv

## Phạm vi và kết luận

Đã kiểm tra tự động toàn bộ **10.000 dòng** và đọc sàng lọc **149 review** lấy mẫu phân tầng theo 30 cặp khía cạnh–cảm xúc, cùng một số ví dụ chỉ định. Bộ này đạt các kiểm tra cấu trúc và có thể dùng để chuẩn bị thí nghiệm bổ sung cho baseline. **Chưa thể khẳng định toàn bộ nhãn đúng ngữ nghĩa hoặc sẽ cải thiện mô hình.** Cần thống nhất quy tắc nhãn trung tính/cảm xúc hỗn hợp và xem lại các dòng được đánh dấu trước khi train.

File nguồn: `data/datasets/supplemental/Synthetic_10k.csv`.
SHA-256: `f50a0f98f7511243ceda44ad7466a0c1a88a9c1f5ff435352b9876214b891779`.
File dữ liệu được giữ nguyên byte; chưa ghép dữ liệu hoặc huấn luyện.

## Kết quả tự động

- 10.000 review, 30.000 cặp nhãn; đủ 10 khía cạnh và 3 cảm xúc.
- Mỗi cặp khía cạnh–cảm xúc có đúng **1.000** nhãn; mỗi cảm xúc có 10.000 nhãn tổng cộng.
- Số khía cạnh/review: 1 → 1.300; 2 → 2.200; 3 → 3.000; 4 → 2.200; 5 → 1.300.
- 2.478 review có đồng thời cả ba cảm xúc ở các khía cạnh khác nhau.
- Không có comment/label trống, nhãn sai định dạng, nhãn khía cạnh mâu thuẫn trong cùng dòng, nhãn lặp trong một dòng hoặc ID trùng.
- `n_star` và `date_time` đều trống; trainer baseline chỉ cần `comment` và `label` nên các trường này không chặn train.
- Không có ký tự thay thế Unicode hoặc ký tự điều khiển bất thường. Có 198 dòng không chứa dấu tiếng Việt; đây chỉ là thống kê, không phải lỗi tự động.
- Không dòng nào vượt 128 token theo tokenizer BKAI đang dùng, ở cả pipeline neural/Joint và Attention; tối đa 111 token. Trung vị lần lượt 30 và 33 token.

## Trùng lặp

Đã đối chiếu với Train gốc 7.786, Train đang dùng 6.813, Dev đang dùng 973, Test gốc 2.224 và Dev chính thức tham chiếu 1.112 dòng. Không có câu trùng sau chuẩn hóa NFC/case/khoảng trắng, bỏ dấu/dấu câu hoặc sau từng pipeline SVM, neural/Joint, Attention. Kết quả này không chứng minh không có paraphrase hoặc không có rò rỉ từ quá trình sinh dữ liệu: chưa biết prompt/mô hình/nguồn tạo bộ synthetic.

Nội bộ synthetic không có câu trùng theo NFC/case/khoảng trắng hoặc các pipeline baseline. Có một cặp trùng khi bỏ dấu/dấu câu: **index 566 và 8556**, cùng nhãn STORAGE#Positive. Nếu chia tập synthetic, giữ hai câu cùng nhóm hoặc loại một bản trong bản dẫn xuất.

Đã tìm ứng viên gần trùng bằng TF-IDF ký tự 3–5 gram sau bỏ dấu/dấu câu, lấy hàng xóm gần nhất nội bộ và ở tập tham chiếu cho mỗi review. Có **35 review** có hàng xóm nội bộ cosine ≥0,85, xuất **17 cặp ứng viên** sau lọc trùng chiều. Không có review nào đạt 0,85 với tập tham chiếu; cao nhất khoảng 0,812. Đây là tìm ứng viên, không phải phân loại chắc chắn trùng/không trùng. Ví dụ “Màn đẹp” và “Máy đẹp” có độ giống cao nhưng khác khía cạnh hợp lệ: không tự động xóa ứng viên.

## Nội dung cần rà soát

Các dòng trong `manual_flags.csv` là trường hợp cần kiểm tra, **không phải 13 lỗi đã được xác nhận**:

- **index 4** (dòng CSV 6): camera ngoài sáng đẹp, trong tối xấu → CAMERA#Neutral. Cần quy tắc riêng cho một khía cạnh vừa khen vừa chê; không mặc nhiên coi giống thông số khách quan.
- **index 3470** (dòng CSV 3472): có DESIGN#Negative trong câu nói lưng nóng ran. Cần kiểm tra cách phân loại nhiệt độ máy/hiệu năng/thiết kế.
- **index 5760** (dòng CSV 5762): “Trong hộp chỉ có sạc như thường lệ thấy chán” → SER&ACC#Neutral. Có tín hiệu tiêu cực cần đọc lại phạm vi nhận xét.
- **index 7526** (dòng CSV 7528): có GENERAL#Neutral trong khi chủ yếu là câu hỏi dẫn nhập và các nhận xét cụ thể. Cần kiểm tra tiêu chí gán GENERAL.
- Nhiều câu “chưa dám kết luận”, “chưa đánh giá” được gán GENERAL#Neutral. Cần thống nhất giữa chưa có đánh giá và đánh giá trung tính theo hướng dẫn của nhóm.

Đã đọc 149 dòng mẫu bằng trợ lý, chưa có người gán nhãn độc lập đối chiếu và chưa đối chiếu hướng dẫn nhãn gốc. Không dùng kết quả này để suy ra tỷ lệ nhãn đúng của toàn bộ 10.000 dòng. Trạng thái `screened_no_obvious_issue` chỉ nghĩa là không thấy vấn đề rõ trong lượt đọc này.

## Khuyến nghị cho baseline của nhóm

1. Giữ file synthetic gốc; sửa nhãn/loại trùng ở một bản dẫn xuất có ghi lại thay đổi.
2. Xem lại `manual_flags.csv`, thống nhất neutral/mixed và quy tắc phân biệt các khía cạnh trước khi train.
3. Dùng chung tập Dev/Test thật độc lập để so sánh baseline train dữ liệu cũ và baseline train dữ liệu cũ + synthetic. Nếu dùng Dev synthetic, báo riêng với Dev thật và nhóm các câu gần trùng cùng tập.
4. Bộ synthetic lớn hơn Train thật đang dùng (10.000 so với 6.813) và cân bằng nhãn nhân tạo; thử tỷ lệ thêm synthetic khác nhau trên Dev thật, không mặc định ghép toàn bộ sẽ tốt nhất.
5. Chưa xác minh nguồn/prompt sinh dữ liệu, chưa đánh giá đủ độ đa dạng ngữ nghĩa hay độ bao phủ mọi cách diễn đạt phủ định/mỉa mai, chưa train hoặc đo mức cải thiện mô hình.

## File kết quả

- `audit.json`: thống kê đầy đủ, phương pháp và giới hạn.
- `duplicate_rows.csv`: cặp trùng sau bỏ dấu/dấu câu.
- `near_duplicate_summary.json`, `near_duplicate_candidates.csv`: tóm tắt và ứng viên gần trùng.
- `manual_review_sample.csv`: 149 dòng mẫu đã đọc sàng lọc, ghi chú và trạng thái.
- `manual_flags.csv`: 13 dòng cần người xem lại hoặc thống nhất quy tắc nhãn.
