# Mã nguồn LaTeX của báo cáo cuối kỳ

Thư mục này là mã nguồn của `FinalReport_Group2.pdf`, báo cáo cuối kỳ môn Deep Learning của nhóm 2. Báo cáo gồm cả 3 task, viết bằng tiếng Anh, theo outline của cô và trình bày theo format bài của Group 6.

## Định dạng

- **Font và trang:** Computer Modern (Latin Modern) 12pt, lề 1 inch, giãn dòng 1.15, đoạn văn thụt đầu dòng, tiêu đề chữ đen, giống bài Group 6. Tiêu đề section và subsection đều 12pt đậm, bằng cỡ nhãn "Title:".
- **Tiêu đề:** chỉ dùng section, subsection và subsubsection. Subsubsection chỉ có trong các mục Experimental Results (vd. 1.4.1, 3.4.4). Ngoài ra không có tiêu đề in đậm đầu đoạn hay gạch đầu dòng; mọi nội dung viết thành đoạn văn liền mạch, có câu chuyển ý. Riêng các nhãn "Title:", "Research objectives:", "Input/Output of the problem:" được giữ vì outline của cô yêu cầu.
- **Trang bìa:** giữ thiết kế cũ, dùng Times New Roman.
- **Đánh số:**
  - Part 1 đánh số kiểu Group 6: I., II., … rồi 1), 2), …
  - Part 2 đánh số theo outline của cô: 1., 1.1., …
- **Hình và bảng:** caption ngắn, cỡ 10pt, đặt dưới cả hình lẫn bảng. Sơ đồ TikZ dùng bảng màu xanh/navy như sơ đồ của Group 6.
- **Nội dung:** văn bản không nhắc tên file, file code hay đường dẫn; chỉ giữ các link tải dữ liệu mà outline yêu cầu (Open-Meteo, MNIST, QMNIST).
- **Caption:** nhãn "Figure x", "Table x" in đậm. Caption không có mũi tên ↑/↓, không ghi vị trí kiểu "(left)", "(right)", không ghi tên task (Task 1, 2, 3) và không dùng cụm "data set"; mỗi mục trong List of Figures và List of Tables nằm trên một dòng; mũi tên chỉ đặt ở tiêu đề cột của bảng, còn vị trí các phần của hình được giải thích trong đoạn văn.
- **Cách viết:** không nhắc tới chương của bài giảng ("Chapter …") hay mã thí nghiệm (E1, E2, …); khi cần thì dẫn tới mục của báo cáo (vd. "Part 1, Section V"). Chữ nghiêng chỉ dùng cho tên đề tài sau nhãn "Title:" ở ba mục Problem Description, và cho tên tạp chí, hội nghị trong References theo kiểu IEEE.
- **Tài liệu tham khảo:** kiểu IEEE, 31 mục, đánh số theo thứ tự trích dẫn lần đầu (không liệt kê slide bài giảng).
- **Trang đầu:** sau trang bìa là mục lục, List of Figures và List of Tables, mỗi phần một trang, chữ 12pt như mục lục.
- **Số trang:** phần nội dung từ Part 1 đến hết Part 3 (Conclusion) là 30 trang, đánh số 1–30; References ở trang 31–32. Cả file PDF có 36 trang (thêm bìa, mục lục, List of Figures, List of Tables). Bài có 14 hình và 19 bảng.
- **Hình và bảng trong mạch văn:** mỗi hình/bảng có câu dẫn trước nó và ít nhất một đoạn diễn giải sau nó; không có hai hình/bảng nào đứng liền nhau. Hình/bảng đặt bằng `[!htb]`: nằm ngay tại chỗ nếu đủ chỗ, nếu không thì lên đầu trang sau. Riêng Table 13 và Table 18 dùng `[!b]` (cuối trang, ngay sau câu dẫn) để không lọt sang mục sau.

## Cách biên dịch

Báo cáo cần **XeLaTeX**, vì dùng `fontspec` và `unicode-math`.

- **Trên Mac có tectonic:** trong thư mục này, chạy `tectonic -X compile report.tex`.
- **Trên Overleaf:**
  1. Tải cả thư mục lên.
  2. Chọn *Menu → Compiler → XeLaTeX*.
  3. Biên dịch `report.tex`.

  Phần thân dùng Latin Modern, font có sẵn trong mọi bản TeX. Riêng trang bìa và chữ trong sơ đồ TikZ dùng Times New Roman; nếu máy không có Times New Roman thì tự chuyển sang TeX Gyre Termes, một font gần giống Times.

## Các file

| File | Nội dung |
|---|---|
| `report.tex` | trang bìa, mục lục, danh mục hình và bảng; gọi tất cả các phần |
| `preamble.tex` | khổ giấy, font, kiểu tiêu đề, caption, bảng |
| `part1_theory.tex` | Part 1, theo Chapter 7–8 của cô: RNN, GRU, LSTM, Encoder–Decoder, Attention, CNN encoder, huấn luyện và các chỉ số |
| `part2_task1.tex`, `part2_task2.tex`, `part2_task3.tex` | Part 2: ba task, theo đúng các mục trong outline của cô |
| `part3_conclusion.tex`, `references.tex` | Part 3 (kết luận) và tài liệu tham khảo |
| `fig/` | hình kết quả (PNG), vẽ lại từ kết quả đã lưu của các notebook, nhãn tiếng Anh. Bản 30 trang không dùng hết; các hình còn lại được giữ để có thể đưa lại vào báo cáo khi cần |
| `tikz/` | các sơ đồ vẽ bằng TikZ: mỗi file `*.tex` biên dịch riêng ra `*.pdf` mà báo cáo dùng; bảng màu nằm trong `head.tex`. Sơ đồ mô hình chính của ba task là `task1_model_en`, `task2_model_en` và `task3_model_en`; sơ đồ Task 3 dùng ảnh mẫu `sample_20369.png` |
| `logo/` | logo NEU trên trang bìa |

## Quy ước trong bảng

Mỗi cột chỉ số có mũi tên ở tiêu đề: ↑ là càng cao càng tốt (R², NSE, độ chính xác), ↓ là càng thấp càng tốt (MAE, RMSE, CER). Chữ đậm đánh dấu giá trị tốt nhất.
