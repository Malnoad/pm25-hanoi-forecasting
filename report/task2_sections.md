# Báo cáo – Phần 2, mục 2: Task 2 (bản nháp)

> Theo khung `Final Major Assignment Report 2026.docx`, Part 2 → 2. Task 2 (2.1 mô tả bài toán, 2.2 kiến trúc,
> 2.3 kết quả). Mọi con số lấy từ file trong repo (xem "Nguồn số liệu" ở cuối); bảng sinh tự động từ
> `results/task2_e4.csv` và `results/task2_f.csv`. Số viết kiểu Việt Nam: dấu chấm ngăn hàng nghìn, dấu phẩy
> thập phân. ↑ càng cao càng tốt, ↓ càng thấp càng tốt. "± " là độ lệch chuẩn qua 3 seed (0, 1, 2).

---

## 2. Task 2 – Dự báo nhiều thời điểm liên tiếp

### 2.1. Mô tả bài toán

**Tên đề tài:** Dự báo nồng độ PM2.5 tại Hà Nội trong 5 giờ tới bằng mạng Encoder–Decoder (sequence-to-sequence)
có cơ chế Attention.

**Mục tiêu nghiên cứu:**
1. Xây mạng Encoder–Decoder dự báo PM2.5 tại 5 giờ liên tiếp t+1, …, t+5 từ 24 giờ quá khứ.
2. Đo xem mạng có hơn ba mô hình mốc (giữ nguyên, cùng giờ hôm trước, hồi quy tuyến tính) và hơn cách
   "ra một vector 5 số" không, nhất là ở các bước xa.
3. Đo đóng góp của Attention, của bộ đặc trưng đầu vào, và của cách cho mạng "học phần thay đổi".
4. Tìm hiểu cách tính R², NSE, MAE, RMSE cho dự báo nhiều bước (theo từng bước và gộp).

**Đầu vào:** ở mỗi giờ t (mốc dự báo), ma trận 24 × 45: 24 giờ t−23 … t, mỗi giờ 45 đặc trưng (bộ được chọn ở
mục 2.3.1): PM2.5 (đã log), PM10, O3, độ sâu quang học sol khí, 35 biến khí tượng và đất của ERA5 (nhiệt độ,
độ ẩm, điểm sương, áp suất, mưa, mây theo tầng, các thành phần bức xạ, UV, gió u/v, tốc độ gió 10 m và 100 m,
gió giật, nhiệt độ và độ ẩm đất…) và 6 đặc trưng thời gian (sin, cos của giờ trong ngày, thứ trong tuần, ngày
trong năm). CO, NO2, SO2 và bụi khoáng bị loại khỏi mọi bộ vì một phần giá trị theo giờ của chúng được nội suy
từ số liệu tương lai (mục 2.3.6). Decoder nhận thêm 6 đặc trưng thời gian của từng giờ cần dự báo (biết trước,
không có thời tiết tương lai).

**Đầu ra:** 5 số, nồng độ PM2.5 (µg/m³) lúc t+1, t+2, t+3, t+4, t+5 giờ. Ví dụ hiện tại 10:00 → dự báo cho
11:00, 12:00, 13:00, 14:00, 15:00.

**Dữ liệu:** cùng nguồn và cùng cách chia với Task 1 (bước 1 giờ, xem mục 1.1): Open-Meteo, CAMS Global (ô nhiễm)
và ERA5 (khí tượng), 04/08/2022 – 31/10/2026, 37.200 giờ, không thiếu giờ nào. Task 2 tải lại ngày 29/11/2026
**mọi** biến theo giờ mà hai API trả về cho Hà Nội (50 cột) để chọn đặc trưng sau; các cột cũ giữ nguyên
từng giá trị. Chia theo ngày Hà Nội của mốc dự báo; mọi giờ cần dự báo phải nằm cùng tập với mốc:

| Tập | Thời gian (giờ Hà Nội) | Số mẫu (cửa sổ) | Dùng để |
|---|---|---|---|
| Train | 08/2022 – 12/2024 | 21.109 | Học trọng số, tính hệ số chuẩn hoá |
| Validation | 01/2025 – 06/2025 | 4.339 | Dừng sớm, chọn bộ đầu vào và mô hình |
| Test | 07/2025 – 12/2025 | 4.411 | Đánh giá chính (chỉ báo cáo) |
| Kiểm tra thêm | 01/2026 – 10/2026 | 7.291 | Đánh giá thêm trên một mùa đông chưa dùng |

**Các bước giải quyết:**
1. Tải dữ liệu, kiểm tra (không thiếu giờ, giá trị hợp lệ), tạo đặc trưng thời gian, log(1 + x) cho PM2.5.
2. Chuẩn hoá bằng trung bình, độ lệch chuẩn của tập train; cắt cửa sổ trượt 24 giờ → 5 giờ.
3. Tính ba mô hình mốc.
4. Chọn bộ đầu vào (14 / 18 / 45 đặc trưng, đều đã bỏ các khí nội suy) bằng Seq2Seq GRU + Attention, theo NSE
   validation.
5. So sánh các kiến trúc (E4) trên bộ đã chọn, 3 seed; chọn mô hình chính theo validation.
6. Đánh giá trên test và 01–10/2026: theo từng bước và gộp 5 bước; phân tích sai số, attention, độ tin cậy.

### 2.2. Kiến trúc và thiết kế mô hình

**Mô hình chính: Seq2Seq GRU + Attention cộng (Bahdanau)** – `models_task2.py`, 56.001 tham số (với 45 đầu vào).

| Khối | Cấu tạo | Số tham số |
|---|---|---|
| Encoder | GRU 64 unit đọc 24 giờ × 45 đặc trưng → trạng thái h₁ … h₂₄ và trạng thái cuối h₂₄ | 21.312 |
| Attention | ở mỗi bước k của decoder: e_ki = vᵀ tanh(W hᵢ + U s_{k−1}), α_k = softmax(e_k), ngữ cảnh c_k = Σᵢ α_ki hᵢ | W, U: 4.096 mỗi ma trận; v: 64 |
| Decoder | GRUCell 64 unit, 5 bước, trạng thái đầu = h₂₄. Đầu vào bước k: [PM2.5 của bước trước; 6 đặc trưng thời gian của giờ t+k; c_k] (71 số) | 26.304 |
| Đầu ra | Dropout 0,2 → Dense(1) trên [s_k; c_k] → PM2.5 (log, chuẩn hoá) của giờ t+k | 129 |

**Teacher forcing:** khi huấn luyện, "PM2.5 của bước trước" là giá trị thật (bước 1 dùng PM2.5 lúc t); khi
validation, test và dự báo thật, decoder dùng chính dự báo của nó ở bước trước. Keras tính loss validation ở
chế độ không huấn luyện, nên dừng sớm theo đúng sai số khi tự chạy.

**Các mô hình so sánh (E4):**

| Mô hình | Mô tả | Số tham số |
|---|---|---|
| Giữ nguyên | PM2.5(t+k) = PM2.5(t) cho cả 5 bước | 0 |
| Cùng giờ hôm trước | PM2.5(t+k) = PM2.5(t+k−24) | 0 |
| Hồi quy tuyến tính | 5 mô hình bình phương tối thiểu, mỗi bước một, trên cửa sổ duỗi phẳng 24 × 45 = 1.080 số | 5 × 1.081 = 5.405 |
| GRU + Attention ra vector | mô hình Task 1 (GRU 64 + attention) với lớp ra Dense(5): không có decoder | 30.213 |
| Seq2Seq GRU | như mô hình chính nhưng không có attention: ngữ cảnh cố định là trạng thái cuối của encoder | 35.393 |
| Seq2Seq GRU + Att, học thay đổi so với t | cộng PM2.5(t) vào đầu ra của mọi bước | 56.001 |
| Seq2Seq GRU + Att, học thay đổi từng bước | cộng giá trị đầu vào của bước (bước trước) vào đầu ra | 56.001 |

**Siêu tham số và cách huấn luyện** (dùng chung, `train.py`):

| Hạng mục | Giá trị |
|---|---|
| Cửa sổ, số unit, số lớp | 24 giờ, 64 unit, 1 lớp (lấy từ thí nghiệm E2 theo giờ của Task 1, chọn trên validation) |
| Hàm mất mát | MSE trên log(1 + PM2.5) đã chuẩn hoá, trung bình trên 5 bước |
| Tối ưu | Adam, tốc độ học 0,001, batch 64, tối đa 100 epoch |
| Chống học vẹt | Dropout 0,2; dừng sớm khi loss validation không giảm 10 epoch, lấy lại trọng số tốt nhất |
| Số epoch thực tế (mô hình chính) | 21, 23, 22 (seed 0, 1, 2) |
| Đổi về µg/m³ | S · exp(z) − 1, với z là log(1 + PM2.5) dự báo (đã bỏ chuẩn hoá) và S là hệ số smearing của Duan, mỗi bước một hệ số, tính trên train (1,003 → 1,036 từ t+1 đến t+5, seed 0) |
| Seed | 0, 1, 2; báo cáo trung bình ± độ lệch chuẩn |
| Môi trường | Python 3.14.7, TensorFlow 2.22.0-rc0, Keras 3.16.0.dev2026092504, CPU |

**Bốn chỉ số cho dự báo nhiều bước.** Mỗi cửa sổ cho 5 dự báo, nên mỗi chỉ số được tính theo hai cách:
- **theo từng bước:** tính trên mọi cửa sổ ở một bước k, cho thấy độ chính xác giảm thế nào khi dự báo xa hơn;
- **gộp:** tính một lần trên cả N × 5 cặp (thực tế, dự báo). MAE gộp bằng trung bình MAE các bước; RMSE gộp
  bằng căn của trung bình MSE các bước. NSE và R² gộp **không** bằng trung bình các bước, vì mẫu số (độ biến
  thiên quanh trung bình) tính trên cả 5 bước cùng lúc.

R² là bình phương hệ số tương quan Pearson (slide chương 2.1), NSE = 1 − Σ(o − p)² / Σ(o − ō)² (đây là `r2_score`
của sklearn). R² chỉ đo dự báo có lên xuống cùng nhịp với thực tế không; NSE phạt cả dự báo lệch đều.

#### 2.2.1. Cơ sở cho từng lựa chọn

Mỗi lựa chọn dưới đây trả lời hai câu hỏi: cách làm thông thường là gì (kèm nguồn, đánh số theo mục "Tài liệu
tham khảo" ở cuối), và vì sao nó hợp với bài này. Chỗ nào không có tiền lệ, hoặc chúng tôi làm khác thông lệ, đều
được ghi rõ.

**A. Dữ liệu và tiền xử lý**

- **Chia tập theo thời gian (train → validation → test → 2026), không xáo trộn.**
  - *Thông lệ:* chỉ đánh giá được dự báo trên dữ liệu không dùng khi khớp mô hình, và tập test nên dài ít nhất
    bằng tầm dự báo xa nhất [1, §5.8]. Cách chặt hơn là đánh giá trên nhiều mốc trượt dần (rolling origin)
    [1, §5.10]. Với chuỗi thời gian, cách chia tập ảnh hưởng tới độ tin cậy của đánh giá [2].
  - *Ở bài này:* test 6 tháng và 2026 10 tháng, dài hơn rất nhiều so với tầm 5 giờ. Tập 2026 cho thêm một mùa
    đông chưa dùng tới. Mọi giờ cần dự báo nằm cùng tập với mốc, nên không có cửa sổ nào vắt qua ranh giới.
  - *Khác thông lệ:* chỉ dùng một lần chia, không dùng rolling origin, vì mỗi cấu hình phải huấn luyện 3 seed trên
    CPU. Đây là một giới hạn.
- **Bỏ CO, NO2, SO2 và bụi khoáng.**
  - *Thông lệ:* rò rỉ là việc đưa vào mô hình thông tin về đích mà lúc dự báo thật không thể có. Nó được xếp
    vào mười lỗi hàng đầu của khai phá dữ liệu, và [3] lưu ý các trường hợp phức tạp khi giả định độc lập, cùng
    phân phối (i.i.d.) không còn đúng, như với chuỗi thời gian.
  - *Ở bài này:* các giá trị giữa hai mốc 3 giờ được tính từ số liệu sau mốc dự báo (mục 2.3.6), nên đây đúng là
    rò rỉ theo định nghĩa của [3]. Các biến này bị loại khỏi mọi bộ, thay vì chỉ bỏ những giờ bị nội suy, vì
    một cửa sổ 24 giờ nào cũng chứa vài giờ như vậy.
- **Log(1 + x) cho PM2.5.**
  - *Thông lệ:* nồng độ chất ô nhiễm thường có phân phối gần log-chuẩn [4].
  - *Ở bài này:* trên train, độ lệch (skewness) của PM2.5 là 1,49; sau log(1 + x) còn −0,37. Trung bình (41,4
    µg/m³) lớn hơn trung vị (35,5 µg/m³). Trên thang log, loss MSE không bị vài đỉnh chi phối. Số "+1" giữ cho
    phép biến đổi xác định khi giá trị gần 0 (nhỏ nhất trên train là 0,3).
- **Hệ số smearing của Duan khi đổi về µg/m³.**
  - *Thông lệ:* nếu chỉ lấy hàm mũ của dự báo trên thang log, kết quả thường là trung vị chứ không phải trung bình
    của phân phối dự báo, nên cần hiệu chỉnh độ lệch [1, §5.6]. Smearing [5] là cách hiệu chỉnh phi tham số:
    nó không cần giả định sai số trên thang log có phân phối chuẩn.
  - *Ở bài này:* RMSE và NSE đo theo trung bình, nên dự báo cũng phải là trung bình. Mỗi bước có một hệ số
    riêng (1,003 → 1,036), vì sai số trên thang log tăng theo tầm dự báo. Hệ số chỉ tính trên train.
- **Chuẩn hoá z-score bằng trung bình và độ lệch chuẩn của train.**
  - *Thông lệ:* mọi đại lượng học từ dữ liệu, kể cả hệ số chuẩn hoá, chỉ được lấy từ phần huấn luyện; nếu không
    là rò rỉ [3].
  - *Ở bài này:* đã kiểm tra trong mã (mục 2.3.5).
- **Đặc trưng thời gian dạng sin và cos, và chỉ chúng được đưa vào decoder.**
  - *Thông lệ:* mô hình dự báo nhiều bước phân biệt rõ đầu vào "biết trước cho tương lai" (như thứ trong tuần)
    với các chuỗi chỉ quan sát được trong quá khứ [6].
  - *Ở bài này:* lịch là thứ duy nhất thực sự biết trước. Thời tiết tương lai của ERA5 là số tái phân tích, lúc
    dự báo thật chưa có, nên không được đưa vào decoder. Sin và cos giữ cho 23 giờ đứng cạnh 0 giờ, và tháng 12
    cạnh tháng 1. Chúng tôi chưa tìm được nguồn gốc kinh điển cho cách mã hoá này, nên chỉ nêu lý do trên.
- **Chọn giữa ba bộ đầu vào định sẵn trên validation, không chọn từng biến.**
  - *Thông lệ:* chọn nhiều thứ trên cùng một tập validation có thể khớp luôn cả tiêu chí chọn, và đánh giá sau
    đó bị lạc quan; mức ảnh hưởng có thể ngang khác biệt giữa các thuật toán [7]. [8] cũng xét riêng ảnh hưởng
    của việc chọn đầu vào trong dự báo nhiều bước.
  - *Ở bài này:* ba bộ là hai bộ của Task 1 và "tất cả", được định trước khi xem kết quả. Chọn trong ba gói ít
    rủi ro hơn hàng chục lần chọn từng biến.
- **Cửa sổ 24 giờ, 64 unit, 1 lớp.**
  - *Căn cứ:* lấy từ thí nghiệm E2 theo giờ của Task 1 (LSTM + Att, validation, 3 seed). 24 h / 64 unit được
    NSE 0,906 ± 0,003, ngang 48 h / 128 unit (0,905 ± 0,006).
  - *Ở bài này:* 24 giờ phủ đúng một chu kỳ ngày, và giờ t−23 cùng giờ trong ngày với t+1. Cấu hình nhỏ hơn được
    giữ khi hai cấu hình ngang nhau.
- **CAMS và ERA5 thay cho số đo trạm.**
  - *Lý do:* chuỗi theo giờ liền mạch 2022–2026, không thiếu giờ nào. ERA5 là tái phân tích khí tượng toàn cầu
    của ECMWF [9].
  - *Giới hạn:* kết quả là mức khớp với chuỗi mô hình CAMS, không phải với trạm đo (mục 2.3.6).

**B. Kiến trúc**

- **Encoder–decoder.**
  - *Thông lệ:* mô hình được đề xuất cho dịch máy: một mạng hồi quy nén chuỗi vào, một mạng khác sinh chuỗi ra
    [10, 11].
  - *Tiền lệ cho chất lượng không khí:*
    - seq2seq có attention dự báo nhiều giờ tới ở Bắc Kinh [12];
    - encoder–decoder LSTM dự báo PM2.5, đánh giá trên dữ liệu Hà Nội và Đài Loan [13];
    - mạng hồi quy có attention nhiều tầng dự báo trạm đo không khí nhiều giờ tới [14].
  - *Ở bài này:* đề bài yêu cầu kiến trúc này. Nó cũng hợp với đầu ra là một chuỗi 5 giờ, trong đó mỗi bước phụ
    thuộc vào bước trước.
- **So sánh các chiến lược dự báo nhiều bước.**
  - *Thông lệ:* có ba chiến lược chính:
    - đệ quy: một mô hình một bước, đưa dự báo quay lại làm đầu vào;
    - trực tiếp: mỗi bước một mô hình;
    - nhiều đầu ra (MIMO): một mô hình ra cả vector.

    Trên 111 chuỗi của cuộc thi NN5, nhóm chiến lược nhiều đầu ra tốt nhất [8, 15].
  - *Ở bài này:* hồi quy tuyến tính là chiến lược trực tiếp, "GRU + Attention ra vector" là MIMO. Seq2Seq đưa dự
    báo quay lại như đệ quy, nhưng được huấn luyện chung trên cả 5 bước. Bảng E4 vì vậy so được cả ba nhóm.
- **GRU thay cho LSTM.**
  - *Thông lệ:* GRU [11] có ít cổng và ít tham số hơn LSTM; trên các bài toán chuỗi đã thử, hai loại cho kết quả
    tương đương [16].
  - *Ở bài này:* trong E1 theo giờ của Task 1 (validation, 3 seed), GRU + Att được NSE 0,913 và LSTM + Att 0,906;
    không attention là 0,907 và 0,902. Task 2 giữ GRU để hai task cùng một họ mô hình.
- **Attention cộng (Bahdanau).**
  - *Thông lệ:* [17] đưa ra attention để bỏ "nút cổ chai" của vector cố định giữa encoder và decoder. Điểm số
    tính từ trạng thái encoder và trạng thái decoder bước trước, đúng công thức ở mục 2.2. Attention theo thời
    gian cũng đã được dùng cho dự báo chuỗi thời gian có biến ngoại sinh [18].
  - *Ở bài này:* đề bài yêu cầu attention. Chuỗi vào chỉ dài 24 bước, nên nút cổ chai nhỏ; vì vậy từ trước chúng
    tôi đã không kỳ vọng attention giúp nhiều. Kết quả ở mục 2.3.8 khớp với điều đó.
- **Đầu vào của decoder: PM2.5 bước trước, lịch của giờ cần dự báo, và ngữ cảnh c_k.**
  - *Thông lệ:* trong [17], mỗi bước decoder nhận đầu ra bước trước và ngữ cảnh.
  - *Ở bài này:* thêm lịch, là đầu vào biết trước theo nghĩa của [6].
- **Teacher forcing khi huấn luyện; dừng sớm theo loss khi tự chạy.**
  - *Thông lệ:* teacher forcing là cách huấn luyện thông thường cho mạng hồi quy sinh chuỗi: khi huấn luyện, đưa
    giá trị thật của bước trước vào; khi dự báo, thay bằng chính dự báo của mô hình [20]. Điểm yếu đã biết: sự
    khác nhau giữa hai chế độ làm sai số tích lại dọc chuỗi [19, 20]. [20] đề xuất scheduled sampling để giảm
    khoảng cách này. [12] cũng nêu sai số tích luỹ là một vấn đề của seq2seq cho chất lượng không khí.
  - *Ở bài này:* theo dõi loss validation ở chế độ tự chạy, nên dừng sớm theo đúng sai số khi dùng thật. Phép thử
    ở mục 2.3.8 (độ nhạy 1,1–1,4 lần) xác nhận sai số tích luỹ, nên E5 (scheduled sampling) là bước tiếp theo hợp
    lý.
- **Hai biến thể "học phần thay đổi".**
  - *Thông lệ:* học phần dư so với một mốc tham chiếu dễ tối ưu hơn học trực tiếp hàm đích [21]. Ở đây mốc tham
    chiếu là "giữ nguyên" hoặc bước trước.
  - *Ở bài này:* đây là giả thuyết cần thử, vì "giữ nguyên" đã đạt NSE 0,925 ở t+1 trên test. Kết quả âm tính
    được báo cáo nguyên vẹn (mục 2.3.8).

**C. Huấn luyện**

- **Loss MSE.**
  - *Thông lệ:* hàm điểm dùng để chấm và nhiệm vụ dự báo phải khớp nhau và được định trước; nếu không, so sánh
    có thể sai lệch nặng [22]. Sai số bình phương nhỏ nhất khi dự báo bằng trung bình của phân phối.
  - *Ở bài này:* RMSE và NSE đều dựa trên sai số bình phương. Vì loss tính trên thang log nên cần smearing (mục
    A). Hệ quả đã biết của dự báo tối ưu theo MSE là co về trung bình ở các bước xa (mục 2.3.7).
- **Adam, tốc độ học 0,001.**
  - *Thông lệ:* 0,001 là giá trị mặc định do chính tác giả Adam đề xuất [23].
  - *Ở bài này:* tốc độ học, batch 64 và tối đa 100 epoch lấy từ đề cương của nhóm (mục 3.4). Chúng tôi không có
    nguồn bên ngoài cho batch 64. Dừng sớm ở epoch 21–23, nên mức 100 epoch không giới hạn việc huấn luyện.
- **Dropout 0,2, chỉ đặt trước lớp ra.**
  - *Thông lệ:* dropout [24] chống học vẹt. Dropout thông thường đặt trên kết nối hồi quy làm hỏng RNN, nên phải
    dùng biến thể riêng [25].
  - *Ở bài này:* chỉ đặt dropout ở lớp ra, không đặt trong GRU, để tránh vấn đề đó mà không cần thêm biến thể.
- **Dừng sớm, patience 10, lấy lại trọng số tốt nhất.**
  - *Thông lệ:* [26] hướng dẫn chọn tiêu chí dừng theo validation một cách có hệ thống, cân giữa huấn luyện nhanh
    và tổng quát hoá tốt.
  - *Ở bài này:* patience 10 lấy từ đề cương của nhóm; mô hình chính dừng ở epoch 21–23.
- **3 seed, báo trung bình ± độ lệch chuẩn.**
  - *Thông lệ:* với mạng hồi quy, chỉ riêng seed đã có thể tạo khác biệt có ý nghĩa thống kê, nên cần báo phân
    phối điểm qua nhiều lần chạy [27].
  - *Ở bài này:* 3 seed là mức tối thiểu chạy được trên CPU. Vì vậy mọi khác biệt nhỏ hơn độ lệch giữa các seed
    đều được ghi là "chưa phân biệt được".

**D. Đánh giá**

- **Ba mô hình mốc.**
  - *Thông lệ:* "giữ nguyên" (naïve) và "cùng mùa kỳ trước" (seasonal naïve) là các mốc chuẩn [1, §5.2]. Trên 9 bộ dữ
    liệu dự báo dài hạn, các mô hình tuyến tính một lớp thắng mọi mô hình Transformer được so [28], nên một mô
    hình sâu phải được so với một mốc tuyến tính mạnh.
  - *Ở bài này:* mùa ở đây là chu kỳ 24 giờ. Hồi quy tuyến tính hoá ra là đối thủ khó nhất (NSE test 0,798), nên
    đó là phép so sánh chính ở mục 2.3.5.
- **Báo cả NSE và R².**
  - *Thông lệ:* NSE [29] là chỉ số hiệu quả chuẩn trong thuỷ văn. Các chỉ số dựa trên tương quan như R² không nhạy
    với sai lệch cộng hoặc nhân giữa dự báo và thực tế, nên có thể cho thấy mô hình tốt khi thực ra không tốt
    [30].
  - *Ở bài này:* mô hình ra vector có R² 0,814 nhưng NSE chỉ 0,756 trên test, đúng trường hợp [30] cảnh báo. Vì
    vậy mô hình được chọn theo NSE.
- **Theo từng bước và gộp 5 bước.**
  - *Thông lệ:* với dự báo nhiều bước, sai số được tính cho từng tầm dự báo [1, §5.10].
  - *Ở bài này:* NSE gộp là con số duy nhất dùng để chọn mô hình. Bảng theo bước cho thấy lợi thế nằm ở đâu (t+2,
    t+3).
- **Kỹ năng so với "giữ nguyên".**
  - *Thông lệ:* chỉ số kỹ năng dựa trên MSE so với một dự báo tham chiếu [31].
  - *Ở bài này:* nó tách được phần NSE giảm do chính tập test khó hơn (mục 2.3.8, điểm 6).
- **Bootstrap theo khối ngày cho khoảng tin cậy.**
  - *Thông lệ:* khi quan sát phụ thuộc nhau, bootstrap phải lấy lại theo khối các quan sát liền nhau [32]. Một
    cách khác hay dùng để so độ chính xác của hai dự báo là kiểm định Diebold–Mariano [33].
  - *Ở bài này:* các cửa sổ chồng nhau, nên một giờ có mặt trong tối đa 5 cửa sổ. Chúng tôi chọn bootstrap vì NSE
    gộp không phải trung bình của một loss cho từng mẫu, nên bootstrap áp dụng được trực tiếp. Khối 1, 7 và 14
    ngày cho cùng kết luận.
- **Quy tắc chọn đặt trước, không đổi sau khi xem test.**
  - *Thông lệ:* chọn lại sau khi xem test làm điểm test bị lạc quan [7], và test chỉ đáng tin vì nó không được dùng
    để quyết định gì [1, §5.8].
  - *Ở bài này:* vì vậy bộ 45 được giữ dù bộ 14 tốt hơn trên test. Bộ 14 chỉ được báo cáo như phân tích độ nhạy.
- **Thận trọng khi đọc trọng số attention.**
  - *Thông lệ:* trọng số attention thường không khớp với các thước đo mức quan trọng khác, và có thể có những phân
    bố attention rất khác nhau mà vẫn cho cùng dự báo [34]. [35] đề xuất các phép thử, trong đó có thay bằng trọng
    số đều và so với độ biến thiên giữa các seed.
  - *Ở bài này:* chúng tôi làm đúng hai phép thử đó (mục 2.3.8, điểm 2). Hình attention chỉ được dùng để mô tả,
    không để kết luận rằng mô hình "chú ý" vào đâu.

### 2.3. Kết quả thực nghiệm

#### 2.3.1. Chọn bộ đầu vào (validation)

Cả ba bộ đều bỏ CO, NO2, SO2 và bụi khoáng (lý do ở mục 2.3.6) và dùng đúng cùng các cửa sổ:
- **14** = bộ của Task 1 nhóm (15) bỏ NO2: PM2.5, PM10, nhiệt độ, độ ẩm, áp suất, tốc độ gió 10 m và 100 m,
  mưa, 6 đặc trưng thời gian;
- **18** = bộ của Task 1 bước 3 giờ (21) bỏ CO, NO2, SO2: PM2.5, O3, độ sâu quang học sol khí, 9 biến khí tượng
  (có gió u/v), 6 đặc trưng thời gian;
- **tất cả 45** = mọi biến không thiếu số liệu trong 2022–2026 (49) bỏ bốn biến trên. Để ngoài từ đầu: CO2 và
  methane (trống trước 26/10/2024), độ cao lớp biên và hơi nước cột (trống 01–06/2024, nằm trong train), tuyết
  (luôn bằng 0), mã thời tiết (mã phân loại), ngày/đêm (trùng giờ trong ngày).

| Bộ đầu vào | Mô hình | NSE val ↑ | NSE test ↑ | RMSE test ↓ | NSE 2026 ↑ |
|---|---|---|---|---|---|
| 14 | Hồi quy tuyến tính | 0,809 | 0,793 | 14,62 | 0,755 |
| 14 | Seq2Seq GRU + Att | 0,840 ± 0,002 | 0,815 ± 0,002 | 13,83 ± 0,09 | 0,798 ± 0,007 |
| 18 | Hồi quy tuyến tính | 0,806 | 0,777 | 15,19 | 0,757 |
| 18 | Seq2Seq GRU + Att | 0,835 ± 0,004 | 0,804 ± 0,002 | 14,24 ± 0,06 | 0,785 ± 0,008 |
| tất cả 45 | Hồi quy tuyến tính | 0,821 | 0,798 | 14,43 | 0,770 |
| tất cả 45 | Seq2Seq GRU + Att | 0,843 ± 0,008 | 0,805 ± 0,002 | 14,18 ± 0,08 | 0,788 ± 0,008 |

Theo quy tắc đặt trước (NSE validation gộp, trung bình 3 seed), bộ **45** được chọn, và hồi quy tuyến tính cũng
tốt nhất trên bộ này. Cần nói rõ: bộ 45 chỉ hơn bộ 14 có 0,003 trên validation, nhỏ hơn độ lệch giữa các seed
(0,008), trong khi trên test và 2026 bộ 14 lại tốt hơn (0,815 so với 0,805; 0,798 so với 0,788). Chúng tôi giữ
đúng quy tắc chọn trên validation, không đổi sau khi xem test; kết quả của bộ 14 được báo cáo như một phân tích
độ nhạy (mục 2.3.5).

#### 2.3.2. So sánh mô hình (E4, bộ 45 đặc trưng, 3 seed)

**Test 07–12/2025** (gộp 5 bước)

| Mô hình | R² ↑ | NSE ↑ | MAE ↓ | RMSE ↓ |
|---|---|---|---|---|
| Giữ nguyên (persistence) | 0,603 | 0,553 | 13,58 | 21,49 |
| Cùng giờ hôm trước | 0,286 | 0,069 | 21,16 | 30,99 |
| Hồi quy tuyến tính (5 mô hình, mỗi bước 1) | 0,804 | 0,798 | 9,20 | 14,43 |
| GRU + Attention ra vector 5 số | 0,814 ± 0,004 | 0,756 ± 0,004 | 10,24 ± 0,14 | 15,88 ± 0,14 |
| Seq2Seq GRU (không attention) | 0,804 ± 0,005 | 0,801 ± 0,006 | 9,07 ± 0,07 | 14,34 ± 0,21 |
| **Seq2Seq GRU + Attention (mô hình chính)** | 0,808 ± 0,002 | 0,805 ± 0,002 | 9,06 ± 0,07 | 14,18 ± 0,08 |
| Seq2Seq GRU + Att, học thay đổi so với giờ t | 0,719 ± 0,011 | 0,388 ± 0,060 | 15,77 ± 0,73 | 25,12 ± 1,22 |
| Seq2Seq GRU + Att, học thay đổi từng bước | 0,808 ± 0,006 | 0,802 ± 0,011 | 9,04 ± 0,21 | 14,31 ± 0,39 |

**Kiểm tra thêm 01–10/2026** (gộp 5 bước)

| Mô hình | R² ↑ | NSE ↑ | MAE ↓ | RMSE ↓ |
|---|---|---|---|---|
| Giữ nguyên (persistence) | 0,594 | 0,541 | 12,10 | 20,35 |
| Cùng giờ hôm trước | 0,368 | 0,214 | 18,28 | 26,62 |
| Hồi quy tuyến tính (5 mô hình, mỗi bước 1) | 0,772 | 0,770 | 8,89 | 14,42 |
| GRU + Attention ra vector 5 số | 0,786 ± 0,007 | 0,725 ± 0,007 | 9,92 ± 0,14 | 15,75 ± 0,21 |
| Seq2Seq GRU (không attention) | 0,774 ± 0,007 | 0,771 ± 0,008 | 8,73 ± 0,09 | 14,38 ± 0,26 |
| **Seq2Seq GRU + Attention (mô hình chính)** | 0,790 ± 0,007 | 0,788 ± 0,008 | 8,54 ± 0,17 | 13,82 ± 0,27 |
| Seq2Seq GRU + Att, học thay đổi so với giờ t | 0,686 ± 0,018 | 0,411 ± 0,077 | 13,18 ± 0,60 | 23,02 ± 1,52 |
| Seq2Seq GRU + Att, học thay đổi từng bước | 0,764 ± 0,001 | 0,754 ± 0,008 | 8,80 ± 0,06 | 14,89 ± 0,25 |

**Validation 01–06/2025** (gộp 5 bước)

| Mô hình | R² ↑ | NSE ↑ | MAE ↓ | RMSE ↓ |
|---|---|---|---|---|
| Giữ nguyên (persistence) | 0,681 | 0,650 | 11,64 | 18,88 |
| Cùng giờ hôm trước | 0,274 | 0,045 | 21,95 | 31,18 |
| Hồi quy tuyến tính (5 mô hình, mỗi bước 1) | 0,822 | 0,821 | 8,49 | 13,48 |
| GRU + Attention ra vector 5 số | 0,842 ± 0,004 | 0,807 ± 0,012 | 9,40 ± 0,32 | 14,02 ± 0,45 |
| Seq2Seq GRU (không attention) | 0,841 ± 0,005 | 0,840 ± 0,006 | 8,20 ± 0,04 | 12,77 ± 0,23 |
| **Seq2Seq GRU + Attention (mô hình chính)** | 0,847 ± 0,002 | 0,843 ± 0,008 | 8,17 ± 0,26 | 12,65 ± 0,33 |
| Seq2Seq GRU + Att, học thay đổi so với giờ t | 0,755 ± 0,008 | 0,570 ± 0,035 | 12,80 ± 0,25 | 20,90 ± 0,84 |
| Seq2Seq GRU + Att, học thay đổi từng bước | 0,838 ± 0,002 | 0,834 ± 0,007 | 8,25 ± 0,03 | 13,01 ± 0,26 |

Mô hình chính được chọn theo NSE validation gộp: **Seq2Seq GRU + Attention** (0,843).

#### 2.3.3. Theo từng bước dự báo

**Test: theo từng bước (trung bình 3 seed)**

| Bước | Giữ nguyên NSE | Tuyến tính NSE | Seq2Seq + Att NSE | Tuyến tính RMSE | Seq2Seq + Att RMSE |
|---|---|---|---|---|---|
| t+1 (1 giờ) | 0,925 | 0,961 | 0,959 | 6,34 | 6,52 |
| t+2 (2 giờ) | 0,765 | 0,886 | 0,892 | 10,85 | 10,56 |
| t+3 (3 giờ) | 0,568 | 0,799 | 0,813 | 14,40 | 13,89 |
| t+4 (4 giờ) | 0,357 | 0,712 | 0,726 | 17,23 | 16,82 |
| t+5 (5 giờ) | 0,148 | 0,632 | 0,637 | 19,48 | 19,35 |

**01–10/2026: theo từng bước (trung bình 3 seed)**

| Bước | Giữ nguyên NSE | Tuyến tính NSE | Seq2Seq + Att NSE | Tuyến tính RMSE | Seq2Seq + Att RMSE |
|---|---|---|---|---|---|
| t+1 (1 giờ) | 0,920 | 0,955 | 0,954 | 6,37 | 6,44 |
| t+2 (2 giờ) | 0,755 | 0,869 | 0,881 | 10,88 | 10,38 |
| t+3 (3 giờ) | 0,551 | 0,766 | 0,792 | 14,52 | 13,68 |
| t+4 (4 giờ) | 0,341 | 0,670 | 0,701 | 17,25 | 16,42 |
| t+5 (5 giờ) | 0,138 | 0,588 | 0,613 | 19,28 | 18,67 |

![NSE và RMSE theo bước, test](../figures/task2/01_metric_by_step.png)

#### 2.3.4. Attention và ví dụ dự báo

![Trọng số attention trung bình trên test](../figures/task2/02_attention.png)

![Dự báo 5 giờ quanh đỉnh PM2.5 của test](../figures/task2/03_forecast_example.png)

#### 2.3.5. Kết quả đáng tin đến đâu? (kiểm chứng, phản biện nhiều tác tử)

Quy trình kiểm tra (29/11/2026) có hai vòng. Vòng 1 có bốn người duyệt: một tác tử kiểm thử và một tác tử phân
tích (Claude), một tác tử kiểm toán (GPT), một tác tử phân tích (Gemini). Vòng 2 có hai tác tử phản biện (GPT,
Gemini) cố bác bỏ từng kết luận. Sau khi bỏ các khí nội suy (30/11), mọi mô hình được huấn luyện lại và các phép
phân tích được chạy lại trên mô hình chính mới; số dưới đây là của bản chạy lại. Bootstrap và phân tích theo nhóm
dùng **seed 0** (mô hình đã lưu), nên chỉ mang tính khám phá. Riêng trên 2026, seed 0 là seed yếu nhất (0,780 so
với trung bình 0,788).

**Không có lỗi rò rỉ trong mã.** Đã kiểm tra:
- Decoder không đọc giá trị thật khi dự báo: thay bằng 0, nhiễu hay NaN thì dự báo đổi đúng 0,0.
- Đầu vào tương lai của decoder chỉ có lịch.
- Chuẩn hoá và hệ số smearing chỉ tính trên train; dừng sớm và mọi lựa chọn chỉ dùng validation.
- Mọi giờ cần dự báo nằm trong tập của mốc; ba bộ đầu vào dùng đúng cùng các cửa sổ.
- Mô hình đã lưu tái lập dự báo và trọng số attention giống hệt; điểm của nó trùng dòng seed 0 trong bảng E4.

Các giới hạn còn lại nằm ở **dữ liệu**, không ở mã (mục 2.3.6).

**So với hồi quy tuyến tính: hơn một chút, chưa chắc chắn.**

| | Test 07–12/2025 | Kiểm tra thêm 01–10/2026 |
|---|---|---|
| ΔNSE gộp, trung bình 3 seed (seed kém nhất) | +0,007 (+0,005) | +0,019 (+0,011) |
| ΔNSE gộp, seed 0, khoảng tin cậy 95 % | +0,008 [−0,002; 0,020] | +0,011 [−0,002; 0,024] |
| ΔRMSE gộp, seed 0 (µg/m³) | −0,31 [−0,70; 0,09] | −0,34 [−0,73; 0,06] |
| Theo bước, seed 0 | t+1 kém hơn (−0,003 [−0,005; −0,001]); t+2, t+3 hơn có ý nghĩa (+0,008, +0,018); t+4, t+5 khoảng tin cậy chứa 0 | t+1 ngang; t+2, t+3 hơn có ý nghĩa (+0,011, +0,021); t+4, t+5 khoảng tin cậy chứa 0 |

Hồi quy tuyến tính dùng cùng bộ 45 đầu vào, cũng là bộ mà validation chọn cho nó. Khoảng tin cậy lấy từ
bootstrap theo ngày (lấy lại có hoàn lại các ngày Hà Nội, 2.000 lần, giữ nguyên 5 bước của mỗi mốc); khối 7 và
14 ngày cho khoảng rộng hơn và cùng kết luận. Cả ba seed đều hơn hồi quy tuyến tính trên cả hai tập kiểm tra,
nhưng với seed 0 chênh lệch gộp không có ý nghĩa thống kê ở tập nào. Cách nói đúng: *Seq2Seq tốt hơn rõ rệt ở
t+2 và t+3, còn gộp cả 5 bước thì chỉ nhỉnh hơn hồi quy tuyến tính, chưa chắc chắn.*

**Độ nhạy theo bộ đầu vào.** Nếu dùng bộ 14 (validation kém bộ 45 có 0,003), Seq2Seq hơn hồi quy tuyến tính
mạnh nhất (bộ 45) +0,017 trên test và +0,029 trên 2026 (trung bình 3 seed). Lợi thế đo được vì vậy phụ thuộc vào
một lựa chọn mà validation không phân biệt được rõ. Bản chạy trước, còn các khí nội suy, cho lợi thế +0,011
(test) và +0,021 (2026) khi so với hồi quy tuyến tính mạnh nhất.

**Về con số "±".** Đó chỉ là độ lệch chuẩn qua 3 seed. Một giờ cần dự báo xuất hiện trong tối đa 5 cửa sổ
chồng nhau, nên N × 5 cặp gộp không độc lập với nhau. Vì vậy cần bootstrap theo khối ngày như trên, không
được coi 22.055 cặp là 22.055 quan sát độc lập.

#### 2.3.6. Giới hạn của dữ liệu

1. **Đây là dự báo lại trên số lưu trữ (hindcast), không phải dự báo thời gian thực.**
   - Mô hình dùng ERA5 của cùng giờ. Bản ERA5 đầu tiên (ERA5T) chỉ có sau khoảng 5 ngày.
   - Bản CAMS lưu trữ có thể chứa lượt chạy được phát hành sau thời điểm dự báo.
   - Đích là số mô hình CAMS cho một ô lưới khoảng 45 km, không phải số đo trạm. Kết quả đo mức khớp với
     chuỗi CAMS lưu trữ, không đo độ chính xác khi vận hành thật hay so với trạm.
2. **Chuỗi CAMS có một bước gãy ngày 12/11/2024.** Lúc 19:00 giờ Hà Nội (12 UTC), tỉ số PM2.5/PM10 nhảy từ
   0,690 lên 0,998 và giữ khoảng 0,97–0,99 từ đó. Lý do có thể:
   - Thời điểm trùng lượt chạy đầu tiên của bản nâng cấp CAMS chu kỳ 49r1. ECMWF xác nhận bản này sửa cách
     tính các chỉ số bụi
     ([thông báo](https://forum.ecmwf.int/t/cams-model-cy49r1-successfully-upgraded-on-12-november-2024/7622),
     [chi tiết](https://confluence.ecmwf.int/spaces/COPSRV/pages/439610810/Implementation%2Bof%2BIFS%2Bcycle%2B49r1%2Bfor%2BCAMS)).
   - Vì vậy nhiều khả năng đây là thay đổi của sản phẩm dữ liệu, nhưng nguyên nhân riêng cho ô lưới Hà Nội
     chưa được kiểm chứng.

   Hệ quả:
   - Khoảng 94 % mốc dự báo của train nằm trước bước gãy; mọi mốc của validation và test nằm sau.
   - Mức "validation, test ô nhiễm hơn train" ghi ở EDA một phần có thể do thay đổi này. Nhưng quanh đúng
     thời điểm gãy, PM2.5 trung bình 28 ngày không nhảy (42,9 → 41,3); thứ nhảy là PM10.
   - Bước gãy này ảnh hưởng mọi mô hình của Task 1 và Task 2.
3. **CO, NO2, SO2 và bụi khoáng có giờ là số nội suy dùng giá trị tương lai, nên đã bị loại.**
   - *Nguồn:* trang tài liệu Open-Meteo ghi CAMS Global có độ phân giải thời gian "3-Hourly"
     ([Air Quality API](https://open-meteo.com/en/docs/air-quality-api), bảng Data Sources). Mã nguồn của
     Open-Meteo (commit `7e8b503`) cho thấy cách làm:
     - `Sources/App/Cams/CamsDomain.swift`, hàm `getCamsGlobalMeta()`: CO, NO2, SO2, O3 và bụi được đánh dấu
       `isMultiLevel = true`, còn PM2.5 và PM10 là `false`;
     - `Sources/App/Cams/CamsDownload.swift`, dòng 145–146: `if meta.isMultiLevel && hour % 3 != 0 { continue
       // multi level variables are only 3 hour }`, tức các biến này chỉ được tải mỗi 3 giờ;
     - `CamsDomain.swift`, dòng 164–169: mọi biến CAMS (trừ UV) nội suy bằng `.hermite(bounds: 0...Float.infinity)`;
     - `Sources/App/Helper/Interpolation.swift`, dòng 155–164: hàm Hermite dùng một điểm trước (A) và hai điểm
       sau (C, D) giá trị cần điền, đúng công thức Catmull-Rom.
   - *Kiểm tra trên dữ liệu* (`python tools/check_interpolation.py`): từ năm 2024, giá trị NO2, SO2, CO lúc
     04, 05, 16, 17 UTC (11, 12, 23, 0 giờ Hà Nội) trùng đường Catmull-Rom qua các mốc 3 giờ ở 100 % số ngày
     (năm 2023 khoảng 50 %), so với 0–31 % ở các giờ khác. Từ 13/11/2024, CO trùng ở mọi giờ không phải mốc 3 giờ. PM2.5 và PM10
     chỉ trùng 1–8 %. O3 tuy được mã nguồn ghi là 3 giờ nhưng trong file của chúng tôi không bị nội suy
     (chưa rõ vì sao), nên được giữ lại. Bụi khoáng được mã nguồn ghi là 3 giờ; trong dữ liệu
     phần lớn bằng 0 nên cách kiểm tra này không phân biệt được, và nó bị loại cho chắc.
   - *Vì sao là rò rỉ:* giá trị lúc 11 giờ được tính từ các mốc 07, 10, 13 và 16 giờ. Mọi cửa sổ kết thúc lúc
     11–15 giờ (tương tự 23–03 giờ) chứa một đầu vào được tính từ số liệu sau mốc dự báo.
   - *Ảnh hưởng đo được:* bỏ các khí này không làm điểm giảm mà còn tăng. Seq2Seq trên validation: bộ 15 → 14
     là 0,841 → 0,840, bộ 21 → 18 là 0,822 → 0,835, bộ 49 → 45 là 0,808 → 0,843. Mô hình không dựa vào phần
     rò rỉ; ngược lại, các khí này (nhất là CO, nội suy toàn bộ sau 11/2024) làm mô hình kém đi.
   - Task 1 bước 3 giờ không bị ảnh hưởng vì chỉ dùng chính các mốc 3 giờ. Task 1 theo giờ của nhóm dùng NO2 nên
     bị ảnh hưởng.

#### 2.3.7. Phân tích sai số (seed 0, khám phá)

- **Hai giờ nối lượt chạy CAMS chiếm phần lớn sai số 1 giờ.** Giờ cần dự báo 07:00 và 19:00 Hà Nội (lượt chạy
  00 và 12 UTC) chỉ là 8,3 % số trường hợp t+1, nhưng chiếm 33,6 % (test) và 40,6 % (2026) tổng bình phương sai
  số t+1. Hồi quy tuyến tính cũng vậy (37,1 % và 39,8 %).
- **Đỉnh bị "làm phẳng".**
  - Khi PM2.5 thực tế trên 75 µg/m³, dự báo thấp hơn khoảng 13,4 µg/m³ (test) và 14,8 µg/m³ (2026); hồi quy
    tuyến tính thấp hơn 15,3 và 15,8 µg/m³.
  - Hệ số góc khi hồi quy dự báo theo thực tế giảm từ 1,00 (t+1) xuống 0,57 (t+5) trên test; hồi quy tuyến
    tính từ 0,95 xuống 0,58. Đây là đặc tính của dự báo tối ưu theo MSE: càng xa, dự báo càng co về trung bình.
  - Ở t+5, các đợt tăng lớn (trên 30 µg/m³ trong 5 giờ) là 12,7 % số cửa sổ test nhưng chiếm 53 % tổng bình
    phương sai số. Mô hình bắt được khoảng 36 % độ lớn của các đợt tăng này (tuyến tính 40 %), so với khoảng
    74 % các đợt giảm lớn tương đương.
- **Theo tháng (khám phá).** Seq2Seq tốt hơn tuyến tính vào tháng 7–10/2025 và 5–9/2026, kém hơn vào tháng
  11/2025, 1/2026, 3/2026 và 4/2026. Đây là so sánh theo nhóm chọn sau khi xem kết quả, nên chỉ để gợi ý.

#### 2.3.8. Nhận xét

1. **Bộ đầu vào.** Bỏ các khí nội suy làm bộ lớn tốt lên rõ (bộ 45 vượt từ hạng cuối lên hạng nhất trên
   validation). Ba bộ 14, 18, 45 khác nhau về thành phần chứ không lồng nhau, và khoảng cách giữa 14 và 45 nhỏ
   hơn độ lệch giữa các seed, nên kết quả là thứ hạng của ba gói đầu vào đã thử. Nó không chứng minh "nhiều
   biến hơn thì tốt hơn" hay ngược lại.
2. **Attention giúp ít và không ổn định.**
   - So với Seq2Seq không attention, từng cặp seed chênh +0,010, +0,008, −0,005 trên test và +0,007, +0,020,
     +0,027 trên 2026; trên validation +0,003, +0,009, −0,003. Có thể có lợi nhỏ trên 2026, không rõ trên
     validation và test.
   - Trọng số attention trung bình gần đều (entropy bằng 0,96–0,98 của mức đều), hơi cao ở hai đầu cửa sổ, sắc
     hơn và dồn về 3 giờ gần nhất khi PM2.5 lúc t trên 75 µg/m³.
   - Thay trọng số học được bằng trọng số đều thì NSE test giảm 0,807 → 0,782 (2026: 0,780 → 0,771); chỉ dùng
     giờ cuối thì còn 0,625. Decoder có dùng attention, nhưng điều đó không chứng minh attention mang thêm thông
     tin so với một mạng không có nó.
   - Trọng số cao ở giờ xa nhất (t−23) là hiệu ứng mép cửa sổ: với cửa sổ 30 giờ, đỉnh dời sang giờ đầu mới
     (t−29) và t−23 về mức trung bình.
3. **Seq2Seq so với mô hình ra vector.** Mô hình vector có R² gộp ngang hoặc cao hơn (test 0,814 so với 0,808)
   nhưng NSE thấp hơn nhiều (0,756 so với 0,805): phần kém của nó là lệch mức hoặc thang, không phải bắt sai nhịp.
   Hai mô hình khác nhau về số tham số, đầu vào lịch tương lai và cách giải mã, nên thí nghiệm này **không tách
   được** lợi ích riêng của việc đưa dự báo quay lại decoder.
4. **Decoder dựa rất nhiều vào giá trị đưa vào ở bước trước.**
   - Đổi riêng dự báo bước 1 đưa vào decoder thì các bước sau đổi theo 1,1–1,4 lần độ thay đổi đó: sai số ở
     bước đầu được truyền và khuếch đại nhẹ.
   - Nếu đưa giá trị thật vào thay cho dự báo (chỉ để phân tích, không dùng được khi dự báo thật), NSE test gộp
     lên 0,959; nếu luôn đưa PM2.5 lúc t, NSE giảm còn 0,624. Khoảng cách giữa huấn luyện có teacher forcing và
     dự báo tự chạy là lớn, nên thử scheduled sampling (E5) là hướng hợp lý, chưa làm.
5. **"Học phần thay đổi" thất bại với cách cài đặt đã thử, chưa rõ nguyên nhân.**
   - Bản cộng PM2.5(t) vào mọi bước có NSE t+5 trên validation là 0,161, thấp hơn "giữ nguyên" (0,340), và âm
     trên test (−0,21) và 2026 (−0,16).
   - Bản cộng giá trị bước trước ngang mô hình chính trên test nhưng kém trên 2026 (0,754 so với 0,788).
   - Nguyên nhân có thể là exposure bias, cách co giãn phần thay đổi theo bước, hoặc độ nhạy ở đuôi phân phối
     sau khi đổi ngược từ log. Chưa xác định được. Đây không phải bằng chứng rằng cách học phần thay đổi không
     dùng được cho bài nhiều bước.
6. **NSE validation → test giảm không hẳn do học vẹt.** Test 2025 có PM2.5 đổi nhanh hơn: "giữ nguyên" cũng
   giảm từ 0,650 xuống 0,553. Kỹ năng so với "giữ nguyên" (1 − MSE mô hình / MSE giữ nguyên) gần như không đổi:
   0,551 (validation), 0,565 (test), 0,539 (2026), trung bình 3 seed. Tuy vậy, phần lạc quan do chọn bộ đầu vào
   và mô hình trên validation không loại trừ được.

**Tóm tắt Task 2.** Seq2Seq GRU + Attention trên 45 đầu vào (đã bỏ các khí nội suy) dự báo PM2.5 5 giờ tới với
NSE gộp 0,805 (test) và 0,788 (2026), tốt hơn rõ "giữ nguyên" (0,553 và 0,541). So với hồi quy tuyến tính, nó tốt
hơn rõ ở t+2 và t+3 nhưng gộp cả 5 bước chỉ nhỉnh hơn (+0,007 và +0,019), chưa có ý nghĩa thống kê với seed 0.
Attention chỉ giúp ít và không ổn định. Kết quả là dự báo lại trên số CAMS lưu trữ, có bước gãy sản phẩm 11/2024.

**Tác tử và công cụ đã dùng để kiểm tra:** Claude Opus 5.5 (kiểm thử, phân tích, tổng hợp, chạy lại 30/11),
GPT-6.2 Sol (kiểm toán, phản biện), Gemini 4 Neon (phân tích, phản biện), qua T3 Code và Claude Code. Mã và kết quả
trung gian để trong thư mục tạm của phiên làm việc, không nằm trong repo; kiểm tra nội suy nằm trong repo
(`tools/check_interpolation.py`).

---

## Tài liệu tham khảo (mục 2.2.1)

Mọi mục đã được đối chiếu với Crossref, OpenAlex, Semantic Scholar hoặc trang gốc ngày 30/11/2026. Nội dung gán
cho từng nguồn lấy từ phần tóm tắt, trừ [1] (đọc trực tiếp các mục đã ghi), [23] (đọc trong bài) và [26] (chỉ có
tóm tắt ngắn trên Semantic Scholar).

1. Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles and Practice* (3rd ed., bản trực tuyến). OTexts.
   https://otexts.com/fpp3/ (truy cập 30/11/2026). Chương 5: §5.2, §5.6, §5.8, §5.10.
2. Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation.
   *Information Sciences*, 191, 192–213. https://doi.org/10.1016/j.ins.2011.12.028
3. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection,
   and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 1–21.
   https://doi.org/10.1145/2382577.2382579
4. Ott, W. R. (1990). A physical explanation of the lognormality of pollutant concentrations. *Journal of the Air
   & Waste Management Association*, 40(10), 1378–1383. https://doi.org/10.1080/10473289.1990.10466789
5. Duan, N. (1983). Smearing estimate: A nonparametric retransformation method. *Journal of the American
   Statistical Association*, 78(383), 605–610. https://doi.org/10.1080/01621459.1983.10478017
6. Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021). Temporal Fusion Transformers for interpretable
   multi-horizon time series forecasting. *International Journal of Forecasting*, 37(4), 1748–1764.
   https://doi.org/10.1016/j.ijforecast.2021.03.012
7. Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in
   performance evaluation. *Journal of Machine Learning Research*, 11, 2079–2107.
8. Ben Taieb, S., Bontempi, G., Atiya, A. F., & Sorjamaa, A. (2012). A review and comparison of strategies for
   multi-step ahead time series forecasting based on the NN5 forecasting competition. *Expert Systems with
   Applications*, 39(8), 7067–7083. https://doi.org/10.1016/j.eswa.2012.01.039
9. Hersbach, H., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological
   Society*, 146(730), 1999–2049. https://doi.org/10.1002/qj.3803
10. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks. *NeurIPS*.
    https://doi.org/10.48550/arXiv.1409.3215
11. Cho, K., et al. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine
    translation. *EMNLP*, 1724–1734. https://doi.org/10.3115/v1/D14-1179
12. Liu, B., Yan, S., Li, J., Qu, G., et al. (2019). A sequence-to-sequence air quality predictor based on the
    n-step recurrent prediction. *IEEE Access*. https://doi.org/10.1109/ACCESS.2019.2908081
13. Nguyen, M. H., Nguyen, P. L., Nguyen, K. T., Le, V. A., et al. (2021). PM2.5 prediction using genetic
    algorithm-based feature selection and encoder-decoder model. *IEEE Access*.
    https://doi.org/10.1109/ACCESS.2021.3072280
14. Liang, Y., Ke, S., Zhang, J., Yi, X., et al. (2018). GeoMAN: Multi-level attention networks for geo-sensory
    time series prediction. *IJCAI*, 3428–3434. https://doi.org/10.24963/ijcai.2018/476
15. Ben Taieb, S., Sorjamaa, A., & Bontempi, G. (2010). Multiple-output modeling for multi-step-ahead time series
    forecasting. *Neurocomputing*, 73(10–12), 1950–1957. https://doi.org/10.1016/j.neucom.2009.11.030
16. Chung, J., Gülçehre, Ç., Cho, K., & Bengio, Y. (2014). Empirical evaluation of gated recurrent neural networks
    on sequence modeling. arXiv:1412.3555. https://doi.org/10.48550/arXiv.1412.3555
17. Bahdanau, D., Cho, K., & Bengio, Y. (2014). Neural machine translation by jointly learning to align and
    translate. arXiv:1409.0473. https://doi.org/10.48550/arXiv.1409.0473
18. Qin, Y., Song, D., Chen, H., Cheng, W., et al. (2017). A dual-stage attention-based recurrent neural network
    for time series prediction. *IJCAI*, 2627–2633. https://doi.org/10.24963/ijcai.2017/366
19. Ranzato, M., Chopra, S., Auli, M., & Zaremba, W. (2016). Sequence level training with recurrent neural
    networks. *ICLR*. https://doi.org/10.48550/arXiv.1511.06732
20. Bengio, S., Vinyals, O., Jaitly, N., & Shazeer, N. (2015). Scheduled sampling for sequence prediction with
    recurrent neural networks. *NeurIPS*. https://doi.org/10.48550/arXiv.1506.03099
21. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
    https://doi.org/10.1109/CVPR.2016.90
22. Gneiting, T. (2011). Making and evaluating point forecasts. *Journal of the American Statistical
    Association*, 106(494), 746–762. https://doi.org/10.1198/jasa.2011.r10138
23. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
    https://doi.org/10.48550/arXiv.1412.6980
24. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to
    prevent neural networks from overfitting. *Journal of Machine Learning Research*, 15, 1929–1958.
25. Gal, Y., & Ghahramani, Z. (2016). A theoretically grounded application of dropout in recurrent neural
    networks. *NeurIPS*. https://doi.org/10.48550/arXiv.1512.05287
26. Prechelt, L. (1998). Early stopping – but when? In *Neural Networks: Tricks of the Trade* (LNCS 1524,
    pp. 55–69). Springer. https://doi.org/10.1007/3-540-49430-8_3
27. Reimers, N., & Gurevych, I. (2017). Reporting score distributions makes a difference: Performance study of
    LSTM-networks for sequence tagging. *EMNLP*, 338–348. https://doi.org/10.18653/v1/D17-1035
28. Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2023). Are Transformers effective for time series forecasting?
    *AAAI*, 37(9), 11121–11128. https://doi.org/10.1609/aaai.v37i9.26317
29. Nash, J. E., & Sutcliffe, J. V. (1970). River flow forecasting through conceptual models part I – A discussion
    of principles. *Journal of Hydrology*, 10(3), 282–290. https://doi.org/10.1016/0022-1694(70)90255-6
30. Legates, D. R., & McCabe, G. J. (1999). Evaluating the use of "goodness-of-fit" measures in hydrologic and
    hydroclimatic model validation. *Water Resources Research*, 35(1), 233–241.
    https://doi.org/10.1029/1998WR900018
31. Murphy, A. H. (1988). Skill scores based on the mean square error and their relationships to the correlation
    coefficient. *Monthly Weather Review*, 116(12), 2417–2424.
    https://doi.org/10.1175/1520-0493(1988)116<2417:SSBOTM>2.0.CO;2
32. Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of
    Statistics*, 17(3), 1217–1241. https://doi.org/10.1214/aos/1176347265
33. Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic
    Statistics*, 13(3), 253–263. https://doi.org/10.1080/07350015.1995.10524599
34. Jain, S., & Wallace, B. C. (2019). Attention is not explanation. *NAACL-HLT*, 3543–3556.
    https://doi.org/10.18653/v1/N19-1357
35. Wiegreffe, S., & Pinter, Y. (2019). Attention is not not explanation. *EMNLP-IJCNLP*, 11–20.
    https://doi.org/10.18653/v1/D19-1002

## Nguồn số liệu

| Nội dung | File / lệnh |
|---|---|
| Dữ liệu | `data/hanoi_1h.csv` (`python download_data.py`, tải 29/11/2026; `data/meta.json`) |
| Bộ đầu vào, E4 | `results/task2_f.csv`, `results/task2_e4.csv` (`python exp_task2.py jobs f|e4`, `run`, `collect`); bản còn khí nội suy: `results/task2_with_gases/` |
| Kiểm tra nội suy | `python tools/check_interpolation.py` |
| Mô hình chính đã lưu, attention | `results/task2/main_seed0.weights.h5`, `results/task2/main_seed0_test.npz` (`python exp_task2.py run main`) |
| Hình | `figures/task2/` (`python tools/build_task2.py` → `03_task2.ipynb`) |
| Kiểm tra | `python test_data.py` (11 kiểm tra), `python models_task2.py` (decoder không đọc giá trị thật khi dự báo) |
