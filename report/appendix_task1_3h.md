# Báo cáo – các mục của Task 1 (bản nháp)

> **Appendix, superseded 01/12/2026.** Task 1 at 3-hour steps (6 h ahead), the first version of this
> project. The main pipeline is hourly; the final Task 2 report is `report/task2_report.md`. Numbers here were
> produced before the interpolated gases were removed and before the 13–16/12/2022 CAMS fault was blanked.

> Bản nháp cho báo cáo cuối. Mọi con số lấy từ file trong repo (xem mục "Nguồn số liệu" ở cuối).
> Kết quả E1–E3 đã điền (cập nhật 25/11/2026: 21 đặc trưng, mô hình chính GRU + Attention). Còn
> trống: `{{TEN_P2}}`. Số viết theo kiểu Việt Nam: dấu chấm ngăn hàng nghìn, dấu phẩy thập phân.
> Ở tiêu đề bảng: ↑ là càng cao càng tốt, ↓ là càng thấp càng tốt.

---

## 2.1. Dữ liệu chuỗi thời gian Hà Nội (Task 1, Task 2)

### Nguồn và phạm vi

| Mục | Giá trị |
|---|---|
| Điểm yêu cầu | 21,03° B, 105,85° Đ (trung tâm Hà Nội) |
| Số liệu ô nhiễm | Open-Meteo Air Quality API, bộ CAMS Global của Copernicus (`domains=cams_global`). Lưới 0,4° (khoảng 45 km). Ô lưới API trả về: **21,0° B, 105,9° Đ** |
| Số liệu khí tượng | Open-Meteo Historical Weather API, bộ tái phân tích ERA5 (`models=era5`). Lưới 0,25° (khoảng 25 km). Ô lưới API trả về: **21,0° B, 105,75° Đ** |
| Khoảng thời gian | 04/08/2022 00:00 UTC (bản ghi CAMS Global đầu tiên cho Hà Nội) → 31/10/2026 21:00 UTC |
| Bước thời gian | 3 giờ: 00, 03, …, 21 giờ UTC, tức 07, 10, 13, 16, 19, 22, 01, 04 giờ Hà Nội (UTC+7) |
| Số dòng | **12.400**, không thiếu mốc nào, không có giá trị trống |
| Cách tải | `python download_data.py`, không cần API key; tải ngày 24/11/2026 (ghi trong `data/meta.json`) |
| Bảng mô hình | `data/hanoi_3h.csv`: cột thời gian `time_utc` + 17 biến |

### Các biến

Định nghĩa, đơn vị, khoảng giá trị quan sát và cách lấy giá trị 3 giờ của từng biến nằm trong
`DATA_DICTIONARY.md` (mục 2). Tóm tắt:

| Nhóm | Biến (tên trong API) | Đơn vị | Giá trị tại mốc 3 giờ | Vai trò |
|---|---|---|---|---|
| Ô nhiễm (CAMS) | `pm2_5` | µg/m³ | giá trị tức thời tại mốc | **Đích dự báo**, đồng thời là đầu vào quá khứ |
| Ô nhiễm (CAMS) | `pm10`, `carbon_monoxide`, `nitrogen_dioxide`, `sulphur_dioxide`, `ozone`, `dust` | µg/m³ | tức thời | Đầu vào |
| Ô nhiễm (CAMS) | `aerosol_optical_depth` (550 nm) | không thứ nguyên | tức thời | Đầu vào |
| Khí tượng (ERA5) | `temperature_2m`, `dew_point_2m` | °C | tức thời | Đầu vào |
| Khí tượng (ERA5) | `relative_humidity_2m`, `cloud_cover` | % | tức thời | Đầu vào |
| Khí tượng (ERA5) | `precipitation` | mm | **tổng 3 giá trị theo giờ kết thúc tại mốc** (mm / 3 giờ) | Đầu vào |
| Khí tượng (ERA5) | `surface_pressure` | hPa | tức thời | Đầu vào |
| Khí tượng (ERA5) | `wind_speed_10m`, `wind_direction_10m` | km/h, độ | tức thời | Đổi thành hai thành phần gió u, v |
| Khí tượng (ERA5) | `shortwave_radiation` | W/m² | trung bình của 1 giờ ngay trước mốc | Đầu vào |

Mọi cột chỉ mô tả hiện tại hoặc quá khứ tại mốc của nó, không cột nào dùng thông tin sau mốc.

### Lưu ý trung thực

1. **PM2.5 là số của mô hình, không phải số đo trạm.** Số liệu ô nhiễm quá khứ trên Open-Meteo là
   các bản dự báo CAMS được lưu lại ("archived forecasts"), đại diện cho một ô lưới khoảng 45 km.
   Chu kỳ mùa trong dữ liệu này yếu: trung vị theo tháng chỉ dao động 33–51 µg/m³, cao nhất tháng 4
   và tháng 1, thấp nhất tháng 10–11. Số đo trạm ở Hà Nội thường được mô tả là cao nhất vào mùa đông
   (chưa xác minh trong đề tài này), nên kết luận chỉ áp dụng cho chuỗi CAMS, không cho một trạm cụ
   thể.
2. **Hai nguồn dùng hai ô lưới khác nhau**: ô CAMS ở 105,9° Đ, ô ERA5 ở 105,75° Đ (cùng vĩ độ
   21,0° B). Cả hai đều không trùng đúng điểm yêu cầu; theo tài liệu Open-Meteo, tọa độ trả về là
   tâm ô lưới và có thể cách điểm yêu cầu vài km.
3. **Số theo giờ của CAMS là số gốc, không phải số nội suy.** Bảng nguồn của Open-Meteo ghi CAMS
   Global là "3-Hourly", nhưng API trả về số theo giờ. Ba bằng chứng cho thấy các giờ giữa hai mốc là
   số thật của CAMS:
   - mã nguồn Open-Meteo khai báo `cams_global` theo giờ (`dtSeconds = 3600` trong
     `Sources/App/Cams/CamsDomain.swift`) và bộ tải lấy mọi giờ dự báo 0–120 từ nguồn `CAMS_GLOBAL`
     của ECMWF;
   - chỉ 4,6 % số giờ giữa hai mốc khớp với đường nối thẳng hai mốc (sai khác ≤ 0,1); khoảng cách
     trung bình là 2,7 µg/m³;
   - tỷ lệ khớp chỉ 4–6 % ở mọi năm 2022–2026, và biểu đồ theo tuần có cả đỉnh cục bộ rơi vào giờ
     giữa hai mốc.

   Cách Open-Meteo lưu số liệu năm 2022 lúc ban đầu thì chưa xác minh. Nhóm vẫn chỉ giữ các mốc 3
   giờ như proposal. Đây là một tập con hợp lệ của số liệu thật, nhưng **không còn là biện pháp chống
   rò rỉ** như proposal viết (xem mục "Những điểm thay đổi").
4. Bức xạ `shortwave_radiation` tại mốc là trung bình của 1 giờ trước đó, không phải 3 giờ. Lấy
   trung bình 3 giờ sẽ nhất quán hơn với cách cộng dồn lượng mưa; nhóm chưa làm (tùy chọn).
5. Ghi nguồn theo yêu cầu giấy phép CC BY 4.0: "Weather and air-quality data by Open-Meteo.com";
   CAMS (Copernicus) cho số liệu ô nhiễm; ERA5: Hersbach và cộng sự (2020), doi:10.1002/qj.3803;
   Open-Meteo: Zippenfenig, P. (2023), Open-Meteo.com Weather API, Zenodo.

### Những phát hiện EDA liên quan đến Task 1

| Phát hiện (`eda.ipynb` mục 7) | Hệ quả cho Task 1 |
|---|---|
| PM2.5: trung bình 45,5, trung vị 38,2, lớn nhất 232,8 µg/m³; lệch phải (skew 1,58) | Dùng đích log(1 + PM2.5): skew còn −0,20 |
| **Chu kỳ ngày là mẫu hình mạnh nhất**: đỉnh tối 19–22 giờ là 52–59 µg/m³ ở mọi mùa, đáy trưa 10–16 giờ là 28–46 µg/m³; biên độ khoảng 23 µg/m³ vào mùa đông (DJF) | Cần đặc trưng giờ trong ngày (sin, cos) |
| Chu kỳ tuần yếu (trung bình theo thứ chỉ chênh 2,5 µg/m³); chu kỳ mùa yếu (xem lưu ý 1) | Giữ sin, cos của thứ và ngày trong năm vì rẻ, nhưng không kỳ vọng nhiều |
| Tự tương quan (log, train): 0,85 ở 3 giờ, **0,66 ở 6 giờ**, giảm còn 0,41 ở 15 giờ, rồi **tăng lại 0,55 ở 24 giờ (lag 8)** | Ủng hộ cửa sổ 16 bước (48 giờ) và mốc "cùng giờ hôm trước"; giải thích vì sao persistence kém đi nhanh |
| `pm10` gần như trùng `pm2_5` (ρ = 0,99); `dust` bằng 0 ở 80 % số bước | Ứng viên bỏ; E3 trên validation cho thấy bỏ hai biến này tốt hơn, nên **mặc định dùng 21 đặc trưng** |
| Các chất khác có tín hiệu vừa với PM2.5 sáu giờ sau: SO₂ 0,40, AOD 0,38, CO 0,34 | Giữ làm đầu vào |
| Tốc độ gió là tín hiệu khí tượng mạnh nhất (ρ = −0,40): PM2.5 từ khoảng 54 µg/m³ ở 1/5 số bước lặng gió nhất xuống khoảng 30 ở 1/5 số bước gió mạnh nhất. Mưa: 35 so với 45 µg/m³ | Câu hỏi E3 (khí tượng đóng góp bao nhiêu) có cơ sở |
| Nhiệt độ, điểm sương, áp suất tương quan mạnh với nhau (\|ρ\| 0,80–0,87) | Không sao với LSTM; hồi quy tuyến tính có thể cần ridge nếu không ổn định |
| **Validation và test cao hơn train**: trung bình 53,5 và 48,7 so với 41,6 µg/m³; tỷ lệ bước trên 75 µg/m³ là 19 % và 17 % so với 10 %. Tỷ lệ bước tháng 12–2 như nhau (22–24 %) | Đây là **dịch mức** (2025–26 cao hơn), không phải do khác mùa. Mô hình học trên 2022–24 dễ dự báo thấp (xem 3.4) |

---

## 3.1. Tiền xử lý (dùng chung cho Task 1 và Task 2)

Toàn bộ bước dưới đây nằm trong `data.py` (`load_dataset`), được kiểm tra bằng `test_data.py`
(9 phép kiểm tra).

1. **Làm sạch.** Đưa các dòng về lưới 3 giờ đều. Đoạn trống dài tối đa 2 bước được điền bằng giá trị
   ngay trước đó, chỉ nhìn về quá khứ, không bao giờ nội suy. Đoạn trống dài hơn 2 bước thì **không
   điền bước nào**, và mọi cửa sổ chạm vào nó (ở đầu vào hoặc nhãn) đều bị bỏ, đúng như proposal 3.1.
   Sau làm sạch, code kiểm tra: các biến ô nhiễm,
   lượng mưa, bức xạ, tốc độ gió không âm; độ ẩm và mây trong [0, 100]; hướng gió trong [0, 360].
   Với dữ liệu hiện có (0 chỗ trống), bước điền không thay đổi gì.
2. **23 đặc trưng ứng viên** = 8 ô nhiễm + 9 khí tượng + 6 thời gian (`data.FEATURES_ALL`). Mô hình
   mặc định dùng **21** (`data.FEATURES`): bỏ `dust` và `pm10`, quyết định trên validation ở E3 (xem
   phần kết quả):

   | Nhóm | Đặc trưng |
   |---|---|
   | Ô nhiễm (8; mặc định 6) | `pm2_5` (dạng log1p, xem bước 3), `carbon_monoxide`, `nitrogen_dioxide`, `sulphur_dioxide`, `ozone`, `aerosol_optical_depth`; bị bỏ khỏi mặc định: `pm10`, `dust` |
   | Khí tượng (9) | `temperature_2m`, `dew_point_2m`, `relative_humidity_2m`, `cloud_cover`, `precipitation`, `surface_pressure`, `shortwave_radiation`, `wind_u`, `wind_v` |
   | Thời gian (6) | sin, cos của giờ trong ngày, thứ trong tuần, ngày trong năm, theo giờ Hà Nội |

   - **Gió**: hướng gió của ERA5 là hướng gió **thổi từ** đâu tới (quy ước khí tượng), nên vector gió
     chỉ theo chiều ngược lại:
     $u = -s\sin\theta$, $v = -s\cos\theta$, với $s$ là tốc độ (km/h), $\theta$ là hướng (radian).
     $u > 0$: gió thổi về phía Đông; $v > 0$: gió thổi về phía Bắc. Ví dụ kiểm tra trong test: gió
     10 km/h từ hướng Bắc (360°) cho $(u, v) = (0, -10)$. Tốc độ và hướng gốc bị bỏ.
   - **Thời gian**: $\sin(2\pi x / P)$, $\cos(2\pi x / P)$ với $P$ = 24 (giờ), 7 (thứ),
     365,25 (ngày trong năm). Nhờ vậy 22 giờ và 01 giờ nằm gần nhau.
3. **Biến đổi đích**: huấn luyện trên $\log(1 + \text{PM2.5})$. Kênh PM2.5 **ở đầu vào cũng dùng cùng
   không gian log1p**, để giá trị decoder của Task 2 đưa ngược vào có cùng thang với encoder. Chỉ có
   một hàm đổi ngược về µg/m³ (`to_ugm3`), dùng chung cho mọi mô hình và mốc.
4. **Chia tập theo thời gian, không xáo trộn**, theo **thời điểm gốc t** (thời điểm "hiện tại" của
   dự báo). Một cửa sổ thuộc tập chứa t; cửa sổ nào có nhãn rơi sang tập sau thì bị bỏ.

   | Tập | Thời điểm gốc (UTC) | Số bước 3 giờ | Số cửa sổ Task 1 |
   |---|---|---|---|
   | Train | 04/08/2022 → 31/12/2024 | 7.048 | 7.031 |
   | Validation | 01/2025 → 09/2025 | 2.184 | 2.182 |
   | Test | 10/2025 → 31/10/2026 (trọn một mùa đông) | 3.168 | 3.166 |

   Cửa sổ đầu tiên của validation và test lấy đầu vào từ cuối giai đoạn trước; đó là quá khứ của
   thời điểm gốc nên hợp lệ. Nhờ vậy mọi độ dài cửa sổ (8, 16, 24) có cùng tập mẫu validation và test.
5. **Chuẩn hóa**: $(x - \mu_\text{train}) / \sigma_\text{train}$ cho từng cột, với trung bình và độ
   lệch chuẩn chỉ tính trên các dòng của giai đoạn train, rồi áp nguyên cho validation và test. Bộ
   tham số lưu ra `data/stats.json` để demo dùng lại đúng như vậy.
6. **Cửa sổ trượt**: mỗi mẫu là ma trận $X \in \mathbb{R}^{16 \times 21}$ gồm các bước
   $t-15, \dots, t$; nhãn Task 1 là $\log(1 + \text{PM2.5}_{t+2})$ đã chuẩn hóa. Cửa sổ trượt từng bước
   một. Hàm `make_windows` nhận `lookback` (độ dài cửa sổ) và `horizons` (bước cần dự báo) làm tham số.

**Ví dụ một mẫu (proposal 3.1, có kiểm tra tự động).** Hiện tại là 13 giờ ngày 10/1/2026 giờ Hà Nội
(06:00 UTC, thuộc tập test). Đầu vào là 16 bước từ 16 giờ ngày 8/1 đến 13 giờ ngày 10/1. Nhãn Task 1
là PM2.5 lúc 19 giờ ngày 10/1. Nhãn Task 2 là PM2.5 lúc 16, 19, 22 giờ ngày 10/1 và 01, 04 giờ ngày
11/1. Test `check_proposal_example` khẳng định đúng các mốc này.

**Luật chống rò rỉ dữ liệu bắt buộc** (`FEATURE_RULES.md`, mục "Strict rules"), kiểm tra trong
`test_data.py` và bằng assert trong `data.py`:

| Luật | Nội dung | Cách kiểm tra |
|---|---|---|
| S1 | Chia theo thời gian; train < validation < test; chỉ xáo trộn cửa sổ bên trong train | `check_time_split` |
| S2 | Mọi thống kê được "fit" (trung bình, độ lệch chuẩn, hệ số smearing) chỉ lấy từ train | `check_stats_from_train_only`, `check_no_future_leak` |
| S3 | Đầu vào kết thúc tại t | `check_proposal_example`; `check_no_future_leak`: nhân mọi giá trị sau t với 1.000 thì cửa sổ tại t và bộ thống kê không đổi |
| S5 | Giá trị trễ k chỉ dùng cho bước h khi k > h (ví dụ trễ 8 bước cho h ≤ 5) | `check_lag_rule` |
| S6, S7 | Chỉ điền về phía quá khứ, ≤ 2 bước; cửa sổ chạm bước còn trống bị bỏ; kiểm tra sau mỗi bước làm sạch | `check_gap_filling`, assert trong `clean()` |
| S8 | Chỉ số tính trên µg/m³ sau một hàm đổi ngược duy nhất | `check_inverse_and_wind` |
| S9 | Không dùng test để chọn bất cứ điều gì (dừng sớm, đặc trưng, siêu tham số) | Dừng sớm và E2 chỉ dùng validation (`train.py`, `exp_task1.py`) |
| S10 | Một quy trình đặc trưng cho train, validation, test và demo | `check_stats_round_trip` |
| S11 | Trong một thí nghiệm, mọi mô hình dùng cùng cửa sổ và cùng mẫu | Mốc và mô hình dùng chung kết quả `make_windows` |

(S4 về decoder chỉ áp dụng cho Task 2.)

---

## 3.2. Mô hình mốc

Mô hình sâu chỉ có giá trị nếu thắng rõ các cách dự báo đơn giản. Ba mốc (`baselines.py`):

| Mô hình mốc | Cách dự báo cho Task 1 |
|---|---|
| Giữ nguyên (persistence) | $\hat y_{t+2} = \text{PM2.5}_t$ |
| Cùng giờ hôm trước | $\hat y_{t+2} = \text{PM2.5}_{t+2-8} = \text{PM2.5}_{t-6}$ (18 giờ trước t, nằm trong cửa sổ đầu vào) |
| Hồi quy tuyến tính (chương 2.1) | Duỗi cửa sổ thành $16 \times 21 = 336$ số, giải bình phương tối thiểu dạng đóng (`sklearn LinearRegression`, không regularization), học trên đích log1p đã chuẩn hóa, đổi về µg/m³ có hiệu chỉnh smearing (hệ số 1,054, xem 3.4) |

Hai mốc đầu trả về đúng giá trị PM2.5 đã quan sát nên không cần hiệu chỉnh. Kết quả Task 1
(t + 2 = 6 giờ; hồi quy tuyến tính trên 21 đặc trưng, bản 23 đặc trưng ở bảng E3):

| Mô hình | Tập | R² ↑ | NSE ↑ | MAE (µg/m³) ↓ | RMSE (µg/m³) ↓ |
|---|---|---|---|---|---|
| Persistence | Validation | 0,30 | 0,10 | 21,03 | 30,37 |
| Cùng giờ hôm trước | Validation | 0,28 | 0,06 | 21,57 | 31,04 |
| Hồi quy tuyến tính | Validation | **0,51** | **0,50** | **15,21** | **22,69** |
| Persistence | Test | 0,22 | −0,06 | 21,49 | 31,82 |
| Cùng giờ hôm trước | Test | 0,35 | 0,19 | 19,21 | 27,91 |
| Hồi quy tuyến tính | Test | **0,50** | **0,50** | **14,95** | **21,99** |

Nhận xét:

- Ở 6 giờ, persistence gần như không hơn cách luôn đoán bằng trung bình (NSE test −0,06). Ở 3 giờ nó
  còn khá (NSE test 0,54, MAE 13,22, từ bảng mốc của Task 2), nên câu "mốc khó thắng nhất" trong
  proposal chỉ đúng với bước rất gần.
- "Cùng giờ hôm trước" thắng persistence trên test (MAE 19,21 so với 21,49) nhưng thua nhẹ trên
  validation (21,57 so với 21,03).
- **Hồi quy tuyến tính là mốc mạnh nhất và là mốc mô hình sâu phải thắng**, không chỉ persistence.

---

## 3.3. Mô hình hồi quy (RNN) và cơ chế Attention

Năm biến thể của proposal và thêm GRU + Attention (`models_task1.py`), cùng đầu vào $16 \times 21$,
cùng một đầu ra là PM2.5 (log1p, đã chuẩn hóa) sau 2 bước. Số unit, số lớp và độ dài cửa sổ lấy theo
cấu hình E2 chọn: **cửa sổ L = 16 bước (48 giờ), 128 unit, 1 lớp** (proposal phác thảo 64 unit).

| Biến thể | Kiến trúc |
|---|---|
| RNN đơn giản | SimpleRNN 1 lớp → trạng thái cuối $h_{16}$ → Dropout 0,2 → Dense(1) |
| GRU | GRU 1 lớp → $h_{16}$ → Dropout 0,2 → Dense(1) |
| LSTM | LSTM 1 lớp → $h_{16}$ → Dropout 0,2 → Dense(1) |
| LSTM 2 lớp | LSTM (trả cả dãy) → LSTM → $h_{16}$ → Dropout 0,2 → Dense(1) |
| LSTM + Attention (mô hình chính trong proposal) | LSTM trả cả 16 trạng thái $h_1, \dots, h_{16}$ và trạng thái cuối $h_{16}$ → attention cộng → $[c, h_{16}]$ → Dropout 0,2 → Dense(1) |
| **GRU + Attention** (mô hình chính, thêm ngày 25/11) | Như trên, thay LSTM bằng GRU |

**Chọn mô hình chính.** Proposal lấy LSTM + Attention làm mô hình chính. Ở E1, GRU thắng LSTM rõ rệt,
nên nhóm thêm biến thể GRU + Attention và quy định trước: mô hình chính là biến thể có attention có
NSE validation trung bình 3 seed cao nhất (`exp_task1.main_model`). Kết quả: **GRU + Attention**
(NSE validation 0,561 so với 0,502 của LSTM + Attention). Test không tham gia lựa chọn này.

Ở các biến thể không có attention, chỉ trạng thái cuối được đưa ra lớp Dense; Dropout chỉ đặt trước
lớp Dense đầu ra (không có dropout giữa hai lớp LSTM).

**Attention cộng (Bahdanau).** LSTM thường chỉ dùng $h_{16}$, nên thông tin ở các bước xa dễ phai.
Attention cho mô hình nhìn lại cả 16 trạng thái, với $h_{16}$ đóng vai "câu hỏi":

$$e_i = v^\top \tanh(W h_i + U h_{16}), \qquad \alpha_i = \frac{\exp(e_i)}{\sum_{j=1}^{16} \exp(e_j)}, \qquad c = \sum_{i=1}^{16} \alpha_i h_i$$

$$\hat y = \text{Dense}\big(\text{Dropout}([c;\, h_{16}])\big)$$

trong đó $W$, $U$, $v$ là tham số học được (với cửa sổ L bước ở E2, 16 thay bằng L). Hàm
`attention_weights` đọc ra $\alpha$ có kích thước (N, 16), mỗi hàng có tổng bằng 1, để vẽ hình.

**Vì sao thêm W và U.** Lớp `keras.layers.AdditiveAttention` khi dùng một mình như phác thảo trong
proposal tính điểm $v^\top \tanh(q + k_i)$, tức **chỉ học $v$**, không có $W$ và $U$ của công thức
trên. Đếm tham số xác nhận điều này: với 32 unit, mô hình theo phác thảo chỉ nhiều hơn LSTM thường
64 tham số. Code thêm hai lớp Dense không bias: khóa $W h_i$ và câu hỏi $U h_{16}$, còn giá trị vẫn là
$h_i$. Phần thêm là $2 \times 32 \times 32 = 2.048$ tham số, tổng 9.313 tham số với 32 unit (đếm trên
23 đặc trưng), đúng với công thức $v^\top \tanh(W h_i + U h_{16})$. Một agent rà soát độc lập đã so
điểm $e_i$ của mô hình với công thức tính tay: sai khác lớn nhất $1{,}9 \times 10^{-8}$. Với GRU, cách
làm giống hệt (lớp GRU chỉ trả một trạng thái thay vì hai).

---

## 3.4. Huấn luyện

| Mục | Thiết lập (`train.py`) |
|---|---|
| Hàm mất mát | MSE trên đích $\log(1 + \text{PM2.5})$ đã chuẩn hóa |
| Optimizer | Adam, tốc độ học 0,001, batch 64 |
| Số epoch | Tối đa 100; dừng sớm khi loss validation không giảm sau 10 epoch, giữ trọng số tốt nhất (`restore_best_weights`) |
| Xáo trộn | Chỉ xáo trộn cửa sổ bên trong train |
| Chống học vẹt | Dropout 0,2 trước lớp đầu ra; dừng sớm |
| Độ tin cậy | Mỗi cấu hình cuối chạy 3 seed (0, 1, 2), báo cáo trung bình ± độ lệch chuẩn. `keras.utils.set_random_seed` đặt seed cho Python, NumPy và backend; chạy lại cùng seed cho dự báo trùng khớp (sai khác lớn nhất 0,0) trên máy của nhóm |
| Công cụ | Python 3.14.7, TensorFlow 2.22.0-rc0, Keras 3.16.0.dev2026092504, scikit-learn 1.9.0, NumPy 2.5.2, pandas 3.0.5; Windows 11, chỉ CPU (AMD, 20 luồng). Các lần chạy song song mỗi tiến trình dùng 2 luồng |

**Dò siêu tham số (E2), chỉ trên validation.** Lưới đầy đủ của proposal 3.4: độ dài cửa sổ 8, 16, 24
bước (24, 48, 72 giờ) × 32, 64, 128 unit × 1, 2 lớp = 18 cấu hình, chỉ trên LSTM + Attention, 1 seed
(seed 0), trên 23 đặc trưng (E2 chạy trước khi đổi sang 21). Ba cấu hình đứng đầu cách nhau ít hơn độ
dao động giữa các seed, nên được chạy thêm seed 1 và 2; cấu hình chọn là cấu hình có NSE validation
trung bình 3 seed cao nhất. Vì mọi độ dài cửa sổ có cùng mẫu validation nên xếp hạng theo NSE cũng
như theo RMSE. Các biến thể khác ở E1 và E3 dùng lại cấu hình đã chọn (`exp_task1.py`).

**Hiệu chỉnh smearing khi đổi ngược từ log.** Mô hình học giá trị trung bình trong không gian log.
Đổi thẳng về µg/m³ bằng $\exp(\cdot) - 1$ cho giá trị thấp hơn trung bình thật, vì
$\mathbb{E}[e^{z}] \ge e^{\mathbb{E}[z]}$. Nhóm dùng ước lượng smearing của Duan:

$$\hat y_\text{µg/m³} = \hat s \cdot \exp(\hat z) - 1, \qquad \hat s = \frac{1}{n} \sum_{j \in \text{train}} \exp(r_j),$$

với $\hat z$ là dự báo log1p, $r_j$ là phần dư log1p trên **train** (đúng luật S2), tính riêng cho
từng bước dự báo và từng lần chạy. Phép này là biến đổi tuyến tính của dự báo nên không đổi R².

Lý do chọn: chạy thử trên validation (Task 1, 6 giờ) cho thấy cả hai loại mô hình đều **dự báo thấp**,
nhất là ở đợt ô nhiễm cao. Nhóm thử hai cách sửa (`exp_bias.py`): smearing, và trừ mức trung bình
log-PM2.5 của từng cửa sổ khỏi kênh PM2.5 và đích rồi cộng lại sau ("window level"). LSTM 64 unit,
23 đặc trưng, trung bình 3 seed (thí nghiệm này chạy trước E1–E3); bias = trung bình (dự báo − thực
tế), µg/m³:

| Cách sửa | Mô hình | Hệ số $\hat s$ | R² ↑ | NSE ↑ | MAE ↓ | RMSE ↓ | Bias (gần 0 là tốt) | Bias khi thực tế > 75 (gần 0 là tốt) |
|---|---|---|---|---|---|---|---|---|
| Không sửa | Tuyến tính | 1,00 | 0,48 | 0,45 | 15,75 | 23,78 | −5,17 | −30,99 |
| Smearing | Tuyến tính | 1,05 | 0,48 | 0,46 | 15,66 | 23,49 | −2,55 | −26,94 |
| Window level | Tuyến tính | 1,00 | 0,47 | 0,45 | 15,72 | 23,70 | −3,03 | −27,65 |
| Cả hai | Tuyến tính | 1,05 | 0,47 | 0,45 | 15,93 | 23,74 | −0,22 | −23,30 |
| Không sửa | LSTM | 1,00 | 0,51 | 0,37 | 16,76 | 25,41 | −10,94 | −42,88 |
| **Smearing** | LSTM | 1,06 | **0,51** | 0,43 | **15,94** | 24,20 | −8,27 | −38,92 |
| Window level | LSTM | 1,00 | 0,46 | 0,44 | 16,21 | 23,85 | −2,69 | −29,97 |
| Cả hai | LSTM | 1,06 | 0,46 | 0,44 | 16,59 | 23,89 | +0,63 | −25,02 |

Quyết định: **dùng smearing cho mọi mô hình học trong không gian log** (kể cả hồi quy tuyến tính).
Smearing cho MAE thấp nhất của LSTM (16,76 → 15,94) và giữ nguyên R² (0,51). Window level giảm bias
trung bình nhiều hơn (−10,94 → −2,69) nhưng làm R² giảm (0,51 → 0,46); kết hợp cả hai thì bias gần 0
nhưng MAE tăng lên 16,59. Window level được giữ làm phương án; việc so lại hai cách trên mô hình đã
tinh chỉnh ở E1 (`FEATURE_RULES.md` F12) chưa làm. Hai điểm vẫn còn: LSTM chưa tinh chỉnh vẫn thua
hồi quy tuyến tính trên validation (MAE 15,94 so với 15,66), và **đợt ô nhiễm cao vẫn bị dự báo thấp
25–39 µg/m³ với mọi cách sửa**. Phân tích sai số của mô hình chính xác nhận điều này (bias −32,8 µg/m³
khi thực tế > 75).

---

## Đánh giá Task 1

Báo cáo đủ bốn chỉ số theo công thức ở slide chương 2.1, tính trên **µg/m³** sau khi đổi ngược
(có smearing) cho mọi mô hình và mốc (`metrics.py`). Với $o_i$ là giá trị thực tế, $p_i$ là dự báo,
$\bar o$, $\bar p$ là trung bình, $n$ là số mẫu:

$$\text{NSE} = 1 - \frac{\sum_{i=1}^{n} (o_i - p_i)^2}{\sum_{i=1}^{n} (o_i - \bar o)^2}, \qquad
R^2 = \left[ \frac{\sum_{i=1}^{n} (o_i - \bar o)(p_i - \bar p)}{\sqrt{\sum_{i=1}^{n} (o_i - \bar o)^2 \sum_{i=1}^{n} (p_i - \bar p)^2}} \right]^2$$

$$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |o_i - p_i|, \qquad \text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (o_i - p_i)^2}$$

| Chỉ số | Khoảng giá trị | Đọc thế nào |
|---|---|---|
| R² ↑ | 0 đến 1 | Dự báo lên xuống cùng nhịp với thực tế đến đâu. Không bắt được sai lệch hệ thống |
| NSE ↑ | âm vô cùng đến 1 | So với cách luôn đoán bằng trung bình: 1 là hoàn hảo, 0 là ngang đoán trung bình, âm là tệ hơn |
| MAE ↓ | từ 0, µg/m³ | Trung bình mỗi lần dự báo sai bao nhiêu |
| RMSE ↓ | từ MAE trở lên, µg/m³ | Phạt nặng sai số lớn, quan trọng ở đợt ô nhiễm cao |

**Lưu ý về scikit-learn.** Hàm `r2_score` của scikit-learn tính **NSE** (1 − SSE/SST), không phải R²
theo slide. Nhóm tự viết R² là bình phương hệ số tương quan Pearson (`np.corrcoef`). `test_metrics.py`
kiểm tra rằng `r2_score` trùng với NSE và khác R² của nhóm, và rằng khi dự báo luôn cao hơn thực tế
10 µg/m³ thì R² vẫn bằng 1 còn NSE giảm. Chênh lệch thấy rõ ở bảng mốc:
persistence trên test có R² 0,22 nhưng NSE −0,06.

Task 1 chỉ có một bước dự báo, nên không cần phân biệt chỉ số theo từng bước và chỉ số gộp như Task 2.
Mọi bảng mô hình sâu ghi trung bình ± độ lệch chuẩn qua 3 seed. Phân tích sai số dùng thêm bias
(trung bình dự báo − thực tế) và MAE theo giờ trong ngày, theo tháng, và trên các bước PM2.5 > 75 µg/m³.

---

## Kết quả Task 1

> Số lấy từ `results/task1_e2.csv`, `task1_e1.csv`, `task1_e3.csv` (tạo bởi `python exp_task1.py collect`)
> và `A1_task1_3h.ipynb`. Mô hình sâu: trung bình ± độ lệch chuẩn qua 3 seed. Validation dùng cho dừng
> sớm và cho mọi lựa chọn nên điểm validation hơi lạc quan; test là phép so sánh sạch.

### E2 – Dò siêu tham số (LSTM + Attention, validation, 23 đặc trưng)

Câu hỏi (proposal 6.4): **Cần nhìn lại bao xa?** Thêm: cần bao nhiêu unit, 1 hay 2 lớp?

| Cửa sổ L | Unit | Lớp | NSE ↑ (seed 0) | MAE ↓ (seed 0) | NSE ↑ 3 seed |
|---|---|---|---|---|---|
| **16** | **128** | **1** | **0,470** | **15,54** | **0,444 ± 0,023** |
| 8 | 128 | 2 | 0,442 | 16,04 | 0,431 ± 0,009 |
| 16 | 128 | 2 | 0,439 | 16,00 | 0,437 ± 0,012 |
| 16 | 32 | 1 | 0,438 | 15,91 | – |
| 16 | 64 | 1 | 0,416 | 16,04 | – |
| 24 | 32 | 1 | 0,411 | 16,27 | – |
| 8 | 32 | 1 | 0,399 | 16,38 | – |
| 16 | 64 | 2 | 0,398 | 16,31 | – |
| 8 | 128 | 1 | 0,398 | 16,54 | – |
| 8 | 64 | 1 | 0,392 | 16,61 | – |
| 8 | 64 | 2 | 0,376 | 16,69 | – |
| 24 | 64 | 1 | 0,374 | 16,80 | – |
| 24 | 128 | 2 | 0,368 | 17,05 | – |
| 24 | 128 | 1 | 0,368 | 16,93 | – |
| 8 | 32 | 2 | 0,353 | 17,01 | – |
| 24 | 64 | 2 | 0,336 | 17,39 | – |
| 24 | 32 | 2 | 0,321 | 17,35 | – |
| 16 | 32 | 2 | 0,315 | 17,48 | – |

MAE tính bằng µg/m³. Cấu hình chọn: **L = 16 bước (48 giờ), 128 unit, 1 lớp.**

- Cửa sổ 16 bước tốt nhất; cửa sổ 24 bước (72 giờ) kém hơn ở mọi cỡ mô hình (NSE seed 0 tối đa 0,411).
  Lớp thứ hai không giúp.
- Ba cấu hình đầu cách nhau 0,03 NSE ở seed 0, nhỏ hơn độ dao động giữa các seed (độ lệch chuẩn tới
  0,023), nên được chạy lại với 3 seed. L16/u128/l1 vẫn đứng đầu (0,444), nhưng khoảng cách với hai
  cấu hình kia (0,437; 0,431) vẫn nằm trong nhiễu seed: lựa chọn hợp lý nhưng không chắc chắn.

### E1 – So sánh 3 mốc và 6 biến thể (21 đặc trưng, validation + test, 3 seed)

Câu hỏi (proposal 6.4): **Mô hình sâu có thắng persistence không? Attention giúp bao nhiêu?**
Thêm (vì hồi quy tuyến tính là mốc mạnh nhất, mục 3.2): mô hình sâu có thắng hồi quy tuyến tính không?

| Mô hình | NSE val ↑ | MAE val ↓ | R² test ↑ | NSE test ↑ | MAE test ↓ | RMSE test ↓ |
|---|---|---|---|---|---|---|
| Persistence | 0,097 | 21,03 | 0,222 | −0,058 | 21,49 | 31,82 |
| Cùng giờ hôm trước | 0,057 | 21,57 | 0,351 | 0,186 | 19,21 | 27,91 |
| Hồi quy tuyến tính | 0,496 | 15,21 | 0,504 | 0,495 | 14,95 | 21,99 |
| SimpleRNN | 0,493 ± 0,017 | 15,80 ± 0,29 | 0,468 ± 0,023 | 0,460 ± 0,023 | 15,60 ± 0,34 | 22,72 ± 0,49 |
| GRU | 0,553 ± 0,005 | 14,52 ± 0,08 | 0,531 ± 0,010 | 0,509 ± 0,012 | 14,49 ± 0,14 | 21,68 ± 0,26 |
| LSTM | 0,512 ± 0,013 | 15,04 ± 0,26 | 0,493 ± 0,003 | 0,460 ± 0,005 | 15,44 ± 0,09 | 22,72 ± 0,10 |
| LSTM 2 lớp | 0,499 ± 0,005 | 15,31 ± 0,13 | 0,486 ± 0,013 | 0,451 ± 0,016 | 15,58 ± 0,18 | 22,92 ± 0,33 |
| LSTM + Attention | 0,502 ± 0,007 | 15,17 ± 0,11 | 0,488 ± 0,008 | 0,446 ± 0,008 | 15,51 ± 0,05 | 23,02 ± 0,16 |
| **GRU + Attention** | **0,561 ± 0,014** | **14,34 ± 0,17** | **0,549 ± 0,010** | **0,524 ± 0,007** | **14,30 ± 0,17** | **21,34 ± 0,15** |

MAE, RMSE tính bằng µg/m³.

![Task 1, E1: MAE và NSE trên test](../figures/task1/01_e1_test_metrics.png)

*Hình: MAE và NSE trên test, t + 2 (6 giờ). Xám: mốc; xanh đậm: mô hình chính; thanh sai số: độ lệch
chuẩn qua 3 seed.*

- **Mọi mô hình học đều thắng xa hai mốc đơn giản:** MAE test 14,30–15,60 so với 19,21 (cùng giờ hôm
  trước) và 21,49 µg/m³ (persistence).
- **Hồi quy tuyến tính là mốc mạnh:** chỉ hai mô hình GRU thắng nó trên test. GRU + Attention đạt NSE
  0,524 ± 0,007, MAE 14,30 ± 0,17 (tuyến tính: 0,495 / 14,95), tức MAE giảm khoảng 0,65 µg/m³ (4 %).
  SimpleRNN, LSTM, LSTM 2 lớp và LSTM + Attention không thắng hồi quy tuyến tính trên test.
- **GRU thắng LSTM** cả trên validation và test (NSE test 0,509 so với 0,460). Một giải thích có thể là
  GRU ít tham số hơn trong khi chỉ có khoảng 7.000 cửa sổ train; giả thuyết này chưa được kiểm tra.
- **Tác dụng của attention nhỏ và không nhất quán:** thêm 0,008 NSE validation / 0,015 NSE test cho GRU,
  nhưng bớt 0,010 / 0,014 cho LSTM; cả hai mức thay đổi chỉ khoảng 1–2 độ lệch chuẩn giữa các seed.
  Phần lớn lợi thế của mô hình chính đến từ bộ mã hóa GRU, không phải từ attention.

### E3 – Đóng góp của đặc trưng (validation + test, 3 seed)

Câu hỏi (proposal 6.4): **Khí tượng đóng góp bao nhiêu?** Thêm: có nên bỏ `dust` và `pm10`? Chạy trên
mô hình chính GRU + Attention, LSTM + Attention (mô hình chính trong proposal) và hồi quy tuyến tính.

| Mô hình | Bộ đặc trưng | NSE val ↑ | NSE test ↑ | MAE test ↓ | RMSE test ↓ |
|---|---|---|---|---|---|
| **GRU + Attention** | 21 (mặc định) | **0,561 ± 0,014** | **0,524 ± 0,007** | **14,30 ± 0,17** | **21,34 ± 0,15** |
| GRU + Attention | đủ 23 (proposal) | 0,510 ± 0,005 | 0,503 ± 0,012 | 14,58 ± 0,12 | 21,79 ± 0,25 |
| GRU + Attention | 21 bỏ khí tượng (12) | 0,537 ± 0,002 | 0,475 ± 0,016 | 15,42 ± 0,11 | 22,40 ± 0,34 |
| LSTM + Attention | 21 (mặc định) | 0,502 ± 0,007 | 0,446 ± 0,008 | 15,51 ± 0,05 | 23,02 ± 0,16 |
| LSTM + Attention | đủ 23 (proposal) | 0,444 ± 0,023 | 0,414 ± 0,001 | 15,73 ± 0,08 | 23,67 ± 0,03 |
| LSTM + Attention | 21 bỏ khí tượng (12) | 0,480 ± 0,014 | 0,416 ± 0,008 | 16,12 ± 0,20 | 23,64 ± 0,16 |
| Hồi quy tuyến tính | 21 (mặc định) | 0,496 | 0,495 | 14,95 | 21,99 |
| Hồi quy tuyến tính | đủ 23 (proposal) | 0,460 | 0,488 | 15,11 | 22,12 |
| Hồi quy tuyến tính | 21 bỏ khí tượng (12) | 0,469 | 0,475 | 15,30 | 22,41 |

- **Bỏ `dust` và `pm10` giúp cả ba mô hình.** Quyết định này dựa trên validation (lần chạy E3 đầu,
  LSTM + Attention 0,444 → 0,502, tuyến tính 0,460 → 0,496); test sau đó xác nhận (GRU + Attention
  0,503 → 0,524).
- **Khí tượng có đóng góp:** bỏ 9 biến khí tượng làm NSE test của mô hình chính giảm từ 0,524 xuống
  0,475 và MAE tăng từ 14,30 lên 15,42 µg/m³ (+1,12). Trên validation mức giảm nhỏ hơn (0,561 → 0,537).

### Trọng số attention

Mô hình chính, seed 0 (MAE test 14,45, bias −4,25 µg/m³), trung bình $\alpha$ trên 3.166 cửa sổ test.

![Trọng số attention theo độ trễ](../figures/task1/02_attention_by_lag.png)

*Hình: trung bình $\alpha$ theo số bước trước thời điểm gốc t; đường xám là mức đều 1/16. Cam: cửa sổ
có đích > 75 µg/m³ (n = 534); xanh: còn lại (n = 2.632).*

- Tính trung bình, $\alpha$ gần đều: 0,057–0,076 mỗi bước so với 1/16 = 0,0625. Mô hình rải sự chú ý
  trên cả cửa sổ chứ không chọn một bước.
- Với đích ô nhiễm cao (> 75 µg/m³) mẫu hình rõ hơn: trọng số dồn vào bước mới nhất (trễ 0:
  $\alpha \approx 0{,}097$) và trễ 6–7 (18–21 giờ trước, tức gần cùng giờ với đích nhưng hôm trước),
  và ít hơn ở trễ 10–11 (30–33 giờ trước). Điều này khớp với EDA: tự tương quan tăng lại ở 24 giờ.
  Bước cũ nhất (trễ 15) cũng nhận trọng số trên mức đều ở cả hai nhóm (0,073–0,076); lý do chưa kiểm
  tra. Đây là mẫu hình trung bình, không phải bằng chứng về cơ chế nhân quả.

![Ví dụ trọng số attention](../figures/task1/03_attention_examples.png)

### Phân tích sai số

![Sai số theo mức PM2.5, giờ và tháng](../figures/task1/04_errors.png)

![Một đoạn mùa đông trên test](../figures/task1/05_winter_example.png)

- **Đỉnh bị dự báo thấp, mức thấp bị dự báo cao:** bias −32,8 µg/m³ (MAE 35,8) khi thực tế > 75, và
  +8,4 khi thực tế ≤ 25. Đây là điều có thể đoán trước với mô hình học bằng MSE, vốn kéo dự báo về
  trung bình; smearing giảm được nhưng không xóa được.
- **Đích buổi tối và đêm khó nhất:** MAE 17–20 µg/m³ cho 19:00–01:00 giờ Hà Nội, so với 8–12 cho
  10:00–16:00, đúng lúc chu kỳ ngày tăng dốc lên đỉnh tối.
- Sai số theo tháng cao nhất ở tháng 4, 8 và 9 của năm test.

### Nhận xét

- **Giới hạn:** chỉ một năm test (10/2025–10/2026); PM2.5 là đầu ra mô hình CAMS cho một ô khoảng 45 km,
  không phải số đo trạm; E2 được dò trên 23 đặc trưng trước khi đổi sang 21; chênh lệch giữa mô hình
  sâu tốt nhất và hồi quy tuyến tính nhỏ (MAE 0,65 µg/m³) so với sai số trên đợt ô nhiễm cao.
- **Mang sang Task 2:** 21 đặc trưng, cửa sổ 16 bước, smearing, và kết quả GRU thắng LSTM ở đây, đáng
  thử làm bộ mã hóa cho Seq2Seq.

---

## Những điểm thay đổi so với proposal

| # | Proposal viết | Thực tế / thay đổi | Bằng chứng |
|---|---|---|---|
| 1 | Mục 2.1 và 8.2: bước 3 giờ vì CAMS Global chỉ có bản ghi gốc 3 giờ một lần; các giờ giữa là số nội suy, dùng sẽ "nhìn trộm" tương lai | Các giờ giữa là số gốc của CAMS, không phải nội suy. Vẫn giữ bước 3 giờ: đây là tập con hợp lệ của số liệu thật, nhưng lý do chống rò rỉ không còn đúng. Câu hỏi 8.2 cho cô cần đổi lý do; câu trả lời của cô chưa có | Mã nguồn Open-Meteo (`dtSeconds = 3600`, `CamsDomain.swift`); chỉ 4,6 % giờ giữa khớp nội suy thẳng, 4–6 % mỗi năm 2022–2026 (`tools/eda_findings.md`; `DATA_DICTIONARY.md` mục 6.3; PLAN D2) |
| 2 | Mục 3.3: phác thảo Keras `AdditiveAttention()([query, H])` | Lớp này một mình chỉ học $v$, không khớp công thức $v^\top \tanh(W h_i + U h_{16})$. Code thêm $W$, $U$ là hai lớp Dense không bias | Với 32 unit: phác thảo chỉ thêm 64 tham số so với LSTM; có $W$, $U$ thì thêm 2.048, tổng 9.313 (`models_task1.py`, PLAN nhật ký 24/11) |
| 3 | Mục 3.2: persistence là "mốc khó thắng nhất" ở dự báo ngắn hạn | Ở 6 giờ, hồi quy tuyến tính thắng cả hai mốc đơn giản; "cùng giờ hôm trước" thắng persistence trên test nhưng không trên validation. Mốc cần thắng là hồi quy tuyến tính | Test: persistence MAE 21,49, NSE −0,06; cùng giờ hôm trước 19,21 / 0,19; tuyến tính 15,11 / 0,49. Validation: persistence 21,03, cùng giờ hôm trước 21,57 (`results/baselines.csv`) |
| 4 | Mục 2.1: một ô lưới phủ trung tâm Hà Nội, tọa độ 21,03° B, 105,85° Đ | CAMS và ERA5 trả về hai ô khác nhau: 21,0° B, 105,9° Đ (CAMS) và 21,0° B, 105,75° Đ (ERA5) | `data/meta.json`, `DATA_DICTIONARY.md` mục 1 |
| 5 | Mục 7.1: bốn thành viên chia việc theo task (dữ liệu; Task 1; Task 2; Task 3) | Task 1–2 do một cặp làm, Task 3 do cặp còn lại. Trong cặp: P1 (Lam) làm dữ liệu, mốc, Task 1; P2 ({{TEN_P2}}) làm Task 2 và tab 1 của demo; cả hai cùng làm báo cáo, slide, chạy cuối. Việc hỏi cô mỗi cặp có giữ đủ phạm vi thí nghiệm không vẫn chưa có trả lời | `PLAN.md` (phần đầu, mục A2) |
| 6 | Mục 2.1: số liệu CAMS "3 giờ một bản ghi" | API trả về số theo giờ; bảng nguồn của Open-Meteo ghi "3-Hourly" có vẻ đã cũ (cách lưu số liệu 2022 lúc đầu chưa xác minh) | `DATA_DICTIONARY.md` mục 6.3 |
| 7 | Mục 3.1 bước 5: train khoảng 7.070, validation khoảng 2.180, test khoảng 3.170 bước | Đúng là 7.048 / 2.184 / 3.168 bước; số cửa sổ Task 1 là 7.031 / 2.182 / 3.166. Dữ liệu bắt đầu 04/08/2022 00:00 UTC | `DATA_DICTIONARY.md` mục 1; PLAN nhật ký 24/11 (`python test_data.py`) |
| 8 | Mục 3.1 bước 4: chỉ biến đổi log cho đích | Kênh PM2.5 ở đầu vào cũng dùng log1p, cùng thang với đích (cần cho decoder Task 2) | `data.add_features`; PLAN nhật ký 24/11 |
| 9 | Mục 3.4: không nói về cách đổi ngược từ log | Thêm hiệu chỉnh smearing (Duan) cho mọi mô hình học trong không gian log, vì mô hình dự báo thấp | LSTM validation: MAE 16,76 → 15,94, NSE 0,37 → 0,43, R² 0,51 không đổi (`results/bias_fixes.csv`, `exp_bias.py`) |
| 10 | Mục 3.1 bước 3: đổi gió thành u, v, không nói quy ước dấu | Dùng quy ước khí tượng (hướng gió thổi từ): $u = -s\sin\theta$, $v = -s\cos\theta$ | `FEATURE_RULES.md` F2; `check_inverse_and_wind` |
| 11 | Mục 6.4: E2 chỉ ghi "cửa sổ 8, 16, 24 bước"; mục 3.4 ghi thêm unit và số lớp | E2 dò lưới đủ 18 cấu hình (cửa sổ × unit × lớp) trên LSTM + Attention, 1 seed; ba cấu hình đầu chạy lại với 3 seed vì cách nhau ít hơn nhiễu seed, chọn theo NSE validation trung bình. Các biến thể khác dùng lại cấu hình đã chọn (L = 16, 128 unit, 1 lớp) | `exp_task1.py`; `results/task1_e2.csv`; PLAN T1.3 |
| 12 | Mục 3.1 bước 3: 23 đặc trưng; mục 6.4: E3 chỉ có và không có biến khí tượng | **Mặc định dùng 21 đặc trưng** (bỏ `dust`, `pm10`), quyết định trên validation ở lần chạy E3 đầu. E3 so sánh 21 / đủ 23 / 21 bỏ khí tượng trên GRU + Attention, LSTM + Attention và hồi quy tuyến tính | Validation: LSTM + Attention 0,444 → 0,502, tuyến tính 0,460 → 0,496 (`results/task1_e3.csv`); EDA: `dust` bằng 0 ở 80 % số bước, `pm10` ρ = 0,99 |
| 13 | Mục 3.3: năm biến thể, mô hình chính LSTM + Attention | **Thêm GRU + Attention; mô hình chính là GRU + Attention.** Quy tắc đặt trước khi xem kết quả biến thể mới: chọn biến thể có attention có NSE validation trung bình 3 seed cao nhất | Validation: GRU + Attention 0,561, LSTM + Attention 0,502. Test: 0,524 / 14,30 so với 0,446 / 15,51 (`results/task1_e1.csv`, `exp_task1.main_model`) |

---

## Nguồn số liệu

| Nhóm số liệu | File nguồn |
|---|---|
| Điểm yêu cầu, ô lưới trả về, ngày tải, khoảng thời gian, 12.400 dòng | `data/meta.json`, `DATA_DICTIONARY.md` mục 1, `PLAN.md` nhật ký 24/11 |
| Định nghĩa biến, đơn vị, cách lấy giá trị 3 giờ, lưới 0,4° / 0,25°, ghi nguồn, giấy phép | `DATA_DICTIONARY.md` mục 2, 4, 5 |
| Bằng chứng số theo giờ là số gốc (4,6 %, 4–6 %, 2,7 µg/m³, `dtSeconds = 3600`) | `tools/eda_findings.md`, `DATA_DICTIONARY.md` mục 6.3, `PLAN.md` D2 |
| Thống kê EDA (trung bình, trung vị, max, skew, chu kỳ ngày/tuần/mùa, ACF, tương quan, gió, mưa, dịch mức) | `tools/eda_findings.md` (`eda.ipynb` mục 7), `DATA_DICTIONARY.md` mục 6.5 |
| Mốc chia tập, số bước mỗi tập | `data.py` (`SPLITS`), `DATA_DICTIONARY.md` mục 1 |
| Số cửa sổ Task 1 (7.031 / 2.182 / 3.166), 9 phép kiểm tra | `PLAN.md` nhật ký 24/11, `test_data.py` |
| 23 đặc trưng, công thức gió và thời gian, điền ≤ 2 bước | `data.py`, `DATA_DICTIONARY.md` mục 3, `FEATURE_RULES.md` |
| Luật chống rò rỉ S1–S11 | `FEATURE_RULES.md`, `test_data.py` |
| Chỉ số mốc Task 1 (val, test) và persistence 3 giờ (NSE 0,54, MAE 13,22) | `results/baselines.csv` |
| Hệ số smearing, bảng sửa bias | `results/bias_fixes.csv` (trung bình 3 seed tính từ file), `PLAN.md` nhật ký 24/11 |
| Siêu tham số huấn luyện (Adam 0,001, batch 64, 100 epoch, patience 10, 3 seed) | `train.py`, proposal mục 3.4 |
| Lưới E2 (18 cấu hình), tiêu chí chọn, bộ đặc trưng E3 | `exp_task1.py`, proposal mục 3.4 và 6.4 |
| Bảng E2, E1, E3 | `results/task1_e2.csv`, `task1_e1.csv`, `task1_e3.csv` (`python exp_task1.py collect`) |
| Hình Task 1, attention, phân tích sai số, MAE/bias seed 0 | `A1_task1_3h.ipynb` (tạo bởi `python tools/build_task1.py`), `figures/task1/`, `tools/task1_findings.md` |
| Hệ số smearing của hồi quy tuyến tính trên 21 đặc trưng (1,054), số cửa sổ | `baselines.LinearBaseline`, `data.load_dataset` (chạy ngày 25/11/2026) |
| Phiên bản thư viện | `requirements.txt` (ghi chú phiên bản đã kiểm tra) |
| Số tham số attention (+64, +2.048, 9.313) | `PLAN.md` nhật ký 24/11, `models_task1.py` |
| Công thức bốn chỉ số, lưu ý `r2_score` | proposal mục 6.1, `metrics.py`, `test_metrics.py` |
| Câu hỏi E1–E3 | proposal mục 6.4 |
