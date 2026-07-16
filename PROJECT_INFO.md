
## VAI TRÒ & MỤC TIÊU

Bạn là kỹ sư ML. Tôi có một codebase pilot Federated Learning (softmax regression trên N-BaIoT, 2 thiết bị) và cần **mở rộng nó thành một khung thí nghiệm đối kháng trên 9 thiết bị** để đánh giá một cơ chế trust score chống tấn công poisoning. Giữ nguyên kiến trúc và phong cách code hiện có; **sửa/mở rộng**, không viết lại từ đầu. Ưu tiên: đúng khoa học, chạy được, tái lập được (seed cố định), và có công tắc cấu hình để bật/tắt từng thành phần (phục vụ ablation).

Mô hình dữ liệu và mô hình học **giữ nguyên**: softmax regression, `Δ` (vector cập nhật) là **232 chiều** (weights 115×2 = 230 + bias 2). Không đổi sang sigmoid.

---

## PHẦN A — BỐI CẢNH CODEBASE HIỆN TẠI

- `model.py`: `SoftmaxRegressor`, `flattened_delta()` → Δ 232 chiều. **Giữ nguyên.**
- `data_loader.py`: `DataRepository` chỉ parse **2 thiết bị** và 7 nhãn; có `pooled_scaler()` (scaler chung — GIỮ), split 70/15/15 stratified seed cố định (GIỮ).
- `security.py`: `compute_trust_score(val_loss, delta_norm, cosine_to_mean)` = tích 3 thừa số; `zero_trust_admission()`; `AuditChain` (hash-chain SHA-256 — GIỮ, sẽ mở rộng).
- `federated.py`: `ExperimentRunner` chạy centralized / local-only / cross-device / fedavg / trust_fed.
- `evaluation.py`: `compute_metrics` (binary → F1 binary; multiclass → macro).
- `plotting.py`, `excel_export.py`: xuất hình và Excel.
- `utils.py`: seed, `stable_softmax`, `l2_norm`.

**Những gì pilot làm ĐÚNG — GIỮ NGUYÊN:** pooled scaler, hash-chain audit, split 70/15/15 stratified, cấu trúc SoftmaxRegressor/flattened_delta.

---

## PHẦN B — ĐẶC TẢ KHOA HỌC (điều cần xây)

### B1. Dữ liệu: 9 thiết bị N-BaIoT
Mỗi thiết bị 20.000 mẫu (10k benign + 10k malicious), đã chuẩn bị sẵn. **Viết lại `_parse_metadata`** trong `data_loader.py` để nhận đủ 9 thiết bị và đủ loại tấn công:
```
9 thiết bị: Danmini_Doorbell, Ecobee_Thermostat, Ennio_Doorbell,
Philips_B120N10_Baby_Monitor, Provision_PT_737E_Security_Camera,
Provision_PT_838_Security_Camera, Samsung_SNH_1011_N_Webcam,
SimpleHome_XCS7_1002_WHT, SimpleHome_XCS7_1003_WHT
Nhãn: benign + {gafgyt_scan, gafgyt_tcp, gafgyt_udp, gafgyt_combo, gafgyt_junk,
mirai_ack, mirai_scan, mirai_syn, mirai_udp, mirai_udpplain}
Lưu ý: Ennio_Doorbell và Samsung_SNH_1011_N_Webcam CHỈ có tấn công Gafgyt (không có Mirai).
```
Cho phép suy device+label từ tên file hoặc từ cột có sẵn trong CSV. Đừng hardcode 2 thiết bị.

Bài toán: **binary** (benign vs malicious). Giữ khả năng multiclass nhưng mặc định chạy binary.

### B2. Năm kịch bản thí nghiệm
| Kịch bản | Quy tắc tổng hợp | Tấn công |
|---|---|---|
| **S1** | 4 chế độ con: centralized / local-only / fedavg / trust (đầy đủ) | KHÔNG |
| **S2** | FedAvg thuần: `θ += mean(Δ_k)` | CÓ |
| **S2m** | Coordinate-wise median: `θ += coord_median(Δ_k)` | CÓ |
| **S3** | Cơ chế trust với 3 công tắc TẮT | CÓ |
| **S4** | Cơ chế trust ĐẦY ĐỦ | CÓ |

### B3. Tấn công: label flipping theo tỷ lệ ρ
```python
# CHỈ áp dụng cho TẬP TRAIN của client độc. Val và test giữ nhãn đúng.
def flip_labels(y_train, rho, seed):
    rng = np.random.default_rng(seed)
    mask = rng.random(len(y_train)) < rho
    y_out = y_train.copy()
    y_out[mask] = 1 - y_out[mask]   # nhị phân
    return y_out
```
- Quét `ρ ∈ {0.2, 0.3, 0.4, 0.5, 0.7, 1.0}` (config-driven).
- Client độc: danh tính **cố định qua các vòng và qua các seed**, lấy từ config.
- **Ecobee_Thermostat KHÔNG BAO GIỜ là client độc** — validate trong code, raise lỗi nếu config đặt Ecobee vào danh sách độc.
- Client độc train bình thường trên nhãn đã đảo rồi gửi Δ như client thường (black-box).

### B4. Cơ chế trust score (S4) — công thức chính xác
Mỗi vòng r, server nhận 9 `Δ_k` và `n_k`. Tính:
```
# CT1 — tham chiếu robust:
Δ̃      = coordinate_wise_median({Δ_k})       # median TỪNG tọa độ (232 phép median độc lập)
med_norm = median({‖Δ_k‖ : k})                # median của các NORM (KHÁC norm của median!)

for k in range(9):
    a_k = max(0, cos(Δ_k, Δ̃))                                    # đồng hướng, cắt âm về 0
    m_k = exp(-abs(‖Δ_k‖ - med_norm) / (med_norm + eps))         # độ đều norm, scale-free
    s_k = a_k * m_k                                               # PHÉP NHÂN (veto)

    # CT3 — bộ nhớ:
    T_k = beta * T_k_prev + (1-beta) * s_k                        # EMA
    viol_k = (cos(Δ_k, Δ̃) < 0) OR (‖Δ_k‖ > gamma * med_norm)
    window_k.append(viol_k)          # deque maxlen = W
    strike_k = sum(window_k)
    flagged_k = (strike_k >= W_neg)
    if flagged_k:
        audit_chain.append(H(Δ_k), round=r, client=k, reason=...)  # forensic

    u_k = 1 if (admitted_k AND not flagged_k AND T_k >= tau_T) else 0

# tổng hợp trust-aware:
w_k  = u_k * n_k * (eps_w + T_k)
π_k  = w_k / Σ_j w_j
θ   += Σ_k π_k * Δ_k
```

### B5. Ba công tắc ablation (điều khiển S3, S4, và biến thể)
```
reference:              "median" (CT1 bật) | "mean" (CT1 tắt → Δ̃, med_norm dùng mean)
use_self_reported_loss: false (verifiable-only bật) | true (tắt → nhân thêm v_k)
                        v_k = 1/(1+val_loss_k), val_loss client tự tính trên val set 15%
use_memory:             true (CT3 bật: EMA+strike) | false (tắt → T_k = s_k mỗi vòng, không strike)
```
Ánh xạ kịch bản → cấu hình:
```
S4              : reference=median,  use_self_reported_loss=false, use_memory=true
S3              : reference=mean,    use_self_reported_loss=true,  use_memory=false
S4_minus_CT1    : reference=mean,    use_self_reported_loss=false, use_memory=true
S4_minus_verif  : reference=median,  use_self_reported_loss=true,  use_memory=true
S4_minus_CT3    : reference=median,  use_self_reported_loss=false, use_memory=false
```

### B6. Sửa admission (QUAN TRỌNG — nếu không sẽ giết Ecobee oan)
`zero_trust_admission` hiện dùng `max_delta_norm` **tuyệt đối** → Ecobee (norm to do khan dữ liệu) bị loại thẳng trước khi trust được tính. **Đổi cổng norm thành scale-free**:
```
reject nếu ‖Δ_k‖ > norm_gate_multiplier * med_norm   (thay cho max_delta_norm tuyệt đối)
```
với `norm_gate_multiplier` (ví dụ 3.0) lấy từ config. Giữ cổng `min_client_train_samples`. Bỏ hoặc nới cổng `min_trust_score` (để trust-weighting và τ_T lo việc lọc, tránh loại cứng).

---

## PHẦN C — SỬA TỪNG FILE

**`data_loader.py`**
- Viết lại `_parse_metadata` cho 9 thiết bị + 10 loại tấn công (B1).
- Thêm cơ chế đánh dấu client độc & đảo nhãn train: hàm áp `flip_labels` lên train của thiết bị nằm trong `config["attack"]["malicious_clients"]`, với ρ từ config. **Chỉ train**, không val/test.
- Validate: raise nếu Ecobee nằm trong danh sách độc.
- Giữ `pooled_scaler`, `build_device_splits`, split 70/15/15.

**`model.py`** — giữ nguyên. (Δ 232 chiều đã đúng.)

**`security.py`**
- Thêm `coordinate_wise_median(list_of_deltas) -> np.ndarray`.
- **Thay** `compute_trust_score` bằng cơ chế mới (B4) điều khiển bởi 3 công tắc (B5). Không xóa hàm cũ nếu tiện cho ablation `use_self_reported_loss=true`, nhưng đường mặc định là công thức mới.
- Thêm trạng thái duy trì qua vòng: `T_k` (EMA) và `window_k` (deque strike) cho mỗi client — dùng một class `TrustState` hoặc dict giữ giữa các vòng.
- Sửa `zero_trust_admission` → cổng norm scale-free (B6).
- **Mở rộng** `AuditChain.append` / thêm method để ghi sự kiện flag kèm `H(Δ_k)`, số vòng, client, lý do (forensic). Giữ hash-chain SHA-256 hiện có.
- Mở rộng `ClientSecurityRecord`: thêm `a_k`, `m_k`, `s_k`, `strike`, `flagged`, `is_malicious_ground_truth`.

**`federated.py`**
- Refactor `run_federated` để nhận **aggregation mode ∈ {fedavg, median, trust}** và, với `trust`, nhận 3 công tắc.
- `median` mode: `θ += coord_median(Δ_k)` (không trust, không weight).
- `trust` mode: chạy cơ chế B4 với trạng thái EMA/strike duy trì qua vòng.
- Thêm **theo dõi attribution** mỗi vòng: so danh sách client bị flag/reject với ground-truth độc.
- Chạy **đa seed** (config `seeds`), gộp kết quả **mean ± std**.
- Thêm một entry point chạy **experiment grid** (B của file đặc tả — xem PHẦN D).

**`evaluation.py`**
- Mở rộng `compute_metrics` cho binary trả thêm: `f1_malicious` (average='binary', positive=malicious — GIỮ như cũ), `f1_benign`, `f1_macro`. Mục đích: không giấu sau lớp đa số.
- Thêm hàm attribution:
```
attribution_metrics(flagged_per_round, ground_truth_malicious) ->
    precision_r, recall_r (mỗi vòng),
    precision_cum, recall_cum (tích lũy: client tính "phát hiện" nếu TỪNG bị flag),
    time_to_detection[k] (vòng đầu client độc k bị flag),
    false_positive_rate (client lương thiện bị flag / tổng lương thiện; theo dõi riêng Ecobee),
    audit_correctness (tỷ lệ entry audit trỏ đúng client-độc-đang-đánh)
```

**`plotting.py`** (đây là phần "xuất hình" bạn nhắc — mở rộng)
- Giữ các hàm hiện có.
- **`plot_trust_scores`: tô màu 9 đường theo ground-truth** (honest = xanh, malicious = đỏ), **Ecobee tô nét đứt riêng** để soi false-positive.
- **THÊM `plot_rho_boundary`** (đồ thị quan trọng nhất): trục x = ρ; đường 1 = accuracy drop của S2 (sức phá hoại); đường 2 = recall của S4 (khả năng phát hiện). Hai trục y. Đây là kết quả bán được của đề tài.
- THÊM `plot_attribution_curves`: precision/recall theo vòng.
- THÊM `plot_robustness_bars`: accuracy/F1_macro của S1/S2/S2m/S3/S4 cạnh nhau.

**`excel_export.py`** (phần "xuất data kết quả" — mở rộng)
- Giữ style + workbook hiện có.
- Thêm sheet: `attribution_{scenario}` (precision/recall/TTD/FPR theo vòng và tổng hợp), `rho_sweep` (bảng ρ × {accuracy_drop, recall, precision}), `ablation` (5 biến thể × {accuracy, recall, TTD}), `seeds_summary` (mean±std mọi metric).

**`utils.py`** — thêm helper nếu cần (ví dụ `coordinate_wise_median` có thể để đây thay vì security).

---

## PHẦN D — MA TRẬN THÍ NGHIỆM (entry point chạy tự động)

| Nhóm | Kịch bản | ρ | #malicious | seeds | Mục đích |
|---|---|---|---|---|---|
| G0 | S1 (4 chế độ con) | – | 0 | 5 | Chẩn đoán |
| G1 | S1,S2,S2m,S3,S4 | 1.0 | 2 | 5 | Bảng chính |
| G2 | S2, S4 | {0.2,0.3,0.4,0.5,0.7,1.0} | 3 | 5 | Đường biên ρ |
| G3 | S2m, S4 | 1.0 | {1,2,3} | 5 | Mở rộng |
| G4 | S4, S4_minus_CT1, S4_minus_verif, S4_minus_CT3, S3 | 1.0 | 3 | 5 | Ablation |

Client độc gợi ý: `#mal=1→[5]`, `#mal=2→[5,8]`, `#mal=3→[5,8,2]` (chỉ số 0–8; **không dùng chỉ số Ecobee**).

---

## PHẦN E — CẤU HÌNH (đề xuất schema)
```yaml
random_seed: 42
seeds: [0,1,2,3,4]
task: "binary"
model: {federated_rounds: 50, federated_local_epochs: 1, learning_rate: 0.01, batch_size: 64, l2: 0.0}
attack:
  enabled: true
  type: "label_flip"
  rho: 1.0
  malicious_clients: [5, 8, 2]        # index; Ecobee bị cấm
security:
  reference: "median"                 # median | mean
  use_self_reported_loss: false       # verifiable-only
  use_memory: true                    # EMA + strike
  beta: 0.8
  window_W: 5
  strike_W_neg: 3
  gamma: 2.0
  tau_T: 0.3
  eps: 1.0e-6
  eps_w: 0.1
  T_init: 0.5
  min_client_train_samples: 500
  norm_gate_multiplier: 3.0           # scale-free (thay max_delta_norm)
```

---

## PHẦN F — CÁC BẪY TÍNH ĐÚNG/SAI (đọc kỹ, đây là chỗ dễ code sai nhất)

1. **Chỉ đảo nhãn TRAIN của client độc.** Val và test giữ nhãn đúng — nếu đảo test, accuracy vô nghĩa.
2. **Tập test toàn cục luôn SẠCH** (hợp của 15% test 9 thiết bị, nhãn đúng). Đây là tập chấm điểm duy nhất.
3. **S4 KHÔNG dùng val_loss.** Client vẫn có thể tính val_loss cho ablation, nhưng đường mặc định (`use_self_reported_loss=false`) KHÔNG đưa nó vào trust.
4. **`med_norm` = median của các norm, KHÁC `‖Δ̃‖` = norm của vector median.** Đừng nhầm.
5. **Coordinate-wise median = median TỪNG tọa độ** trên 9 vector (232 phép median độc lập), KHÔNG phải chọn 1 vector "ở giữa".
6. **`window_k` và `T_k` là trạng thái duy trì QUA CÁC VÒNG**, không reset mỗi vòng. Khởi tạo `T_k=T_init`, window rỗng.
7. **Ground-truth độc là để CHẤM ĐIỂM attribution, KHÔNG được đưa vào trust score.** Server không "biết" ai độc; nó phải tự suy từ Δ.
8. **Ecobee luôn honest** — validate và raise nếu config vi phạm.
9. **`a_k = max(0, cos)`** — cắt âm về 0 (không dùng `(cos+1)/2`). Với phép nhân, a=0 phủ quyết toàn bộ s_k.
10. **Cổng norm admission phải scale-free** (`> mult * med_norm`), không tuyệt đối — nếu không Ecobee bị loại trước khi trust kịp cứu.
11. **Đa seed: gộp mean±std**, không chỉ chạy 1 seed. Client độc cố định qua seed để so công bằng.
12. **Fallback khi mọi client bị reject**: giữ θ vòng trước (pilot đã làm) — giữ logic này.

---

## PHẦN G — TIÊU CHÍ NGHIỆM THU

- [ ] Chạy được 9 thiết bị, binary, 50 vòng, không lỗi.
- [ ] 5 kịch bản S1–S4 + S2m cho kết quả; S2 (no defense) suy giảm rõ, S4 phục hồi gần S1.
- [ ] Attribution: S4 có precision/recall/TTD; S2m/S2 để trống (không phát hiện ai).
- [ ] **Chẩn đoán G0 trước:** xuất 3 biểu đồ (phân bố cosine, phân bố norm, 9 đường trust khi KHÔNG tấn công) để xem Ecobee có bị phạt oan không.
    - Kết luận: Ecobee không dao động nhiều trong khi Camera 1002 rất thì có dẫn đến bị phạt nhiều dù toàn benign
- [ ] Đồ thị `plot_rho_boundary` (damage vs detection) xuất đúng.
- [ ] Excel có sheet attribution, rho_sweep, ablation, seeds_summary.
- [ ] Audit log ghi sự kiện flag kèm hash, chuỗi hash liên kết đúng.
- [ ] Mọi kết quả tái lập với seed cố định.

---

## PHẦN H — THỨ TỰ TRIỂN KHAI (làm đúng thứ tự này)

1. Mở rộng `data_loader` cho 9 thiết bị + parse nhãn. Kiểm dữ liệu load đúng.
2. Thêm `flip_labels` + đảo nhãn train client độc (config-driven).
3. Thêm `coordinate_wise_median` + aggregation mode `median` (S2m).
4. Viết cơ chế trust mới trong `security.py` (B4) + 3 công tắc (B5) + admission scale-free (B6).
5. Refactor `run_federated` hỗ trợ 3 mode + trạng thái EMA/strike + attribution tracking.
6. Mở rộng `evaluation` (F1_benign/macro + attribution_metrics).
7. **Chạy G0 chẩn đoán S1** → xuất 3 biểu đồ chẩn đoán. DỪNG cho tôi xem trước khi chạy tiếp.
8. Sau khi tôi xác nhận, chạy G1–G4, xuất đồ thị + Excel.

