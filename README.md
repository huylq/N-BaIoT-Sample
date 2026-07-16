# Thực nghiệm Federated Learning đối kháng trên N-BaIoT

Repository này triển khai một khung thực nghiệm Federated Learning có khả năng
tái lập trên **9 thiết bị N-BaIoT**, phục vụ đánh giá label-flipping poisoning và
các cơ chế tổng hợp robust/trust-aware.

Mô hình được giữ cố định là softmax regression viết bằng NumPy. Với 115 đặc
trưng và hai lớp đầu ra, mỗi client gửi vector cập nhật có đúng:

```text
115 x 2 weights + 2 biases = 232 coordinates
```

## Trạng thái hiện tại

- Đã triển khai loader cho 9 thiết bị và 11 nhãn gốc.
- Bài toán mặc định: binary `benign` / `malicious`.
- Đã triển khai S1, S2, S2m, S3, S4 và ba ablation của S4.
- Đã chạy G0 sạch với 5 seed, 50 vòng và lưu kết quả trong repository.
- **Chưa chạy G1-G4** vì G0 phát hiện cơ chế trust hiện tại có false-positive
  nghiêm trọng trên client trung thực non-IID.

Do đó S4 hiện tại phải được xem là **research baseline đang được chẩn đoán**,
không phải một defense đã đạt nghiệm thu. `T_k` đo mức tương thích của update với
số đông; nó không phải xác suất client là độc hại.

## Các kịch bản

| Kịch bản | Tổng hợp / cơ chế | Label flip |
|---|---|---|
| S1 | centralized, local-only, clean FedAvg, full trust | Không |
| S2 | `theta += mean(delta_k)` | Có |
| S2m | coordinate-wise median | Có |
| S3 | mean reference, self-reported loss, không memory | Có |
| S4 | median reference, verifiable-only, EMA + strike | Có |
| S4 minus CT1 | mean reference, giữ các thành phần còn lại | Có |
| S4 minus verif | thêm self-reported validation loss | Có |
| S4 minus CT3 | không EMA/strike memory | Có |

Label flipping chỉ được áp dụng trên **tập train của client độc**. Validation,
test từng thiết bị và global test luôn giữ nhãn sạch. Danh tính client độc cố
định qua vòng và seed. Cấu hình sẽ báo lỗi nếu Ecobee được chọn làm client độc.

## Dữ liệu và preprocessing

Cấu hình mặc định đọc:

```text
data/dataset20000/*.csv
```

Thư mục `data/dataset20000/` đã được lưu trực tiếp trong repository, vì vậy sau
khi clone và cài dependencies có thể chạy thực nghiệm ngay mà không cần tải dữ
liệu từ nguồn khác. Thư mục gồm 89 CSV, tổng dung lượng khoảng 200 MiB.

Bộ dữ liệu đã chuẩn bị gồm 180.000 mẫu:

- 9 thiết bị;
- mỗi thiết bị có 10.000 benign và 10.000 malicious;
- Ennio và Samsung chỉ có các loại tấn công Gafgyt;
- 115 cột đặc trưng số.

Mỗi thiết bị được stratified split theo tỷ lệ 70/15/15. Scaler được fit từ hợp
của các tập train, không dùng validation hoặc test. Chỉ bộ dữ liệu 20.000 mẫu
mỗi thiết bị được version-control; các thư mục raw đầy đủ `data/full-raw/` và
`data/fullraw/` vẫn được loại khỏi Git.

## Kết quả G0 đã lưu

Run chính thức: [`outputs/runs/run_20260716_080047`](outputs/runs/run_20260716_080047)

G0 sử dụng các seed `[0, 1, 2, 3, 4]` và 50 federated rounds.

| Chế độ sạch | Accuracy mean ± std | F1-macro mean ± std |
|---|---:|---:|
| Centralized | 99,764% ± 0,015% | 99,764% ± 0,015% |
| Local-only | 99,683% ± 0,011% | 99,683% ± 0,011% |
| FedAvg | 99,656% ± 0,018% | 99,656% ± 0,018% |
| Trust | 99,373% ± 0,072% | 99,373% ± 0,072% |

Các phát hiện quan trọng:

- SimpleHome 1002 bị reject từ khoảng vòng 8 và bị strike-flag từ vòng 11-12 dù
  không tấn công.
- Ecobee không vi phạm norm gate và strike luôn bằng 0, nhưng vẫn có lúc bị
  reject vì `T_k < tau_T=0.3`.
- Mỗi seed có 2-4 client trung thực bị strike-flag.
- Nếu tính cả strike và trust rejection, cả 9 client từng bị reject ít nhất một
  lần; false-positive rate tích lũy của G0 là 100%.

Điều này cho thấy trust hiện tại đang nhầm client drift/non-IID với hành vi
poisoning. Cần hiệu chỉnh hoặc thiết kế S4-v2 trước khi diễn giải attribution ở
G1-G4.

Các artifact chính:

- [Cosine distribution](outputs/runs/run_20260716_080047/figures/s1_cosine_distribution.png)
- [Update-norm distribution](outputs/runs/run_20260716_080047/figures/s1_norm_distribution.png)
- [Trust trajectories của 9 client](outputs/runs/run_20260716_080047/figures/s1_trust_scores.png)
- [Workbook kết quả](outputs/runs/run_20260716_080047/tables/experiment_results.xlsx)
- [Run summary](outputs/runs/run_20260716_080047/logs/run_summary.json)
- [Runtime configuration](outputs/runs/run_20260716_080047/runtime_config.json)

Audit log là JSONL hash-chain SHA-256. Cả 10 audit chain trong G0 đã được xác
minh hợp lệ.

## Cài đặt và chạy

```powershell
python -m pip install -r requirements.txt
```

Chạy lại G0:

```powershell
python run_experiments.py --groups G0
```

Không truyền `--groups` cũng mặc định chỉ chạy G0. Một số override hữu ích:

```powershell
python run_experiments.py --groups G0 --seeds 0 --rounds 5 --no-models
python run_experiments.py --groups G0 --config path/to/schema_v2_config.json
```

Sau khi S4 được hiệu chỉnh và G0 đạt yêu cầu false-positive, có thể chạy:

```powershell
python run_experiments.py --groups G1 G2 G3 G4
```

Mỗi run được cô lập tại `outputs/runs/run_<timestamp>/`, gồm:

- cấu hình runtime chính xác của run;
- model checkpoint `.npz`;
- audit-chain JSONL;
- hình chẩn đoán/attribution/robustness;
- `experiment_results.xlsx`;
- `logs/run_summary.json`.

`run_all.py` được giữ làm entry point tương thích cho S1 đơn seed. Workflow chính
G0-G4 sử dụng `run_experiments.py`.

## Kiểm thử

```powershell
python -m unittest discover -s tests -v
```

Test suite hiện kiểm tra metadata parser, label flip, kích thước delta 232,
coordinate median, median-of-norms, trust/EMA/strike, scale-free admission,
attribution metrics và tính toàn vẹn audit chain.
