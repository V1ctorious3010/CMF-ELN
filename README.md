# ddi-baselines

Baseline của người khác, chạy trên split S0/S1/S2 của `ddi_kg`. Để riêng khỏi `ddi_kg` — không
file nào ở đây được repo đó import, và notebook cũng không clone nó.

## CMF-ELN (KDD '26)

| | |
|---|---|
| Bài | *A Cross-Modal-Fused End-to-end Learning Network for Cold-Start Drug-Drug Interaction Prediction*, KDD '26, [arXiv 2607.02928](https://arxiv.org/abs/2607.02928) |
| Code gốc | https://github.com/lhx-cmd/CMF-ELN |
| File ở đây | `cmfeln_run_user_split.py` (driver), `build_cmfeln_features.py` (dựng feature cho MecDDI/MUDI), `cmf-eln-official-{s0s1s2,mecddi,mudi,mudi-s0s1s2}.ipynb` + `cmf-eln-mudi-infer.ipynb` (notebook Kaggle), `mudi_pd_metric.py` (metric của `ddi_kg`, chép nguyên văn), `analyze_mudi_preds.py` (mổ dự đoán), `build_notebook.py` |

**Model không bị cài lại.** Driver import `modeltask1.py` / `modeltask2.py` của tác giả y nguyên,
dùng 4 file feature `dataset1-4.txt` và chỉ số thuốc `DB1710.txt` của họ, giữ nguyên mọi siêu
tham số và hàm loss. Chỉ thay ba thứ, tất cả để `ddi_kg` và nó được chấm cùng một luật:

1. **Cặp DDI** — thay 5-fold tự chia của họ bằng 7 file `train / val_s{0,1,2} / test_s{0,1,2}.csv`.
2. **Cách chọn epoch** — code của họ chọn epoch bằng tập *test*; ở đây chọn bằng `val_sX`, và vẫn
   in số theo giao thức của họ dưới tên `protocol_authors` để thấy khoảng cách.
3. **Cold start** (`--cold_start`, mặc định `split`) — CMF-ELN bản gốc cho mọi thuốc giữ fact ở
   mọi phase, nên thuốc "mới" vẫn có sẵn enzyme/transporter. `KGDrugEncoder` của `ddi_kg` thì che
   theo phase. Driver cài lại đúng cơ chế đó: `split` = train + thuốc của phase đang chạy (setting
   đang dùng), `full` = chỉ thuốc train, `none` = không che (y như bài, chỉ để tái lập bài họ).
   Mask chỉ áp cho kênh protein `dataset1` — phía KG; Morgan/MACCS/BRICS là phía phân tử, tương
   đương SMILES trong `ddi_kg`, nên được giữ cho mọi thuốc.

Dataset 2 của bài chính là bộ DrugBank 1710 thuốc / 86 lớp mà `ddi_kg` dùng, nên dữ liệu khớp gần
hết: 1709/1710 thuốc, chỉ bỏ `DB14520` và 67/188509 dòng.

Đọc docstring đầu `cmfeln_run_user_split.py` để biết chính xác chỗ nào là của ai.

### MecDDI: phải dựng lại feature

`DB1710.txt` chỉ chứa 1235/1577 thuốc của MecDDI. Chạy thẳng là mất **27,1% số cặp** và ba lớp biến
mất khỏi `train` trong khi vẫn còn ở val/test — macro-F1 có 3 lớp F1 = 0 vĩnh viễn. Nên
`build_cmfeln_features.py` dựng lại cả 4 kênh cho đúng danh sách thuốc của split; notebook tự bật
nó khi `SPLIT` bắt đầu bằng `mecddi`. Sau khi dựng: mất **0 dòng**, `train` giữ đủ 100 lớp.

Công thức ba kênh phân tử được **dò ra, không đoán**: dựng lại từ `DB_SMI.csv` của chính tác giả rồi
đối chiếu với file họ ship (`--verify` in lại phép kiểm này).

| Kênh | Công thức | Khớp file của tác giả |
|---|---|---|
| `dataset2` | Morgan/ECFP r=2, 1024 bit; tail = chỉ số bit, 0-based | 94,7% số cặp (76,5% thuốc khớp tuyệt đối) |
| `dataset3` | MACCS key của RDKit; tail = `MACCS<bit>` | **100%** |
| `dataset4` | *không phải BRICS*: từng vòng SSSR riêng (không gộp vòng hợp nhất) + từng liên kết ngoài vòng thành mảnh 2 nguyên tử + từng nguyên tử phân nhánh, viết bằng `MolFragmentToSmiles` trên phân tử mẹ | 97,9% số cặp (84,8% thuốc) |
| `dataset1` | không dựng được từ SMILES — lọc lại từ file của họ sang chỉ số mới | — |

Phần lệch còn lại là khác phiên bản RDKit, không phải khác thuật toán; vì cả 1577 thuốc đều qua
cùng một đoạn code nên bộ dữ liệu vẫn nhất quán. **Đừng trộn** file của họ với file dựng lại.

Thuốc không có trong `dataset1` nhận hàng `-1`, đúng ký hiệu "không có fact" của họ — và đúng bằng
lượng thông tin model mình có: trong 342 thuốc MecDDI họ thiếu, chỉ 1 thuốc có fact protein trong
`kg_protein`.

### MUDI: phải dùng 5 file gốc, không dùng `mudi_random`

`config/thesis_inference_config/mudi.yaml` của `ddi_kg` đọc `MUDIv2_train.csv`, một
`MUDIv2_val.csv` và `test_S0/S1/S2.csv` (dataset Kaggle `qaedtgyh/mudiv2-s0-s1-s2`). `mudi_random`
là split mình tự cắt lại từ cùng 804 149 dòng đó; **model của mình chưa từng chạy trên nó**, nên
số trên `mudi_random` không đặt cạnh các dòng khác trong bảng được.

Driver nhận layout này qua `--train_csv / --val_csv / --test_s{0,1,2}_csv`. Chỉ có **một** val
cho cả ba setting, nên nó chọn một epoch trên val đó rồi chấm cả ba file test tại epoch ấy — đúng
như `track_metric: macro_f1` của mình.

Luật chia: thuốc coi là "đã thấy" nếu có trong `MUDIv2_train` **hoặc** `MUDIv2_val`. Đã đối chiếu
khớp tuyệt đối với thống kê Kaggle in cho chính file của họ (`test_S0`: 990 thuốc, 1293 dòng PD
ngoài hai lớp lớn nhất, 348 dòng Adverse Effects ngoài giá trị phổ biến nhất; `test_S2`: 38 220
dòng).

Hai split khác nhau một trời một vực về phân bố nhãn, nên đừng ngạc nhiên khi số rất chênh:

| | No Interaction | Synergism | Antagonism | New Effect |
|---|---|---|---|---|
| `MUDIv2_train` | 48,1% | 43,5% | 6,5% | 1,8% |
| `test_S0` | **96,9%** | 2,1% | 0,7% | 0,3% |
| `mudi_random` train | 61,4% | 31,9% | 4,9% | 1,8% |
| `mudi_random` test_s0 | 61,0% | 32,3% | 5,0% | 1,7% |

Split gốc có dịch chuyển phân bố rất mạnh → model đoán thừa lớp hiếm → precision thấp, recall cao.
Mọi dòng baseline MUDI trong sheet đều thế. `mudi_random` thì train và test cùng phân bố, bài dễ
hơn hẳn: chạy trên đó ra precision ~94, lạc hẳn khỏi bảng.

### MUDI: `ddi_kg` chấm khác sklearn, phải dùng `--metric mudi_pd`

`src/ddi_kg/metric/mudi_metric.py` (nhánh `exp/ablation-hypergraph`) **không** tính macro-F1 kiểu
sklearn. `mudi_pd_metric.py` ở đây là bản chép nguyên văn của nó — đã đối chiếu với code gốc trên
dữ liệu ngẫu nhiên, 0 sai lệch ở cả 3 option, cả TP/FP/FN từng lớp — và `--metric mudi_pd` bật nó.

| | `--metric sklearn` (mặc định cũ) | `--metric mudi_pd` = cách `ddi_kg` chấm |
|---|---|---|
| lớp vào macro | cả **4** | **3**: `No Interaction` bị bỏ khỏi mọi số tổng hợp |
| đơn vị chấm | từng dòng, độc lập | từng **cặp hai chiều**: cắt đôi file, ghép dòng *i* với dòng *i+n/2* |
| cột `p`, `r` | macro-precision / macro-recall | **micro**: gộp TP/FP/FN của 3 lớp rồi mới chia |
| cột `micro` | `2pr/(p+r)` từ hai số macro | micro-F1 thật của 3 lớp — *bằng* `2pr/(p+r)` theo đúng định nghĩa |
| chọn epoch | macro-F1 4 lớp | `macro` của **option 1**, đúng như `get_metric_value` + `track_metric` |
| `New Effect` | không có luật riêng | option 1: hai chiều cùng nhãn `New Effect` thì **đúng một chiều là tính TP** |
| số bản | một | **ba option**, `mudi.yaml` bật cả `[1, 2, 3]` |

Hệ quả: số chấm bằng sklearn **không đặt cạnh các dòng baseline khác trong sheet được**. Đó cũng
là lý do cột `micro` của mọi dòng MUDI trong sheet đúng bằng `2pr/(p+r)` của hai cột trước — vì
`p` và `r` là micro-P / micro-R gộp từ cùng một bộ TP/FP/FN.

**Điều kiện ngầm:** cách chấm này cắt đôi file rồi tin rằng nửa sau là đúng những cặp đó, đảo
chiều, cùng thứ tự. Code của họ không kiểm. Đã kiểm thủ công: `MUDIv2_val`, `test_S0/S1/S2` đều
đúng 100%; `MUDIv2_train` thì không (số dòng lẻ) nhưng train không đi qua metric. Driver ở đây
kiểm trước khi chấm và dừng hẳn nếu sai thứ tự.

**Hai chỗ trong code của họ trông như lỗi, vẫn chép nguyên:**

- `_calculate_exact_match_5` (option 3) so `val_preds != inverse_val_labels` — tức so **dự đoán**
  chiều thuận với **nhãn** chiều nghịch; nhiều khả năng định viết `inverse_val_preds`.
- `_calculate_exact_match_3` (option 1) cộng FN/FP cho từng chiều sai trước, rồi luật `New Effect`
  vẫn có thể cộng thêm TP cho chính cặp đó — một mẫu vừa tính TP vừa tính FN.

Ba option cho số lệch nhau đáng kể (trên một lần chạy thử 2 epoch: option 1 macro 22,4 / option 2
22,4 / option 3 34,3). Mặc định driver **chỉ chấm option 1** (`--mudi_options 1`, notebook để
`MUDI_OPT = "1"`) vì đó là option `get_metric_value` dùng để chọn epoch. Muốn xem cả ba thì đưa
`--mudi_options 1,2,3`; option 1 luôn phải có vì epoch chọn theo nó.

### MUDI: đọc macro-F1 trên ba file test phải kèm mức sàn

Ba file test lệch nhãn rất khác nhau, nên cùng một con số macro-F1 ở S0 và ở S2 **không** cùng ý
nghĩa. Mức sàn dưới đây là điểm của một bộ phân loại hằng số, tính thẳng từ chính file test:

| | S0 | S1 | S2 |
|---|---|---|---|
| dòng | 130 298 | 174 886 | 38 220 |
| cặp khác nhau | 65 149 | 87 443 | **19 110 = C(196,2)** |
| *No Interaction* | 96,9% | 54,9% | 83,0% |
| luôn đoán *No Interaction* | acc 96,85 · macro-F1 **24,60** | 54,93 · **17,73** | 83,00 · **22,68** |
| random theo phân bố của chính file | 47,66 · 17,41 | 42,85 · 24,95 | 45,50 · 21,42 |
| CMF-ELN `task1` (val-selected) | 96,35 · **72,13** | 69,58 · **54,45** | 74,88 · **38,69** |
| so với mức sàn cao nhất | 2,93× | 2,18× | **1,71×** |

Ba điều rút ra:

- Ở **S2**, accuracy của model (74,88) **thấp hơn** mức luôn đoán *No Interaction* (83,00). Macro-F1
  cao hơn sàn là do nó đổi độ chính xác lấy độ phủ lớp hiếm, không phải do đoán đúng hơn.
- `test_S2` là **ma trận đầy** của 196 thuốc: 19 110 cặp = đúng C(196,2), mỗi cặp hai chiều. Cỡ mẫu
  thực là 196 thuốc chứ không phải 38 220 dòng; sai một thuốc là mất ngay 390 dòng, nên phương sai
  giữa các seed sẽ lớn. Một seed ở S2 là không đủ.
- MUDI xếp mỗi cặp hai lần, (A,B) và (B,A). **18,9%** số cặp ở S2 (5,6% ở S0, 49,3% ở S1) mang
  nhãn PD **khác nhau** giữa hai chiều, nên phần đó chỉ đúng được một nửa nếu model đối xứng.

Năm dòng baseline MUDI trong sheet (SAGAN 7,47; HyGNN 12,30; DDI-GPT 14,24; SA-DDI 19,45;
EmerGNN 20,37) nằm **dưới** mức sàn 22,68 của cột S2 — đáng kiểm lại trước khi trích dẫn.

`cmf-eln-mudi-infer.ipynb` + `analyze_mudi_preds.py` in ra toàn bộ phần này từ chính dự đoán của
model: P/R/F1 từng lớp, phần mỗi lớp gộp vào macro, ma trận nhầm lẫn, macro-F1 khi bỏ lớp
*No Interaction*, và lỗi dồn về thuốc nào.

### MUDI: thêm tiền tố id và 119 thuốc không có feature

MUDI có 1295 thuốc, id ghi dạng `Compound::DB04843`. Builder giữ nguyên tiền tố trong index và chỉ
bỏ nó khi tra file của tác giả / map SMILES, nên driver không phải sửa gì.

Nhãn dùng cột `Pharmacodynamics`, **4 lớp**, đúng `label_mappings.pd` trong config MUDI của `ddi_kg`.
Cột `Pharmacokinetics` **không chạy được**: ở MUDI nó có 7 giá trị (thêm `Unknown`, `Others`), không
có cách quy về 5 lớp nào hiển nhiên; driver dừng và in ra 7 giá trị đó thay vì âm thầm bỏ dòng.

Độ phủ feature, sau khi dựng lại:

| Nguồn | Số thuốc |
|---|---|
| Dựng từ SMILES | 921 |
| Lấy lại từ file của tác giả (không có SMILES nhưng họ có) | 255 |
| **Để rỗng** (không SMILES, cũng không trong `DB1710.txt`) | **119** |

119 thuốc rỗng nhận hàng `-1` — đúng ký hiệu "không có fact" của họ, và đúng trạng thái một thuốc bị
che hoàn toàn trong cold start, nên model chạy bình thường. Cách còn lại là vứt chúng đi, nhưng như
thế **mất 16% số dòng** (787 832 → 665 123) trong khi model của mình không vứt: config MUDI để
`handle_missing: mean`, tức giữ dòng và dùng vector trung bình. Giữ dòng là lựa chọn gần mình hơn —
**ghi rõ chỗ này khi viết bảng so sánh.** Kênh protein `dataset1` phủ 1093/1295 thuốc.

### Chạy trên Kaggle

Ba notebook, cùng một nội dung, chỉ khác dòng `SPLIT` (và `TARGET`) mà config bắt đầu:

| Notebook | `SPLIT` | `TARGET` |
|---|---|---|
| `cmf-eln-official-s0s1s2.ipynb` | `drugbank_random` | `Interaction` |
| `cmf-eln-official-mecddi.ipynb` | `mecddi_random` | `Interaction` |
| `cmf-eln-official-mudi-s0s1s2.ipynb` | `mudi_official` (5 file của MUDIv2) | `Pharmacodynamics` |
| `cmf-eln-official-mudi.ipynb` | `mudi_random` — **không so được**, xem dưới | `Pharmacodynamics` |
| `cmf-eln-mudi-infer.ipynb` | `mudi_official`, chỉ `task1`, có `DUMP_DIR` | `Pharmacodynamics` |

Hai notebook `mudi_official` đặt `METRIC = "mudi_pd"`; các bộ khác giữ `sklearn`.

Ba bản sau kèm một ô ghi chú về chỗ bộ đó khác đi. Bản `-infer` không để lấy số điền bảng mà để
mổ xem số đến từ đâu: nó dump dự đoán rồi chạy `analyze_mudi_preds.py`.

Thêm dataset `ngotunglam/sample-data`, bật Internet, GPU T4, Run All. Notebook tự chứa driver nên
không cần `git_token`; `wandb_api_key` chỉ cần nếu để `WANDB = True`.

`build_notebook.py` sinh cả ba, nên sau khi sửa driver hay builder thì chạy nó một lần là xong.

### Chạy ở máy

DrugBank — dùng thẳng file của tác giả:

```
git clone https://github.com/lhx-cmd/CMF-ELN.git
pip install torch torch-geometric pandas scikit-learn
python cmfeln_run_user_split.py --repo ./CMF-ELN --split_dir E:/sample_data/drugbank_random \
    --variant task1 --epoches 110
```

MecDDI — dựng feature trước, rồi trỏ driver vào đó:

```
pip install rdkit
python build_cmfeln_features.py --repo ./CMF-ELN --split_dir E:/sample_data/mecddi_random \
    --smiles_map E:/sample_data/drugbank_smiles_map.csv --out_dir datasets/mecddi --verify
python cmfeln_run_user_split.py --repo ./CMF-ELN --split_dir E:/sample_data/mecddi_random \
    --data_dir datasets/mecddi --event_num 103 --variant task1 --epoches 110
```

`--event_num` là bắt buộc khi có `--data_dir`: số lớp đến từ split, không suy được từ `--data_id`.

### Mổ dự đoán

```
--dump_dir DIR   ở epoch được chọn theo val, ghi pred_<tag>_<setting>.npz (hai thuốc, nhãn thật,
                 4 xác suất) và ckpt_<tag>_<setting>.pt (~30 MB mỗi setting)
--no_ckpt        chỉ npz, bỏ checkpoint
--load_ckpt P    bỏ qua train, nạp checkpoint rồi chấm ba file test. Một đường dẫn, hoặc ba cái
                 ngăn bởi dấu phẩy theo thứ tự s0,s1,s2
```

```
python analyze_mudi_preds.py --dump_dir preds
```

Không cần GPU, không cần model, không cần file split gốc — tất cả nằm trong npz.

### Sửa driver

Notebook mang một bản sao của driver và của bộ dựng feature trong hai cell `%%writefile`. Sửa
`cmfeln_run_user_split.py` hoặc `build_cmfeln_features.py` rồi chạy `python build_notebook.py` để
build lại, đừng sửa tay trong notebook.

## Lưu ý khi điền bảng so sánh

- `task1` và `task2` là **hai model khác nhau**, không phải hai setting: khác hidden dim, dropout,
  lr, scheduler, và `modeltask1.py` quên áp `edge_classifier` (loss phụ của nó là lỗi code, bản
  `task2` đã sửa). Trong `task1.py`, test là cặp có **đúng một** thuốc ngoài train (= S1); trong
  `task2.py`, test là cặp có **cả hai** thuốc ngoài train (= S2). Nên lấy S1 từ `task1`, S2 từ
  `task2`.
- Code của họ **không có S0**. Cột S0 là tự chấm thêm, không phải setting của bài.
- Số in trong bài gốc không so trực tiếp được với số ở đây: họ 5-fold theo thuốc, mình split cố định.
- Chạy ít nhất 2–3 seed; S2 là split nhiễu nhất.
- Hai khối cột trong sheet không cùng chỉ số. **DrugBank** và **MecDDI** dùng
  `acc / macro-f1 / kappa` (chấm y như sklearn, xem `drugbank_metric.py`); **MUDI** dùng
  `p / r / macro / micro` của `mudi_metric.py`, trong đó `p` và `r` là **micro**-precision /
  **micro**-recall gộp trên 3 lớp tương tác (`No Interaction` bị bỏ), `macro` là macro-F1 của 3 lớp
  đó, `micro` là micro-F1 của chúng. Vì cùng một bộ TP/FP/FN nên `micro` = `2pr/(p+r)` theo đúng
  định nghĩa; khớp 7/8 dòng baseline có sẵn, riêng dòng EmerGNN lệch 5,4 điểm, nhiều khả năng chép
  nhầm. Dùng `--metric mudi_pd` để ra đúng bộ số này.
- Driver in sẵn cả hai khối: mỗi lần một split cải thiện trên val có dòng `SHEET s0  p=... r=...`,
  và cuối run có khối `dan thang vao sheet` gom ba split. Số đã nhân 100 và dùng dấu phẩy.
