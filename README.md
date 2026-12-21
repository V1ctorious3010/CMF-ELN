# ddi-baselines

Baseline của người khác, chạy trên split S0/S1/S2 của `ddi_kg`. Để riêng khỏi `ddi_kg` — không
file nào ở đây được repo đó import, và notebook cũng không clone nó.

## CMF-ELN (KDD '26)

| | |
|---|---|
| Bài | *A Cross-Modal-Fused End-to-end Learning Network for Cold-Start Drug-Drug Interaction Prediction*, KDD '26, [arXiv 2607.02928](https://arxiv.org/abs/2607.02928) |
| Code gốc | https://github.com/lhx-cmd/CMF-ELN |
| File ở đây | `cmfeln_run_user_split.py` (driver), `build_cmfeln_features.py` (dựng feature cho MecDDI), `cmf-eln-official-s0s1s2.ipynb` + `cmf-eln-official-mecddi.ipynb` (notebook Kaggle), `build_notebook.py` |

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

### Chạy trên Kaggle

Hai notebook, cùng một nội dung, chỉ khác dòng `SPLIT` mà config bắt đầu — chọn theo bộ cần chạy:

| Notebook | `SPLIT` |
|---|---|
| `cmf-eln-official-s0s1s2.ipynb` | `drugbank_random` |
| `cmf-eln-official-mecddi.ipynb` | `mecddi_random` (kèm ghi chú về việc dựng lại feature) |

Thêm dataset `ngotunglam/sample-data`, bật Internet, GPU T4, Run All. Notebook tự chứa driver nên
không cần `git_token`; `wandb_api_key` chỉ cần nếu để `WANDB = True`.

`build_notebook.py` sinh cả hai, nên sau khi sửa driver hay builder thì chạy nó một lần là xong.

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

### Sửa driver

Notebook mang một bản sao của driver và của bộ dựng feature trong hai cell `%%writefile`. Sửa
`cmfeln_run_user_split.py` hoặc `build_cmfeln_features.py` rồi chạy `python build_notebook.py` để
build lại, đừng sửa tay trong notebook.

## Lưu ý khi điền bảng so sánh

- `task1` và `task2` là **hai model khác nhau**, không phải hai setting: khác hidden dim, dropout,
  lr, scheduler, và `modeltask1.py` quên áp `edge_classifier` (loss phụ của nó là lỗi code, bản
  `task2` đã sửa). Bài dùng `task1` cho S1 và `task2` cho S2.
- Code của họ **không có S0**. Cột S0 là tự chấm thêm, không phải setting của bài.
- Số in trong bài gốc không so trực tiếp được với số ở đây: họ 5-fold theo thuốc, mình split cố định.
- Chạy ít nhất 2–3 seed; S2 là split nhiễu nhất.
