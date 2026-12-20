# ddi-baselines

Baseline của người khác, chạy trên split S0/S1/S2 của `ddi_kg`. Để riêng khỏi `ddi_kg` — không
file nào ở đây được repo đó import, và notebook cũng không clone nó.

## CMF-ELN (KDD '26)

| | |
|---|---|
| Bài | *A Cross-Modal-Fused End-to-end Learning Network for Cold-Start Drug-Drug Interaction Prediction*, KDD '26, [arXiv 2607.02928](https://arxiv.org/abs/2607.02928) |
| Code gốc | https://github.com/lhx-cmd/CMF-ELN |
| File ở đây | `cmfeln_run_user_split.py` (driver), `cmf-eln-official-s0s1s2.ipynb` (notebook Kaggle), `build_notebook.py` |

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

### Chạy trên Kaggle

Mở `cmf-eln-official-s0s1s2.ipynb`, thêm dataset `ngotunglam/sample-data`, bật Internet. Notebook
tự chứa driver nên không cần `git_token`; `wandb_api_key` chỉ cần nếu để `WANDB = True`.

### Chạy ở máy

```
git clone https://github.com/lhx-cmd/CMF-ELN.git
pip install torch torch-geometric pandas scikit-learn
python cmfeln_run_user_split.py --repo ./CMF-ELN --split_dir E:/sample_data/drugbank_random \
    --variant task1 --epoches 110
```

### Sửa driver

Notebook mang một bản sao của driver trong cell `%%writefile`. Sửa `cmfeln_run_user_split.py` rồi
chạy `python build_notebook.py` để build lại, đừng sửa tay trong notebook.

## Lưu ý khi điền bảng so sánh

- `task1` và `task2` là **hai model khác nhau**, không phải hai setting: khác hidden dim, dropout,
  lr, scheduler, và `modeltask1.py` quên áp `edge_classifier` (loss phụ của nó là lỗi code, bản
  `task2` đã sửa). Bài dùng `task1` cho S1 và `task2` cho S2.
- Code của họ **không có S0**. Cột S0 là tự chấm thêm, không phải setting của bài.
- Số in trong bài gốc không so trực tiếp được với số ở đây: họ 5-fold theo thuốc, mình split cố định.
- Chạy ít nhất 2–3 seed; S2 là split nhiễu nhất.
