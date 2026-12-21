"""Build the two CMF-ELN notebooks from cmfeln_run_user_split.py.

Both are the same notebook; they differ only in the ``SPLIT`` the config cell starts on --
``cmf-eln-official-s0s1s2.ipynb`` on DrugBank, ``cmf-eln-official-mecddi.ipynb`` on MecDDI,
which also carries a short note on what running MecDDI changes.

The notebook is self-contained: it carries the driver and the feature builder in ``%%writefile``
cells, so running it on Kaggle needs no private repo and no GitHub token. Run this script after
editing either file so the copies never drift:

    python build_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "cmfeln_run_user_split.py"
BUILDER = HERE / "build_cmfeln_features.py"
OUT = HERE / "cmf-eln-official-s0s1s2.ipynb"            # SPLIT = drugbank_random
OUT_MECDDI = HERE / "cmf-eln-official-mecddi.ipynb"     # cung notebook, SPLIT = mecddi_random

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {},
                             "source": s.strip("\n").splitlines(True)})
code = lambda s: cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                               "outputs": [], "source": s.strip("\n").splitlines(True)})

md(r"""
# **CMF-ELN (KDD'26) — chạy code gốc của tác giả trên split S0/S1/S2 của mình**

Baseline để so với model của mình. **Không cài lại model**: notebook clone thẳng repo của tác giả
(`github.com/lhx-cmd/CMF-ELN`) và dùng `modeltask1.py` / `modeltask2.py` của họ y nguyên.

Notebook tự chứa mọi thứ — **không clone `ddi_kg`, không cần `git_token`**, không đụng gì vào repo
đó. Chỉ cần dataset Kaggle có thư mục split và (tuỳ chọn) secret `wandb_api_key`.

### May mắn lớn: dữ liệu trùng nhau

Dataset 2 của bài là **đúng bộ DrugBank 1710 thuốc / 86 lớp** mà mình đang dùng.
Đối chiếu `datasets/1710/DB1710.txt` với split `drugbank_random`:

| | |
|---|---|
| Thuốc của mình có trong danh sách của họ | **1709 / 1710** (thiếu mỗi `DB14520`) |
| Số dòng phải bỏ | **67 / 188509** (0,04%) |
| Thuốc có fact ở 4 kênh | protein 92,5% · Morgan 99,9% · MACCS 99,9% · motif 98,8% |

Nên **trên DrugBank không phải dựng lại feature**: 4 file `dataset1-4.txt` của họ phủ gần hết thuốc
của mình. Bốn kênh đó đúng như bài mô tả — `dataset1` = `drug//UniProt//quan hệ` (35 loại:
inhibitor, agonist, substrate...), `dataset2` = 1024 bit Morgan, `dataset3` = 163 MACCS key,
`dataset4` = 462 mảnh. (Bài nói "giữ 13 trong 166 MACCS key"; dữ liệu họ ship có 163 key,
tức là câu đó trong bài không khớp với chính code của họ. Bài cũng nói `dataset4` là BRICS, mà
không phải — xem mục "Bộ dựng feature".)

### MecDDI thì ngược lại: phải dựng lại

`DB1710.txt` chỉ chứa **1235 / 1577** thuốc của MecDDI. Chạy thẳng là mất **27,1% số cặp**
(train −27,6%, test_s1 −29,3%) và **ba lớp biến mất hoàn toàn khỏi `train`** trong khi vẫn còn ở
val/test, tức macro-F1 có 3 lớp F1 = 0 vĩnh viễn — baseline bị thiệt oan. Nên với `SPLIT` bắt đầu
bằng `mecddi`, notebook **tự động dựng lại cả 4 kênh** cho đủ 1577 thuốc trước khi chạy. Sau khi
dựng: mất **0 dòng**, `train` giữ đủ 100 lớp.

### Cái gì là của họ, cái gì mình thay

**Của họ, không sửa:** toàn bộ model; 4 file feature và chỉ số thuốc; mọi siêu tham số
(lr, weight decay, dropout 0.5, embedding 128, batch 1024, 110 epoch); hàm loss
`30·CE(nhãn) + 0.8·CE(cạnh KG1) + 0.06·CE(cạnh KG2,3,4)` của `task1` và lịch trọng số động của
`task2`; Adam và scheduler riêng của từng script.

**Mình thay, đúng ba chỗ:**

1. **Cặp DDI.** Họ đọc `DB_DDI.csv` rồi tự chia 5 fold theo thuốc (`j % 5`). Mình thay bằng 7 file
   `train / val_s{0,1,2} / test_s{0,1,2}.csv` — tức là chấm trên **đúng những cặp và nhãn** mà
   model của mình được chấm.
2. **Cách chọn epoch.** Code của họ giữ epoch có điểm **test** cao nhất
   (`if test_score == max(test_list)` trong `task1.py`; `task2.py` còn early-stop theo test
   accuracy). Đó là chọn model bằng tập test. Số chính ở đây chọn theo `val_sX` từng split, giống
   `AdvancedPipeline` của mình. Số theo đúng giao thức của họ vẫn được in ra, dưới tên
   `protocol_authors`, để thấy khoảng cách.
3. **Thuốc nào được thấy fact (`COLD_START`).** Xem mục dưới — đây là chỗ dễ bất công nhất.

### Cold start: chỗ quan trọng nhất để so công bằng

CMF-ELN bản gốc cho **mọi thuốc giữ fact của nó ở mọi phase**, nên một thuốc "mới" vẫn đến kèm
enzyme và transporter đã được chú giải sẵn. `KGDrugEncoder` của mình thì không: `cold_start: split`
chỉ cho thấy fact của thuốc train **cộng** thuốc của chính phase đang chạy, và graph lúc train chỉ
có thuốc train. Đặt model bị che của mình cạnh model không bị che của họ thì không phải so sánh.

Nên driver cài lại đúng cơ chế che đó. `COLD_START`:

| | |
|---|---|
| `split` | **mặc định, đúng setting mình đang chạy** — train + thuốc của phase đó |
| `full` | mọi phase chỉ thấy thuốc train; thuốc S1/S2 không có fact nào |
| `none` | không che, tức CMF-ELN y như bài. Chỉ dùng để tái lập bài họ, **không** để điền cạnh run của mình |

Mask chỉ áp cho **kênh protein** (`dataset1`). Đó là ánh xạ đúng: trong `ddi_kg` thứ bị giấu là phía
KG (drug-protein), còn phía phân tử (SMILES/ChemBERTa, molecular graph) thì thuốc mới nào cũng có.
Morgan / MACCS / BRICS là phía phân tử của CMF-ELN nên được giữ. Muốn che cả ba kênh đó thì đặt
`COLD_START_CHANNELS = "all"`, và chỉ hợp lý khi so với những run mình nhét substructure **vào** KG.

Không port: `drop_drug_p` (drug-dropout lúc train của KG encoder). Đó là thiết kế của model mình,
không phải giao thức đánh giá, thêm vào đây là đi cải tiến model của họ.

### Hai lưu ý phải đọc trước khi điền bảng

**`task1` và `task2` là hai model khác nhau, không phải hai setting.** So `modeltask1.py` với
`modeltask2.py`: khác `hidden_dim` (512 so với 768), khác dropout trong encoder (0,1 so với 0,2),
khác lr (6e-4 so với 1e-3), khác scheduler, và — quan trọng nhất — `modeltask1.py` **quên áp
`edge_classifier`**, trả thẳng vector embedding 256 chiều cho `CrossEntropyLoss`, còn
`modeltask2.py` thì áp đúng. Tức là loss phụ của `task1` là một lỗi code, `task2` đã sửa.
Trong bài họ dùng `task1` cho Task 1 (S1) và `task2` cho Task 2 (S2).

Vậy nên notebook chạy **cả hai**, mỗi lần chấm cả 3 split. Điền bảng theo giao thức của họ thì
lấy S1 từ `task1` và S2 từ `task2`; muốn một model duy nhất cho cả 3 hàng như model của mình thì
lấy cả 3 từ `task1`. Ghi rõ đã chọn kiểu nào.

**Code của họ không có S0.** Hai script chỉ có S1 (đúng một thuốc mới) và S2 (hai thuốc mới).
Cột S0 ở đây là mình tự chấm thêm trên `test_s0` bằng cùng model, không phải setting của bài.

### Cần gì

Dataset `ngotunglam/sample-data` (chứa thư mục split, và `drugbank_smiles_map.csv` nếu chạy
MecDDI), Internet bật để clone repo tác giả và cài `torch-geometric` + `rdkit`, và secret
`wandb_api_key` nếu muốn log lên wandb (đặt `WANDB = False` thì không cần).
""")

md(r"""
## Môi trường
""")

code(r"""
WANDB = True   # False = khong log len wandb, khong can secret

import os

if WANDB:
    from kaggle_secrets import UserSecretsClient
    os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("wandb_api_key").strip()
    import wandb
    print("wandb login:", wandb.login(key=os.environ["WANDB_API_KEY"], relogin=True, verify=True))
""")

code(r"""
!pip install torch-geometric rdkit --quiet
""")

md(r"""
## Repo của tác giả

Public, không cần token. Nếu cell này fail thì bật Internet trong Settings của notebook.
""")

code(r"""
!test -d /kaggle/working/CMF-ELN || git clone https://github.com/lhx-cmd/CMF-ELN.git /kaggle/working/CMF-ELN
!ls /kaggle/working/CMF-ELN/code/1710 /kaggle/working/CMF-ELN/datasets/1710
""")

md(r"""
## Driver

Cell dưới ghi ra `cmfeln_run_user_split.py`: nó import model của tác giả, dựng feature bằng chính
đoạn code của họ, rồi thay phần chia dữ liệu bằng 7 file split. Docstring đầu file nói rõ chỗ nào
là của ai. File này sinh ra từ `build_notebook.py` trong repo `ddi-baselines`, đừng sửa tay ở đây —
sửa bản gốc rồi build lại.
""")

# not via code(): that strips the driver's trailing newline, and then the file the notebook
# writes would no longer be byte-identical to the one in this repo
cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
              "source": ("%%writefile cmfeln_run_user_split.py\n"
                         + DRIVER.read_text(encoding="utf-8")).splitlines(True)})

md(r"""
## Bộ dựng feature

Chỉ cần cho **MecDDI**. `DB1710.txt` của tác giả chỉ chứa 1235 trong 1577 thuốc của MecDDI, chạy
thẳng là mất **27% số cặp** và ba lớp biến mất khỏi `train`. Cell dưới ghi ra
`build_cmfeln_features.py`, dựng lại cả 4 kênh cho đúng danh sách thuốc của split:

- **dataset2** Morgan r=2, 1024 bit — dò ra bằng cách dựng lại từ `DB_SMI.csv` của chính họ rồi
  đối chiếu với file họ ship: khớp **94,7% số cặp**.
- **dataset3** MACCS key của RDKit — khớp **100%**. Chốt.
- **dataset4** *không phải BRICS* dù bài nói vậy. Mảnh của họ là: từng vòng SSSR riêng lẻ (vòng
  hợp nhất **không** gộp), từng liên kết ngoài vòng thành một mảnh hai nguyên tử, và từng nguyên tử
  phân nhánh đứng một mình. Viết bằng `MolFragmentToSmiles` trên phân tử mẹ — nên mới có `cC`, `cO`
  chữ thường ngoài vòng và `C`, `N`, `[N+]` trơ trọi trong từ điển. Khớp **97,9% số cặp**.
- **dataset1** không dựng lại được từ SMILES (là chú giải drug–protein của DrugBank, 35 loại quan
  hệ trên UniProt), nên lọc lại từ file của họ sang chỉ số mới. Thuốc không có trong đó nhận hàng
  `-1` — đúng ký hiệu "không có fact" của chính họ, và đúng bằng lượng thông tin model của mình có:
  trong 342 thuốc MecDDI mà họ thiếu, **chỉ 1** thuốc có fact protein trong `kg_protein`.

Phần sai lệch còn lại là do khác phiên bản RDKit, không phải khác thuật toán. Vì cả 1577 thuốc đều
đi qua đúng đoạn code này nên bộ dữ liệu vẫn nhất quán bên trong — **đừng trộn** file của họ với
file dựng lại.
""")

cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
              "source": ("%%writefile build_cmfeln_features.py\n"
                         + BUILDER.read_text(encoding="utf-8")).splitlines(True)})

md(r"""
## Config

Giữa các run chỉ đổi khối trên cùng.
""")

code(r'''
import glob
from pathlib import Path
import pandas as pd

# ===== The only things to change between runs =====
SPLIT   = "drugbank_random"   # drugbank_random | drugbank_cluster | mecddi_random | mecddi_cluster
TARGET  = "Interaction"       # Interaction | Pharmacodynamics | Pharmacokinetics
DATA_ID = "1710"              # chi chon code/<id> cua tac gia + nguon dataset1; DE NGUYEN
                              # so lop KHONG den tu day, xem EVENT_NUM ben duoi
SEED    = 1                   # mac dinh cua ho
EPOCHS  = 110                 # mac dinh cua ho
VARIANTS = ["task1", "task2"] # chay ca hai; bo bot neu chi can mot
COLD_START = "split"          # split = setting cua minh | full | none = y nhu bai
COLD_START_CHANNELS = "dataset1"   # chi che kenh protein | "all" = che ca 4 kenh
REBUILD_FEATURES = None       # None = tu dong (bat cho mecddi) | True | False
EVENT_NUM = None              # None = tu suy tu du lieu (max nhan + 1): drugbank 86, mecddi 103
# ==================================================

SPLIT_NAMES = ["train", "val_s0", "val_s1", "val_s2", "test_s0", "test_s1", "test_s2"]
CMFELN = "/kaggle/working/CMF-ELN"
hits = sorted(glob.glob(f"/kaggle/input/**/{SPLIT}/train.csv", recursive=True))
assert hits, f"khong thay {SPLIT}/train.csv trong /kaggle/input: them dataset ngotunglam/sample-data"
SPLIT_DIR = str(Path(hits[0]).parent)
print("split:", SPLIT_DIR)
print("files:", sorted(p.name for p in Path(SPLIT_DIR).glob("*.csv")))

# so lop: suy tu chinh du lieu, dung doan theo ten dataset
if EVENT_NUM is None:
    if TARGET == "Interaction":
        lo = min(pd.read_csv(f"{SPLIT_DIR}/{n}.csv", usecols=["Interaction"])["Interaction"].min()
                 for n in SPLIT_NAMES)
        hi = max(pd.read_csv(f"{SPLIT_DIR}/{n}.csv", usecols=["Interaction"])["Interaction"].max()
                 for n in SPLIT_NAMES)
        assert lo >= 0, f"nhan am ({lo}) trong {SPLIT}: split nay co nhan -100, chua xu ly"
        EVENT_NUM = int(hi) + 1
    else:
        EVENT_NUM = {"Pharmacodynamics": 4, "Pharmacokinetics": 5}[TARGET]
print("event_num:", EVENT_NUM)

# feature: mecddi phai dung lai, drugbank thi dung file cua tac gia
if REBUILD_FEATURES is None:
    REBUILD_FEATURES = SPLIT.startswith("mecddi")
FEATURE_DIR = f"/kaggle/working/cmfeln_features/{SPLIT}"
SMILES_MAP = ""
if REBUILD_FEATURES:
    smi = sorted(glob.glob("/kaggle/input/**/drugbank_smiles_map.csv", recursive=True))
    assert smi, "khong thay drugbank_smiles_map.csv trong /kaggle/input"
    SMILES_MAP = smi[0]
print("rebuild features:", REBUILD_FEATURES, "|", SMILES_MAP or "dung file cua tac gia")
''')

md(r"""
## Chạy

Mỗi variant ghi ra `/kaggle/working/cmfeln_<variant>_<split>_s<seed>.json`.
""")

code(r'''
import subprocess, sys

if REBUILD_FEATURES:
    print("=" * 80, f"\nDUNG LAI FEATURE cho {SPLIT}\n", "=" * 80)
    subprocess.run([sys.executable, "build_cmfeln_features.py",
                    "--split_dir", SPLIT_DIR,
                    "--smiles_map", SMILES_MAP,
                    "--repo", CMFELN,
                    "--data_id", DATA_ID,
                    "--out_dir", FEATURE_DIR,
                    "--verify"], check=True)

for variant in VARIANTS:
    tag = f"{variant}_{SPLIT}_{COLD_START}_s{SEED}"
    print("=" * 80, f"\nRUN {tag}\n", "=" * 80)
    cmd = [sys.executable, "cmfeln_run_user_split.py",
           "--repo", CMFELN,
           "--split_dir", SPLIT_DIR,
           "--variant", variant,
           "--data_id", DATA_ID,
           "--target", TARGET,
           "--seed", str(SEED),
           "--epoches", str(EPOCHS),
           "--event_num", str(EVENT_NUM),
           "--cold_start", COLD_START,
           "--cold_start_channels", COLD_START_CHANNELS,
           "--out", f"/kaggle/working/cmfeln_{tag}.json"]
    if REBUILD_FEATURES:
        cmd += ["--data_dir", FEATURE_DIR]
    if WANDB:
        cmd += ["--wandb_run", f"CMFELN_official_{tag}"]
    subprocess.run(cmd, check=True)
''')

md(r"""
## Đọc kết quả
""")

code(r'''
import json
from pathlib import Path
import pandas as pd

rows = []
for path in sorted(Path("/kaggle/working").glob("cmfeln_*.json")):
    r = json.loads(path.read_text())
    for protocol, key in (("val-selected (dung cai nay)", "test"),
                          ("authors (chon epoch bang test)", "protocol_authors")):
        for s in ("s0", "s1", "s2"):
            m = r[key].get(f"test_{s}")
            if not m:
                continue
            rows.append({"variant": r["args"]["variant"],
                         "cold_start": r["args"].get("cold_start", "?"),
                         "protocol": protocol, "split": s,
                         "epoch": r["best_epoch"].get(s) if key == "test" else m.get("epoch"),
                         **{k: round(v, 4) for k, v in m.items() if k != "epoch"}})
df = pd.DataFrame(rows)
cols = ["variant", "cold_start", "protocol", "split", "epoch", "accuracy", "macro_f1", "kappa",
        "auc_micro", "aupr_micro"]
print(df[[c for c in cols if c in df.columns]].to_string(index=False))
''')

md(r"""
## Sau khi chạy

- Ba chỉ số để đặt cạnh model của mình là `accuracy / macro_f1 / kappa` ở hàng
  **`val-selected`** — đúng ba chỉ số `evaluate_drugbank` của `ddi_kg` và đúng cách chọn epoch của
  `AdvancedPipeline`. Hàng `authors` chỉ để tham khảo: nó chọn epoch bằng test nên luôn đẹp hơn,
  không dùng để so.
- `auc_micro` / `aupr_micro` thêm vào cho khớp bảng trong bài CMF-ELN.
- **Chạy ít nhất 2–3 seed trước khi kết luận.** Trên các ablation trước, S2 macro-F1 lệch tới
  ~4 điểm giữa các seed. Đổi `SEED` rồi save version mới.
- Khi viết related work / bảng so sánh, ghi rõ bốn điều: (1) dùng `task1` hay `task2` cho hàng nào,
  (2) `COLD_START` đã dùng, và nó khớp với `cold_start` trong config run của model mình,
  (3) số dòng đã bỏ — notebook in ra `dropped N row(s)` ngay đầu mỗi run (DrugBank: 67 dòng của
  `DB14520`; MecDDI dựng lại feature nên 0), (4) số của bài gốc **không** so trực tiếp được vì
  họ chia 5-fold theo thuốc còn mình dùng split cố định của mình.
""")

MECDDI_BANNER = r"""
> ### Bản này đã đặt sẵn `SPLIT = "mecddi_random"`
>
> **Bảng "May mắn lớn" ở trên chỉ đúng cho DrugBank.** Với MecDDI thì khác ba chỗ, và cả ba
> đều tự động:
>
> | | |
> |---|---|
> | Feature | **dựng lại** cho đúng 1577 thuốc của MecDDI (`build_cmfeln_features.py`), vì file của tác giả chỉ phủ 1235/1577 → mất 27% số dòng |
> | Số lớp | **103**, suy từ nhãn trong chính 7 file split |
> | Số dòng bỏ | **0** (bản DrugBank bỏ 67 dòng của `DB14520`) |
>
> Kênh protein (`dataset1`) vẫn lọc từ file của tác giả: 342 thuốc mới gần như không có fact
> protein nào ở đó. Đúng với thực tế — KG của mình cũng chỉ phủ 1180/1577 thuốc, nên model của
> mình nhìn thấy đúng khoảng trống đó.
>
> Đổi sang `mecddi_cluster` thì chỉ sửa mỗi dòng `SPLIT`.
"""


def emit(out, split, banner=None):
    cs = [dict(c, source=list(c["source"])) for c in cells]
    if banner:
        cs.insert(1, {"cell_type": "markdown", "metadata": {},
                      "source": banner.strip("\n").splitlines(True)})
    swapped = 0
    for c in cs:
        for i, line in enumerate(c["source"]):
            if line.startswith("SPLIT   = "):
                c["source"][i] = line.replace('"drugbank_random"', f'"{split}"', 1)
                swapped += 1
    assert swapped == 1, f"expected one SPLIT line, found {swapped}"
    nb = {"cells": cs,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                      "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}},
          "nbformat": 4, "nbformat_minor": 5}
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out.name} ({len(cs)} cells, SPLIT={split})")


emit(OUT, "drugbank_random")
emit(OUT_MECDDI, "mecddi_random", MECDDI_BANNER)
print(f"driver {len(DRIVER.read_text(encoding='utf-8'))} chars")
