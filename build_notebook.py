"""Build the three CMF-ELN notebooks from cmfeln_run_user_split.py.

All three are the same notebook; they differ only in the dataset the config cell starts on --
``cmf-eln-official-s0s1s2.ipynb`` on DrugBank, ``...-mecddi.ipynb`` on MecDDI, ``...-mudi.ipynb``
on MUDI (which also sets TARGET, since MUDI has no ``Interaction`` column). The two non-DrugBank
ones carry a note on what that dataset changes.

The notebook is self-contained: it carries the driver and the feature builder in ``%%writefile``
cells, so running it on Kaggle needs no private repo and no GitHub token. Run this script after
editing either file so the copies never drift:

    python build_notebook.py
"""
import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "cmfeln_run_user_split.py"
BUILDER = HERE / "build_cmfeln_features.py"
PD_METRIC = HERE / "mudi_pd_metric.py"
OUT = HERE / "cmf-eln-official-s0s1s2.ipynb"            # SPLIT = drugbank_random
OUT_MECDDI = HERE / "cmf-eln-official-mecddi.ipynb"     # cung notebook, SPLIT = mecddi_random
OUT_MUDI = HERE / "cmf-eln-official-mudi.ipynb"         # cung notebook, SPLIT = mudi_random
OUT_MUDI_OFF = HERE / "cmf-eln-official-mudi-s0s1s2.ipynb"   # SPLIT = mudi_official (dung cai nay)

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
### Cách tính metric của `ddi_kg`

File dưới là bản chép nguyên văn `src/ddi_kg/metric/mudi_metric.py` ở nhánh
`exp/ablation-hypergraph`, để `--metric mudi_pd` chấm **giống hệt** lúc mình chấm model của mình
trên MUDI: ghép hai chiều của cùng một cặp, và **bỏ lớp `No Interaction`** khỏi macro/micro.
""")

cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
              "source": ("%%writefile mudi_pd_metric.py\n"
                         + PD_METRIC.read_text(encoding="utf-8")).splitlines(True)})

md(r"""
## Config

Giữa các run chỉ đổi khối trên cùng.
""")

code(r'''
import glob
from pathlib import Path
import pandas as pd

# ===== The only things to change between runs =====
SPLIT   = "drugbank_random"   # drugbank_random | drugbank_cluster | mecddi_* | mudi_official
TARGET  = "Interaction"       # Interaction (drugbank, mecddi) | Pharmacodynamics (mudi)
DATA_ID = "1710"              # chi chon code/<id> cua tac gia + nguon dataset1; DE NGUYEN
                              # so lop KHONG den tu day, xem EVENT_NUM ben duoi
SEED    = 1                   # mac dinh cua ho
EPOCHS  = 110                 # mac dinh cua ho
VARIANTS = ["task1", "task2"] # chay ca hai; bo bot neu chi can mot
COLD_START = "split"          # split = setting cua minh | full | none = y nhu bai
COLD_START_CHANNELS = "dataset1"   # chi che kenh protein | "all" = che ca 4 kenh
REBUILD_FEATURES = None       # None = tu dong (bat cho mecddi) | True | False
EVENT_NUM = None              # None = tu suy tu du lieu (max nhan + 1): drugbank 86, mecddi 103
METRIC    = "sklearn"         # sklearn = macro 4 lop | mudi_pd = cach ddi_kg cham MUDI
MUDI_OPT  = "1"               # option cua mudi_metric.py; 1 la cai ho dung de chon epoch
DUMP_DIR  = ""                # "" = khong dump | duong dan = ghi pred_*.npz + ckpt_*.pt de mo loi
LOAD_CKPT = ""                # "" = train binh thuong | duong dan ckpt = chi infer, khong train
# ==================================================

SPLIT_NAMES = ["train", "val_s0", "val_s1", "val_s2", "test_s0", "test_s1", "test_s2"]
CMFELN = "/kaggle/working/CMF-ELN"
def _one(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    assert hits, f"khong thay {name} trong /kaggle/input"
    return hits[0]

if SPLIT == "mudi_official":
    # MUDI khong co 7 file nhu cac bo khac: no co MUDIv2_train/val + test_S0/S1/S2, dung bo
    # qaedtgyh/mudiv2-s0-s1-s2 — DUNG dung mudi_random, do la split minh tu cat, model cua minh
    # khong cham tren do.
    FILES = {"--train_csv": _one("MUDIv2_train.csv"), "--val_csv": _one("MUDIv2_val.csv"),
             "--test_s0_csv": _one("test_S0.csv"), "--test_s1_csv": _one("test_S1.csv"),
             "--test_s2_csv": _one("test_S2.csv")}
    SPLIT_DIR, ALL_CSV = "", list(FILES.values())
    print("split: MUDI, 5 file rieng")
    for flag, path in FILES.items():
        print(f"  {flag:14s} {path}")
else:
    FILES = {}
    SPLIT_DIR = str(Path(_one(f"{SPLIT}/train.csv")).parent)
    ALL_CSV = [f"{SPLIT_DIR}/{n}.csv" for n in SPLIT_NAMES]
    print("split:", SPLIT_DIR)
    print("files:", sorted(p.name for p in Path(SPLIT_DIR).glob("*.csv")))

COLUMNS = list(pd.read_csv(ALL_CSV[0], nrows=1).columns)
assert TARGET in COLUMNS, f"{SPLIT} khong co cot {TARGET!r}; cot co: {COLUMNS}"

# so lop: suy tu chinh du lieu, dung doan theo ten dataset
if EVENT_NUM is None:
    if TARGET == "Interaction":
        lo = min(pd.read_csv(f, usecols=["Interaction"])["Interaction"].min() for f in ALL_CSV)
        hi = max(pd.read_csv(f, usecols=["Interaction"])["Interaction"].max() for f in ALL_CSV)
        assert lo >= 0, f"nhan am ({lo}) trong {SPLIT}: split nay co nhan -100, chua xu ly"
        EVENT_NUM = int(hi) + 1
    else:
        # nhan la chuoi -> driver map bang LABEL_MAPPINGS. MUDI co 7 gia tri o Pharmacokinetics
        # ('Unknown', 'Others' ngoai 5 cai nay) nen driver se bao loi, co y nhu vay.
        EVENT_NUM = {"Pharmacodynamics": 4, "Pharmacokinetics": 5}[TARGET]
print("event_num:", EVENT_NUM)

# feature: mecddi/mudi phai dung lai, drugbank thi dung file cua tac gia
if REBUILD_FEATURES is None:
    REBUILD_FEATURES = SPLIT.startswith(("mecddi", "mudi"))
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
    where = (["--split_dir", SPLIT_DIR] if SPLIT_DIR
             else [a for f in ALL_CSV for a in ("--split_csv", f)])
    subprocess.run([sys.executable, "build_cmfeln_features.py", *where,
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
           *(["--split_dir", SPLIT_DIR] if SPLIT_DIR
             else [a for flag, f in FILES.items() for a in (flag, f)]),
           "--variant", variant,
           "--data_id", DATA_ID,
           "--target", TARGET,
           "--seed", str(SEED),
           "--epoches", str(EPOCHS),
           "--event_num", str(EVENT_NUM),
           "--cold_start", COLD_START,
           "--cold_start_channels", COLD_START_CHANNELS,
           "--metric", METRIC,
           "--mudi_options", MUDI_OPT,
           "--out", f"/kaggle/working/cmfeln_{tag}.json"]
    if REBUILD_FEATURES:
        cmd += ["--data_dir", FEATURE_DIR]
    if DUMP_DIR:
        cmd += ["--dump_dir", DUMP_DIR]
    if LOAD_CKPT:
        cmd += ["--load_ckpt", LOAD_CKPT]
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
            m = dict(m)
            if "pr_f1" not in m:        # JSON tu ban chay truoc khi them cot nay
                pr = m.get("macro_precision", 0) + m.get("macro_recall", 0)
                m["pr_f1"] = (2 * m["macro_precision"] * m["macro_recall"] / pr) if pr else 0.0
            rows.append({"variant": r["args"]["variant"],
                         "cold_start": r["args"].get("cold_start", "?"),
                         "protocol": protocol, "split": s,
                         "epoch": r["best_epoch"].get(s) if key == "test" else m.get("epoch"),
                         **{k: round(v, 4) for k, v in m.items() if k != "epoch"}})
df = pd.DataFrame(rows)
cols = ["variant", "cold_start", "protocol", "split", "epoch", "accuracy", "macro_f1", "kappa",
        "macro_precision", "macro_recall", "pr_f1", "auc_micro", "aupr_micro"]
print(df[[c for c in cols if c in df.columns]].to_string(index=False))

# dung luon de dan vao sheet: x100, dau phay thap phan
BLOCKS = {"MUDI, bon cot p / r / macro / micro": ("macro_precision", "macro_recall",
                                                 "macro_f1", "pr_f1"),
          "DrugBank / MecDDI, ba cot acc / macro-f1 / kappa": ("accuracy", "macro_f1", "kappa")}
sel = df[df["protocol"].str.startswith("val-selected")]
for variant in sel["variant"].unique():
    sub = sel[sel["variant"] == variant].set_index("split")
    print(f"\n=== dan thang vao sheet, {variant} ===")
    for block, keys in BLOCKS.items():
        print(block + ":")
        for s in ("s0", "s1", "s2"):
            if s in sub.index:
                row = sub.loc[s]
                vals = "  ".join(f"{row[k] * 100:.2f}".replace(".", ",") for k in keys)
                print(f"  {s.upper()}  {vals}")
''')

md(r"""
## Sau khi chạy

- Ba chỉ số để đặt cạnh model của mình là `accuracy / macro_f1 / kappa` ở hàng
  **`val-selected`** — đúng ba chỉ số `evaluate_drugbank` của `ddi_kg` và đúng cách chọn epoch của
  `AdvancedPipeline`. Hàng `authors` chỉ để tham khảo: nó chọn epoch bằng test nên luôn đẹp hơn,
  không dùng để so.
- `auc_micro` / `aupr_micro` thêm vào cho khớp bảng trong bài CMF-ELN.
- MUDI trong sheet dùng bốn cột `p / r / macro / micro`: `p` = `macro_precision`,
  `r` = `macro_recall`, `macro` = `macro_f1`, còn `micro` = `2pr/(p+r)` tính từ chính hai số đầu
  (driver gọi nó là `pr_f1`; **không** phải micro-F1 của sklearn, cái đó bằng đúng accuracy).
- Không phải đợi train xong: mỗi lần một split cải thiện trên val, driver in ngay một dòng
  `SHEET s0  p=... r=... macro=... micro=...  |  acc=... kappa=...` với dấu phẩy thập phân,
  copy thẳng vào sheet được. Cuối run có thêm một khối `dan thang vao sheet` gom cả ba split.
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


def emit(out, split, banner=None, target=None, swaps=None, extra_cells=()):
    """The same cells, with the config's SPLIT (and TARGET) line pointed at another dataset.
    swaps adds more config lines to rewrite, extra_cells are appended at the end."""
    cs = [dict(c, source=list(c["source"])) for c in cells]
    if banner:
        cs.insert(1, {"cell_type": "markdown", "metadata": {},
                      "source": banner.strip("\n").splitlines(True)})
    cs += [dict(c, source=list(c["source"])) for c in extra_cells]
    wanted = {"SPLIT   = ": ('"drugbank_random"', f'"{split}"')}
    if target:
        wanted["TARGET  = "] = ('"Interaction"', f'"{target}"')
    wanted.update(swaps or {})
    swapped = collections.Counter()
    for c in cs:
        for i, line in enumerate(c["source"]):
            for prefix, (old, new) in wanted.items():
                if line.startswith(prefix):
                    assert old in line, f"{prefix!r} no longer reads {old}"
                    c["source"][i] = line.replace(old, new, 1)
                    swapped[prefix] += 1
    assert all(swapped[p] == 1 for p in wanted), f"expected one line each, got {dict(swapped)}"
    nb = {"cells": cs,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                      "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}},
          "nbformat": 4, "nbformat_minor": 5}
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out.name} ({len(cs)} cells, SPLIT={split})")


MUDI_BANNER = r"""
> **Cảnh báo.** Notebook này chạy trên `mudi_random`, là split mình tự cắt lại từ MUDIv2.
> Model của mình **không** được chấm trên đó — `config/thesis_inference_config/mudi.yaml` đọc
> `MUDIv2_train/val` + `test_S0/S1/S2`. Số ở đây **không** điền vào bảng so sánh được; dùng
> `cmf-eln-official-mudi-s0s1s2.ipynb`. Giữ notebook này chỉ để tham khảo split ngẫu nhiên.

> ### Bản này đã đặt sẵn `SPLIT = "mudi_random"`, `TARGET = "Pharmacodynamics"`
>
> **Bảng "May mắn lớn" ở trên chỉ đúng cho DrugBank.** MUDI khác nhiều hơn MecDDI — đọc hết
> chỗ này trước khi lấy số, nhưng không phải sửa dòng nào.
>
> | | |
> |---|---|
> | Nhãn | `Pharmacodynamics`, **4 lớp** (No Interaction / Synergism / Antagonism / New Effect) — đúng `label_mappings.pd` và `target_columns` trong config MUDI của mình |
> | ID thuốc | MUDI ghi `Compound::DB04843`; giữ nguyên trong index, chỉ bỏ tiền tố khi tra file của tác giả và map SMILES |
> | Feature | **dựng lại** cho cả 1295 thuốc: 921 từ SMILES, 255 lấy lại từ chính file của tác giả (thuốc không có SMILES nhưng họ có), **119 để rỗng** |
> | Số dòng bỏ | **0** |
>
> **119 thuốc rỗng** là chỗ cần nói rõ khi viết bài: không có SMILES trong
> `drugbank_smiles_map.csv` *và* cũng không nằm trong danh sách 1710 của tác giả. Chúng vẫn ở
> trong index với feature `-1` — đúng cái giá trị "không có fact" mà chính code của họ dùng, và
> cũng là đúng trạng thái một thuốc bị che hoàn toàn trong cold start, nên model không gãy.
> Cách còn lại là vứt chúng đi, nhưng như thế **mất 16% số dòng** (787 832 → 665 123) và model
> của mình thì không vứt: config MUDI để `handle_missing: mean`, tức giữ dòng và lấy vector
> trung bình. Giữ dòng là lựa chọn gần với mình hơn.
>
> Kênh protein `dataset1` phủ 1093/1295 thuốc.
>
> **MUDI to gấp ~4 lần DrugBank** (410 576 dòng train, 787 832 dòng tổng). Ước theo tốc độ run
> DrugBank trên T4 (~25 s/epoch): khoảng **1,5–2 phút/epoch**, tức ~3 giờ cho 110 epoch một
> variant. Chạy cả `task1` lẫn `task2` là ~6 giờ. Trên DrugBank hai variant chênh nhau trong
> mức nhiễu seed, nên để `VARIANTS = ["task1"]` rồi dành quota cho seed thứ hai thì đáng hơn.
>
> `TARGET = "Pharmacokinetics"` thì **chạy không được**: cột đó ở MUDI có 7 giá trị
> (thêm `Unknown` và `Others`), không có cách quy về 5 lớp nào là hiển nhiên. Driver sẽ dừng và
> in ra 7 giá trị đó thay vì âm thầm bỏ dòng — muốn chạy thì tự quyết mỗi giá trị vào lớp nào.
"""

MUDI_OFFICIAL_BANNER = r"""
# MUDI — dùng đúng bộ S0/S1/S2 mà model của mình được chấm

**Đây là notebook MUDI để so sánh.** `cmf-eln-official-mudi.ipynb` (chạy trên `mudi_random`)
**không** so được: `mudi_random` là split mình tự cắt lại, model của mình chưa bao giờ chạy trên đó.

`config/thesis_inference_config/mudi.yaml` của repo đọc năm file này, lấy từ dataset Kaggle
`qaedtgyh/mudiv2-s0-s1-s2`:

| cờ của driver | file |
|---|---|
| `--train_csv` | `MUDIv2_train.csv` |
| `--val_csv` | `MUDIv2_val.csv` |
| `--test_s0_csv` | `test_S0.csv` |
| `--test_s1_csv` | `test_S1.csv` |
| `--test_s2_csv` | `test_S2.csv` |

**Một val cho cả ba setting.** Khác bảy file của DrugBank/MecDDI. Nên driver chọn **một** epoch
trên val đó rồi chấm cả ba file test tại epoch ấy — đúng như `track_metric: macro_f1` của mình.

**Luật chia S0/S1/S2**: một thuốc coi là "đã thấy" nếu nó có trong `MUDIv2_train` **hoặc**
`MUDIv2_val`. Luật này đã đối chiếu khớp tuyệt đối với thống kê Kaggle in ra cho chính file của
họ: `test_S0` có 990 thuốc, 1293 dòng nhãn PD ngoài hai lớp lớn nhất, 348 dòng Adverse Effects
ngoài giá trị phổ biến nhất, và `test_S2` có đúng 38 220 dòng.

| phase | dòng | thuốc | thuốc chưa có trong train |
|---|---|---|---|
| train | 346 859 | 1091 | — |
| val | 113 886 | 1094 | 8 |
| test_S0 | 130 298 | 990 | 8 |
| test_S1 | 174 886 | 1186 | 204 |
| test_S2 | 38 220 | 196 | 196 |

**Số sẽ thấp, đó là đúng.** Phân bố nhãn lệch rất nặng giữa train và test: train có 48,1%
`No Interaction`, còn **test_S0 có tới 96,9%**. Model học trên 48/43 rồi bị chấm trên tập 97% một
lớp nên sẽ đoán thừa lớp hiếm → recall cao, precision thấp. Mọi dòng baseline MUDI trong sheet đều
mang chữ ký đó (MLP p 19,69 / r 80,82; EmerGNN p 10,74 / r 93,92). Nếu run này ra precision ~90
thì tức là đã chạy nhầm sang `mudi_random`.
"""

emit(OUT, "drugbank_random")
emit(OUT_MECDDI, "mecddi_random", MECDDI_BANNER)
emit(OUT_MUDI, "mudi_random", MUDI_BANNER, target="Pharmacodynamics")
emit(OUT_MUDI_OFF, "mudi_official", MUDI_OFFICIAL_BANNER, target="Pharmacodynamics",
     swaps={"METRIC    = ": ('"sklearn"', '"mudi_pd"'),
            # run nay ton 5h; de no ghi luon ckpt + du doan thi lan sau khoi train lai
            "DUMP_DIR  = ": ('""', '"/kaggle/working/preds"')})
print(f"driver {len(DRIVER.read_text(encoding='utf-8'))} chars")


# ---------------------------------------------------------------------------------------------
# Notebook thu nam: khong de lay so dien vao bang, ma de tra loi "so do tu dau ra"
# ---------------------------------------------------------------------------------------------
OUT_MUDI_INFER = HERE / "cmf-eln-mudi-infer.ipynb"
ANALYZER = HERE / "analyze_mudi_preds.py"

_md = lambda s: {"cell_type": "markdown", "metadata": {},
                 "source": s.strip("\n").splitlines(True)}
_code = lambda s: {"cell_type": "code", "execution_count": None, "metadata": {},
                   "outputs": [], "source": s.strip("\n").splitlines(True)}

MUDI_INFER_BANNER = r"""
# CMF-ELN trên MUDI — mổ kết quả, không phải lấy số

Notebook này chạy **đúng** setup của `cmf-eln-official-mudi-s0s1s2.ipynb` (5 file gốc
`MUDIv2_train/val` + `test_S0/S1/S2`, cold start `split`, chỉ che kênh protein), nhưng thêm
`DUMP_DIR`: ở epoch được chọn theo val, nó ghi ra

* `pred_<tag>_<setting>.npz` — từng dòng test: hai thuốc, nhãn thật, 4 xác suất mô hình trả về
* `ckpt_<tag>_<setting>.pt` — trọng số ở đúng epoch đó

rồi chạy `analyze_mudi_preds.py` trên các file ấy.

**Câu hỏi nó trả lời:** macro-F1 của S2 (38,69) là mô hình thật sự khái quát sang thuốc mới,
hay chỉ là ăn theo phân phối nhãn.

Mấy con số đã biết trước khi chạy, tính thẳng từ `test_S2.csv`:

| | S0 | S1 | S2 |
|---|---|---|---|
| dòng | 130.298 | 174.886 | 38.220 |
| cặp khác nhau | 65.149 | 87.443 | **19.110 = C(196,2), đủ mọi cặp của 196 thuốc** |
| *No Interaction* | 96,9 % | 54,9 % | 83,0 % |
| luôn đoán *No Interaction* | acc 96,85 · macro-F1 **24,60** | 54,93 · **17,73** | 83,00 · **22,68** |
| CMF-ELN task1 | 96,35 · **72,13** | 69,58 · **54,45** | 74,88 · **38,69** |
| so với mức sẵn có | 2,93× | 2,18× (so prior-random 24,95 thì 2,18×) | **1,71×** |

Tức là ở S2 accuracy của model (74,88) còn **thấp hơn** mức đoán bừa một lớp (83,00). Notebook
này đi tìm xem 38,69 ấy do lớp nào gánh.

**Hai cách chạy**

1. `LOAD_CKPT = ""` → train lại task1 (~2,5 h T4), dump rồi phân tích.
2. Đã có ckpt từ lần trước (attach thư mục output cũ làm dataset) → điền đường dẫn vào
   `LOAD_CKPT`, nó bỏ qua train, chỉ infer, khoảng 10 phút.
"""

MUDI_INFER_CELLS = [
    _md(r"""
## Mổ dự đoán

Script dưới đây chỉ đọc `pred_*.npz`, không cần GPU, không cần model, không cần file split gốc.
"""),
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
     "source": ("%%writefile analyze_mudi_preds.py\n"
                + ANALYZER.read_text(encoding="utf-8")).splitlines(True)},
    _code(r'''
import subprocess, sys
subprocess.run([sys.executable, "analyze_mudi_preds.py", "--dump_dir", DUMP_DIR,
                "--options", MUDI_OPT], check=True)
'''),
    _md(r"""
## Đọc bảng trên thế nào

* **"mức sẵn có"** — điểm của một mô hình không học gì. Nếu macro-F1 của CMF-ELN không hơn hẳn
  dòng này thì con số trong bảng so sánh không nói lên điều gì về thuốc mới.
* **"gộp vào macro"** — mỗi lớp đóng góp `F1/4` vào macro-F1. Nếu phần lớn 38,69 đến từ
  *No Interaction* (lớp chiếm 83 %) thì đó là phân phối nhãn, không phải khả năng dự đoán tương tác.
* **"bỏ lớp No Interaction ra"** — macro-F1 của 3 lớp tương tác thật. Đây mới là con số nên trích
  khi viết phần phân tích.
* **"hai chiều của cùng một cặp"** — MUDI xếp mỗi cặp hai lần, (A,B) và (B,A). 18,9 % số cặp ở S2
  có nhãn khác nhau giữa hai chiều, nên một mô hình đối xứng chắc chắn sai một nửa phần đó.
* **"lỗi dồn về thuốc nào"** — S2 là ma trận đầy của 196 thuốc, mỗi thuốc nằm trong 195 cặp
  (390 dòng). Đoán sai một thuốc là mất ngay 390 dòng, nên phương sai giữa các seed sẽ lớn.
"""),
]

emit(OUT_MUDI_INFER, "mudi_official", MUDI_INFER_BANNER, target="Pharmacodynamics",
     swaps={"VARIANTS = ": ('["task1", "task2"]', '["task1"]'),
            "METRIC    = ": ('"sklearn"', '"mudi_pd"'),
            "DUMP_DIR  = ": ('""', '"/kaggle/working/preds"')},
     extra_cells=MUDI_INFER_CELLS)
