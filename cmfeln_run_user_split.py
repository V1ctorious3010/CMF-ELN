"""Run the official CMF-ELN code on this repo's S0/S1/S2 splits.

CMF-ELN: "A Cross-Modal-Fused End-to-end Learning Network for Cold-Start Drug-Drug Interaction
Prediction", KDD '26, arXiv 2607.02928. Official code: https://github.com/lhx-cmd/CMF-ELN

What comes from the authors, untouched
    * the model: ``code/<data_id>/modeltask1.py`` or ``modeltask2.py`` is imported as it ships
      (GCNEncoder, Model1-4, FusionLayer1). Not a line of it is reimplemented here.
    * the four feature files ``datasets/<data_id>/dataset{1,2,3,4}.txt`` and the drug index
      ``DB<data_id>.txt``, read by a copy of their own ``read_dataset`` and feature-matrix code.
    * every hyperparameter and the loss: lr, weight decay, dropout, embedding size, batch size,
      epochs, the ``30 / 0.8 / 0.06 / 0.06 / 0.06`` loss weights of task1 and the
      ``main_weight / aux_weight`` schedule of task2, Adam, and each script's own scheduler.

What this script replaces
    * the DDI pairs. The authors read ``DB_DDI.csv`` and cut it into 5 folds of drugs themselves
      (``j % 5`` over the drugs of each class). We instead read this repo's seven split files
      ``train / val_s{0,1,2} / test_s{0,1,2}.csv``, so the baseline is scored on exactly the pairs
      and labels our own model is scored on. MUDI is the exception: it does not ship seven files
      but ``MUDIv2_train.csv``, one ``MUDIv2_val.csv`` and ``test_S{0,1,2}.csv``, which is what
      config/thesis_inference_config/mudi.yaml reads. Name those five with ``--train_csv`` and
      friends and the run follows that layout instead; ``mudi_random`` is a split of our own and
      is NOT what our model was scored on, so do not use it to compare.
    * epoch selection. Their ``train_gpu`` keeps the epoch with the best **test** score
      (``if test_score == max(test_list)`` in task1, the same on test accuracy plus early stopping
      in task2). That is model selection on the test set. The headline numbers here are selected
      on ``val_s{0,1,2}`` instead, per split, the way ``AdvancedPipeline`` does it for our model.
      Under the MUDI layout there is only one val set, so one epoch is picked on it and all three
      test files are scored at that epoch -- what ``track_metric: macro_f1`` does for our model.
      The authors' own protocol is still reported, as ``protocol_authors``, so the gap is visible.
    * which drugs own visible facts (``--cold_start``). CMF-ELN as published lets every drug keep
      its own four channels in every phase, so a "new" drug still arrives with its enzymes and
      transporters annotated. ``KGDrugEncoder`` of ddi_kg does not: under ``cold_start: full`` only
      the drugs of ``train`` have visible KG facts, in **every** phase including training, and a
      fact is visible only if every drug it touches is. Scoring our masked model against their
      unmasked one is not a comparison, so this script reproduces the same masking. See
      "Cold start" below.

Drugs of our split that the authors' drug index does not list are dropped, and the script prints
how many rows that costs; on ``drugbank_random`` it is one drug and 67 of 188509 rows.

On MecDDI that loss is not negligible: their index covers only 1235 of its 1577 drugs, which costs
27% of the pairs and empties three classes out of ``train``. Do not run MecDDI off their files.
``build_cmfeln_features.py`` rebuilds all four channels for a split's own drug list -- the three
molecular channels from SMILES with the authors' own recipe, the protein channel reindexed from
their file -- and ``--data_dir`` points this script at the result. ``--event_num`` is then required,
since the class count comes from the split (MecDDI 103, DrugBank 86).

Cold start
    ``--cold_start`` mirrors ``model.protein_kg_encoder.cold_start`` of ddi_kg:

        split  (default, and the setting our runs use) train's drugs plus the drugs of the phase
               being run. A new drug keeps its own facts, but only inside its own split, and the
               training graph still shows train's drugs alone.
        full   every phase, training included, shows only the facts of drugs that occur in
               train.csv, so a drug of S1/S2 carries no KG fact at all.
        none   no masking, i.e. CMF-ELN exactly as published: every drug keeps its facts in every
               phase. Use it to reproduce their paper, never to fill a row next to a masked run of
               our model.

    ``--cold_start_channels`` picks which of the four channels the mask applies to; the default,
    ``dataset1``, is the protein channel alone. That is the honest mapping: in ddi_kg the thing
    that gets hidden is the KG (drug-protein) side, while the molecular side (SMILES / ChemBERTa,
    or the molecular graph) stays available for every drug, new ones included. Morgan bits, MACCS
    keys and BRICS fragments are the molecular side of CMF-ELN, so they stay too. Pass
    ``--cold_start_channels all`` to hide the structural channels as well, which is the right
    comparison only for our runs that put substructures *into* the KG.

    Not ported: ``drop_drug_p``, the drug-dropout our KG encoder applies while training. That is a
    design choice of our model, not a protocol, so adding it here would be improving their model.

    python cmfeln_run_user_split.py --repo <clone of CMF-ELN> \
        --split_dir <.../drugbank_random> --variant task1

Lives in the ddi-baselines repo, outside ddi_kg: it touches none of that repo's code. The Kaggle
notebook carries a copy of this file in a ``%%writefile`` cell, generated by ``build_notebook.py``,
so the two never drift.
"""

import os

# their task1.py sets these before CUDA is initialised; keep that order
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn import metrics  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset

# chay bang 'python -I' thi thu muc cua script khong tu vao sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:                       # cach tinh metric cua ddi_kg, chep nguyen van
    import mudi_pd_metric
except ImportError:        # chi can khi --metric mudi_pd
    mudi_pd_metric = None  # noqa: E402

SPLIT_NAMES = ["train", "val_s0", "val_s1", "val_s2", "test_s0", "test_s1", "test_s2"]
SETTINGS = ["s0", "s1", "s2"]

LABEL_MAPPINGS = {
    "Pharmacodynamics": {"No Interaction": 0, "Synergism": 1, "Antagonism": 2, "New Effect": 3},
    "Pharmacokinetics": {"No Interaction": 0, "Excretion": 1, "Metabolism": 2,
                         "Absorption": 3, "Distribution": 4},
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True, help="clone of github.com/lhx-cmd/CMF-ELN")
    p.add_argument("--split_dir", default="", help="folder with train.csv, val_s0.csv, ...")
    # MUDI's own layout: one val file for all three settings, one file per test setting, the way
    # config/thesis_inference_config/mudi.yaml names them. Give all five or none.
    p.add_argument("--train_csv", default="")
    p.add_argument("--val_csv", default="")
    p.add_argument("--test_s0_csv", default="")
    p.add_argument("--test_s1_csv", default="")
    p.add_argument("--test_s2_csv", default="")
    p.add_argument("--variant", choices=["task1", "task2"], default="task1",
                   help="which of the authors' two scripts to follow (task1 = their S1 setup, "
                        "task2 = their S2 setup; they are different models)")
    p.add_argument("--data_id", default="1710", help="1710 (86 classes) or 1409 (4 classes); "
                                                     "also picks which code/<id> model to import")
    p.add_argument("--data_dir", default="",
                   help="take the four feature files and the drug index from here instead of the "
                        "authors' datasets/<data_id>; use it with the files build_cmfeln_features.py "
                        "writes, e.g. for MecDDI, whose drugs their own files only 78%% cover")
    p.add_argument("--target", default="Interaction")
    p.add_argument("--cold_start", choices=["split", "full", "none"], default="split",
                   help="which drugs own visible facts, mirroring ddi_kg's protein_kg_encoder "
                        "(split = our runs' setting: train's drugs plus the phase's own; "
                        "full = train drugs only, in every phase; none = CMF-ELN as published)")
    p.add_argument("--cold_start_channels", default="dataset1",
                   help="comma-separated channels the mask applies to, or 'all' "
                        "(default dataset1 = the protein channel, the KG side)")
    p.add_argument("--test_includes_val", action="store_true",
                   help="mirrors ddi_kg's test_includes_val: let test phases also see val drugs' "
                        "facts (their runs leave this off)")
    p.add_argument("--out", default="cmfeln_results.json")
    # error analysis: the predictions themselves, and the weights that made them
    p.add_argument("--dump_dir", default="",
                   help="write pred_<tag>_<setting>.npz (pair, truth, 4 probabilities) and "
                        "ckpt_<tag>_<setting>.pt at each setting's best val epoch")
    p.add_argument("--no_ckpt", action="store_true",
                   help="with --dump_dir: write the npz but not the 30 MB checkpoint")
    p.add_argument("--metric", choices=["sklearn", "mudi_pd"], default="sklearn",
                   help="sklearn = macro tren ca 4 lop, moi dong doc lap (mac dinh). "
                        "mudi_pd = dung cach cua ddi_kg nhanh exp/ablation-hypergraph: cham "
                        "theo cap hai chieu va BO lop 'No Interaction' khoi macro/micro. "
                        "Chon epoch cung doi theo (option 1, giong track_metric cua ho)")
    p.add_argument("--mudi_options", default="1",
                   help="voi --metric mudi_pd: option nao cua ho duoc cham, ngan boi dau phay. "
                        "Mac dinh 1 -- do la option 'get_metric_value' dung de chon epoch. "
                        "Dua '1,2,3' neu muon xem ca ba")
    p.add_argument("--load_ckpt", default="",
                   help="skip training: load this checkpoint and score the three test files. "
                        "One path, or three comma-separated (s0,s1,s2)")
    p.add_argument("--wandb_run", default="", help="run name; empty = do not log to wandb")
    p.add_argument("--wandb_project", default="DDI_NCKH_2025")
    p.add_argument("--wandb_entity",
                   default="tunglamngo-univesity-of-engineering-and-technology-vnu")
    p.add_argument("--eval_chunk", type=int, default=8192)
    # ---- the authors' own argparse defaults; None = take the variant's value ----
    p.add_argument("--epoches", type=int, default=110)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--weigh_decay", type=float, default=1e-8)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--event_num", type=int, default=None)
    p.add_argument("--n_drug", type=int, default=None)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--embedding_num", type=int, default=128)
    args = p.parse_args(argv)
    if args.lr is None:                      # task1.py: 6e-4, task2.py: 1e-3
        args.lr = 6e-4 if args.variant == "task1" else 1e-3
    if args.n_drug is None and not args.data_dir:
        args.n_drug = int(args.data_id)          # theirs are named after their drug count
    if args.event_num is None:
        if args.data_dir:
            raise SystemExit("--event_num is required with --data_dir: the class count comes from "
                             "the split, not from --data_id (MecDDI has 103, DrugBank 86)")
        args.event_num = 86 if args.data_id == "1710" else 4
    return args


def set_seed(seed):
    """Their task1.py, verbatim in effect (warn_only: GCNConv's scatter has no deterministic
    CUDA kernel, so their own ``use_deterministic_algorithms(True)`` would abort the run)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False


# --------------------------------------------------------------------------------------------
# the authors' data code, copied from code/<data_id>/task1.py main() so the feature matrices are
# built exactly as they build them
# --------------------------------------------------------------------------------------------

def find_drug_list(data_dir, data_id):
    """The drug index file. Theirs is DB<data_id>.txt; ours is named after its own drug count."""
    named = data_dir / f"DB{data_id}.txt"
    if named.exists():
        return named
    hits = [p for p in sorted(data_dir.glob("DB*.txt"))]
    if len(hits) == 1:
        return hits[0]
    raise FileNotFoundError(
        f"no drug index in {data_dir}: expected {named.name}" if not hits else
        f"several drug indexes in {data_dir}: {[p.name for p in hits]}; keep one")


def read_dataset(drug_name_id, num, path_prefix, sep):
    kg = defaultdict(list)
    tails = {}
    relations = {}
    filename = path_prefix + "dataset" + str(num) + ".txt"
    with open(filename, encoding="utf8") as reader:
        for line in reader:
            string = line.rstrip().split(sep, 2)
            head, tail, relation = string[0], string[1], string[2]
            if tail not in tails:
                tails[tail] = len(tails)
            if relation not in relations:
                relations[relation] = len(relations)
            kg[drug_name_id[head]].append((tails[tail], relations[relation]))
    return kg, len(tails), len(relations)


def build_features(dataset, tail_len, drug_n):
    """Their loop over the four KGs: a -1-filled drug x tail matrix per channel, the bipartite
    edge_index, and the per-edge relation label that the auxiliary loss is trained on."""
    feats, edge_index, real_edge = {}, {}, {}
    for k in ("dataset1", "dataset2", "dataset3", "dataset4"):
        feats[k] = np.full((drug_n, tail_len[k]), -1.0, dtype=float)
        edge_index[k] = [[], []]
        real_edge[k] = []
    n_classes_1 = set()
    for p, k in enumerate(("dataset1", "dataset2", "dataset3", "dataset4")):
        for i in dataset[k].keys():
            for j in dataset[k][i]:
                label = j[1] if p == 0 else 1
                feats[k][i][j[0]] = label
                edge_index[k][0].append(i)
                edge_index[k][1].append(drug_n + j[0])
                real_edge[k].append(label)
                if p == 0:
                    n_classes_1.add(label)
    for k in feats:
        edge_index[k] = torch.tensor(edge_index[k])
        real_edge[k] = torch.tensor(real_edge[k])
    return feats, edge_index, real_edge, len(n_classes_1)


# --------------------------------------------------------------------------------------------
# our splits
# --------------------------------------------------------------------------------------------

def split_paths(args):
    """Which csv each phase reads, and whether the three settings share one val file.

    Two layouts. The *advanced* one -- ``--split_dir`` holding train.csv, val_s0.csv, ... -- is
    what drugbank_random and mecddi_random use, and the epoch is then picked per setting on that
    setting's own val. MUDI ships the other one: a single MUDIv2_val.csv plus test_S0/S1/S2.csv,
    which is what config/thesis_inference_config/mudi.yaml points at. There the epoch is picked
    once, on that one val, and all three test files are scored at it -- the same thing our own
    pipeline does with track_metric: macro_f1.
    """
    explicit = {"train": args.train_csv, "val": args.val_csv, "test_s0": args.test_s0_csv,
                "test_s1": args.test_s1_csv, "test_s2": args.test_s2_csv}
    if any(explicit.values()):
        missing = [f"--{k}_csv" for k, v in explicit.items() if not v]
        if missing:
            raise SystemExit(f"the MUDI layout needs all five files; missing: {missing}")
        paths = {"train": Path(explicit["train"])}
        for s in SETTINGS:
            paths[f"val_{s}"] = Path(explicit["val"])
            paths[f"test_{s}"] = Path(explicit[f"test_{s}"])
        return paths, True
    if not args.split_dir:
        raise SystemExit("give --split_dir, or the five --*_csv files of the MUDI layout")
    return {name: Path(args.split_dir) / f"{name}.csv" for name in SPLIT_NAMES}, False


def load_splits(paths, target, drug_index):
    frames, pairs, labels = {}, {}, {}
    dropped_rows, dropped_drugs = 0, set()
    seen = {}
    for name in SPLIT_NAMES:
        path = paths[name]
        if path in seen:        # the shared val file: read and count it once
            src = seen[path]
            frames[name], pairs[name], labels[name] = frames[src], pairs[src], labels[src]
            continue
        seen[path] = name
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: this is not an 'advanced' split folder")
        df = pd.read_csv(path, low_memory=False)
        if target not in df.columns:
            raise ValueError(f"{path} has no column {target!r}; columns: {list(df.columns)}")
        known = df["Drug1"].isin(drug_index) & df["Drug2"].isin(drug_index)
        dropped_drugs |= ({d for d in df.loc[~known, "Drug1"] if d not in drug_index}
                          | {d for d in df.loc[~known, "Drug2"] if d not in drug_index})
        dropped_rows += int((~known).sum())
        df = df[known]
        frames[name] = df
        pairs[name] = np.stack([df["Drug1"].map(drug_index).to_numpy(np.int64),
                                df["Drug2"].map(drug_index).to_numpy(np.int64)], 1)
        col = df[target]
        if target in LABEL_MAPPINGS:
            mapped = col.map(LABEL_MAPPINGS[target])
            if mapped.isna().any():
                unknown = sorted(set(col[mapped.isna()].astype(str)))
                raise ValueError(
                    f"{path}: column {target!r} holds {len(unknown)} value(s) LABEL_MAPPINGS does "
                    f"not cover: {unknown[:8]}. MUDI's Pharmacokinetics has 7 values ('Unknown', "
                    f"'Others' on top of the 5 here) and no agreed mapping -- say which class each "
                    f"is, or run --target Pharmacodynamics, which our own configs use.")
            col = mapped
        labels[name] = col.to_numpy(np.int64)
    print(f"dropped {dropped_rows} row(s) over {len(dropped_drugs)} drug(s) the authors' index "
          f"does not list: {sorted(dropped_drugs)[:10]}")
    # ddi_kg's collect_split_drugs: the drugs of a phase are both columns of that phase's file
    split_drugs = {name: set(np.unique(pairs[name]).tolist()) for name in SPLIT_NAMES}
    for name in SPLIT_NAMES:
        new = len(split_drugs[name] - split_drugs["train"])
        print(f"  {name:8s} {len(labels[name]):7d} rows, "
              f"{len(np.unique(labels[name])):3d} classes, "
              f"{len(split_drugs[name]):4d} drugs ({new} not in train)")
    return frames, pairs, labels, split_drugs


# --------------------------------------------------------------------------------------------
# cold start: the same masking ddi_kg's KGDrugEncoder applies, see the module docstring
# --------------------------------------------------------------------------------------------

def phase_visible(phase, cold_start, split_drugs, n_drug, test_includes_val):
    """Bool [n_drug]: drugs whose facts ``phase`` may see. None = no masking at all.

    Mirrors ``KGDrugEncoder._phase_mask``: train drugs always; under ``split`` also the drugs of
    the phase being run; under either mode also val's drugs in test phases when asked.
    """
    if cold_start == "none":
        return None
    visible = np.zeros(n_drug, dtype=bool)
    visible[list(split_drugs["train"])] = True
    if phase == "train":
        return visible
    if cold_start == "split":
        visible[list(split_drugs[phase])] = True
    if test_includes_val and phase.startswith("test"):
        for name in SPLIT_NAMES:
            if name.startswith("val"):
                visible[list(split_drugs[name])] = True
    return visible


def mask_channel(feats, edge_index, real_edge, visible):
    """One channel restricted to ``visible`` drugs: an edge survives only if its drug is visible,
    and a hidden drug's feature row goes back to the -1 fill the authors use for "no fact".

    The tail side is ``feats.T`` inside their encoder, so blanking the row hides the fact from
    both ends -- the rule ddi_kg states as "a fact is visible only if every drug it touches is".
    """
    keep = torch.from_numpy(visible[edge_index[0].numpy()])
    blanked = feats.copy()
    blanked[~visible] = -1.0
    return blanked, edge_index[:, keep], real_edge[keep]


class PhaseGraphs:
    """Installs a phase's masked channels into the authors' encoders before a forward pass.

    Their ``GCNEncoder`` keeps ``drug_features`` / ``chemical_features`` / ``edge_index`` as plain
    attributes, so swapping them is enough; nothing in their code is edited. Variants are cached by
    the identity of the mask, so ``cold_start=full`` builds exactly one (every phase shares the
    train mask) and only ``split`` builds one per phase.
    """

    CHANNELS = ("dataset1", "dataset2", "dataset3", "dataset4")

    def __init__(self, net, feats, edge_index, real_edge, masked_channels, device):
        self.net, self.device = net, device
        self.feats, self.edge_index, self.real_edge = feats, edge_index, real_edge
        self.masked = set(masked_channels)
        self.cache = {}
        self.installed = None

    def _variant(self, visible):
        key = "none" if visible is None else visible.tobytes()
        if key not in self.cache:
            built = {}
            for k in self.CHANNELS:
                if visible is None or k not in self.masked:
                    f, ei, re_ = self.feats[k], self.edge_index[k], self.real_edge[k]
                else:
                    f, ei, re_ = mask_channel(self.feats[k], self.edge_index[k],
                                              self.real_edge[k], visible)
                built[k] = (torch.tensor(f).to(self.device),
                            torch.tensor(f.T).to(self.device),
                            ei.to(self.device), re_.to(self.device))
            self.cache[key] = built
            if visible is not None:
                kept = {k: len(built[k][3]) for k in self.masked}
                total = {k: len(self.real_edge[k]) for k in self.masked}
                print(f"    cold-start variant: {int(visible.sum())} visible drugs, edges kept "
                      + ", ".join(f"{k} {kept[k]}/{total[k]}" for k in sorted(self.masked)))
        return self.cache[key]

    def install(self, visible):
        """Returns {channel: per-edge label tensor} for the auxiliary loss of this phase."""
        built = self._variant(visible)
        if built is not self.installed:
            for i, k in enumerate(self.CHANNELS):
                enc = self.net[i].autoencoder
                enc.drug_features, enc.chemical_features, enc.edge_index, enc.real_edge = built[k]
            self.installed = built
        return {k: built[k][3] for k in self.CHANNELS}


def pct(x):
    """A number the way the result sheet holds it: x100, comma for the decimal point."""
    return f"{x * 100:.2f}".replace(".", ",")


SHEET_COLUMNS = {
    # dataset block in the sheet -> the keys that fill its columns, in order
    "MUDI, bon cot p / r / macro / micro": ("macro_precision", "macro_recall",
                                            "macro_f1", "pr_f1"),
    "DrugBank / MecDDI, ba cot acc / macro-f1 / kappa": ("accuracy", "macro_f1", "kappa"),
}


MUDI_COLUMNS = {
    # cach ddi_kg cham MUDI: p/r la micro cua 3 lop tuong tac, 'No Interaction' bi bo ra.
    # config mudi.yaml cua ho bat ca ba option; option 1 la cai 'get_metric_value' dung de chon
    # epoch, nhung ca ba deu duoc ghi lai, nen in het de khoi doan.
    "MUDI option 1 (track_metric chon epoch bang cai nay), p / r / macro / micro":
        ("mudi_p", "mudi_r", "mudi_macro", "mudi_micro"),
    "MUDI option 2, p / r / macro / micro":
        ("mudi_o2_p", "mudi_o2_r", "mudi_o2_macro", "mudi_o2_micro"),
    "MUDI option 3, p / r / macro / micro":
        ("mudi_o3_p", "mudi_o3_r", "mudi_o3_macro", "mudi_o3_micro"),
}


def sheet_blocks(m):
    """Khoi nao dien duoc tu dict metric nay."""
    if not any(k.startswith("mudi_") for k in m):
        return SHEET_COLUMNS
    return {name: keys for name, keys in MUDI_COLUMNS.items() if keys[0] in m}


def sheet_line(m):
    """One split's numbers in both layouts, ready to copy into either block of the sheet."""
    if "mudi_macro" in m:
        return ("p=" + pct(m["mudi_p"]) + " r=" + pct(m["mudi_r"])
                + " macro=" + pct(m["mudi_macro"]) + " micro=" + pct(m["mudi_micro"])
                + "  |  sklearn 4 lop: macro=" + pct(m["macro_f1"])
                + " acc=" + pct(m["accuracy"]))
    return ("p=" + pct(m["macro_precision"]) + " r=" + pct(m["macro_recall"])
            + " macro=" + pct(m["macro_f1"]) + " micro=" + pct(m["pr_f1"])
            + "  |  acc=" + pct(m["accuracy"]) + " kappa=" + pct(m["kappa"]))


def dump_predictions(dump_dir, tag, setting, epoch, pairs_np, y, score, db_list,
                     net=None, logit=None):
    """Everything an error analysis needs, and nothing it does not: who the pair was, what the
    label was, and the four probabilities the model gave it. float16 keeps the file small."""
    d = Path(dump_dir)
    d.mkdir(parents=True, exist_ok=True)
    npz = d / f"pred_{tag}_{setting}.npz"
    np.savez_compressed(npz, drug1=pairs_np[:, 0].astype(np.int32),
                        drug2=pairs_np[:, 1].astype(np.int32),
                        y=np.asarray(y, dtype=np.int16), prob=score.astype(np.float32),
                        epoch=np.int32(epoch),
                        # option 3 cua ho softmax lai logit, nen giu ca logit goc
                        **({} if logit is None else {"logit": logit.astype(np.float32)}))
    names = d / "drug_names.json"
    if not names.exists():        # the index the two drug columns point into
        names.write_text(json.dumps(db_list), encoding="utf-8")
    if net is not None:
        torch.save(net.state_dict(), d / f"ckpt_{tag}_{setting}.pt")
    print(f"    dumped {npz.name} ({len(y)} rows, epoch {epoch})")


def evaluate_split(net, pairs_np, y, event_num, device, chunk, mudi=False,
                   mudi_options=(1,)):
    net.eval()
    scores, raw = [], []
    with torch.no_grad():
        for s in range(0, len(y), chunk):
            x = torch.LongTensor(pairs_np[s:s + chunk]).to(device)
            logits = net(x)[0]
            scores.append(F.softmax(logits, dim=1).cpu().numpy())
            if mudi:            # option 3 cua ho softmax lai logit, nen phai giu logit goc
                raw.append(logits.cpu().numpy())
    score = np.concatenate(scores) if scores else np.zeros((0, event_num))
    pred = score.argmax(1)
    out = {
        "accuracy": float(metrics.accuracy_score(y, pred)),
        "macro_f1": float(metrics.f1_score(y, pred, average="macro", zero_division=0)),
        "kappa": float(metrics.cohen_kappa_score(y, pred, labels=list(range(event_num)))),
        "macro_precision": float(metrics.precision_score(y, pred, average="macro",
                                                         zero_division=0)),
        "macro_recall": float(metrics.recall_score(y, pred, average="macro", zero_division=0)),
    }
    # The result sheet's MUDI block calls this fourth number "micro". It is NOT sklearn's
    # micro-F1 -- for a single-label task that equals accuracy. It is the F1 built from the
    # two macro numbers above, which is what every row of that sheet is: 2pr/(p+r).
    pr = out["macro_precision"] + out["macro_recall"]
    out["pr_f1"] = float(2 * out["macro_precision"] * out["macro_recall"] / pr) if pr else 0.0
    if mudi:
        # cham lai dung cach ddi_kg cham: theo cap hai chieu, bo lop 'No Interaction'
        out.update(mudi_pd_metric.flat_scores_fast(
            y, pred, np.concatenate(raw) if raw else np.zeros((0, event_num)),
            options=mudi_options))
    present = np.unique(y)
    if len(present) > 1:
        onehot = np.eye(event_num)[y][:, present]
        p = score[:, present]
        for average in ("micro", "macro"):
            try:
                out[f"auc_{average}"] = float(metrics.roc_auc_score(onehot, p, average=average))
                out[f"aupr_{average}"] = float(
                    metrics.average_precision_score(onehot, p, average=average))
            except ValueError:
                pass
    return out, score, (np.concatenate(raw) if raw else None)


def main(argv=None):
    args = parse_args(argv)
    repo = Path(args.repo)
    code_dir = repo / "code" / args.data_id
    data_dir = Path(args.data_dir) if args.data_dir else repo / "datasets" / args.data_id
    path_prefix = str(data_dir) + os.sep
    drug_list = find_drug_list(data_dir, args.data_id)
    for path in (code_dir / f"model{args.variant}.py", drug_list):
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: is --repo a clone of lhx-cmd/CMF-ELN?")

    set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}, variant: {args.variant}, data_id: {args.data_id}")

    sys.path.insert(0, str(code_dir))
    model_mod = __import__(f"model{args.variant}")
    model_mod.device = str(device)          # the module hardcodes 'cuda:0' at import time
    Model1, Model2 = model_mod.Model1, model_mod.Model2
    Model3, Model4 = model_mod.Model3, model_mod.Model4
    FusionLayer1 = model_mod.FusionLayer1
    print(f"model from {model_mod.__file__}")

    # ---- drug index and the four feature KGs, all theirs -------------------------------------
    with open(drug_list, encoding="utf-8") as f:
        db_list = [line.strip() for line in f if line.strip()]
    drug_index = {d: i for i, d in enumerate(db_list)}
    if args.n_drug is None:
        args.n_drug = len(drug_index)
    assert len(drug_index) == args.n_drug, f"{len(drug_index)} drugs != --n_drug {args.n_drug}"
    # only their 1409 folder is comma-separated; ours and their 1710 use '//'
    sep = "," if (not args.data_dir and args.data_id == "1409") else "//"
    dataset, tail_len = {}, {}
    for num in (1, 2, 3, 4):
        kg, n_tail, n_rel = read_dataset(drug_index, num, path_prefix, sep)
        dataset[f"dataset{num}"], tail_len[f"dataset{num}"] = kg, n_tail
        print(f"  dataset{num}: {len(kg)} drugs, {n_tail} tails, {n_rel} relations")
    feats, edge_index, real_edge, n_classes_1 = build_features(dataset, tail_len, args.n_drug)

    paths, shared_val = split_paths(args)
    frames, pairs, labels, split_drugs = load_splits(paths, args.target, drug_index)
    if shared_val:
        print(f"  one val file for all three settings ({paths['val_s0'].name}): the epoch is "
              f"picked once on it, then every test file is scored at that epoch")

    mudi = args.metric == "mudi_pd"
    sel_key = "mudi_macro" if mudi else "macro_f1"
    mudi_options = tuple(int(o) for o in args.mudi_options.split(",") if o.strip())
    if mudi and 1 not in mudi_options:
        raise SystemExit("--mudi_options phai co option 1: epoch duoc chon bang macro cua no")
    if mudi:
        if mudi_pd_metric is None:
            raise SystemExit("--metric mudi_pd can file mudi_pd_metric.py nam canh driver")
        print("metric: cach cua ddi_kg (exp/ablation-hypergraph, mudi_metric.py) -- cham theo "
              "cap hai chieu, bo lop 'No Interaction' khoi macro/micro; chon epoch bang "
              "mudi_macro (option 1)")
        for name in SPLIT_NAMES:
            if name == "train":          # train khong di qua metric, va no le dong
                continue
            ok, why = mudi_pd_metric.is_paired_layout(pairs[name][:, 0], pairs[name][:, 1])
            if not ok:
                raise SystemExit(
                    f"{paths[name].name} khong xep theo cap hai chieu ({why}). Cach cham cua ho "
                    "cat doi file roi ghep dong i voi dong i+n/2; file khong dung thu tu do thi "
                    "moi con so deu sai. Dung --metric sklearn, hoac sap lai file.")
        print(f"  ca {len(SPLIT_NAMES) - 1} file eval deu xep [chieu thuan][chieu nghich]: OK")

    # ---- the authors' network, built exactly as their script builds it ------------------------
    # note the first two positional arguments are swapped at their call site and swapped back
    # inside Model*, so this mirrors their code rather than "fixing" it
    in_channels = 512 if args.variant == "task1" else 768
    emb = args.embedding_num
    out_dim = emb if args.variant == "task1" else 256
    net = nn.Sequential(
        Model1(args, tail_len["dataset1"], feats["dataset1"], edge_index["dataset1"],
               in_channels, emb, emb, out_dim, n_classes_1, real_edge["dataset1"]),
        Model2(args, tail_len["dataset2"], feats["dataset2"], edge_index["dataset2"],
               in_channels, emb, emb, emb, 2, real_edge["dataset2"]),
        Model3(args, tail_len["dataset3"], feats["dataset3"], edge_index["dataset3"],
               in_channels, emb, emb, out_dim, 2, real_edge["dataset3"]),
        Model4(args, tail_len["dataset4"], feats["dataset4"], edge_index["dataset4"],
               in_channels, emb, emb, emb, 2, real_edge["dataset4"]),
        FusionLayer1(args),
    ).to(device)
    print(f"params: {sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6:.2f}M")

    # ---- cold start: mask the channels ddi_kg would mask, per phase ---------------------------
    masked_channels = (PhaseGraphs.CHANNELS if args.cold_start_channels == "all"
                       else tuple(c.strip() for c in args.cold_start_channels.split(",") if c.strip()))
    unknown = set(masked_channels) - set(PhaseGraphs.CHANNELS)
    if unknown:
        raise ValueError(f"--cold_start_channels: unknown channel(s) {sorted(unknown)}")
    graphs = PhaseGraphs(net, feats, edge_index, real_edge, masked_channels, device)
    visible = {phase: phase_visible(phase, args.cold_start, split_drugs, args.n_drug,
                                    args.test_includes_val)
               for phase in SPLIT_NAMES}
    print(f"cold start = {args.cold_start}, masked channels = "
          f"{sorted(masked_channels) if args.cold_start != 'none' else 'none'}, "
          f"test includes val = {args.test_includes_val}")
    if args.cold_start != "none":
        for phase in SPLIT_NAMES:
            hidden = len(split_drugs[phase] - set(np.flatnonzero(visible[phase]).tolist()))
            print(f"  {phase:8s} {int(visible[phase].sum()):4d} drugs visible, "
                  f"{hidden} of this phase's own drugs have no fact")

    run = None
    if args.wandb_run:
        import wandb
        run = wandb.init(entity=args.wandb_entity, project=args.wandb_project,
                         name=args.wandb_run, config={"model": "CMF-ELN-official", **vars(args)})

    opti = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weigh_decay)
    if args.variant == "task1":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opti, T_max=70)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opti, mode="max", factor=0.5, patience=5, min_lr=1e-6)
    loss_function = nn.CrossEntropyLoss()
    # the train phase's masked graph; under cold_start=full every phase shares it
    train_edges = graphs.install(visible["train"])

    train_x = torch.from_numpy(np.ascontiguousarray(pairs["train"])).long()
    train_y = torch.from_numpy(np.ascontiguousarray(labels["train"])).long()
    train_iter = DataLoader(TensorDataset(train_x, train_y), args.batch_size, shuffle=True)

    best_val = {s: -99.0 for s in SETTINGS}
    best_test_own = {s: -99.0 for s in SETTINGS}
    results = {"val": {f"val_{s}": [] for s in SETTINGS},
               "test": {f"test_{s}": None for s in SETTINGS},
               "protocol_authors": {f"test_{s}": None for s in SETTINGS},
               "best_epoch": {}}
    patience_counter = 0
    tag = Path(args.out).stem        # names the npz and checkpoint files of this run

    if args.load_ckpt:
        # inference only: the weights are already trained, we only want their answers back
        ckpts = [c.strip() for c in args.load_ckpt.split(",") if c.strip()]
        if len(ckpts) == 1:
            ckpts *= len(SETTINGS)
        if len(ckpts) != len(SETTINGS):
            raise SystemExit("--load_ckpt: one path, or three comma-separated (s0,s1,s2)")
        for s, ckpt in zip(SETTINGS, ckpts):
            net.load_state_dict(torch.load(ckpt, map_location=device))
            graphs.install(visible[f"test_{s}"])
            test, test_score, test_logit = evaluate_split(
                net, pairs[f"test_{s}"], labels[f"test_{s}"],
                args.event_num, device, args.eval_chunk, mudi, mudi_options)
            results["test"][f"test_{s}"] = test
            results["best_epoch"][s] = f"loaded from {Path(ckpt).name}"
            print(f"  test_{s} " + " ".join(f"{k}={v:.4f}" for k, v in test.items()))
            print(f"  SHEET {s}  " + sheet_line(test))
            if args.dump_dir:
                dump_predictions(args.dump_dir, tag, s, -1, pairs[f"test_{s}"],
                                 labels[f"test_{s}"], test_score, db_list, None,
                                 test_logit)

    for epoch in range(0 if args.load_ckpt else args.epoches):
        t0 = time.perf_counter()
        net.train()
        total_loss, seen, correct = 0.0, 0, 0
        if args.variant == "task1":
            main_w, aux_w1, aux_w = 30.0, 0.8, 0.06
        else:
            # their task2.py ramps the weights with the epoch
            main_w = 30 + (epoch / args.epoches) * 20
            aux_w1 = aux_w = max(0.5 - (epoch / args.epoches) * 0.3, 0.2)
        graphs.install(visible["train"])
        for x, y in train_iter:
            x, y = x.to(device), y.to(device)
            opti.zero_grad()
            final_embed, z4, z3, z2, z1 = net(x)
            loss = main_w * loss_function(final_embed, y)
            # a channel the cold-start mask emptied has no edge left to reconstruct; its term
            # would be a cross-entropy over nothing, i.e. nan
            for z, k, w in ((z1, "dataset1", aux_w1), (z2, "dataset2", aux_w),
                            (z3, "dataset3", aux_w), (z4, "dataset4", aux_w)):
                if len(train_edges[k]):
                    loss = loss + w * loss_function(z, train_edges[k])
            loss.backward()
            opti.step()
            total_loss += loss.item() * len(y)
            seen += len(y)
            correct += int((final_embed.argmax(1) == y).sum())

        log = {"train/loss": total_loss / max(seen, 1), "train/accuracy": correct / max(seen, 1),
               "train/lr": opti.param_groups[0]["lr"],
               "train/main_weight": main_w, "train/aux_weight": aux_w}
        print(f"[{epoch + 1}/{args.epoches}] loss {log['train/loss']:.4f} "
              f"acc {log['train/accuracy']:.4f} ({time.perf_counter() - t0:.1f}s)")

        improved_any = False
        val_shared = None
        for s in SETTINGS:
            if shared_val and val_shared is not None:
                val = val_shared          # same rows and same visible drugs: same numbers
            else:
                graphs.install(visible[f"val_{s}"])
                val, _, _ = evaluate_split(net, pairs[f"val_{s}"], labels[f"val_{s}"],
                                           args.event_num, device, args.eval_chunk,
                                           mudi, mudi_options)
                val_shared = val
            results["val"][f"val_{s}"].append(val)
            log.update({f"val_{s}/{k}": v for k, v in val.items()})
            print(f"    val_{s}  " + " ".join(f"{k}={v:.4f}" for k, v in val.items()))
            graphs.install(visible[f"test_{s}"])
            test, test_score, test_logit = evaluate_split(
                net, pairs[f"test_{s}"], labels[f"test_{s}"],
                args.event_num, device, args.eval_chunk, mudi, mudi_options)
            if val[sel_key] > best_val[s]:
                improved_any = True
                print(f"    [{s}] val improved {best_val[s]:.4f} -> {val[sel_key]:.4f}"
                      f" ({sel_key})")
                best_val[s] = val[sel_key]
                results["test"][f"test_{s}"] = test
                results["best_epoch"][s] = epoch
                log.update({f"test_{s}/{k}": v for k, v in test.items()})
                print(f"    test_{s} " + " ".join(f"{k}={v:.4f}" for k, v in test.items()))
                print(f"    SHEET {s}  " + sheet_line(test))
                if args.dump_dir:
                    dump_predictions(args.dump_dir, tag, s, epoch, pairs[f"test_{s}"],
                                     labels[f"test_{s}"], test_score, db_list,
                                     None if args.no_ckpt else net, test_logit)
            # the authors' own protocol: keep the best test score itself
            if test[sel_key] > best_test_own[s]:
                best_test_own[s] = test[sel_key]
                results["protocol_authors"][f"test_{s}"] = {**test, "epoch": epoch}

        if args.variant == "task1":
            scheduler.step()
        else:
            scheduler.step(np.mean([results["val"][f"val_{s}"][-1]["accuracy"] for s in SETTINGS]))
            # their task2.py early-stops on the TEST score; stop on validation instead
            patience_counter = 0 if improved_any else patience_counter + 1
            if patience_counter >= 15:
                print(f"early stopping at epoch {epoch + 1} (15 epochs with no val improvement)")
                break
        if run is not None:
            run.log(log, step=epoch)

    print("\n=== test at each split's best val epoch (the number for the table) ===")
    for s in SETTINGS:
        print(f"test_{s} (epoch {results['best_epoch'].get(s)}): {results['test'][f'test_{s}']}")
    print("\n=== dan thang vao sheet (val-selected) ===")
    any_test = next((m for m in results["test"].values() if m), {})
    for block, keys in sheet_blocks(any_test).items():
        print(block + ":")
        for s in SETTINGS:
            m = results["test"].get(f"test_{s}")
            print(f"  {s.upper()}  " + ("  ".join(pct(m[k]) for k in keys) if m else "(no epoch)"))
    print("\n=== the authors' own protocol: best test epoch, optimistic, for reference only ===")
    for s in SETTINGS:
        print(f"test_{s}: {results['protocol_authors'][f'test_{s}']}")

    payload = {"model": "CMF-ELN-official", "args": vars(args), **results}
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")
    if run is not None:
        run.finish()
    return results


if __name__ == "__main__":
    main()
