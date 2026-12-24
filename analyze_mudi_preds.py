"""Doc cac file pred_*.npz ma cmfeln_run_user_split.py --dump_dir de lai, roi tra loi dung mot
cau hoi: con so macro-F1 cua S2 den tu dau.

Chay:
    python analyze_mudi_preds.py --dump_dir /kaggle/working/preds
    python analyze_mudi_preds.py --dump_dir preds --tag cmfeln_task1_mudi_official

Khong can GPU, khong can model, khong can file split goc: tat ca nam trong npz.
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn import metrics

# chay bang 'python -I' thi thu muc cua script khong tu vao sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:                       # cach tinh metric cua ddi_kg, chep nguyen van
    import mudi_pd_metric
except ImportError:
    mudi_pd_metric = None

# ten lop cua Pharmacodynamics, dung thu tu ma driver map (LABEL_MAPPINGS)
PD_NAMES = ["No Interaction", "Synergism", "Antagonism", "New Effect"]


def names_for(event_num):
    return PD_NAMES if event_num == len(PD_NAMES) else [f"class {i}" for i in range(event_num)]


def macro_f1(y, pred, labels):
    return metrics.f1_score(y, pred, average="macro", labels=labels, zero_division=0)


def floors(y, labels):
    """Diem so ma mot mo hinh KHONG hoc gi cung dat duoc tren chinh file nay."""
    out = {}
    for c in labels:
        pred = np.full_like(y, c)
        out[f"luon doan '{names_for(len(labels))[c]}'"] = (
            metrics.accuracy_score(y, pred), macro_f1(y, pred, labels))
    rng = np.random.default_rng(0)
    p = np.bincount(y, minlength=len(labels)) / len(y)
    pred = rng.choice(len(labels), size=len(y), p=p)
    out["random theo phan phoi cua chinh no"] = (metrics.accuracy_score(y, pred),
                                                 macro_f1(y, pred, labels))
    return out


def per_class_table(y, pred, labels, names):
    p, r, f, sup = metrics.precision_recall_fscore_support(
        y, pred, labels=labels, average=None, zero_division=0)
    print(f"    {'lop':<16}{'support':>9}{'%':>7}{'precision':>11}{'recall':>9}{'F1':>8}"
          f"{'gop vao macro':>15}")
    for i, c in enumerate(labels):
        print(f"    {names[c]:<16}{sup[i]:>9}{sup[i] / len(y) * 100:>6.1f}%"
              f"{p[i] * 100:>11.2f}{r[i] * 100:>9.2f}{f[i] * 100:>8.2f}"
              f"{f[i] / len(labels) * 100:>14.2f}")
    return f


def confusion(y, pred, labels, names):
    cm = metrics.confusion_matrix(y, pred, labels=labels)
    print(f"    {'that \\ doan':<16}" + "".join(f"{names[c][:12]:>14}" for c in labels))
    for i, c in enumerate(labels):
        row = "".join(f"{cm[i, j]:>9} {cm[i, j] / max(cm[i].sum(), 1) * 100:>3.0f}%"
                      for j in range(len(labels)))
        print(f"    {names[c]:<16}" + row)
    return cm


def direction_check(d1, d2, y, pred):
    """MUDI xep moi cap hai lan, (A,B) va (B,A). Hai dong do co cung nhan khong, va mo hinh
    co tra loi giong nhau khong."""
    key = np.minimum(d1, d2).astype(np.int64) * (int(max(d1.max(), d2.max())) + 1) \
        + np.maximum(d1, d2)
    order = np.argsort(key, kind="stable")
    k, yy, pp = key[order], y[order], pred[order]
    start = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    size = np.diff(np.r_[start, len(k)])
    both = start[size == 2]
    if not len(both):
        print("    khong co cap nao xuat hien ca hai chieu")
        return
    y_dis = (yy[both] != yy[both + 1])
    p_dis = (pp[both] != pp[both + 1])
    print(f"    {len(both)} cap co du ca hai chieu")
    print(f"      nhan khac nhau giua hai chieu : {y_dis.sum():>7} ({y_dis.mean() * 100:.1f}%)"
          "   <- phan nay khong the dung het neu mo hinh doi xung")
    print(f"      mo hinh doan khac nhau        : {p_dis.sum():>7} ({p_dis.mean() * 100:.1f}%)")
    if y_dis.sum():
        acc_dis = ((yy[both] == pp[both]).astype(int) + (yy[both + 1] == pp[both + 1]))[y_dis]
        print(f"      tren cac cap nhan khac nhau, dung trung binh "
              f"{acc_dis.mean() / 2 * 100:.1f}% so dong")


def per_drug(d1, d2, y, pred, drug_names, top=8):
    """Bao nhieu phan loi don ve vai thuoc: S2 la ma tran day cua it thuoc, nen mot thuoc doan
    sai keo theo hang tram dong."""
    drugs = np.unique(np.r_[d1, d2])
    wrong = (y != pred)
    rows = []
    for g in drugs:
        m = (d1 == g) | (d2 == g)
        rows.append((int(m.sum()), float(wrong[m].mean()), g))
    rows.sort(key=lambda t: -t[0] * t[1])
    tot = wrong.sum()
    print(f"    {len(drugs)} thuoc; {tot} dong sai. Thuoc gop nhieu loi nhat:")
    for n, err, g in rows[:top]:
        name = drug_names[g] if drug_names and g < len(drug_names) else str(g)
        print(f"      {name:<22} {n:>6} dong, sai {err * 100:>5.1f}%  "
              f"= {n * err / max(tot, 1) * 100:>4.1f}% tong so loi")


def mudi_report(d1, d2, y, pred, z, options=(1,)):
    """Con so ma bang so sanh dung: cham theo cap hai chieu, bo lop 'No Interaction'."""
    ok, why = mudi_pd_metric.is_paired_layout(d1, d2)
    if not ok:
        print(f"    KHONG cham duoc: {why}")
        print("    (cach cua ho cat doi file roi ghep dong i voi dong i+n/2)")
        return
    out = z["logit"] if "logit" in z.files else z["prob"].astype("float32")
    if "logit" not in z.files and 3 in options:
        print("    luu y: npz khong co logit, option 3 dung xac suat nen co the lech chut;"
              " option 1 va 2 khong dung outputs nen van dung tuyet doi")
    res = mudi_pd_metric.pd_scores_fast(y, pred, out, options=options)
    print(f"    {'':<10}{'p (micro)':>11}{'r (micro)':>11}{'macro':>9}{'micro':>9}"
          f"{'F1 No Interaction':>20}")
    for opt in options:
        r = res[opt]
        star = "  <- cot trong sheet" if opt == 1 else ""
        print(f"    option {opt}{'':<3}{r['micro_precision'] * 100:>11.2f}"
              f"{r['micro_recall'] * 100:>11.2f}{r['macro'] * 100:>9.2f}"
              f"{r['micro'] * 100:>9.2f}{r['f1_no_interaction'] * 100:>20.2f}{star}")
    r = res[1]
    print("    option 1, tung lop (No Interaction chi de tham khao, khong vao macro/micro):")
    for name in mudi_pd_metric.PD_LABEL_MAPPING:
        c = r[name]
        print(f"      {name:<16} TP {c['TP']:>7}  FP {c['FP']:>7}  FN {c['FN']:>7}"
              f"   P {c['precision'] * 100:>6.2f}  R {c['recall'] * 100:>6.2f}"
              f"  F1 {c['f1'] * 100:>6.2f}")


def analyse(path, drug_names, options=(1,)):
    z = np.load(path)
    d1, d2, y, prob = z["drug1"], z["drug2"], z["y"].astype(np.int64), z["prob"].astype(np.float32)
    # argmax tren logit khi co: driver cham tren float32, con prob trong npz co the da lam tron
    pred = z["logit"].argmax(1) if "logit" in z.files else prob.argmax(1)
    labels = list(range(prob.shape[1]))
    names = names_for(len(labels))
    pairs = {(min(a, b), max(a, b)) for a, b in zip(d1, d2)}
    print("=" * 100)
    print(f"{path.name}   epoch {int(z['epoch'])}")
    print(f"  {len(y)} dong, {len(pairs)} cap khac nhau, "
          f"{len(np.unique(np.r_[d1, d2]))} thuoc")

    print("\n  -- muc san co, khong can hoc gi --")
    for k, (a, f) in floors(y, labels).items():
        print(f"    {k:<40} acc {a * 100:>6.2f}   macro-F1 {f * 100:>6.2f}")
    best_floor = max(f for _, f in floors(y, labels).values())

    acc = metrics.accuracy_score(y, pred)
    mf = macro_f1(y, pred, labels)
    mp = metrics.precision_score(y, pred, average="macro", labels=labels, zero_division=0)
    mr = metrics.recall_score(y, pred, average="macro", labels=labels, zero_division=0)
    print(f"\n  -- mo hinh --")
    print(f"    {'CMF-ELN':<40} acc {acc * 100:>6.2f}   macro-F1 {mf * 100:>6.2f}"
          f"   (= {mf / max(best_floor, 1e-9):.2f}x muc san co)")
    print(f"    macro-P {mp * 100:.2f}  macro-R {mr * 100:.2f}  "
          f"2pr/(p+r) {200 * mp * mr / max(mp + mr, 1e-9):.2f}  "
          f"kappa {metrics.cohen_kappa_score(y, pred, labels=labels) * 100:.2f}")
    if acc < max(a for a, _ in floors(y, labels).values()):
        print("    !! accuracy THAP HON muc san co: macro-F1 cao la do doi do chinh xac lay"
              " do phu cac lop hiem, khong phai do doan dung hon")

    print("\n  -- tung lop --")
    f_per = per_class_table(y, pred, labels, names)
    rest = [c for c in labels if c != 0]
    print(f"    bo lop '{names[0]}' ra: macro-F1 cua {len(rest)} lop tuong tac that"
          f" = {np.mean([f_per[c] for c in rest]) * 100:.2f}")

    print("\n  -- ma tran nham lan (dong = that, % trong dong) --")
    confusion(y, pred, labels, names)
    pc = Counter(pred.tolist())
    print("    phan phoi mo hinh doan ra: "
          + "  ".join(f"{names[c]} {pc.get(c, 0) / len(pred) * 100:.1f}%" for c in labels))
    print(f"    xac suat lon nhat trung binh: {prob.max(1).mean() * 100:.1f}%")

    if mudi_pd_metric is not None and len(labels) == 4:
        print("\n  -- cham lai dung cach ddi_kg cham (mudi_metric.py) --")
        mudi_report(d1, d2, y, pred, z, options)

    print("\n  -- hai chieu cua cung mot cap --")
    direction_check(d1, d2, y, pred)

    print("\n  -- loi don ve thuoc nao --")
    per_drug(d1, d2, y, pred, drug_names)
    print()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump_dir", required=True)
    ap.add_argument("--tag", default="", help="chi doc cac file co tag nay")
    ap.add_argument("--options", default="1",
                    help="option nao cua mudi_metric.py duoc cham (mac dinh 1, la option "
                         "ddi_kg dung de chon epoch); dua '1,2,3' de xem ca ba")
    a = ap.parse_args(argv)
    d = Path(a.dump_dir)
    names_file = d / "drug_names.json"
    drug_names = json.loads(names_file.read_text(encoding="utf-8")) if names_file.exists() else []
    files = sorted(d.glob(f"pred_{a.tag}*.npz" if a.tag else "pred_*.npz"))
    if not files:
        raise SystemExit(f"khong co file pred_*.npz nao trong {d}")
    options = tuple(int(o) for o in a.options.split(",") if o.strip())
    for f in files:
        analyse(f, drug_names, options)


if __name__ == "__main__":
    main()
