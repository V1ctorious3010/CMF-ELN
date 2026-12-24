"""Cach tinh metric cua ddi_kg cho MUDI Pharmacodynamics, chep nguyen van.

Nguon: nhanh `exp/ablation-hypergraph` cua ddi_kg, `src/ddi_kg/metric/mudi_metric.py`
(ham `get_evaluation_metrics`, duong `bidirectional=True`) + `src/ddi_kg/metric/utils.py`.
Chep de so sanh cong bang, KHONG sua gi — ke ca cho co ve la lo.

Ba cho khac han sklearn, va ca ba deu doi so:

1. **Bo lop "No Interaction" khoi moi con so tong hop.** `_calc_macro_f1`, `_calc_micro_f1`,
   `_calc_micro_precision`, `_calc_micro_recall` deu bo qua key do. Nen "macro" cua ho la
   trung binh F1 cua 3 lop tuong tac that, khong phai 4 lop.
2. **Cham theo cap, khong theo dong.** File test xep [nua dau = chieu thuan][nua sau = chieu
   nghich] cua dung nhung cap do, theo dung thu tu. Metric cat doi roi ghep dong i voi dong
   i+n/2, va option 1 co luat rieng cho "New Effect".
3. **"p" va "r" la micro, khong phai macro.** Chung gop TP/FP/FN cua 3 lop lai roi moi chia,
   nen micro-F1 = 2pr/(p+r) dung theo dinh nghia — do la ly do cot `micro` trong sheet luon
   bang 2pr/(p+r) cua hai cot truoc.

`options` cua config mudi.yaml la [1, 2, 3]; `get_metric_value` chon epoch bang
`eval_result[1]["macro"]`, tuc **option 1**.
"""
import numpy as np

# ten lop phai trung voi label_mappings.pd trong config cua ho
PD_LABEL_MAPPING = {"No Interaction": 0, "Synergism": 1, "Antagonism": 2, "New Effect": 3}
NEGATIVE_CLASS = "No Interaction"


def _softmax(x):
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=0)


def _precision(tp, fp):
    return 0.0 if tp + fp == 0 else tp / (tp + fp)


def _recall(tp, fn):
    return 0.0 if tp + fn == 0 else tp / (tp + fn)


def _f1_score(tp, fp, fn):
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def _calculate_exact_match_3(val_labels, val_preds, inverse_val_labels, inverse_val_preds,
                             INDEX_TO_LABEL):
    sample_result = {label: {"TP": 0, "FP": 0, "FN": 0} for label in INDEX_TO_LABEL.values()}

    if val_labels != val_preds and val_labels != -100:
        sample_result[INDEX_TO_LABEL[val_labels]]["FN"] += 1
        sample_result[INDEX_TO_LABEL[val_preds]]["FP"] += 1

    if inverse_val_labels != inverse_val_preds and inverse_val_labels != -100:
        sample_result[INDEX_TO_LABEL[inverse_val_labels]]["FN"] += 1
        sample_result[INDEX_TO_LABEL[inverse_val_preds]]["FP"] += 1

    if val_labels == inverse_val_labels and val_labels != -100 and (
            INDEX_TO_LABEL[val_labels] == "New Effect"
            or INDEX_TO_LABEL[val_labels] == "New Adverse"):
        if val_labels == val_preds:
            sample_result[INDEX_TO_LABEL[val_labels]]["TP"] += 1
        elif inverse_val_labels == inverse_val_preds:
            sample_result[INDEX_TO_LABEL[inverse_val_labels]]["TP"] += 1
    else:
        if val_labels == val_preds:
            sample_result[INDEX_TO_LABEL[val_labels]]["TP"] += 1
        if inverse_val_labels == inverse_val_preds:
            sample_result[INDEX_TO_LABEL[inverse_val_labels]]["TP"] += 1
    return sample_result


def _calculate_exact_match_4(val_labels, val_preds, inverse_val_labels, inverse_val_preds,
                             INDEX_TO_LABEL):
    sample_result = {label: {"TP": 0, "FP": 0, "FN": 0} for label in INDEX_TO_LABEL.values()}
    if val_labels == val_preds:
        sample_result[INDEX_TO_LABEL[val_labels]]["TP"] += 1
    elif val_labels != -100:
        sample_result[INDEX_TO_LABEL[val_labels]]["FN"] += 1
        sample_result[INDEX_TO_LABEL[val_preds]]["FP"] += 1

    if inverse_val_labels == inverse_val_preds:
        sample_result[INDEX_TO_LABEL[inverse_val_labels]]["TP"] += 1
    elif inverse_val_labels != -100:
        sample_result[INDEX_TO_LABEL[inverse_val_labels]]["FN"] += 1
        sample_result[INDEX_TO_LABEL[inverse_val_preds]]["FP"] += 1
    return sample_result


def _calculate_exact_match_5(val_labels, val_preds, inverse_val_labels, inverse_val_preds,
                             val_outputs, inverse_val_outputs, INDEX_TO_LABEL):
    sample_result = {label: {"TP": 0, "FP": 0, "FN": 0} for label in INDEX_TO_LABEL.values()}

    val_positive = val_labels > 0
    inverse_val_positive = inverse_val_labels > 0
    if (val_positive and inverse_val_positive):
        label = val_labels
    elif (val_positive and not inverse_val_positive) or (not val_positive and inverse_val_positive):
        label = val_labels if val_positive else inverse_val_labels
    else:
        label = val_labels

    if val_preds != inverse_val_labels:
        if val_preds and inverse_val_preds:
            softmax_val = _softmax(val_outputs)
            softmax_inverse = _softmax(inverse_val_outputs)
            stacked_arrays = np.stack([softmax_val, softmax_inverse], axis=0)
            pred = np.argmax(np.max(stacked_arrays, axis=0))
        elif (not bool(val_preds) or not bool(inverse_val_preds)) and (
                bool(val_preds) or bool(inverse_val_preds)):
            pred = val_preds if val_preds else inverse_val_preds
        else:
            pred = val_preds
    else:
        pred = val_preds

    if pred == label:
        sample_result[INDEX_TO_LABEL[pred]]["TP"] += 1
    elif pred != label and label != -100:
        sample_result[INDEX_TO_LABEL[pred]]["FP"] += 1
        sample_result[INDEX_TO_LABEL[label]]["FN"] += 1
    return sample_result


def _calc_micro_precision(results):
    TP = FP = 0
    for key, value in results.items():
        if key == NEGATIVE_CLASS or not isinstance(value, dict):
            continue
        TP += value["TP"]
        FP += value["FP"]
    return _precision(TP, FP)


def _calc_micro_recall(results):
    TP = FN = 0
    for key, value in results.items():
        if key == NEGATIVE_CLASS or not isinstance(value, dict):
            continue
        TP += value["TP"]
        FN += value["FN"]
    return _recall(TP, FN)


def _calc_macro_f1(results):
    f1s = []
    for key, value in results.items():
        if key == NEGATIVE_CLASS or not isinstance(value, dict):
            continue
        denominator = 2 * value["TP"] + value["FP"] + value["FN"]
        f1s.append(2 * value["TP"] / denominator if denominator > 0 else 0.0)
    return sum(f1s) * 1.0 / len(f1s) if f1s else 0.0


def _calc_micro_f1(results):
    TP = FP = FN = 0
    for key, value in results.items():
        if key == NEGATIVE_CLASS or not isinstance(value, dict):
            continue
        TP += value["TP"]
        FP += value["FP"]
        FN += value["FN"]
    return _f1_score(TP, FP, FN)


def _calc_f1_for_negative_class(results, class_name=NEGATIVE_CLASS):
    c = results.get(class_name)
    if c is None or (c["TP"] + c["FP"] + c["FN"]) == 0:
        return 0.0
    return 2 * c["TP"] / (2 * c["TP"] + c["FP"] + c["FN"])


def is_paired_layout(drug1, drug2):
    """Dieu kien ngam cua metric: nua sau cua file la dung nhung cap do, dao chieu, dung thu tu.

    Metric cua ho khong kiem cai nay, no cat doi va tin. Neu sai thi moi con so deu sai, nen o
    day kiem truoc khi cham."""
    n = len(drug1)
    if n == 0 or n % 2:
        return False, f"{n} dong, khong chia doi duoc"
    h = n // 2
    ok = np.array_equal(drug1[:h], drug2[h:]) and np.array_equal(drug2[:h], drug1[h:])
    return ok, ("" if ok else "nua sau khong phai chieu nguoc cua nua dau, theo dung thu tu")


def pd_scores(labels, preds, outputs=None, options=(1, 2, 3),
              label_mapping=None):
    """Tra ve {option: {ten_lop: {TP,FP,FN,precision,recall,f1}, macro, micro, ...}}.

    labels / preds: mot gia tri moi DONG, theo dung thu tu file.
    outputs: logits moi dong, chi option 3 can.
    """
    label_mapping = label_mapping or PD_LABEL_MAPPING
    INDEX_TO_LABEL = {v: k for k, v in label_mapping.items()
                      if str(k) != "-100" and str(v) != "-100"}
    all_labels = np.asarray(labels)
    all_preds = np.asarray(preds)
    all_outputs = (np.asarray(outputs) if outputs is not None
                   else np.zeros((len(all_labels), len(INDEX_TO_LABEL))))

    length = len(all_labels)
    half_len = length // 2
    val_all_labels = all_labels[:half_len]
    inverse_val_all_labels = all_labels[half_len:half_len * 2]
    val_all_preds = all_preds[:half_len]
    inverse_val_all_preds = all_preds[half_len:half_len * 2]
    val_all_outputs = all_outputs[:half_len]
    inverse_val_all_outputs = all_outputs[half_len:half_len * 2]

    valid_mask = (val_all_labels != -100) & (inverse_val_all_labels != -100)
    val_all_labels = val_all_labels[valid_mask]
    inverse_val_all_labels = inverse_val_all_labels[valid_mask]
    val_all_preds = val_all_preds[valid_mask]
    inverse_val_all_preds = inverse_val_all_preds[valid_mask]
    val_all_outputs = val_all_outputs[valid_mask]
    inverse_val_all_outputs = inverse_val_all_outputs[valid_mask]

    results = {}
    for option in options:
        counts = {label: {"TP": 0, "FP": 0, "FN": 0} for label in INDEX_TO_LABEL.values()}
        for i in range(len(val_all_labels)):
            if (val_all_preds[i] not in INDEX_TO_LABEL
                    or inverse_val_all_preds[i] not in INDEX_TO_LABEL):
                continue
            if option == 1:
                sample_result = _calculate_exact_match_3(
                    val_all_labels[i], val_all_preds[i],
                    inverse_val_all_labels[i], inverse_val_all_preds[i], INDEX_TO_LABEL)
            elif option == 2:
                sample_result = _calculate_exact_match_4(
                    val_all_labels[i], val_all_preds[i],
                    inverse_val_all_labels[i], inverse_val_all_preds[i], INDEX_TO_LABEL)
            elif option == 3:
                sample_result = _calculate_exact_match_5(
                    val_all_labels[i], val_all_preds[i],
                    inverse_val_all_labels[i], inverse_val_all_preds[i],
                    val_all_outputs[i], inverse_val_all_outputs[i], INDEX_TO_LABEL)
            else:
                raise ValueError(f"option {option} khong co trong mudi_metric.py cua ho")
            for key, value in sample_result.items():
                for k in ("TP", "FP", "FN"):
                    counts[key][k] += value[k]
        results[option] = counts

    for option in results:
        for class_name, counts in results[option].items():
            if not isinstance(counts, dict):
                continue
            tp, fp, fn = counts["TP"], counts["FP"], counts["FN"]
            counts["precision"] = _precision(tp, fp)
            counts["recall"] = _recall(tp, fn)
            counts["f1"] = _f1_score(tp, fp, fn)
        results[option]["macro"] = _calc_macro_f1(results[option])
        results[option]["micro"] = _calc_micro_f1(results[option])
        results[option]["micro_precision"] = _calc_micro_precision(results[option])
        results[option]["micro_recall"] = _calc_micro_recall(results[option])
        results[option]["f1_no_interaction"] = _calc_f1_for_negative_class(results[option])
    return results


def flat_scores(labels, preds, outputs=None, options=(1, 2, 3)):
    """Cung so nhu pd_scores nhung phang, de nhet vao dict metric cua driver.

    Option 1 giu ten tran (`mudi_macro`...) vi do la option `get_metric_value` dung de chon
    epoch; option 2 va 3 them tien to."""
    res = pd_scores(labels, preds, outputs, options=options)
    out = {}
    for option, scores in res.items():
        prefix = "mudi_" if option == 1 else f"mudi_o{option}_"
        out[prefix + "macro"] = float(scores["macro"])
        out[prefix + "micro"] = float(scores["micro"])
        out[prefix + "p"] = float(scores["micro_precision"])
        out[prefix + "r"] = float(scores["micro_recall"])
        out[prefix + "f1_no_interaction"] = float(scores["f1_no_interaction"])
    return out


# ---------------------------------------------------------------------------------------------
# Ban vector hoa. Cung ket qua voi vong lap o tren (co test doi chieu), nhanh hon ~200 lan, de
# chay duoc moi epoch tren 228k cap ma khong doi them nua gio.
# ---------------------------------------------------------------------------------------------
def _counts_to_scores(tp, fp, fn, names):
    out = {}
    for i, name in enumerate(names):
        out[name] = {"TP": int(tp[i]), "FP": int(fp[i]), "FN": int(fn[i]),
                     "precision": _precision(int(tp[i]), int(fp[i])),
                     "recall": _recall(int(tp[i]), int(fn[i])),
                     "f1": _f1_score(int(tp[i]), int(fp[i]), int(fn[i]))}
    out["macro"] = _calc_macro_f1(out)
    out["micro"] = _calc_micro_f1(out)
    out["micro_precision"] = _calc_micro_precision(out)
    out["micro_recall"] = _calc_micro_recall(out)
    out["f1_no_interaction"] = _calc_f1_for_negative_class(out)
    return out


def pd_scores_fast(labels, preds, outputs=None, options=(1, 2, 3), label_mapping=None):
    label_mapping = label_mapping or PD_LABEL_MAPPING
    index_to_label = {v: k for k, v in label_mapping.items()
                      if str(k) != "-100" and str(v) != "-100"}
    k = len(index_to_label)
    names = [index_to_label[i] for i in range(k)]
    new_idx = [i for i, n in enumerate(names) if n in ("New Effect", "New Adverse")]

    y = np.asarray(labels).astype(np.int64)
    p = np.asarray(preds).astype(np.int64)
    h = len(y) // 2
    a, b, pa, pb = y[:h], y[h:2 * h], p[:h], p[h:2 * h]
    keep = (a != -100) & (b != -100)
    a, b, pa, pb = a[keep], b[keep], pa[keep], pb[keep]
    bc = lambda v: np.bincount(v, minlength=k)[:k]

    results = {}
    for option in options:
        tp = np.zeros(k, dtype=np.int64)
        fp = np.zeros(k, dtype=np.int64)
        fn = np.zeros(k, dtype=np.int64)
        if option in (1, 2):
            for lab, prd in ((a, pa), (b, pb)):
                mis = lab != prd
                fn += bc(lab[mis])
                fp += bc(prd[mis])
            if option == 2:
                tp += bc(a[a == pa]) + bc(b[b == pb])
            else:
                special = (a == b) & np.isin(a, new_idx)
                tp += bc(a[special & ((a == pa) | (b == pb))])
                plain = ~special
                tp += bc(a[plain & (a == pa)]) + bc(b[plain & (b == pb)])
        elif option == 3:
            out = np.asarray(outputs, dtype=np.float64)
            oa, ob = out[:h][keep], out[h:2 * h][keep]
            label = np.where(a > 0, a, b)
            ea = np.exp(oa); ea /= ea.sum(1, keepdims=True)
            eb = np.exp(ob); eb /= eb.sum(1, keepdims=True)
            both_pred = np.maximum(ea, eb).argmax(1)
            pred = np.where(pa != 0, pa, pb)          # dung cho nhanh "chi mot ben khac 0"
            pred = np.where((pa != 0) & (pb != 0), both_pred, pred)
            pred = np.where(pa == b, pa, pred)        # chep nguyen: ho so pred thuan voi NHAN nghich
            hit = pred == label
            tp += bc(label[hit])
            mis = ~hit
            fp += bc(pred[mis])
            fn += bc(label[mis])
        else:
            raise ValueError(f"option {option} khong co trong mudi_metric.py cua ho")
        results[option] = _counts_to_scores(tp, fp, fn, names)
    return results


def flat_scores_fast(labels, preds, outputs=None, options=(1, 2, 3)):
    res = pd_scores_fast(labels, preds, outputs, options=options)
    out = {}
    for option, scores in res.items():
        prefix = "mudi_" if option == 1 else f"mudi_o{option}_"
        out[prefix + "macro"] = float(scores["macro"])
        out[prefix + "micro"] = float(scores["micro"])
        out[prefix + "p"] = float(scores["micro_precision"])
        out[prefix + "r"] = float(scores["micro_recall"])
        out[prefix + "f1_no_interaction"] = float(scores["f1_no_interaction"])
    return out
