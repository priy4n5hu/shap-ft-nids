"""Sensitivity of comprehensiveness and the sufficiency gap to k, the number of
top-ranked features that are masked or kept.

    python topk_sweep.py --dataset nsl
    python topk_sweep.py --dataset nfunsw

KernelSHAP is not re-run. The script takes the SHAP values stored in
results/shap_main/, reloads each model from weights/, and repeats only the masking
step for every k, with the same flows, background and definitions as
revision_eval_fo.py. Two checks stop the run if a model is not the one that was
explained: the stored predictions must be reproduced, and so must the stored k = 5
values (both to within --tol).

Writes results/topk_sweep/topk_sweep_<dataset>.json. Needs the prepared dataset in
data/ and the weights in weights/; takes a few minutes per dataset on a CPU.
"""
import argparse
import json
import os

import numpy as np

from framework.enumerations import EvaluationDatasetSampling
from revision_eval_fo import DATASETS, ReorderedModel, dataset_spec
from shap_utils import WindowedInstanceExplainer, build_feature_columns_map, build_flow_transformer

# label -> file in feature_orders/ (same table as in the README)
MODELS = {
    "nsl": {"dev44": "nsl_dev44", "sbx45": "nsl_laptop", "sbx46": "nsl_laptop", "lap42": "nsl_laptop",
            "lap47": "nsl_laptop", "lap48": "nsl_laptop", "sig50": "nsl_laptop", "sig51": "nsl_laptop",
            "sig52": "nsl_laptop"},
    "nfunsw": {"dev43": "nfunsw_dev43", "dev44": "nfunsw_dev44", "sbx45": "nfunsw_laptop",
               "lap42": "nfunsw_laptop", "lap46": "nfunsw_laptop", "sig50": "nfunsw_laptop",
               "sig51": "nfunsw_laptop"},
}
PREFIX = {"nsl": "", "nfunsw": "nf_unsw_"}


def sweep_model(ft, m, ds, label, order_name, ks, tol):
    """Comprehensiveness and |sufficiency gap| per flow and k for one model."""
    seed = label[3:]
    m.load_weights(f"weights/{PREFIX[ds]}baseline_model_seed{seed}.weights.h5")
    names = list(ft.model_input_spec.feature_names)
    model = ReorderedModel(m, names, json.load(open(f"feature_orders/{order_name}.json"))["order"])
    _, idx_map, cols = build_feature_columns_map(ft)
    ex = WindowedInstanceExplainer(ft, model, idx_map, cols)

    base = f"results/shap_main/{ds}_{label}_ns500_bgrandom2026"
    meta = json.load(open(base + ".meta.json"))
    rows = [json.loads(l) for l in open(base + ".jsonl") if l.strip()]
    bg_mean = ft.X.iloc[meta["bg_indices"]][cols].values.astype("float32").mean(axis=0)

    comp, suff, nonzero, d_pred, d_comp, d_suff = [], [], [], [], [], []
    for r in rows:
        i = r["row_index"]
        stored = list(r["all_feature_shap"])
        phi = np.array([r["all_feature_shap"][f] for f in stored])
        ranked = [stored[j] for j in np.argsort(-np.abs(phi))]
        nonzero.append(int((phi != 0).sum()))

        x = ex.flat_vector_for_index(i)
        Z = [x]
        for k in ks:
            top = sorted(sum((idx_map[f] for f in ranked[:k]), []))
            masked, kept = x.copy(), bg_mean.copy()
            masked[top], kept[top] = bg_mean[top], x[top]
            Z += [masked, kept]
        p = ex.make_predict_fn(i)(np.array(Z)).astype(float)
        conf = p if r["pred_is_attack"] else 1.0 - p
        c, s = conf[0] - conf[1::2], np.abs(conf[0] - conf[2::2])
        comp.append(c); suff.append(s)

        d_pred.append(abs(p[0] - r["pred_prob_attack"]))
        j = ks.index(meta["topk"])
        d_comp.append(abs(c[j] - r["comprehensiveness"]))
        d_suff.append(abs(s[j] - abs(r["sufficiency_gap"])))

    check = dict(max_abs_diff_prediction=float(max(d_pred)), max_abs_diff_comprehensiveness_k5=float(max(d_comp)),
                 max_abs_diff_sufficiency_k5=float(max(d_suff)))
    if max(check.values()) > tol:
        raise SystemExit(f"{ds}:{label} does not reproduce the stored results: {check}")
    return dict(n_flows=len(rows), comp=np.mean(comp, axis=0).tolist(), suff=np.mean(suff, axis=0).tolist(),
                nonzero_min=min(nonzero), nonzero_max=max(nonzero),
                frac_flows_fewer_than_k_nonzero=[float(np.mean(np.array(nonzero) < k)) for k in ks], check=check)


def main():
    from scipy import stats

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=MODELS, required=True)
    ap.add_argument("--ks", default="1,2,3,5,7", help="comma list; must include 5 for the check")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--out-dir", default="results/topk_sweep")
    a = ap.parse_args()
    ks = [int(k) for k in a.ks.split(",")]
    assert 5 in ks, "--ks must include 5, which is compared with the stored results"

    d = DATASETS[a.dataset]
    ft = build_flow_transformer()
    ft.load_dataset(d["name"], d["path"], dataset_spec(a.dataset),
                    evaluation_dataset_sampling=EvaluationDatasetSampling.FilterColumn)
    m = ft.build_model()

    models = {}
    for label, order_name in MODELS[a.dataset].items():
        models[label] = sweep_model(ft, m, a.dataset, label, order_name, ks, a.tol)
        print(label, "comp", np.round(models[label]["comp"], 3), flush=True)

    C = np.array([models[l]["comp"] for l in models])  # models x k
    f1 = np.array([json.load(open(f"results/detection/{PREFIX[a.dataset]}baseline_results_seed{l[3:]}.json"))["f1"]
                   for l in models])
    summary = {}
    for j, k in enumerate(ks):
        r, p = stats.pearsonr(f1, C[:, j])
        summary[str(k)] = dict(
            comp_mean=float(C[:, j].mean()), comp_min=float(C[:, j].min()), comp_max=float(C[:, j].max()),
            comp_cv_percent=float(100 * C[:, j].std(ddof=1) / C[:, j].mean()),
            spearman_with_k5_ranking=float(stats.spearmanr(C[:, j], C[:, ks.index(5)])[0]),
            pearson_f1_r=float(r), pearson_f1_p=float(p),
            frac_flows_fewer_than_k_nonzero=float(np.mean(
                [models[l]["frac_flows_fewer_than_k_nonzero"][j] for l in models])))

    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"topk_sweep_{a.dataset}.json")
    json.dump(dict(dataset=d["name"], ks=ks, f1_cv_percent=float(100 * f1.std(ddof=1) / f1.mean()),
                   summary=summary, models=models), open(out, "w"), indent=1)
    print(f"\nF1 CV {100 * f1.std(ddof=1) / f1.mean():.2f}%")
    for k, s in summary.items():
        print(f"k={k}: comp {s['comp_mean']:+.3f} (min {s['comp_min']:+.3f})  CV {s['comp_cv_percent']:.1f}%  "
              f"Spearman vs k=5 {s['spearman_with_k5_ranking']:.2f}  r(F1) {s['pearson_f1_r']:+.2f} "
              f"(p={s['pearson_f1_p']:.2f})")
    print("wrote", out)


if __name__ == "__main__":
    main()
