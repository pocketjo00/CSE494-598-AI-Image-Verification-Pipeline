"""Run records: one folder per run, plus cross-run index, workbook and summary.

runs/
  <run_id>/
    config.json        what was run: backbone, C, thresholds, split seed, git commit, counts
    predictions.csv    one row per image: split, probabilities, decisions, metadata + final route
    metrics.csv        long format: eval_set, group, metric, value, n, threshold
    layer_catch.csv    which layer flagged what, and whether the final route was right
    results.xlsx       all of the above as formatted sheets (Summary first)
    summary.md         readable write-up of this run
  runs_index.csv       one row per run with headline numbers
  all_runs.xlsx        Runs + every run's metrics stacked + per-generator comparison
  SUMMARY.md           cross-run summary: comparison table, best run, notes
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

HEADLINE = [("test@0.5", "overall", "auroc"), ("test@0.5", "overall", "balanced_accuracy"),
            ("test@0.5", "overall", "tpr_fake"), ("test@0.5", "overall", "tnr_real"),
            ("test@0.5", "subclass=real_damaged", "tnr_real"), ("test@fpr5", "overall", "tpr_fake"),
            ("pipeline", "overall", "balanced_accuracy")]
HEADLINE_NAMES = ["test_auroc", "test_bal_acc", "test_tpr_fake", "test_tnr_real", "test_tnr_real_damaged",
                  "tpr_fake_at_5pct_fpr", "pipeline_bal_acc"]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def new_run_dir(runs_root: Path, name: str) -> Path:
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
    d = runs_root / run_id
    d.mkdir(parents=True, exist_ok=False)
    return d


def _metric(m: pd.DataFrame, eval_set: str, group: str, metric: str) -> float | None:
    s = m[(m.eval_set == eval_set) & (m.group == group) & (m.metric == metric)]["value"]
    return float(s.iloc[0]) if len(s) else None


def _fmt(v: Any, pct: bool = True) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "–"
    return f"{v:.1%}" if pct else f"{v:.3f}"


# ------------------------------------------------------------ per-run files

def write_run(run_dir: Path, config: dict, predictions: pd.DataFrame, metrics: pd.DataFrame,
              layer: pd.DataFrame) -> None:
    run_id = run_dir.name
    config = {"run_id": run_id, "created": datetime.now().isoformat(timespec="seconds"),
              "git_commit": git_commit(), **config}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
    metrics = metrics.assign(run_id=run_id)
    predictions.to_csv(run_dir / "predictions.csv", index=False)
    metrics.to_csv(run_dir / "metrics.csv", index=False)
    layer.to_csv(run_dir / "layer_catch.csv", index=False)

    summary_md = run_summary_md(config, predictions, metrics, layer)
    (run_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    sheets = {
        "Summary": _summary_sheet(config, metrics),
        "Metrics": metrics,
        "Per generator": _pivot(metrics, "generator="),
        "Per category": _pivot(metrics, "category="),
        "Robustness": _robustness(metrics),
        "Leave-one-gen-out": _logo(metrics),
        "Layer catches": layer,
        "Errors": _errors(predictions),
        "Predictions": predictions,
        "Config": pd.DataFrame([{"key": k, "value": json.dumps(v, default=str) if isinstance(v, (dict, list)) else v}
                                for k, v in config.items()]),
    }
    write_xlsx(run_dir / "results.xlsx", sheets)


def _summary_sheet(config: dict, m: pd.DataFrame) -> pd.DataFrame:
    rows = [{"item": "run_id", "value": config["run_id"]}, {"item": "model", "value": config.get("model")},
            {"item": "backbone", "value": config.get("backbone")}]
    for (es, g, k), name in zip(HEADLINE, HEADLINE_NAMES):
        rows.append({"item": name, "value": _metric(m, es, g, k)})
    for k in ("C", "threshold_fpr5", "n_train", "n_val", "n_test", "shortcut_auroc_raw", "shortcut_auroc_normalized"):
        if k in config:
            rows.append({"item": k, "value": config[k]})
    return pd.DataFrame(rows)


def _pivot(m: pd.DataFrame, prefix: str) -> pd.DataFrame:
    sel = m[(m.eval_set == "test@0.5") & m.group.str.startswith(prefix)]
    if sel.empty:
        return pd.DataFrame()
    p = sel.pivot_table(index="group", columns="metric", values="value", aggfunc="first")
    n = sel.groupby("group")["n"].first()
    cols = [c for c in ("auroc", "tpr_fake", "tnr_real", "balanced_accuracy", "tp", "fn", "tn", "fp") if c in p]
    return p[cols].assign(n=n).reset_index().rename(columns={"group": prefix.rstrip("=")})


def _robustness(m: pd.DataFrame) -> pd.DataFrame:
    sets = ["test@0.5"] + sorted(s for s in m.eval_set.unique() if s.startswith("robust:"))
    rows = []
    for s in sets:
        r = {"condition": "clean" if s == "test@0.5" else s.split(":", 1)[1]}
        for k in ("auroc", "balanced_accuracy", "tpr_fake", "tnr_real"):
            r[k] = _metric(m, s, "overall", k)
        r["tnr_real_damaged"] = _metric(m, s, "subclass=real_damaged", "tnr_real")
        rows.append(r)
    df = pd.DataFrame(rows)
    if len(df) > 1:
        df["auroc_drop"] = df["auroc"].iloc[0] - df["auroc"]
    return df


def _logo(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in sorted(x for x in m.eval_set.unique() if x.startswith("logo:")):
        g = s.split(":", 1)[1]
        rows.append({
            "held_out_generator": g,
            "tpr_seen": _metric(m, "test@0.5", f"generator={g}", "tpr_fake"),
            "tpr_unseen": _metric(m, s, f"generator={g}", "tpr_fake"),
            "auroc_seen": _metric(m, "test@0.5", f"generator={g}", "auroc"),
            "auroc_unseen": _metric(m, s, "overall", "auroc"),
            "tnr_real_unseen_model": _metric(m, s, "overall", "tnr_real"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["tpr_drop"] = df["tpr_seen"] - df["tpr_unseen"]
    return df


def _errors(pred: pd.DataFrame) -> pd.DataFrame:
    t = pred[pred.split == "test"].copy()
    if t.empty or "pred" not in t:
        return pd.DataFrame()
    fp = t[(t.y == 0) & (t.pred == 1)].assign(error="false_positive (real flagged)")
    fn = t[(t.y == 1) & (t.pred == 0)].assign(error="false_negative (fake missed)")
    cols = ["error"] + [c for c in ("image_id", "rel_path", "subclass", "generator", "category", "damage_type",
                                    "p", "meta_route", "final_route", "review_text") if c in t]
    return pd.concat([fp.sort_values("p", ascending=False), fn.sort_values("p")])[cols]


def write_xlsx(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            if df is None or df.empty:
                df = pd.DataFrame({"note": ["(nothing for this run)"]})
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            ws.freeze_panes = "A2"
            for c in ws[1]:
                c.font = Font(bold=True)
                c.fill = PatternFill("solid", fgColor="E8EEF4")
            for i, col in enumerate(df.columns, 1):
                vals = [str(col)] + [str(v) for v in df[col].head(200).tolist()]
                ws.column_dimensions[get_column_letter(i)].width = min(60, max(8, max(len(v) for v in vals) + 2))
                if pd.api.types.is_float_dtype(df[col]):
                    for cell in ws.iter_cols(min_col=i, max_col=i, min_row=2):
                        for c in cell:
                            c.number_format = "0.000"


# ------------------------------------------------------------- run summary

def run_summary_md(config: dict, pred: pd.DataFrame, m: pd.DataFrame, layer: pd.DataFrame) -> str:
    L = [f"# Run {config['run_id']}", "",
         (f"- **Model:** {config.get('model')} (outside detector, scores imported; {config.get('calibration', 'none')} calibration)"
          if config.get('backbone') == 'external' else
          f"- **Model:** {config.get('model')} on `{config.get('backbone', '—')}` embeddings")
         + (f", C={config['C']}" if config.get("C") else ""),
         f"- **Data:** {config.get('n_train', '—')} train / {config.get('n_val', '—')} val / {config.get('n_test', '—')} test images "
         f"(split seed {config.get('split_seed')}, grouped by source photo), preprocessing `{config.get('norm_version')}`",
         f"- **Commit:** {config.get('git_commit')} · created {config.get('created')}", ""]

    if "shortcut_auroc_raw" in config:
        L += ["## Shortcut check", "",
              f"A model that only sees file size, dimensions and format scores **AUROC {config['shortcut_auroc_raw']:.3f}** "
              f"on the raw files and **{config['shortcut_auroc_normalized']:.3f}** after normalization (0.5 = chance).", ""]

    L += ["## Test results (classifier alone, normalized images)", "",
          "| threshold | AUROC | balanced acc | fakes caught (TPR) | reals passed (TNR) | real-damaged passed |",
          "|---|---|---|---|---|---|"]
    for es, label in (("test@0.5", "p ≥ 0.5"), ("test@fpr5", f"p ≥ {config.get('threshold_fpr5', 0):.3f} (5% FPR on val)")):
        if (m.eval_set == es).any():
            L.append(f"| {label} | {_fmt(_metric(m, es, 'overall', 'auroc'), False)} | "
                     f"{_fmt(_metric(m, es, 'overall', 'balanced_accuracy'))} | {_fmt(_metric(m, es, 'overall', 'tpr_fake'))} | "
                     f"{_fmt(_metric(m, es, 'overall', 'tnr_real'))} | {_fmt(_metric(m, es, 'subclass=real_damaged', 'tnr_real'))} |")

    logo = _logo(m)
    gens = sorted(g.split("=", 1)[1] for g in m[(m.eval_set == "test@0.5") & m.group.str.startswith("generator=")].group.unique())
    if gens and config.get("backbone") == "external":
        # Not trained on FraudBench, so "seen in training" / leave-one-out don't apply: every generator is unseen.
        L += ["", "## Per generator", "", "| generator | AUROC vs reals | TPR |", "|---|---|---|"]
        for g in gens:
            L.append(f"| {g} | {_fmt(_metric(m, 'test@0.5', f'generator={g}', 'auroc'), False)} | "
                     f"{_fmt(_metric(m, 'test@0.5', f'generator={g}', 'tpr_fake'))} |")
    elif gens:
        L += ["", "## Per generator", "", "| generator | AUROC vs reals | TPR (seen in training) | TPR (held out) |", "|---|---|---|---|"]
        for g in gens:
            unseen = logo[logo.held_out_generator == g]["tpr_unseen"].iloc[0] if not logo.empty and g in set(logo.held_out_generator) else None
            L.append(f"| {g} | {_fmt(_metric(m, 'test@0.5', f'generator={g}', 'auroc'), False)} | "
                     f"{_fmt(_metric(m, 'test@0.5', f'generator={g}', 'tpr_fake'))} | {_fmt(unseen)} |")

    rob = _robustness(m)
    if len(rob) > 1:
        L += ["", "## Robustness (perturbation applied to the raw file before normalization)", "",
              "| condition | AUROC | balanced acc | TPR | TNR | real-damaged TNR |", "|---|---|---|---|---|---|"]
        for _, r in rob.iterrows():
            L.append(f"| {r['condition']} | {_fmt(r['auroc'], False)} | {_fmt(r['balanced_accuracy'])} | {_fmt(r['tpr_fake'])} | "
                     f"{_fmt(r['tnr_real'])} | {_fmt(r['tnr_real_damaged'])} |")

    if not layer.empty:
        L += ["", "## Full pipeline on the original files: what each layer caught", "",
              "Metadata flag = positive metadata evidence or a forced route. Classifier flag = p ≥ 0.5. "
              "\"Final correct\" means fakes went to reject/human review and reals were auto-approved.", "",
              "| group | n | metadata only | classifier only | both | neither | final correct | final wrong but a layer flagged it |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in layer.iterrows():
            L.append(f"| {r['group']} | {r['n']} | {_fmt(r['metadata_only_pct'])} | {_fmt(r['classifier_only_pct'])} | "
                     f"{_fmt(r['both_pct'])} | {_fmt(r['neither_pct'])} | {_fmt(r['final_correct_pct'])} | "
                     f"{_fmt(r['final_wrong_but_a_layer_flagged_pct'])} |")
        routes = layer[layer.group.str.startswith("subclass=")]
        L += ["", "| subclass | auto-approve | human review | reject |", "|---|---|---|---|"]
        for _, r in routes.iterrows():
            L.append(f"| {r['group'].split('=')[1]} | {_fmt(r['route=auto_approve_pct'])} | "
                     f"{_fmt(r['route=human_review_pct'])} | {_fmt(r['route=reject_pct'])} |")

    err = _errors(pred)
    if not err.empty:
        fp_d = err[err.error.str.startswith("false_positive") & (err.subclass == "real_damaged")]
        L += ["", f"## Errors on test: {int((err.error.str.startswith('false_positive')).sum())} reals flagged, "
              f"{int((err.error.str.startswith('false_negative')).sum())} fakes missed",
              "", "Highest-scoring real-damaged photos the classifier flagged (review these by eye):", ""]
        for _, r in fp_d.head(10).iterrows():
            L.append(f"- `{r['rel_path']}`, p={r['p']:.3f}")
        if fp_d.empty:
            L.append("- none")
        L.append("\nThe full list is in the **Errors** sheet of `results.xlsx`.")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------- cross-run

def rebuild_index(runs_root: Path) -> pd.DataFrame:
    rows, all_metrics = [], []
    for d in sorted(p for p in runs_root.iterdir() if (p / "config.json").exists() and (p / "metrics.csv").exists()):
        cfg = json.loads((d / "config.json").read_text())
        m = pd.read_csv(d / "metrics.csv")
        all_metrics.append(m)
        row = {"run_id": cfg["run_id"], "created": cfg.get("created"), "model": cfg.get("model"),
               "backbone": cfg.get("backbone"), "C": cfg.get("C"), "n_test": cfg.get("n_test"),
               "git_commit": cfg.get("git_commit"), "notes": cfg.get("notes", "")}
        for (es, g, k), name in zip(HEADLINE, HEADLINE_NAMES):
            row[name] = _metric(m, es, g, k)
        rob = _robustness(m)
        if len(rob) > 1:
            row["worst_robust_auroc"] = float(rob["auroc"].iloc[1:].min())
            row["worst_robust_condition"] = rob.iloc[1:].loc[rob["auroc"].iloc[1:].idxmin(), "condition"]
        logo = _logo(m)
        if not logo.empty:
            row["mean_tpr_unseen_generator"] = float(logo["tpr_unseen"].mean())
        rows.append(row)
    index = pd.DataFrame(rows)
    if index.empty:
        return index
    index.to_csv(runs_root / "runs_index.csv", index=False)
    metrics = pd.concat(all_metrics, ignore_index=True)
    gen = metrics[(metrics.eval_set == "test@0.5") & metrics.group.str.startswith("generator=") & (metrics.metric == "tpr_fake")]
    gen_cmp = gen.pivot_table(index="group", columns="run_id", values="value", aggfunc="first").reset_index() if not gen.empty else pd.DataFrame()
    write_xlsx(runs_root / "all_runs.xlsx", {"Runs": index, "Per-generator TPR": gen_cmp, "All metrics": metrics})
    (runs_root / "SUMMARY.md").write_text(overall_summary_md(index), encoding="utf-8")
    return index


def overall_summary_md(index: pd.DataFrame) -> str:
    L = ["# Results across all runs", "", f"{len(index)} run(s). Each run's details are in `runs/<run_id>/summary.md` "
         "and `results.xlsx`, and every metric from every run is in `all_runs.xlsx`.", "",
         "| run | model | test AUROC | balanced acc | fakes caught | reals passed | real-damaged passed | TPR @5% FPR | unseen-generator TPR | worst robustness AUROC | pipeline balanced acc |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in index.sort_values("created").iterrows():
        L.append(f"| `{r['run_id']}` | {r['model']} ({r['backbone']}) | {_fmt(r.get('test_auroc'), False)} | "
                 f"{_fmt(r.get('test_bal_acc'))} | {_fmt(r.get('test_tpr_fake'))} | {_fmt(r.get('test_tnr_real'))} | "
                 f"{_fmt(r.get('test_tnr_real_damaged'))} | {_fmt(r.get('tpr_fake_at_5pct_fpr'))} | "
                 f"{_fmt(r.get('mean_tpr_unseen_generator'))} | "
                 f"{_fmt(r.get('worst_robust_auroc'), False)}{' (' + str(r['worst_robust_condition']) + ')' if isinstance(r.get('worst_robust_condition'), str) else ''} | "
                 f"{_fmt(r.get('pipeline_bal_acc'))} |")
    if index["test_auroc"].notna().any():
        best = index.loc[index["test_auroc"].idxmax()]
        L += ["", f"**Best test AUROC:** `{best['run_id']}` ({best['model']}, {best['backbone']}) at {best['test_auroc']:.3f}."]
    L += ["", "Reading guide:",
          "- *Reals passed* and *real-damaged passed* count most: a miss there accuses an honest customer.",
          "- *Unseen-generator TPR* is the mean leave-one-generator-out detection rate, a stand-in for the next new generator.",
          "- *Pipeline balanced acc* scores the whole system on the original files, with metadata and classifier fused in `risk.py`. "
          "Fakes count as correct when routed to reject or review, reals when auto-approved."]
    return "\n".join(L) + "\n"
