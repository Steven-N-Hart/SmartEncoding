"""The final EAGLE heads and their scores on the external cohorts. The module reuses the trainer of
`aim1.train.train_mil` and the code of `aim1.train.final_models` and `aim1.train.external_scores`.

Run from the root of the repository, after `source configs/env.sh`. The steps, in this order:

    uv run python -m aim1.train.eagle_final lists --out $W/run_lists/v1/eagle
    uv run python -m aim1.train.eagle_heads fit --runs $W/run_lists/v1/eagle_dev.tsv --workers 1 --splits inner_val
    nohup uv run python -m aim1.train.final_models train --runs $W/run_lists/v1/eagle_final.tsv \\
        --worker 0 --workers 1 > $D/logs/eagle_final.log 2>&1 &
    uv run python -m aim1.train.external_scores lists --finals $W/run_lists/v1/eagle_final.tsv \\
        --cohorts cptac_brca --out $W/run_lists/v1/eagle_cptac_brca.tsv
    uv run python -m aim1.train.eagle_final score --runs $W/run_lists/v1/eagle_cptac_brca.tsv
    uv run python -m aim1.train.eagle_final audit --runs $W/run_lists/v1/eagle_cptac_brca.tsv \\
        --out $W/qc/v3/eagle_scores_cptac_brca.tsv

The head is the `mean` head on the EAGLE embedding of each bag (`eagle_heads` in configs/aim1.yaml; `aim1.train.eagle_heads`),
trained as a final model (`aim1.train.final_models`) on every labelled bag of TCGA-BRCA: its configuration is the one with the best pooled
inner-validation metric of the seed-0 A0 search of Virchow2 and `mean` (`final_models.pooled_hp`), and it trains for the
median best epoch of the seed-0 development heads of the task, with the median of their thresholds
(`final_models.final_rule`). The development heads are the EAGLE runs of `aim1.train.eagle_heads`; a fold whose A0 choice is not the pooled
configuration needs a new one, and `lists` writes these as a run list for `aim1.train.eagle_heads fit` (`<out>_dev.tsv`).
`<out>_final.tsv` has one final head for each task and seed of `seeds.training_seeds.eagle`, and `final_models train`
trains them (it reads the TCGA-BRCA EAGLE embeddings for an EAGLE head). The tasks are those of `analysis.external_tasks`
for the cohorts of `eagle_external` in configs/aim1.yaml; BCNB has no EAGLE run.

`score` applies each head as it is saved, with its threshold, to the bags of the external cohort: the mean of the EAGLE
embeddings of the slides of a bag (a slide with fewer tiles than the budget keeps all of them). It writes the same prediction files and records as `aim1.train.external_scores` (`split = external`,
`outer_fold = -1`, `n_tiles_used` the tiles of the bag's slides), a cohort is scored once, and a cohort whose label table
does not match its recorded hash stops the scoring.

`audit` reads the scores of a run list back and writes one row for each run: the prediction file, record and provenance
file exist; one row for each bag of the cohort, in bag order; the layout of an external score; finite scores that sum
to 1; the tile counts of the EAGLE file; the labels of the label table; and the threshold of the saved head. It also
stops on a score of the cohort that is not in the run list. It does not compute a metric.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from aim1.config import load_config
from aim1.versions import git_commit
from aim1.provenance import git_dirty, provenance_path, write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import TaskBag, class_index, n_folds
from aim1.train.external_scores import (NO_FOLD, ScoreSpec, label_file, prediction_path, read_scores,
                                        record_path, run_one, todo)
from aim1.train.final_models import FinalSpec, dev_spec, model_path, pooled_hp, write_finals
from aim1.train.registry import write_runs
from aim1.train.runs import best_hp

STEP = "eagle_final"
AUDIT_CHECKS = ["in_store", "record_complete", "provenance_file", "rows_match", "unique_patients", "layout",
                "scores_valid", "tiles_match", "labels_match", "threshold_match"]


def external_tasks(cfg) -> list[str]:
    """The tasks that EAGLE scores on an external cohort: those of `analysis.external_tasks` for each EAGLE cohort."""
    tasks = cfg["analysis"]["external_tasks"]
    cohorts = list(cfg["eagle_external"]["output"])
    unknown = [c for c in cohorts if c not in tasks]
    if unknown:
        raise ValueError(f"no external tasks for {unknown}; `analysis.external_tasks` lists {sorted(tasks)}")
    return sorted({t for c in cohorts for t in tasks[c]}, key=lambda t: int(t[1:]))


def make_lists(cfg, pred_dir: Path):
    """The new seed-0 development heads, the final heads, and the pooled configuration of each task."""
    e = cfg["eagle_heads"]
    if e["regime"] != "primary":
        raise ValueError(f"the EAGLE heads are in the regime {e['regime']}: the development runs of a final model are "
                         "in the primary regime (final_models.dev_spec)")
    seeds = range(int(cfg["seeds"]["training_seeds"]["eagle"]))
    dev, finals, rows = [], [], []
    for task in external_tasks(cfg):
        folds = range(n_folds(cfg, cfg["training"]["tasks"][task]["cohorts"]))
        hp, scores = pooled_hp(cfg, pred_dir, task, e["encoder"], e["aggregator"])
        fold_hp = {f: best_hp(pred_dir, cfg, task, e["encoder"], e["aggregator"], f) for f in folds}
        dev += [dev_spec(task, e["encoder"], e["aggregator"], e["arm"], e["budget"], f, hp)
                for f, fh in fold_hp.items() if fh != hp]
        finals += [FinalSpec(task, e["encoder"], e["aggregator"], e["arm"], e["budget"], s, hp) for s in seeds]
        rows.append({"task": task, "encoder": e["encoder"], "aggregator": e["aggregator"], "hp": hp,
                     "scores": ";".join(f"{x:.6f}" for x in scores),
                     "fold_hp": ";".join(f"{f}:{fh}" for f, fh in fold_hp.items())})
    return dev, finals, pd.DataFrame(rows)


def read_external(path: Path, tiles: int) -> tuple[list[str], np.ndarray, list[int]]:
    """The slides of an external EAGLE output file (sorted), their embeddings (float32, one row each) and their tile
    counts. A slide has 1 to `tiles` tiles: a slide with fewer than the budget keeps all of them."""
    names, rows, counts = [], [], []
    with h5py.File(path, "r") as f:
        for name in sorted(f.keys()):
            g = f[name]
            n = g["coords"].shape[0]
            if g.attrs.get("selection_unit") != "slide" or not 1 <= n <= tiles:
                raise ValueError(f"{path} {name}: not 1 to {tiles} tiles selected for the slide")
            names.append(name)
            rows.append(np.asarray(g["embedding"], dtype=np.float32))
            counts.append(int(n))
    x = np.stack(rows)
    if not np.isfinite(x).all():
        raise ValueError(f"{path}: an embedding is not finite")
    return names, x, counts


def external_run(cfg, cohort: str) -> Path:
    """The output directory of the EAGLE run on an external cohort (`aim1.eagle.launch --out`)."""
    return Path(cfg["eagle_external"]["output"][cohort])


def features_path(cfg, cohort: str) -> Path:
    """The EAGLE file of an external cohort: one group for each slide (the layout of `aim1.eagle.launch`)."""
    return external_run(cfg, cohort) / "output/features/2mpp/eagle" / f"{cohort}.h5"


def load_external_eagle(cfg, cohort: str, task: str) -> tuple[list[TaskBag], dict[str, np.ndarray], dict[str, int]]:
    """The bags of an external cohort for a task (one row for each slide: its EAGLE embedding), and the tiles of each bag."""
    classes = cfg["training"]["tasks"][task]["classes"]
    lt = cfg["external_scores"]["label_tables"][cohort]
    labels = pd.read_parquet(label_file(cfg, cohort))
    if "cohort" in labels.columns:
        labels = labels[labels["cohort"] == cohort]
    labels = dict(zip(labels[lt["key"]].astype(str), labels[task]))
    names, x, counts = read_external(features_path(cfg, cohort), int(cfg["eagle_run"]["tiles"]))
    row = {s: i for i, s in enumerate(names)}
    table = pd.read_csv(cfg.output("bags") / cohort / "bags.tsv", sep="\t", dtype={"bag": str, "slide": str})
    # A bag whose slides are all in `eagle_external.skipped_slides` is not scored. A
    # bag with only some of them would change its mean embedding, so it stops.
    skipped = set(cfg["eagle_external"].get("skipped_slides", {}).get(cohort, []))
    if skipped - set(table["slide"]):
        raise ValueError(f"{cohort}: skipped slides that are not in the bag store: {sorted(skipped - set(table['slide']))}")
    bags, tiles = [], {}
    for name, r in table.sort_values(["bag", "slide"]).groupby("bag", sort=True):
        slides = tuple(r["slide"].astype(str))
        if skipped.intersection(slides):
            if not skipped.issuperset(slides):
                raise ValueError(f"{cohort} {name}: only some of its slides are skipped")
            continue
        missing = [s for s in slides if s not in row]
        if missing:
            raise ValueError(f"{cohort} {name}: {missing[0]} has no EAGLE embedding")
        bags.append(TaskBag(cohort, str(name), slides, (1,) * len(slides), tuple(row[s] for s in slides), NO_FOLD,
                            class_index(labels.get(str(name)), classes)))
        tiles[str(name)] = sum(counts[row[s]] for s in slides)
    return bags, {cohort: x}, tiles


class ExternalEagle:
    """The bags and EAGLE embeddings of one external cohort, read once for each task."""

    def __init__(self, cfg, cohort: str):
        self.cfg, self.cohort, self._tasks = cfg, cohort, {}

    def task(self, task: str):
        if task not in self._tasks:
            self._tasks[task] = load_external_eagle(self.cfg, self.cohort, task)
        return self._tasks[task]


def score_eagle(spec: ScoreSpec, cfg, data: ExternalEagle, device: str = "cpu") -> tuple[pd.DataFrame, dict]:
    """The predictions of one final EAGLE head on one external cohort, and the saved head's threshold and epochs."""
    import torch

    from aim1.train.aggregators import build
    from aim1.train.datasets import embed
    from aim1.train.train_mil import budget_fields, label_value, predict

    f, e, t = spec.final, cfg["eagle_heads"], cfg["training"]
    classes = list(t["tasks"][f.task]["classes"])
    bags, features, tiles = data.task(f.task)
    saved = torch.load(model_path(cfg, f), map_location=device, weights_only=False)
    if list(saved["classes"]) != classes:
        raise ValueError(f"{f.key}: the model has classes {saved['classes']}, the task {classes}")
    dim = next(iter(features.values())).shape[1]
    model = build(f.aggregator, dim, len(classes), t["aggregators"][f.aggregator]).to(device)
    model.load_state_dict(saved["state_dict"])
    threshold = float(saved["threshold_val"])
    probs, _ = predict(model, [embed(features, b).mean(0, keepdims=True) for b in bags], device)
    kind, value = budget_fields(f.budget)
    commit = git_commit()
    rows = [{"run_key": spec.key, "task": f.task, "cohort": b.cohort, "encoder": f.encoder, "grid": e["grid"],
             "aggregator": f.aggregator, "arm": f.arm, "hp": f.hp, "budget_kind": kind, "budget_value": value,
             "n_tiles_used": tiles[b.name], "regime": e["regime"], "outer_fold": NO_FOLD, "split": "external",
             "seed": f.seed, "draw": 0, "patient_id": b.name, "y_true": label_value(b.y, classes),
             **{f"score_{c}": float(prob[i]) for i, c in enumerate(classes)}, "threshold_val": threshold,
             "best_epoch": saved.get("best_epoch"), "git_commit": commit, "config_hash": cfg.sha256}
            for b, prob in zip(bags, probs)]
    frame = pd.DataFrame(rows)
    if len(classes) == 2 and len(frame):
        frame["y_true"] = frame["y_true"].astype("Int8")
    return frame, {"threshold_val": threshold, "best_epoch": saved.get("best_epoch"), "bags": len(bags)}


def eagle_inputs(cfg, spec: ScoreSpec) -> list[Path]:
    """The files that a score reads, for its provenance."""
    h5 = features_path(cfg, spec.cohort)
    return [model_path(cfg, spec.final), label_file(cfg, spec.cohort), cfg.output("bags") / spec.cohort / "bags.tsv",
            h5, provenance_path(h5)]


def main_lists(args, cfg) -> int:
    outs = [check_output(cfg, f"{args.out}_{name}.tsv") for name in ("dev", "final", "hp")]
    dev, finals, table = make_lists(cfg, cfg.output("predictions"))
    write_runs(dev, outs[0])
    write_finals(finals, outs[1])
    table.to_csv(outs[2], sep="\t", index=False)
    for out in outs:
        write_provenance(out, config_path=cfg.path, extra={"step": STEP, "dev_runs": len(dev), "final_heads": len(finals)})
    print(f"{len(dev)} new development heads: {outs[0]}\n{len(finals)} final heads: {outs[1]}\n"
          f"pooled configurations: {outs[2]}")
    return 0


def main_score(args, parser, cfg) -> int:
    if git_dirty():
        parser.error("the code has changes that are not committed; commit them first")
    specs = read_scores(args.runs)
    other = [s.key for s in specs if s.final.arm != cfg["eagle_heads"]["arm"]]
    if other:
        parser.error(f"{len(other)} runs are not EAGLE heads, for example {other[0]}")
    outside = sorted({s.cohort for s in specs} - set(cfg["eagle_external"]["output"]))
    if outside:
        parser.error(f"EAGLE has no run on {outside} (`eagle_external` in the configuration)")
    mine, problems = todo(cfg, specs, 0, 1)
    for p in problems:
        print(f"STOP {p}")
    if problems:
        return 1
    device, gpu_name = "cpu", "cpu"
    if args.gpu is not None:
        import torch
        device, gpu_name = f"cuda:{args.gpu}", torch.cuda.get_device_name(args.gpu)
    print(f"{len(mine)} EAGLE runs to score on {gpu_name} ({device})", flush=True)
    commit, data, failed = git_commit(), {}, 0
    for i, spec in enumerate(mine, 1):
        d = data.setdefault(spec.cohort, ExternalEagle(cfg, spec.cohort))
        status, message = run_one(spec, cfg, d, device, commit, gpu_name, scorer=score_eagle, inputs=eagle_inputs,
                                  step=STEP)
        failed += status != "complete"
        print(f"[{i}/{len(mine)}] {status} {spec.key}: {message}", flush=True)
    print(f"{len(mine) - failed} complete, {failed} failed", flush=True)
    return 1 if failed else 0


def audit_run(cfg, spec: ScoreSpec, data: ExternalEagle) -> dict:
    """The checks of `AUDIT_CHECKS` for one scored run, and `passes` if all of them hold."""
    import torch

    from aim1.train.train_mil import label_value

    f = spec.final
    path, record = prediction_path(cfg, spec), record_path(cfg, spec)
    row = {"run_key": spec.key, "cohort": spec.cohort, "task": f.task, "seed": f.seed, "rows": 0}
    row |= {c: False for c in AUDIT_CHECKS}
    row["in_store"] = path.is_file()
    row["record_complete"] = record.is_file() and json.loads(record.read_text())["status"] == "complete"
    row["provenance_file"] = provenance_path(path).is_file()
    if row["in_store"]:
        frame = pd.read_parquet(path)
        bags, _, tiles = data.task(f.task)
        classes = list(cfg["training"]["tasks"][f.task]["classes"])
        scores = frame[[c for c in frame.columns if c.startswith("score_")]].to_numpy(dtype=float)
        expected = [label_value(b.y, classes) for b in bags]
        saved = float(torch.load(model_path(cfg, f), map_location="cpu", weights_only=False)["threshold_val"])
        row["rows"] = len(frame)
        row["rows_match"] = frame["patient_id"].tolist() == [b.name for b in bags]
        row["unique_patients"] = bool(frame["patient_id"].is_unique)
        row["layout"] = bool((frame["split"] == "external").all() and (frame["outer_fold"] == NO_FOLD).all()
                             and (frame["draw"] == 0).all() and (frame["run_key"] == spec.key).all()
                             and (frame["seed"] == f.seed).all() and (frame["arm"] == f.arm).all())
        row["scores_valid"] = bool(np.isfinite(scores).all() and np.allclose(scores.sum(axis=1), 1.0, atol=1e-4))
        row["tiles_match"] = frame["n_tiles_used"].tolist() == [tiles[b.name] for b in bags]
        row["labels_match"] = len(frame) == len(expected) and all(
            (pd.isna(a) and pd.isna(b)) or a == b for a, b in zip(frame["y_true"], expected))
        row["threshold_match"] = bool(np.allclose(frame["threshold_val"].to_numpy(dtype=float), saved, equal_nan=True))
    row["passes"] = all(row[c] for c in AUDIT_CHECKS)
    return row


def main_audit(args, parser, cfg) -> int:
    specs = read_scores(args.runs)
    outside = sorted({s.cohort for s in specs} - set(cfg["eagle_external"]["output"]))
    if outside:
        parser.error(f"EAGLE has no run on {outside} (`eagle_external` in the configuration)")
    out = check_output(cfg, args.out)
    data = {s.cohort: ExternalEagle(cfg, s.cohort) for s in specs}
    table = pd.DataFrame([audit_run(cfg, s, data[s.cohort]) for s in specs])
    table.to_csv(out, sep="\t", index=False)
    listed, unlisted = {s.key for s in specs}, []
    for cohort in data:
        folder = prediction_path(cfg, next(s for s in specs if s.cohort == cohort)).parent
        unlisted += sorted(p.name.removesuffix(".parquet") for p in folder.glob(f"*__EAGLE__*__{cohort}.parquet")
                           if p.name.removesuffix(".parquet") not in listed)
    for cohort, g in table.groupby("cohort"):
        print(f"{cohort}: {int(g['passes'].sum())} of {len(g)} runs pass")
    for key in unlisted:
        print(f"STOP {key}: a score of this cohort that is not in the run list")
    write_provenance(out, inputs=[Path(args.runs)], config_path=cfg.path,
                     extra={"step": STEP, "runs": len(table), "passing": int(table["passes"].sum()), "unlisted": unlisted})
    print(f"wrote {out}")
    return 0 if table["passes"].all() and not unlisted else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    lists = sub.add_parser("lists", help="write the new development heads and the final heads")
    lists.add_argument("--out", required=True, help="the prefix of the new lists: <out>_dev.tsv, <out>_final.tsv, <out>_hp.tsv")
    score = sub.add_parser("score", help="score the final heads on the external cohorts")
    score.add_argument("--runs", required=True, help="the run list of `aim1.train.external_scores lists`")
    score.add_argument("--gpu", type=int, help="the GPU (default: the CPU)")
    audit = sub.add_parser("audit", help="check the scores of a run list and write one row for each run")
    audit.add_argument("--runs", required=True, help="the run list that `score` used")
    audit.add_argument("--out", required=True, help="the new table (TSV)")
    args = parser.parse_args(argv)
    cfg = load_config()
    if args.command == "lists":
        return main_lists(args, cfg)
    return main_score(args, parser, cfg) if args.command == "score" else main_audit(args, parser, cfg)


if __name__ == "__main__":
    sys.exit(main())
