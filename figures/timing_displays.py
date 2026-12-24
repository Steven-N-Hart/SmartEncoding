"""Timing tables and figures (Supplementary Tables 9 and 10, Fig. 6 and Supplementary Fig. 5).

Inputs are TSVs with the five columns of aim1.analysis.timing_fit, plus
cohort, encoder, budget_label, cache_state, selected_tiles and the six <stage>_s
columns from aim1.timing.run_timing table. Unknown pipeline IDs also need arm.
--runs contains the eight Table 9 pipelines on the complete timing set;
--sweep contains fraction-budget runs on the sweep subset, including A0 at 1.
Use one task/aggregator and execution setting per input (not pooled timings).
--distil is the existing distil.tsv from aim1.analysis.distil; no performance
estimates or confidence intervals are calculated here.

Repeats are averaged within slide before medians/IQRs across slides. Speedup
is the ratio of median total times, always relative to exhaustive Prov-GigaPath
on the same slides. Table 10 uses the TCGA sweep slides at table_fraction:
median encode milliseconds/actual selected tile, and the ratio of median
encode times to exhaustive teacher encoding. These are encoder-stage costs,
not end-to-end speedups. Supplementary Fig. 5 uses the same TCGA subset at every fraction.
The timing_fit functions supply fits/residuals, including failed fits.

Example (--out must be a new directory below $D):
    uv run python figures/timing_displays.py \\
      --runs $W/timing/raw/full.tsv --sweep $W/timing/raw/sweep.tsv \\
      --timing-set $W/timing/v1/timing_set.tsv \\
      --distil $W/analysis/v1/distil/distil.tsv --out $W/timing/displays/v1

Use --synthetic for CPU fixtures: every figure/table is labelled as test data.
The LaTeX rows (tab_timing.tex and tab_distil.tex) are written to --out only.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aim1 import seeds
from aim1.analysis.timing_fit import COLUMNS, budget_times, fit_pipelines, sweep_runs
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.timing.run_timing import STAGES
from tab_distil import table_rows

STAGE_COLUMNS = [f"{s}_s" for s in STAGES]
STAGE_LABELS = ["Open / mask", "Low-mag", "Select", "Read tiles", "Encode", "Aggregate"]
ENCODERS = {"gigapath": "Prov-GigaPath", "gigapath-flash": "GigaPath-Flash", "virchow2": "Virchow2"}


def prepare(table, cfg):
    """Validate runs before any summaries. Do not silently drop bad measurements."""
    required = set(COLUMNS + STAGE_COLUMNS + ["cohort", "encoder", "budget_label", "cache_state", "selected_tiles"])
    if required - set(table):
        raise ValueError(f"Missing timing columns: {sorted(required - set(table))}")
    t = table.copy()
    if t.empty or t[list(required - {"budget"})].isna().any().any():
        raise ValueError("Empty or incomplete timing measurements")
    if not set(t.cache_state) <= {"warm", "cold"}:
        raise ValueError("Unknown cache state")
    if "status" in t and (~t.status.fillna("ok").eq("ok")).any():
        raise ValueError("Contaminated or failed timing runs")
    if "mode" in t and t["mode"].eq("smoke").any():
        raise ValueError("Smoke runs are not campaign results")
    specs = cfg["timing"]["pipelines"]
    arms = []
    for r in t.to_dict("records"):
        spec = specs.get(r["pipeline"])
        arm = r.get("arm")
        if pd.isna(arm):
            arm = spec["arm"] if spec else None
        if not arm:
            raise ValueError(f"Unknown pipeline {r['pipeline']}: supply its arm")
        if spec and (arm != spec["arm"] or r["encoder"] != spec["encoder"]):
            raise ValueError("Pipeline does not match its configured arm/encoder")
        arms.append(arm)
    t["arm"] = arms
    keys = ["pipeline", "cohort", "slide_id", "budget_label", "cache_state", "repeat"]
    if t.duplicated(keys).any():
        raise ValueError("Duplicate timing repeat")
    for col in STAGE_COLUMNS + ["seconds", "selected_tiles", "repeat"]:
        t[col] = pd.to_numeric(t[col], errors="raise")
        if not np.isfinite(t[col]).all() or (t[col] < 0).any():
            raise ValueError(f"Invalid {col}")
    if (t.seconds <= 0).any() or (t.selected_tiles <= 0).any() or (t.encode_s <= 0).any():
        raise ValueError("Positive seconds, encode_s and selected_tiles are required")
    if (t.selected_tiles % 1 != 0).any() or (t.repeat % 1 != 0).any():
        raise ValueError("Tile counts and repeat IDs must be integers")
    if (t[STAGE_COLUMNS].sum(axis=1) > t.seconds * (1 + 1e-9)).any():
        raise ValueError("Stage times exceed total seconds")
    t["budget"] = pd.to_numeric(t.budget, errors="raise")
    fraction = t.budget.notna()
    if not np.isfinite(t.loc[fraction, "budget"]).all() or not t.loc[fraction, "budget"].between(0, 1, inclusive="right").all():
        raise ValueError("Invalid fraction budget")
    for r in t.itertuples():
        if pd.notna(r.budget) and r.budget_label != seeds.budget(fraction=r.budget):
            raise ValueError("Fraction and budget_label disagree")
        if pd.isna(r.budget) and not r.budget_label.startswith("c"):
            raise ValueError("Count budgets need a c-prefixed budget_label")
        if r.arm == "A0" and r.budget != 1:
            raise ValueError("An exhaustive A0 run must have fraction 1")
    # GPU/host/task settings must not be silently pooled. Precision and batch size
    # may differ by encoder, but must be constant within an encoder.
    for col in ["host", "pci_bus_id", "gpu_uuid", "aggregator", "task", "num_workers"]:
        values = t.loc[~t.arm.eq("EAGLE"), col] if col == "aggregator" and col in t else t.get(col)
        if values is not None and values.nunique() > 1:
            raise ValueError(f"Mixed execution settings: {col}")
    for col in ["precision", "batch_size"]:
        if col in t and (t.groupby("encoder")[col].nunique() > 1).any():
            raise ValueError(f"Mixed execution settings: {col}")
    t["slide_key"] = t.cohort.astype(str) + "/" + t.slide_id.astype(str)
    return t


def compatible_inputs(full, sweep, cfg):
    """The sweep can reuse full-set runs, but their measurements must agree."""
    joined = pd.concat([full, sweep], ignore_index=True)
    key = ["pipeline", "cohort", "slide_id", "budget_label", "cache_state", "repeat"]
    columns = STAGE_COLUMNS + ["seconds", "selected_tiles", "encoder", "arm", "budget"]
    columns += [c for c in ["aggregator", "task", "precision", "batch_size", "host", "gpu_uuid"] if c in joined]
    duplicates = joined[joined.duplicated(key, keep=False)]
    if not duplicates.empty and (duplicates.groupby(key)[columns].nunique(dropna=False) > 1).any().any():
        raise ValueError("Reused full-set/sweep measurements disagree")
    prepare(joined.drop_duplicates(key), cfg)


def require_slides(group, members, repeats):
    if set(group.slide_key) != set(members):
        raise ValueError("Timing slide coverage differs from the timing set")
    if group.duplicated(["slide_key", "repeat"]).any():
        raise ValueError("Duplicate timing repeat within a budget")
    if not group.groupby("slide_key").repeat.apply(lambda s: set(s) == set(range(repeats))).all():
        raise ValueError(f"Incomplete repeats: expected {repeats} per slide")


def summarize_full(runs, members, cfg):
    if set(runs.pipeline) != set(cfg["timing"]["pipelines"]):
        raise ValueError("Expected exactly the eight Table 9 pipelines")
    rows = []
    for cache in sorted(runs.cache_state.unique()):
        for pipeline, spec in cfg["timing"]["pipelines"].items():
            budget = seeds.budget(fraction=spec["fraction"]) if "fraction" in spec else seeds.budget(count=spec["count"])
            g = runs[(runs.cache_state == cache) & (runs.pipeline == pipeline)]
            if set(g.budget_label) != {budget}:
                raise ValueError(f"Missing or unexpected Table 9 budget: {pipeline}")
            require_slides(g, members, cfg["timing"]["repeats"]["A0" if spec["arm"] == "A0" else "sparse"])
            means = g.groupby("slide_key")[STAGE_COLUMNS + ["seconds"]].mean()
            row = {"cache_state": cache, "pipeline": pipeline, "encoder": spec["encoder"],
                   "arm": spec["arm"], "budget_label": budget, "n_slides": len(means)}
            for col in means:
                row[col] = means[col].median()
                row[col + "_q25"] = means[col].quantile(.25)
                row[col + "_q75"] = means[col].quantile(.75)
            rows.append(row)
    result = pd.DataFrame(rows)
    for cache, g in result.groupby("cache_state"):
        baseline = g.loc[g.arm.eq("A0"), "seconds"].item()
        result.loc[g.index, "speedup"] = baseline / g.seconds
    return result


def summarize_sweep(runs, members, cfg):
    t = runs[runs.cache_state.eq("warm") & runs.budget.notna()].copy()
    # A0 supplies the 100% point of the corresponding A1 curve, without rerunning it.
    t["pipeline"] = t.arm.replace({"A0": "A1"}) + ":" + t.encoder
    for _, g in t.groupby(["pipeline", "budget"]):
        require_slides(g, members, cfg["timing"]["repeats"]["A0" if g.budget.iloc[0] == 1 else "sparse"])
    t["slide_id"] = t.slide_key  # timing_fit identifies slides with this column
    times = budget_times(sweep_runs(t, members))
    fits, residuals = fit_pipelines(times, cfg["analysis"]["timing"]["residual_limit"])
    return t, fits, residuals


def encoder_times(sweep, cfg):
    """TCGA encoder-stage medians, separate from the whole-set total-time fit."""
    d = cfg["analysis"]["distillation"]
    t = sweep[sweep.cohort.eq("tcga_brca") & sweep.arm.isin(["A0", "A1"]) &
              sweep.encoder.isin([d["teacher"], d["student"]])].copy()
    if t.empty:
        raise ValueError("No TCGA sweep slides for distillation displays")
    t["ms_per_tile"] = 1000 * t.encode_s / t.selected_tiles
    means = t.groupby(["encoder", "budget", "slide_key"])[["encode_s", "ms_per_tile"]].mean()
    summary = means.groupby(["encoder", "budget"]).median().reset_index()
    summary["n_slides"] = means.groupby(["encoder", "budget"]).size().to_numpy()
    baseline = summary.loc[summary.encoder.eq(d["teacher"]) & summary.budget.eq(1), "encode_s"].item()
    if baseline <= 0:
        raise ValueError("Nonpositive exhaustive teacher encoding time")
    summary["time_ratio"] = summary.encode_s / baseline
    rows = []
    for role, encoder in [("Teacher", d["teacher"]), ("Student", d["student"])]:
        selected = summary[summary.encoder.eq(encoder) & np.isclose(summary.budget, d["table_fraction"])]
        if len(selected) != 1:
            raise ValueError(f"Missing Table 10 timing budget for {encoder}")
        rows.append({"role": role, **selected.iloc[0].to_dict()})
    return summary, pd.DataFrame(rows)


def pipeline_label(row):
    budget = row.budget_label
    suffix = "exhaustive" if row.arm == "A0" else (f"{100 * float(budget[1:]):g}%" if budget.startswith("f") else f"b={int(budget[1:])}")
    return f"{row.arm} {suffix} / {ENCODERS.get(row.encoder, row.encoder)}"


def table_nine(summary, fits):
    def cell(row, col):
        if col == "seconds":
            return f"{row.seconds:.0f} [{row.seconds_q25:.0f}, {row.seconds_q75:.0f}]"
        return f"{getattr(row, col):.1f}"
    lines = []
    for cache, g in summary.groupby("cache_state"):
        lines.append(r"\multicolumn{10}{l}{" + f"{cache.capitalize()} cache; n={int(g.n_slides.iloc[0])} slides" + r"}\\")
        for r in g.itertuples():
            name = pipeline_label(r).replace("%", r"\%")
            label, encoder = name.split(" / ")
            lines.append(" & ".join([label, encoder] + [cell(r, c) for c in STAGE_COLUMNS + ["seconds"]] + [f"{r.speedup:.2f}"]) + r"\\")
    for r in fits.itertuples():
        fixed = r.t_fixed / r.t_at_1 if r.t_at_1 > 0 else np.nan
        label = r.pipeline.replace("_", r"\_")
        lines.append(r"\multicolumn{10}{l}{" + f"Warm sweep {label}, n={r.n_slides}: fixed fraction {fixed:.2f}" + r"}\\")
    return "\n".join(lines) + "\n"


def draw_cost(summary, fits, residuals, cfg):
    warm = summary[summary.cache_state.eq("warm")]
    if warm.empty:
        raise ValueError("Figure 6 requires warm-cache timings")
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.25, 1]}, layout="constrained")
    y = np.arange(len(warm))
    left = np.zeros(len(warm))
    for col, name in zip(STAGE_COLUMNS, STAGE_LABELS):
        a.barh(y, warm[col], left=left, label=name)
        left += warm[col].to_numpy()
    # Medians of components are not additive: show the total median separately.
    a.hlines(y, warm.seconds_q25, warm.seconds_q75, color="black", lw=1.5)
    a.plot(warm.seconds, y, "kD", ms=3, label="Total median [IQR]")
    a.set_yticks(y, [pipeline_label(r) for r in warm.itertuples()])
    a.invert_yaxis()
    a.set_xlabel("Seconds per slide (bars: stage medians; diamonds: total)")
    a.set_title(f"a  Warm cache, n={int(warm.n_slides.iloc[0])} slides")
    a.legend(fontsize=7, loc="lower right")
    d = cfg["analysis"]["distillation"]
    teacher = residuals[residuals.pipeline.eq("A1:" + d["teacher"])]
    baseline = teacher.loc[teacher.budget.eq(1), "seconds"].item()
    for encoder in [d["teacher"], d["student"]]:
        g = residuals[residuals.pipeline.eq("A1:" + encoder)].sort_values("budget")
        if g.empty or set(g.budget) != set(teacher.budget):
            raise ValueError("Teacher and student sweep budgets differ")
        f = fits[fits.pipeline.eq("A1:" + encoder)].iloc[0]
        label = ENCODERS.get(encoder, encoder)
        if not f.holds or f.residual_check != "yes":
            label += " (fit not validated)"
        line, = b.plot(g.budget, baseline / g.seconds, "o", label=label)
        # Limit the fit to measured budgets; do not draw an invalid reciprocal.
        x = np.geomspace(g.budget.min(), g.budget.max(), 100)
        prediction = f.t_fixed + x * f.t_var
        if (prediction > 0).all():
            b.plot(x, baseline / prediction, "--", color=line.get_color())
    b.plot(teacher.budget.sort_values(), 1 / teacher.budget.sort_values(), ":", color="gray", label="Ideal 1/φ")
    b.set(xscale="log", yscale="log", xlabel="Fraction budget φ", ylabel="Speedup over exhaustive Prov-GigaPath",
          title=f"b  Warm sweep, n={int(teacher.n_slides.iloc[0])} slides")
    b.legend(fontsize=8)
    return fig


def draw_distil(times, distil, cfg):
    d = cfg["analysis"]["distillation"]
    mean = distil[distil.task.eq("mean")].copy()
    if mean.duplicated("budget").any():
        raise ValueError("More than one distillation mean per budget")
    mean = mean.set_index("budget")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for encoder, term in [(d["teacher"], "d_teacher"), (d["student"], "d_student")]:
        g = times[times.encoder.eq(encoder)].sort_values("budget")
        points = []
        for r in g.itertuples():
            if r.budget == 1:
                if encoder == d["teacher"]:
                    value, low, high = 0, 0, 0
                else:
                    row = mean.loc[seeds.budget(fraction=d["table_fraction"])]
                    value, low, high = [row[k] for k in ["d_student_all", "d_student_all_low", "d_student_all_high"]]
            else:
                row = mean.loc[seeds.budget(fraction=r.budget)]
                value, low, high = [row[k] for k in [term, term + "_low", term + "_high"]]
            points.append((r.encode_s, value))
            a.vlines(r.encode_s, low, high, color="gray", lw=1)
            a.annotate(f"{100*r.budget:g}%", (r.encode_s, value), xytext=(3, 3), textcoords="offset points", fontsize=7)
        a.plot(*np.array(points).T, "o-", label=ENCODERS.get(encoder, encoder))
    fractions = sorted(set(times.budget) - {1.0})
    for i, fraction in enumerate(fractions):
        row = mean.loc[seeds.budget(fraction=fraction)]
        b.hlines(i, row.interaction_low, row.interaction_high, color="black")
        b.plot(row.interaction, i, "ko")
    b.set_yticks(range(len(fractions)), [f"{100*f:g}%" for f in fractions])
    b.axvline(0, color="gray", ls=":")
    b.set(xlabel="Distillation × selection interaction (95% CI)", ylabel="Fraction budget", title="b  TCGA tasks")
    a.axhline(0, color="gray", ls=":")
    a.set(xscale="log", xlabel="Encoder seconds per slide (log scale)", ylabel="Δ against exhaustive teacher (95% CI)",
          title=f"a  Warm TCGA sweep, n={int(times.n_slides.iloc[0])} slides")
    a.legend(fontsize=8)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ["runs", "sweep", "timing-set", "distil", "out"]:
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--synthetic", action="store_true", help="mark every output as test data")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    inputs = [args.runs, args.sweep, args.timing_set, args.distil]
    read = lambda p: pd.read_csv(p, sep="\t", dtype={"slide_id": str})
    members = read(args.timing_set)
    if members.duplicated(["cohort", "slide_id"]).any():
        raise ValueError("Duplicate timing-set slide")
    members["key"] = members.cohort + "/" + members.slide_id
    subset = members.sweep_subset.astype(str).str.lower().eq("true")
    if not subset.any():
        raise ValueError("Empty sweep subset")
    if not args.synthetic:
        settings = cfg["timing"]["set"]
        expected = 4 * settings["tcga_per_quartile"] + settings["camelyon"]
        expected_sweep = 4 * settings["sweep_tcga_per_quartile"] + settings["sweep_camelyon"]
        if len(members) != expected or subset.sum() != expected_sweep:
            raise ValueError("Incomplete campaign timing set; use --synthetic only for synthetic fixtures")
    full = prepare(read(args.runs), cfg)
    sweep = prepare(read(args.sweep), cfg)
    # Also check consistency between the full-set and sweep files.
    compatible_inputs(full, sweep, cfg)
    if not args.synthetic:
        if set(full.cache_state) != {"warm", "cold"}:
            raise ValueError("Table 9 requires both warm and cold campaign runs")
        d = cfg["analysis"]["distillation"]
        for encoder in [d["teacher"], d["student"]]:
            g = sweep[sweep.encoder.eq(encoder) & sweep.arm.isin(["A0", "A1"]) & sweep.cache_state.eq("warm")]
            if set(g.budget.dropna()) != set(cfg["budgets"]["fractions"]) | {1.0}:
                raise ValueError(f"Incomplete fraction sweep for {encoder}")
    summary = summarize_full(full, members.key, cfg)
    sweep, fits, residuals = summarize_sweep(sweep, members.loc[subset, "key"], cfg)
    times, columns = encoder_times(sweep, cfg)
    distil = read(args.distil)
    figures = {"fig_cost": draw_cost(summary, fits, residuals, cfg),
               "sfig_distil": draw_distil(times, distil, cfg)}
    budget = seeds.budget(fraction=cfg["analysis"]["distillation"]["table_fraction"])
    tex = {"tab_timing.tex": table_nine(summary, fits),
           "tab_distil.tex": "\n".join(table_rows(distil, budget, columns)) + "\n"}
    out.mkdir(parents=True)
    extra = {"steps": ["timing_displays", "distillation_timing"], "synthetic": args.synthetic,
             "n_slides": len(members), "n_sweep": int(subset.sum()),
             "table10_budget": budget, "table10_cohort": "tcga_brca"}
    for name, table in {"stage_summary.tsv": summary, "timing_fit.tsv": fits, "timing_residuals.tsv": residuals,
                        "encoder_times.tsv": times, "tab_distil_timing.tsv": columns}.items():
        table = table.assign(synthetic=args.synthetic)
        table.to_csv(out / name, sep="\t", index=False)
        write_provenance(out / name, inputs=inputs, config_path=cfg.path, extra=extra)
    for name, text in tex.items():
        prefix = "% SYNTHETIC TEST DATA — NOT STUDY RESULTS\n" if args.synthetic else "% Timing display output\n"
        (out / name).write_text(prefix + text)
        write_provenance(out / name, inputs=inputs, config_path=cfg.path, extra=extra)
    for name, fig in figures.items():
        if args.synthetic:
            fig.suptitle("SYNTHETIC TEST DATA — NOT STUDY RESULTS", color="red")
        for ext in ["pdf", "png"]:
            path = out / f"{name}.{ext}"
            fig.savefig(path, dpi=180)
            write_provenance(path, inputs=inputs, config_path=cfg.path, extra=extra)
        plt.close(fig)
    for r in fits[~fits.holds].itertuples():
        print(f"WARNING: {r.pipeline} fails the linear timing fit; max residual {r.max_abs_residual:.1%}")
    print(f"Wrote {out}.")


if __name__ == "__main__":
    main()
