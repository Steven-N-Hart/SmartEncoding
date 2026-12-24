"""The H1b mixed logistic model (`h1b_glmer.R`, lme4). This module runs the R script with the packages of
`$D/envs/aim1_r/lib` (`scripts/install_r_packages.R`, `configs/r_lock.tsv`), and writes the provenance of
the result with the R and package versions. Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.analysis.r_stats h1b --input $W/analysis/v1/h1b_input/detection.tsv --out $W/analysis/v1/h1b

`h1b` reads the detection table (the columns of `h1b_glmer.R`).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output

HERE = Path(__file__).resolve().parent


def r_env(cfg) -> dict:
    env = dict(os.environ)
    env["R_LIBS"] = str(Path(cfg.data_root) / "envs" / "aim1_r" / "lib")
    env["R_LIBS_USER"] = ""
    return env


def run_r(cfg, script: str, *args: str) -> str:
    """Run one of the R scripts; stops with the R error message if it fails."""
    done = subprocess.run(["Rscript", str(HERE / script), *args], env=r_env(cfg), capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{script} failed:\n{done.stderr.strip()}")
    return done.stdout


def r_versions(cfg) -> dict:
    code = 'cat(R.version.string, "\\n"); cat("lme4", as.character(packageVersion("lme4")), "\\n")'
    done = subprocess.run(["Rscript", "-e", code], env=r_env(cfg), capture_output=True, text=True, check=True)
    lines = done.stdout.strip().splitlines()
    return {"R": lines[0], **dict(line.split() for line in lines[1:])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    h = sub.add_parser("h1b")
    h.add_argument("--input", required=True)
    h.add_argument("--out", required=True, help="a new directory")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    alpha = (1 - float(cfg["analysis"]["ci_level"])) / 2
    out.mkdir(parents=True)
    scores, result = Path(args.input), out / "h1b.tsv"
    run_r(cfg, "h1b_glmer.R", "--input", str(scores), "--out", str(result), "--alpha", str(alpha))
    write_provenance(result, inputs=[scores], config_path=cfg.path,
                     extra={"alpha": alpha, "r": r_versions(cfg)})
    print(pd.read_csv(result, sep="\t").round(4).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
