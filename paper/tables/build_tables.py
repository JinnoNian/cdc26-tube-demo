"""Typeset the three prespecified contrasts and all primary factorial strata from the frozen exports.

Usage, from the repository root:
    python3 paper/tables/build_tables.py --out NEW_DIRECTORY
    python3 paper/tables/build_tables.py --data NEW_DATA --out NEW_DIRECTORY

Without --data the tables are built from the archived CSV files in extension/round2/experiment/data.
NEW_DATA is the output directory of extension/round2/experiment/formal.py run.
"""
import argparse
import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--data", type=Path, default=HERE.parent / "extension/round2/experiment/data")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)


def read(name):
    with (args.data / name).open() as f:
        return list(csv.DictReader(f))


def number(s):
    """Five decimals; values below 1e-3 in magnitude use three significant digits in scientific notation."""
    v = float(s)
    if v == 0:
        return "0"
    if abs(v) < 1e-3:
        exponent = math.floor(math.log10(abs(v)))
        mantissa = v / 10**exponent
        if round(abs(mantissa), 2) >= 10:
            mantissa /= 10
            exponent += 1
        return rf"{mantissa:.2f}\times10^{{{exponent}}}"
    return f"{v:.5f}"


def count(s):
    return f"{int(s):,}"


contrasts = read("contrasts.csv")
pairs = [("S0T1", "S0T0"), ("S1T1", "S0T1"), ("S2T1", "S1T1")]
lines = [
    r"\begin{table}[t]\centering",
    r"\caption{Paired differences in mean absolute intervention for the three prespecified comparisons. "
    r"Each entry is the first configuration minus the second, averaged over jointly initialized episodes "
    r"from the same 100 attempts; negative values indicate smaller intervention for the first configuration. "
    r"Intervals are pointwise 95\% whole-episode bootstrap intervals from 20,000 resamples. "
    r"$n$ is the number of jointly initialized episodes.}\label{tab:primary}",
    r"\footnotesize\setlength{\tabcolsep}{3pt}",
    r"\begin{tabular}{@{}lrrcr@{}}\toprule",
    r"Comparison & $N$ & Mean difference & Pointwise 95\% CI & $n$\\\midrule",
]
for k, (a, b) in enumerate(pairs):
    for j, n in enumerate((2, 4, 6, 10)):
        x = next(t for t in contrasts if int(t["N"]) == n and (t["new"], t["old"]) == (a, b))
        label = rf"{a}$-${b}" if j == 0 else ""
        lines.append(
            rf"{label} & {n} & ${number(x['difference'])}$ & "
            rf"$[{number(x['lower95'])},\,{number(x['upper95'])}]$ & {x['n_paired']}\\"
        )
    if k < len(pairs) - 1:
        lines.append(r"\addlinespace")
lines.append(r"\bottomrule\end{tabular}\end{table}")
(args.out / "paired_table.tex").write_text("\n".join(lines) + "\n")

stat = read("static_summary.csv")
closed = read("closed_summary.csv")
lines = [
    r"\begin{table*}[t]\centering",
    r"\caption{Complete results for the six primary configurations. The static columns use 2,000 test states "
    r"and 1,001 grid first inputs per state. Feasible states admit at least one certified grid action; the mean "
    r"width is 20 times the certified fraction of the input grid, averaged over all states. The closed-loop columns "
    r"use 100 attempted episodes of 150 updates; initialization failures equal 100 minus the initialized count. "
    r"Stored-plan updates execute the stored plan after a failed fresh-planning attempt. No row has terminal-feedback "
    r"updates, certificate losses, or safety, domain or input violations.}\label{tab:full}",
    r"\footnotesize",
    r"\begin{tabular}{@{}rlrrrrrrr@{}}\toprule",
    r"&& \multicolumn{3}{c}{Static test} & \multicolumn{4}{c}{Closed loop}\\"
    r"\cmidrule(lr){3-5}\cmidrule(l){6-9}",
    r"&& Feasible & Certified & Mean & Initialized & Executed & Fresh-plan & Stored-plan\\",
    r"$N$ & Method & states & pairs & width & / 100 & updates & updates & updates\\\midrule",
]
for n in (2, 4, 6, 10):
    for a in [s + t for s in ("S0", "S1", "S2") for t in ("T0", "T1")]:
        x = next(t for t in stat if int(t["N"]) == n and t["method"] == a)
        c = next(t for t in closed if int(t["N"]) == n and t["method"] == a)
        lines.append(" & ".join([
            str(n), a, count(x["fresh"]), count(x["pairs"]), f'{float(x["width_mean"]):.4f}',
            c["initialized"], count(c["executed_steps"]), count(c["fresh"]), count(c["tail"]),
        ]) + r"\\")
    if n != 10:
        lines.append(r"\midrule")
lines.append(r"\bottomrule\end{tabular}\end{table*}")
(args.out / "full_table.tex").write_text("\n".join(lines) + "\n")
