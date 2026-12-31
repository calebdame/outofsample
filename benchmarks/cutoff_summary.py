import sys
import numpy as np, pandas as pd

pd.set_option(
    "display.width", 260, "display.max_columns", 40, "display.float_format", "{:.4f}".format
)
d = pd.read_json(sys.argv[1], lines=True)
print(
    len(d),
    "rows; runs per dataset/model/n:",
    d[d.target == "f1"].groupby(["split", "dataset", "n_train"]).size().to_dict(),
)
if "infeasible" in d:
    print("infeasible:", d["infeasible"].notna().sum())
    d = d[d["infeasible"].isna()]
rules = ["first", "middle", "last", "grid100", "bootstrap_median"]
free = ["f1", "balanced_accuracy", "cost_fn10"]
for r in rules + ["sklearn"]:
    d[f"regret/{r}"] = d["oracle"] - d[f"test/{r}"]
for split in ["dev", "report"]:
    s = d[d.split == split]
    print(f"\n======== {split} ========")
    u = s[s.target.isin(free)]
    print(
        "regret, unconstrained\n",
        u.groupby(["target", "n_train"])[[f"regret/{r}" for r in rules + ["sklearn"]]].mean(),
    )
    print(
        "regret by dataset (f1 + bal acc)\n",
        u[u.target != "cost_fn10"]
        .groupby(["dataset"])[[f"regret/{r}" for r in rules + ["sklearn"]]]
        .mean(),
    )
    w = u.assign(
        better=u["test/bootstrap_median"] > u["test/middle"],
        worse=u["test/bootstrap_median"] < u["test/middle"],
    )
    print(
        "bootstrap_median vs middle: better/worse share",
        w.better.mean().round(3),
        w.worse.mean().round(3),
    )
    c = s[~s.target.isin(free)].copy()
    for r in rules:
        c[f"ok/{r}"] = c[f"test_side/{r}"] >= 0.8
    print(
        "constraint holds on test\n",
        c.groupby(["target", "n_train"])[[f"ok/{r}" for r in rules]].mean(),
    )
    print(
        "constraint metric on test (mean), honest estimate of it\n",
        c.groupby(["target", "n_train"])[
            ["test_side/middle", "honest_side/model_folds", "honest_side/random_parts"]
        ].mean(),
    )
    for k in ["naive", "honest/model_folds", "honest/random_parts"]:
        s["bias/" + k.split("/")[-1]] = s[k] - s["test/middle"]
    s["bias/sklearn"] = s["sklearn_best_score"] - s["test/sklearn"]
    print(
        "bias of the reported value\n",
        s.groupby(["target", "n_train"])[
            ["bias/naive", "bias/model_folds", "bias/random_parts", "bias/sklearn"]
        ].mean(),
    )
    print(
        "abs error of the reported value\n",
        s.assign(**{k: s["bias/" + k].abs() for k in ["naive", "model_folds", "random_parts"]})
        .groupby(["n_train"])[["naive", "model_folds", "random_parts"]]
        .mean(),
    )
    for k in ["fixed", "oob", "redo"]:
        s["cover/" + k] = (s[f"ci_lo/{k}"] <= s["test/middle"]) & (
            s["test/middle"] <= s[f"ci_hi/{k}"]
        )
        s["width/" + k] = s[f"ci_hi/{k}"] - s[f"ci_lo/{k}"]
    print(
        "coverage of the test value, 95% intervals\n",
        s.groupby(["target", "n_train"])[
            ["cover/fixed", "cover/oob", "cover/redo", "width/fixed", "width/oob", "width/redo"]
        ].mean(),
    )
    print("overall coverage\n", s[["cover/fixed", "cover/oob", "cover/redo"]].mean())
    s["cut_cover"] = (s["cut_lo"] <= s["oracle_cut"]) & (s["oracle_cut"] <= s["cut_hi"])
    print(
        "cutoff interval covers the best cutoff of the test set\n",
        s.groupby(["target", "n_train"])["cut_cover"].mean().unstack(),
    )

# ----------------------------------------------------------------------
# The search as shipped (part 4 of the study): the numbers of docs/best-cutoff.md
# ----------------------------------------------------------------------
if "test/shipped" in d:
    print("\n======== shipped search ========")
    d["regret/shipped"] = d["oracle"] - d["test/shipped"]
    d["bias_honest"] = d["shipped_best_score"] - d["test/shipped"]
    d["bias_optimistic"] = d["shipped_optimistic_score"] - d["test/shipped"]
    d["bias_exact_folds"] = d["honest/model_folds"] - d["test/shipped"]
    d["covered"] = (d["shipped_lo"] <= d["test/shipped"]) & (d["test/shipped"] <= d["shipped_hi"])
    d["width"] = d["shipped_hi"] - d["shipped_lo"]
    d["cut_covered"] = (d["shipped_cut_lo"] <= d["oracle_cut"]) & (d["oracle_cut"] <= d["shipped_cut_hi"])
    d["constraint_ok"] = d["test_side/shipped"] >= 0.8
    for split in ["dev", "report"]:
        s = d[d.split == split]
        u = s[s.target.isin(free)]
        print(f"\n--- {split} ---")
        print("regret: shipped, best cutoff of the scores, scikit-learn\n", u.groupby(["target", "n_train"])[["regret/shipped", "regret/middle", "regret/sklearn"]].mean())
        print("reported value minus value on new data\n", s.groupby(["target", "n_train"])[["bias_optimistic", "bias_honest", "bias_exact_folds"]].mean())
        print("abs error\n", s.assign(o=s.bias_optimistic.abs(), h=s.bias_honest.abs(), e=s.bias_exact_folds.abs()).groupby("n_train")[["o", "h", "e"]].mean())
        print("interval: coverage and width\n", s.groupby(["target", "n_train"])[["covered", "width", "cut_covered"]].mean())
        print("overall coverage", s.covered.mean().round(3), "cutoff interval", s.cut_covered.mean().round(3))
        c = s[~s.target.isin(free)]
        print("constraint on new data: share of runs where it holds, mean value, reported value\n", c.groupby(["target", "n_train"])[["constraint_ok", "test_side/shipped", "shipped_constraint_score"]].mean())
