import json, glob, sys
import numpy as np
from scipy.stats import spearmanr, binomtest
sys.path.insert(0, ".")
from judge_study import ece
sys.path.insert(0, "../llm-eval-harness")
from evalharness.stats import bootstrap_ci

summary = {}
for f in sorted(g for g in glob.glob("results/*.json") if not g.endswith("summary.json")):
    d = json.load(open(f)); R = d["rows"]
    hum = np.array([1 if r["human"] == "model_a" else 0 for r in R])        # 1: human prefers a
    s = np.array([(r["s_ab"] - r["s_ba"]) / 2 for r in R])                   # order-averaged: >0 prefers a
    pred = (s > 0).astype(int)
    acc_avg = (pred == hum)
    pref_first_ab = np.array([r["s_ab"] > 0 for r in R]); pref_first_ba = np.array([r["s_ba"] > 0 for r in R])
    # position bias: how often the judge picks whichever answer is shown first
    first_rate = float(np.mean(np.concatenate([pref_first_ab, pref_first_ba])))
    # swap consistency: same underlying answer picked in both orders
    pa_ab = pref_first_ab; pa_ba = ~pref_first_ba   # prefers a in order ab / in order ba
    consistent = pa_ab == pa_ba
    acc_ab = (pa_ab.astype(int) == hum); acc_ba = (pa_ba.astype(int) == hum)
    # verbosity: does the judge pick the longer answer?
    longer_a = np.array([len(r["ans_a"]) > len(r["ans_b"]) for r in R])
    picks_longer = (pred == 1) == longer_a
    human_picks_longer = (hum == 1) == longer_a
    lr = np.array([np.log(len(r["ans_a"]) / len(r["ans_b"])) for r in R])
    rho, rp = spearmanr(lr, s)
    # kappa vs human
    po = acc_avg.mean(); pa = pred.mean(); ph = hum.mean(); pe = pa * ph + (1 - pa) * (1 - ph)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    conf = 1 / (1 + np.exp(-np.abs(s)))  # order-averaged logit margin -> confidence in [0.5,1)
    g4 = [(r["gpt4"] == r["human"]) for r in R if r["gpt4"]]
    summary[d["model"]] = {
        "n_pairs": len(R),
        "agreement_with_human_order_averaged": bootstrap_ci(acc_avg),
        "agreement_order_ab": bootstrap_ci(acc_ab), "agreement_order_ba": bootstrap_ci(acc_ba),
        "cohen_kappa_vs_human": float(kappa),
        "binom_p_vs_chance": float(binomtest(int(acc_avg.sum()), len(R), 0.5).pvalue),
        "position_bias_prefers_first_shown": first_rate,
        "swap_consistency": bootstrap_ci(consistent),
        "judge_picks_longer_rate": float(picks_longer.mean()),
        "human_picks_longer_rate": float(human_picks_longer.mean()),
        "spearman_len_ratio_vs_judge_margin": [float(rho), float(rp)],
        "ece_5bin": ece(conf, acc_avg),
        "acc_when_confident_top_half": float(acc_avg[conf >= np.median(conf)].mean()),
        "acc_when_unconfident_bottom_half": float(acc_avg[conf < np.median(conf)].mean()),
        "baseline_always_longer": float(human_picks_longer.mean()),
        "gpt4_vs_human_on_available_pairs": [float(np.mean(g4)), len(g4)],
        "seconds": R[-1]["t"],
    }
json.dump(summary, open("results/summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
