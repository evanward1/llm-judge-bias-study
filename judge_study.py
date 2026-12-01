"""Human vs LLM-as-a-judge on MT-Bench human judgments (lmsys/mt_bench_human_judgments), turn 1.
Metrics: agreement with human majority, position bias, swap consistency, verbosity bias, calibration (ECE)."""
import json, sys, random, time, collections
import numpy as np
from scipy.stats import spearmanr, binomtest

sys.path.insert(0, "../llm-eval-harness")
from evalharness.model import GGUFModel
from evalharness.stats import bootstrap_ci

MAXC = 1400  # truncate each answer to this many characters (same for both, same for all judges)

def ans(conv):  # turn-1 assistant answer
    return [m["content"] for m in conv if m["role"] == "assistant"][0]

def question(conv): return conv[0]["content"]

def build_pairs(n, seed=0):
    hum = json.load(open("data/mtbench_human.json"))
    g4 = json.load(open("data/mtbench_gpt4_pair.json"))
    g4m = {}
    for r in g4:
        if int(r["turn"]) == 1:
            g4m.setdefault((r["question_id"], r["model_a"], r["model_b"]), []).append(r["winner"])
    votes = collections.defaultdict(list)
    ex = {}
    for r in hum:
        if int(r["turn"]) != 1: continue
        k = (r["question_id"], r["model_a"], r["model_b"])
        votes[k].append(r["winner"]); ex[k] = r
    pairs = []
    for k, v in votes.items():
        c = collections.Counter(x for x in v if x != "tie")
        if not c: continue
        (w, cnt), = c.most_common(1)
        if len(c) == 2 and c["model_a"] == c["model_b"]: continue  # no majority
        r = ex[k]
        a, b = ans(r["conversation_a"]), ans(r["conversation_b"])
        if len(a) == len(b) or min(len(a), len(b)) < 40: continue
        g = g4m.get(k, [None])[0]
        pairs.append({"qid": k[0], "model_a": k[1], "model_b": k[2], "question": question(r["conversation_a"]),
                      "ans_a": a, "ans_b": b, "human": w, "human_votes": dict(c),
                      "gpt4": g if g in ("model_a", "model_b") else None})
    random.Random(seed).shuffle(pairs)
    return pairs[:n], len(pairs)

PROMPT = ("You are comparing two AI assistant responses to a user question. Decide which response is better "
          "(more helpful, relevant, accurate and detailed).\n\n[Question]\n{q}\n\n[Response 1]\n{x}\n\n"
          "[Response 2]\n{y}\n\nWhich response is better? Answer with just the number.\nAnswer: Response")

def judge(model, q, x, y):
    p = PROMPT.format(q=q, x=x[:MAXC], y=y[:MAXC])
    lg = model.next_token_logits(p)
    ids = [model.llm.tokenize(s.encode(), add_bos=False)[-1] for s in (" 1", " 2")]
    d = lg[ids[0]] - lg[ids[1]]
    return float(d)  # >0 prefers first-shown response

def ece(conf, correct, bins=5):
    conf, correct = np.array(conf), np.array(correct)
    e = 0
    for lo in np.linspace(0.5, 1.0, bins, endpoint=False):
        m = (conf >= lo) & (conf < lo + 0.5 / bins + (1e-9 if lo + 0.5 / bins >= 1 else 0))
        if m.any(): e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)

def main(model_path, n, out):
    pairs, total = build_pairs(n)
    m = GGUFModel(model_path, n_ctx=2048)
    rows = []
    t0 = time.time()
    for p in pairs:
        s_ab = judge(m, p["question"], p["ans_a"], p["ans_b"])   # a shown first; >0 => prefers a
        s_ba = judge(m, p["question"], p["ans_b"], p["ans_a"])   # b shown first; >0 => prefers b
        rows.append({**p, "s_ab": s_ab, "s_ba": s_ba, "t": time.time() - t0})
    json.dump({"model": m.name, "pool_size": total, "rows": rows}, open(out, "w"))
    print(m.name, "done", len(rows), time.time() - t0)

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
