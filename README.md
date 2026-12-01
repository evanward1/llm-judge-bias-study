# Human vs. LLM-as-a-Judge: agreement and bias on MT-Bench pairs

**Question.** How well do small open-weight LLM judges agree with human preferences on pairwise answer comparisons, and do they show position bias or verbosity bias?

**Hypotheses.** (H1) Sub-2B judges agree with humans only modestly. (H2) They show position bias (a systematic preference for one slot). (H3) Their preference tracks answer length.

## Method
* Data: `lmsys/mt_bench_human_judgments`, turn 1 only. Per (question, model A, model B) pair, take the majority of non-tie human votes, drop pairs with no majority, equal-length answers, or answers under 40 characters. 847 pairs remain; I sampled 120 with a fixed seed (`judge_study.py`, `seed=0`).
* Judges: Qwen2.5-0.5B-Instruct, Llama-3.2-1B-Instruct, Qwen2.5-1.5B-Instruct (Q4_K_M GGUF, CPU, llama.cpp). Each answer truncated to 1400 characters. The judge sees question + two responses and the logit difference between " 1" and " 2" after "Answer: Response" is the score. No sampling.
* Every pair is judged in both orders. Order-averaged score = (s_AB - s_BA)/2; its sign is the verdict.
* Metrics: agreement with human majority (bootstrap 95% CI), Cohen's kappa, swap consistency (same answer chosen in both orders), share of verdicts that pick the first-shown answer, rate of picking the longer answer, Spearman correlation of log length ratio with the judge margin, and a rough calibration check (accuracy in the top vs bottom half of judge margin; ECE treats sigmoid(|margin|) as a confidence, which is not a trained probability).
* Reference points on the same pool: always-pick-the-longer-answer agrees with humans on 69.2% of the 120 pairs. GPT-4 pairwise judgments shipped with the dataset agree with the human majority on 81.5% of the 54 sampled pairs where GPT-4 gave a non-tie verdict.

## Results (n = 120 pairs, 240 judgments per model)

| Judge | Agreement with human | Kappa | Swap consistency | Picks first-shown answer | Picks longer answer | Spearman(len ratio, margin) |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 50.0% [41.7, 59.2] | 0.00 | 5.0% [1.7, 9.2] | 3.3% | 40.8% | -0.17 (p=0.07) |
| Llama-3.2-1B | 59.2% [50.8, 67.5] | 0.18 | 26.7% [19.2, 34.2] | 15.8% | 68.3% | 0.55 (p<1e-9) |
| Qwen2.5-1.5B | 65.0% [56.7, 73.3] | 0.30 | 61.7% [53.3, 70.0] | 55.0% | 67.5% | 0.55 (p<1e-9) |
| Always pick longer (baseline) | 69.2% | | | | 100% | |
| GPT-4 (dataset, 54 pairs) | 81.5% | | | | | |

Accuracy in the top half vs bottom half of judge margin: 0.5B 48% / 52%, 1B 70% / 48%, 1.5B 75% / 55%.

## Findings
1. **H1 holds.** Only the 1.5B judge is clearly above chance (65%, binomial p=0.001). The 0.5B judge is at chance. Even the best small judge is below the 81.5% that GPT-4 reaches on the overlapping pairs.
2. **H2 holds, strongly for the smaller models.** The 0.5B judge picks the first-shown answer in only 3% of judgments (it almost always picks the second slot) and agrees with itself across the two orders in 5% of pairs, so its output is mostly slot preference. The 1B judge shows the same pattern more mildly. The 1.5B judge is mostly consistent across swaps.
3. **H3 holds for the two better judges.** Their margins correlate with the log length ratio at about 0.55, and they pick the longer answer 68% of the time. In this pool humans also pick the longer answer 69% of the time, so a trivial length rule matches or beats every small judge. Agreement with humans for these judges cannot be separated from a length heuristic.
4. Larger judge margin goes with higher accuracy for the 1B and 1.5B judges (70-75% in the top half), so margin carries some usable confidence signal. The ECE values (0.06 to 0.13) are not reliable, because the confidence mapping is ad hoc.

## Limitations
* 120 pairs; CIs are about +-8 points. Only turn-1 questions. Human labels are majority votes of a few experts and can themselves correlate with length.
* Truncating answers to 1400 characters can hide the end of long answers.
* Tiny quantized judges with one fixed prompt; no prompt variants, no chain-of-thought, no fine-tuning. A length-controlled analysis (regress out length) is the natural next step and was not done.
* GPT-4 comparison uses the dataset's own GPT-4 verdicts, on a 54-pair subset.

## Reproduce
```
pip install numpy scipy llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
# models: same three GGUF files as ../llm-eval-harness (needs that repo checked out next to this one, for evalharness/)
python fetch_data.py
./run_judges.sh   # runs the three judges (about 2 hours on 2 CPU cores)
python analyze.py # writes results/summary.json
```
Per-pair scores (question id, model pair, human label, judge margins in both orders, answer lengths; answer text omitted for size): `results/*.json`. These are produced by `judge_study.py` and then stripped of answer text; `analyze.py` needs the full files, so re-run to regenerate `summary.json`.
