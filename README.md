# Ergo calibration lab

## 5.5M-token study · routing results

Selecting the lowest-ranked quarter of experts per layer captured **10.22% of keep-domain routing weight** and **14.36% of tool-call weight** on retrospectively held-out rows. Increasing the selection from 64 to 96 experts raised tool-call exposure to 24.94%. These figures describe the original model's routing. We have not measured the quality of a 2-bit conversion.

![Routing exposure for the 90-domain study](results/v2/exposure.png)

| Experts selected per layer | Keep domains | Tool spans | Contrast domains | Agentic tool-use domain |
|---:|---:|---:|---:|---:|
| 32 | 3.61% | 5.52% | 11.76% | 5.93% |
| 64 | 10.22% | 14.36% | 24.26% | 15.26% |
| 96 | 18.94% | 24.94% | 37.28% | 26.81% |
| 128 | 29.14% | 37.29% | 50.21% | 39.83% |

The tool-span column pools 8,473 marked tokens. The agentic tool-use domain includes entire sessions and had the highest exposure among the 38 keep and protected domains at all four sizes. The separate **877,611-token evaluation set remains untouched**. Both studies use the same ranking rule, but their domain mixes and sequence lengths differ.

[Methods](METHODS.md) · [Recipes](RECIPES.md) · [Aggregate arrays](results/v2/routes.npz) · [Domain CSV](results/v2/domains.csv) · [Summary](results/v2/summary.csv) · [Fit baseline](results/v2/baseline.json)

## Pilot · 930,570 tokens

**How much of an engineering workload reaches the least-used experts in Ergo?** On a 930,570-token pilot, selecting 64 of 256 experts per routed layer by their lowest peak domain share captured **8.58% of held-out keep-domain routing weight**. Uniform random selection would capture 25% in expectation.

This measures routing exposure. It cannot tell us how much quality a 2-bit conversion would lose. All measurements here use the unchanged [HawkBearPig Ergo EXL3 3.25 pack](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.25bpw/tree/7bdc9cac).

![Routing exposure on held-out rows across four candidate tail sizes](results/v1/exposure.png)

## Reproduce either table on a CPU

Python 3.11 and NumPy are enough. The repository includes about 13.5 MB of aggregate routing weights. You can try your own tail sizes without the model, a GPU or access to the original conversations.

```sh
python -m pip install numpy
python analyze.py --input results/v2/routes.npz
python analyze.py
python analyze.py --sizes 16 48 64 80 96 --csv scratch/my-study
python -m unittest -v
```

| Experts selected per layer | Keep domains | Tool calls | Contrast domains | Largest keep-domain exposure |
|---:|---:|---:|---:|---:|
| 32 | 2.89% | 3.33% | 8.61% | Ghidra 3.63% |
| 64 | 8.58% | 9.46% | 18.35% | Ghidra 10.70% |
| 96 | 16.49% | 17.85% | 29.53% | Ghidra 20.02% |
| 128 | 26.31% | 27.48% | 42.04% | Ghidra 30.66% |

**Why test 64 before 96?** The extra 32 experts per layer would save another estimated 18.875 GiB of packed expert bits. In this sample, exposure for Ghidra almost doubles. That makes it a useful place to measure actual output errors before going further.

[Per-domain CSV](results/v1/domains.csv) · [Summary CSV](results/v1/summary.csv) · [Baseline losses](results/v1/baseline.json) · [Methods and limitations](METHODS.md) · [Build and routing recipes](RECIPES.md)

## Two experiments

| | Pilot · completed | Long-context run · completed |
|---|---:|---:|
| Routing tokens | 930,570 | 5,500,000 |
| Rows | 1,158 | 2,966 |
| Domain labels | 25 | 90 |
| Longest row | 2,044 | 8,178 |
| Evaluation design | Within-domain row split for routing | Within-fit row split plus an unused evaluation set |

The [second run](results/v2/fit.json) includes 34 individual contrast subjects, 18 contrast languages and eight protected languages including Japanese. It adds long SWE-smith trajectories, Nemotron tool sessions and mathematical reasoning. The [evaluation manifest](results/v2/eval.json) stays separate. The source mix and lengths both changed, so a comparison between runs cannot isolate context length.

## What to try next

1. Compare fixed counts with global allocation at the same total packed bytes. Price each matrix using its actual starting bit width.
2. Compare route-only ranking with measured post-normalization output error weighted by gate contribution.
3. Test unchanged and mixed models on matched prompts. Report assistant and tool-call KL separately, plus tool validity, task success, memory and speed.
4. Separate short and long positions on identical sessions and publish any regressions.

The [tiered EXL3 quantization study](https://github.com/keithdawson/ergo-tiered-exl3-study) follows through on items 1–4 above with a 192-expert BF16 quantization pilot (`2/3` vs `3/2` depth reversal & per-bit marginal gains), full-model spliced KL checks (including a 224-expert same-width union L10 + L40 A/B), equal-byte bit-swap curves, candidate `(63×256)` schedules, and EP4/CPU placement simulations.

The [inference](https://github.com/keithdawson/hyperflare-inference/tree/ergo-tiered-exl3) and [recipe](https://github.com/keithdawson/hyperflare-recipes/tree/ergo-tiered-exl3) branches track runtime integration separately. Their existence does not establish mixed-width kernel support.

[Share a comparison](https://github.com/keithdawson/ergo-calibration/issues/new?template=experiment.md) with your model revision, corpus mix, scoring method and measured trade-offs. Please share aggregates only. Keep model files, raw chats, credentials and per-token traces local.
