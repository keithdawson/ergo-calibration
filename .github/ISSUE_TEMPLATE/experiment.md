---
name: Experiment report
about: Compare routing or quantization measurements with a baseline
title: "[Experiment] "
---

## Question and outcome

What did you vary, and what changed? Include null results or regressions.

## Reproduction

- Model revision, tokenizer and code commit
- Hardware, runtime and command
- Domain mix, row lengths and held-out split
- Expert selection rule, widths and actual packed bytes

## Measurements

| Metric and units | Baseline | Candidate | Sample size |
|---|---:|---:|---:|
| | | | |

Separate routing exposure, model quality and runtime. Include the scoring mask, KL direction and any uncertainty if applicable.

## Limitations

What remains untested? Please omit private prompts, machine identifiers, credentials and per-token traces.
