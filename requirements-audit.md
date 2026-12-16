# Assessment cross-check

This checklist separates reproducible artifacts from applicant actions. The source is the supplied AI Research Intern assessment. Test IDs are zero-based.

| Requirement | Evidence and verification |
|---|---|
| Free GPU, permitted model under 2B | [Main configuration](main.train.json) records the Colab Tesla T4 and FP16. [Experiment](experiment.py) checks 494,032,768 parameters at load. The Qwen card specifies Apache 2.0. |
| Hindi data and card check | [Preparation](prepare.py) pins the source archive and its digest. [Report](README.md) reconciles the split sizes, fields and numeric example with the raw tags. |
| Unadapted baseline | [Base responses](base.raw.jsonl) and [inference log](base.infer.json) cover all 867 rows with the same prompt, decoding budget and scorer. |
| Inspect noise and explain choices | [Examples](examples.json) preserve words via the joined sentence, label strings and source IDs. [Paired audit](paired.json) quantifies disagreement on already excluded rows. |
| Full split overlap, within-split duplicates, exclusions | [Audit](audit.json) gives all three pairwise intersections, triple intersection, first exclusion counts, reservoir sampling and retained counts. Training excludes the complete validation and test splits. |
| BIO conversion and training targets | [Unit tests](test_pipeline.py) cover BIO edge cases. [Published dataset](https://huggingface.co/datasets/strell67/naamapadam-hi-json-4096) has the processed rows and card. No test or validation rows are published as part of the training sample. |
| LoRA configuration and checkpoint choice | [Main](main.train.json) and [smaller run](small.train.json) log epoch training and validation losses, chosen epochs, memory, precision, seed and elapsed time. Selection uses validation loss only. [Published adapter and model card](https://huggingface.co/strell67/qwen-hindi-ner-json). |
| Scoring and invalid outputs | [Scorer](score.py) uses typed NFC multisets, preserving repeated mentions. [Table](results.md) includes PER, ORG, LOC and micro precision, recall, F1, confidence intervals and invalid-output rates. Invalid responses are counted as empty. The original generator can produce non-source text. [Source-copy analysis](guard.py) evaluates this separately. |
| Ablation and variance | Fixed two epochs and identical hyperparameters with 1,024 vs 4,096 nested samples. Paired sentence bootstrap with 2,000 draws and a fixed RNG. No claim about across-seed variance. |
| Failure analysis | [30 row-level judgments](review.md), [corresponding input, output and differences](review.jsonl), category counts and potential fixes. This review was assisted by Codex. The [published adapter replay](replay.raw.jsonl) matches all 867 original raw outputs. The applicant should personally check these judgments and be able to defend them. |
| Costs | [Token counts](budget.json), [main inference](main.infer.json), [smaller inference](small.infer.json) and [total primary runtime](runtime.json). |
| Deliverable format | [predictions.jsonl](predictions.jsonl) has 867 ordered JSON objects. [Verification](verify.py) checks equality to parsed main outputs in source order and reports SHA-256. |
| Report and reproduction | [README](README.md) includes results, failures, next experiments, dependencies, resource attribution, résumé and steps for the published adapter. |
| Optional research | Completed [MuRIL encoder comparison](encoder.json) with speed, cost and accuracy, a [paired reference audit](findings.md), and an [offline explorer](explorer.html). The overlap study uses pre-existing human labels and makes no claim of performing the optional personal hand-labeling exercise. |

## Outside repository verification

The five-day deadline depends on when the assessment was received. A file timestamp cannot establish this. The final email or form and the applicant's interview explanation are separate from repository completion. The applicant should disclose agent assistance and review the code, numbers and mistakes directly.
