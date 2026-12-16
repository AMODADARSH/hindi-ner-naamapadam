# What do the projected labels hide?

The primary models were already trained and scored when this analysis began. The shared rows stayed outside training, hyperparameter choice and checkpoint selection. The following numbers are retrospective diagnostics.

## A paired comparison on 357 sentences

Of 13,460 projected validation rows, 357 also have native-speaker labels in the Hindi test set. [paired.py](paired.py) uses the original split keys, then asserts exact sentence equality and one-to-one pairing. It rejects any intersection with the training, checkpoint-selection or fresh validation samples. The [pair index](pairs.jsonl) records both source IDs, the projected entities and the first applicable filter.

**156 of 357 sentences (43.7%) disagree** on the multiset of typed mentions. With human labels as reference, the projected labels score as follows.

| Entity | Precision | Recall | F1 |
|---|---:|---:|---:|
| Person | 0.7941 | 0.7778 | 0.7859 |
| Organization | 0.6520 | 0.7479 | 0.6967 |
| Location | 0.8364 | 0.8156 | 0.8259 |
| Micro | 0.7595 | 0.7824 | 0.7708 |

The weakest agreement is for organizations. In test row **89**, validation row **84** attaches ने to रेल मंत्रालय, labels उपक्रम alone and shortens रेल क्लाउड परियोजना to क्लाउड. Both references agree on रेलटेल कॉरपोरेशन ऑफ इंडिया लिमिटेड. Jump to 89 in the [offline explorer](explorer.html) to see every mention.

### Would the filters have found these disagreements?

Apply just the content rules to the projected copy after the experiment. Omit the overlap and duplicate checks here because overlap defines the study population.

| Counterfactual filter outcome | Disagree | Agree | Total | Disagreement rate |
|---|---:|---:|---:|---:|
| Flag | 26 | 6 | 32 | 81.25% |
| Keep | 130 | 195 | 325 | 40.00% |

The rules identify a group with roughly double the disagreement rate, but catch only **26 of 156** disagreements. Even a perfect decision on the flagged rows leaves 130 disagreements undetected. This is a reason to prioritize better supervision for organizations and review a random sample of retained examples. It does not demonstrate that filtering caused a model improvement. The ablation measured sample size.

### A different score for the same predictions

Hold the model, predicted text, row IDs and scorer fixed. Change only the reference. Positive values in the last column mean the model scores better against human labels. The 95% intervals resample matched sentences together 2,000 times with seed 123.

| Run | Projected F1 | Human F1 | Human minus projected, 95% interval |
|---|---:|---:|---:|
| Base | 0.0097 | 0.0075 | −0.0022 [−0.0077, +0.0005] |
| LoRA 1,024 | 0.3444 | 0.3714 | +0.0270 [+0.0040, +0.0511] |
| LoRA 4,096 | 0.4360 | 0.4686 | +0.0326 [+0.0074, +0.0564] |
| MuRIL | 0.7367 | 0.8274 | +0.0907 [+0.0585, +0.1227] |

The ranking holds on these 357 rows. The projected references understate the main model's F1 by 3.26 points here. This is a selected overlap subset. Neither the estimated gap nor the disagreement rate should be extrapolated to all training rows. Human annotations can also contain ambiguous boundaries. The paired results are in [paired.json](paired.json).

## Can an output check improve source fidelity?

The primary test score uses unmodified model generations with the documented empty fallback. The follow-up below uses no gold labels in the transformation. The rule was designed after inspecting errors, so the gain is exploratory.

[guard.py](guard.py) scans mentions in the order returned. A mention must be an exact substring bounded by whitespace or a sentence edge. Its surface cannot occur more often than in the input, across all types. The first claims on a surface take precedence. An early incorrect type can therefore suppress a later correct type. Unlike the NFC scorer, this check compares the original characters.

| Run | Strict F1 | With copy check | False positives removed | True positives lost |
|---|---:|---:|---:|---:|
| Base | 0.0059 | 0.0060 | 24 | 0 |
| LoRA 1,024 | 0.3339 | 0.3397 | 62 | 0 |
| LoRA 4,096 | 0.4484 | 0.4537 | 50 | 0 |

In the main run 39 predicted mentions were absent as literal substrings. The check also catches partial words and excess copies. Its paired F1 gain was +0.0053 [0.0038, 0.0069]. Recall stayed at 0.4992. Most false positives survive, since a model can copy a common noun correctly and still misclassify it as a name. Compare [guarded.jsonl](guarded.jsonl) with the unchanged [submission](predictions.jsonl). Full counts are in [guard.json](guard.json).

### Does the copy check transfer?

On the first 256 unique, BIO-valid validation sentences outside the selection set and test, the check removed ten false positives without losing any true positives. Micro F1 rose from 0.4279 to 0.4313, with a paired change of +0.0034 [0.0013, 0.0065]. These projected labels are noisy. The result supports a modest improvement on this additional sample and does not justify changing the original test submission. [Raw validation outputs](fresh_model.raw.jsonl) · [Calculation](guard.json)

## Reproduce

In the repository root, with dependencies installed, run the following. The first command needs the official archive or network access. The rest can run offline.

~~~bash
python paired.py
python guard.py
python explorer.py
python verify.py
~~~

To reuse a local archive, pass its path to paired.py. The explorer embeds the data and runs without external JavaScript or fonts. Open the file locally and select “Annotations disagree” to inspect mismatches. An empty reference contributes no missed mentions. On a slice without positive matches, the displayed F1 is zero.
