# Hindi NER with noisy labels

[Paired label study](findings.md) · [Offline error explorer](explorer.html) · [Assessment checklist](requirements-audit.md) · [CPU verification](verify.py)

[Résumé](https://drive.google.com/file/d/1fU28f7zepEVCX9Wpbc3uFT5XKp-XvY6a/view?usp=sharing) · [Colab notebook](HindiNER.ipynb) · [Training sample](https://huggingface.co/datasets/strell67/naamapadam-hi-json-4096) · [Audit](audit.json)

**Fine-tuning Qwen raised strict micro F1 from 0.0059 to 0.4484.** The model recovered 963 of 1,929 reference mentions, but also added 1,403 false positives. Higher JSON compliance accounts for part of the change. A separate format check below shows the difference persists even when the scorer accepts Markdown fences.

**Would I deploy this generator for a fixed three-label task?** The optional MuRIL encoder reached **0.8112 micro F1** on the same 867 sentences. Its first-subtoken predictions can be converted directly to JSON, and inference took 1.08 seconds on a free T4. I would choose the encoder for this task. The [published Qwen replay](#follow-up-experiments-and-verification) reproduced every raw response exactly.

[Model adapter](https://huggingface.co/strell67/qwen-hindi-ner-json) · [Test predictions](predictions.jsonl) · [Review of 30 mistakes](review.md)

## How much does the reference change the score?

**The same predictions scored 0.4360 against projected labels and 0.4686 against human labels.** The difference was +0.0326 with a paired 95% interval of +0.0074 to +0.0564. This result uses only the 357 sentences with both annotations. They were excluded from all training and checkpoint selection. The full 867-row primary evaluation follows below.

The label sets disagree on 156 of the 357 sentences. The content filters would flag 32 sentences, 26 of which disagree. That leaves 130 disagreements among rows that would pass. Organization mentions had the weakest agreement. See the [paired analysis](findings.md) for the exact method and its selection bias.

**Inspect an example.** Download [explorer.html](explorer.html), open it locally and jump to row 89. The projected name includes the Hindi case marker in रेल मंत्रालय ने. The human reference ends at मंत्रालय. Switch to the disagreement group to compare both annotations and model outputs.

On the full 867-row test set, a separate source-copy check removes 50 false positives with no loss of true positives. The resulting F1 is 0.4537. This rule was developed after error inspection. [Guarded outputs](guarded.jsonl) are exploratory and the [official predictions](predictions.jsonl) remain unchanged.

## Test results

Base is zero-shot Qwen. Small and main are LoRA runs on 1,024 and 4,096 examples. Encoder is the optional MuRIL comparison on the same 4,096 examples. The submitted predictions belong to main. All use the same strict scorer.

| Run | Type | Precision | Recall | F1 | 95% CI for F1 |
|---|---|---:|---:|---:|---:|
| base | PER | 0.0667 | 0.0038 | 0.0072 | 0.0000–0.0198 |
| base | ORG | 0.0556 | 0.0038 | 0.0071 | 0.0000–0.0184 |
| base | LOC | 0.0625 | 0.0016 | 0.0032 | 0.0000–0.0106 |
| base | micro | 0.0619 | 0.0031 | 0.0059 | 0.0010–0.0123 |
| small | PER | 0.4328 | 0.2570 | 0.3225 | 0.2829–0.3634 |
| small | ORG | 0.2334 | 0.3352 | 0.2752 | 0.2394–0.3099 |
| small | LOC | 0.4637 | 0.3746 | 0.4144 | 0.3608–0.4675 |
| small | micro | 0.3543 | 0.3157 | 0.3339 | 0.3072–0.3592 |
| main | PER | 0.3869 | 0.5329 | 0.4483 | 0.4122–0.4843 |
| main | ORG | 0.3667 | 0.4533 | 0.4055 | 0.3635–0.4470 |
| main | LOC | 0.4833 | 0.4951 | 0.4891 | 0.4417–0.5352 |
| main | micro | 0.4070 | 0.4992 | 0.4484 | 0.4234–0.4739 |
| encoder | PER | 0.8410 | 0.9038 | 0.8713 | 0.8423–0.8971 |
| encoder | ORG | 0.6716 | 0.7790 | 0.7213 | 0.6828–0.7582 |
| encoder | LOC | 0.7890 | 0.8404 | 0.8139 | 0.7825–0.8436 |
| encoder | micro | 0.7760 | 0.8497 | 0.8112 | 0.7919–0.8289 |

base produced 838/867 invalid answers (96.66%).

small produced 14/867 invalid answers (1.61%).

Paired micro F1 change against base was +0.3280 (95% interval +0.3018 to +0.3537, clear gain).

main produced 17/867 invalid answers (1.96%).

Paired micro F1 change against base was +0.4425 (95% interval +0.4177 to +0.4686, clear gain).

Main minus small micro F1 was +0.1145 (paired 95% interval +0.0883 to +0.1412).

encoder produced 0/867 invalid answers (0.00%).

Paired micro F1 change against base was +0.8053 (95% interval +0.7852 to +0.8238, clear gain).

The paired interval supports an improvement over the baseline for this test set. This is one initialization and does not establish stability over training seeds.

The larger sample primarily helped recall, which rose from 0.3157 to 0.4992. Organization F1 rose from 0.2752 to 0.4055. Person precision fell from 0.4328 to 0.3869. The larger training run also produced three more invalid outputs, so the advantage over the smaller run cannot be attributed to better JSON compliance.

### How much did formatting matter?

The base model often wrapped its JSON in Markdown. As a secondary check, [diagnostics.py](diagnostics.py) strips exactly one complete outer code fence and reruns the same scorer. This rescues 545 baseline rows and raises baseline F1 to 0.1253. The main run stays at 0.4484. That leaves a substantial gap, though other structural failures still confound extraction quality. The table and submitted predictions use the original strict rules.

### What still fails

Among [30 sampled error rows](review.md), eight had only extra mentions, seven had incorrect span edges, five missed a salient name, four split or merged mentions, four changed both class and extent, and two assigned a wrong class to an exact surface. For example, the model treated ऑक्सीजन as an organization and combined two players into रबाडा धोनी. The first follow-up would pair verified no-entity examples with similarly worded positive examples to test whether precision improves without a large recall loss.

### Validation and cost

| Training rows | Epoch | Train loss | Validation loss | Selected |
|---:|---:|---:|---:|:---:|
| 4,096 | 1 | 0.16065 | 0.13688 |  |
| 4,096 | 2 | 0.11665 | 0.12632 | yes |
| 1,024 | 1 | 0.20026 | 0.17009 |  |
| 1,024 | 2 | 0.14638 | 0.15884 | yes |

The free Colab Tesla T4 reported 14.56 GiB. Training and validation took 451.6 seconds for the main run and 123.3 for the smaller run. Peak allocated GPU memory was 7.61 and 7.61 GiB respectively. Whole-test inference took 525.0 seconds for base, 416.2 for small and 433.2 for main. Total measured experiment wall time on GPU was 32.88 minutes including model loading, excluding notebook setup, data preparation and offline scoring. See [runtime](runtime.json), [main log](main.train.json) and [small log](small.train.json).

Colab warned of package conflicts with unused Gradio and Diffusers installations. The experiment used Transformers and PEFT in subprocesses. The first notebook did not stream their logs, so progress was checked through saved files. The downloadable notebook now quotes dependency constraints, streams output and reports the direct paired size comparison. These presentation changes leave the training and prediction code unchanged.

## What the source contains

I used the Hindi ZIP at [revision 9d4f21a](https://huggingface.co/datasets/ai4bharat/naamapadam/tree/9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc). The [dataset card](https://huggingface.co/datasets/ai4bharat/naamapadam) flags its size table as provisional. Its Hindi test count of 437 is 430 short of the archive. Train and validation counts agree. The ZIP uses words and string-valued ner tags. The loader exposes tokens and ner_tags. The card example assigns 3 to शिकांगों and 5 to रूसी व्यापार संघ, while the loader defines 3 as B-ORG and 5 as B-LOC. I read the explicit string tags directly. This also avoids the legacy dataset script dependency.

| Split | Source rows | Distinct sentences | Extra copies | Rows with broken BIO | Used |
|---|---:|---:|---:|---:|---:|
| Train | 985,787 | 961,745 | 24,042 | 3,825 | 4,096 |
| Validation | 13,460 | 13,455 | 5 | 56 | 256 |
| Test | 867 | 864 | 3 | 7 | 867 |

I compared SHA-256 keys of NFKC case-folded sentences after removing whitespace and Unicode format characters. This catches spacing changes, including around punctuation. It may conflate distinct tokenizations and misses paraphrases. Validation and test share 357 distinct keys. Train and validation share 602. All 17 keys shared by train and test occur in validation too.

Test takes precedence. Keep all rows in order, including repetitions. For seven malformed test sequences, start a new mention at each incompatible I. Different BIO conventions could change a re-score. Validation lost 357 test matches, five later copies and 56 malformed rows. Of 13,042 eligible rows, sample 256 to limit repeated validation cost. Training excludes the entire original validation split even when a validation row did not enter that sample.

### Where projected labels fail

Zero-based training IDs link these observations to [saved examples](examples.json).

* **49** labels only इस्लामिक in इस्लामिक स्टेट and attaches ने to अलकायदा. An I-ORG after B-LOC absorbs part of the following clause. Simply starting another span would retain an implausible organization.
* **110** includes the linking के in के गौटिंगेन विश्वविद्यालय. This motivates the edge rule. Row 2 shows its cost. के in सिवान के . could be an initial.
* **974** labels the final danda । as a location. Row 1397 gives 4 alone an organization label in जी 4. A letter check removes both.

These are targeted examples, so they cannot estimate prevalence. I dropped suspect rows to avoid training the model to treat a deleted mention as a negative.

| First training exclusion | Removed |
|---|---:|
| Test match | 21 |
| Remaining validation match | 722 |
| Later copy | 23,901 |
| Incompatible I | 3,721 |
| Outside 3–48 source words | 51,440 |
| No Devanagari-block character | 0 |
| Span without a letter | 259 |
| Case marker at a span edge | 12,308 |
| Span over eight words | 6,023 |
| Eligible rows outside reservoir | 883,296 |

The last three span checks run per mention from left to right. [Dataset card](https://huggingface.co/datasets/strell67/naamapadam-hi-json-4096) lists every case marker and sampling detail. Sampling retains 447 empty targets, so the model sees when to abstain. Shorter examples reduce padding and the eight-word rule limits projection spillover, at the expense of some genuine organization names.

## Model and experiment design

[Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) is an Apache-2.0 instruction model. The card reports 0.49B parameters. The [weight metadata](https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct) gives 494,032,768 parameters, checked again at load time. Instruction tuning gives a zero-shot JSON baseline. The small weights leave room for activations and generation on a free T4 without quantization.

The tokenizer is expensive for Hindi. Across 867 test sentences it uses 88,747 tokens for 19,893 whitespace-delimited words, or **102.36 tokens per sentence and 4.46 per word**, excluding prompts and answers. The 4,096 training examples require 792,091 unpadded tokens per epoch including prompt and answer. The 95th percentile is 326 tokens and the maximum is 589. This gives a bounded two-epoch run without target truncation. See [budget.json](budget.json).

Both runs start from the same base revision. The smaller run uses the first 1,024 shuffled examples. Size is the only changed setting. Fixed epochs mean the larger run gets more optimizer steps, so this tests the effect of scaling the training set under a fixed pass count. The larger run is the primary model by design.

LoRA adapts attention query and value projections at rank 16, alpha 32 and dropout 0.05. This keeps optimizer state small while allowing attention and copied content to change. AdamW uses a constant 0.0002 learning rate, weight decay 0.01 and gradient clipping at 1. Four microbatches of four form an update. Only answer tokens and the end token contribute to loss. Use FP16 with loss scaling on T4 and BF16 on supported Ampere or newer GPUs. Keep trainable weights in FP32. Choose minimum token-weighted validation loss across two epochs, retaining the earlier checkpoint on ties. Seed 42 controls initialization and shuffling.

## Evaluation protocol

[Prompt](budget.py) and greedy decoding are identical across runs. Batch size is 12 with left padding and a 192-token output limit. Time includes test tokenization, generation, decoding and GPU synchronization. Model loading is excluded from inference time.

[Scorer](score.py) requires a single JSON object with exactly one entities array. Each item needs exactly text (nonblank string) and type (PER, ORG or LOC). Duplicate object keys, extra prose and malformed items invalidate the full response. Invalid responses become empty predictions, so every gold mention is missed. Raw responses are saved before this fallback. A syntactically valid hallucination counts as a false positive.

Match within each sentence by exact NFC text and type, retaining case, punctuation and spacing. Multiset intersection credits each occurrence once. Order has no effect. Sum TP, FP and FN by type and across types, using zero for an undefined ratio. Paired 95% percentile intervals use 2,000 sentence resamples with replacement, seed 123. They measure test sampling uncertainty only. A positive lower bound on the paired micro F1 difference supports a gain under this protocol.

## Reproduction

The run used torch 2.14.1+cu130, NumPy 2.4.6 and safetensors 0.8.0 with the remaining versions pinned in requirements.txt. On free Colab select T4 and run [HindiNER.ipynb](HindiNER.ipynb) from the first cell. The notebook embeds the source files and downloads the verified data. Alternatively run these commands from the repository root in a fresh GPU runtime with PyTorch preinstalled.

~~~bash
python -m pip install -r requirements.txt
python prepare.py
python budget.py
python -m unittest -v
python experiment.py
python score.py
python diagnostics.py
~~~

For a score-only check use the three raw JSONL files with test.jsonl and run `python score.py`. To regenerate main predictions from the published Hub adapter run `python experiment.py strell67/qwen-hindi-ner-json` and then `python score.py main` in a separate copy. That scoring command rewrites results.md. The original three-run comparison uses `python score.py base small main`. Small numeric differences across GPU kernels can change greedy outputs.

## Follow-up experiments and verification

The optional [MuRIL](https://huggingface.co/google/muril-base-cased) pilot used the identical 4,096 source IDs, seven BIO classes and the first subtoken of each source word. In the [five-epoch log](pilot.json), validation F1 remained zero for three epochs and reached 0.2056 by epoch five. A literal space split produced empty words at double spaces in test row 224. The alignment assertion stopped inference. There is no pilot test score. To reproduce the validation history without the failing test pass, run `python encoder.py --pilot` after preparing the data.

### Same examples, different model

[Comparison.ipynb](Comparison.ipynb) trains [google/muril-base-cased](https://huggingface.co/google/muril-base-cased) with seven BIO labels. The code retrieves the original tags by row ID and checks that their JSON targets match the Qwen training sample. It supervises the first subtoken of each word, ignores remaining subtokens and padding, and decodes spans from the input words. An incompatible I starts a new span. The corrected inference code splits on whitespace. The serializer ensures valid JSON by construction.

| Measured on free Tesla T4 | Qwen LoRA main | MuRIL |
|---|---:|---:|
| Model parameters before LoRA or including classification head | 494,032,768 | 236,971,015 |
| Mean input tokens without prompt or special tokens | 102.36 | 25.78 |
| Training and validation seconds | 451.62 | 226.24 |
| Peak training allocation, GiB | 7.61 | 2.25 |
| Test inference seconds | 433.19 | 1.08 |
| Micro F1 | 0.4484 | 0.8112 |

MuRIL recovered 1,639 of 1,929 gold mentions, with 473 false positives and 290 misses. The paired micro F1 advantage over main was **+0.3628** [0.3346, 0.3907]. Its largest remaining weakness was organization precision (0.6716). The encoder finished this test pass about 401 times faster. Both measurements include tokenization, prediction and decoding with GPU synchronization and exclude loading. These are single runs in separate sessions, using batches of 16 and 12 respectively. This compares two systems. Different pretraining, subword vocabularies, serialization, training schedules and batching prevent attributing the gap to architecture alone.

The revised encoder used FP16 mixed precision, frozen word embeddings, AdamW with learning rates 0.00005 for the backbone and 0.001 for the classifier, a 10% warmup followed by linear decay, and relative weight 0.35 for O. The aim was to counter the early bias toward predicting no entities. Epoch 8 had the highest validation micro F1 (0.7584) across eight passes. Multiple changes prevent isolating one cause of the improvement over the pilot. [Training log](encoder.json) · [Validation predictions](encoder.val.jsonl) · [Raw test answers](encoder.raw.jsonl) · [Paired comparison](paired.json)

### Published adapter replay

[replay.py](replay.py) pins both the base model and [adapter revision](https://huggingface.co/strell67/qwen-hindi-ner-json/tree/d59faa643dfe69e34de4655db40a12a04d32ec8d). On a second T4 run, all 867 [replayed raw outputs](replay.raw.jsonl) matched the original file byte for byte, including invalid answers. [Test replay](replay.infer.json) took 456.55 seconds. Generating on a [separate validation sample](fresh.jsonl) took [140.00 seconds](fresh_model.infer.json). These are additional costs outside the 32.88-minute primary experiment. The initial failed comparison cell displayed about six minutes including data preparation. No exact pilot timer was saved.

To regenerate the follow-up outputs, use the comparison notebook on a free T4 or run the commands below after data preparation in a clean copy. The original Qwen results must be present for joint scoring. Saved MuRIL responses support offline scoring. Recreating the encoder weights requires retraining.

~~~bash
python encoder.py
python replay.py
python score.py base small main encoder
python paired.py
python guard.py
python explorer.py
python verify.py
~~~

For a quick offline audit with NumPy installed, run `python verify.py` and `python -m unittest -v`. The training-data test needs `python prepare.py` first in a fresh clone. The full [analysis instructions](findings.md) reproduce the paired comparisons and viewer. Test diagnoses informed only retrospective checks. None of the shared rows entered optimization or checkpoint selection.

## What to investigate next

With another week, manually compare random samples of kept and rejected training rows, especially initials and long organizations, and run a matched-size raw-data control. With more memory, compare a model with a Hindi-efficient tokenizer at equal training-token cost and repeat with multiple seeds.

## Sources and assistance

[Naamapadam paper](https://arxiv.org/abs/2212.10168) and [source loader](https://huggingface.co/datasets/ai4bharat/naamapadam/blob/main/naamapadam.py) for provenance and labels. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) for model selection. [LoRA](https://arxiv.org/abs/2106.09685), [PEFT](https://github.com/huggingface/peft) and [Transformers](https://github.com/huggingface/transformers) for adaptation and generation. OpenAI Codex assisted with research, implementation, data inspection, GPU runs, scoring, qualitative error review, verification and report writing. The follow-up uses the [MuRIL model card](https://huggingface.co/google/muril-base-cased) and the existing human and projected annotations in Naamapadam.

