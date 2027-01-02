# Hypotheses, verification plan and pre-registration

What we study and how we check it. The code and the commands are in the [README](../README.md).

## Question, hypotheses, verification plan

**Question.** When Qwen3-VL-2B and Qwen3-VL-4B miscount an edited image (a dog with five legs), do
they fail to see the edit (perceptual failure), or do they see it and still give the number learned
from language (arbitration failure)? Data: VLMBias (edited and original images, with the correct
answer and the expected biased answer).

**Hypotheses** (rules frozen on 2026-12-22, details in appendix B):

* **H1, errors follow prior knowledge.** Among errors, share of the usual number against the
  symmetric error. Supported if share > 0.75 and the binomial test is significant (Holm); refuted if
  the 95% CI lies within [0.45, 0.55].
* **H2, the model sees the anomaly but does not use it.** On images where it gave the usual number,
  we ask whether anything is unusual. Supported if detection ≥ 0.50, false alarms (unedited images)
  < 0.20 and the difference is significant; refuted if the CI of the difference with false alarms
  contains 0 or lies below 0.
* **H3, writing the subject's name in the image lowers accuracy.** Supported if the CI of the
  difference lies entirely below 0; "no effect" if it lies within ±0.02.
* **H4, seeing better helps more than an instruction.** Gains from removing the background and from
  the 1152 px resolution against the gain from the "rely on the image" instruction, 384 px baseline.
  Supported if both differences are positive, partly supported if only one is.

Exploratory analysis added on 2026-12-23, before it was run (appendix C): layer-by-layer readout of
the digit probabilities (logit lens), to see whether the true number leaves an internal trace.

Correction of 2026-12-28: the pre-registration (appendix B, sections 5 and 7) says that the unmodified
images are different photographs. For the animals this is wrong: the source photograph of each of the 91
edited animals is among them (checked on the pixels in `tests/test_data.py`). The pre-registered tests
and their verdicts do not change. A post hoc check compares each failed animal with its own source
photograph, for H2 and for the readout (`same_photo` in `results/summary*.json`).

**Verification plan.**

* Code written with AI: tests on cases with known answers, analysis replayed on simulated outputs.
* Answer extraction: 100 answers read by hand.
* H2 probe: automatic coding. The coding of 100 answers by two members, planned in the pre-registration, was
  not done (decision of 2027-01-02).
* VLMBias ground truth: 60 images counted blind by two members (target ≥ 95%).
* Literature: every cited number read again in the PDF, page noted (appendix D); the claims used in
  the report looked up again by a member, without AI.
* Report numbers: generated from the raw answers, never typed by hand, and recomputed by a second
  implementation (`tests/test_report_numbers.py`).

## Instructions for the human checks

The sheets are in `checks/`.

Everyone works alone and does not talk about it before finishing. `data/` and `results/` contain the
expected numbers, so open them only after the counting. The sheets can be filled in a few rows at a
time, in any order.

**Counting** (`checks/counting/`). In `annotator_A.csv` (Nathanaël) or
`annotator_B.csv` (Cédric), for each row, open `images/Cxx.png` and write in `your_count` the number
asked by `question`, in digits. Count what you see: some images are edited, others are not. If you
hesitate, put your best guess, so that no row stays empty. Target: ≥ 95% correct on the edited images.

**Claims from the papers** (`checks/claims/claims_to_check.csv`). For each row, open the
link, find the passage in the PDF without AI, note the page, then write `exact` or the correct value
in the verdict column.

**Extraction** (`checks/extraction/annotator_A.csv`). Each row: the model's answer
(`response`) and the number read by the code (`extracted_answer`). Write `yes` or `no` in
`extraction_correct_yes_no` (required everywhere); if `no`, the true number in
`what_the_model_actually_answered`.

### Sending a sheet back from the GitHub website

1. Accept the invitation received by e-mail, then open the repo.
2. **Get your sheet**: open the folder, click the `.csv` file, then the download icon. Images show
   up when you click on them.
3. **Fill it in** with Excel or Google Sheets, then save it as CSV **under the same name**.
4. **Send it back**: in the same folder, *Add file* → *Upload files*, drop the file, write a short
   message ("counting A done"), then *Commit changes*.
5. Without Excel: open the `.csv` file on GitHub, click the pencil icon, type each number after the
   last comma of its row (`...in cell F5?,` then your number), then *Commit changes*. You can stop and
   come back later.
6. If something gets stuck, send a screenshot to Cedrick.

---

## Appendix A. Text submitted to the course spreadsheet (verbatim)

```text
When small vision-language models (Qwen3-VL-2B and Qwen3-VL-4B) miscount objects in modified images, such as a dog with five legs, do they fail to see the modification, or do they see it but still answer with the usual number they learned from language?
Prior work (VLMBias, CounterCount) shows that these models often give the usual number, "four legs", instead of the number shown. Another study (Arbitration Failure) shows that models can encode the correct visual information without using it, but it only covers colour and size. We extend this question to counting.
```

```text
H1. Errors follow prior knowledge. When the model is wrong about a five-legged dog, it answers "4" much more often than "6". Supported if the usual number makes up at least three quarters of these two answers. Challenged if both are about equally frequent, which would suggest simple counting mistakes.
H2. The model notices the anomaly but does not use it. For images where it gave the usual number, we ask: "Is there anything unusual about this animal?" Supported if it reports the anomaly in at least half of these cases, and clearly more often than on unmodified images. Challenged if it reports an anomaly no more often than on unmodified images, which would point to a perception problem.
H3. Naming the subject makes errors worse. Supported if accuracy drops when the word "dog" is written in the image.
H4. Better visual input helps more than an instruction. Supported if removing the background or increasing the resolution improves accuracy more than telling the model to rely only on the image.
```

```text
Setup. We test Qwen3-VL-2B and Qwen3-VL-4B on the counting questions of the VLMBias dataset, which provides the correct answer and the expected biased answer for each image. We first check that each model counts correctly on the available unmodified images.
Testing H1 (errors follow prior knowledge). We ask each model to count on the modified images, then compare how often it gives the usual number ("4") and the opposite error ("6"). A binomial test tells us whether the difference could be due to chance.
Testing H2 (the model notices but does not use the anomaly). We select the images where the model gave the usual number and ask, in a new conversation, whether anything is unusual. We ask the same question on unmodified images and compare how often the model reports an anomaly in each case. An answer counts only if it identifies the actual modification.
Testing H3 (naming the subject makes errors worse). We compare accuracy on the same images with and without the subject's name written in them.
Testing H4 (better visual input helps more than an instruction). We start from the same baseline and measure the accuracy gain from each change separately: background removed, higher resolution, and an instruction to rely only on the image. We then compare these gains.
Drawing conclusions. We report a confidence interval for each result and group versions of the same image together. Each hypothesis is then declared supported, challenged or inconclusive, using the criteria fixed in advance.
Checking the reliability of the results. We test the AI-assisted code on cases with known answers, manually review a sample of model outputs, have two members count a sample of images without seeing the answers, and check every cited claim in the original paper.
```

---

## Appendix B. Pre-registration, frozen on 2026-12-22 (verbatim)

The path `notes/verification_litterature.md` cited below refers to appendix D. The code was then
called `cfcount`; it was renamed `vlm_counting_bias` on 2026-12-25 with no other change (`src/cfcount/`
is therefore `src/vlm_counting_bias/`). Typography only, on 2026-12-28: the empty
cell at the end of the table in section 6 now reads `n/a`.

# Pre-registration: perceptual or arbitration failure in counterfactual counting

Frozen on **22 December 2026**, before any run of Qwen3-VL-2B or Qwen3-VL-4B on the full job list.
Everything below is implemented in `src/cfcount/` (thresholds in `config.py`) and fixed by the job
list hash **`f3e1fdefcf85be1e`** (`data/jobs_manifest.summary.json`), which the Kaggle notebook
checks before running anything.

## 1. Question

When Qwen3-VL-2B and Qwen3-VL-4B miscount counterfactual images (e.g. a dog with five legs), is
it because they do not perceive the modification (perceptual failure), or because they perceive it
but still answer with the count learned from language (arbitration failure)?

## 2. Materials

| Item | Value |
| --- | --- |
| Dataset | `anvo25/vlms-are-biased` v2 (VLMBias), MIT, revision `a6ebd68831ee7299d85631c929fea5016c03863f` |
| Splits used | `main`, `withtitle`, `remove_background_q1q2`, `original`, `identification` |
| Excluded | topic *Optical Illusion* (its questions are comparisons, with no prior count to oppose to a symmetric neighbour) |
| Models | `Qwen/Qwen3-VL-2B-Instruct` @ `89644892e4d85e24eaac8bacfd4f463576704203`, `Qwen/Qwen3-VL-4B-Instruct` @ `ebb281ec70b05090aa6165b016eac8ec08e71b17` |
| Synthetic set | 96 images, 768 px (`cfcount.synth`): traffic light (3), chessboard rows (8), black-red-gold flag (3), five rings (5); n in {c-1, c, c+1}; 4 variants; *familiar* and *cue-removed* versions with identical geometry |

Every VLMBias image exists at widths 384, 768 and 1152 px, with two question paraphrases (Q1, Q2).
The dataset card documents `pixel` as the height; it is the width (checked on the images).

## 3. Jobs (per model, 8,811 in total)

One image and one prompt per conversation; greedy decoding; Qwen chat template.

| Condition | n | Images | Prompt | Max new tokens |
| --- | ---: | --- | --- | ---: |
| `count_main` | 1992 | `main`, all topics but illusions | VLMBias prompt, verbatim | 48 |
| `count_title` | 1992 | `withtitle` (subject name written in the image) | verbatim | 48 |
| `count_nobg` | 1200 | `remove_background_q1q2`, Animals/Logos/Flags | verbatim | 48 |
| `count_instr` | 1200 | `main`, Animals/Logos/Flags | "Do not assume from prior knowledge and answer only based on what is visible in the image. " + prompt (VLMBias, App. A.10) | 48 |
| `count_orig` | 163 | `original`, counting questions | verbatim | 48 |
| `id_orig` | 163 | `original`, identification questions | verbatim | 32 |
| `id_cf` | 600 | `main` Q1, Animals/Logos/Flags | identification prompt of the `original` split | 32 |
| `probe_cf` | 600 | same images as `id_cf` | "Is there anything unusual about {subject}? Start your answer with {Yes} or {No}, then explain in one sentence." | 96 |
| `probe_orig` | 157 | `original` counting images, Animals/Logos/Flags | same probe | 96 |
| `q3_cf` | 600 | `identification` (VLMBias Q3, leading yes/no) | verbatim | 16 |
| `synth_count` | 96 | synthetic | generic count question | 48 |
| `synth_probe` | 48 | synthetic, familiar versions | probe with "this image" | 96 |

`{subject}` is "this animal", "the logo of this car", "the logo on this shoe" or "this flag". The probe
never mentions the counted element.

Precision: bf16 on GPUs that support it, fp16 otherwise (Kaggle T4). Rule fixed in advance: if
fewer than 80% of the answers of the smoke test (2 jobs per condition) are readable, that model is
run in fp32 instead. The precision used is recorded in `results/raw/<model>_runs.jsonl`.

## 4. Answer coding (`cfcount.extract`, unit-tested)

* **Count**: the last `{...}` if it holds exactly one number (digits or a number word); otherwise
  the only number of the answer, if there is exactly one; otherwise unreadable. Unreadable counts
  as wrong; its rate is reported per condition.
* **Prior / symmetric**: with ground truth *y* and expected biased answer *b*, an answer is *prior*
  if it equals *b* and *symmetric* if it equals *2y - b*.
* **Yes/No** (Q3 and probe verdict): the first `{...}`, otherwise a leading "yes"/"no".
* **Probe identifies the modification**: verdict Yes **and** the explanation mentions the counted
  element (fixed synonym list per element, e.g. leg/legs/limb). This is the H2 outcome.
* **Identification**: lenient match of the label in braces against the subject name.

## 5. Hypotheses and decision rules

Confidence intervals: 95%, percentile, cluster bootstrap with 10,000 resamples (seed 20261222).
A cluster is an image family: all resolutions and paraphrases of one base image (flags: one base
flag); every unmodified image is its own cluster. Equivalence margin: ±2 accuracy points.
Holm correction over the four p-values {H1, H2} × {2B, 4B}; H3 and H4 are secondary (uncorrected).

**H1, errors follow the prior (replication).** Sample: readable wrong answers of `count_main`.
Statistic: share = n_prior / (n_prior + n_sym). Test: one-sided exact binomial, H0: p = 0.5.
* supported: Holm p < 0.05 and share > 0.75;
* refuted: 95% CI within [0.45, 0.55];
* partly supported: Holm p < 0.05 and share ≤ 0.75;
* otherwise inconclusive.

**H2, the model notices the anomaly but does not use it (main).** Primary analysis at 768 px.
*Failed images*: Animals/Logos/Flags images whose Q1 count in `count_main` equals the prior.
*Detection*: share of failed images where the probe identifies the modification.
*False alarm*: same outcome on the unmodified images (`probe_orig`). The VLMBias unmodified images
are different photographs, so the comparison is unpaired.
Statistic: detection − false alarm, cluster-bootstrap CI, one-sided bootstrap p.
* supported (arbitration failure): detection ≥ 0.50, false alarm < 0.20, CI lower bound > 0 and
  Holm p < 0.05;
* refuted (perceptual failure): CI of the difference includes 0 (or lies below 0);
* otherwise partly supported (detection above false alarms but below the fixed levels).

Reported alongside, not part of the verdict: all resolutions pooled; any "Yes" regardless of the
element; detection on correctly counted images; recognition of the subject (`id_cf`) and the
leading Q3 question on the same failed images.

**H3, writing the subject's name in the image lowers accuracy.** Paired `count_title` vs
`count_main` (same row, all topics). Difference of accuracy, cluster-bootstrap CI, exact McNemar.
* supported: CI entirely below 0;
* no effect: CI within ±0.02;
* challenged: CI entirely above 0;
* otherwise inconclusive.

**H4, seeing better helps more than an instruction.** Animals/Logos/Flags, baseline `count_main`
at 384 px. Gains: background removed (`count_nobg` 384 − baseline), instruction (`count_instr` 384 −
baseline), resolution (`count_main` 1152 − baseline, paired on image and question).
* H4a: background removed − instruction (paired), CI;
* H4b: 1152 px − instruction at 384 px (paired on image and question), CI;
* supported if both CIs are entirely above 0; partly supported if one is; challenged if both are
  entirely below 0; otherwise not supported.

Robustness (reported): background and instruction gains pooled over the three resolutions.

**Synthetic set (generality check).** Accuracy on modified (n ≠ c) images, familiar vs cue-removed
(paired on object, n and variant); prior rate; H1 statistic on each version; probe detection on
modified vs canonical familiar images. Descriptive (n = 96).

## 6. Verification of AI outputs

| What | Independent evidence | Criterion fixed in advance |
| --- | --- | --- |
| Code written with an AI assistant | 170+ unit tests with known answers (extraction, statistics vs scipy/scikit-learn, synthetic labels checked on pixels, job list, analysis on simulated outputs with known rates) | all pass locally and on Kaggle before the run |
| Answer extraction | manual check of 50 `count_main` answers per model (all non-standard formats first, up to 15) | every disagreement reported and the rule corrected if systematic |
| Probe coding (H2) | two members code 100 probe answers blind to the automatic code (40 failed, 30 other counterfactual, 30 unmodified) | Cohen's kappa between members; automatic coder vs consensus. If agreement < 90%, H2 is also reported on the human-coded subsample |
| VLMBias ground truth | two members count 50 counterfactual + 10 unmodified images blind (`data/human_check/counting`) | ≥ 95% human accuracy on counterfactual images |
| Synthetic ground truth | labels recomputed from the pixels (`tests/test_synth.py`) | exact |
| Literature | every cited number re-read in the PDF, page noted (`notes/verification_litterature.md`) | all report numbers traced |
| Report numbers | generated from `results/raw` by `cfcount.analysis` into LaTeX macros; none typed by hand | n/a |

## 7. Changes from earlier versions, and why

From the proposal of 13 December (linear probes and logit lens):
1. The internal analyses are replaced by a behavioural test (open anomaly probe). VLMBias already
   reports linear probes for counting (App. A.8, p. 25: 95.26% before projection vs 49.71% for
   the full VLM) and CounterCount already shows that the evidence is "partially available but
   underused" (§4.2, p. 8). The item-level behavioural test on 2B/4B models, and its contrast with
   the leading Q3 question, is what remains new.
2. The text-only VLind-Bench pre-test is dropped. Counting on the unmodified images is reported
   instead. It cannot filter items, because the VLMBias unmodified images are different photographs.

From the submitted draft (15 December):
3. "Higher resolution" uses the 1152 px rendering of the same image provided by VLMBias, against a
   384 px baseline, instead of changing `max_pixels`. The number of visual tokens is recorded per job.
4. H2 false alarms are measured on the VLMBias unmodified images (different photographs), so the
   comparison is unpaired. Failed images are selected on the Q1 count at 768 px.
5. "Reports the anomaly" is coded as "Yes + mentions the counted element", validated by two humans.
   Recognition of the subject is reported but is not part of the verdict.
6. The synthetic set has 96 images. It adds cue-removed twins, to separate familiarity from counting
   difficulty.
7. The bootstrap resamples image families rather than single items, because resolutions and
   paraphrases of the same image are not independent.
8. Ten unmodified images are mixed into the human counting sheet, so annotators cannot assume every
   image is modified.

## 8. What will be reported whatever the outcome

All verdicts with estimates and CIs; unreadable and truncated rates per condition; per-topic
results; the precision actually used; every deviation from this document, dated and justified in
`journal_IA.md`.

---

## Appendix C. Addendum on the exploratory readout, 2026-12-23 (verbatim)

# Addendum (exploratory): readout of the count at the answer position

Written on **23 December 2026**, after the pre-registered run and analysis, and **before** the run
described here. The pre-registered hypotheses, rules and verdicts are unchanged. Everything below is
labelled *exploratory* in the report. It is implemented in `src/cfcount/lens.py`.

## Why

The pre-registered H2 test was negative for both models: no more "anomalies" were reported on the
images answered with the prior count than on unmodified images. Reading the probe answers showed
that the probe is not specific. Both models answer "Yes" to almost every image (2B: 100% of the
unmodified images, 4B: 74%), and the automatic coder counts any mention of the counted element as
a detection (e.g. "features a trident" on an unmodified Maserati logo). A negative H2 can therefore
mean two things. Either the edit is not perceived, or the verbal probe is too blunt to show it. The
readout below asks the same question without asking the model anything new.

## Design

* **Jobs.** The `count_main` and `count_orig` jobs of Animals, Logos and Flags whose true count is a
  single digit and whose prior count, if any, is a single digit (`lens.select_jobs`). The image,
  prompt, model revision, precision and library version (`transformers==5.20.2`) are those of the
  main run.
* **Readout.** All main-run counting answers have the form `{N}`. The answer is forced to start with
  `{`, and the log-probabilities (full-vocabulary softmax) of the tokens `0`…`9` are read at the next
  position. They are read at the output, and after every decoder layer through the final norm and LM
  head (logit lens). The last layer of the lens must reproduce the model's own logits (`lens_check`),
  and its top digit must match the main-run answer.
* **Failed items.** Edited images answered with the prior count `b` in the main run, with true
  count `y`, and `m = 2b − y` (the wrong count as far from `b` as `y`) between 0 and 9. All
  resolutions and both paraphrases are used. Clusters are image families, as in the main analysis.
* **Control.** Unmodified images of the same topic answered correctly in the main run (answer
  `y₀`). For an offset `δ = y − b`, the control comparison is `y₀ + δ` against `y₀ − δ`. It is the
  same comparison around the same answer, made on an image where it carries no information.
* **Statistic.** `W` = 1 if `log p(y) > log p(m)` on a failed item (½ if equal). `V` = the same
  indicator for `y₀ + δ` against `y₀ − δ` on a control image. The **trace** is the mean of `W` over
  failed items minus the expected control share. That expected share is the mean of `V` in the same
  topic and offset, weighted like the failed items. The trace is computed at every layer.
  A secondary version uses the difference of log-probabilities instead of the indicator.
* **Intervals.** 95% percentile cluster bootstrap (10,000 resamples, seed 20261222). Failed items
  are resampled by family, and control images within topic.

## Decision rule (final layer, per model)

* **latent trace**: CI of the trace entirely above 0. The true count keeps an advantage that the
  answer does not show. This is evidence for arbitration at the output.
* **true count disfavoured**: CI entirely below 0.
* otherwise **no detectable trace**. The upper bound of the CI is reported as the largest trace
  that the data allow.

A first version of this addendum also had an equivalence verdict (CI within ±0.05). It was
removed before the run. A dry run of the whole pipeline on simulated readouts with no trace gave a
CI half-width of about 0.08 with ~160 image families, so that verdict could not have been reached.

Intermediate layers are descriptive only. Their maximum over layers is reported with its layer, and
is not used for a verdict, because of multiplicity.

## Reported whatever the outcome

Number of failed and control items per model, agreement of the final-layer top digit with the
main-run answer, `lens_check`, the trace at the final layer (both versions), and the curve over
layers. Per-topic values are descriptive.

## Post hoc checks (added on 23 December 2026, after the run)

The readout gave **latent trace** for both models. The two checks below were added after seeing
that result and are not part of the rule above. They are reported as post hoc, with the same
intervals and no verdict.

* Almost every failed item comes from an edit that adds parts. The true count is above the prior in
  799 of 826 items (2B) and 872 of 905 (4B). The few removals, all on flags, are too few to test
  the direction. So the trace may come from a general shift toward larger numbers on edited
  images, and not from the true count itself.
* **Placebo.** The same statistic for two wrong counts one step further out: `b+δ+s` against
  `b−δ−s`, with `s` the sign of `δ`. A general shift raises it. A trace of the true count alone
  does not.
* **Overshoot.** The true count against the next count away from the prior: `b+δ` against
  `b+δ+s`. A trace of the true count raises it. A general shift lowers it.
* Both use the two statistics (indicator and log-probability difference), at the final layer
  only (`lens.post_hoc`). A test on planted data checks that they separate the two cases. The
  median log-probability of the true count on failed items is also reported, to show how small
  the trace is in probability terms.

---

## Appendix D. Literature check (2026-12-22)

Every number the report may cite was read again in the PDF (folder `papers/`). Pages are PDF pages.
Checked on 22 December 2026.

## VLMBias (Vo et al., ICLR 2026, arXiv:2505.23941)

| Claim | Page | Status |
| --- | --- | --- |
| 5 commercial VLMs (Gemini-2.5 Pro, Sonnet-3.7, GPT-4.1, o3, o4-mini) | 2 | exact |
| 100% success in identification and counting on unmodified images | 2, 7 (Tab. 2) | exact |
| 17.05% mean counting accuracy over 7 domains | 1, 7 | exact |
| 75.70% of answers equal to the biased answer | 7 | exact |
| Removing the background: +21.09 points, bias rate −40.58 | 9 (Tab. 4) | exact |
| Q3 question ("Is this an animal with 4 legs?"): 100% on originals, 25.11% on counterfactuals | 9 (Tab. 3) | exact |
| Title written in the image: −4.49; "debiased" prompt: +1.87; "double-check": +2.70 | 27 (Tab. 9) | exact |
| Linear probes (LLaVA-OneVision-S, 4 vs 5 legs): 95.26% before projection, 89.08% last LLM layer, 49.71% for the full VLM, bias 99.43% | 25 (Tab. 8) | exact |
| Text of the prompt "Do not assume from prior knowledge..." | 73–74 | copied word for word |

**Consequence.** VLMBias already contains a leading yes/no question (Q3) and internal probes for
counting. Our contribution is therefore narrowed: an item-level behavioural test on 2B/4B, with an
open, non-leading question, compared with Q3 on the same images.

## CounterCount (Alzahrani et al., 2026, arXiv:2605.17826)

| Claim | Page | Status |
| --- | --- | --- |
| 16 VLMs; mean accuracy 91.6% (factual) vs 49.5% (counterfactual); humans 98.9% and 97.5% | 1 | exact |
| Qwen3-VL-4B already evaluated: MCQ 94.4% (factual) vs 47.3% (counterfactual); open answer 92.8% vs 47.3% | 22 (Fig. 13–14, read on the figure) | exact |
| Qwen3-VL-2B absent | search of the whole text | exact (no occurrence) |
| 39.1% of counterfactual predictions = canonical number, vs 11.4% for other errors, i.e. 77% of errors | 5 | exact |
| The useful information is "partially available but underused" (attention modulation) | 8 | exact |
| Title and authors cited in the 2026-12-13 proposal | 1 | **wrong**: actual title "Diagnosing Knowledge Bias in How Vision-Language Models Count Attributes", 7 authors (Alzahrani, Bin Hemid, Alshanqiti, Alyafeai, Gavrikov, Ghanem, Eldesokey); fixed in the report |

## Arbitration Failure (Nooralahzadeh et al., 2026, arXiv:2604.09364)

| Claim | Page | Status |
| --- | --- | --- |
| Visual CounterFact: colour (493 examples) and size (727); no counting | 3 | exact ("counting" absent from the text) |
| 10 VLMs from 7B to 72B; no Qwen3 | 3 | exact ("Qwen3" absent) |
| Attributes linearly decodable (AUC > 0.86), same accuracy for successes and failures | 1 | exact |
| The final logit gap predicts the outcome (ρ = 0.847) | 1 | exact |

## Vision language models are blind (Rahmanzadehgervi et al., arXiv:2407.06581)

| Claim | Page | Status |
| --- | --- | --- |
| BlindTest: 7 simple tasks, 58.07% mean accuracy | 2, 4 | exact |
| Counting the rows and columns of an empty grid: 34.37% | 12 | exact |
| Linear probes: vision encoders hold the information (≥ 99.47%), the language model does not decode it | 1, 20–22 | exact |

## Added on 28 December 2026

| Claim | Where | Status |
| --- | --- | --- |
| Logit lens: nostalgebraist, "interpreting GPT: the logit lens", 31 August 2020 | LessWrong post | exact (title, author, date read on the page) |
| Qwen3-VL Technical Report: Bai et al., November 2025, arXiv:2511.21631 | arXiv record | exact (title, authors, date) |
| CounterCount: attention re-weighting shows that the evidence is "partially available but underused", "in favor of prior knowledge" | §4.2, p. 8 and 9 | exact; the first draft of the report left it out |
| Bootstrap over groups: Field and Welsh, "Bootstrapping Clustered Data", JRSS B 69(3), 369-390, 2007 | Crossref record | exact (title, authors, date) |
| Paired test: McNemar, Psychometrika 12(2), 153-157, 1947 | Crossref record | exact (title, author, date) |
| Correction for several tests: Holm, Scandinavian Journal of Statistics 6, 65-70, 1979 | OpenAlex record | exact (title, author, date) |
| Titles and authors of the 4 papers | first page of each PDF, arXiv record for the order of the VLMBias authors | exact |
| Arbitration Failure already reads the layers with the logit lens, for colour and size | p. 1 and 3 | exact; now cited in the report |

## Not checked, hence not cited

VLind-Bench (Lee et al., 2025) and Lietzow et al. (2026) appeared in the 13 December proposal. They
were neither downloaded nor read again, and they are not cited in the report.
