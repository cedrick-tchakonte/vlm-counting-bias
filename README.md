# Perceptual blindness or arbitration failure?

When Qwen3-VL-2B and Qwen3-VL-4B answer "4" in front of a dog with five legs, did they miss the extra
leg, or did they see it and still give the usual number? We test both models on the edited images of
VLMBias. Project for the NLP and LLM course of the Master in Data Science, École polytechnique, by
Cédric, Cedrick and Nathanaël.

## Contents

* [report/](report/): the report (`report.pdf`) and its LaTeX source;
* [kaggle/vlm_counting_bias.ipynb](kaggle/vlm_counting_bias.ipynb): the whole study with its outputs,
  from the images to the results;
* [src/vlm_counting_bias/](src/vlm_counting_bias/): the code;
  * `config.py`: dataset, models, prompts and thresholds;
  * `data.py`, `synth.py`: the 8,811 questions per model and the synthetic images;
  * `infer.py`, `readout.py`: model runs and readout of the count inside the model (GPU);
  * `extract.py`, `stats.py`: reading of the answers and statistics;
  * `analysis.py`, `lens.py`, `figures.py`: hypotheses H1 to H4, analysis of the readout, figures;
* [tests/](tests/): tests on cases with known answers, and the report numbers recomputed separately;
* [data/](data/): the synthetic images and the list of questions;
* [results/](results/): the raw answers of both models, the tables and the figures;
* [checks/](checks/): the sheets of the human checks;
* [documents/](documents/): [the dataset and the papers](documents/subject.md),
  [the hypotheses, the verification plan, the pre-registration and the literature
  check](documents/project.md), and [the research proposal](documents/research_proposal.pdf).

**Human checks**: [instructions](documents/project.md#instructions-for-the-human-checks), filled sheets in [checks/](checks/).

## Running the code

On a local machine, without a GPU (with [uv](https://docs.astral.sh/uv/)):

```bash
uv sync --extra infer                            # environment and tools
uv run pytest                                    # all tests
uv run python -m vlm_counting_bias.analysis      # H1 to H4: results/summary.json, tables
uv run python -m vlm_counting_bias.lens          # exploratory readout of the count inside the model
uv run python -m vlm_counting_bias.figures       # results/figures/
cd report && latexmk -pdf report.tex             # report
```

The models run on Kaggle only: import `kaggle/vlm_counting_bias.ipynb`, choose GPU T4 x2 with Internet
on, then Save Version > Save & Run All (about 2 h). VLMBias and the models are downloaded from Hugging
Face, with fixed revisions (`src/vlm_counting_bias/config.py`). Decoding is greedy: the full runs of
23, 25 and 28 December gave exactly the same answers.

The numbers in the report come from the results (`report/generated/`); none is typed by hand.
