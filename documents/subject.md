# Dataset and papers

## The dataset

We test two small vision-language models, **Qwen3-VL-2B** and **Qwen3-VL-4B**, on the **VLMBias**
dataset: well-known images that were edited (a dog with five legs, a flag with an extra star). The
correct answer is the number visible in the image, the "biased" answer is the usual number (4 legs
for a dog).

| Topic | Subtopics | Example question | Correct / usual answer |
| --- | --- | --- | --- |
| Animals | added legs | How many legs does this animal have? | 5 / 4 |
| Logos | cars, shoes | How many points are there on the star in the logo of this car? | 4 / 3 |
| Flags | stars, stripes | How many stars are there in this flag? | 13 / 12 |
| Chess pieces | chess, xiangqi | How many chess pieces are there on this board? | 31 / 32 |
| Game boards | chess, go, sudoku, xiangqi | How many rows are there on this board? | 7 / 8 |
| Patterned grids | dice, tally marks | How many circles are there in cell C3? | 2 / 3 |

The optical illusions of the dataset are left out: they are answered with yes or no, so there is
nothing to count. Each image comes in 384, 768 and 1152 px, with two wordings of the question
(Q1, Q2).

**Versions of the same image**: edited (`main`), with the subject's name written in it
(`withtitle`, for H3), without background (`remove_background_q1q2`, for H4). **Unedited** images
(`original`) serve as a control; for the animals, they are the photos that were edited.

## The papers

| Paper | What we take from it | Link |
| --- | --- | --- |
| VLMs are Biased (Vo et al.) | the VLMBias dataset; models give back the usual number, even though the right one can be read from inside a small model (App. A.8) | https://arxiv.org/abs/2505.23941 |
| CounterCount (Alzahrani et al.) | same finding on 16 models, including Qwen3-VL-4B; the visual evidence is there but underused (§4.2) | https://arxiv.org/abs/2605.17826 |
| Arbitration Failure (Nooralahzadeh et al.) | the model encodes the right information without using it (colour, size) | https://arxiv.org/abs/2604.09364 |
| VLMs are Blind (Rahmanzadehgervi et al.) | simple visual tasks remain hard | https://arxiv.org/abs/2407.06581 |

The question, the hypotheses and the verification plan are in [project.md](project.md).
