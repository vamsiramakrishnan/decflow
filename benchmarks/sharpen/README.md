# Can decflow judge a question before anybody labels anything?

Partly. It can find where a question is ambiguous. It cannot know which reading you meant, so `decflow sharpen` asks you.

The test bed is the 34 [MAUD](../maud/README.md) questions about merger contracts. Everything was worked out on the 93 training contracts.
The 59 test contracts were used only for the results marked "test".

## What does not work: trusting one number

We scored each question on unlabelled items and compared the scores with how often its answers were right (rank correlation, 34 questions, training contracts).

| Score, without labels | Correlation with accuracy |
|---|---|
| How sure the small model is, on average | 0.66 |
| Would two experts agree? (asked of the small model) | 0.47 |
| Exactly one answer fits, each answer checked on its own | 0.39 |
| Does the question say clearly what counts? (asked of the small model) | 0.34 |
| Mutual information between items and answers ([Sorensen et al. 2022](https://arxiv.org/abs/2203.11364)) | -0.09 |

How sure the model is does find weak questions. It must not choose between rewrites, because it rewards a question for being clear and
not for being yours. One rewrite was 99% sure and 9% right.

## What works: let versions of the question disagree

In logic, a question [splits the possible cases](https://plato.stanford.edu/entries/questions/): its answers cover every case and none overlap.
Two versions that split the pile differently are two questions. So a large model writes six versions, the small model answers all of them, and the author
gets the item on which the votes have the highest entropy. The answer rules out versions, as in
[query by committee](https://doi.org/10.1145/130385.130417).

Mistakes among 1,542 answers on training contracts, simulated with the experts' labels as the author:

| | Mistakes | Answers from the author |
|---|---|---|
| Question as published | 204 | 0 |
| The version nearest to the majority | 116 | 0 |
| Two items at random for each question | 87 | 68 |
| The most divisive item, at most two for each question | 64 | 39 |

The simulation chose from six versions written with a longer prompt than the command uses. On the test contracts it cut mistakes from 227 to 113.

## The command itself (test)

`run.py` runs `decflow sharpen` and then compares the old and the new questions on 1,937 answers, small model only.

| | Mistakes before | after | Answers from the author | Contracts better / worse / same | Cost of the command |
|---|---|---|---|---|---|
| First run | 253 | 164 | 32 | 49 / 3 / 7 | $2.11 |
| Second run, with `run.py` ([all numbers](../results/sharpen.json)) | 251 | 155 | 31 | 53 / 5 / 1 | $1.76 |

- The website gives the first run. The second wrote new versions of every question.
- A mistake that every version makes stays hidden. In the first run all versions of `mae_relational_language_scope` agreed and were wrong on 45 of 59 contracts.
- The experts' labels stand in for the author. A real author may answer less consistently.
- All 34 questions come from one field. We have not tested others.
- `refine`, with about 3,000 labels and a large model for the hardest cases, reached 87 mistakes on the same answers, down from 228.

## Nobody there to answer: three wordings vote (test)

Each question as published, plus the first version from each of the two requests, answered the 1,937 test items. We then passed the same number of items
to the large model in two ways: those on which the small model was least sure, or those on which the wordings disagree (then the least sure). The large
model always saw the question as published.

| Items passed on | One wording, by certainty | Three wordings, by disagreement | Contracts better / worse |
|---|---|---|---|
| None | 253 | 186 | 43 / 5 |
| 5% | 224 | 174 | 39 / 5 |
| 10% | 203 | 165 | 31 / 6 |
| 15% (every item on which they disagree) | 191 | 158 | 27 / 2 |

- Three wordings in one call gave the same answers as three calls (177 of 177 on one question) and cost 2.2 times as much as one wording.
- Voting does most of the work. The large model misreads an open question too: it was right on 370 of the 453 items we gave it.
- Seven wordings are a little better than three. On training contracts, with 10% passed on, 109 mistakes were left and not 128.
- Once the author has answered, more wordings add nothing: 64 mistakes with one or with three.
- This table is computed from recorded answers. The command gave the same votes on the nine questions we ran through it (526 of 526).

[TypedBench](https://arxiv.org/abs/2610.11392) found the same weakness on other data: wording alone moved a hosted decision model's accuracy by 24 points.
