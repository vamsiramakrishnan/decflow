# MAUD benchmark

34 questions about 152 US merger agreements, labelled under the supervision of M&A lawyers. Every number comes from the Rust binary.

It answers three questions:

1. Can better wording fix a question that both models get wrong with confidence?
2. Can `decflow refine` find such questions and fix them by itself, on contracts it has not seen?
3. When decflow sets a threshold for a 10% error target, does the target hold on new contracts?

## Run it

You need Python 3.10+, `git`, and `GEMINI_API_KEY` in the environment.

```bash
cargo build --release --bin decflow

# Data: about 33 MB, CC BY 4.0
git clone --depth 1 https://github.com/TheAtticusProject/maud benchmarks/data/maud_source
(cd benchmarks/data/maud_source && unzip -q data.zip)
python3 benchmarks/maud/build.py --maud-dir benchmarks/data/maud_source

python3 benchmarks/maud/run.py consent
python3 benchmarks/maud/run.py baseline
python3 benchmarks/maud/run.py refine
#   read benchmarks/data/maud/out/refined.toml here
python3 benchmarks/maud/run.py tune
python3 benchmarks/maud/run.py test
```

`build.py` should print 93 contracts and 3069 decisions for training, and 59 contracts and 1937 decisions for the test. Model calls are cached in `benchmarks/cache`, so a stage that stops can be started again. Summaries are written to `benchmarks/results/maud_*.json`.

## The stages

| Stage | Contracts | What it does |
|---|---|---|
| `consent` | all 152 | Asks one known bad question as published, reworded, and as a composed check |
| `baseline` | training | Runs all 34 questions as LegalBench words them and ranks them by errors |
| `refine` | training | Rewrites up to 10 of the worst questions. Keeps a rewrite only if it does better on contracts it was not written from |
| `tune` | training | Sets each question's confidence threshold for a 10% error target |
| `test` | test | Compares the packs once. A second run needs `--again` and is recorded |

## What counts as success

Decided before any run:

- **Wording:** in `consent`, a new version makes at most half as many errors as the published wording.
- **Refine:** in `test`, errors on the changed questions fall, with p at or below 0.05 by contract, and errors on the unchanged questions do not rise.
- **Thresholds:** in `test`, the `tuned` arm has at most 10% errors among its automatic answers.

What each failure would mean:

- If the large model alone gains as much from the new wording, better questions help any model, and decflow's advantage is cost and speed.
- If `consent_reworded` does as well as `consent_composed`, rewording is enough for this question.
- If `refine` changes nothing, look at `tried` in `maud_refine.json` before changing anything else.

## Limits

- The contracts are public filings, so the models may have seen them in training.
- The texts are clauses that lawyers already picked out. This does not test finding a clause in a full contract.
- The consent wording was written after reading the rare cases, so `consent` is a demonstration. Only `test` is held out.
- `tune` uses the same training contracts that `refine` learned from, so its thresholds may be a little generous. The `test` stage shows whether they hold.
- Some labels are wrong. The MAUD paper reports a lawyer disagreeing with 3 of 440 labels checked.

## Sources

Labels: [MAUD](https://github.com/TheAtticusProject/maud) ([paper](https://arxiv.org/abs/2301.00876)). Question wording and options: [LegalBench](https://github.com/HazyResearch/legalbench). Both CC BY 4.0. `questions.json` maps one to the other.
