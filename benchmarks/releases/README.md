# Comparison with the last release

Trains every model with the last release and with the new version, on the
same data, splits and seeds, and lists the models that became worse or stop
with an error. It is run before every release.

On GitHub it runs as the workflow "Compare with the last release": by hand,
and on pull requests that change `pyproject.toml` or this folder. The report
is in the summary of the run. By hand on your own machine, with one
environment per version:

```bash
old/bin/python benchmarks/releases/run.py --out old.jsonl
new/bin/python benchmarks/releases/run.py --out new.jsonl
python benchmarks/releases/compare.py old.jsonl new.jsonl \
    --accepted benchmarks/releases/accepted.txt
```

`--models SLNG SMNG --seeds 10` repeats single models with more seeds, and
`--shard 0 --shards 4` runs a part of the models.

## What is measured

| Models | Data | Score |
|---|---|---|
| Classifiers | iris, wine, 300 samples of breast cancer, four Gaussian groups | accuracy on a held-out 40 % |
| One-class models | the same, class 0 is normal | balanced accuracy, held-out |
| Clustering models and maps | the same, without the labels | adjusted Rand index with the labels |
| Image models | digits 0, 1, 2 | accuracy, held-out |
| Riemannian models | simulated rotations in three groups | as above |
| Time-series models | simulated series with one bump | as above |

The models run with their defaults, 60 iterations and few prototypes. The
scores show changes between versions. They are not a comparison of the
models with each other.

## Reading the report

A model is marked on a dataset when its mean score changed by more than 0.03
and by more than twice the standard error over the seeds. With several
hundred comparisons some are marked by chance, so repeat a marked model with
`--seeds 10` first. If it is still worse, find the cause.

A lower adjusted Rand index is not always a worse model: clustering models
do not see the labels, and their own cost can fall at the same time.

When the cause is known and the change is wanted, add the model, the dataset
and the reason to `accepted.txt`. Empty that file after the release.
