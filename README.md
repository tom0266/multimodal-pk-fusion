# Multimodal Pre-training and Attention Fusion for *in vivo* Pharmacokinetic Prediction

Code for pre-training six single-modality molecular encoders, fusing them by
attention, and fine-tuning the fused representation on nine *in vivo*
pharmacokinetic endpoints in rat and mouse.

Each encoder is a directed message-passing neural network (D-MPNN) pre-trained on
one auxiliary data source under a masked-reconstruction objective. The adopted
model fuses two of them — predicted ADMET properties and computed molecular
descriptors — into a single 2048-dimensional representation.

## Installation

```bash
conda env create -f environment.yml
conda activate pk-multimodal
```

or, into an existing Python 3.11 environment:

```bash
pip install -r requirements.txt
```

Pre-training, fusion and fine-tuning need a CUDA-capable GPU. Prediction with
the released weights runs on CPU by default, as does the Morgan/XGBoost
baseline.

## Predicting on new compounds

The fine-tuned model behind the reported results is deposited on Zenodo:
<https://doi.org/10.5281/zenodo.24914564>.

```bash
unzip finetuned_pk_model.zip          # -> adopted_model_finetuned/seed_{1,2,3}/model.pt

python evaluation/predict.py --ckpt_dir adopted_model_finetuned \
    --data compounds.csv --out predictions.csv
```

`compounds.csv` needs nothing but a `SMILES` column. The script runs all three
seeds and reports, per endpoint, their mean and standard deviation.

Predictions come back on the scale the model was trained on:

| Column | Scale |
|---|---|
| `AUC_iv`, `AUC_po`, `Cmax_iv`, `Cmax_po` | dose-normalised, log10 |
| `CL`, `Vss`, `t12_iv`, `t12_po` | log10 |
| `F` | base-10 logit of the fraction, `log10(p/(1-p))`, clipped to [0.01, 0.99] |

Each `model.pt` pickles the whole model object, the fused encoders included, so
no separate encoder file is needed. `fusion/multimodal_fusion.py` is an alias
module that lets the pickle resolve those classes under the name they carried
during training; keep it where it is.

The same checkpoints give the per-molecule attention weights, which is how the
paper shows that the learned weights do not follow single-encoder accuracy:

```bash
python evaluation/extract_attention.py --ckpt_dir adopted_model_finetuned \
    --data compounds.csv --out attention_alpha.csv --gpu -1
```

## Data

### What is public and what is not

**The pharmacokinetic data are not redistributable.** The internal collection was
provided under a research agreement; requests for access should be directed to
the data provider. The external validation set was compiled from published
literature and patents and is subject to the licence of the bibliographic
database it came from. Both are therefore absent from this repository, and the
reported numbers cannot be reproduced from public sources alone.

The preprocessing scripts are included anyway, so that a pharmacokinetic set can
be built from the rules rather than taken on trust.

Every pre-training corpus, by contrast, is public, so the pre-training and fusion
stages can be reproduced in full:

| Modality | Key | Public source | Script |
|---|---|---|---|
| ADMET-Pred | `admet` | [ADMET-AI](https://github.com/swansonk14/admet_ai) predictions | `pretraining/pretrain_admet.py` |
| Mol-Desc | `descriptor` | [Mordred](https://github.com/mordred-descriptor/mordred) descriptors | `pretraining/pretrain_descriptors.py` |
| BioAssay | `pcba` | [OGB `ogbg-molpcba`](https://ogb.stanford.edu/docs/graphprop/) | `pretraining/pretrain_bioassay.py` |
| CellPaint | `cell` | [JUMP Cell Painting `cpg0016`](https://github.com/jump-cellpainting/datasets) | `pretraining/pretrain_cellpaint.py` |
| GeneExpr | `lincs` | [CMap LINCS 2020 L1000](https://clue.io/data/CMap2020) | `pretraining/pretrain_geneexpr.py` |
| QuantChem | `pcqm4m` | [OGB PCQM4Mv2](https://ogb.stanford.edu/docs/lsc/pcqm4mv2/) | `pretraining/pretrain_quantchem.py` |

ADMET-Pred and Mol-Desc are not downloaded but computed, by running those two
tools over a SMILES set. In this work both were computed over the same
PCBA-derived pool of 436,474 structures that the BioAssay corpus uses, which is
what makes the three tables join cleanly (see *Modality coverage* below).

The keys in the second column are the identifiers written into
`encoder_config.json`, so they are fixed.

### Corpus format and paths

A corpus is a SMILES column followed by the target block of that modality.
Missing entries stay as `NaN` and are handled during scaling. The pre-training
scripts read the SMILES from column 0 by position, so put that column first;
`pretrain_descriptors.py` accepts `.parquet` as well as `.csv`.

The fusion stage joins corpora on a named column, so it needs to be told which
one. `fusion/modalities.json` holds that, together with each corpus's location,
its encoder checkpoint and its reconstruction loss:

```json
"admet": {
  "encoder_path": "outputs/admet/encoder.pt",
  "data_path":    "data/admet.csv",
  "smiles_col":   "smiles",
  "loss_type":    "mse"
}
```

Edit that file to point at your own files, or pass a different one with
`--modality_config`. The paths in it are defaults, not requirements.

### Pharmacokinetic data schema

Pharmacokinetic CSVs carry one row per structure, with the endpoints on the
scales given under *Predicting on new compounds* above:

| Column | Meaning |
|---|---|
| `SMILES` | canonical SMILES of the parent structure, salts removed |
| `species` | `rat` or `mouse` |
| `AUC_iv`, `AUC_po`, `Cmax_iv`, `Cmax_po`, `CL`, `Vss`, `t12_iv`, `t12_po`, `F` | the nine endpoints |
| `ID` | record identifier |

The external set carries three further columns: `name`, `name_class` and
`tanimoto_to_internal`.

## Reproducing the pipeline

Scripts write to `--outdir`/`--output_dir`; nothing under `data/` or `outputs/`
is tracked.

### 1. Preprocessing

```bash
python preprocessing/build_internal.py --raw data/raw/In-vivo-PK.xlsx \
    --legacy_split data/legacy_split --outdir data/internal
python preprocessing/build_external.py --raw data/raw/external \
    --internal data/internal --outdir data/external
python preprocessing/test_transforms.py     # boundary-condition tests
```

`transforms.py` holds every transform, aggregation and standardisation rule, and
both datasets pass through it unchanged. Its docstring states the two deliberate
departures from the reference protocol.

`build_internal.py` writes `test.csv`, `seed_{1,2,3}/{train,val}.csv` and
`cv5_folds/fold_{0..4}/{train,val}.csv` into `--outdir`; that directory is what
the fine-tuning scripts take as `--splits_dir`.

**Split inheritance.** `--legacy_split` points at the train/validation/test
assignment of an earlier curated release of the pharmacokinetic set, which
`build_internal.py` carries forward so that metrics stay comparable across
preprocessing revisions (Supplementary Methods 1). It is part of that restricted
dataset, not of this repository, and the script reads it twice: once in step
`[7]` for the seed-1 split and again for the seed-2 and seed-3 validation
assignment. Drawing a fresh random split instead means replacing both, not just
deleting step `[7]`.

### 2. Pre-training

One encoder per modality — see the corpus table above for which script goes with
which source:

```bash
python pretraining/pretrain_admet.py --data_path data/admet.csv --output_dir outputs/admet
```

Each run writes `encoder.pt` into a timestamped subdirectory of `--output_dir`;
that path is what goes into `encoder_path` in `fusion/modalities.json`.

Every pre-training script logs to Weights & Biases by default; pass `--no_wandb`
to run without it.

### 3. Fusion

Frozen encoders are combined by attention, a gate, or concatenation:

```bash
python fusion/fusion_pretrain.py --modalities admet,descriptor \
    --fusion_type attention --output_dir outputs/fusion
```

`--fusion_type` takes `attention`, `gated` or `concat_mlp`. `--no_wandb` works
here too.

The run writes to a timestamped subdirectory, not to `--output_dir` itself:

```
outputs/fusion/admet_descriptor_attention/<timestamp>/
├── fusion_encoder.pt
└── encoder_config.json
```

`fusion_encoder.pt` is the checkpoint the next stage takes as `--model`, and
`encoder_config.json` records the architecture and modality order that
`finetuning/encoder_loader.py` reads. Keep the two together.

**Modality coverage.** The fusion stage joins the modality tables on their SMILES
column. The published results fuse `admet` and `descriptor`, which — together
with `pcba` — are drawn from a single shared pool of 436,474 structures written
with identical SMILES strings, so the join covers that pool in full. The other
three corpora (`cell`, `lincs`, `pcqm4m`) come from sources that canonicalize
structures differently; canonicalize the SMILES columns to one convention before
fusing them with the rest.

### 4. Fine-tuning

5-fold CV with an Optuna TPE search, then three seeds on the held-out test set:

```bash
python finetuning/finetune.py \
    --model outputs/fusion/admet_descriptor_attention/<timestamp>/fusion_encoder.pt \
    --model_tag admet_descriptor_attention \
    --splits_dir data/internal --outdir outputs/finetune/attention \
    --n_trials 50 --n_seeds 3 --gpus 1
```

Baselines follow the same protocol so their rows are directly comparable:

```bash
python finetuning/baseline_chemprop.py       --splits_dir data/internal --outdir outputs/scratch --n_trials 50
python finetuning/baseline_morgan_xgboost.py --splits_dir data/internal --outdir outputs/xgb    --n_trials 50
```

### 5. External evaluation

`evaluate_external.py` scores input that already carries measured endpoints,
where `predict.py` above predicts them:

```bash
python evaluation/evaluate_external.py --ckpt_dir outputs/finetune/attention \
    --out outputs/external/attention --gpus 1
```

## Model weights

Only the fine-tuned model is deposited (see *Predicting on new compounds*). The
pre-training and fusion encoders are not: every corpus behind them is public, so
they can be rebuilt from this repository, which costs GPU time rather than
access.

The encoders are frozen during fusion pre-training, not during fine-tuning:
`--freeze_epochs` releases them after the given number of epochs, and the adopted
model was selected with `freeze_epochs=0`, so its encoders carry fine-tuned
weights.

## Repository layout

```
preprocessing/   dataset construction and the shared transform rules
pretraining/     one masked-reconstruction script per modality
fusion/          fusion pre-training over frozen encoders, modality config
finetuning/      PK fine-tuning, baselines, checkpoint loading
evaluation/      prediction, external scoring, attention-weight extraction
```

## Citation

Publication details will be added once available.

## Built on

The encoders are [Chemprop](https://github.com/chemprop/chemprop) D-MPNNs, and
the masked-reconstruction `training_step` in `pretraining/pretrain_*.py` is
adapted from Chemprop's `MPNN` training step. The target-standardisation helper
follows [fastprop](https://github.com/JacksonBurns/fastprop). Both are MIT
licensed.

## License

MIT. See `LICENSE`.
