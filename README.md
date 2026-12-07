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

A CUDA-capable GPU is needed for pre-training, fusion and fine-tuning. The
Morgan/XGBoost baseline runs on CPU.

## Data

### Availability

The pre-training corpora are all public: PCBA and PCQM4Mv2 as distributed with
the Open Graph Benchmark, the JUMP Cell Painting consortium dataset, the CMap
LINCS 2020 L1000 release, Mordred descriptors, and ADMET-AI predictions. The
latter two are computed from public SMILES with the tools cited in the paper.

**The pharmacokinetic data are not redistributable.** The internal collection was
provided under a research agreement; requests for access should be directed to
the data provider. The external validation set was compiled from published
literature and patents and is subject to the licence of the bibliographic
database it came from. Both are therefore absent from this repository, and the
reported numbers cannot be reproduced from public sources alone. The pre-training
and fusion stages, which use only the public corpora, can be.

The preprocessing scripts are included so that a pharmacokinetic set can be built
from the rules rather than taken on trust.

**Split inheritance.** `build_internal.py` reads `data/legacy_split/` — the
train/validation/test assignment of an earlier release of the curated dataset —
and carries those assignments forward so that metrics stay comparable across
preprocessing revisions (Supplementary Methods 1). The directory is not part of
this repository and ships with the dataset. To build a set with a fresh random
split instead, remove the inheritance step (`[7]` in the script) and partition
the consolidated table directly.

### Expected layout

By default the scripts read from `data/` and write to `outputs/`; neither
directory is tracked, and both paths are options rather than fixed.

```
data/
├── raw/                      source files, supplied by the user
├── legacy_split/             read by build_internal.py; see "Split inheritance"
├── internal/                 built by preprocessing/build_internal.py
│   ├── test.csv
│   ├── seed_{1,2,3}/{train,val}.csv
│   └── cv5_folds/fold_{0..4}/{train,val}.csv
├── external/                 built by preprocessing/build_external.py
└── <modality>.csv            pre-training corpora
```

### Schema

Pharmacokinetic CSVs carry one row per structure:

| Column | Meaning |
|---|---|
| `SMILES` | canonical SMILES of the parent structure, salts removed |
| `species` | `rat` or `mouse` |
| `AUC_iv`, `AUC_po`, `Cmax_iv`, `Cmax_po` | dose-normalised, log10 |
| `CL`, `Vss`, `t12_iv`, `t12_po` | log10 |
| `F` | base-10 logit of the fraction, `log10(p/(1-p))`, clipped to [0.01, 0.99] |
| `ID` | record identifier |

The external set carries three further columns: `name`, `name_class` and
`tanimoto_to_internal`.

Pre-training corpora are a SMILES column followed by the target block of that
modality; missing entries stay as `NaN` and are handled during scaling.

The SMILES column name and the file format differ per corpus, because each was
built from a different public source. `fusion/modalities.json` records, for each
modality, where its table is, which column holds the SMILES, and which
reconstruction loss it uses:

```json
"admet": {
  "encoder_path": "checkpoints/single_admet-pred/encoder.pt",
  "data_path":    "data/admet.csv",
  "smiles_col":   "smiles",
  "loss_type":    "mse"
}
```

Edit that file to point the pipeline at your own corpora and checkpoints, or
pass a different one with `--modality_config`. The pre-training scripts take
`--data_path` and read the SMILES from column 0 by position, so put that column
first.

The keys in that file are the identifiers written into `encoder_config.json`,
so they are fixed:

| Modality | Key |
|---|---|
| ADMET-Pred | `admet` |
| Mol-Desc | `descriptor` |
| BioAssay | `pcba` |
| CellPaint | `cell` |
| GeneExpr | `lincs` |
| QuantChem | `pcqm4m` |

## Pipeline

### 1. Preprocessing

```bash
python preprocessing/build_internal.py
python preprocessing/build_external.py
python preprocessing/test_transforms.py     # boundary-condition tests
```

`transforms.py` holds every transform, aggregation and standardisation rule, and
both datasets pass through it unchanged. Its docstring states the two deliberate
departures from the reference protocol.

### 2. Pre-training

One encoder per modality:

| Modality | Source | Script |
|---|---|---|
| ADMET-Pred | ADMET-AI predicted properties | `pretraining/pretrain_admet.py` |
| Mol-Desc | Mordred descriptors | `pretraining/pretrain_descriptors.py` |
| BioAssay | PCBA activity labels | `pretraining/pretrain_bioassay.py` |
| CellPaint | JUMP Cell Painting profiles | `pretraining/pretrain_cellpaint.py` |
| GeneExpr | CMap LINCS L1000 profiles | `pretraining/pretrain_geneexpr.py` |
| QuantChem | PCQM4Mv2 labels | `pretraining/pretrain_quantchem.py` |

```bash
python pretraining/pretrain_admet.py --data_path data/admet.csv --output_dir outputs/admet
```

Every pre-training script logs to Weights & Biases by default; pass `--no_wandb`
to run without it.

### 3. Fusion

Frozen encoders are combined by attention, a gate, or concatenation:

```bash
python fusion/fusion_pretrain.py --modalities admet,descriptor \
    --fusion_type attention --output_dir outputs/fusion
```

`--fusion_type` takes `attention`, `gated` or `concat_mlp`. Pass `--no_wandb` to
run without Weights & Biases, as the pre-training scripts also accept.

The run writes to a timestamped subdirectory, not to `--output_dir` itself:

```
outputs/fusion/admet_descriptor_attention/<timestamp>/
├── fusion_encoder.pt
└── encoder_config.json
```

`fusion_encoder.pt` is the checkpoint the next stage takes as `--model`, and
`encoder_config.json` records the architecture and modality order that
`finetuning/encoder_loader.py` reads. Keep the two together.

The modality keys listed under Data above are what `encoder_config.json` records,
which is why `fusion/modalities.json` keeps them fixed while everything else in
that file is yours to change.

**Modality coverage.** The fusion stage joins the modality tables on their raw
SMILES column. The published results fuse `admet` and `descriptor`, which --
together with `pcba` -- are drawn from a single shared pool of 436,474
structures written with identical SMILES strings, so the join covers that pool
in full. The other three corpora (`cell`, `lincs`, `pcqm4m`) come from sources
that canonicalize structures differently; canonicalize the SMILES columns to one
convention before fusing them with the rest.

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

```bash
python evaluation/evaluate_external.py --ckpt_dir outputs/finetune/attention \
    --out outputs/external/attention --gpus 1
```

To predict the nine endpoints for structures with no measured values, which is
what the deposited weights are for:

```bash
python evaluation/predict.py --ckpt_dir adopted_model_finetuned \
    --data compounds.csv --out predictions.csv
```

It needs only a `SMILES` column, runs every seed and reports the mean and
standard deviation per endpoint. `evaluate_external.py` above is for input that
already carries measured endpoints, and scores rather than predicts.

Attention weights per molecule, used to show that the learned weights do not
follow single-encoder accuracy:

```bash
python evaluation/extract_attention.py --ckpt_dir outputs/finetune/attention \
    --test data/internal/test.csv --out analysis/attention_alpha.csv \
    --modalities ADMET-Pred Mol-Desc --gpu 0
```

## Model weights

The fine-tuned model behind the reported results is deposited on Zenodo:
<https://doi.org/10.5281/zenodo.24914564>. It holds the three seeds of the
adopted model as `seed_N/model.pt`, which `evaluation/evaluate_external.py`
takes directly as `--ckpt_dir`.

Each `model.pt` pickles the whole model object, the fused encoders included,
so no separate encoder file is needed to run it. The encoders are frozen during
fusion pre-training, not during fine-tuning: `--freeze_epochs` releases them
after the given number of epochs and the adopted model was selected with
`freeze_epochs=0`, so its encoders carry fine-tuned weights. `fusion/multimodal_fusion.py` is an
alias module that lets the pickle resolve those classes under the name they
carried during training; keep it where it is.

Pre-training and fusion encoders are not deposited. Every corpus behind them is
public (see Data above), so they can be rebuilt from this repository — that
costs GPU time rather than access.

`fusion/modalities.json` also says where each single-modality encoder is; its
defaults expect this layout:

```
checkpoints/
├── single_admet-pred/encoder.pt
├── single_mol-desc/encoder.pt
├── single_bioassay/encoder.pt
├── single_cellpaint/encoder.pt
├── single_geneexpr/encoder.pt
└── single_quantchem/encoder.pt
```

An encoder you trained yourself lands in `outputs/<modality>/<timestamp>/`;
either copy or link it into the layout above, or set `encoder_path` to where it
already is.

## Repository layout

```
preprocessing/   dataset construction and the shared transform rules
pretraining/     one masked-reconstruction script per modality
fusion/          fusion pre-training over frozen encoders
finetuning/      PK fine-tuning, baselines, checkpoint loading
evaluation/      external scoring and attention-weight extraction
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
