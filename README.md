# Emotion Classification with LoRA Fine-Tuning

Deep learning course project. We re-implement the decoder side of the 2 x 2 x 2 study in
*Systematic Design Choices for Fine-Tuning Text-Classification Models: Projection Space,
Task Instructions, and Label Encoding* (Lyu et al., 2025), using `Qwen/Qwen2.5-0.5B` with
LoRA on a different dataset, and compare it with an LSTM baseline.

## Dataset

[dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion): English texts in six classes
(sadness, joy, love, anger, fear, surprise).

| Split | Texts |
|---|---:|
| Train (after cleaning) | 15,923 |
| Validation | 2,000 |
| Test | 2,000 |

The processed CSV files are in `data/processed/`, so no download is needed.

## Project structure

```
configs/          experiment and model settings (YAML)
data/             raw and processed dataset
notebooks/        data exploration, LSTM baseline, Qwen runs
scripts/          train, evaluate, plot results
src/              data, model, training and evaluation code
results/          metrics of the baseline and the 8 Qwen experiments
docs/report/      Qwen analysis and figures
```

## Setup

```bash
git clone https://github.com/Amr530/DL_Project.git
cd DL_Project
pip install -r requirements.txt
```

A GPU is needed for Qwen training (we used a Tesla T4 on Colab and Kaggle).

## Running

### Qwen experiments

```bash
python scripts/train.py    --experiment exp03_lab_inst_excl --seed 42
python scripts/evaluate.py --experiment exp03_lab_inst_excl --seed 42
```

| Experiment | Projection | Input | Gold label in training input |
|---|---|---|---|
| `exp01_lab_dir_excl` | Label | Direct | No |
| `exp02_lab_dir_incl` | Label | Direct | Yes |
| `exp03_lab_inst_excl` | Label | Instruction | No |
| `exp04_lab_inst_incl` | Label | Instruction | Yes |
| `exp05_voc_dir_excl` | Vocabulary | Direct | No |
| `exp06_voc_dir_incl` | Vocabulary | Direct | Yes |
| `exp07_voc_inst_excl` | Vocabulary | Instruction | No |
| `exp08_voc_inst_incl` | Vocabulary | Instruction | Yes |

Settings: 10 epochs, batch size 8, learning rate 1e-4, weight decay 0.01, LoRA r=8,
alpha=32, dropout 0.1, maximum length 128, seed 42.

The trained adapter weights are not stored in this repository, so run training before evaluation.

### LSTM baseline

Open `notebooks/LSTM_Model.ipynb` (written for Google Colab, paths start with `/content/`)
and run all cells.

### Regenerate tables and figures

```bash
python scripts/plot_results.py
```

## Test results

| Model | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| LSTM baseline | 89.90 | 84.76 |
| 01 Lab / Dir / Excl | 92.90 | 88.30 |
| 02 Lab / Dir / Incl | 16.15 | 9.70 |
| **03 Lab / Inst / Excl** (selected on validation) | **92.75** | **88.18** |
| 04 Lab / Inst / Incl | 8.75 | 4.56 |
| 05 Voc / Dir / Excl | 93.00 | 88.62 |
| 06 Voc / Dir / Incl | 93.00 | 88.62 |
| 07 Voc / Inst / Excl | 93.00 | 88.20 |
| 08 Voc / Inst / Incl | 93.00 | 88.20 |

## Known issue (remove this section once fixed)

`scripts/train.py` imports `load_decoder_sequence_classifier`, which is missing from
`src/models/decoder.py`, and passes `label_context` and `is_training` to `DecoderDataset`,
which does not accept them. Training does not run until these files are updated.
