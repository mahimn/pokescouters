# Pokemon Tier Classifier

A PyTorch tabular classifier that predicts a Pokemon's competitive tier (for example: `lc`, `nu`, `ou`, `pu`, `ru`, `uber`, `uu`, `zu`) from its base stats and typing.

The model trains on Gen 9 Pokemon data, evaluates on a stratified validation split, and supports interactive predictions from raw stat and type inputs. It uses class-weighted loss, train-only feature scaling, and early stopping to improve performance on imbalanced tier data.

## What This Project Does

This project trains a neural network on raw Pokemon data and then lets you interactively enter a Pokemon profile to get a predicted tier.

Current pipeline in `main.py`:

1. Load raw dataset (`pokemon_gen9.csv` by default).
2. Build model features:
   - Numeric stats: `hp`, `atk`, `def`, `spa`, `spd`, `spe`
   - Type one-hot features (supports `type1/type2`, `type_*`, or `is_*` formats)
3. Encode labels to class IDs.
4. Use stratified train/validation split.
5. Fit `StandardScaler` on train stats only, then transform train/validation.
6. Train a feed-forward neural net with class-weighted cross-entropy.
7. Apply early stopping based on validation macro-F1.
8. Print evaluation metrics and confusion matrix.
9. Enter interactive prediction mode.

## Repository Structure

- `main.py`: Training, evaluation, and interactive inference pipeline.
- `pokemon_ml.yml`: Conda environment definition.
- `pokemon_gen9.csv`: Raw-style dataset used for training.

## Environment Setup

```powershell
conda env create -f pokemon_ml.yml
conda activate poke_ml
```

## Run the Project

```powershell
python main.py
```

What happens when you run it:

1. Trains a model.
2. Prints validation metrics (`accuracy`, `macro-F1`, classification report, confusion matrix).
3. Prompts for interactive predictions.

## Sample Session

```text
> python main.py
Using raw dataset: pokemon_gen9.csv
Training on: cuda
Target column: tier_label
Epoch [10/150] Loss: 1.3457 ValAcc: 0.561 ValMacroF1: 0.417
...
Training complete!

Final Metrics
Model accuracy: 0.581
Majority baseline accuracy: 0.297

Interactive Tier Prediction
Predict a Pokemon? [y/q]: y

Enter base stats:
  hp: 90
  atk: 92
  def: 75
  spa: 92
  spd: 85
  spe: 60
Enter one or two types separated by commas.
Types: grass, ice
Predicted tier: pu
Top class probabilities:
  pu: 0.610
  ru: 0.190
  nu: 0.110
```

The exact numbers will vary between runs, but this shows the overall workflow from training to interactive prediction.

## Interactive Prediction Input

After training, you will see prompts like:

- `hp`, `atk`, `def`, `spa`, `spd`, `spe` (raw base stats)
- Type input as one or two types separated by commas (for example: `grass, ice`)

The script internally scales stats using the train-fitted scaler so inference preprocessing matches training.

## Dataset Requirements

Your raw dataset must include:

- Stats: `hp`, `atk`, `def`, `spa`, `spd`, `spe`
- Labels: `tier_label` or `format`
- Type information in one of these forms:
  - `type1` and optional `type2`, or
  - one-hot columns prefixed with `type_` or `is_`

Human-readable output labels are mapped from numeric tier codes to names such as 0 -> `lc` or 5 -> `uber`

## Current Model

Architecture (`TierNN`):

- `Linear(input_dim, 64)` -> `ReLU` -> `Dropout(0.2)`
- `Linear(64, 32)` -> `ReLU`
- `Linear(32, num_classes)`

Training details:

- Optimizer: Adam (`lr=0.001`)
- Loss: weighted cross-entropy
- Early stopping patience: 20 epochs (monitors validation macro-F1)

## Example Metrics Snapshot

- Validation accuracy: about `0.58`
- Majority baseline: about `0.30`
- Macro-F1: about `0.47`

This indicates the model is meaningfully better than a majority-class baseline, while still leaving room to improve.

## Limitations

- Some tiers still have lower recall than others.
- Single train/validation split can vary run-to-run.
- Model is trained fresh every run (no model persistence yet).


