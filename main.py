import json
import os

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

"""
Pokemon Tier Classifier (training + evaluation + interactive prediction)

High-level flow:
1. Load raw Pokemon data (CSV/JSON).
2. Build model features:
    - Numeric stats: hp/atk/def/spa/spd/spe
    - One-hot type flags (type_fire, is_fire, etc.)
3. Encode tier labels to class IDs (0..N-1).
4. Split train/validation with stratification (keeps class balance similar).
5. Fit StandardScaler on train stats only, then transform train + validation.
6. Train a small neural network with weighted cross-entropy.
7. Early-stop based on validation macro-F1.
8. Print metrics and confusion matrix.
9. Let user input raw stats/types for interactive tier prediction.
"""


STAT_COLUMNS = ["hp", "atk", "def", "spa", "spd", "spe"]
RAW_DATA_CANDIDATES = [
    "pokemon_gen9.csv",
]


class PokemonDataset(Dataset):
    """Simple tensor dataset wrapper for tabular features and labels."""

    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        """Return number of rows in the dataset."""
        return len(self.X)

    def __getitem__(self, idx):
        """Return one sample as (features, label) tensors."""
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])


class TierNN(nn.Module):
    """Simple feed-forward neural network for tier classification."""

    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def _normalize_col_name(name):
    """Normalize column names for case-insensitive matching."""
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def _autodetect_raw_dataset_path():
    """Pick the first raw dataset file that exists in the workspace."""
    for path in RAW_DATA_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


def load_raw_dataset(raw_path):
    """Load raw Pokemon data from JSON or CSV into a normalized DataFrame."""
    ext = os.path.splitext(raw_path)[1].lower()
    if ext == ".json":
        with open(raw_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            records = []
            for name, details in data.items():
                row = details.copy() if isinstance(details, dict) else {"name": name}
                row.setdefault("name", name)
                records.append(row)
            df = pd.DataFrame(records)
        elif isinstance(data, list):
            df = pd.DataFrame(data)
        else:
            raise ValueError("Unsupported JSON structure. Expected dict or list.")
    elif ext == ".csv":
        df = pd.read_csv(raw_path)
    else:
        raise ValueError(f"Unsupported raw file extension: {ext}")

    # Normalize columns to snake_case to simplify downstream logic
    rename_map = {col: _normalize_col_name(col) for col in df.columns}
    return df.rename(columns=rename_map)


def build_features_from_raw(df):
    """Create model features and labels from a raw Pokemon DataFrame."""
    # Prefer explicit tier labels; fallback to format if needed.
    target_col = "tier_label" if "tier_label" in df.columns else "format"
    if target_col not in df.columns:
        raise ValueError("Raw dataset must include either 'tier_label' or 'format'.")

    missing_stats = [s for s in STAT_COLUMNS if s not in df.columns]
    if missing_stats:
        raise ValueError(f"Raw dataset is missing stat columns: {missing_stats}")

    # Start with raw numeric stats.
    stat_df = df[STAT_COLUMNS].astype("float32").copy()

    # Build type one-hot features from type1/type2 style columns if available.
    type_cols = [c for c in ["type1", "type2"] if c in df.columns]
    if type_cols:
        melted = pd.concat([df[c].fillna("").astype(str).str.lower().str.strip() for c in type_cols], axis=0)
        valid_types = sorted([t for t in melted.unique() if t and t != "none"])
        type_feature_df = pd.DataFrame(0.0, index=df.index, columns=[f"type_{t}" for t in valid_types])
        for c in type_cols:
            series = df[c].fillna("").astype(str).str.lower().str.strip()
            for t in valid_types:
                type_feature_df[f"type_{t}"] = ((type_feature_df[f"type_{t}"] > 0) | (series == t)).astype("float32")
    else:
        # If raw file is already one-hot encoded, support common prefixes
        # like type_fire or is_fire.
        existing_type_cols = sorted(
            [c for c in df.columns if c.startswith("type_") or c.startswith("is_")]
        )
        if not existing_type_cols:
            raise ValueError(
                "Could not find type columns. Need type1/type2 or one-hot type_*/is_* columns."
            )
        type_feature_df = df[existing_type_cols].astype("float32").copy()

    feature_df = pd.concat([stat_df, type_feature_df], axis=1)
    # Normalize label text for stable mapping and comparisons.
    labels_raw = df[target_col].astype(str).str.lower().str.strip()

    return feature_df, labels_raw, target_col, STAT_COLUMNS, list(type_feature_df.columns)


def build_label_display_map(df, target_col):
    """Build display names for labels (e.g., tier_label code -> format name)."""
    if target_col == "tier_label" and "format" in df.columns:
        mapping_df = (
            df[["tier_label", "format"]]
            .dropna()
            .assign(
                tier_label=lambda x: x["tier_label"].astype(str).str.lower().str.strip(),
                format=lambda x: x["format"].astype(str).str.lower().str.strip(),
            )
        )
        # Use the most frequent format per tier_label in case of noisy rows.
        grouped = mapping_df.groupby("tier_label")["format"].agg(
            lambda s: s.value_counts().index[0]
        )
        return grouped.to_dict()
    return {}


def evaluate(model, dataloader, device):
    """Evaluate model accuracy on a dataloader and return a value in [0, 1]."""
    model.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            # Keep tensors on same device as the model CPU/GPU
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
    return correct / total if total > 0 else 0.0


def collect_predictions(model, dataloader, device):
    """Collect true and predicted labels from a dataloader."""
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.tolist())
    return y_true, y_pred


def evaluate_macro_f1(model, dataloader, device):
    """Compute macro-F1 on a dataloader to measure class-balanced performance."""
    y_true, y_pred = collect_predictions(model, dataloader, device)
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def _prompt_float(prompt_text):
    """Prompt until given a numeric value."""
    while True:
        try:
            raw = input(prompt_text).strip()
        except EOFError:
            raise EOFError("Input stream closed during stat entry.")
        try:
            return float(raw)
        except ValueError:
            print("Please enter a number (example: 80 or 105.5).")


def _read_type_input(type_feature_cols):
    """Read comma-separated type names and return selected one-hot feature columns."""
    type_name_to_col = {}
    for c in type_feature_cols:
        name = c
        if name.startswith("type_"):
            name = name.replace("type_", "", 1)
        elif name.startswith("is_"):
            name = name.replace("is_", "", 1)
        type_name_to_col[name] = c
    available = ", ".join(sorted(type_name_to_col.keys()))
    print("Enter one or two types separated by commas.")
    print(f"Available types: {available}")

    while True:
        try:
            raw = input("Types: ").strip().lower()
        except EOFError:
            raise EOFError("Input stream closed during type entry.")
        if not raw:
            print("Please enter at least one type.")
            continue
        requested = [x.strip().replace("-", "_").replace(" ", "_") for x in raw.split(",") if x.strip()]
        if len(requested) > 2:
            print("Please enter at most two types.")
            continue
        missing = [name for name in requested if name not in type_name_to_col]
        if missing:
            print(f"Unknown type(s): {', '.join(missing)}")
            continue
        return [type_name_to_col[name] for name in requested]


def interactive_predict(
    model,
    feature_columns,
    stat_scaler,
    stat_cols,
    type_feature_cols,
    index_to_display_label,
    device,
):
    """Prompt for raw stats/types and print predicted tier labels."""
    model.eval()
    print("\nInteractive Tier Prediction")
    print("Enter raw base stats (e.g., hp=90) and type(s). Type 'q' to stop.")

    while True:
        try:
            first = input("\nPredict a Pokemon? [y/q]: ").strip().lower()
        except EOFError:
            print("\nNo interactive input detected; exiting prediction prompt.")
            break
        if first in {"q", "quit", "n", "no"}:
            break
        if first not in {"y", "yes"}:
            print("Please enter 'y' to predict or 'q' to quit.")
            continue

        try:
            raw_stat_values = []
            print("\nEnter base stats:")
            for col in stat_cols:
                raw_stat_values.append(_prompt_float(f"  {col}: "))

            # Use train-fitted scaler at inference so prediction preprocessing matches training.
            # This is critical: inference must use identical preprocessing as training.
            scaled_stats = stat_scaler.transform([raw_stat_values])[0]

            feature_values = {col: 0.0 for col in feature_columns}
            for i, col in enumerate(stat_cols):
                feature_values[col] = float(scaled_stats[i])

            selected_types = _read_type_input(type_feature_cols)
            for col in selected_types:
                feature_values[col] = 1.0
        except EOFError:
            print("\nInput ended; exiting prediction prompt.")
            break

        x = torch.tensor(
            [[feature_values[col] for col in feature_columns]], dtype=torch.float32, device=device
        )

        with torch.no_grad():
            # Softmax converts logits to class probabilities.
            probs = torch.softmax(model(x), dim=1).squeeze(0)
            pred_idx = int(torch.argmax(probs).item())
            top_k = min(3, probs.shape[0])
            top_probs, top_indices = torch.topk(probs, k=top_k)

        print(f"Predicted tier: {index_to_display_label[pred_idx]}")
        print("Top class probabilities:")
        for rank in range(top_k):
            idx = int(top_indices[rank].item())
            prob = float(top_probs[rank].item())
            print(f"  {index_to_display_label[idx]}: {prob:.3f}")


def main():
    """Train from raw Pokemon data, evaluate, then enter interactive prediction mode."""
    # STEP 1: Find and load raw dataset.
    raw_path = _autodetect_raw_dataset_path()
    if raw_path is None:
        raise FileNotFoundError(
            "Raw dataset not found. Add one of: "
            f"{', '.join(RAW_DATA_CANDIDATES)}"
        )

    print(f"Using raw dataset: {raw_path}")
    raw_df = load_raw_dataset(raw_path)

    # STEP 2: Build tabular features and labels from raw records.
    feature_df, labels_raw, target_col, stat_cols, type_feature_cols = build_features_from_raw(raw_df)
    label_display_map = build_label_display_map(raw_df, target_col)
    feature_columns = list(feature_df.columns)

    # STEP 3: Convert textual labels into integer class IDs for training.
    unique_labels = sorted(labels_raw.unique())
    label_to_index = {label: i for i, label in enumerate(unique_labels)}
    index_to_label = {i: label for label, i in label_to_index.items()}
    # Display labels are human-friendly tier names when available (e.g., lc/uber).
    index_to_display_label = {
        i: label_display_map.get(raw_label, raw_label) for i, raw_label in index_to_label.items()
    }
    y_encoded = labels_raw.map(label_to_index).values.astype("int64")

    # STEP 4: Stratified split so train/validation have similar class proportions
    all_indices = list(range(len(feature_df)))
    train_indices, val_indices = train_test_split(
        all_indices,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded,
    )

    # Fit scaler on train stats only, then apply to both train/val
    # This avoids validation leakage and keeps preprocessing consistent at inference
    # Only numeric stats are scaled; one-hot type columns are already in [0,1] binary format
    stat_scaler = StandardScaler()
    X_scaled = feature_df.copy()
    X_scaled.loc[train_indices, stat_cols] = stat_scaler.fit_transform(
        X_scaled.loc[train_indices, stat_cols]
    )
    X_scaled.loc[val_indices, stat_cols] = stat_scaler.transform(
        X_scaled.loc[val_indices, stat_cols]
    )

    X_train = X_scaled.loc[train_indices, feature_columns].values.astype("float32")
    y_train = y_encoded[train_indices]
    X_val = X_scaled.loc[val_indices, feature_columns].values.astype("float32")
    y_val = y_encoded[val_indices]

    train_dataset = PokemonDataset(X_train, y_train)
    val_dataset = PokemonDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    # STEP 5: Build model and optimization setup.
    input_dim = X_train.shape[1]
    num_classes = len(unique_labels)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TierNN(input_dim=input_dim, num_classes=num_classes).to(device)

    train_labels = y_train
    class_counts = pd.Series(train_labels).value_counts().sort_index()
    class_weights = torch.tensor(
        [len(train_labels) / (num_classes * class_counts.get(i, 1)) for i in range(num_classes)],
        dtype=torch.float32,
        device=device,
    )

    # Weighted loss gives under-represented tiers more influence.
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 150

    patience = 20
    checks_without_improvement = 0
    best_val_macro_f1 = -1.0
    best_state_dict = None

    print(model)
    print(f"Training on: {device}")
    print(f"Target column: {target_col}")

    # STEP 6: Train loop with validation each epoch.
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        val_acc = evaluate(model, val_loader, device)
        val_macro_f1 = evaluate_macro_f1(model, val_loader, device)

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            checks_without_improvement = 0
            # Save a copy of the best model seen so far.
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            checks_without_improvement += 1

        if (epoch + 1) % 10 == 0:
            avg_loss = running_loss / len(train_loader)
            print(
                f"Epoch [{epoch + 1}/{num_epochs}] "
                f"Loss: {avg_loss:.4f} ValAcc: {val_acc:.3f} ValMacroF1: {val_macro_f1:.3f}"
            )

        if checks_without_improvement >= patience:
            print(
                f"Early stopping at epoch {epoch + 1}: "
                f"no macro-F1 improvement for {patience} epochs."
            )
            break

    # STEP 7: Restore best model (not just last epoch) before final reporting.
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    print("Training complete!")

    # STEP 8: Report overall and per-class validation performance.
    y_true, y_pred = collect_predictions(model, val_loader, device)
    majority_class = int(pd.Series(train_labels).mode().iloc[0])
    baseline_pred = [majority_class] * len(y_true)
    model_acc = sum(int(p == t) for p, t in zip(y_pred, y_true)) / len(y_true)
    baseline_acc = sum(int(p == t) for p, t in zip(baseline_pred, y_true)) / len(y_true)

    print("\nFinal Metrics")
    print(f"Model accuracy: {model_acc:.3f}")
    print(f"Majority baseline accuracy: {baseline_acc:.3f}")
    print(f"Majority class (index): {majority_class}")
    print(f"Majority class (label): {index_to_display_label[majority_class]}")

    label_indices = list(range(num_classes))
    target_names = [str(index_to_display_label[i]) for i in label_indices]
    print("\nClassification Report")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=label_indices,
            target_names=target_names,
            zero_division=0,
            digits=3,
        )
    )

    cm = confusion_matrix(y_true, y_pred, labels=label_indices)
    cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)
    print("Confusion Matrix (rows=true, cols=pred)")
    print(cm_df)

    # STEP 9: Interactive inference from raw stat/type inputs.
    interactive_predict(
        model,
        feature_columns,
        stat_scaler,
        stat_cols,
        type_feature_cols,
        index_to_display_label,
        device,
    )


if __name__ == "__main__":
    main()