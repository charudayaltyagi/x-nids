"""Load and prepare network-flow CSV data for intrusion detection."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
TARGET_CANDIDATES = ("label", "attack_cat", "attack")
DEFAULT_MIN_ROWS_PER_CLASS = 250


@dataclass(frozen=True)
class ProcessedData:
    """Prepared train/test feature matrices and encoded labels."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    class_names: list[str]
    target_name: str


def load_csvs(
    data_dir: Path = DATA_DIR,
    target_column: str | None = None,
    max_rows: int | None = None,
    chunk_size: int = 25_000,
    random_state: int = 42,
    min_rows_per_class: int = DEFAULT_MIN_ROWS_PER_CLASS,
) -> pd.DataFrame:
    """Load matching CSVs, optionally reserving rare classes in a bounded sample."""
    csv_paths = sorted(data_dir.glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    expected_columns: list[str] | None = None
    target_name: str | None = None
    original_target_name: str | None = None
    for csv_path in csv_paths:
        header = pd.read_csv(csv_path, nrows=0, encoding="utf-8-sig")
        original_columns = header.columns.astype(str).tolist()
        header.columns = header.columns.astype(str).str.strip()
        if header.columns.duplicated().any():
            raise ValueError(f"Duplicate columns after trimming whitespace in {csv_path}")
        columns = header.columns.tolist()
        if expected_columns is None:
            expected_columns = columns
            target_name = _resolve_target(header, target_column)
            original_target_name = original_columns[columns.index(target_name)]
        elif set(columns) != set(expected_columns):
            raise ValueError(f"CSV schemas do not match: {csv_path}")

    if max_rows is None:
        frames = [
            pd.read_csv(csv_path, encoding="utf-8-sig")
            for csv_path in csv_paths
        ]
        combined = pd.concat(frames, ignore_index=True)
        combined.columns = combined.columns.astype(str).str.strip()
        return combined
    if max_rows < 2 or chunk_size < 1:
        raise ValueError("max_rows must be at least 2 and chunk_size must be positive")
    if target_name is None or original_target_name is None:
        raise ValueError("Could not resolve the target column")

    class_counts: Counter[str] = Counter()
    for csv_path in csv_paths:
        for label_chunk in pd.read_csv(
            csv_path,
            usecols=[original_target_name],
            chunksize=chunk_size,
            encoding="utf-8-sig",
        ):
            labels = _normalize_labels(label_chunk.iloc[:, 0]).dropna()
            class_counts.update(label for label in labels if label)
    if len(class_counts) < 2:
        raise ValueError("The target must contain at least two classes")
    if any(count < 2 for count in class_counts.values()):
        raise ValueError("Every target class needs at least two rows for stratification")
    if max_rows < len(class_counts) * 2:
        raise ValueError("max_rows must allow at least two rows per class for stratification")
    quotas = _allocate_class_quotas(
        class_counts,
        max_rows=max_rows,
        min_rows_per_class=min_rows_per_class,
    )

    rng = np.random.default_rng(random_state)
    reservoirs: dict[str, pd.DataFrame] = {}
    reservoir_keys: dict[str, np.ndarray] = {}
    feature_names: list[str] | None = None
    for csv_path in csv_paths:
        for chunk in pd.read_csv(
            csv_path,
            chunksize=chunk_size,
            low_memory=False,
            encoding="utf-8-sig",
        ):
            chunk.columns = chunk.columns.astype(str).str.strip()
            chunk[target_name] = _normalize_labels(chunk[target_name])
            chunk = chunk.dropna(subset=[target_name])
            chunk = chunk[chunk[target_name] != ""]
            chunk = chunk.drop_duplicates()
            chunk = chunk.replace([np.inf, -np.inf], np.nan).dropna()
            current_feature_names = chunk.drop(columns=[target_name]).select_dtypes(
                include=[np.number]
            ).columns.tolist()
            if feature_names is None:
                feature_names = current_feature_names
                if not feature_names:
                    raise ValueError("The dataset must contain at least one numeric feature")
            elif current_feature_names != feature_names:
                raise ValueError(f"Numeric feature schema changed in {csv_path}")

            columns = feature_names + [target_name]
            for label, group in chunk.groupby(target_name, sort=False):
                class_label = str(label)
                quota = quotas.get(class_label, 0)
                if quota == 0:
                    continue
                candidates = group.loc[:, columns].reset_index(drop=True)
                candidate_keys = rng.random(len(candidates))
                if class_label in reservoirs:
                    candidates = pd.concat(
                        [reservoirs[class_label], candidates],
                        ignore_index=True,
                    )
                    candidate_keys = np.concatenate(
                        [reservoir_keys[class_label], candidate_keys]
                    )
                if len(candidates) > quota:
                    selected = np.argpartition(candidate_keys, len(candidate_keys) - quota)[
                        -quota:
                    ]
                    candidates = candidates.iloc[selected].reset_index(drop=True)
                    candidate_keys = candidate_keys[selected]
                reservoirs[class_label] = candidates
                reservoir_keys[class_label] = candidate_keys

    if feature_names is None or not reservoirs:
        raise ValueError("No complete numeric flow rows were available")
    return pd.concat(reservoirs.values(), ignore_index=True)


def _resolve_target(frame: pd.DataFrame, target_column: str | None) -> str:
    """Resolve the target name, allowing common label-column case variants."""
    if target_column is not None:
        if target_column in frame.columns:
            return target_column
        matches = [name for name in frame.columns if name.casefold() == target_column.casefold()]
    else:
        matches = [
            name for name in frame.columns
            if name.casefold() in TARGET_CANDIDATES
        ]
    if len(matches) != 1:
        raise ValueError(
            "Specify exactly one target column; recognized names are "
            f"{', '.join(TARGET_CANDIDATES)}"
        )
    return matches[0]


def _normalize_labels(labels: pd.Series) -> pd.Series:
    """Trim labels and replace CIC-IDS2017's invalid-character separator."""
    return labels.astype("string").str.strip().str.replace("\ufffd", "-", regex=False)


def _allocate_class_quotas(
    class_counts: Counter[str],
    max_rows: int,
    min_rows_per_class: int,
) -> dict[str, int]:
    """Reserve rows for each class, then apportion remaining rows by capacity."""
    if min_rows_per_class < 2:
        raise ValueError("min_rows_per_class must be at least 2")
    target_rows = min(max_rows, sum(class_counts.values()))
    quotas = {
        label: min(count, min_rows_per_class)
        for label, count in class_counts.items()
    }
    if sum(quotas.values()) > target_rows:
        raise ValueError(
            "max_rows is too small to meet min_rows_per_class for every target class"
        )

    remaining = target_rows - sum(quotas.values())
    while remaining:
        capacities = {
            label: count - quotas[label]
            for label, count in class_counts.items()
            if count > quotas[label]
        }
        total_capacity = sum(capacities.values())
        if total_capacity == 0:
            break

        rows_to_allocate = remaining
        allocations = {
            label: min(
                capacity,
                rows_to_allocate * capacity // total_capacity,
            )
            for label, capacity in capacities.items()
        }
        allocated = sum(allocations.values())
        for label, amount in allocations.items():
            quotas[label] += amount
        remaining -= allocated
        if remaining == 0:
            break

        remainders = sorted(
            capacities,
            key=lambda label: (
                -(rows_to_allocate * capacities[label] % total_capacity),
                label,
            ),
        )
        for label in remainders:
            if remaining == 0:
                break
            if quotas[label] < class_counts[label]:
                quotas[label] += 1
                remaining -= 1

    return quotas


def preprocess_data(
    frame: pd.DataFrame,
    target_column: str | None = None,
    models_dir: Path = MODELS_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> ProcessedData:
    """Clean, stratify-split, then fit preprocessing artifacts on training rows only."""
    cleaned = frame.copy()
    cleaned.columns = cleaned.columns.astype(str).str.strip()
    if cleaned.columns.duplicated().any():
        raise ValueError("Column names must be unique after trimming whitespace")
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan).dropna()
    target_name = _resolve_target(cleaned, target_column)
    cleaned[target_name] = _normalize_labels(cleaned[target_name])

    numeric_features = cleaned.drop(columns=[target_name]).select_dtypes(include=[np.number])
    if numeric_features.shape[1] == 0:
        raise ValueError("The dataset must contain at least one numeric feature")
    labels = cleaned[target_name]
    if labels.nunique() < 2:
        raise ValueError("The target must contain at least two classes")

    x_train_raw, x_test_raw, y_train_raw, y_test_raw = train_test_split(
        numeric_features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    scaler = StandardScaler()
    x_train = pd.DataFrame(
        scaler.fit_transform(x_train_raw),
        columns=numeric_features.columns,
        index=x_train_raw.index,
    )
    x_test = pd.DataFrame(
        scaler.transform(x_test_raw),
        columns=numeric_features.columns,
        index=x_test_raw.index,
    )
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_raw)
    y_test = label_encoder.transform(y_test_raw)

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, models_dir / "scaler.joblib")
    joblib.dump(label_encoder, models_dir / "label_encoder.joblib")
    feature_names = numeric_features.columns.tolist()
    (models_dir / "feature_names.json").write_text(
        json.dumps(feature_names, indent=2),
        encoding="utf-8",
    )

    return ProcessedData(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_names,
        class_names=[str(name) for name in label_encoder.classes_],
        target_name=target_name,
    )


def preprocess_directory(
    data_dir: Path = DATA_DIR,
    target_column: str | None = None,
    models_dir: Path = MODELS_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
    max_rows: int | None = None,
    min_rows_per_class: int = DEFAULT_MIN_ROWS_PER_CLASS,
) -> ProcessedData:
    """Load and preprocess CSVs, optionally using a bounded stratified sample."""
    return preprocess_data(
        load_csvs(
            data_dir,
            target_column=target_column,
            max_rows=max_rows,
            random_state=random_state,
            min_rows_per_class=min_rows_per_class,
        ),
        target_column=target_column,
        models_dir=models_dir,
        test_size=test_size,
        random_state=random_state,
    )
