"""
ml/lithofacies_classification.py

Digital Oilfield Platform — Capstone extension
Classification module: predict Lithofacies from well-log curves.

Two models are trained and compared: Random Forest and Logistic Regression.
Whichever wins on the metrics below is saved as the production model.

--------------------------------------------------------------------------
Data source — UPDATED for the real Volve North Sea data swap
--------------------------------------------------------------------------
The DEFAULT source is now the real Volve CPI (composite petrophysical
interpretation) logs for well 15/9-19 and its sidetracks A/BT2/SR —
Volove Data North Sea/LAS/15_9-19_{A,BT2,SR}_CPI.las. Ground-truth labels
come from the real, operator-interpreted SAND_FLAG/CARB_FLAG/COAL_FLAG
columns in those files (the same relabeling dashboard/data_access.py's
load_lithofacies() does directly, with no model at all, for the LAS
Viewer tab). This script goes a step further than that direct relabeling:
it trains an actual classifier — VSH/PHIF/SW/KLOGH (the curve set common
to all 3 sidetracks) as features, the flag-derived facies as target — so
there IS a genuine "predict lithofacies from logs" ML exercise on real
data, evaluated with a proper held-out-well split (3 real wells: 2 for
training, 1 held out entirely for testing).

The dashboard's LAS Viewer tab does NOT use this model's predictions —
it shows the direct flag-derived labels (real interpretation, not a
prediction) via data_access.load_lithofacies(). This script's output
(lithofacies_best_model.pkl, lithofacies_model_comparison.csv) is for
the ML exercise itself / further evaluation, not currently wired into
the dashboard.

--------------------------------------------------------------------------
Older sources — kept for reference, not the default anymore
--------------------------------------------------------------------------
Two earlier iterations of this script are kept below, functions unchanged:

1. `label_lithofacies_ruleset` — the original version, no ground-truth
   data at all, rule-based proxy labels from GR/RHOB/resistivity cutoffs
   on a single synthetic well (N-01.las). Trivial "100% accuracy" problem
   (label is a deterministic function of the input features).

2. `load_labeled_dataset` / `welllogs_for_orange.csv` — real, independent
   ground-truth labels (SHALE/SAND), but across the SYNTHETIC Nefertari/
   Rashida wells (NFR-01..NFR-06) from before the Volve data swap, not
   real field data. Still useful as a second, larger (6-well, 6,002-row)
   labeled dataset for comparison — pass source="nfr_synthetic" to main().
--------------------------------------------------------------------------
"""

import warnings
from pathlib import Path

import joblib
import lasio
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

HERE = Path(__file__).parent
PROJECT_ROOT = HERE.parent
OUT_DIR = HERE / "output"
OUT_DIR.mkdir(exist_ok=True)

VOLVE_LAS_DIR = PROJECT_ROOT / "Volove Data North Sea" / "LAS"
VOLVE_CPI_FILES = {
    "15/9-19 A": "15_9-19_A_CPI.las",
    "15/9-19 BT2": "15_9-19_BT2_CPI.las",
    "15/9-19 SR": "15_9-19_SR_CPI.las",
}

# The curve set common to all 3 real Volve sidetracks (verified — some
# curves like GRMAX/GRMIN or KLOGV only exist in 1-2 of the 3 files).
VOLVE_FEATURE_COLS = ["VSH", "PHIF", "SW", "LOG_KLOGH"]

# Legacy (synthetic Nefertari/Rashida) feature set — GR/RHOB/NPHI/DRHO/
# RES_DEEP don't exist in the real Volve CPI logs at all.
NFR_FEATURE_COLS = ["GR", "RHOB", "NPHI", "DRHO", "RES_DEEP", "LOG_RES_DEEP"]


def load_volve_cpi_dataset() -> pd.DataFrame:
    """Real Volve CPI logs for 15/9-19 A/BT2/SR, concatenated, with
    Lithofacies derived from the real SAND_FLAG/CARB_FLAG/COAL_FLAG
    interpretation flags — same derivation as build_volve_data.py's
    lithofacies_volve.csv, reproduced here so this script is
    self-contained and reusable independent of that one-off build."""
    frames = []
    for well_id, fname in VOLVE_CPI_FILES.items():
        las = lasio.read(str(VOLVE_LAS_DIR / fname))
        df = las.df().reset_index()
        df = df.rename(columns={df.columns[0]: "DEPT"})
        df["well_id"] = well_id

        def label(row):
            if row.get("COAL_FLAG") == 1:
                return "Coal"
            if row.get("CARB_FLAG") == 1:
                return "Carbonate"
            if row.get("SAND_FLAG") == 1:
                return "Sand"
            return "Shale"

        df["Lithofacies"] = df.apply(label, axis=1)
        frames.append(df)
    return pd.concat(frames, ignore_index=True, sort=False)


def load_labeled_dataset(path: str = "welllogs_for_orange.csv") -> pd.DataFrame:
    """SYNTHETIC (Nefertari/Rashida) — real independent ground-truth
    labels, but not real field data. Kept for comparison; no longer the
    default. See module docstring."""
    df = pd.read_csv(HERE / path)
    df = df.rename(columns={"WELL": "well_id", "DEPTH_FT": "DEPT", "LITHOFACIES": "Lithofacies"})
    df["Lithofacies"] = df["Lithofacies"].str.title()  # SHALE -> Shale, SAND -> Sand
    return df


def load_las(path: str) -> pd.DataFrame:
    """Kept for the LAS Viewer tab / ad hoc single-well use — no labels."""
    las = lasio.read(path)
    df = las.df().reset_index()
    df = df.rename(columns={df.columns[0]: "DEPT"})
    df["well_id"] = str(las.well.WELL.value) if "WELL" in las.well else Path(path).stem
    return df


def label_lithofacies_ruleset(df: pd.DataFrame) -> pd.Series:
    """
    LEGACY fallback (synthetic single-well N-01.las), used only if no
    labeled file is available at all.

    Rule-based proxy facies label from standard petrophysical cutoffs:
      Shale            : GR >= 100 API
      Tight / cemented  : GR < 100 and RHOB >= 2.60 g/cc
      Hydrocarbon sand  : GR < 100, RHOB < 2.60, RES_DEEP >= 10 ohm-m
      Wet sand          : GR < 100, RHOB < 2.60, RES_DEEP < 10 ohm-m

    Because the label is a deterministic function of the same features used
    to train, any model will approach 100% accuracy on this — that result
    demonstrates the model can recover a rule, not that it generalizes.
    """
    gr, rhob, res = df["GR"], df["RHOB"], df["RES_DEEP"]
    label = pd.Series("Wet_Sand", index=df.index)
    label[(gr < 100) & (rhob < 2.60) & (res >= 10)] = "Hydrocarbon_Sand"
    label[(gr < 100) & (rhob >= 2.60)] = "Tight_Cemented"
    label[gr >= 100] = "Shale"
    return label


def engineer_features(df: pd.DataFrame, source: str = "volve") -> pd.DataFrame:
    df = df.copy()
    if source == "volve":
        # KLOGH (permeability) is typically log-distributed — same rationale
        # as the legacy LOG_RES_DEEP transform below, applied to the real
        # curve this dataset actually has.
        df["LOG_KLOGH"] = np.log10(df["KLOGH"].clip(lower=0.001))
    else:
        df["LOG_RES_DEEP"] = np.log10(df["RES_DEEP"].clip(lower=0.01))
    return df


def train_and_compare(df: pd.DataFrame, feature_cols: list, test_size: float = 0.25,
                       random_state: int = 42, group_col: str = None, min_groups_for_split: int = 2):
    df = df.dropna(subset=feature_cols + ["Lithofacies"])
    X = df[feature_cols]
    y_raw = df["Lithofacies"]

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    # Depth samples within a well are spatially correlated, so a plain random
    # split leaks information (adjacent depths in train and test). When a
    # well_id column is available, split by WELL instead — some wells fully
    # in train, others fully in test. This is the harder, more honest test.
    # min_groups_for_split defaults to 2 (was hardcoded at >=4 wells) so this
    # also engages on the real Volve dataset's 3 wells, not just a larger
    # synthetic set.
    if group_col and group_col in df.columns and df[group_col].nunique() >= min_groups_for_split:
        wells = df[group_col].unique()
        rng = np.random.RandomState(random_state)
        rng.shuffle(wells)
        n_test_wells = max(1, int(round(len(wells) * test_size)))
        n_test_wells = min(n_test_wells, len(wells) - 1)  # always leave >=1 well to train on
        test_wells = set(wells[:n_test_wells])
        test_mask = df[group_col].isin(test_wells)
        X_train, X_test = X[~test_mask], X[test_mask]
        y_train, y_test = y[~test_mask], y[test_mask]
        split_desc = f"by well ({sorted(test_wells)} held out entirely for testing)"
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        split_desc = "random row split (stratified)"

    print(f"Split method: {split_desc}")
    print(f"Train rows: {len(X_train)}, Test rows: {len(X_test)}")

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=5,
            class_weight="balanced", random_state=random_state,
        ),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=2000, class_weight="balanced",
                random_state=random_state,
            )),
        ]),
    }

    results = []
    fitted = {}
    for name, model in models.items():
        # A held-out well can legitimately be missing a rare class entirely
        # (e.g. Coal is 28 of 13,183 real samples, all in one sidetrack) —
        # guard the AUC calc rather than let a single missing class crash
        # the whole comparison.
        classes_in_train = set(np.unique(y_train))
        if len(classes_in_train) < 2:
            print(f"Skipping {name}: only one class present in the training split.")
            continue

        model.fit(X_train, y_train)
        fitted[name] = model
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        f1_weighted = f1_score(y_test, y_pred, average="weighted")
        try:
            if len(le.classes_) == 2:
                y_proba = model.predict_proba(X_test)[:, 1]
                auc = roc_auc_score(y_test, y_proba)
            else:
                y_proba = model.predict_proba(X_test)
                auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro", labels=list(range(len(le.classes_))))
        except ValueError:
            auc = float("nan")

        results.append({
            "model": name, "accuracy": acc, "f1_macro": f1_macro,
            "f1_weighted": f1_weighted, "roc_auc": auc,
        })
        print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
        print(classification_report(y_test, y_pred, labels=list(range(len(le.classes_))),
                                     target_names=le.classes_, zero_division=0))

    results_df = pd.DataFrame(results).sort_values("f1_macro", ascending=False)
    best_name = results_df.iloc[0]["model"]
    best_model = fitted[best_name]

    return results_df, best_name, best_model, le, (X_test, y_test)


def main(source: str = "volve"):
    """source="volve" (default): real Volve CPI logs (15/9-19 A/BT2/SR).
    source="nfr_synthetic": the older synthetic Nefertari/Rashida labeled
    dataset. source="rule_based_legacy": the original single-well
    rule-based proxy (only used if nothing else is available)."""

    if source == "volve" and VOLVE_LAS_DIR.exists():
        print(f"Loading real Volve CPI logs from {VOLVE_LAS_DIR} ...")
        raw = load_volve_cpi_dataset()
        raw = engineer_features(raw, source="volve")
        feature_cols = VOLVE_FEATURE_COLS
        group_col = "well_id"
    elif source == "nfr_synthetic" and (HERE / "welllogs_for_orange.csv").exists():
        print("Loading SYNTHETIC Nefertari/Rashida ground-truth labels from welllogs_for_orange.csv ...")
        raw = load_labeled_dataset("welllogs_for_orange.csv")
        raw = engineer_features(raw, source="nfr_synthetic")
        feature_cols = NFR_FEATURE_COLS
        group_col = "well_id"
    else:
        print("No labeled dataset found — falling back to rule-based proxy labels on N-01.las")
        raw = load_las(str(HERE / "N-01.las"))
        raw = engineer_features(raw, source="nfr_synthetic")
        raw["Lithofacies"] = label_lithofacies_ruleset(raw)
        feature_cols = NFR_FEATURE_COLS
        group_col = None

    print(f"\n{len(raw)} depth samples loaded across {raw['well_id'].nunique()} well(s): "
          f"{sorted(raw['well_id'].unique())}")
    print("\nFacies class distribution:")
    print(raw["Lithofacies"].value_counts())

    results_df, best_name, best_model, le, (X_test, y_test) = train_and_compare(
        raw, feature_cols=feature_cols, group_col=group_col)

    print(f"\n{'=' * 60}\nMODEL COMPARISON\n{'=' * 60}")
    print(results_df.to_string(index=False))
    print(f"\n>>> Best model (by macro F1): {best_name}")

    # Persist artifacts
    suffix = "" if source == "volve" else f"_{source}"
    results_df.to_csv(OUT_DIR / f"lithofacies_model_comparison{suffix}.csv", index=False)
    joblib.dump({"model": best_model, "label_encoder": le, "features": feature_cols, "source": source},
                OUT_DIR / f"lithofacies_best_model{suffix}.pkl")

    # Score every row (not just the test split).
    scoreable = raw.dropna(subset=feature_cols).copy()
    scoreable["Lithofacies_Predicted"] = le.inverse_transform(best_model.predict(scoreable[feature_cols]))
    if source == "volve":
        # dashboard/data_access.py's load_lithofacies() reads
        # ml/output/lithofacies_labeled_log.csv directly — that file holds
        # the real flag-derived labels (Lithofacies column), not this
        # model's predictions. Don't overwrite it; write the scored
        # comparison to its own file instead.
        scoreable.to_csv(OUT_DIR / "lithofacies_labeled_log_with_predictions.csv", index=False)
    else:
        scoreable.to_csv(OUT_DIR / f"lithofacies_labeled_log{suffix}.csv", index=False)

    print(f"\nArtifacts written to: {OUT_DIR}/")
    print(f"  - lithofacies_model_comparison{suffix}.csv")
    print(f"  - lithofacies_best_model{suffix}.pkl   (model + label encoder + feature list)")

    return results_df, best_model


if __name__ == "__main__":
    main()
