#iLightgbm en xgboost toevoegen voor
import pandas as pd
import lightgbm as lgb
import xgboost as xgb

EXCLUDE_COLS = {"isic_id", "patient_id", "target"}

#hier pak je alleen kolommen die in beide datasets voorkomen en die niet in EXCLUDE_COLS staan.
def get_feature_columns(train_df, test_df=None):
    """Kies veilige invoerkolommen (geen ID's, target of kolommen die ontbreken in test)."""
    if test_df is not None:
        cols = [c for c in train_df.columns if c in test_df.columns and c not in EXCLUDE_COLS]
        if cols:
            return cols
    return [c for c in train_df.columns if c not in EXCLUDE_COLS]

#hier maak je de features klaar voor LightGBM en XGBoost
# tekstkolommen om zetten naar category type.
def prepare_features(train_df, other_df, feature_cols):
    """Maak invoertabellen klaar voor LightGBM en XGBoost (tekstkolommen -> category)."""
    X_train = train_df[feature_cols].copy()
    X_other = other_df[feature_cols].copy()

    for col in X_train.select_dtypes(include=["object", "string"]).columns:
        X_train[col] = X_train[col].astype("category")
        X_other[col] = pd.Categorical(X_other[col], categories=X_train[col].cat.categories)

    return X_train, X_other

#hier train je een LightGBM model en geef je het model en de validatie kansen terug.
def train_lgbm(X_train, y_train, X_val, y_val, seed=42):
    """Train een LightGBM-model en geef (model, validatie-kansen) terug."""
    model = lgb.LGBMClassifier(
        objective="binary",
        metric="auc",
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=seed,
        verbosity=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    val_probs = model.predict_proba(X_val)[:, 1]
    return model, val_probs

def train_xgb(X_train, y_train, X_val, y_val, seed=42):
    """Train een XGBoost-model en geef (model, validatie-kansen) terug."""
    n_pos = max(1, int((y_train == 1).sum()))
    n_neg = int((y_train == 0).sum())

    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        n_estimators=500,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=n_neg / n_pos,
        enable_categorical=True,
        early_stopping_rounds=50,
        random_state=seed,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    val_probs = model.predict_proba(X_val)[:, 1]
    return model, val_probs


import argparse
from pathlib import Path
from dataset import read_metadata, split_metadata
from metrics import partial_auc


def rank_blend(probs_list, weights=None):
    """Combineer meerdere modellen via hun percentiel-rang (ideaal voor pAUC)."""
    weights = weights or [1.0] * len(probs_list)
    total = sum(w * pd.Series(p).rank(pct=True).to_numpy() for w, p in zip(weights, probs_list))
    return total / sum(weights)

def add_patient_features(df, base_cols):
    """Voeg 'ugly duckling'-kenmerken per patiënt toe (afwijking t.o.v. andere vlekken van dezelfde patiënt)."""
    if "patient_id" not in df.columns:
        return df

    grouped = df.groupby("patient_id")
    new_cols = {"patient_lesion_count": grouped["isic_id"].transform("count")}
    num_cols = [c for c in base_cols if pd.api.types.is_numeric_dtype(df[c])]

    for col in num_cols:
        mean = grouped[col].transform("mean")
        std = grouped[col].transform("std").fillna(0)
        new_cols[f"{col}_patient_z"] = (df[col] - mean) / (std + 1e-5)

    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)




def main():
    parser = argparse.ArgumentParser(description="LightGBM + XGBoost op ISIC-metadata")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_meta = read_metadata(args.data_dir / "train-metadata.csv", training=True)
    test_meta = read_metadata(args.data_dir / "test-metadata.csv", training=False)
    train_df, val_df = split_metadata(train_meta, seed=args.seed)

    base_cols = get_feature_columns(train_df, test_meta)
    train_df = add_patient_features(train_df, base_cols)
    val_df = add_patient_features(val_df, base_cols)
    test_meta = add_patient_features(test_meta, base_cols)
    cols = base_cols + [c for c in train_df.columns if c.endswith("_patient_z") or c == "patient_lesion_count"]
    
    X_train, X_val = prepare_features(train_df, val_df, cols)
    y_train, y_val = train_df["target"], val_df["target"]

    lgb_model, p_lgb = train_lgbm(X_train, y_train, X_val, y_val, seed=args.seed)
    xgb_model, p_xgb = train_xgb(X_train, y_train, X_val, y_val, seed=args.seed)
    p_ens = rank_blend([p_lgb, p_xgb])

    print(f"Kenmerken: {len(cols)} | Val pAUC -> LGBM: {partial_auc(y_val, p_lgb):.4f} | XGB: {partial_auc(y_val, p_xgb):.4f} | Ensemble: {partial_auc(y_val, p_ens):.4f}")

    if all(c in test_meta.columns for c in cols):
        _, X_test = prepare_features(train_df, test_meta, cols)
        t_ens = rank_blend([lgb_model.predict_proba(X_test)[:, 1], xgb_model.predict_proba(X_test)[:, 1]])
        args.output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"isic_id": test_meta["isic_id"], "target": t_ens}).to_csv(args.output_dir / "submission_tabular.csv", index=False)
        print(f"submission_tabular.csv geschreven: {len(test_meta)} rijen")


if __name__ == "__main__":
    main()