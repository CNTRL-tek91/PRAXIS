"""
PRAXIS — Full-Scale Model Training
====================================
Trains the structured-only outcome predictor on the full 10K-patient
dataset and saves metrics + checkpoints.

Usage: python scripts/train_model.py
"""

import sys
import logging
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, classification_report,
    mean_absolute_error,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from praxis.models.structured_encoder import StructuredEncoder, StructuredDataCollator
from praxis.models.outcome_predictor import OutcomePredictor
from praxis.models.training import Trainer, compute_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def build_ehr_sequences(admissions, labs, vitals):
    """Convert raw labs + vitals into time-ordered sequences per admission."""
    FEATURE_NAMES = StructuredEncoder.DEFAULT_FEATURES
    feat_to_idx = {name: i for i, name in enumerate(FEATURE_NAMES)}

    # Pre-filter to known features
    labs_filtered = labs[labs["test_name"].isin(feat_to_idx)].copy()
    vitals_filtered = vitals[vitals["vital_name"].isin(feat_to_idx)].copy()

    admit_times = dict(zip(admissions["admission_id"], admissions["admit_time"]))
    targets = dict(zip(
        admissions["admission_id"],
        admissions[["mortality", "readmission_30d", "los_days"]].to_dict("records"),
    ))

    sequences = {}
    total = len(admissions)

    for i, adm_id in enumerate(admissions["admission_id"]):
        if (i + 1) % 5000 == 0:
            logger.info("  Building sequences: %d / %d", i + 1, total)

        records = []
        admit_time = admit_times[adm_id]

        # Labs for this admission
        adm_labs = labs_filtered[labs_filtered["admission_id"] == adm_id]
        for _, row in adm_labs.iterrows():
            hours = (row["chart_time"] - admit_time).total_seconds() / 3600
            records.append((hours, feat_to_idx[row["test_name"]], row["value"]))

        # Vitals for this admission
        adm_vitals = vitals_filtered[vitals_filtered["admission_id"] == adm_id]
        for _, row in adm_vitals.iterrows():
            hours = (row["chart_time"] - admit_time).total_seconds() / 3600
            records.append((hours, feat_to_idx[row["vital_name"]], row["value"]))

        if not records:
            continue

        records.sort(key=lambda x: x[0])
        records = records[:512]  # Truncate

        sequences[adm_id] = {
            "time_hours": torch.tensor([r[0] for r in records], dtype=torch.float32),
            "feature_ids": torch.tensor([r[1] for r in records], dtype=torch.long),
            "values": torch.tensor([r[2] for r in records], dtype=torch.float32),
            "targets": targets[adm_id],
        }

    return sequences


def train_baselines(features, train_ids, val_ids, test_ids):
    """Train tabular baselines (LR + GBM) for comparison."""
    id_target_cols = ["admission_id", "patient_id", "mortality", "readmission_30d", "los_days"]
    feat_cols = [c for c in features.columns if c not in id_target_cols]
    numeric_feats = [
        c for c in feat_cols
        if features[c].dtype in [np.float64, np.float32, np.int64, np.int32]
    ]

    X = features.set_index("admission_id")[numeric_feats].fillna(0)
    y = features.set_index("admission_id")["mortality"].astype(int)

    X_train = X.loc[X.index.isin(train_ids)]
    X_test = X.loc[X.index.isin(test_ids)]
    y_train = y.loc[y.index.isin(train_ids)]
    y_test = y.loc[y.index.isin(test_ids)]

    results = {}

    # Logistic Regression
    logger.info("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    lr.fit(X_train, y_train)
    lr_prob = lr.predict_proba(X_test)[:, 1]
    results["logistic_regression"] = {
        "auroc": round(roc_auc_score(y_test, lr_prob), 4),
        "auprc": round(average_precision_score(y_test, lr_prob), 4),
    }
    logger.info("  LR AUROC: %.4f | AUPRC: %.4f",
                results["logistic_regression"]["auroc"],
                results["logistic_regression"]["auprc"])

    # Gradient Boosting
    logger.info("Training Gradient Boosting...")
    gbm = GradientBoostingClassifier(n_estimators=200, max_depth=4, random_state=42)
    gbm.fit(X_train, y_train)
    gbm_prob = gbm.predict_proba(X_test)[:, 1]
    results["gradient_boosting"] = {
        "auroc": round(roc_auc_score(y_test, gbm_prob), 4),
        "auprc": round(average_precision_score(y_test, gbm_prob), 4),
    }
    logger.info("  GBM AUROC: %.4f | AUPRC: %.4f",
                results["gradient_boosting"]["auroc"],
                results["gradient_boosting"]["auprc"])

    return results, y_test, lr_prob, gbm_prob


def main():
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)
    if device.type == "cuda":
        logger.info("GPU: %s (%.1f GB)",
                     torch.cuda.get_device_name(0),
                     torch.cuda.get_device_properties(0).total_memory / 1e9)

    # ── Load Data ───────────────────────────────────────────────
    logger.info("Loading preprocessed data...")
    admissions = pd.read_parquet("data/processed/admissions.parquet")
    labs = pd.read_parquet("data/processed/labs.parquet")
    vitals = pd.read_parquet("data/processed/vitals.parquet")
    features = pd.read_parquet("data/features/features.parquet")
    logger.info("  Admissions: %d | Labs: %d | Vitals: %d",
                len(admissions), len(labs), len(vitals))

    # ── Build Sequences ─────────────────────────────────────────
    logger.info("Building EHR sequences...")
    sequences = build_ehr_sequences(admissions, labs, vitals)
    logger.info("  Built %d sequences", len(sequences))
    avg_len = np.mean([len(s["feature_ids"]) for s in sequences.values()])
    logger.info("  Avg sequence length: %.0f", avg_len)

    # ── Split ───────────────────────────────────────────────────
    adm_ids = list(sequences.keys())
    np.random.seed(42)
    np.random.shuffle(adm_ids)
    n = len(adm_ids)
    train_ids = adm_ids[:int(0.7 * n)]
    val_ids = adm_ids[int(0.7 * n):int(0.85 * n)]
    test_ids = adm_ids[int(0.85 * n):]
    logger.info("  Train: %d | Val: %d | Test: %d", len(train_ids), len(val_ids), len(test_ids))

    # ── Baselines ───────────────────────────────────────────────
    baseline_results, y_test_tab, lr_prob, gbm_prob = train_baselines(
        features, train_ids, val_ids, test_ids
    )

    # ── Deep Learning ───────────────────────────────────────────
    logger.info("Preparing data loaders...")
    collator = StructuredDataCollator(max_seq_len=512)
    train_data = [sequences[i] for i in train_ids]
    val_data = [sequences[i] for i in val_ids]
    test_data = [sequences[i] for i in test_ids]

    train_loader = DataLoader(train_data, batch_size=64, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False, collate_fn=collator)
    logger.info("  Train batches: %d | Val: %d | Test: %d",
                len(train_loader), len(val_loader), len(test_loader))

    # Build model
    model = OutcomePredictor(
        n_feature_types=len(StructuredEncoder.DEFAULT_FEATURES),
        d_model=128,
        fusion_dim=256,
        n_heads=4,
        n_encoder_layers=3,
        dropout=0.1,
        fusion_mode="structured_only",
    )
    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("  Parameters: %s total, %s trainable",
                f"{total_params:,}", f"{train_params:,}")

    # Train
    trainer = Trainer(
        model=model,
        device=str(device),
        checkpoint_dir="checkpoints/structured_only_full",
        use_wandb=False,
    )

    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        n_epochs=30,
        patience=8,
        grad_clip=1.0,
    )

    # ── Evaluate on Test ────────────────────────────────────────
    logger.info("Evaluating on test set...")
    model.eval()
    all_mort_probs, all_mort_labels = [], []
    all_readm_probs, all_readm_labels = [], []
    all_los_preds, all_los_labels = [], []

    with torch.no_grad():
        for batch in test_loader:
            # Move to device
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)
                elif isinstance(v, dict):
                    batch[k] = {kk: vv.to(device) if isinstance(vv, torch.Tensor) else vv
                               for kk, vv in v.items()}

            preds = model(
                feature_ids=batch["feature_ids"],
                values=batch["values"],
                time_hours=batch["time_hours"],
                struct_mask=batch.get("mask"),
            )

            all_mort_probs.extend(torch.sigmoid(preds["mortality_logit"]).cpu().numpy())
            all_mort_labels.extend(batch["targets"]["mortality"].cpu().numpy())
            all_readm_probs.extend(torch.sigmoid(preds["readmission_logit"]).cpu().numpy())
            all_readm_labels.extend(batch["targets"]["readmission_30d"].cpu().numpy())
            all_los_preds.extend(preds["los_pred"].cpu().numpy())
            all_los_labels.extend(batch["targets"]["los_days"].cpu().numpy())

    # Mortality metrics
    mort_probs = np.array(all_mort_probs)
    mort_labels = np.array(all_mort_labels)
    dl_mort_auroc = roc_auc_score(mort_labels, mort_probs)
    dl_mort_auprc = average_precision_score(mort_labels, mort_probs)

    # Readmission metrics
    readm_probs = np.array(all_readm_probs)
    readm_labels = np.array(all_readm_labels)
    dl_readm_auroc = roc_auc_score(readm_labels, readm_probs)
    dl_readm_auprc = average_precision_score(readm_labels, readm_probs)

    # LOS metrics
    los_preds = np.array(all_los_preds)
    los_labels = np.array(all_los_labels)
    dl_los_mae = mean_absolute_error(los_labels, los_preds)
    dl_los_rmse = np.sqrt(np.mean((los_labels - los_preds) ** 2))

    dl_results = {
        "mortality_auroc": round(dl_mort_auroc, 4),
        "mortality_auprc": round(dl_mort_auprc, 4),
        "readmission_auroc": round(dl_readm_auroc, 4),
        "readmission_auprc": round(dl_readm_auprc, 4),
        "los_mae": round(dl_los_mae, 2),
        "los_rmse": round(dl_los_rmse, 2),
    }

    # ── Summary ─────────────────────────────────────────────────
    elapsed = time.time() - t_start
    logger.info("")
    logger.info("=" * 60)
    logger.info("RESULTS SUMMARY")
    logger.info("=" * 60)
    logger.info("")
    logger.info("%-30s  %8s  %8s", "Model", "AUROC", "AUPRC")
    logger.info("-" * 50)
    logger.info("%-30s  %8.4f  %8.4f", "Logistic Regression",
                baseline_results["logistic_regression"]["auroc"],
                baseline_results["logistic_regression"]["auprc"])
    logger.info("%-30s  %8.4f  %8.4f", "Gradient Boosting",
                baseline_results["gradient_boosting"]["auroc"],
                baseline_results["gradient_boosting"]["auprc"])
    logger.info("%-30s  %8.4f  %8.4f", "Structured Transformer",
                dl_mort_auroc, dl_mort_auprc)
    logger.info("")
    logger.info("Readmission — AUROC: %.4f | AUPRC: %.4f", dl_readm_auroc, dl_readm_auprc)
    logger.info("LOS — MAE: %.2f days | RMSE: %.2f days", dl_los_mae, dl_los_rmse)
    logger.info("")
    logger.info("Training time: %.1f minutes", elapsed / 60)
    logger.info("Best val AUROC: %.4f", trainer.best_val_auroc)
    logger.info("Epochs trained: %d", len(history))

    # Save results
    results = {
        "baselines": baseline_results,
        "structured_transformer": dl_results,
        "training": {
            "epochs": len(history),
            "best_val_auroc": round(trainer.best_val_auroc, 4),
            "elapsed_minutes": round(elapsed / 60, 1),
            "device": str(device),
            "n_train": len(train_ids),
            "n_val": len(val_ids),
            "n_test": len(test_ids),
        },
        "history": history,
    }

    out_path = Path("results")
    out_path.mkdir(exist_ok=True)
    with open(out_path / "training_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved -> results/training_results.json")


if __name__ == "__main__":
    main()
