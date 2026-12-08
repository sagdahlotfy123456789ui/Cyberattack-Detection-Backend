"""Loads the trained pipeline once and exposes predict / explain helpers."""
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
BENIGN_LABEL = "BENIGN"
MAX_MISSING_RATIO = 0.5  # reject requests that miss more than half of the features


class ModelService:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model = joblib.load(model_dir / "xgb_best_model.joblib")
        self.label_encoder = joblib.load(model_dir / "label_encoder.joblib")
        self.metadata = json.loads((model_dir / "model_metadata.json").read_text(encoding="utf-8"))

        self.features: List[str] = list(self.model.feature_names_in_)
        self.classes: List[str] = list(self.label_encoder.classes_)

        # Fail loudly at startup if the files do not belong together
        if self.features != self.metadata["selected_features"]:
            raise RuntimeError("Model features do not match model_metadata.json")
        if self.classes != self.metadata["classes"]:
            raise RuntimeError("Label encoder classes do not match model_metadata.json")

        self.preprocessor = self.model[:-1]
        self.classifier = self.model.steps[-1][1]
        self._explainer = None  # built lazily (shap import + init is slow)

    # ---------- input handling ----------
    def to_frame(self, rows: List[Dict[str, Optional[float]]]) -> pd.DataFrame:
        unknown = set().union(*(r.keys() for r in rows)) - set(self.features)
        if unknown:
            raise ValueError(f"Unknown features: {sorted(unknown)[:10]}")
        df = pd.DataFrame(rows).reindex(columns=self.features).astype(float)
        return df.replace([np.inf, -np.inf], np.nan)

    def check_missing(self, df: pd.DataFrame) -> None:
        worst = df.isna().mean(axis=1).max()
        if worst > MAX_MISSING_RATIO:
            raise ValueError(
                f"Too many missing features (>{int(MAX_MISSING_RATIO * 100)}%). "
                f"Send at least {int(len(self.features) * (1 - MAX_MISSING_RATIO))} of "
                f"the {len(self.features)} features."
            )

    # ---------- prediction ----------
    def predict_frame(self, df: pd.DataFrame, top_n: int = 3) -> List[dict]:
        proba = self.model.predict_proba(df)
        out = []
        for i, p in enumerate(proba):
            idx = int(np.argmax(p))
            label = self.classes[idx]
            order = np.argsort(p)[::-1][:top_n]
            out.append(
                {
                    "prediction": label,
                    "is_attack": label != BENIGN_LABEL,
                    "confidence_percentage": round(float(p[idx]) * 100, 2),
                    "top_probabilities": [
                        {"label": self.classes[j], "probability_percentage": round(float(p[j]) * 100, 2)}
                        for j in order
                    ],
                    "missing_features": [f for f in self.features if pd.isna(df.iloc[i][f])],
                    "_pred_idx": idx,
                }
            )
        return out

    # ---------- explanation ----------
    @property
    def explainer(self):
        if self._explainer is None:
            import shap  # imported here so the API still starts without shap

            self._explainer = shap.TreeExplainer(self.classifier)
        return self._explainer

    def explain_row(self, df_row: pd.DataFrame, pred_idx: int, pred_label: str, top_k: int) -> List[dict]:
        X = self.preprocessor.transform(df_row)
        sv = self.explainer.shap_values(X)
        if isinstance(sv, list):          # old shap: list of (n, f) per class
            row = sv[pred_idx][0]
        elif np.ndim(sv) == 3:            # new shap: (n, f, classes)
            row = sv[0, :, pred_idx]
        else:
            row = sv[0]

        reasons = []
        for j in np.argsort(np.abs(row))[::-1][:top_k]:
            impact = float(row[j])
            if pred_label == BENIGN_LABEL:
                effect = "Supports normal traffic" if impact > 0 else "Deviates from normal traffic"
            else:
                effect = f"Increases {pred_label} risk" if impact > 0 else f"Decreases {pred_label} risk"
            reasons.append(
                {
                    "feature": self.features[j],
                    "value": round(float(X[0, j]), 4),
                    "shap_impact": round(impact, 4),
                    "effect": effect,
                }
            )
        return reasons
