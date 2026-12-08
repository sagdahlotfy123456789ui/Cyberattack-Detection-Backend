from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class ClassProbability(BaseModel):
    label: str
    probability_percentage: float


class Reason(BaseModel):
    feature: str
    value: Optional[float] = Field(None, description="Feature value after median imputation")
    shap_impact: float
    effect: str


class PredictionResponse(BaseModel):
    prediction: str
    is_attack: bool
    confidence_percentage: float
    top_probabilities: List[ClassProbability]
    missing_features: List[str] = Field(
        default_factory=list,
        description="Features not sent in the request (filled by the median imputer)",
    )
    top_reasons: Optional[List[Reason]] = Field(
        None, description="Top SHAP contributions (only on /predict/explain)"
    )


class BatchRequest(BaseModel):
    flows: List[Dict[str, Optional[float]]] = Field(..., min_length=1)


class BatchItem(BaseModel):
    index: int
    prediction: str
    is_attack: bool
    confidence_percentage: float


class BatchResponse(BaseModel):
    total: int
    attacks: int
    benign: int
    counts_by_class: Dict[str, int]
    results: List[BatchItem]


class ModelInfo(BaseModel):
    model_name: str
    n_features: int
    classes: List[str]
    val_metrics: dict
    test_metrics: dict
