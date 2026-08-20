"""Dataclass models mapping 1-to-1 with database tables.

Each model provides ``to_dict()`` for serialisation and ``from_row()``
for hydrating from a ``sqlite3.Row`` or tuple.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


# ═══════════════════════════════════════════════════════════════════════════
# Customer
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class Customer:
    """Maps to the ``customers`` table in the database."""

    customer_id: str
    customer_age: int
    gender: str
    region: str
    existing_policy_type: str
    policy_tenure_months: int
    premium_amount: float
    claim_history_count: int
    chronic_condition_flag: str
    family_size: int
    income_bracket: str
    digital_engagement_score: float
    hospital_visits_last_year: int
    wellness_program_enrolled: str
    payment_mode: str
    credit_score_band: str
    previous_cross_sell_attempts: int
    customer_satisfaction_score: float
    annual_income: float
    health_insurance_purchased: int = 0
    created_at: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_row(cls, row: Any) -> Customer:
        """Hydrate from a ``sqlite3.Row`` or dict-like object."""
        if hasattr(row, "keys"):
            return cls(**{k: row[k] for k in row.keys()})
        # Positional tuple fallback
        fields = [f.name for f in cls.__dataclass_fields__.values()]
        return cls(**dict(zip(fields, row)))


# ═══════════════════════════════════════════════════════════════════════════
# Prediction
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class Prediction:
    """Maps to the ``predictions`` table in the database."""

    customer_id: str
    conversion_probability: float
    conversion_prediction: int
    model_version: str
    source: str
    id: Optional[int] = None
    created_at: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_row(cls, row: Any) -> Prediction:
        """Hydrate from a ``sqlite3.Row`` or dict-like object."""
        if hasattr(row, "keys"):
            return cls(**{k: row[k] for k in row.keys() if k in cls.__dataclass_fields__})
        fields = [f.name for f in cls.__dataclass_fields__.values()]
        return cls(**dict(zip(fields, row)))


# ═══════════════════════════════════════════════════════════════════════════
# ModelMetadata
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class ModelMetadata:
    """Maps to the ``model_metadata`` table in the database."""

    model_version: str
    auc_roc: float
    accuracy: float
    precision_score: float
    recall: float
    f1_score: float
    top_features: str          # JSON-encoded list of feature names
    trained_at: str
    notes: str = ""
    id: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_row(cls, row: Any) -> ModelMetadata:
        """Hydrate from a ``sqlite3.Row`` or dict-like object."""
        if hasattr(row, "keys"):
            return cls(**{k: row[k] for k in row.keys() if k in cls.__dataclass_fields__})
        fields = [f.name for f in cls.__dataclass_fields__.values()]
        return cls(**dict(zip(fields, row)))
