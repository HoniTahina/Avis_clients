"""
Contrat d'entrée / sortie de l'API (Pydantic) — Jour 4, activité 4.2.

La validation est faite ICI, avant toute prédiction : types, bornes, valeurs autorisées.
Une requête invalide reçoit une réponse 422 détaillée au lieu d'une prédiction absurde.
"""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# TODO 4.2.a — Déclarer le contrat d'entrée : types, bornes (Field(ge=..., le=...)), valeurs autorisées (Literal),
#              extra="forbid" (champ inconnu refusé) et un exemple (json_schema_extra).


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid",json_schema_extra={"exemple":
    {"text":"Great product,fast delivery!"}})
    text: str=Field(min_length=3,max_length=5000)
    @field_validator("text")
    @classmethod
    def pas_vide(cls,v:str) -> str:
        if not v.strip():
            raise ValueError("Le texte ne peut pasêtre vide ")
        return v


class PredictionOutput(BaseModel):
    """Réponse de POST /predict (fournie)."""
    sentiment: Literal["positive", "negative"]
    positive_probability: float
    model_version: str
    warnings: list[str] = []
