"""Shared preprocessing utilities."""

import re

import numpy as np
import pandas as pd


def align_features(frame: pd.DataFrame, expected_features: list[str], fill_value=0) -> pd.DataFrame:
    return frame.reindex(columns=expected_features, fill_value=fill_value)


KIDNEY_CATEGORICAL_COLS = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]


def clean_kidney_frame(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    if "id" in cleaned.columns:
        cleaned = cleaned.drop("id", axis=1)
    cleaned.replace(r"^\s*\?+\s*$", pd.NA, regex=True, inplace=True)
    cleaned.replace(r"^\s*$", pd.NA, regex=True, inplace=True)
    cleaned = cleaned.astype(object).where(pd.notnull(cleaned), np.nan)
    for col in cleaned.columns:
        if col in KIDNEY_CATEGORICAL_COLS:
            mode = cleaned[col].mode()
            fill_value = mode.iloc[0] if not mode.empty and str(mode.iloc[0]).strip() else "normal"
            cleaned[col] = cleaned[col].fillna(fill_value)
        else:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            cleaned[col] = cleaned[col].fillna(cleaned[col].mean() if cleaned[col].notna().any() else 0)
    return cleaned


def encode_kidney_features(frame: pd.DataFrame, label_encoders: dict, categorical_cols: list[str]) -> pd.DataFrame:
    encoded = frame.copy()
    for col in categorical_cols:
        encoder = label_encoders[col]
        if encoded[col].mode().size > 0 and str(encoded[col].mode()[0]).strip():
            most_frequent = encoded[col].mode()[0]
        else:
            most_frequent = encoder.classes_[0]
        encoded[col] = encoded[col].fillna(most_frequent)
        encoded[col] = encoded[col].replace("", most_frequent)
        unseen = ~encoded[col].isin(encoder.classes_)
        if unseen.any():
            encoded.loc[unseen, col] = most_frequent
        encoded[col] = encoder.transform(encoded[col])
    return encoded


def encode_diabetes_features(
    frame: pd.DataFrame,
    gender_encoder,
    smoking_encoder,
    scaler,
    numeric_cols: list[str],
) -> pd.DataFrame:
    encoded = frame.copy()
    encoded["gender"] = encoded["gender"].apply(
        lambda value: value if value in gender_encoder.classes_ else gender_encoder.classes_[0]
    )
    encoded["smoking_history"] = encoded["smoking_history"].apply(
        lambda value: value if value in smoking_encoder.classes_ else smoking_encoder.classes_[0]
    )
    encoded["gender"] = gender_encoder.transform(encoded["gender"])
    encoded["smoking_history"] = smoking_encoder.transform(encoded["smoking_history"])
    encoded[numeric_cols] = scaler.transform(encoded[numeric_cols])
    return encoded
