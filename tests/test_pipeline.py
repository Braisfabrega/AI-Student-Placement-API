"""Pipeline and schema tests (Session 11) — 4 tests."""

import pytest
from pydantic import ValidationError

from app.pipeline import normalize_columns
from app.schemas import StudentPlacementInput


def test_normalize_columns_renames_and_encodes(sample_dataframe):
    """normalize_columns renames columns and encodes target/gender."""
    result = normalize_columns(sample_dataframe)

    assert "Student_ID" not in result.columns
    assert "age" in result.columns
    assert "target" in result.columns
    assert set(result["target"].unique()).issubset({0, 1})
    assert set(result["gender"].unique()).issubset({0, 1})


def test_normalize_columns_drops_metadata(sample_dataframe):
    """normalize_columns drops Student_ID metadata column."""
    result = normalize_columns(sample_dataframe)
    assert "Student_ID" not in result.columns


def test_schema_validation_valid(valid_student_data):
    """StudentPlacementInput accepts valid input without error."""
    model = StudentPlacementInput(**valid_student_data)
    assert model.age == valid_student_data["age"]


def test_schema_validation_invalid(valid_student_data):
    """StudentPlacementInput rejects out-of-range age with ValidationError."""
    bad_data = valid_student_data.copy()
    bad_data["age"] = 30
    with pytest.raises(ValidationError):
        StudentPlacementInput(**bad_data)
