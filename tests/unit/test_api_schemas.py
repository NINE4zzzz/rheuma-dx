"""Tests for the Pydantic API contracts."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.api.schemas import BatchInput, PatientInput


def test_valid_patient(toy_patient) -> None:
    patient = PatientInput(**toy_patient)
    assert patient.age == 45
    assert patient.gender == "Female"


def test_minimal_patient_allows_missing_labs() -> None:
    patient = PatientInput(age=30, gender="Male")
    assert patient.esr is None
    assert patient.ana is None


@pytest.mark.parametrize("age", [5, 17, 101, 200])
def test_age_out_of_range(toy_patient, age: int) -> None:
    with pytest.raises(ValidationError):
        PatientInput(**{**toy_patient, "age": age})


def test_extra_fields_forbidden(toy_patient) -> None:
    with pytest.raises(ValidationError):
        PatientInput(**toy_patient, favourite_colour="blue")


def test_invalid_binary_literal(toy_patient) -> None:
    with pytest.raises(ValidationError):
        PatientInput(**{**toy_patient, "hla_b27": "Maybe"})


def test_negative_lab_rejected(toy_patient) -> None:
    with pytest.raises(ValidationError):
        PatientInput(**{**toy_patient, "crp": -1})


def test_batch_limits(toy_patient) -> None:
    with pytest.raises(ValidationError):
        BatchInput(patients=[])
    with pytest.raises(ValidationError):
        BatchInput(patients=[toy_patient] * 101)
    assert len(BatchInput(patients=[toy_patient, toy_patient]).patients) == 2
