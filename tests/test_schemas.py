import pytest
from pydantic import ValidationError

from src.serving.schemas import BatchRequest, CustomerFeatures


def test_valid_record_parses(record):
    assert CustomerFeatures(**record).tenure == 5


def test_total_charges_optional(record):
    record.pop("TotalCharges")
    assert CustomerFeatures(**record).TotalCharges is None


def test_extra_fields_ignored(record):
    record["gender"] = "Female"            # excluded from the model by design
    assert not hasattr(CustomerFeatures(**record), "gender")


@pytest.mark.parametrize("field,value", [
    ("Contract", "Weekly"),                 # unknown category
    ("tenure", -1),                         # impossible value
    ("tenure", 500),                        # absurd value
    ("MonthlyCharges", float("nan")),       # NaN
    ("MonthlyCharges", float("inf")),       # inf
    ("MonthlyCharges", 0),                  # must be > 0
    ("TotalCharges", 1e9),                  # extreme outlier
    ("SeniorCitizen", 2),
])
def test_invalid_values_rejected(record, field, value):
    record[field] = value
    with pytest.raises(ValidationError):
        CustomerFeatures(**record)


def test_missing_required_field_rejected(record):
    record.pop("Contract")
    with pytest.raises(ValidationError):
        CustomerFeatures(**record)


def test_phone_consistency_enforced(record):
    record["PhoneService"] = "No"           # but MultipleLines == "No"
    with pytest.raises(ValidationError, match="No phone service"):
        CustomerFeatures(**record)


def test_internet_consistency_enforced(record):
    record["InternetService"] = "No"        # but add-ons are "No"/"Yes"
    with pytest.raises(ValidationError, match="No internet service"):
        CustomerFeatures(**record)


def test_batch_size_limits(record):
    with pytest.raises(ValidationError):
        BatchRequest(records=[])
    with pytest.raises(ValidationError):
        BatchRequest(records=[record] * 1001)
    assert len(BatchRequest(records=[record] * 3).records) == 3
