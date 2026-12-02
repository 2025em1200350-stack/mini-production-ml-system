import copy

import pandas as pd
import pytest

from src import config

VALID = {
    "customerID": "TEST-0001", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 84.5, "TotalCharges": 420.0,
}


@pytest.fixture
def record():
    return copy.deepcopy(VALID)


@pytest.fixture(scope="session")
def test_frame():
    return pd.read_csv(config.DATA_PROCESSED / "test.csv")
