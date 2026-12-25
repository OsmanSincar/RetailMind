"""Classify the original artifact-dependent tests without changing their assertions."""
import pytest

REAL_DATA_MODULES = {"test_data_contract.py", "test_mining_contract.py", "test_dashboard.py"}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.path.name in REAL_DATA_MODULES:
            item.add_marker(pytest.mark.real_data)
