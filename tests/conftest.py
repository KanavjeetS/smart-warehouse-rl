import pytest
import torch


@pytest.fixture(autouse=True)
def _single_thread() -> None:
    # Small models on shared CI runners are faster (and more repeatable) single-threaded.
    torch.set_num_threads(1)
