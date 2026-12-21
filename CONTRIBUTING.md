# Contributing

Thanks for helping improve this research companion.

1. Fork the repository and create a focused branch, for example
   `feature/new-baseline`.
2. Install with `make setup` (CPU-only PyTorch plus the `dev` extras).
3. Run `make check` (ruff, mypy, pytest) and a short smoke training run before opening a pull request.
4. Explain the motivation, implementation, and any reproducibility impact in
   the pull request description.

Please do not commit generated checkpoints, private datasets, credentials, or
publisher-provided materials. For substantial algorithmic changes, include a
small test or an experiment note describing the expected behavior.
