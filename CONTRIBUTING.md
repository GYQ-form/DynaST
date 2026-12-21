# Contributing to DynaST

Thank you for your interest in contributing to DynaST!

## Development Setup

```bash
git clone https://github.com/GYQ-form/DynaST.git
cd DynaST
pip install -e ".[dev,viz]"
pytest
```

## Guidelines

1. **Issues**: Please open a bug report or feature request using the issue
   templates before submitting large changes.
2. **Pull Requests**:
   - Keep PRs focused and include clear descriptions of the motivation and
     changes.
   - Add or update unit tests in `tests/` and verify `pytest` passes.
   - Follow existing type-hinting and NumPy-style docstring conventions.
3. **Documentation**: Build the docs locally with
   `sphinx-build -b html docs docs/_build/html` if you edit docstrings or
   guides.
4. **License**: By contributing, you agree that your contributions will be
   licensed under the MIT License.
