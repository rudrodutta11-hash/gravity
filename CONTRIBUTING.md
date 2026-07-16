# Contributing

Football Gravity is an early-stage research project. Contributions that improve reproducibility, validation, provider adapters, and interpretability are welcome.

## Development setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Contribution guidelines

- Open an issue before making a material change to the mathematical definition.
- Keep acquisition code separate from the provider-independent Gravity engine.
- Do not commit raw tracking data, credentials, licensed video, or private provider exports.
- Preserve `is_detected` and confidence weighting in new tracking adapters.
- Keep Raw Gravity non-negative and Gravity Above Expectation separate.
- Treat excluded frames as not applicable, not zero.
- Add synthetic or sequence-based validation for behavioural changes.
- Do not tune weights solely to make player rankings look intuitive.
- Document any change that affects comparability with published results.

## Pull requests

Include:

1. a concise explanation of the problem;
2. the files and model components affected;
3. tests added or updated;
4. before/after output for reporting changes;
5. any data-license or reproducibility implications.

