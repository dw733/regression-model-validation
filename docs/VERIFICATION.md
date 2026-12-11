# Verification

Checked on December 11, 2026 with Python 3.12.

## Automated tests

`python -m unittest -v`: **2 tests passed**.

## Run and interaction checks

- python experiment.py: completed the three-seed, fifteen-outer-fold regression comparison.
- JavaScript DOM check: repeat and model filters show the expected experiment rows.

Interface interactions were checked with a JavaScript DOM runtime against the actual pages and running APIs. This checks controls and application logic; it does not establish native browser layout or rendering.
