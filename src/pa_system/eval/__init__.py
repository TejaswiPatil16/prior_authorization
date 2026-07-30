"""
eval/  —  the evaluation harness (datasets, oracles, metrics)
------------------------------------------------------------
Deliberately separate from `agents/` and `rag/`. Nothing in this package is
imported by the pipeline at runtime; the pipeline must never be able to see its
own test oracle. Keeping that boundary physical (a different package, one-way
imports) is what stops the evaluation from quietly becoming self-fulfilling.

Contents:
  case_spec.py  - axis definitions + the INDEPENDENT ground-truth oracle
  dataset.py    - generate / write / load a labelled case dataset
"""
