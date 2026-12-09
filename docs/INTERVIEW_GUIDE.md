# Explain why the smaller model stays

Read experiment.py in this order:
- candidate constructs a fresh pipeline and, for Ridge models, an inner search.
- run applies identical outer train/test indices to all four candidates.
- The scaler sees only the current outer training data.
- The ledger records each outer result before summary statistics are formed.
- Pooled OOF RMSE and fold RMSE answer different questions.

The polynomial model's earlier 2.2% gain came from one 89-record holdout. Repeating the comparison does not make that earlier number false; it changes how much confidence I put in its generality. Explain why selecting a model on the new test scores and then reporting those same scores as independent confirmation would be misleading.
