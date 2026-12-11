| hypothesis   | metric          |   baseline |   variant |   diff |    p_value | conclusion   |
|:-------------|:----------------|-----------:|----------:|-------:|-----------:|:-------------|
| H1           | macro_f1        |     0.7709 |    0.8327 | 0.0618 |   0.000977 | not_rejected |
| H2           | macro_recall    |     0.8133 |    0.8222 | 0.0089 |   0.080078 | rejected     |
| H3           | minority_recall |     0.8276 |    0.8685 | 0.0409 |   0.000977 | rejected     |
| H4           | roc_auc_sle     |     0.7498 |    0.8518 | 0.102  | nan        | not_rejected |