# EC-MoPE-DGP

`EC-MoPE-DGP` is the empirically calibrated pretraining generator. It is not
the controlled MDCEV ground truth used by the synthetic performance study.

The generator has two independent layers:

1. `HierarchicalEmpiricalMarginal` resamples the frozen training-period day
   context and complete visible-patient blocks. It never serializes raw rows,
   dates, identifiers, or free text.
2. Three already-fitted PTO experts (`L-PTO`, `NN-PTO`, `Set-PTO`) supply the
   conditional demand distributions. Their parameters remain frozen. Only a
   constant three-way Softmax gate is fitted by maximum likelihood; the equal
   weight gate is retained as a zero-parameter comparison.

```text
EC-MoPE-DGP/
  configs/default.yaml
  src/ec_mope_dgp/
    marginal.py
    experts.py
    gate.py
    generator.py
    cli.py
  scripts/generate.py
  tests/test_ec_mope_dgp.py
```

`generate.py plan` validates and prints the frozen protocol. `fit-gate` fits
the two free gate logits from a local `days x 3` log-density array. Full data
generation is exposed by the Python API because the three frozen expert
objects must be supplied explicitly; no model is silently refitted.
