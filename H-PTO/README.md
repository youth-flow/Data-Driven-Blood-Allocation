# H-PTO

Hierarchical patient-level predict-then-optimize baseline for the real-data study.

The demand layer is a two-part model: a Bernoulli hurdle for whether a patient
receives blood and a shifted NB2 model for the positive amount. Correlated,
mean-zero day random intercepts are integrated by two-dimensional
Gauss--Hermite quadrature. Both bilinear interaction matrices are fixed at
zero; patient--patient information enters through permutation-invariant
leave-one-out summaries of the complete daily patient set.

The predictor uses 17 standardized patient features and 22 standardized
inventory-free row contexts (5 calendar, 9 leave-one-out set summaries, and 8
lagged operational variables). Opening inventory is used only by the common
replenishment decision and evaluation layer.
