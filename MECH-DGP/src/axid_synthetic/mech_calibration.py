"""Empirical calibration for the MDCEV-Based Empirically Calibrated Hierarchical DGP.

Only aggregate/fitted state is serialized.  The module never writes source rows,
free text, dates, or patient identifiers into a calibration artifact.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm, rankdata, truncnorm
from sklearn.mixture import GaussianMixture


NAME = "MDCEV-Based Empirically Calibrated Hierarchical DGP"
SHORT_NAME = "MECH-DGP"

PATIENT_FEATURES = [
    "delta",
    "request_use",
    "request_reserve",
    "hb",
    "hct",
    "age",
    "alt",
    "diagnosis_bleeding_trauma",
    "diagnosis_hematologic",
    "diagnosis_tumor",
    "prior_transfusion_exposure",
    "surgery_tumor_organ_resection",
    "surgery_other",
    "purpose_surgery_reserve",
    "purpose_emergency",
    "department_hematology",
    "department_high_acuity",
]
CALENDAR_FEATURES = ["dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend"]
SUMMARY_FEATURES = [
    "n_orders",
    "hb_mean",
    "hb_p10",
    "hct_mean",
    "hct_p10",
    "request_use_sum",
    "request_use_p90",
    "request_reserve_sum",
    "request_reserve_p90",
]
HISTORY_FEATURES = [
    "past_D_lag1",
    "past_D_roll7_mean",
    "past_D_roll7_std",
    "past_D_lag7",
    "past_D_new_lag1",
    "past_D_new_roll7_mean",
    "past_new_applications_count_lag1",
    "past_new_applications_count_roll7_mean",
]
DAY_OPERATIONAL_FEATURES = [*CALENDAR_FEATURES, *SUMMARY_FEATURES, *HISTORY_FEATURES]
DAY_FEATURES = [*DAY_OPERATIONAL_FEATURES, "It"]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _finite(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    values = frame[columns].to_numpy(float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"Non-finite calibration values in {columns}")
    return values


def _safe_std(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, float).std(axis=0, ddof=0)
    return np.where(np.isfinite(result) & (result > 1e-12), result, 1.0)


def _small_correlated_standard_normals(
    rng: np.random.Generator,
    correlation: np.ndarray,
    size: int,
) -> np.ndarray:
    """Draw a small correlated standard-normal sample without BLAS/LAPACK.

    This inference helper deliberately uses scalar Cholesky recurrences and
    column-wise elementwise additions.  In the Windows attention environment,
    entering NumPy's BLAS-backed multivariate-normal path after PyTorch has
    loaded a second OpenMP runtime can terminate the process.  The patient
    generator only needs dimensions two and five, for which this direct
    implementation is both inexpensive and distributionally exact.
    """

    matrix = np.asarray(correlation, dtype=float)
    size = int(size)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or not 1 <= matrix.shape[0] <= 8
        or size < 0
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Expected a finite small square correlation matrix and nonnegative size")
    dimension = matrix.shape[0]
    tolerance = 1e-10
    for row in range(dimension):
        if abs(float(matrix[row, row]) - 1.0) > tolerance:
            raise ValueError("Correlation matrices must have unit diagonal")
        for column in range(row):
            if abs(float(matrix[row, column]) - float(matrix[column, row])) > tolerance:
                raise ValueError("Correlation matrices must be symmetric")

    factor = np.zeros((dimension, dimension), dtype=float)
    for row in range(dimension):
        for column in range(row + 1):
            subtotal = 0.0
            for previous in range(column):
                subtotal += float(factor[row, previous]) * float(factor[column, previous])
            if row == column:
                diagonal = float(matrix[row, row]) - subtotal
                if diagonal <= 0.0:
                    raise ValueError("Correlation matrix must be positive definite")
                factor[row, column] = math.sqrt(diagonal)
            else:
                factor[row, column] = (float(matrix[row, column]) - subtotal) / float(
                    factor[column, column]
                )

    independent = rng.standard_normal((size, dimension))
    correlated = np.zeros((size, dimension), dtype=float)
    for column in range(dimension):
        for source in range(column + 1):
            correlated[:, column] += factor[column, source] * independent[:, source]
    return correlated


def _nearest_correlation(matrix: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    matrix = np.asarray(matrix, float)
    matrix = 0.5 * (matrix + matrix.T)
    values, vectors = np.linalg.eigh(matrix)
    matrix = (vectors * np.maximum(values, floor)) @ vectors.T
    scale = np.sqrt(np.maximum(np.diag(matrix), floor))
    matrix = matrix / np.outer(scale, scale)
    np.fill_diagonal(matrix, 1.0)
    return matrix


def calendar_draw(rng: np.random.Generator, size: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw a real date from the 400-year Gregorian cycle, then derive its calendar."""
    size = int(size)
    # The Gregorian weekday/leap-year pattern repeats every 146,097 days.
    offsets = rng.integers(0, 146_097, size=size)
    dates = np.datetime64("2000-01-01", "D") + offsets.astype("timedelta64[D]")
    weekday = (offsets + 5) % 7  # 2000-01-01 was a Saturday.
    year_start = dates.astype("datetime64[Y]").astype("datetime64[D]")
    day_of_year = (dates - year_start).astype(int)
    annual_phase = day_of_year / 365.25
    calendar = np.column_stack(
        [
            np.sin(2 * np.pi * weekday / 7),
            np.cos(2 * np.pi * weekday / 7),
            np.sin(2 * np.pi * annual_phase),
            np.cos(2 * np.pi * annual_phase),
            (weekday >= 5).astype(float),
        ]
    )
    return calendar, weekday, day_of_year


@dataclass
class LagStateModel:
    coefficient: np.ndarray
    covariance: np.ndarray
    empirical_sorted: list[np.ndarray]

    @classmethod
    def fit(cls, daily: pd.DataFrame) -> "LagStateModel":
        calendar = _finite(daily, CALENDAR_FEATURES)
        history = _finite(daily, HISTORY_FEATURES)
        normal_scores = np.empty_like(history)
        empirical_sorted: list[np.ndarray] = []
        for j in range(history.shape[1]):
            empirical_sorted.append(np.sort(history[:, j]))
            ranks = rankdata(history[:, j], method="average")
            normal_scores[:, j] = norm.ppf((ranks - 0.5) / len(ranks))
        design = np.column_stack([np.ones(len(calendar)), calendar])
        coefficient = np.linalg.lstsq(design, normal_scores, rcond=None)[0]
        residual = normal_scores - design @ coefficient
        empirical_covariance = np.cov(residual, rowvar=False, ddof=1)
        covariance = 0.95 * empirical_covariance + 0.05 * np.diag(np.diag(empirical_covariance))
        covariance = 0.5 * (covariance + covariance.T)
        minimum = float(np.linalg.eigvalsh(covariance).min())
        if minimum <= 1e-8:
            covariance += np.eye(covariance.shape[0]) * (1e-8 - minimum + 1e-10)
        return cls(coefficient, covariance, empirical_sorted)

    def sample(self, rng: np.random.Generator, calendar: np.ndarray) -> np.ndarray:
        calendar = np.atleast_2d(np.asarray(calendar, float))
        design = np.column_stack([np.ones(len(calendar)), calendar])
        latent = design @ self.coefficient + rng.multivariate_normal(
            np.zeros(len(HISTORY_FEATURES)), self.covariance, size=len(calendar)
        )
        probabilities = np.clip(norm.cdf(latent), 1e-8, 1 - 1e-8)
        result = np.column_stack(
            [
                np.quantile(values, probabilities[:, j], method="linear")
                for j, values in enumerate(self.empirical_sorted)
            ]
        )
        # Restore each statistic's measurement grid after inverse-CDF interpolation.
        result = np.maximum(result, 0.0)
        result[:, [0, 3, 4]] = np.round(result[:, [0, 3, 4]] * 2.0) / 2.0
        result[:, [1, 5]] = np.round(result[:, [1, 5]] * 14.0) / 14.0
        # Seven-day standard deviation (column 2) remains continuous.
        result[:, 6] = np.round(np.maximum(result[:, 6], 0.0))
        result[:, 7] = np.round(np.maximum(result[:, 7], 0.0) * 7.0) / 7.0
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "coefficient": self.coefficient.tolist(),
            "covariance": self.covariance.tolist(),
            "empirical_sorted": [x.tolist() for x in self.empirical_sorted],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "LagStateModel":
        return cls(
            np.asarray(value["coefficient"], float),
            np.asarray(value["covariance"], float),
            [np.asarray(x, float) for x in value["empirical_sorted"]],
        )


@dataclass
class NegativeBinomialRegression:
    coefficient: np.ndarray
    dispersion: float

    @classmethod
    def fit(cls, design: np.ndarray, response: np.ndarray) -> "NegativeBinomialRegression":
        design = np.asarray(design, float)
        response = np.asarray(response, float)
        if design.ndim != 2 or response.shape != (len(design),) or (response < 0).any():
            raise ValueError("Invalid negative-binomial calibration sample")
        mean, variance = float(response.mean()), float(response.var())
        initial_r = mean * mean / max(variance - mean, mean * 0.05, 1e-6)
        initial = np.zeros(design.shape[1] + 1)
        initial[0] = np.log(max(mean, 1e-3))
        initial[-1] = np.log(np.clip(initial_r, 0.05, 1e4))

        def objective(parameter: np.ndarray) -> float:
            beta, r = parameter[:-1], np.exp(parameter[-1])
            eta = np.clip(design @ beta, -20, 20)
            mu = np.exp(eta)
            log_p = np.log(r) - np.log(r + mu)
            log_one_minus_p = np.log(mu) - np.log(r + mu)
            log_likelihood = (
                gammaln(response + r) - gammaln(r) - gammaln(response + 1) + r * log_p + response * log_one_minus_p
            )
            return float(-log_likelihood.sum())

        bounds = [(None, None)] * design.shape[1] + [(-7.0, 12.0)]
        fitted = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 1500, "ftol": 1e-11},
        )
        if not fitted.success or not np.isfinite(fitted.fun):
            raise RuntimeError(f"Negative-binomial calibration failed: {fitted.message}")
        return cls(fitted.x[:-1], float(np.exp(fitted.x[-1])))

    def mean(self, design: np.ndarray) -> np.ndarray:
        design = np.asarray(design, float)
        if design.ndim != 2 or design.shape[1] != len(self.coefficient):
            raise ValueError("Negative-binomial design matrix does not match its coefficients")
        # Avoid the BLAS-backed matrix-product path during inference; see the
        # small correlated-normal helper above for the Windows runtime issue.
        linear_predictor = (design * self.coefficient[None, :]).sum(axis=1)
        return np.exp(np.clip(linear_predictor, -20, 20))

    def sample(self, rng: np.random.Generator, design: np.ndarray) -> np.ndarray:
        mean = self.mean(design)
        probability = self.dispersion / (self.dispersion + mean)
        return rng.negative_binomial(self.dispersion, probability).astype(np.int64)

    def to_dict(self) -> dict[str, Any]:
        return {"coefficient": self.coefficient.tolist(), "dispersion": self.dispersion}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "NegativeBinomialRegression":
        return cls(np.asarray(value["coefficient"], float), float(value["dispersion"]))


@dataclass
class CountModel:
    history_mean: np.ndarray
    history_std: np.ndarray
    existing: NegativeBinomialRegression
    new: NegativeBinomialRegression
    delta_probability: np.ndarray
    existing_upper: int
    new_upper: int

    @classmethod
    def fit(cls, daily: pd.DataFrame, patient_days: pd.DataFrame) -> "CountModel":
        counts = patient_days.groupby(["decision_day", "delta"]).size().unstack(fill_value=0)
        aligned = daily[["decision_day", *CALENDAR_FEATURES, *HISTORY_FEATURES]].merge(
            counts, left_on="decision_day", right_index=True, how="left"
        )
        for delta in range(4):
            if delta not in aligned:
                aligned[delta] = 0
            else:
                aligned[delta] = aligned[delta].fillna(0)
        history = _finite(aligned, HISTORY_FEATURES)
        history_mean, history_std = history.mean(axis=0), _safe_std(history)
        design = np.column_stack(
            [np.ones(len(aligned)), _finite(aligned, CALENDAR_FEATURES), (history - history_mean) / history_std]
        )
        n_new = aligned[0].to_numpy(float)
        n_existing = aligned[[1, 2, 3]].sum(axis=1).to_numpy(float)
        pooled = aligned[[1, 2, 3]].sum(axis=0).to_numpy(float)
        delta_probability = pooled / pooled.sum() if pooled.sum() else np.repeat(1 / 3, 3)
        return cls(
            history_mean,
            history_std,
            NegativeBinomialRegression.fit(design, n_existing),
            NegativeBinomialRegression.fit(design, n_new),
            delta_probability,
            int(n_existing.max()),
            int(n_new.max()),
        )

    def design(self, calendar: np.ndarray, history: np.ndarray) -> np.ndarray:
        calendar, history = np.atleast_2d(calendar), np.atleast_2d(history)
        return np.column_stack([np.ones(len(calendar)), calendar, (history - self.history_mean) / self.history_std])

    def sample(self, rng: np.random.Generator, calendar: np.ndarray, history: np.ndarray):
        design = self.design(calendar, history)
        existing = np.clip(self.existing.sample(rng, design), 0, self.existing_upper)
        new = np.clip(self.new.sample(rng, design), 0, self.new_upper)
        delta_counts = np.vstack([rng.multinomial(int(n), self.delta_probability) for n in existing])
        return existing, new, delta_counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "support_rule": "training_max_top_code",
            "history_mean": self.history_mean.tolist(),
            "history_std": self.history_std.tolist(),
            "existing": self.existing.to_dict(),
            "new": self.new.to_dict(),
            "delta_probability": self.delta_probability.tolist(),
            "existing_upper": self.existing_upper,
            "new_upper": self.new_upper,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CountModel":
        if value.get("support_rule") != "training_max_top_code":
            raise ValueError("Unsupported patient-count support rule")
        return cls(
            np.asarray(value["history_mean"], float),
            np.asarray(value["history_std"], float),
            NegativeBinomialRegression.from_dict(value["existing"]),
            NegativeBinomialRegression.from_dict(value["new"]),
            np.asarray(value["delta_probability"], float),
            int(value["existing_upper"]),
            int(value["new_upper"]),
        )


def _profile_codes(frame: pd.DataFrame) -> np.ndarray:
    diagnosis = np.select(
        [
            frame["diagnosis_bleeding_trauma"].eq(1),
            frame["diagnosis_hematologic"].eq(1),
            frame["diagnosis_tumor"].eq(1),
        ],
        [1, 2, 3],
        default=0,
    )
    surgery = np.select([frame["surgery_tumor_organ_resection"].eq(1), frame["surgery_other"].eq(1)], [1, 2], default=0)
    purpose = np.select([frame["purpose_surgery_reserve"].eq(1), frame["purpose_emergency"].eq(1)], [1, 2], default=0)
    department = np.select(
        [frame["department_hematology"].eq(1), frame["department_high_acuity"].eq(1)], [1, 2], default=0
    )
    return np.column_stack(
        [diagnosis, frame["prior_transfusion_exposure"].to_numpy(int), surgery, purpose, department]
    ).astype(int)


@dataclass
class CategoricalProfileModel:
    probabilities: list[np.ndarray]
    correlation: np.ndarray

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> "CategoricalProfileModel":
        codes = _profile_codes(frame)
        category_counts = [4, 2, 3, 3, 3]
        probabilities, scores = [], np.empty_like(codes, dtype=float)
        for j, count in enumerate(category_counts):
            probability = np.bincount(codes[:, j], minlength=count).astype(float)
            probability /= probability.sum()
            probabilities.append(probability)
            cumulative = np.cumsum(probability)
            lower = np.r_[0.0, cumulative[:-1]]
            midpoint = 0.5 * (lower + cumulative)
            scores[:, j] = norm.ppf(np.clip(midpoint[codes[:, j]], 1e-6, 1 - 1e-6))
        correlation = np.corrcoef(scores, rowvar=False)
        correlation = np.nan_to_num(correlation, nan=0.0)
        correlation = _nearest_correlation(0.95 * correlation + 0.05 * np.eye(correlation.shape[0]))
        return cls(probabilities, correlation)

    def sample(self, rng: np.random.Generator, count: int) -> np.ndarray:
        if count == 0:
            return np.empty((0, 10), dtype=float)
        latent = _small_correlated_standard_normals(rng, self.correlation, count)
        uniforms = norm.cdf(latent)
        codes = np.column_stack(
            [np.searchsorted(np.cumsum(p), uniforms[:, j], side="right") for j, p in enumerate(self.probabilities)]
        )
        result = np.zeros((count, 10), dtype=float)
        result[:, 0] = codes[:, 0] == 1
        result[:, 1] = codes[:, 0] == 2
        result[:, 2] = codes[:, 0] == 3
        result[:, 3] = codes[:, 1]
        result[:, 4] = codes[:, 2] == 1
        result[:, 5] = codes[:, 2] == 2
        result[:, 6] = codes[:, 3] == 1
        result[:, 7] = codes[:, 3] == 2
        result[:, 8] = codes[:, 4] == 1
        result[:, 9] = codes[:, 4] == 2
        return result

    def to_dict(self) -> dict[str, Any]:
        return {"probabilities": [p.tolist() for p in self.probabilities], "correlation": self.correlation.tolist()}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CategoricalProfileModel":
        return cls([np.asarray(x, float) for x in value["probabilities"]], np.asarray(value["correlation"], float))


@dataclass
class GaussianMixtureMarginal:
    weight: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    lower: float
    upper: float

    @classmethod
    def fit(cls, values: np.ndarray) -> "GaussianMixtureMarginal":
        values = np.asarray(values, float)
        model = GaussianMixture(n_components=2, covariance_type="full", random_state=0, n_init=5, reg_covar=1e-5)
        model.fit(values[:, None])
        order = np.argsort(model.means_[:, 0])
        return cls(
            model.weights_[order],
            model.means_[order, 0],
            np.sqrt(model.covariances_[order, 0, 0]),
            float(values.min()),
            float(values.max()),
        )

    def cdf(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, float)
        raw = sum(w * norm.cdf((values - m) / s) for w, m, s in zip(self.weight, self.mean, self.sd))
        at_lower = sum(w * norm.cdf((self.lower - m) / s) for w, m, s in zip(self.weight, self.mean, self.sd))
        at_upper = sum(w * norm.cdf((self.upper - m) / s) for w, m, s in zip(self.weight, self.mean, self.sd))
        return np.clip((raw - at_lower) / max(at_upper - at_lower, 1e-12), 0.0, 1.0)

    def ppf(self, probability: np.ndarray, iterations: int = 48) -> np.ndarray:
        probability = np.clip(np.asarray(probability, float), 1e-8, 1 - 1e-8)
        low, high = np.full_like(probability, self.lower), np.full_like(probability, self.upper)
        for _ in range(iterations):
            middle = 0.5 * (low + high)
            below = self.cdf(middle) < probability
            low = np.where(below, middle, low)
            high = np.where(below, high, middle)
        return 0.5 * (low + high)

    def to_dict(self) -> dict[str, Any]:
        return {
            "weight": self.weight.tolist(),
            "mean": self.mean.tolist(),
            "sd": self.sd.tolist(),
            "lower": self.lower,
            "upper": self.upper,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "GaussianMixtureMarginal":
        return cls(
            np.asarray(value["weight"], float),
            np.asarray(value["mean"], float),
            np.asarray(value["sd"], float),
            float(value["lower"]),
            float(value["upper"]),
        )


def _pmf_1d(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    support, counts = np.unique(np.asarray(values, float), return_counts=True)
    return support, counts.astype(float) / counts.sum()


def _pmf_2d(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    support, counts = np.unique(np.asarray(values, float), axis=0, return_counts=True)
    return support, counts.astype(float) / counts.sum()


@dataclass
class PatientFeatureModel:
    profiles: CategoricalProfileModel
    age_values: np.ndarray
    age_probability: np.ndarray
    alt_log_mean: float
    alt_log_sd: float
    alt_lower: float
    alt_upper: float
    hb: GaussianMixtureMarginal
    hct: GaussianMixtureMarginal
    hb_hct_rho: float
    state_probability: np.ndarray
    use_values: list[np.ndarray]
    use_probability: list[np.ndarray]
    reserve_values: list[np.ndarray]
    reserve_probability: list[np.ndarray]
    joint_values: list[np.ndarray]
    joint_probability: list[np.ndarray]

    @classmethod
    def fit(cls, patient_days: pd.DataFrame) -> "PatientFeatureModel":
        base = patient_days.loc[patient_days["delta"].eq(0)].copy()
        if len(base) < 100:
            base = (
                patient_days.drop_duplicates("order_key").copy() if "order_key" in patient_days else patient_days.copy()
            )
        profiles = CategoricalProfileModel.fit(base)
        age_values, age_count = np.unique(base["age"].to_numpy(float), return_counts=True)
        age_probability = age_count / age_count.sum()
        alt = np.clip(base["alt"].to_numpy(float), 1e-6, None)
        alt_log = np.log(alt)
        hb, hct = (
            GaussianMixtureMarginal.fit(base["hb"].to_numpy(float)),
            GaussianMixtureMarginal.fit(base["hct"].to_numpy(float)),
        )
        hb_z = norm.ppf(np.clip(hb.cdf(base["hb"].to_numpy(float)), 1e-6, 1 - 1e-6))
        hct_z = norm.ppf(np.clip(hct.cdf(base["hct"].to_numpy(float)), 1e-6, 1 - 1e-6))
        rho = float(np.clip(np.corrcoef(hb_z, hct_z)[0, 1], -0.99, 0.99))
        purpose = np.select([base["purpose_surgery_reserve"].eq(1), base["purpose_emergency"].eq(1)], [1, 2], default=0)
        use, reserve = base["request_use"].to_numpy(float), base["request_reserve"].to_numpy(float)
        state = np.where((use > 0) & (reserve == 0), 1, np.where((use > 0) & (reserve > 0), 2, 0))
        state_probability = np.zeros((3, 3), dtype=float)
        use_values, use_probability = [], []
        reserve_values, reserve_probability = [], []
        joint_values, joint_probability = [], []
        for group in range(3):
            chosen = purpose == group
            counts = np.bincount(state[chosen], minlength=3).astype(float) + 1e-6
            state_probability[group] = counts / counts.sum()
            u_values, r_values = use[chosen & (use > 0)], reserve[chosen & (reserve > 0)]
            pairs = np.column_stack(
                [use[chosen & (use > 0) & (reserve > 0)], reserve[chosen & (use > 0) & (reserve > 0)]]
            )
            u_values = u_values if len(u_values) else use[use > 0]
            r_values = r_values if len(r_values) else reserve[reserve > 0]
            pairs = (
                pairs
                if len(pairs)
                else np.column_stack([use[(use > 0) & (reserve > 0)], reserve[(use > 0) & (reserve > 0)]])
            )
            u_support, u_probability = _pmf_1d(u_values)
            r_support, r_probability = _pmf_1d(r_values)
            pair_support, pair_probability = _pmf_2d(pairs)
            use_values.append(u_support)
            use_probability.append(u_probability)
            reserve_values.append(r_support)
            reserve_probability.append(r_probability)
            joint_values.append(pair_support)
            joint_probability.append(pair_probability)
        return cls(
            profiles,
            age_values,
            age_probability,
            float(alt_log.mean()),
            float(alt_log.std(ddof=0)),
            float(alt.min()),
            float(alt.max()),
            hb,
            hct,
            rho,
            state_probability,
            use_values,
            use_probability,
            reserve_values,
            reserve_probability,
            joint_values,
            joint_probability,
        )

    def sample(self, rng: np.random.Generator, count: int, deltas: np.ndarray | None = None) -> np.ndarray:
        count = int(count)
        if count == 0:
            return np.empty((0, len(PATIENT_FEATURES)), dtype=float)
        profiles = self.profiles.sample(rng, count)
        purpose = np.select([profiles[:, 6] == 1, profiles[:, 7] == 1], [1, 2], default=0).astype(int)
        request_use, request_reserve = np.zeros(count), np.zeros(count)
        for group in range(3):
            positions = np.flatnonzero(purpose == group)
            if not len(positions):
                continue
            states = rng.choice(3, size=len(positions), p=self.state_probability[group])
            for state in range(3):
                selected = positions[states == state]
                if not len(selected):
                    continue
                if state == 0:
                    request_reserve[selected] = rng.choice(
                        self.reserve_values[group], size=len(selected), p=self.reserve_probability[group]
                    )
                elif state == 1:
                    request_use[selected] = rng.choice(
                        self.use_values[group], size=len(selected), p=self.use_probability[group]
                    )
                else:
                    pairs = self.joint_values[group]
                    chosen = rng.choice(len(pairs), size=len(selected), p=self.joint_probability[group])
                    request_use[selected], request_reserve[selected] = pairs[chosen].T
        latent = _small_correlated_standard_normals(
            rng,
            np.array([[1.0, self.hb_hct_rho], [self.hb_hct_rho, 1.0]], dtype=float),
            count,
        )
        hb, hct = self.hb.ppf(norm.cdf(latent[:, 0])), self.hct.ppf(norm.cdf(latent[:, 1]))
        age = rng.choice(self.age_values, size=count, p=self.age_probability)
        lower = (np.log(self.alt_lower) - self.alt_log_mean) / self.alt_log_sd
        upper = (np.log(self.alt_upper) - self.alt_log_mean) / self.alt_log_sd
        alt = np.exp(truncnorm.ppf(rng.random(count), lower, upper, loc=self.alt_log_mean, scale=self.alt_log_sd))
        delta = np.zeros(count) if deltas is None else np.asarray(deltas, float)
        return np.column_stack([delta, request_use, request_reserve, hb, hct, age, alt, profiles])

    def to_dict(self) -> dict[str, Any]:
        return {
            "profiles": self.profiles.to_dict(),
            "age_values": self.age_values.tolist(),
            "age_probability": self.age_probability.tolist(),
            "alt_log_mean": self.alt_log_mean,
            "alt_log_sd": self.alt_log_sd,
            "alt_lower": self.alt_lower,
            "alt_upper": self.alt_upper,
            "hb": self.hb.to_dict(),
            "hct": self.hct.to_dict(),
            "hb_hct_rho": self.hb_hct_rho,
            "state_probability": self.state_probability.tolist(),
            "use_values": [x.tolist() for x in self.use_values],
            "use_probability": [x.tolist() for x in self.use_probability],
            "reserve_values": [x.tolist() for x in self.reserve_values],
            "reserve_probability": [x.tolist() for x in self.reserve_probability],
            "joint_values": [x.tolist() for x in self.joint_values],
            "joint_probability": [x.tolist() for x in self.joint_probability],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PatientFeatureModel":
        return cls(
            CategoricalProfileModel.from_dict(value["profiles"]),
            np.asarray(value["age_values"], float),
            np.asarray(value["age_probability"], float),
            float(value["alt_log_mean"]),
            float(value["alt_log_sd"]),
            float(value["alt_lower"]),
            float(value["alt_upper"]),
            GaussianMixtureMarginal.from_dict(value["hb"]),
            GaussianMixtureMarginal.from_dict(value["hct"]),
            float(value["hb_hct_rho"]),
            np.asarray(value["state_probability"], float),
            [np.asarray(x, float) for x in value["use_values"]],
            [np.asarray(x, float) for x in value["use_probability"]],
            [np.asarray(x, float) for x in value["reserve_values"]],
            [np.asarray(x, float) for x in value["reserve_probability"]],
            [np.asarray(x, float).reshape(-1, 2) for x in value["joint_values"]],
            [np.asarray(x, float) for x in value["joint_probability"]],
        )


@dataclass
class InventoryModel:
    mean: float
    sd: float
    lower: float
    upper: float

    @classmethod
    def fit(cls, values: np.ndarray) -> "InventoryModel":
        values = np.asarray(values, float)
        return cls(float(values.mean()), float(values.std(ddof=0)), float(values.min()), float(values.max()))

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        a, b = (self.lower - self.mean) / self.sd, (self.upper - self.mean) / self.sd
        return truncnorm.ppf(rng.random(size), a, b, loc=self.mean, scale=self.sd)

    def to_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "sd": self.sd, "lower": self.lower, "upper": self.upper}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "InventoryModel":
        return cls(*(float(value[x]) for x in ("mean", "sd", "lower", "upper")))


@dataclass
class MECHCalibration:
    lag: LagStateModel
    counts: CountModel
    patients: PatientFeatureModel
    inventory: InventoryModel
    patient_mean: np.ndarray
    patient_std: np.ndarray
    visible_patient_mean: np.ndarray
    visible_patient_std: np.ndarray
    day_mean: np.ndarray
    day_std: np.ndarray
    metadata: dict[str, Any]

    @classmethod
    def fit(cls, processed: str | Path, train_end: str | pd.Timestamp | None = None) -> "MECHCalibration":
        """Fit aggregate calibration state on eligible training days.

        ``train_end`` is an optional inclusive decision-date cutoff.  The
        filtering is performed only in memory; no row-level subset is written
        to disk.  This supports a validation split inside the preprocessing
        pipeline's original ``train`` period without changing source files.
        """

        processed = Path(processed)
        schema = json.loads((processed / "data_feature_schema.json").read_text(encoding="utf-8-sig"))
        if schema.get("order_num_cols") != PATIENT_FEATURES:
            raise ValueError("Processed patient contract is not the agreed 17-dimensional mapping")
        if schema.get("day_feature_cols") != DAY_OPERATIONAL_FEATURES:
            raise ValueError("Processed day contract is not the agreed 22 operational features plus inventory")
        daily = pd.read_csv(processed / "daily_features.csv", parse_dates=["decision_day"])
        full_name = schema.get("mdcev_patient_day_table", "mdcev_patient_days.csv")
        full_path = processed / full_name
        if not full_path.exists():
            raise ValueError("Full delta=0..3 MDCEV patient-day table is required; rerun preprocessing")
        patient_columns = [
            "decision_day",
            "order_key",
            "real_demand",
            "order_label_observed",
            "split",
            "supervised_eligible",
            *PATIENT_FEATURES,
        ]
        patient_days = pd.read_csv(full_path, usecols=patient_columns, parse_dates=["decision_day"])
        daily = daily.loc[daily["split"].eq("train") & daily["supervised_eligible"].astype(bool)].copy()
        if train_end is not None:
            try:
                cutoff = pd.Timestamp(train_end).normalize()
            except (TypeError, ValueError) as error:
                raise ValueError("train_end must be a valid date") from error
            if cutoff.tzinfo is not None:
                cutoff = cutoff.tz_localize(None)
            daily = daily.loc[daily["decision_day"] <= cutoff].copy()
        patient_days = patient_days.loc[
            patient_days["split"].eq("train")
            & patient_days["supervised_eligible"].astype(bool)
            & patient_days["order_label_observed"].astype(bool)
            & patient_days["decision_day"].isin(daily["decision_day"])
        ].copy()
        if daily.empty or patient_days.empty:
            raise ValueError("No eligible training rows for MECH-DGP calibration")
        actual_train_start = daily["decision_day"].min().date().isoformat()
        actual_train_end = daily["decision_day"].max().date().isoformat()
        patient_values = _finite(patient_days, PATIENT_FEATURES)
        visible_patient_values = _finite(patient_days.loc[patient_days["delta"].isin([1, 2, 3])], PATIENT_FEATURES)
        day_values = _finite(daily, DAY_OPERATIONAL_FEATURES)
        return cls(
            LagStateModel.fit(daily),
            CountModel.fit(daily, patient_days),
            PatientFeatureModel.fit(patient_days),
            InventoryModel.fit(daily["It"].to_numpy(float)),
            patient_values.mean(axis=0),
            _safe_std(patient_values),
            visible_patient_values.mean(axis=0),
            _safe_std(visible_patient_values),
            day_values.mean(axis=0),
            _safe_std(day_values),
            {
                "name": NAME,
                "short_name": SHORT_NAME,
                "version": 1,
                "train_start": actual_train_start,
                "train_end": actual_train_end,
                "patient_dimension": len(PATIENT_FEATURES),
                "day_dimension": len(DAY_FEATURES),
                "history_dimension": len(HISTORY_FEATURES),
                "raw_rows_serialized": False,
                "processed_manifest_sha256": _sha256_file(processed / "manifest.json"),
                "preprocessing_pipeline_sha256": schema.get("temporal", {}).get("pipeline_sha256"),
            },
        )

    def standardize_patients(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, float) - self.patient_mean) / self.patient_std

    def standardize_day_operational(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, float) - self.day_mean) / self.day_std

    def standardize_mdcev_day(self, operational: np.ndarray, inventory: np.ndarray | float) -> np.ndarray:
        """Standardize the 22 operational fields and append standardized raw inventory."""

        operational = self.standardize_day_operational(operational)
        inventory = (np.asarray(inventory, float) - self.inventory.mean) / self.inventory.sd
        if operational.ndim == 1:
            if inventory.size != 1:
                raise ValueError("One inventory value is required for one operational-day vector")
            return np.concatenate([operational, inventory.reshape(1)])
        if operational.ndim == 2 and inventory.reshape(-1).shape == (len(operational),):
            return np.column_stack([operational, inventory.reshape(-1)])
        raise ValueError("Operational-day rows and inventory values are not aligned")

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata,
            "feature_names": {"patient": PATIENT_FEATURES, "day": DAY_FEATURES, "history": HISTORY_FEATURES},
            "lag": self.lag.to_dict(),
            "counts": self.counts.to_dict(),
            "patients": self.patients.to_dict(),
            "inventory": self.inventory.to_dict(),
            "patient_mean": self.patient_mean.tolist(),
            "patient_std": self.patient_std.tolist(),
            "visible_patient_mean": self.visible_patient_mean.tolist(),
            "visible_patient_std": self.visible_patient_std.tolist(),
            "day_mean": self.day_mean.tolist(),
            "day_std": self.day_std.tolist(),
        }

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "MECHCalibration":
        names = value.get("feature_names", {})
        if names.get("patient") != PATIENT_FEATURES or names.get("day") != DAY_FEATURES:
            raise ValueError("MECH-DGP calibration feature contract mismatch")
        return cls(
            LagStateModel.from_dict(value["lag"]),
            CountModel.from_dict(value["counts"]),
            PatientFeatureModel.from_dict(value["patients"]),
            InventoryModel.from_dict(value["inventory"]),
            np.asarray(value["patient_mean"], float),
            np.asarray(value["patient_std"], float),
            np.asarray(value["visible_patient_mean"], float),
            np.asarray(value["visible_patient_std"], float),
            np.asarray(value["day_mean"], float),
            np.asarray(value["day_std"], float),
            dict(value["metadata"]),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "MECHCalibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def visible_summaries(patient_features: np.ndarray) -> np.ndarray:
    """Derive, rather than independently generate, the 9 visible-set summaries."""
    values = np.asarray(patient_features, float)
    if values.ndim != 2 or values.shape[1] != len(PATIENT_FEATURES):
        raise ValueError("Expected an n x 17 visible-patient matrix")
    if not len(values):
        return np.zeros(len(SUMMARY_FEATURES), dtype=float)
    use, reserve, hb, hct = values[:, 1], values[:, 2], values[:, 3], values[:, 4]
    return np.array(
        [
            len(values),
            hb.mean(),
            np.quantile(hb, 0.1),
            hct.mean(),
            np.quantile(hct, 0.1),
            use.sum(),
            np.quantile(use, 0.9),
            reserve.sum(),
            np.quantile(reserve, 0.9),
        ],
        dtype=float,
    )
