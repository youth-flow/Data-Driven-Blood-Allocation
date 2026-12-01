"""完整的本机数据预处理脚本。

本文件包含字段清洗、订单快照、日需求、期初库存、历史及订单特征、
训练期拟合、时间划分、隐私处理、完整性校验和数据导出的全部实现。
原始表只读；不输出原始明细；默认输出到本脚本旁的 processed/，拒绝覆盖。
直接运行：python Data/数据预处理.py --help
仅依赖 Python 标准库、NumPy 和 pandas，不依赖工程 src 或模型代码。
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
from pathlib import Path
import re
import secrets

import numpy as np
import pandas as pd

# 一、原始字段清洗、日需求、订单快照、库存与历史特征

RED_CELL_CATEGORY_CODES = {"HX", "XS", "XS1", "FD", "XH", "JX", "BJ", "FU", "FJ"}
START_DAY = pd.Timestamp("2013-01-01")
TRAIN_END_DAY = pd.Timestamp("2018-12-28")
VALIDATION_START_DAY = pd.Timestamp("2019-01-01")
VALIDATION_END_DAY = pd.Timestamp("2019-12-28")
TEST_START_DAY = pd.Timestamp("2020-01-01")
MAX_ORDER_AGE_DAYS = 3
VISIBLE_DELTAS = (1, 2, 3)
MAX_REQUEST_AMOUNT = 20.0
MILLILITRE_TO_UNIT = 200.0


def _source(frame: pd.DataFrame, *names: str) -> pd.Series:
    for name in names:
        if name in frame.columns:
            return frame[name]
    return pd.Series(np.nan, index=frame.index, dtype=object)


def _text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def _datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", format="mixed")


def _amount(series: pd.Series) -> pd.Series:
    number = pd.to_numeric(series, errors="coerce").astype(float)
    return number.where(np.isfinite(number) & number.ge(0.0))


def _request_amount(series: pd.Series) -> pd.Series:
    """Put request quantities in U, cap at 20 U, and map structural blanks to zero."""
    amount = _amount(series)
    amount = amount.where(amount.lt(100.0), amount / MILLILITRE_TO_UNIT)
    return amount.clip(upper=MAX_REQUEST_AMOUNT).fillna(0.0)


def _issued_amount(series: pd.Series) -> pd.Series:
    """Retain every valid observed issue quantity in its original U scale."""
    return _amount(series)


def _flag(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").eq(1) | _text(series).str.lower().isin(["是", "true", "yes", "y"])


def _calendar(calendar) -> pd.DatetimeIndex:
    days = pd.DatetimeIndex(pd.to_datetime(calendar, errors="coerce")).normalize()
    if days.hasnans or days.has_duplicates:
        raise ValueError("Decision calendar must contain unique valid dates.")
    return days.sort_values()


def _calendar_frame(calendar) -> pd.DataFrame:
    days = _calendar(calendar)
    return pd.DataFrame(
        {
            "decision_day": days,
            "target_day": days,
            "snapshot_day": days - pd.Timedelta(days=1),
            "information_cutoff": days,
        }
    )


def normalize_requests(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply product scope and remove requests with zero processed total quantity."""
    if not raw.columns.is_unique:
        raise ValueError("Request source columns must be unique.")
    scope = _text(_source(raw, "ABO血型")).str.upper().eq("O") & _text(_source(raw, "输血品种")).str.contains(
        "红细胞", regex=False
    )
    req = raw.loc[scope].copy().reset_index(drop=True)
    # A request identifier is used only for a duplicate integrity check.  It
    # remains private in this internal frame and is never part of snapshots.
    key_names = [
        "申请编码",
        "申请单号",
        "申请号",
        "申请编号",
        "申请单编号",
        "申请ID",
        "申请单ID",
        "application_id",
        "request_id",
    ]
    for key in key_names:
        if key in req.columns:
            values = _text(req[key])
            if values.loc[values.ne("")].duplicated().any():
                raise ValueError("Duplicate application keys prevent unique request normalization.")

    # Amount normalization is deliberately first: convert apparent millilitres
    # to U, cap both request fields, map structural blanks to zero, and only
    # then identify requests whose processed total quantity is zero.  Removing
    # them here keeps them out of dates, delta expansion, patient aggregates,
    # histories, demand labels, and all fitted feature distributions.
    scoped_request_records = int(len(req))
    req["request_use"] = _request_amount(_source(req, "申请用血量"))
    req["request_reserve"] = _request_amount(_source(req, "申请备血量"))
    zero_total_request = req["request_use"].eq(0.0) & req["request_reserve"].eq(0.0)
    zero_total_request_records_removed = int(zero_total_request.sum())
    req = req.loc[~zero_total_request].copy().reset_index(drop=True)
    req["order_idx"] = np.arange(len(req), dtype=np.int64)
    for output, aliases in [
        ("application_time", ("申请日期", "application_time")),
        ("issue_time", ("输血科发血日期", "issue_time")),
        ("cancel_time", ("撤销日期", "撤消日期", "cancel_time")),
    ]:
        req[output] = _datetime(_source(req, *aliases))
    for prefix in ["application", "issue", "cancel"]:
        req[f"{prefix}_day"] = req[f"{prefix}_time"].dt.normalize()
    raw_issue_amount = pd.to_numeric(_source(req, "发血量", "issue_amount"), errors="coerce")
    req["issue_amount"] = _issued_amount(raw_issue_amount)
    req["has_issue_event"] = (
        req["issue_time"].notna()
        | _flag(_source(req, "是否发血"))
        | (raw_issue_amount.notna() & raw_issue_amount.ne(0.0))
    )
    req["undated_issue_event"] = req["has_issue_event"] & req["issue_time"].isna()
    req["undated_cancellation"] = _flag(_source(req, "撤消标志", "撤销标志")) & req["cancel_time"].isna()
    maximum_observed_issue = req["issue_amount"].max()
    stats = {
        "input_request_records": int(len(raw)),
        "product_scope_request_records": int(len(req)),
        "product_scope_request_records_before_zero_total_filter": scoped_request_records,
        "zero_total_request_records_removed": zero_total_request_records_removed,
        "excluded_other_product_records": int((~scope).sum()),
        "missing_application_time_records": int(req["application_time"].isna().sum()),
        "dated_issue_records": int(req["issue_time"].notna().sum()),
        "undated_issue_event_records": int(req["undated_issue_event"].sum()),
        "undated_cancellation_records": int(req["undated_cancellation"].sum()),
        "invalid_issue_amount_event_records": int((req["has_issue_event"] & req["issue_amount"].isna()).sum()),
        "issue_precedes_application_records": int(req["issue_time"].lt(req["application_time"]).sum()),
        "observed_issue_amount_above_20_records": int(req["issue_amount"].gt(20.0).sum()),
        "maximum_observed_issue_amount": (
            float(maximum_observed_issue) if pd.notna(maximum_observed_issue) else None
        ),
    }
    return req, stats


def _daily_sum(days: pd.Series, values: pd.Series, calendar: pd.DatetimeIndex) -> np.ndarray:
    sums = values.groupby(days).sum(min_count=1)
    return sums.reindex(calendar, fill_value=0.0).to_numpy(dtype=float, copy=True)


def _daily_count(days: pd.Series, mask: pd.Series, calendar: pd.DatetimeIndex) -> np.ndarray:
    return days.loc[mask].value_counts().reindex(calendar, fill_value=0).to_numpy(dtype=np.int64)


def build_demand(source: pd.DataFrame, calendar) -> tuple[pd.DataFrame, dict]:
    """Aggregate daily demand from the same delta=0..3 patient-day panel used for supervision."""
    daily = _calendar_frame(calendar)
    days = pd.DatetimeIndex(daily["decision_day"])
    if {"decision_day", "real_demand", "delta"}.issubset(source.columns):
        snapshots = source.copy()
    else:
        snapshots = build_snapshots(source, days)
    snapshots = snapshots.loc[snapshots["decision_day"].isin(days)].copy()
    missing = snapshots["real_demand"].isna()
    grouped = snapshots.loc[~missing].groupby("decision_day")["real_demand"]
    new_grouped = snapshots.loc[~missing & snapshots["delta"].eq(0)].groupby("decision_day")["real_demand"]
    existing_grouped = snapshots.loc[~missing & snapshots["delta"].between(1, 3)].groupby("decision_day")["real_demand"]
    daily["D"] = daily["decision_day"].map(grouped.sum()).fillna(0.0)
    daily["D_new"] = daily["decision_day"].map(new_grouped.sum()).fillna(0.0)
    daily["D_existing"] = daily["decision_day"].map(existing_grouped.sum()).fillna(0.0)
    daily["unknown_issue_records"] = (
        daily["decision_day"].map(snapshots.loc[missing, "decision_day"].value_counts()).fillna(0).astype(int)
    )
    daily["dated_issue_records"] = (
        daily["decision_day"]
        .map(snapshots.loc[snapshots["tag"].eq(1), "decision_day"].value_counts())
        .fillna(0)
        .astype(int)
    )
    daily["event_coverage_supported"] = True
    daily["demand_observed"] = daily["unknown_issue_records"].eq(0)
    daily.loc[~daily["demand_observed"], ["D", "D_new", "D_existing"]] = np.nan
    positive = snapshots["real_demand"].fillna(0).gt(0)
    stats = {
        "dated_issue_records_in_calendar": int(positive.sum()),
        "valid_issue_quantity_in_calendar": float(snapshots.loc[positive, "real_demand"].sum()),
        "unknown_issue_records_in_calendar": int(missing.sum()),
        "event_coverage_supported_days": int(len(daily)),
        "demand_unobserved_days": int((~daily["demand_observed"]).sum()),
    }
    return daily, stats


def build_snapshots(req: pd.DataFrame, calendar) -> pd.DataFrame:
    """Expand each request from its application day through issue/cancellation, capped at delta=3."""
    days = _calendar(calendar)
    pieces = []
    for delta in range(0, MAX_ORDER_AGE_DAYS + 1):
        target = req["application_day"] + pd.Timedelta(days=delta)
        eligible = (
            target.isin(days)
            & req["application_day"].notna()
            & ~req["undated_issue_event"]
            & (req["issue_time"].isna() | req["issue_time"].ge(target))
            & (req["cancel_time"].isna() | req["cancel_time"].ge(target))
        )
        selected = req.loc[eligible]
        target_day = target.loc[eligible]
        issue_today = selected["issue_day"].eq(target_day)
        unknown_label = (issue_today & selected["issue_amount"].isna()) | selected["undated_issue_event"]
        demand = selected["issue_amount"].where(issue_today, 0.0).mask(unknown_label)
        tags = issue_today.astype(float).mask(selected["undated_issue_event"])
        frame = pd.DataFrame(
            {
                "order_idx": selected["order_idx"].to_numpy(dtype=np.int64),
                "decision_day": target_day.to_numpy(),
                "target_day": target_day.to_numpy(),
                "snapshot_day": (target_day - pd.Timedelta(days=1)).to_numpy(),
                "information_cutoff": target_day.to_numpy(),
                "delta": delta,
                "target_age_days": delta,
                "application_time": selected["application_time"].to_numpy(),
                "real_demand": demand.to_numpy(dtype=float),
                "tag": tags.to_numpy(dtype=float),
                "order_label_observed": (~unknown_label).to_numpy(dtype=bool),
            }
        )
        pieces.append(frame)
    return (
        pd.concat(pieces, ignore_index=True)
        .sort_values(["decision_day", "order_idx"], kind="stable")
        .reset_index(drop=True)
    )


def _interval_sum(start: pd.Series, end: pd.Series, values: pd.Series, calendar: pd.DatetimeIndex) -> np.ndarray:
    """Accumulate inclusive daily intervals using an O(n + calendar) delta array."""
    difference = np.zeros(len(calendar) + 1, dtype=float)
    valid = start.notna() & end.notna() & start.le(end) & values.notna()
    if valid.any() and len(calendar):
        left = calendar.searchsorted(pd.DatetimeIndex(start.loc[valid]), side="left")
        right = calendar.searchsorted(pd.DatetimeIndex(end.loc[valid]), side="right")
        amount = values.loc[valid].to_numpy(dtype=float)
        np.add.at(difference, left, amount)
        np.add.at(difference, right, -amount)
    return np.cumsum(difference[:-1])


def _event_quantity(event_days: pd.Series, amount: pd.Series, days: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    valid = event_days.notna() & amount.notna()
    values = _daily_sum(event_days.loc[valid], amount.loc[valid], days)
    unknown = _daily_count(event_days, event_days.notna() & amount.isna(), days)
    values[unknown > 0] = np.nan
    return values, unknown


def build_inventory(raw: pd.DataFrame, calendar) -> tuple[pd.DataFrame, dict]:
    """Opening stock: receipt-day + 1 through actual/fallback departure day."""
    days = _calendar(calendar)
    result = pd.DataFrame({"decision_day": days})
    if not raw.columns.is_unique:
        raise ValueError("Inventory source columns must be unique.")
    if "血液类别" in raw.columns:
        red = _text(raw["血液类别"]).str.upper().isin(RED_CELL_CATEGORY_CODES)
    else:
        red = _text(_source(raw, "血液名称")).str.contains("红细胞", regex=False)
    unit = _text(_source(raw, "单位")).str.replace("Ｕ", "U", regex=False).str.upper()
    scope = red & _text(_source(raw, "ABO血型")).str.upper().eq("O") & unit.eq("U")
    inv = raw.loc[scope].copy().reset_index(drop=True)
    amount = _amount(_source(inv, "血量"))
    receipt = _datetime(_source(inv, "入库日期")).dt.normalize()
    actual_end = _datetime(_source(inv, "出库日期")).dt.normalize()
    expiry = _datetime(_source(inv, "失效日期")).dt.normalize()
    fallback = actual_end.isna() & expiry.notna()
    end = actual_end.fillna(expiry)
    start = receipt + pd.Timedelta(days=1)
    missing_end = end.isna()
    invalid_chronology = end.notna() & receipt.notna() & end.lt(receipt)
    unresolved = missing_end | receipt.isna() | amount.isna() | invalid_chronology
    if len(days):
        uncertain_start = start.fillna(days.min())
        uncertain_end = end.mask(invalid_chronology).fillna(days.max())
    else:
        uncertain_start, uncertain_end = start, end
    known = ~unresolved
    known_stock = _interval_sum(start.loc[known], end.loc[known], amount.loc[known], days)
    counts = pd.Series(1.0, index=inv.index)
    unresolved_records = _interval_sum(
        uncertain_start.loc[unresolved], uncertain_end.loc[unresolved], counts.loc[unresolved], days
    ).astype(np.int64)
    unresolved_units = _interval_sum(
        uncertain_start.loc[unresolved], uncertain_end.loc[unresolved], amount.loc[unresolved], days
    )
    unknown_quantity_records = _interval_sum(
        uncertain_start.loc[amount.isna()], uncertain_end.loc[amount.isna()], counts.loc[amount.isna()], days
    ).astype(np.int64)
    unresolved_units[unknown_quantity_records > 0] = np.nan
    result["inventory_unresolved_records"] = unresolved_records
    result["inventory_unresolved_units"] = unresolved_units
    result["inventory_unknown_quantity_records"] = unknown_quantity_records
    result["inventory_observed"] = unresolved_records == 0
    result["It"] = np.where(result["inventory_observed"], known_stock, np.nan)
    result["expiry_fallback_units"] = _interval_sum(
        start.loc[fallback & known], end.loc[fallback & known], amount.loc[fallback & known], days
    )
    result["expiry_fallback_records"] = _interval_sum(
        start.loc[fallback & known], end.loc[fallback & known], counts.loc[fallback & known], days
    ).astype(np.int64)
    result["q_hist_receipt"], receipt_unknown = _event_quantity(receipt, amount, days)
    result["inventory_departure"], departure_unknown = _event_quantity(actual_end, amount, days)
    result["expiry_fallback_departure"], fallback_unknown = _event_quantity(expiry.where(fallback), amount, days)
    result["receipt_unknown_quantity_records"] = receipt_unknown
    result["departure_unknown_quantity_records"] = departure_unknown
    result["expiry_fallback_unknown_quantity_records"] = fallback_unknown
    stats = {
        "input_inventory_records": int(len(raw)),
        "product_scope_inventory_records": int(len(inv)),
        "missing_receipt_date_records": int(receipt.isna().sum()),
        "missing_departure_and_expiry_records": int(missing_end.sum()),
        "invalid_inventory_quantity_records": int(amount.isna().sum()),
        "invalid_inventory_chronology_records": int(invalid_chronology.sum()),
        "expiry_fallback_records": int(fallback.sum()),
        "inventory_unobserved_days": int((~result["inventory_observed"]).sum()),
    }
    return result, stats


# 二、训练期拟合的订单特征

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def _column(requests: pd.DataFrame, name: str) -> pd.Series:
    if name in requests.columns:
        return requests[name]
    return pd.Series(np.nan, index=requests.index, dtype=object)


def _clean_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.replace(r"\s+", "", regex=True)


def _first_number(value: object) -> float:
    if pd.isna(value):
        return np.nan
    match = re.search(_NUMBER, str(value).strip())
    if match is None:
        return np.nan
    try:
        number = float(match.group(0))
    except (ValueError, OverflowError):
        return np.nan
    return number if np.isfinite(number) else np.nan


def parse_age_to_years(value: object) -> float:
    """Read numeric years and explicit Chinese year/month/day ages."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    number = _first_number(text)
    if not np.isfinite(number) or number < 0.0:
        return np.nan
    # Explicit units also correctly handle combined ages such as 1岁6个月.
    components = re.findall(rf"({_NUMBER})\s*(岁|年|个月|月|天|日)", text)
    if components:
        years = 0.0
        for amount_text, unit in components:
            amount = float(amount_text)
            if not np.isfinite(amount) or amount < 0.0:
                return np.nan
            divisor = 12.0 if unit in {"个月", "月"} else 365.0 if unit in {"天", "日"} else 1.0
            years += amount / divisor
        return years if np.isfinite(years) else np.nan
    return number


def _nonnegative_numeric(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    return values.where(np.isfinite(values) & values.ge(0.0))


def _fit_numeric(
    values: pd.Series,
    fit_mask: pd.Series,
) -> tuple[pd.Series, dict[str, int | float | None]]:
    training = values.loc[fit_mask].dropna()
    state: dict[str, int | float | None] = {
        "fit_valid_count": int(len(training)),
        "fit_missing_count": int(fit_mask.sum() - len(training)),
        "lower_quantile": 0.01,
        "upper_quantile": 0.99,
        "clip_lower": None,
        "clip_upper": None,
        "median": 0.0,
    }
    if training.empty:
        # No held-out observations are used to invent clipping thresholds.
        return values.fillna(0.0).astype(float), state
    lower = float(training.quantile(0.01))
    upper = float(training.quantile(0.99))
    median = float(training.median())
    state.update(clip_lower=lower, clip_upper=upper, median=median)
    return values.clip(lower=lower, upper=upper).fillna(median).astype(float), state


# Final base-patient mapping.  All fields are numeric; omitted categories are
# represented by all-zero dummies and no raw text leaves this function.
ORDER_STATIC_COLS = [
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
ORDER_NUM_COLS = ["delta", *ORDER_STATIC_COLS]
ORDER_CAT_COLS = []


def build_order_features(requests: pd.DataFrame, fit_mask: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Map a unique request to the agreed 16-dimensional static base vector."""
    fit_mask = fit_mask.reindex(requests.index).fillna(False).astype(bool)
    if not fit_mask.any():
        raise ValueError("No training requests are available to fit order features.")
    features = pd.DataFrame(index=requests.index)
    state: dict = {"fit_request_count": int(fit_mask.sum()), "numeric": {}}
    features["request_use"] = _nonnegative_numeric(_column(requests, "request_use")).fillna(0.0)
    features["request_reserve"] = _nonnegative_numeric(_column(requests, "request_reserve")).fillna(0.0)

    age_source = _column(requests, "年龄") if "年龄" in requests.columns else _column(requests, "年龄(岁)")
    numeric_inputs = {
        "hb": _nonnegative_numeric(_column(requests, "血红蛋白")),
        "hct": _nonnegative_numeric(_column(requests, "红细胞压积")),
        "age": _nonnegative_numeric(age_source.map(parse_age_to_years)),
        "alt": _nonnegative_numeric(_column(requests, "ALT").map(_first_number)),
    }
    for name, values in numeric_inputs.items():
        features[name], state["numeric"][name] = _fit_numeric(values, fit_mask)

    diagnosis = _clean_text(_column(requests, "入院诊断"))
    bleeding = diagnosis.str.contains("出血|创伤|外伤|失血|破裂", regex=True)
    hematologic = diagnosis.str.contains(
        "白血病|贫血|再生障碍|骨髓|血液病|淋巴瘤|血小板|MDS|骨髓增生", regex=True, case=False
    )
    tumor = diagnosis.str.contains("肿瘤|癌|恶性|占位|瘤", regex=True)
    features["diagnosis_bleeding_trauma"] = bleeding.astype(int)
    features["diagnosis_hematologic"] = (~bleeding & hematologic).astype(int)
    features["diagnosis_tumor"] = (~bleeding & ~hematologic & tumor).astype(int)

    history = _clean_text(_column(requests, "病史情况"))
    transfusion_history = history.str.contains("既往输血史|输血史|输血反应史|曾输血", regex=True)
    negated_transfusion_history = history.str.contains(
        "无(?:既往)?输血史|否认.{0,6}输血|未(?:曾)?输过血|无输血反应史", regex=True
    )
    features["prior_transfusion_exposure"] = (transfusion_history & ~negated_transfusion_history).astype(int)

    surgery = _clean_text(_column(requests, "手术名称"))
    no_surgery = surgery.isin(["", "无", "否", "未手术", "无手术"])
    resection = ~no_surgery & surgery.str.contains("切除", regex=False)
    features["surgery_tumor_organ_resection"] = resection.astype(int)
    features["surgery_other"] = (~no_surgery & ~resection).astype(int)

    purpose = _clean_text(_column(requests, "输血要求"))
    surgery_reserve = purpose.str.contains("手术", regex=False) & purpose.str.contains("备血", regex=False)
    features["purpose_surgery_reserve"] = surgery_reserve.astype(int)
    features["purpose_emergency"] = (~surgery_reserve & purpose.str.contains("急救", regex=False)).astype(int)

    department = _clean_text(_column(requests, "科室名称")).str.replace(r"[（(][^）)]*[）)]", "", regex=True)
    hematology = department.str.contains("血液", regex=False)
    high_acuity = department.str.contains("急诊|ICU|重症|监护|感染|传染", regex=True, case=False)
    features["department_hematology"] = hematology.astype(int)
    features["department_high_acuity"] = (~hematology & high_acuity).astype(int)
    return features.loc[:, ORDER_STATIC_COLS], state


# 三、时间划分、数据导出与命令行入口

DEFAULT_DATA_ROOT = Path(__file__).resolve().parent
REQUEST_COLUMNS = {
    "申请编码",
    "ABO血型",
    "输血品种",
    "申请日期",
    "输血科发血日期",
    "撤销日期",
    "撤消标志",
    "是否发血",
    "发血量",
    "申请用血量",
    "申请备血量",
    "血红蛋白",
    "红细胞压积",
    "年龄",
    "ALT",
    "输血要求",
    "入院诊断",
    "病史情况",
    "科室名称",
    "手术名称",
}
INVENTORY_COLUMNS = {"血液类别", "血液名称", "ABO血型", "单位", "血量", "入库日期", "出库日期", "失效日期"}
FOLDS = {
    # Hyperparameter selection is separated from the frozen 2020 test fold.
    # The three-day gap prevents the same delta=1..3 request snapshot from
    # appearing on both sides of the train/evaluation boundary.
    "selection2019": ("2018-12-28", "2019-01-01", "2019-12-28", "validation"),
    "final2020": ("2019-12-28", "2020-01-01", "2020-11-30", "test"),
}
THREE_PERIOD_FOLDS = {
    "study2019_2020": {
        "train_end": "2018-12-28",
        "validation": ("2019-01-01", "2019-12-28"),
        "test": ("2020-01-01", "2020-11-30"),
    }
}
# ``--fold all`` means every active protocol, not every historical fold.
# The two single-evaluation folds above remain available only when named
# explicitly so old derived artifacts can still be audited without making
# 2013--2019 training part of a new run.
ACTIVE_FOLDS = tuple(THREE_PERIOD_FOLDS)


def fold_periods(name):
    """Return one training endpoint and ordered, mutually separated evaluations."""

    if name in FOLDS:
        train_end, eval_start, eval_end, role = FOLDS[name]
        periods = {role: (pd.Timestamp(eval_start), pd.Timestamp(eval_end))}
    elif name in THREE_PERIOD_FOLDS:
        definition = THREE_PERIOD_FOLDS[name]
        train_end = definition["train_end"]
        periods = {
            role: (pd.Timestamp(window[0]), pd.Timestamp(window[1]))
            for role, window in definition.items()
            if role != "train_end"
        }
    else:
        raise ValueError(f"Unknown preprocessing fold: {name}")
    train_end = pd.Timestamp(train_end)
    previous_end = train_end
    for role, (period_start, period_end) in periods.items():
        if role not in {"validation", "test"} or period_end < period_start:
            raise ValueError(f"Invalid {role} period for preprocessing fold {name}")
        if (period_start - previous_end).days != 4:
            raise ValueError(f"Preprocessing fold {name} must keep a three-day boundary gap")
        previous_end = period_end
    return train_end, periods


def split_labels(decision_days, train_start, train_end, evaluation_periods):
    """Assign train/gap/validation/test labels without fitting on held-out dates."""

    days = pd.to_datetime(pd.Series(decision_days), errors="coerce")
    if days.isna().any():
        raise ValueError("Split labels require valid decision dates")
    labels = pd.Series("future", index=days.index, dtype=object)
    labels.loc[days.between(pd.Timestamp(train_start), pd.Timestamp(train_end))] = "train"
    previous_end = pd.Timestamp(train_end)
    for role, (period_start, period_end) in evaluation_periods.items():
        labels.loc[days.gt(previous_end) & days.lt(period_start)] = "gap"
        labels.loc[days.between(period_start, period_end)] = role
        previous_end = period_end
    return labels


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def scaler_state(frame, columns, mask):
    train = frame.loc[mask, columns].astype(float)
    means = train.mean()
    stds = train.std(ddof=0).replace(0, 1).fillna(1)
    if not np.isfinite(means.to_numpy()).all():
        raise ValueError("Cannot fit numeric scaler from missing training values.")
    return {name: {"mean": float(means[name]), "std": float(stds[name])} for name in columns}


def describe(series):
    valid = pd.to_numeric(series, errors="coerce").dropna()
    if valid.empty:
        return {"count": 0, "mean": None, "median": None, "q90": None, "total": None}
    return {
        "count": len(valid),
        "mean": float(valid.mean()),
        "median": float(valid.median()),
        "q90": float(valid.quantile(0.9)),
        "total": float(valid.sum()),
    }


def build_request_activity(req: pd.DataFrame, calendar) -> pd.DataFrame:
    """Daily new-application counts used to construct strictly lagged history."""
    days = _calendar(calendar)
    result = pd.DataFrame({"decision_day": days})
    result["new_applications_count"] = _daily_count(req["application_day"], req["application_day"].notna(), days)
    return result


def build_history(daily: pd.DataFrame, request_activity: pd.DataFrame) -> pd.DataFrame:
    days = _calendar(daily["decision_day"])
    source = daily.set_index("decision_day").reindex(days)
    activity = request_activity.set_index("decision_day").reindex(days)
    result = pd.DataFrame(index=days)
    past_D = source["D"].shift(1)
    result["past_D_lag1"] = past_D
    result["past_D_roll7_mean"] = past_D.rolling(7, min_periods=7).mean()
    result["past_D_roll7_std"] = past_D.rolling(7, min_periods=7).std(ddof=0)
    result["past_D_lag7"] = source["D"].shift(7)
    past_new_D = source["D_new"].shift(1)
    result["past_D_new_lag1"] = past_new_D
    result["past_D_new_roll7_mean"] = past_new_D.rolling(7, min_periods=7).mean()
    past_new_applications = activity["new_applications_count"].shift(1)
    result["past_new_applications_count_lag1"] = past_new_applications
    result["past_new_applications_count_roll7_mean"] = past_new_applications.rolling(7, min_periods=7).mean()
    return result.rename_axis("decision_day").reset_index()


def candidate_aggregates(rows):
    """Compute morning summaries from the blood-centre-visible set A- only."""
    if "delta" not in rows:
        raise ValueError("Patient aggregates require the delta field.")
    rows = rows.loc[rows["delta"].isin(VISIBLE_DELTAS)]
    grouped = rows.groupby("decision_day")
    result = grouped.agg(
        n_orders=("order_idx", "size"),
        hb_mean=("hb", "mean"),
        hb_p10=("hb", lambda s: s.quantile(0.1)),
        hct_mean=("hct", "mean"),
        hct_p10=("hct", lambda s: s.quantile(0.1)),
        request_use_sum=("request_use", "sum"),
        request_use_p90=("request_use", lambda s: s.quantile(0.9)),
        request_reserve_sum=("request_reserve", "sum"),
        request_reserve_p90=("request_reserve", lambda s: s.quantile(0.9)),
    )
    return result.reset_index()


def add_calendar(daily):
    day = daily["decision_day"].dt
    result = pd.DataFrame(index=daily.index)
    for prefix, values, period in (("dow", day.dayofweek, 7), ("doy", day.dayofyear - 1, 365.25)):
        result[f"{prefix}_sin"] = np.sin(2 * np.pi * values / period)
        result[f"{prefix}_cos"] = np.cos(2 * np.pi * values / period)
    result["is_weekend"] = day.dayofweek.ge(5).astype(float)
    return result


def export_fold(out_dir, name, req, snapshots, daily_base, history, order_keys, source_hashes, start, end):

    train_end, evaluation_periods = fold_periods(name)
    fit_indices = snapshots.loc[snapshots.decision_day.between(start, train_end), "order_idx"].unique()
    fit_mask = pd.Series(req.index.isin(fit_indices), index=req.index)
    features, feature_state = build_order_features(req, fit_mask)
    all_rows = snapshots.merge(features, left_on="order_idx", right_index=True, how="left", validate="many_to_one")
    all_rows["order_key"] = all_rows.order_idx.map(order_keys)
    rows = all_rows.loc[all_rows["delta"].isin(VISIBLE_DELTAS)].copy()
    order_num = list(ORDER_NUM_COLS)
    daily = daily_base.loc[daily_base.decision_day.between(start, end)].copy().reset_index(drop=True)
    aggregates = candidate_aggregates(all_rows)
    aggregate_cols = [c for c in aggregates if c != "decision_day"]
    daily = daily.merge(aggregates, on="decision_day", how="left", validate="one_to_one")
    daily[aggregate_cols] = daily[aggregate_cols].fillna(0.0)
    calendar_features = add_calendar(daily)
    daily = pd.concat([daily, calendar_features], axis=1)
    daily = daily.merge(history, on="decision_day", how="left", validate="one_to_one")
    history_cols = [c for c in history if c != "decision_day"]
    day_cols = list(calendar_features) + aggregate_cols + history_cols
    complete_history = daily[history_cols].notna().all(axis=1)
    daily = daily.loc[complete_history].copy().reset_index(drop=True)
    daily["split"] = split_labels(daily["decision_day"], start, train_end, evaluation_periods).to_numpy()
    daily["supervised_eligible"] = (
        daily.demand_observed
        & daily.inventory_observed
        & daily["split"].isin(["train", *evaluation_periods])
    )
    daily["test_is_retrospective"] = daily["split"].eq("test")
    all_rows = all_rows.loc[all_rows["decision_day"].isin(daily["decision_day"])].copy()
    all_rows = all_rows.merge(
        daily[["decision_day", "D", "It", "supervised_eligible", "split", *day_cols]],
        on="decision_day",
        how="left",
        validate="many_to_one",
    )
    rows = all_rows.loc[all_rows["delta"].isin(VISIBLE_DELTAS)].copy()
    if not np.isfinite(rows[order_num + day_cols].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite model inputs; source row contents suppressed.")
    if rows.duplicated(["decision_day", "order_key"]).any():
        raise ValueError("Duplicate derived order snapshots.")
    if all_rows.duplicated(["decision_day", "order_key"]).any():
        raise ValueError("Duplicate full MDCEV patient-day snapshots.")
    observed = daily.demand_observed
    if not np.allclose(daily.loc[observed, "D"], daily.loc[observed, ["D_existing", "D_new"]].sum(axis=1)):
        raise ValueError("Daily demand source decomposition failed.")
    mdcev_daily_demand = all_rows.groupby("decision_day", sort=False)["real_demand"].sum(min_count=1)
    reconstructed = daily.loc[observed, "decision_day"].map(mdcev_daily_demand).fillna(0.0)
    if not np.allclose(
        daily.loc[observed, "D"].to_numpy(dtype=float),
        reconstructed.to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-10,
    ):
        raise ValueError("Full MDCEV patient-day quantities do not reconstruct daily demand exactly.")
    return finish_export(
        out_dir,
        name,
        rows,
        all_rows,
        daily,
        fit_mask,
        feature_state,
        order_num,
        list(ORDER_CAT_COLS),
        day_cols,
        source_hashes,
        start,
        end,
        train_end,
        evaluation_periods,
    )


def finish_export(
    out_dir,
    name,
    rows,
    all_rows,
    daily,
    fit_mask,
    feature_state,
    order_num,
    order_cat,
    day_cols,
    source_hashes,
    start,
    end,
    train_end,
    evaluation_periods,
):
    train_day = daily.decision_day.between(start, train_end)
    train_rows = rows.decision_day.between(start, train_end)
    mdcev_train_rows = all_rows.decision_day.between(start, train_end)
    state = {
        "feature_fit_start": str(start.date()),
        "feature_fit_end": str(train_end.date()),
        "fit_order_count": int(fit_mask.sum()),
        "order_features": feature_state,
        "blood_amount_rule": {
            "request_values_ge_100_divisor": MILLILITRE_TO_UNIT,
            "request_upper_bound": MAX_REQUEST_AMOUNT,
            "issue_upper_bound": None,
        },
        "numeric_scalers": {
            "order": scaler_state(rows, order_num, train_rows),
            "mdcev_order": scaler_state(all_rows, order_num, mdcev_train_rows),
            "day": scaler_state(daily, day_cols, train_day),
            "inventory": scaler_state(daily, ["It"], train_day & daily.inventory_observed),
        },
        "scalers_applied_to_exports": False,
    }
    split = {
        "train_start": str(start.date()),
        "train_end": str(train_end.date()),
        "boundary_separation_days": 3,
        "split_key": "target_day",
    }
    if len(evaluation_periods) == 1:
        role, (eval_start, eval_end) = next(iter(evaluation_periods.items()))
        split.update(
            evaluation_start=str(eval_start.date()),
            evaluation_end=str(eval_end.date()),
            evaluation_role=role,
            evaluation_is_retrospective=role == "test",
        )
    else:
        if set(evaluation_periods) != {"validation", "test"}:
            raise ValueError("A multi-period fold requires validation and test windows")
        validation_start, validation_end = evaluation_periods["validation"]
        test_start, test_end = evaluation_periods["test"]
        split.update(
            validation_start=str(validation_start.date()),
            validation_end=str(validation_end.date()),
            test_start=str(test_start.date()),
            test_end=str(test_end.date()),
            evaluation_roles=["validation", "test"],
            validation_is_retrospective=False,
            test_is_retrospective=True,
        )
    identity = {
        "format": "morning_t_v1",
        "start_day": str(start.date()),
        "end_day": str(end.date()),
        "feature_fit_start": str(start.date()),
        "feature_fit_end": str(train_end.date()),
        "fold": name,
        "sources_sha256": source_hashes,
        "pipeline_sha256": file_hash(__file__),
    }
    excluded = [
        "D",
        "D_existing",
        "D_new",
        "real_demand",
        "tag",
        "q_hist_receipt",
        "inventory_departure",
        "expiry_fallback_departure",
        "order_key",
        "order_idx",
        "split",
        "supervised_eligible",
        "demand_observed",
        "inventory_observed",
        "information_cutoff",
        "target_day",
        "snapshot_day",
        "target_age_days",
        "decision_day",
        "order_label_observed",
        "unknown_issue_records",
        "event_coverage_supported",
        "test_is_retrospective",
        "expiry_fallback_units",
        "inventory_unresolved_records",
        "inventory_unresolved_units",
    ]
    schema = {
        "schema_version": "morning_t_v1",
        "cohort_version": "application_day_delta_0_3_with_visible_A_minus_uncapped_issue",
        "date_col": "decision_day",
        "target_day_col": "target_day",
        "target_col": "D",
        "target_level": "day",
        "target_aggregation": "first",
        "daily_table": "daily_features.csv",
        "order_supervision_table": "order_supervision.csv",
        "mdcev_patient_day_table": "mdcev_patient_days.csv",
        "order_day_target_col": "real_demand",
        "tag_col": "tag",
        "inventory_col": "It",
        "inventory_context_col": "It",
        "order_num_cols": order_num,
        "order_cat_cols": order_cat,
        "day_feature_cols": day_cols,
        "information_groups": {
            # L0: calendar and strictly lagged history; opening inventory is
            # always appended by FoldData and is therefore not listed here.
            "day_context": [
                "dow_sin",
                "dow_cos",
                "doy_sin",
                "doy_cos",
                "is_weekend",
                "past_D_lag1",
                "past_D_roll7_mean",
                "past_D_roll7_std",
                "past_D_lag7",
                "past_D_new_lag1",
                "past_D_new_roll7_mean",
                "past_new_applications_count_lag1",
                "past_new_applications_count_roll7_mean",
            ],
            # L1 adds three morning workload totals without patient tokens.
            "day_basic": ["n_orders", "request_use_sum", "request_reserve_sum"],
            # L2 adds all remaining aggregates of the visible morning set.
            "day_clinical": [
                "hb_mean",
                "hb_p10",
                "hct_mean",
                "hct_p10",
                "request_use_p90",
                "request_reserve_p90",
            ],
            # L3 adds the complete visible patient set at the same input width.
            "order_basic_num": order_num,
            "order_basic_cat": order_cat,
        },
        "excluded_from_model_inputs": excluded,
        "temporal": identity,
        "notes": {
            "timing": "Each application is expanded from delta=0 through issue/cancellation, capped at delta=3.",
            "information_boundary": "data.csv and the 9 patient summaries contain only A- (delta=1,2,3); delta=0 remains in full MDCEV supervision and daily demand.",
            "blood_amounts": "Request values >=100 are divided by 200 and request fields are capped at 20 U; valid observed issue quantities remain uncapped in original U.",
            "D": "Daily demand is the exact sum of processed patient issue quantities in the delta=0..3 panel.",
            "inventory": "Opening stock independently reconstructed. Missing departures use expiry as an approximation, not as an observed departure.",
            "privacy": "Only opaque HMAC order keys and coded categories exported. Data remain sensitive and local. No raw identifiers or clinical free text.",
            "history": "The 8 history fields use only dates strictly before t.",
            "training": "Base features remain in business units; training-only scaler state is saved but not applied to exports.",
        },
    }
    summary = {
        "temporal": identity,
        "final_days": len(daily),
        "final_rows": len(rows),
        "full_mdcev_rows": len(all_rows),
        "empty_candidate_days": int(daily.n_orders.eq(0).sum()),
        "days_with_unknown_demand": int((~daily.demand_observed).sum()),
        "eligible_days": int(daily.supervised_eligible.sum()),
        "invalid_inventory_days": int((~daily.inventory_observed).sum()),
        "feature_fit_training_applications": int(fit_mask.sum()),
        "order_num_dim": len(order_num),
        "order_cat_dim": len(order_cat),
        "day_feature_dim": len(day_cols) + 1,
        "demand": describe(daily.D),
        "inventory": describe(daily.It),
        "candidate_count": describe(daily.n_orders),
        "new_application_demand_fraction": float(daily.D_new.sum() / daily.D.sum()),
        "split_counts": {str(k): int(v) for k, v in daily["split"].value_counts().items()},
        "private_identifiers_exported": False,
    }
    row_cols = [
        "decision_day",
        "target_day",
        "snapshot_day",
        "information_cutoff",
        "order_key",
        "target_age_days",
        "tag",
        "real_demand",
        "order_label_observed",
        "D",
        *order_num,
        *order_cat,
        *day_cols,
        "It",
        "split",
        "supervised_eligible",
    ]
    supervision_cols = [
        "decision_day",
        "target_day",
        "snapshot_day",
        "information_cutoff",
        "order_key",
        "real_demand",
        "tag",
        "order_label_observed",
        "split",
    ]
    mdcev_cols = [
        "decision_day",
        "target_day",
        "snapshot_day",
        "information_cutoff",
        "order_key",
        "real_demand",
        "tag",
        "order_label_observed",
        "D",
        *order_num,
        *order_cat,
        *day_cols,
        "It",
        "split",
        "supervised_eligible",
    ]
    folder = Path(out_dir) / name
    folder.mkdir(exist_ok=False)
    save_json(folder / "manifest.json", {"identity": identity, "complete": False})
    daily_cols = list(
        dict.fromkeys(
            [
                "decision_day",
                "target_day",
                "snapshot_day",
                "information_cutoff",
                "D",
                "D_new",
                "D_existing",
                "It",
                *day_cols,
                "split",
                "supervised_eligible",
                "demand_observed",
                "inventory_observed",
            ]
        )
    )
    for filename, frame in (
        ("data.csv", rows[row_cols]),
        ("daily_features.csv", daily[daily_cols]),
        ("order_supervision.csv", all_rows[supervision_cols]),
        ("mdcev_patient_days.csv", all_rows[mdcev_cols]),
    ):
        frame.to_csv(folder / filename, index=False, encoding="utf-8-sig")
    for filename, content in (
        ("data_feature_schema.json", schema),
        ("data_summary.json", summary),
        ("preprocessing_state.json", state),
        ("split_manifest.json", split),
    ):
        save_json(folder / filename, content)
    artifacts = {p.name: file_hash(p) for p in folder.iterdir() if p.is_file() and p.name != "manifest.json"}
    save_json(folder / "manifest.json", {"identity": identity, "complete": True, "artifacts": artifacts})
    return summary


def main(argv=None):

    parser = argparse.ArgumentParser(description="Create separate local morning-t preprocessing folds.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--fold", choices=["all", *FOLDS, *THREE_PERIOD_FOLDS], default="all")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args(argv)
    data_root = args.data_root.resolve()
    output = (args.output or data_root / "processed").resolve()
    if output.exists():
        raise ValueError("Output already exists. Use a fresh directory; existing data are never overwritten.")
    sources = {"applications": data_root / "申请表明细.csv", "inventory": data_root / "库存明细.csv"}
    hashes_before = {name: file_hash(path) for name, path in sources.items()}
    raw = pd.read_csv(
        sources["applications"], usecols=lambda c: c in REQUEST_COLUMNS, dtype={"申请编码": "string"}, low_memory=False
    )
    req, request_stats = normalize_requests(raw)
    del raw
    inventory_raw = pd.read_csv(sources["inventory"], usecols=lambda c: c in INVENTORY_COLUMNS, low_memory=False)
    output.mkdir(parents=True, exist_ok=False)
    salt = secrets.token_bytes(32)
    (output / ".private_order_key_salt").write_bytes(salt)
    raw_ids = req.get("申请编码", pd.Series(pd.NA, index=req.index, dtype="string")).astype("string")
    fallback_ids = pd.Series("missing-row:" + req.index.astype(str), index=req.index)
    raw_ids = ("source:" + raw_ids).fillna(fallback_ids)
    order_keys = {
        idx: hmac.new(salt, value.encode("utf-8"), hashlib.sha256).hexdigest()[:32] for idx, value in raw_ids.items()
    }
    req = req.drop(columns=["申请编码"], errors="ignore")
    del raw_ids
    start, end = pd.Timestamp("2013-01-18"), pd.Timestamp("2020-11-30")
    calendar = pd.date_range(start - pd.Timedelta(days=28), end)
    daily, demand_stats = build_demand(req, calendar)
    inventory, inventory_stats = build_inventory(inventory_raw, calendar)
    del inventory_raw
    daily = daily.merge(inventory, on="decision_day", how="left", validate="one_to_one")
    activity = build_request_activity(req, calendar)
    history = build_history(daily, activity)
    snapshots = build_snapshots(req, pd.date_range(start, end))
    save_json(
        output / "source_quality.json",
        {
            "requests": request_stats,
            "demand": demand_stats,
            "inventory": inventory_stats,
            "product_scope": "Original O-red request-name and inventory-code scope retained; no new substitution assumptions.",
        },
    )
    summaries = {}
    available_folds = list(ACTIVE_FOLDS)
    for name in available_folds if args.fold == "all" else [args.fold]:
        summaries[name] = export_fold(
            output, name, req, snapshots, daily, history, order_keys, hashes_before, start, end
        )
        print(
            json.dumps(
                {
                    "fold_completed": name,
                    "rows": summaries[name]["final_rows"],
                    "days": summaries[name]["final_days"],
                    "eligible_days": summaries[name]["eligible_days"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    hashes_after = {name: file_hash(path) for name, path in sources.items()}
    if hashes_after != hashes_before:
        raise RuntimeError("A source changed during read-only preprocessing; outputs must not be used.")
    save_json(
        output / "run_manifest.json",
        {
            "complete": True,
            "sources_before_sha256": hashes_before,
            "sources_after_sha256": hashes_after,
            "sources_unchanged": True,
            "folds": list(summaries),
            "source_quality": "source_quality.json",
            "schema": "morning_t_v1",
        },
    )
    print(
        json.dumps(
            {"output_directory": str(output), "sources_unchanged": True, "fold_count": len(summaries)},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
