from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any, ClassVar

import polars as pl
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.utils import estimator_html_repr
from sklearn.utils.estimator_checks import parametrize_with_checks

from functime._frame import TemporalFrame, temporal_transform
from functime.sklearn import BaseTemporalTransformer, sklearn_transformer
from tests.sklearn.test_estimator_contracts import (
    _TRANSFORMER_ONLY_NUMPY_CHECKS,
    assert_temporal_transformer_contracts,
)


@temporal_transform(chronological=False)
def _log_transform(
    columns: Sequence[str],
    *,
    offset: float = 0.0,
    base: float | None = None,
) -> list[pl.Expr]:
    out: list[pl.Expr] = []
    for col in columns:
        shifted = pl.col(col).abs() + offset + 1.0
        expr = shifted.log() if base is None else shifted.log(base=base)
        out.append(expr.alias(col))
    return out


@sklearn_transformer(_log_transform)
class _LogTransformer(BaseTemporalTransformer):
    """Apply a positive log transform to temporal target columns.

    Parameters
    ----------
    time_col : str, default="time"
        Name of the timestamp column.
    entity_col : str or sequence of str or None, default=None
        Column name(s) identifying series entities.
    columns : sequence of str or None, default=None
        Subset of target columns to transform.
    offset : float, default=0.0
        Non-negative offset added before computing logarithms.
    base : float or None, default=None
        Logarithm base; defaults to natural logarithm when ``None``.
    """

    _extra_class_flag: ClassVar[int] = 1
    _ignored_private: int = 0

    offset: float = 0.0
    base: float | None = None


@temporal_transform(chronological=True)
def _lag_feature(columns: Sequence[str], *, lag: int = 1) -> list[pl.Expr]:
    return [pl.col(col).shift(lag).alias(f"{col}_lag_{lag}") for col in columns]


@sklearn_transformer(_lag_feature)
class _LagTransformer(BaseTemporalTransformer):
    """Create chronological lag features per entity or series."""

    lag: int = 1


@temporal_transform(chronological=False, needs_time_col=True, allow_null_time=True)
def _year_feature(_columns: Sequence[str], *, time_col: str) -> list[pl.Expr]:
    return [pl.col(time_col).dt.year().alias("year")]


@sklearn_transformer(_year_feature)
class _YearTransformer(BaseTemporalTransformer):
    """Extract calendar year from the temporal column."""


def _sample_frames() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    df_panel = pl.DataFrame(
        {
            "id": ["a", "a", "b", "b"],
            "time": [1, 2, 1, 2],
            "y": [1.0, 2.0, 10.0, 20.0],
        }
    )
    df_uni = pl.DataFrame({"time": [1, 2, 3], "y": [1.0, 2.0, 3.0]})
    df_multi = pl.DataFrame(
        {
            "store": ["s1", "s1", "s2", "s2"],
            "sku": ["k1", "k1", "k2", "k2"],
            "time": [1, 2, 1, 2],
            "y": [1.0, 2.0, 3.0, 4.0],
        }
    )
    return df_panel, df_uni, df_multi


@parametrize_with_checks(
    [
        _LogTransformer(time_col="time", entity_col="id"),
        _LagTransformer(time_col="time", entity_col="id"),
    ],
    expected_failed_checks=lambda _est: _TRANSFORMER_ONLY_NUMPY_CHECKS,
)
def test_decorated_sklearn_estimator_checks(estimator: Any, check: Any) -> None:
    check(estimator)


@pytest.mark.parametrize(
    "estimator",
    [
        _LogTransformer(time_col="time", entity_col="id", offset=1.0),
        _LagTransformer(time_col="time", entity_col="id", lag=1),
    ],
)
def test_decorated_transformer_contracts_suite(
    estimator: BaseTemporalTransformer,
) -> None:
    df_panel, df_uni, df_multi = _sample_frames()
    assert_temporal_transformer_contracts(
        estimator,
        df_panel,
        df_univariate=df_uni,
        df_multi_entity=df_multi,
    )


def test_stateless_columns_selection_chronological_and_lazy_fit() -> None:
    df = pl.DataFrame(
        {
            "id": ["b", "a", "a", "b"],
            "time": [2, 2, 1, 1],
            "y": [20.0, 2.0, 1.0, 10.0],
            "z": [200.0, 20.0, 10.0, 100.0],
        }
    )
    log_t = _LogTransformer(time_col="time", entity_col="id", columns=["y"])
    assert not hasattr(log_t, "inverse_transform")
    assert not hasattr(log_t, "entity_cols_")
    assert not hasattr(log_t, "columns_")

    out_log = log_t.fit_transform(df)
    assert out_log.get_column("z").to_list() == [200.0, 20.0, 10.0, 100.0]
    assert list(log_t.get_feature_names_out()) == ["id", "time", "y", "z"]

    lag_t = _LagTransformer(time_col="time", entity_col="id", columns=["y"], lag=1)
    out_lag = lag_t.fit_transform(df)
    assert list(lag_t.get_feature_names_out()) == ["id", "time", "y", "z", "y_lag_1"]
    assert out_lag.get_column("y_lag_1").to_list() == [10.0, 1.0, None, None]

    # Stateless _fit_frame stays lazy via schema inference without executing .collect().
    deferred_lf = df.lazy().with_columns(
        pl.col("y").cast(pl.String).str.to_integer().alias("y")
    )
    tf_lazy = TemporalFrame.parse(
        deferred_lf, time_col="time", entity_col="id", columns=["y"]
    )
    lazy_lag = _LagTransformer(time_col="time", entity_col="id", columns=["y"], lag=1)
    lazy_lag._fit_frame(tf_lazy)
    assert lazy_lag.feature_names_out_ == ("id", "time", "y", "z", "y_lag_1")

    # allow_null_time=True and needs_time_col=True propagate from @temporal_transform.
    df_dates = pl.DataFrame(
        {
            "time": [date(2024, 1, 1), None],
            "y": [1.0, 2.0],
        }
    )
    year_t = _YearTransformer(time_col="time")
    out_year = year_t.fit_transform(df_dates)
    assert year_t.get_feature_names_out().tolist() == ["time", "y", "year"]
    assert out_year.get_column("year").to_list() == [2024, None]

    # Invalid `columns` parameter validation.
    with pytest.raises(TypeError, match="sequence"):
        _LogTransformer(time_col="time", columns="y").fit(df)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        _LogTransformer(time_col="time", columns=[]).fit(df)
    with pytest.raises(TypeError, match="non-empty strings"):
        _LogTransformer(time_col="time", columns=["y", ""]).fit(df)
    with pytest.raises(ValueError, match="Duplicate"):
        _LogTransformer(time_col="time", columns=["y", "y"]).fit(df)


def test_pep681_construction_pipeline_column_transformer_and_html_repr() -> None:
    est_pos = _LogTransformer("time", "id", ("y",), 2.0, 10.0)
    assert est_pos.get_params() == {
        "time_col": "time",
        "entity_col": "id",
        "columns": ("y",),
        "offset": 2.0,
        "base": 10.0,
    }

    df_panel, _, _ = _sample_frames()
    pipe = Pipeline(
        [
            ("log", _LogTransformer(time_col="time", entity_col="id", offset=1.0)),
            ("lag", _LagTransformer(time_col="time", entity_col="id", lag=1)),
        ]
    )
    out = pipe.fit_transform(df_panel)
    assert out.columns == ["id", "time", "y", "y_lag_1"]
    assert pipe.get_feature_names_out().tolist() == ["id", "time", "y", "y_lag_1"]

    ct = ColumnTransformer(
        [
            (
                "temporal",
                _LogTransformer(time_col="time", entity_col="id"),
                ["id", "time", "y"],
            )
        ]
    )
    assert ct.fit_transform(df_panel).shape == (4, 3)

    unfitted_html = estimator_html_repr(est_pos)
    assert "_LogTransformer" in unfitted_html
    assert "Pipeline" in estimator_html_repr(pipe.fit(df_panel))


def test_decorator_validation_errors() -> None:
    with pytest.raises(TypeError, match="BaseTemporalTransformer"):

        @sklearn_transformer(_log_transform)  # type: ignore[arg-type]
        class _NotInherited:
            offset: float = 0.0

    with pytest.raises(TypeError, match="BaseTemporalTransformer"):
        sklearn_transformer(_log_transform)(BaseTemporalTransformer)

    with pytest.raises(TypeError, match="define __init__"):

        @sklearn_transformer(_log_transform)
        class _ManualInit(BaseTemporalTransformer):
            offset: float = 0.0

            def __init__(self) -> None:
                super().__init__()

    with pytest.raises(TypeError, match="@temporal_transform"):

        def _plain_fn(columns: Sequence[str]) -> list[pl.Expr]:
            return [pl.col(c) for c in columns]

        @sklearn_transformer(_plain_fn)
        class _BadTargetFn(BaseTemporalTransformer):
            pass

    with pytest.raises(TypeError, match="not accepted"):

        @sklearn_transformer(_log_transform)
        class _UnknownParam(BaseTemporalTransformer):
            unknown_arg: float = 1.0

    @temporal_transform(chronological=True)
    def _req_op(columns: Sequence[str], *, horizon: int) -> list[pl.Expr]:
        return [pl.col(c).shift(-horizon) for c in columns]

    with pytest.raises(TypeError, match="missing required"):

        @sklearn_transformer(_req_op)
        class _MissingRequiredExpr(BaseTemporalTransformer):
            pass

    with pytest.raises(TypeError, match="default value"):

        @sklearn_transformer(_log_transform)
        class _NoDefault(BaseTemporalTransformer):
            offset: float

    with pytest.raises(TypeError, match="mutable default"):

        @sklearn_transformer(_log_transform)
        class _MutableDefault(BaseTemporalTransformer):
            offset: Any = [0.0]

    # Static and fitted annotations do not leak into estimator parameters.
    assert set(_LogTransformer().get_params()) == {
        "time_col",
        "entity_col",
        "columns",
        "offset",
        "base",
    }
