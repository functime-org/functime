from __future__ import annotations

from collections.abc import Sequence

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from functime._frame import TemporalFrame, TemporalTransformSpec, temporal_transform
from functime.sklearn import BaseTemporalTransformer


class _AdditiveShiftTransformer(BaseTemporalTransformer):
    def __init__(
        self,
        *,
        shift: float = 1.0,
        time_col: str = "time",
        entity_col: str | Sequence[str] | None = None,
        columns: Sequence[str] | None = None,
    ) -> None:
        super().__init__(time_col=time_col, entity_col=entity_col, columns=columns)
        self.shift = shift

    def _fit_frame(self, frame: TemporalFrame, y: pl.Series | None = None) -> None:
        self.feature_names_out_ = tuple(frame.columns)

    def _transform_frame(self, frame: TemporalFrame) -> TemporalFrame:
        exprs = [(pl.col(c) + self.shift).alias(c) for c in frame.target_cols]
        return frame.with_exprs(exprs)

    def _inverse_transform_frame(self, frame: TemporalFrame) -> TemporalFrame:
        exprs = [(pl.col(c) - self.shift).alias(c) for c in frame.target_cols]
        return frame.with_exprs(exprs)


class _NonInvertibleTransformer(BaseTemporalTransformer):
    def _fit_frame(self, frame: TemporalFrame, y: pl.Series | None = None) -> None:
        self.feature_names_out_ = tuple(frame.columns)

    def _transform_frame(self, frame: TemporalFrame) -> TemporalFrame:
        return frame


def test_temporal_transform_attaches_spec() -> None:
    @temporal_transform(chronological=True, needs_time_col=True, allow_null_time=True)
    def _kernel(columns: Sequence[str], *, time_col: str) -> list[pl.Expr]:
        return [pl.col(c).alias(c) for c in columns]

    spec = _kernel._temporal_spec  # type: ignore[attr-defined]
    assert isinstance(spec, TemporalTransformSpec)
    assert spec.chronological is True
    assert spec.needs_time_col is True
    assert spec.allow_null_time is True
    assert spec.allow_null_entity is False


def test_base_columns_selection_and_validation() -> None:
    df = pl.DataFrame(
        {"id": ["a", "a"], "time": [1, 2], "y1": [10.0, 20.0], "y2": [1.0, 2.0]}
    )
    est = _AdditiveShiftTransformer(
        shift=5.0, time_col="time", entity_col="id", columns=["y1"]
    )
    out = est.fit_transform(df)
    assert out.get_column("y1").to_list() == [15.0, 25.0]
    assert out.get_column("y2").to_list() == [1.0, 2.0]
    assert est.columns_ == ("y1",)

    for bad_cols, exc_type in (
        ("y1", TypeError),
        (b"y1", TypeError),
        ([""], TypeError),
        ([123], TypeError),
        ([], ValueError),
        (["y1", "y1"], ValueError),
    ):
        bad = _AdditiveShiftTransformer(
            time_col="time",
            entity_col="id",
            columns=bad_cols,  # type: ignore[arg-type]
        )
        with pytest.raises(exc_type):
            bad.fit(df)


def test_base_invertible_gating_roundtrip_and_pandas_output() -> None:
    df = pl.DataFrame(
        {"id": ["a", "a", "b"], "time": [1, 2, 1], "y1": [10.0, 20.0, 30.0]}
    )
    non_inv = _NonInvertibleTransformer(time_col="time", entity_col="id")
    assert not hasattr(non_inv, "inverse_transform")

    inv = _AdditiveShiftTransformer(shift=3.5, time_col="time", entity_col="id")
    assert hasattr(inv, "inverse_transform")
    with pytest.raises(NotFittedError):
        inv.inverse_transform(df)

    transformed = inv.fit_transform(df)
    restored = inv.inverse_transform(transformed)
    assert_frame_equal(restored, df)
    assert clone(inv).get_params() == inv.get_params()

    # Preserves Pandas MultiIndex across transform and inverse_transform.
    pd_df = df.to_pandas().set_index(["id", "time"]).reset_index()
    pd_df.index = pd_df.index + 100
    inv_pd = _AdditiveShiftTransformer(
        shift=2.0, time_col="time", entity_col="id"
    ).set_output(transform="pandas")
    t_pd = inv_pd.fit_transform(pd_df)
    r_pd = inv_pd.inverse_transform(t_pd)
    assert list(r_pd.index) == list(pd_df.index)
    assert r_pd["y1"].tolist() == pd_df["y1"].tolist()
