from __future__ import annotations

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from functime._frame import TemporalFrame


def test_group_agg_chronological_eager_and_lazy_inputs() -> None:
    df = pl.DataFrame(
        {
            "id": ["b", "a", "a", "b"],
            "t": [2, 2, 1, 1],
            "y": [20.0, 2.0, 1.0, 10.0],
        }
    )
    agg_exprs = [pl.col("y").diff(1).last().alias("last_diff")]

    out_from_eager_lf = TemporalFrame.parse(
        df, time_col="t", entity_col="id"
    ).group_agg(agg_exprs, chronological=True)
    out_from_lazy_lf = TemporalFrame.parse(
        df.lazy(), time_col="t", entity_col="id"
    ).group_agg(agg_exprs, chronological=True)
    assert isinstance(out_from_eager_lf, pl.LazyFrame)
    assert isinstance(out_from_lazy_lf, pl.LazyFrame)

    out_eager = out_from_eager_lf.collect().sort("id")
    assert out_eager.get_column("last_diff").to_list() == [1.0, 10.0]
    assert_frame_equal(out_from_lazy_lf.collect().sort("id"), out_eager)

    # Univariate group_agg.
    df_u = df.filter(pl.col("id") == "a").drop("id")
    out_u_lf = TemporalFrame.parse(df_u, time_col="t").group_agg(
        agg_exprs, chronological=True
    )
    assert isinstance(out_u_lf, pl.LazyFrame)
    assert out_u_lf.collect().get_column("last_diff").to_list() == [1.0]


def test_join_state_univariate_panel_dtypes_and_handle_unknown() -> None:
    df = pl.DataFrame({"t": [1, 2, 3], "y": [10.0, 20.0, 30.0]})
    stats_uni = pl.DataFrame(
        {"mean_y": [20.0], "null_stat": pl.Series([None], dtype=pl.Float64)}
    )
    out_uni = TemporalFrame.parse(df, time_col="t").join_state(stats_uni).collect()
    assert out_uni.schema["mean_y"] == pl.Float64
    assert out_uni.schema["null_stat"] == pl.Float64
    assert out_uni.get_column("mean_y").to_list() == [20.0, 20.0, 20.0]

    with pytest.raises(ValueError, match="1-row"):
        TemporalFrame.parse(df, time_col="t").join_state(
            pl.DataFrame({"mean_y": [1.0, 2.0]})
        )

    # Panel join preserves order, String/Categorical/Enum dtypes, and integer widths.
    enum_ab = pl.Enum(["a", "b"])
    df_typed = pl.DataFrame(
        {
            "id": pl.Series(["b", "a", "b"], dtype=enum_ab),
            "t": [2, 1, 1],
            "__ft_join_id_0": [1, 2, 3],
            "y": [1.0, 2.0, 3.0],
        }
    )
    stats_typed = pl.DataFrame(
        {"id": pl.Series(["a", "b"], dtype=pl.String), "offset": [10.0, 20.0]}
    )
    aligned_tf = TemporalFrame.parse(
        df_typed, time_col="t", entity_col="id"
    ).join_state(stats_typed)
    assert isinstance(aligned_tf.lf, pl.LazyFrame)
    aligned = aligned_tf.collect()
    assert aligned.schema["id"] == enum_ab
    assert aligned.columns == ["id", "t", "__ft_join_id_0", "y", "offset"]
    assert aligned.get_column("offset").to_list() == [20.0, 10.0, 20.0]

    df_int = pl.DataFrame(
        {"id": pl.Series([2, 1], dtype=pl.Int32), "t": [1, 1], "y": [1.0, 2.0]}
    )
    stats_int = pl.DataFrame(
        {"id": pl.Series([1, 2], dtype=pl.Int64), "offset": [5.0, 6.0]}
    )
    aligned_int = (
        TemporalFrame.parse(df_int, time_col="t", entity_col="id")
        .join_state(stats_int)
        .collect()
    )
    assert aligned_int.schema["id"] == pl.Int32
    assert aligned_int.get_column("offset").to_list() == [6.0, 5.0]

    # handle_unknown modes work cleanly even when initialized from LazyFrame.
    df_unknown = pl.DataFrame({"id": ["a", "b"], "t": [1, 1], "y": [1.0, 2.0]})
    stats_partial = pl.DataFrame({"id": ["a"], "offset": [10.0]})
    for mode in ("global", "identity", "null"):
        joined = (
            TemporalFrame.parse(df_unknown.lazy(), time_col="t", entity_col="id")
            .join_state(stats_partial, handle_unknown=mode)
            .collect()
        )
        assert joined.get_column("offset").to_list() == [10.0, None]

    with pytest.raises(ValueError, match="unseen entity key"):
        TemporalFrame.parse(
            df_unknown.lazy(), time_col="t", entity_col="id"
        ).join_state(stats_partial, handle_unknown="error")
    with pytest.raises(ValueError, match="handle_unknown"):
        TemporalFrame.parse(df_unknown, time_col="t", entity_col="id").join_state(
            stats_partial,
            handle_unknown="invalid",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="Incompatible dtypes"):
        TemporalFrame.parse(df_unknown, time_col="t", entity_col="id").join_state(
            pl.DataFrame({"id": [1], "offset": [10.0]})
        )


def test_join_state_rejects_ambiguous_state() -> None:
    df = pl.DataFrame({"id": ["a", "b"], "t": [1, 1], "y": [1.0, 2.0]})
    tf = TemporalFrame.parse(df, time_col="t", entity_col="id")

    with pytest.raises(ValueError, match="duplicate entity keys"):
        tf.join_state(pl.DataFrame({"id": ["a", "a", "b"], "offset": [1.0, 2.0, 3.0]}))
    with pytest.raises(ValueError, match="already exist"):
        tf.join_state(pl.DataFrame({"id": ["a", "b"], "y": [0.0, 0.0]}))
    with pytest.raises(ValueError, match="missing entity"):
        tf.join_state(pl.DataFrame({"offset": [1.0]}))

    uni = TemporalFrame.parse(df.drop("id"), time_col="t")
    with pytest.raises(ValueError, match="already exist"):
        uni.join_state(pl.DataFrame({"y": [0.0]}))

    df_i8 = pl.DataFrame(
        {"id": pl.Series([1, 2], dtype=pl.Int8), "t": [1, 1], "y": [1.0, 2.0]}
    )
    with pytest.raises(TypeError, match="do not fit"):
        TemporalFrame.parse(df_i8, time_col="t", entity_col="id").join_state(
            pl.DataFrame({"id": pl.Series([1, 300], dtype=pl.Int64), "o": [0.0, 0.0]})
        )


_ENTITY_DTYPES = {
    "String": pl.String,
    "Categorical": pl.Categorical,
    "Categorical[ns]": pl.Categorical(pl.Categories("functime_test_ns")),
    "Enum": pl.Enum(["a", "b", "c"]),
    "Int32": pl.Int32,
}


def _entity_series(values: list[str], dtype: pl.DataType) -> pl.Series:
    if dtype.is_integer():
        return pl.Series([ord(v) for v in values], dtype=dtype)
    return pl.Series(values, dtype=dtype)


@pytest.mark.parametrize("input_dtype", _ENTITY_DTYPES.values(), ids=_ENTITY_DTYPES)
@pytest.mark.parametrize("state_dtype", _ENTITY_DTYPES.values(), ids=_ENTITY_DTYPES)
def test_join_state_across_entity_dtypes(
    input_dtype: pl.DataType, state_dtype: pl.DataType
) -> None:
    df = pl.DataFrame(
        {
            "id": _entity_series(["b", "c", "a", "b"], input_dtype),
            "t": [1, 1, 1, 2],
            "y": [1.0, 2.0, 3.0, 4.0],
        }
    )
    # "c" is unseen at fit time.
    stats = pl.DataFrame(
        {"id": _entity_series(["a", "b"], state_dtype), "mu": [10.0, 20.0]}
    )
    tf = TemporalFrame.parse(df, time_col="t", entity_col="id")
    if input_dtype.is_integer() != state_dtype.is_integer():
        with pytest.raises(TypeError, match="Incompatible dtypes"):
            tf.join_state(stats)
        return

    out = tf.join_state(stats).collect()
    assert out.schema["id"] == input_dtype
    assert out.columns == ["id", "t", "y", "mu"]
    assert out.get_column("mu").to_list() == [20.0, None, 10.0, 20.0]
    with pytest.raises(ValueError, match="unseen entity key"):
        tf.join_state(stats, handle_unknown="error")


def test_join_state_enum_with_different_categories() -> None:
    fitted = pl.Enum(["a", "b", "z"])
    stats = pl.DataFrame(
        {"id": pl.Series(["a", "b", "z"], dtype=fitted), "mu": [1.0, 2.0, 3.0]}
    )
    # Predict-time Enum adds "new" and drops the fitted "z": neither may break the join.
    predict = pl.Enum(["new", "b", "a"])
    df = pl.DataFrame(
        {
            "id": pl.Series(["new", "a", "b"], dtype=predict),
            "t": [1, 1, 1],
            "y": [0.0] * 3,
        }
    )
    tf = TemporalFrame.parse(df, time_col="t", entity_col="id")
    out = tf.join_state(stats).collect()
    assert out.schema["id"] == predict
    assert out.get_column("mu").to_list() == [None, 1.0, 2.0]

    known = TemporalFrame.parse(df.slice(1), time_col="t", entity_col="id")
    assert known.join_state(stats, handle_unknown="error").collect().height == 2


def test_join_state_multi_entity_mixed_dtypes() -> None:
    df = pl.DataFrame(
        {
            "store": pl.Series(["s1", "s1", "s2"], dtype=pl.Enum(["s1", "s2"])),
            "item": pl.Series([1, 2, 1], dtype=pl.Int16),
            "t": [1, 1, 1],
            "y": [0.0] * 3,
        }
    )
    stats = pl.DataFrame(
        {
            "store": ["s1", "s2", "s9"],
            "item": pl.Series([1, 1, 1], dtype=pl.Int64),
            "mu": [1.0, 2.0, 9.0],
        }
    )
    out = (
        TemporalFrame.parse(df, time_col="t", entity_col=["store", "item"])
        .join_state(stats)
        .collect()
    )
    assert out.schema["store"] == df.schema["store"]
    assert out.schema["item"] == pl.Int16
    assert out.get_column("mu").to_list() == [1.0, None, 2.0]
