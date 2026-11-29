from __future__ import annotations

import contextlib
from collections.abc import Generator, Sequence
from dataclasses import field
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    Self,
    cast,
    dataclass_transform,
)

import narwhals.dependencies as nwd
import narwhals.stable.v2 as nw
import numpy as np
import polars as pl
import sklearn.utils as _sk_utils
import sklearn.utils.validation as _sk_validation
from scipy import sparse
from sklearn import get_config
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from functime._frame import (
    TemporalFrame,
    is_frame_like,
    to_polars_lazy,
    validate_temporal_params,
)

TemporalRegime = Literal["row_stateless", "row_stateful", "entity_reducing"]


class _DataFrameTransformerMixin(
    TransformerMixin, BaseEstimator, auto_wrap_output_keys=None
):
    feature_names_out_: tuple[str, ...]
    _sklearn_output_config: dict[str, str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        kwargs.setdefault("auto_wrap_output_keys", None)
        super().__init_subclass__(**kwargs)

    def __sklearn_tags__(self) -> Any:
        tags = cast(Any, super()).__sklearn_tags__()
        tags.input_tags = _InputTags(
            two_d_array=True,
            categorical=True,
            string=True,
            allow_nan=True,
        )
        tags.requires_fit = True
        return tags

    def fit(self, X: Any, y: Any = None) -> Self:
        """Fit the transformer on an input DataFrame.

        Parameters
        ----------
        X : DataFrame-like
            Input Polars, Pandas, Arrow, or Narwhals DataFrame or LazyFrame.
        y : Any, default=None
            Optional target ignored by unsupervised transformers.

        Returns
        -------
        Self
            The fitted estimator instance.
        """
        self._validate_params()
        df, _ = self._validate_and_to_polars(X, reset=True)
        self.__dict__.pop("feature_names_out_", None)
        self._fit_df(df, y)
        if "feature_names_out_" not in self.__dict__:
            self.feature_names_out_ = tuple(df.columns)
        return self

    def transform(self, X: Any) -> Any:
        """Transform an input DataFrame using the fitted transformer state.

        Parameters
        ----------
        X : DataFrame-like
            Input Polars, Pandas, Arrow, or Narwhals DataFrame or LazyFrame.

        Returns
        -------
        DataFrame
            Transformed output in the configured container format.
        """
        check_is_fitted(self)
        df, pandas_index = self._validate_and_to_polars(X, reset=False)
        out = self._transform_df(df)
        return self._format_df_output(out, pandas_index=pandas_index)

    def fit_transform(self, X: Any, y: Any = None, **fit_params: Any) -> Any:
        """Fit to data and return the transformed DataFrame in a single pass.

        Parameters
        ----------
        X : DataFrame-like
            Input Polars, Pandas, Arrow, or Narwhals DataFrame or LazyFrame.
        y : Any, default=None
            Optional target ignored by unsupervised transformers.
        **fit_params : Any
            Additional parameters accepted for scikit-learn compatibility.

        Returns
        -------
        DataFrame
            Transformed output in the configured container format.
        """
        self._validate_params()
        df, pandas_index = self._validate_and_to_polars(X, reset=True)
        self.__dict__.pop("feature_names_out_", None)
        out = self._fit_transform_df(df, y)
        self.feature_names_out_ = tuple(out.columns)
        return self._format_df_output(out, pandas_index=pandas_index)

    def get_feature_names_out(
        self, input_features: Sequence[str] | np.ndarray | None = None
    ) -> np.ndarray:
        """Get output feature names for transformation.

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Input feature names validated against ``feature_names_in_`` when
            provided.

        Returns
        -------
        np.ndarray
            Array of output column names produced by ``transform``.
        """
        check_is_fitted(self, "feature_names_out_")
        if input_features is not None:
            _check_feature_names_in(self, input_features)
        return np.asarray(self.feature_names_out_, dtype=object)

    def set_output(
        self, *, transform: Literal["default", "pandas", "polars"] | None = None
    ) -> Self:
        """Configure the output container returned by `transform` and `fit_transform`.

        Parameters
        ----------
        transform : {"default", "pandas", "polars"} or None, default=None
            Target output container type. Passing ``None`` leaves the current
            configuration unchanged.

        Returns
        -------
        Self
            The estimator instance.
        """
        if transform is None:
            return self
        if transform not in ("default", "pandas", "polars"):
            raise ValueError(
                f"Unsupported output container {transform!r}. Expected 'default', 'polars', or 'pandas'."
            )
        self._sklearn_output_config = {"transform": transform}
        return self

    def _validate_params(self) -> None:
        return None

    def _validate_and_to_polars(
        self, X: Any, *, reset: bool
    ) -> tuple[pl.DataFrame, Any]:
        df, pandas_index = _coerce_nonempty_polars_df(X)
        _validate_data(self, df, reset=reset, skip_check_array=True)
        return df, pandas_index

    def _resolve_output_format(self) -> str:
        config = getattr(self, "_sklearn_output_config", None)
        if isinstance(config, dict) and "transform" in config:
            return config["transform"]
        return str(get_config().get("transform_output", "default"))

    def _format_df_output(self, df: pl.DataFrame, *, pandas_index: Any = None) -> Any:
        return _format_sklearn_output(
            df, self._resolve_output_format(), pandas_index=pandas_index
        )

    def _fit_df(self, df: pl.DataFrame, y: Any = None) -> None:
        raise NotImplementedError

    def _transform_df(self, df: pl.DataFrame) -> pl.DataFrame:
        raise NotImplementedError

    def _fit_transform_df(self, df: pl.DataFrame, y: Any = None) -> pl.DataFrame:
        self._fit_df(df, y)
        return self._transform_df(df)


@dataclass_transform(eq_default=False, order_default=False, field_specifiers=(field,))
class _TemporalParamsBase(_DataFrameTransformerMixin):
    pass


class BaseTemporalTransformer(_TemporalParamsBase):
    """Base class for scikit-learn-compatible temporal transformers.

    Operates uniformly across univariate time series (``entity_col=None``)
    and multi-entity panels (``entity_col=...``) while keeping internal
    computations lazy in Polars until collecting at the scikit-learn boundary.

    Parameters
    ----------
    time_col : str, default="time"
        Name of the timestamp column.
    entity_col : str or sequence of str or None, default=None
        Column name(s) identifying series entities, or ``None`` for univariate
        time series.
    columns : sequence of str or None, default=None
        Subset of target columns to transform. Defaults to all non-axis
        columns when ``None``.

    Notes
    -----
    All temporal transformer estimators—including classes wrapped by
    ``@sklearn_transformer``—must inherit explicitly from
    ``BaseTemporalTransformer`` for three reasons:

    1. **Python runtime, pickling, and cloning:** Mutating ``__bases__``
       raises ``TypeError`` in CPython because the C-level deallocator differs
       from ``object``, and returning a dynamically synthesized wrapper class
       breaks ``pickle``, ``sklearn.base.clone``, and ``super()``. Explicit
       inheritance allows decorators to configure the class cleanly in place.
    2. **Static typing and IDE support:** PEP 681 ``@dataclass_transform``
       describes generated ``__init__`` signatures, but cannot inject
       inherited methods such as ``fit``, ``transform``, ``fit_transform``,
       ``set_output``, or ``get_feature_names_out`` onto an unrelated class.
    3. **Immediate scikit-learn clarity:** The class signature makes
       ``BaseEstimator`` and ``TransformerMixin`` compatibility explicit for
       ``Pipeline``, ``ColumnTransformer``, and ``FeatureUnion`` usage.
    """

    _temporal_regime: ClassVar[TemporalRegime] = "row_stateless"
    _allow_null_time: ClassVar[bool] = False
    _allow_null_entity: ClassVar[bool] = False

    time_col: str = "time"
    entity_col: str | Sequence[str] | None = None
    columns: Sequence[str] | None = None
    if TYPE_CHECKING:
        entity_cols_: tuple[str, ...] = field(init=False)
        columns_: tuple[str, ...] = field(init=False)

    def __init__(
        self,
        time_col: str = "time",
        entity_col: str | Sequence[str] | None = None,
        columns: Sequence[str] | None = None,
    ) -> None:
        self.time_col = time_col
        self.entity_col = entity_col
        self.columns = columns

    def fit(self, X: Any, y: Any = None) -> Self:
        """Fit the temporal transformer on an input DataFrame.

        Parameters
        ----------
        X : DataFrame-like
            Input Polars, Pandas, Arrow, or Narwhals DataFrame or LazyFrame.
        y : Any, default=None
            Optional target ignored by unsupervised transformers.

        Returns
        -------
        Self
            The fitted estimator instance.
        """
        self._validate_params()
        with _clear_fitted_state_on_error(self):
            frame, _ = self._validate_and_parse_frame(X, reset=True)
            self.__dict__.pop("feature_names_out_", None)
            self._fit_frame(frame, y)
            if "feature_names_out_" not in self.__dict__:
                # Resolve from the lazy output schema so fit() agrees with fit_transform() for column-adding cores.
                self.feature_names_out_ = tuple(
                    self._transform_frame(frame).lf.collect_schema().names()
                )
        return self

    def transform(self, X: Any) -> Any:
        """Transform a temporal DataFrame using the fitted transformer state.

        Parameters
        ----------
        X : DataFrame-like
            Input Polars, Pandas, Arrow, or Narwhals DataFrame or LazyFrame.

        Returns
        -------
        DataFrame
            Transformed output in the configured container format.
        """
        check_is_fitted(self)
        frame, pandas_index = self._validate_and_parse_frame(X, reset=False)
        out_df = self._transform_frame(frame).collect()
        return self._format_df_output(out_df, pandas_index=pandas_index)

    def fit_transform(self, X: Any, y: Any = None, **fit_params: Any) -> Any:
        """Fit to temporal data and return the transformed DataFrame in a single pass.

        Parameters
        ----------
        X : DataFrame-like
            Input Polars, Pandas, Arrow, or Narwhals DataFrame or LazyFrame.
        y : Any, default=None
            Optional target ignored by unsupervised transformers.
        **fit_params : Any
            Additional parameters accepted for scikit-learn compatibility.

        Returns
        -------
        DataFrame
            Transformed output in the configured container format.
        """
        self._validate_params()
        with _clear_fitted_state_on_error(self):
            frame, pandas_index = self._validate_and_parse_frame(X, reset=True)
            self.__dict__.pop("feature_names_out_", None)
            out_df = self._fit_transform_frame(frame, y).collect()
            self.feature_names_out_ = tuple(out_df.columns)
        return self._format_df_output(out_df, pandas_index=pandas_index)

    def _is_invertible(self) -> bool:
        return (
            type(self)._inverse_transform_frame
            is not BaseTemporalTransformer._inverse_transform_frame
        )

    @available_if(lambda self: self._is_invertible())
    def inverse_transform(self, X: Any) -> Any:
        """Invert the transformation using the fitted transformer state.

        Parameters
        ----------
        X : DataFrame-like
            Input Polars, Pandas, Arrow, or Narwhals DataFrame or LazyFrame.

        Returns
        -------
        DataFrame
            Reconstructed DataFrame in the configured container format.
        """
        check_is_fitted(self)
        frame, pandas_index = self._validate_and_parse_frame(X, reset=False)
        out_df = self._inverse_transform_frame(frame).collect()
        return self._format_df_output(out_df, pandas_index=pandas_index)

    def _validate_params(self) -> None:
        validate_temporal_params(self.time_col, self.entity_col)
        if self.columns is None:
            return
        if isinstance(self.columns, (str, bytes, bytearray)) or not isinstance(
            self.columns, Sequence
        ):
            raise TypeError(
                "`columns` must be a sequence of non-empty strings or None."
            )
        cols = tuple(self.columns)
        if not cols:
            raise ValueError(
                "`columns` sequence cannot be empty; pass None to select all target columns."
            )
        if any(not isinstance(col, str) or not col for col in cols):
            raise TypeError("All entries in `columns` must be non-empty strings.")
        if len(set(cols)) != len(cols):
            raise ValueError(f"Duplicate column names in `columns`: {cols}.")

    def _validate_and_parse_frame(
        self, X: Any, *, reset: bool
    ) -> tuple[TemporalFrame, Any]:
        df, pandas_index = _coerce_nonempty_polars_df(X)
        if reset:
            # Parse temporal columns before validate_data so failed fit leaves no partial fitted attrs.
            frame = TemporalFrame.parse(
                df,
                time_col=self.time_col,
                entity_col=self.entity_col,
                columns=self.columns,
                allow_null_time=self._allow_null_time,
                allow_null_entity=self._allow_null_entity,
            )
            _validate_data(self, df, reset=True, skip_check_array=True)
            self.entity_cols_ = frame.entity_cols
            self.columns_ = frame.target_cols
            return frame, pandas_index

        _validate_data(self, df, reset=False, skip_check_array=True)
        frame = TemporalFrame.parse(
            df,
            time_col=self.time_col,
            entity_col=self.entity_col,
            columns=self.columns_,
            allow_null_time=self._allow_null_time,
            allow_null_entity=self._allow_null_entity,
        )
        return frame, pandas_index

    def _fit_frame(self, frame: TemporalFrame, y: Any = None) -> None:
        raise NotImplementedError

    def _transform_frame(self, frame: TemporalFrame) -> TemporalFrame:
        raise NotImplementedError

    def _inverse_transform_frame(self, frame: TemporalFrame) -> TemporalFrame:
        raise NotImplementedError

    def _fit_transform_frame(
        self, frame: TemporalFrame, y: Any = None
    ) -> TemporalFrame:
        self._fit_frame(frame, y)
        return self._transform_frame(frame)


class _TemporalRegressorMixin(RegressorMixin, BaseEstimator):
    time_col: str
    entity_col: str | Sequence[str] | None

    def __sklearn_tags__(self) -> Any:
        tags = cast(Any, super()).__sklearn_tags__()
        tags.estimator_type = "regressor"
        tags.target_tags = _TargetTags(required=True, one_d_labels=True)
        tags.input_tags = _InputTags(
            two_d_array=True,
            categorical=True,
            string=True,
            allow_nan=True,
        )
        tags.requires_fit = True
        return tags


def _coerce_nonempty_polars_df(X: Any) -> tuple[pl.DataFrame, Any]:
    if sparse.issparse(X):
        raise TypeError(
            "Sparse matrices and arrays are not supported; pass a dense DataFrame."
        )
    if nwd.is_into_series(X) or (
        not is_frame_like(X) and hasattr(X, "ndim") and X.ndim == 1
    ):
        raise ValueError(
            "Expected a 2D DataFrame; got 1D input. Reshape your data or pass a DataFrame."
        )
    if not is_frame_like(X):
        # Preserve sklearn's empty-input ValueError contract before rejecting non-DataFrames.
        if hasattr(X, "shape") and len(X.shape) == 2:
            if X.shape[0] == 0:
                raise ValueError(
                    f"Found array with 0 sample(s) (shape={X.shape}) while a minimum of 1 is required."
                )
            if X.shape[1] == 0:
                raise ValueError(
                    f"Found array with 0 feature(s) (shape={X.shape}) while a minimum of 1 is required."
                )
        raise TypeError(
            f"Expected a Polars, Pandas, Arrow, or Narwhals DataFrame; got {type(X).__name__}."
        )

    pandas_index = _capture_pandas_index(X)
    # Eagerly convert LazyFrame/Narwhals inputs before validate_data so feature names are always recorded.
    if isinstance(X, pl.DataFrame):
        df = X
    elif pandas_index is not None:
        # The index is restored on output, so the core's dropped-index guard does not apply here.
        df = nw.from_native(cast(Any, X), eager_only=True).to_polars()
    else:
        df = to_polars_lazy(X).collect()
    if df.height == 0:
        raise ValueError(
            f"Found DataFrame with 0 sample(s) (shape={df.shape}) while a minimum of 1 is required."
        )
    if df.width == 0:
        raise ValueError(
            f"Found DataFrame with 0 feature(s) (shape={df.shape}) while a minimum of 1 is required."
        )
    return df, pandas_index


@contextlib.contextmanager
def _clear_fitted_state_on_error(estimator: Any) -> Generator[None]:
    try:
        yield
    except BaseException:
        # A partially fitted estimator would pass check_is_fitted and fail later with AttributeError.
        for attr in [
            k for k in vars(estimator) if k.endswith("_") and not k.startswith("_")
        ]:
            delattr(estimator, attr)
        raise


def _capture_pandas_index(X: Any) -> Any:
    if nwd.is_narwhals_dataframe(X):
        native = X.to_native()
        return (
            nw.maybe_get_index(nw.from_native(X, eager_only=True))
            if nwd.is_pandas_like_dataframe(native)
            else None
        )
    if not nwd.is_narwhals_lazyframe(X) and nwd.is_pandas_like_dataframe(X):
        return nw.maybe_get_index(nw.from_native(X, eager_only=True))
    return None


def _format_sklearn_output(
    df: pl.DataFrame, output_format: str, *, pandas_index: Any = None
) -> Any:
    if output_format in ("default", "polars"):
        return df
    if output_format == "pandas":
        pdf = df.to_pandas()
        if pandas_index is not None and len(pandas_index) == len(pdf):
            # Restore original Pandas Index/MultiIndex without importing pandas in functime._frame.
            pdf.index = pandas_index
        return pdf
    raise ValueError(
        f"Unsupported output container {output_format!r}. Expected 'default', 'polars', or 'pandas'."
    )


# Pyrefly's bundled scikit-learn stubs predate 1.6 tags/validate_data APIs.
_InputTags: Any = cast(Any, _sk_utils).InputTags
_TargetTags: Any = cast(Any, _sk_utils).TargetTags
_check_feature_names_in: Any = cast(Any, _sk_validation)._check_feature_names_in
_validate_data: Any = cast(Any, _sk_validation).validate_data
