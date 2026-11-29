from __future__ import annotations

import functools
import importlib
import inspect
import math
from typing import Any, cast

import numpy as np
import polars as pl
from sklearn import get_config
from sklearn.base import BaseEstimator
from sklearn.utils.metaestimators import available_if


class _FunctimeHTMLReprMixin:
    _doc_link_module: str = "functime"

    def __repr__(self, N_CHAR_MAX: int = 700) -> str:
        estimator = cast(BaseEstimator, self)
        params = estimator.get_params(deep=False)
        init_sig = inspect.signature(self.__init__).parameters
        init_defaults = {name: param.default for name, param in init_sig.items()}

        if not any(
            _needs_safe_display(val)
            for val in (*params.values(), *init_defaults.values())
        ):
            return BaseEstimator.__repr__(estimator, N_CHAR_MAX=N_CHAR_MAX)

        # Bypass sklearn's _EstimatorPrettyPrinter when params include Polars expressions or callables,
        # since sklearn invokes `default == inspect._empty` (TypeError on pl.Expr) and raw hex reprs.
        print_changed_only = bool(get_config().get("print_changed_only", True))
        ordered_names = [name for name in init_defaults if name in params]
        ordered_names.extend(name for name in params if name not in init_defaults)

        rendered: list[str] = []
        for name in ordered_names:
            val = params[name]
            is_changed = name not in init_defaults or not _safe_param_equal(
                val, init_defaults[name]
            )
            if not print_changed_only or is_changed:
                rendered.append(f"{name}={_format_param_value(val)!r}")

        text = f"{self.__class__.__name__}({', '.join(rendered)})"
        if len("".join(text.split())) > N_CHAR_MAX and N_CHAR_MAX > 10:
            text = f"{text[: max(0, N_CHAR_MAX - 4)]}...)"
        return text

    @property
    def _doc_link_template(self) -> str:
        return (
            "https://functime-org.github.io/functime/api-reference/"
            "{page}/#{estimator_module}.{estimator_name}"
        )

    def _doc_link_url_param_generator(self) -> dict[str, str]:
        parts = [
            part
            for part in self.__class__.__module__.split(".")
            if not part.startswith("_")
        ]
        page = "-".join(parts[1:]).replace("_", "-") if len(parts) > 1 else "index"
        return {
            "page": page,
            "estimator_module": ".".join(parts),
            "estimator_name": self.__class__.__name__,
        }

    @available_if(lambda _est: _ParamsDict is not None)
    def _get_params_html(self, deep: bool = True, doc_link: str = "") -> Any:
        estimator = cast(BaseEstimator, self)
        out = estimator.get_params(deep=deep)
        init_sig = inspect.signature(self.__init__).parameters
        init_defaults = {name: param.default for name, param in init_sig.items()}

        ordered_names = [name for name in init_defaults if name in out]
        ordered_names.extend(name for name in out if name not in init_defaults)

        non_default_params: list[str] = []
        default_params: list[str] = []
        for name in ordered_names:
            val = out[name]
            if name not in init_defaults or not _safe_param_equal(
                val, init_defaults[name]
            ):
                non_default_params.append(name)
            else:
                default_params.append(name)

        formatted = {
            name: _format_param_value(out[name])
            for name in (*non_default_params, *default_params)
        }
        # estimator_class/doc_link were added to ParamsDict after scikit-learn 1.7.
        extra = {"estimator_class": self.__class__, "doc_link": doc_link}
        return _ParamsDict(
            params=formatted,
            non_default=tuple(non_default_params),
            **{k: v for k, v in extra.items() if k in _PARAMS_DICT_KWARGS},
        )


class _DisplayToken:
    __slots__ = ("_text",)

    def __init__(self, text: str) -> None:
        self._text = text

    def __repr__(self) -> str:
        return self._text


def _is_scalar_nan(val: Any) -> bool:
    return isinstance(val, (float, np.floating)) and math.isnan(float(val))


def _format_callable_label(obj: Any) -> str:
    if isinstance(obj, functools.partial):
        inner = _format_callable_label(obj.func)
        parts = [inner]
        parts.extend(repr(_format_param_value(arg)) for arg in obj.args)
        parts.extend(f"{k}={_format_param_value(v)!r}" for k, v in obj.keywords.items())
        return f"partial({', '.join(parts)})"
    if isinstance(obj, type):
        return obj.__name__
    name = getattr(obj, "__name__", None)
    if isinstance(name, str) and name:
        return name
    return f"{obj.__class__.__name__}(...)"


def _format_param_value(val: Any) -> Any:
    if isinstance(val, BaseEstimator):
        return val
    if isinstance(val, pl.Expr):
        return _DisplayToken(f"pl.Expr({val})")
    if isinstance(val, pl.DataFrame):
        return _DisplayToken(f"pl.DataFrame({val.shape[0]}x{val.shape[1]})")
    if isinstance(val, pl.Series):
        return _DisplayToken(
            f"pl.Series({val.name!r}, len={len(val)}, dtype={val.dtype})"
        )
    if isinstance(val, functools.partial) or (
        callable(val) and not isinstance(val, type)
    ):
        return _DisplayToken(_format_callable_label(val))
    if isinstance(val, tuple):
        return tuple(_format_param_value(item) for item in val)
    if isinstance(val, list):
        return [_format_param_value(item) for item in val]
    if isinstance(val, dict):
        return {k: _format_param_value(v) for k, v in val.items()}
    return val


def _needs_safe_display(val: Any) -> bool:
    if isinstance(val, BaseEstimator):
        return False
    if isinstance(val, (pl.Expr, pl.DataFrame, pl.Series, functools.partial)):
        return True
    if callable(val) and not isinstance(val, type):
        return True
    if isinstance(val, (tuple, list)):
        return any(_needs_safe_display(item) for item in val)
    if isinstance(val, dict):
        return any(_needs_safe_display(item) for item in val.values())
    return False


def _safe_param_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if a is inspect._empty or b is inspect._empty:
        return False
    if isinstance(a, pl.Expr) or isinstance(b, pl.Expr):
        return isinstance(a, pl.Expr) and isinstance(b, pl.Expr) and a.meta.eq(b)
    if isinstance(a, pl.DataFrame) or isinstance(b, pl.DataFrame):
        return (
            isinstance(a, pl.DataFrame) and isinstance(b, pl.DataFrame) and a.equals(b)
        )
    if isinstance(a, pl.Series) or isinstance(b, pl.Series):
        return isinstance(a, pl.Series) and isinstance(b, pl.Series) and a.equals(b)
    if isinstance(a, BaseEstimator) or isinstance(b, BaseEstimator):
        return (
            isinstance(a, BaseEstimator)
            and isinstance(b, BaseEstimator)
            and type(a) is type(b)
            and _safe_param_equal(a.get_params(deep=False), b.get_params(deep=False))
        )
    if isinstance(a, functools.partial) or isinstance(b, functools.partial):
        return (
            isinstance(a, functools.partial)
            and isinstance(b, functools.partial)
            and _safe_param_equal(a.func, b.func)
            and _safe_param_equal(a.args, b.args)
            and _safe_param_equal(a.keywords, b.keywords)
        )
    if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(_safe_param_equal(x, y) for x, y in zip(a, b, strict=True))
        )
    if isinstance(a, dict) or isinstance(b, dict):
        return (
            type(a) is type(b)
            and a.keys() == b.keys()
            and all(_safe_param_equal(a[k], b[k]) for k in a)
        )
    if _is_scalar_nan(a) and _is_scalar_nan(b):
        return True
    if callable(a) or callable(b):
        return bool(a == b)
    try:
        return np.array_equal(a, b)
    except Exception:
        try:
            return bool(a == b)
        except Exception:
            return False


def _load_params_dict() -> Any:
    try:
        mod = importlib.import_module("sklearn.utils._repr_html.params")
    except ImportError:
        return None
    return getattr(mod, "ParamsDict", None)


_ParamsDict: Any = _load_params_dict()
_PARAMS_DICT_KWARGS: frozenset[str] = (
    frozenset(inspect.signature(_ParamsDict).parameters)
    if _ParamsDict is not None
    else frozenset()
)
