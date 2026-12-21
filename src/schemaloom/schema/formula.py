"""Safe evaluation of the ``formula`` of a ``derived`` field.

A schema may come from a stranger or from a model, so a formula is never run as Python. It is
parsed with :mod:`ast` and evaluated here node by node: anything outside the short list below
(attributes, indexing, lambdas, other calls) is rejected when the schema loads.

Allowed: field names, numbers, text, ``True``/``False``/``None``, ``+ - * / // %``,
comparisons, ``in`` with a list, ``and``/``or``/``not``, ``a if condition else b`` and the
functions in :data:`FUNCTIONS`. There is no power operator, and sizes are capped, because a
few characters of either could otherwise exhaust memory.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
from typing import Any

_MAX_LENGTH = 500
_MAX_INT_BITS = 256
_MAX_TEXT = 10_000


class FormulaError(ValueError):
    """A formula that is malformed, or that cannot be computed for a row."""


class FormulaTypeError(FormulaError):
    """A formula that combines values of the wrong type, whatever the row holds."""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float))


def _round(value: Any, digits: int = 0) -> Any:
    # Without a bound, a large negative digit count makes Python build a huge power of ten.
    if not isinstance(digits, int) or not 0 <= digits <= 15:
        raise FormulaError("round() takes a whole number of decimals from 0 to 15")
    return round(value, digits) if digits else round(value)


def _text(function: Callable[[str], str]) -> Callable[[Any], str]:
    def apply(value: Any) -> str:
        if not isinstance(value, str):
            raise TypeError("expected text")
        return function(value)

    return apply


FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "days": lambda count: timedelta(days=count),
    "float": float,
    "int": int,
    "lower": _text(str.lower),
    "max": max,
    "min": min,
    "round": _round,
    "str": str,
    "upper": _text(str.upper),
}
"""The functions a formula may call, by name."""

_ARITHMETIC: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_COMPARISONS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda item, container: item in container,
    ast.NotIn: lambda item, container: item not in container,
}

_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Not: operator.not_,
}


class Formula:
    """A parsed and checked formula.

    Attributes:
        fields: The field names it reads, in order of appearance and without repeats.
        mentions_none: Whether ``None`` is written in it, so that it may be its result.
    """

    def __init__(self, text: str) -> None:
        """Parse ``text``, accepting only the supported syntax.

        Raises:
            FormulaError: If it is not a valid expression or uses anything unsupported.
        """
        if len(text) > _MAX_LENGTH:
            raise FormulaError(f"a formula may have at most {_MAX_LENGTH} characters")
        try:
            self._root = ast.parse(text.strip(), mode="eval").body
            names: list[str] = []
            _check(self._root, names)
        except SyntaxError as exc:
            raise FormulaError(f"formula {text!r} is not a valid expression: {exc.msg}") from exc
        except (ValueError, RecursionError, MemoryError) as exc:
            if isinstance(exc, FormulaError):
                raise FormulaError(f"formula {text!r}: {exc}") from None
            raise FormulaError(f"formula {text!r} cannot be parsed") from exc
        self.text = text
        self.fields = list(dict.fromkeys(names))
        self.mentions_none = any(
            isinstance(node, ast.Constant) and node.value is None for node in ast.walk(self._root)
        )

    def evaluate(self, row: Mapping[str, Any]) -> Any:
        """Compute the formula for one row.

        Args:
            row: Values by field name; must hold every name in :attr:`fields`.

        Returns:
            The computed value.

        Raises:
            FormulaTypeError: If it combines values of the wrong type.
            FormulaError: If it cannot be computed (a division by zero, for example).
        """
        try:
            return _evaluate(self._root, row)
        except FormulaError as exc:
            raise type(exc)(f"formula {self.text!r}: {exc}") from None
        except TypeError as exc:
            raise FormulaTypeError(f"formula {self.text!r}: {exc}") from exc
        except (ArithmeticError, ValueError) as exc:
            raise FormulaError(f"formula {self.text!r}: {exc}") from exc


def coerce(value: Any, dtype: str) -> Any:
    """Return ``value`` as ``dtype``, converting only a whole number to ``float``.

    Args:
        value: The computed value; ``None`` is always allowed.
        dtype: One of ``string``, ``int``, ``float``, ``bool``, ``datetime``.

    Raises:
        TypeError: If ``value`` is of another type.
    """
    if value is None:
        return None
    is_bool = isinstance(value, bool)  # bool is an int subclass
    if dtype == "float" and _is_number(value) and not is_bool:
        return float(value)
    if (
        (dtype == "int" and isinstance(value, int) and not is_bool)
        or (dtype == "bool" and is_bool)
        or (dtype == "string" and isinstance(value, str))
        or (dtype == "datetime" and isinstance(value, datetime))
    ):
        return value
    raise TypeError(f"{value!r} ({type(value).__name__}) is not of dtype {dtype!r}")


def _check(node: ast.AST, names: list[str]) -> None:
    """Reject unsupported syntax under ``node``, collecting field names into ``names``."""
    children: list[ast.AST]
    if isinstance(node, ast.Name):
        names.append(node.id)
        return
    if isinstance(node, ast.Constant):
        if node.value is not None and not isinstance(node.value, (bool, int, float, str)):
            raise FormulaError(f"{node.value!r} is not supported")
        return
    if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
        children = [node.left, node.right]
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        children = [node.operand]
    elif isinstance(node, ast.BoolOp):
        children = list(node.values)
    elif isinstance(node, ast.IfExp):
        children = [node.test, node.body, node.orelse]
    elif isinstance(node, ast.Compare) and all(type(op) in _COMPARISONS for op in node.ops):
        children = [node.left]
        for op, right in zip(node.ops, node.comparators):
            # The only place a list makes sense; elsewhere it could not be exported.
            is_list = isinstance(op, (ast.In, ast.NotIn)) and isinstance(
                right, (ast.List, ast.Tuple)
            )
            children.extend(right.elts if is_list else [right])
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            raise FormulaError(f"only these functions exist: {', '.join(sorted(FUNCTIONS))}")
        if node.keywords or not node.args:
            raise FormulaError(f"{node.func.id}() takes plain values, such as {node.func.id}(x)")
        children = list(node.args)
    elif isinstance(node, ast.Attribute):
        raise FormulaError(
            f"{ast.unparse(node)!r} is not supported; a formula reads fields of its own row only"
        )
    else:
        kind = type(getattr(node, "op", node)).__name__
        raise FormulaError(f"{ast.unparse(node)!r} is not supported ({kind})")
    for child in children:
        _check(child, names)


def _evaluate(node: ast.AST, row: Mapping[str, Any]) -> Any:
    """Evaluate a node already accepted by :func:`_check`."""
    if isinstance(node, ast.Constant):
        return _bounded(node.value)
    if isinstance(node, ast.Name):
        return row[node.id]
    if isinstance(node, ast.IfExp):
        return _evaluate(node.body if _evaluate(node.test, row) else node.orelse, row)
    if isinstance(node, ast.BoolOp):
        stop_at = isinstance(node.op, ast.Or)
        value: Any = None
        for part in node.values:
            value = _evaluate(part, row)
            if bool(value) is stop_at:
                break
        return value
    if isinstance(node, ast.Compare):
        left = _evaluate(node.left, row)
        for op, comparator in zip(node.ops, node.comparators):
            right = (
                [_evaluate(item, row) for item in comparator.elts]
                if isinstance(comparator, (ast.List, ast.Tuple))
                else _evaluate(comparator, row)
            )
            if not _COMPARISONS[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.UnaryOp):
        return _UNARY[type(node.op)](_evaluate(node.operand, row))
    if isinstance(node, ast.BinOp):
        left, right = _evaluate(node.left, row), _evaluate(node.right, row)
        # Python gives text its own meaning for these ("ab" * 10**9, "%99999999d" % 1).
        if not isinstance(node.op, (ast.Add, ast.Sub)) and not (
            _is_number(left) and _is_number(right)
        ):
            raise FormulaTypeError("* / // and % work on numbers only")
        return _bounded(_ARITHMETIC[type(node.op)](left, right))
    assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    return _bounded(FUNCTIONS[node.func.id](*(_evaluate(arg, row) for arg in node.args)))


def _bounded(value: Any) -> Any:
    """Return ``value`` unless it is too large, or a number JSON and SQL cannot store."""
    if isinstance(value, float) and not math.isfinite(value):
        raise FormulaError("the result is not a finite number")
    if isinstance(value, int) and value.bit_length() > _MAX_INT_BITS:
        raise FormulaError("the result is too large")
    if isinstance(value, str) and len(value) > _MAX_TEXT:
        raise FormulaError(f"the result is longer than {_MAX_TEXT} characters")
    return value
