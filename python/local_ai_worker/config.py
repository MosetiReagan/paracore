"""Validation for JSON configuration fields."""

import math
from collections.abc import Mapping
from collections.abc import Set as AbstractSet


def fields(value: object, allowed: AbstractSet[str]) -> dict:
    if not isinstance(value, dict):
        raise TypeError("expected a JSON object")
    if unknown := value.keys() - allowed:
        raise ValueError(f"unknown fields: {', '.join(sorted(unknown))}")
    return value


def integer(
    spec: Mapping, name: str, minimum: int, maximum: int, default: int | None = None
) -> int:
    value = spec.get(name, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def number(
    spec: Mapping, name: str, minimum: float, maximum: float, default: float
) -> float:
    value = spec.get(name, default)
    if (
        type(value) not in {int, float}
        or not minimum <= value <= maximum
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"{name} must be a finite number between {minimum} and {maximum}"
        )
    return float(value)


def boolean(spec: Mapping, name: str, default: bool = False) -> bool:
    value = spec.get(name, default)
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value
