import math

from pathlib import Path
from datetime import date, datetime
from typing import Any

import numpy as np

from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue,
    MatchAny,
    Range
)


# Supported numerical range operators.
RANGE_OPERATORS = {
    "gt",
    "gte",
    "lt",
    "lte"
}


def serialize_value(
    value: Any
) -> Any:
    """
    Recursively convert Python objects into
    JSON-compatible values.
    """

    # Convert NumPy scalar types into native
    # Python values.
    if isinstance(value, np.generic):

        return serialize_value(
            value.item()
        )

    # Convert NumPy arrays into nested lists.
    if isinstance(value, np.ndarray):

        return serialize_value(
            value.tolist()
        )

    # JSON-compatible primitive values.
    if value is None:

        return None

    if isinstance(value, (str, bool, int)):

        return value

    if isinstance(value, float):

        # Reject invalid JSON numerical values.
        if not math.isfinite(value):

            raise ValueError(
                "Metadata contains a non-finite number"
            )

        return value

    # Convert filesystem paths into strings.
    if isinstance(value, Path):

        return str(value)

    # Convert dates and timestamps into
    # ISO-formatted strings.
    if isinstance(value, (datetime, date)):

        return value.isoformat()

    # Recursively serialize dictionaries.
    if isinstance(value, dict):

        result = {}

        for key, item in value.items():

            if not isinstance(key, str):

                raise TypeError(
                    "Metadata keys must be strings"
                )

            result[key] = serialize_value(item)

        return result

    # Convert lists and tuples into JSON arrays.
    if isinstance(value, (list, tuple)):

        return [
            serialize_value(item)
            for item in value
        ]

    # Reject unsupported objects rather than
    # silently converting them into strings.
    raise TypeError(
        f"Unsupported metadata type: "
        f"{type(value).__name__}"
    )


def serialize_metadata(
    metadata: dict[str, Any]
) -> dict[str, Any]:
    """
    Convert document metadata into a
    JSON-compatible dictionary.
    """

    if not isinstance(metadata, dict):

        raise TypeError(
            "Metadata must be a dictionary"
        )

    return serialize_value(metadata)


def build_range_condition(
    key: str,
    value: dict[str, Any]
) -> FieldCondition:
    """
    Construct a numerical range condition.
    """

    if not value:

        raise ValueError(
            "Range filter cannot be empty"
        )

    unsupported_operators = (
        set(value) - RANGE_OPERATORS
    )

    if unsupported_operators:

        raise ValueError(
            f"Unsupported range operators: "
            f"{unsupported_operators}"
        )

    range_values = {}

    for operator, bound in value.items():

        bound = serialize_value(bound)

        # Boolean values are subclasses of integers
        # in Python, but are not valid range bounds.
        if (
            isinstance(bound, bool)
            or not isinstance(bound, (int, float))
        ):

            raise TypeError(
                "Range bounds must be numerical"
            )

        range_values[operator] = bound

    # Reject ambiguous lower or upper bounds.
    if (
        "gt" in range_values
        and "gte" in range_values
    ):

        raise ValueError(
            "Cannot combine gt and gte"
        )

    if (
        "lt" in range_values
        and "lte" in range_values
    ):

        raise ValueError(
            "Cannot combine lt and lte"
        )

    lower = range_values.get(
        "gt",
        range_values.get("gte")
    )

    upper = range_values.get(
        "lt",
        range_values.get("lte")
    )

    # Reject contradictory numerical ranges.
    if lower is not None and upper is not None:

        if lower > upper:

            raise ValueError(
                "Lower range bound exceeds upper bound"
            )

        if lower == upper and (
            "gt" in range_values
            or "lt" in range_values
        ):

            raise ValueError(
                "Range cannot match any value"
            )

    return FieldCondition(
        key=key,
        range=Range(**range_values)
    )


def build_match_condition(
    key: str,
    value: Any
) -> FieldCondition:
    """
    Construct an exact-value, multiple-value
    or numerical range condition.
    """

    value = serialize_value(value)

    # Numerical range filtering.
    if isinstance(value, dict):

        return build_range_condition(
            key,
            value
        )

    # Multiple acceptable values.
    if isinstance(value, list):

        if not value:

            raise ValueError(
                "Match list cannot be empty"
            )

        # Qdrant MatchAny supports homogeneous
        # string or integer lists.
        all_strings = all(
            isinstance(item, str)
            for item in value
        )

        all_integers = all(
            type(item) is int
            for item in value
        )

        if not (all_strings or all_integers):

            raise TypeError(
                "Match lists must contain only "
                "strings or only integers"
            )

        return FieldCondition(
            key=key,
            match=MatchAny(
                any=value
            )
        )

    # Exact-value matching.
    if isinstance(value, (str, int, bool)):

        return FieldCondition(
            key=key,
            match=MatchValue(
                value=value
            )
        )

    raise TypeError(
        f"Unsupported filter value type: "
        f"{type(value).__name__}"
    )


def build_metadata_filter(
    filters: dict[str, Any] | None = None,
    model_name: str | None = None
) -> Filter | None:
    """
    Convert application-level metadata filters
    into a Qdrant Filter object.

    All supplied conditions are combined
    using logical AND.
    """

    if filters is not None and not isinstance(
        filters,
        dict
    ):

        raise TypeError(
            "Filters must be a dictionary"
        )

    conditions: list[FieldCondition] = []

    # Restrict retrieval to compatible
    # embedding models.
    if model_name is not None:

        if (
            not isinstance(model_name, str)
            or not model_name.strip()
        ):

            raise ValueError(
                "Model name must be a non-empty string"
            )

        conditions.append(
            FieldCondition(
                key="model_name",
                match=MatchValue(
                    value=model_name
                )
            )
        )

    # Construct application metadata conditions.
    for key, value in (filters or {}).items():

        if not isinstance(key, str):

            raise TypeError(
                "Filter keys must be strings"
            )

        if not key.strip():

            raise ValueError(
                "Filter key cannot be empty"
            )

        # All application metadata is stored
        # under the nested metadata dictionary.
        payload_key = f"metadata.{key}"

        condition = build_match_condition(
            key=payload_key,
            value=value
        )

        conditions.append(condition)

    if not conditions:

        return None

    return Filter(
        must=conditions
    )