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
    "gt",     #greater than
    "gte",        #gt equal to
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

import json

from pathlib import Path
from datetime import datetime

import numpy as np
import pytest

from src.vectorstore.metadata_utils import (
    serialize_metadata,
    serialize_value,
    build_metadata_filter,
    build_match_condition
)


def test_primitive_metadata():

    metadata = {
        "source": "sample.pdf",
        "page": 1,
        "confidence": 95.5,
        "active": True,
        "optional": None
    }

    assert serialize_metadata(metadata) == metadata


def test_path_serialization():

    path = Path("storage/images/sample.png")

    assert serialize_value(path) == str(path)


def test_tuple_serialization():

    assert serialize_value(
        (10, 20, 30, 40)
    ) == [10, 20, 30, 40]


def test_numpy_integer():

    result = serialize_value(
        np.int64(10)
    )

    assert type(result) is int


def test_numpy_float():

    result = serialize_value(
        np.float32(95.5)
    )

    assert type(result) is float


def test_numpy_array():

    result = serialize_value(
        np.array([1, 2, 3])
    )

    assert result == [1, 2, 3]


def test_datetime_serialization():

    timestamp = datetime(
        2026, 12, 27, 10, 30
    )

    assert serialize_value(timestamp) == (
        "2026-12-27T10:30:00"
    )


def test_nested_metadata():

    metadata = {
        "layout": {
            "bbox": (10, 20, 30, 40),
            "confidence": np.float32(95.5)
        }
    }

    result = serialize_metadata(metadata)

    assert result["layout"]["bbox"] == [
        10, 20, 30, 40
    ]

    assert result["layout"]["confidence"] == 95.5


def test_json_compatibility():

    metadata = {
        "path": Path("sample.pdf"),
        "page": np.int64(5),
        "bbox": (10, 20, 30, 40)
    }

    serialized = serialize_metadata(metadata)

    encoded = json.dumps(
        serialized,
        allow_nan=False
    )

    assert isinstance(encoded, str)


def test_original_metadata_preserved():

    metadata = {
        "bbox": (1, 2, 3, 4)
    }

    result = serialize_metadata(metadata)

    assert isinstance(metadata["bbox"], tuple)

    assert isinstance(result["bbox"], list)


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_invalid_numerical_metadata(value):

    with pytest.raises(ValueError):

        serialize_value(value)


def test_unsupported_metadata_type():

    with pytest.raises(TypeError):

        serialize_value(object())


def test_invalid_metadata_key():

    with pytest.raises(TypeError):

        serialize_metadata({
            123: "invalid key"
        })


def test_exact_match_filter():

    result = build_metadata_filter({
        "source": "sample.pdf"
    })

    condition = result.must[0]

    assert condition.key == "metadata.source"

    assert condition.match.value == "sample.pdf"


def test_multiple_value_filter():

    result = build_metadata_filter({
        "content_type": ["text", "table"]
    })

    condition = result.must[0]

    assert condition.match.any == [
        "text",
        "table"
    ]


def test_range_filter():

    result = build_metadata_filter({
        "page": {
            "gte": 5,
            "lte": 10
        }
    })

    condition = result.must[0]

    assert condition.range.gte == 5

    assert condition.range.lte == 10


def test_boolean_filter():

    result = build_metadata_filter({
        "is_multimodal": True
    })

    assert result.must[0].match.value is True


def test_combined_filters():

    result = build_metadata_filter(
        filters={
            "source": "sample.pdf",
            "page": 5
        },
        model_name="test-model"
    )

    assert len(result.must) == 3

    keys = {
        condition.key
        for condition in result.must
    }

    assert keys == {
        "model_name",
        "metadata.source",
        "metadata.page"
    }


def test_empty_filter():

    assert build_metadata_filter() is None


def test_model_only_filter():

    result = build_metadata_filter(
        model_name="test-model"
    )

    assert len(result.must) == 1

    assert result.must[0].key == "model_name"


def test_empty_match_list():

    with pytest.raises(ValueError):

        build_match_condition(
            "metadata.source",
            []
        )


def test_mixed_match_list():

    with pytest.raises(TypeError):

        build_match_condition(
            "metadata.page",
            [1, "2"]
        )


def test_invalid_range_operator():

    with pytest.raises(ValueError):

        build_metadata_filter({
            "page": {
                "invalid": 5
            }
        })


def test_invalid_range_bound():

    with pytest.raises(TypeError):

        build_metadata_filter({
            "page": {
                "gte": "five"
            }
        })


def test_contradictory_range():

    with pytest.raises(ValueError):

        build_metadata_filter({
            "page": {
                "gte": 10,
                "lte": 5
            }
        })


def test_unsupported_filter_value():

    with pytest.raises(TypeError):

        build_metadata_filter({
            "confidence": 95.5
        })