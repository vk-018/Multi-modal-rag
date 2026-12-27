from dataclasses import dataclass, asdict
from typing import Literal, Any


IndexingOperation = Literal[
    "indexed",
    "replaced"
]


@dataclass
class IndexingResult:
    """
    Summary of a completed document
    indexing operation.
    """

    document_id: str

    file_hash: str

    source: str

    operation: IndexingOperation

    total_records: int

    text_records: int

    image_records: int

    content_type_counts: dict[str, int]

    duration_seconds: float

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the result into a
        serializable dictionary.
        """

        return asdict(self)