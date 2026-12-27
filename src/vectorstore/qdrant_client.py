from pathlib import Path
from urllib.parse import urlparse   #to parse urls

from qdrant_client import QdrantClient    #the gateway to database

from src.core.config import config
from src.core.logger import logger


def create_qdrant_client(
    mode: str = config.QDRANT_MODE,
    path: str | Path = config.QDRANT_PATH,
    url: str = config.QDRANT_URL,
    api_key: str | None = config.QDRANT_API_KEY,
    timeout: int = config.QDRANT_TIMEOUT
) -> QdrantClient:
    """
    Initialize a Qdrant client using the selected
    deployment mode.

    Supported modes:
        memory: Temporary in-memory database.
        local: Persistent filesystem database.
        server: Remote Qdrant server.
    """

    mode = mode.strip().lower()

    # Validate the selected deployment mode.
    if mode not in {"memory", "local", "server"}:

        raise ValueError(
            f"Unsupported Qdrant mode: {mode}"
        )

    if timeout <= 0:

        raise ValueError(
            "Qdrant timeout must be positive"
        )

    logger.info(
        "qdrant_client_initialization_started",
        mode=mode
    )

    try:

        if mode == "memory":

            # Temporary database for isolated testing.
            client = QdrantClient(
                location=":memory:"
            )

        elif mode == "local":

            # Resolve and create the storage directory.
            storage_path = Path(path).expanduser().resolve()

            storage_path.mkdir(
                parents=True,
                exist_ok=True
            )

            client = QdrantClient(
                path=str(storage_path)
            )

        else:

            # Validate the remote server URL.
            parsed_url = urlparse(url)

            if (
                parsed_url.scheme not in {"http", "https"}
                or not parsed_url.hostname
            ):

                raise ValueError(
                    "Invalid Qdrant server URL"
                )

            # Initialize the remote database client.
            client = QdrantClient(
                url=url,
                api_key=api_key or None,
                timeout=timeout
            )

        # Perform a lightweight database operation
        # to verify that the client is usable.
        try:

            client.get_collections()

        except Exception:

            client.close()

            raise

        logger.info(
            "qdrant_client_initialization_completed",
            mode=mode
        )

        return client

    except Exception:

        logger.exception(
            "qdrant_client_initialization_failed",
            mode=mode
        )

        raise

from contextlib import contextmanager
from collections.abc import Iterator


@contextmanager
def qdrant_session(
    **kwargs
) -> Iterator[QdrantClient]:
    """
    Create a managed Qdrant client session.

    The client is automatically closed
    when the context exits.
    """

    client = create_qdrant_client(
        **kwargs
    )

    try:

        yield client

    finally:

        client.close()