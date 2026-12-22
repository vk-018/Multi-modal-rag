from pathlib import Path

def validate_file(file_path : str |Path,allowed_extensions: set[str])->Path:
    """validate file existenxe and supported extensions """
    file_path= Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"No file found at {file_path}")

    extension= file_path.suffix.lower()

    if extension not in allowed_extensions:
        raise ValueError(
            f"Unsupported file type: {extension}. "
            f"Allowed types: {sorted(allowed_extensions)}"
        )

    return file_path