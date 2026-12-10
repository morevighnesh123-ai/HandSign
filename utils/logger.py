"""Console logging setup."""

import logging
from typing import TextIO


def configure_logging(*, level: int, stream: TextIO | None = None) -> None:
    """Set the console log level and format for the application."""
    logging.basicConfig(
        level=level,
        stream=stream,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
