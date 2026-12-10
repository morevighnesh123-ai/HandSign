"""Console logging setup."""

import logging


def configure_logging(*, level: int) -> None:
    """Set the console log level and format for the application."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
