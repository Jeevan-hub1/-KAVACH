"""
Logging configuration for KAVACH.
"""

import sys
from loguru import logger

# Remove default handler
logger.remove()

# Add custom handler with format
logger.add(
    sys.stdout,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
    level="INFO",
)

# Add file handler for persistent logging
logger.add(
    "logs/kavach_{time:YYYY-MM-DD}.log",
    rotation="1 day",
    retention="7 days",
    level="DEBUG",
)


def get_logger(name: str):
    """Get a named logger instance."""
    return logger.bind(name=name)
