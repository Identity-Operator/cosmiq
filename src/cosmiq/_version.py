"""The installed version of cosmiq, read from the package metadata."""

from importlib.metadata import version

__version__: str = version("cosmiq")
