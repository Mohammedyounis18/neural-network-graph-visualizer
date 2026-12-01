"""Error types raised by this package.

They all inherit from VisualizerError, so the CLI can catch that one class and
print a short message instead of a long traceback.
"""

from __future__ import annotations


class VisualizerError(Exception):
    """Base class for every error in this package."""


class ModelLoadError(VisualizerError):
    """The model file is missing, has the wrong extension, or failed to load."""


class GraphIntegrityError(VisualizerError):
    """A graph change would break it, e.g. an edge to a node that does not exist."""


class PassConfigurationError(VisualizerError):
    """An unknown pass name, or bad options for a pass."""


class RenderError(VisualizerError):
    """Graphviz is missing, failed, or the SVG could not be written."""
