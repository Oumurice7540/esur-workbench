"""Python training, offline prediction, and desktop surgery risk application."""

__version__ = "0.5.0"


def phase_message() -> str:
    """Return the current implementation boundary."""
    return "Pure Python training, offline prediction, submission export, and Tkinter UI are available."


__all__ = ["__version__", "phase_message"]
