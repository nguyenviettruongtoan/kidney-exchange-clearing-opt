"""kidney-exchange-clearing-opt: Failure-aware dynamic kidney exchange clearinghouse engine."""

from .backend import CPP_AVAILABLE, active_backend

__version__ = "1.0.0"
__all__ = ["CPP_AVAILABLE", "active_backend", "__version__"]
