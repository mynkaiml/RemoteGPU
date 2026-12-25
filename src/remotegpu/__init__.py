"""RemoteGPU. Decorate a function or submit a Python file."""

from importlib.metadata import version

from ._function import gpu
from .client import Client
from .config import RemoteError, RunConfig
from .interactive import Session, connect
from .jobs import Job

__version__ = version("remotegpu")
__all__ = ["Client", "Job", "RemoteError", "RunConfig", "Session", "__version__", "connect", "gpu"]
