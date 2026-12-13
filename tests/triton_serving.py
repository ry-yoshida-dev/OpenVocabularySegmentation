import sys
from pathlib import Path

import pytest
from inference_engine import TritonProtocol
from inference_engine.testing import InProcessTritonServer

from open_vocabulary_segmentation.exports import ExportTargets

URL: str = "triton.test:8001"


def serve(monkeypatch: pytest.MonkeyPatch, directory: Path, protocol: TritonProtocol) -> InProcessTritonServer:
    """Serve the Triton repository of an export directory in process at ``URL`` for the rest of a test."""
    server: InProcessTritonServer = InProcessTritonServer(
        directory / ExportTargets.TRITON_REPOSITORY_DIRECTORY, protocol, URL
    )
    monkeypatch.setitem(sys.modules, protocol.client_module, server.client_module())
    return server
