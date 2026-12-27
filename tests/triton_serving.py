import sys
from pathlib import Path

import pytest
from inference_engine import ExportManifest, TritonProtocol
from inference_engine.testing import InProcessTritonServer

URL: str = "triton.test:8001"


def serve(monkeypatch: pytest.MonkeyPatch, directory: Path, protocol: TritonProtocol) -> InProcessTritonServer:
    """Serve the Triton repository of an export directory in process at ``URL`` for the rest of a test."""
    server: InProcessTritonServer = InProcessTritonServer(
        directory / ExportManifest.TRITON_REPOSITORY_DIRECTORY, protocol, URL
    )
    monkeypatch.setitem(sys.modules, protocol.client_module, server.client_module())
    return server
