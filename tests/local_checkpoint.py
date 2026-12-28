"""Checkpoints of local folders, as the loaders find them."""

from pathlib import Path

from license_kit import License
from model_downloader import ModelCatalog, WeightsSettings

from open_vocabulary_segmentation.backends.checkpoint import Checkpoint


def checkpoint_of(directory: Path) -> Checkpoint:
    return Checkpoint.locate(ModelCatalog(()), WeightsSettings(name=str(directory), license=License.MIT), None)
