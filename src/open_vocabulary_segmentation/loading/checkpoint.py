from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Self, cast

import torch
from license_kit import LicenseExpression
from model_downloader import (
    ModelCatalog,
    ModelDownloader,
    PickleScanner,
    TransformersLocation,
    UnsafeFormatError,
    WeightFormat,
    WeightsSettings,
)
from model_loader.transformers import TransformersLoader
from transformers import ProcessorMixin
from transformers.utils import hub


@dataclass(frozen=True, kw_only=True)
class Checkpoint(TransformersLoader):
    """
    Checkpoint a segmenter or tracker loads its model and processor from, once its intended use has been checked.

    Attributes
    ----------
    name : str
        Name of the weights; for an export directory, of the weights it was made from.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.
    pickle_scanner : PickleScanner | None
        Scanner of the pickles ``load_pickled_tensors`` reads; None reads them unscanned.
    """

    name: str
    license: LicenseExpression
    pickle_scanner: PickleScanner | None = field(default_factory=PickleScanner)

    @classmethod
    def locate(cls, catalog: ModelCatalog, weights: WeightsSettings, model_downloader: ModelDownloader | None) -> Self:
        """
        Check the use of weights, then find them, downloading those of the catalog.

        Parameters
        ----------
        catalog : ModelCatalog
            Checkpoints of the backend that are pinned, verified and licensed.
        weights : WeightsSettings
            Weights to load.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and use policy; None takes ``ModelDownloader()``, which checks no use.

        Returns
        -------
        Self
            Checkpoint to load.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        ValueError
            If the settings declare a license or revision for weights of the catalog.
        """
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        location: TransformersLocation = downloader.locate(catalog, weights)
        return cls(
            location.keywords,
            is_pickle_allowed=location.is_pickle_allowed,
            name=weights.name,
            license=location.license,
            pickle_scanner=downloader.format_policy.pickle_scanner,
        )

    @classmethod
    def of_export(
        cls,
        catalog: ModelCatalog,
        weights: WeightsSettings,
        source_weights: str,
        model_downloader: ModelDownloader | None,
    ) -> Self:
        """
        Check the use of the weights an export was made from, and take the export directory as the checkpoint.

        Parameters
        ----------
        catalog : ModelCatalog
            Checkpoints of the backend that are pinned, verified and licensed.
        weights : WeightsSettings
            Export directory as ``name``, with the license of source weights the catalog does not declare.
        source_weights : str
            Name of the weights the export was made from, as its record records it.
        model_downloader : ModelDownloader | None
            Downloader whose use policy is checked; None takes ``ModelDownloader()``, which checks no use.

        Returns
        -------
        Self
            Checkpoint reading the configuration and processor saved in the directory.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        ValueError
            If the settings declare a license or revision for source weights of the catalog.
        """
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        return cls(
            downloader.hub_settings.pretrained_keywords(weights.name),
            name=source_weights,
            license=downloader.check_use(catalog, replace(weights, name=source_weights)),
        )

    def require_model_type(self, model_types: frozenset[str]) -> str:
        """
        Check that the checkpoint has one of the expected architectures.

        Weights of another architecture then fail with a clear error instead of loading partially.

        Parameters
        ----------
        model_types : frozenset[str]
            Accepted ``model_type`` values of ``config.json``.

        Raises
        ------
        ValueError
            If the checkpoint has another ``model_type``.

        Returns
        -------
        str
            ``model_type`` of the checkpoint, e.g. ``"sam2_video"``.
        """
        model_type: str = self.load_model_type()
        if model_type not in model_types:
            raise ValueError(f"{self.location} is a {model_type!r} checkpoint. expected one of {sorted(model_types)}")
        return model_type

    def has_file(self, name: str) -> bool:
        """
        Whether the checkpoint has a file, without downloading it.

        Parameters
        ----------
        name : str
            Name of the file.

        Returns
        -------
        bool
            True if it is in the folder or repository; offline, if it is in the cache.
        """
        return bool(
            hub.has_file(
                self.location,
                name,
                revision=self.keywords["revision"],
                token=self.keywords["token"],
                cache_dir=self.keywords["cache_dir"],
                local_files_only=self.keywords["local_files_only"],
            )
        )

    def load_pickled_tensors(
        self, name: str, additional_globals: frozenset[str] = frozenset()
    ) -> Mapping[str, torch.Tensor]:
        """
        Read a file of tensors pickled by PyTorch, downloading it if necessary.

        Parameters
        ----------
        name : str
            Name of the file.
        additional_globals : frozenset[str], optional
            ``<module>.<name>`` imports known to only build data that ``pickle_scanner`` allows for this file too.

        Returns
        -------
        Mapping[str, torch.Tensor]
            Tensors by name, on the CPU and mapped from the file.

        Raises
        ------
        model_downloader.UnsafeFormatError
            If ``is_pickle_allowed`` is False; nothing is downloaded then.
        model_downloader.UnsafePickleError
            If the pickle imports names the scanner does not allow.
        FileNotFoundError
            If the checkpoint does not have the file.
        ValueError
            If the file holds anything but named tensors.
        """
        if not self.is_pickle_allowed:
            error: UnsafeFormatError = UnsafeFormatError(f"{self.location}/{name}", WeightFormat.PICKLE)
            error.add_note(
                "The checkpoint has no safetensors weights; set weights.is_pickle_allowed to read its pickle."
            )
            raise error
        path: Path | None = self._cached_file(name)
        if path is None:
            raise FileNotFoundError(f"{self.location} has no {name}")
        if self.pickle_scanner is not None:
            scanner: PickleScanner = replace(
                self.pickle_scanner, allowed_globals=self.pickle_scanner.allowed_globals | additional_globals
            )
            scanner.scan(path, self.name)
        content: object = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        values: dict[object, object] = cast(dict[object, object], content) if isinstance(content, dict) else {}
        tensors: dict[str, torch.Tensor] = {
            key: value for key, value in values.items() if isinstance(key, str) and isinstance(value, torch.Tensor)
        }
        if not tensors or len(tensors) != len(values):
            raise ValueError(f"{name} of {self.location} holds other values than named tensors.")
        return tensors

    def load_processor[ProcessorT: ProcessorMixin](self, processor_class: type[ProcessorT]) -> ProcessorT:
        """
        Load the processor.

        Parameters
        ----------
        processor_class : type[ProcessorT]
            Processor class for the architecture of the checkpoint.

        Returns
        -------
        ProcessorT
            Processor preparing the inputs of the model.
        """
        from_pretrained: Callable[..., ProcessorT] = cast(Callable[..., ProcessorT], processor_class.from_pretrained)
        return from_pretrained(**self.keywords)
