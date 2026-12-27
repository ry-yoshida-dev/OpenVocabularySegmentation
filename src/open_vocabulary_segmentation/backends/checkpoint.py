from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Self, cast

from license_kit import LicenseExpression
from model_downloader import ModelCatalog, ModelDownloader, TransformersLocation, WeightsSettings
from model_loader.transformers import TransformersLoader
from transformers import ProcessorMixin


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
    """

    name: str
    license: LicenseExpression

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
            Name of the weights the export was made from, as its manifest records it.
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
