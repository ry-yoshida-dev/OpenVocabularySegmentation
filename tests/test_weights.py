"""The weights the package declares, their licenses, and the uses refused before anything is loaded."""

import dataclasses
from pathlib import Path

import pytest
import yaml
from license_kit import (
    UNDECLARED_LICENSE,
    DatasetTerms,
    IntendedUse,
    License,
    LicenseCombination,
    UsePolicy,
    UseRestrictionError,
)
from model_downloader import ModelCatalog, ModelDownloader, WeightsSettings
from open_vocabulary_detector.backends.grounding_dino.weights import GROUNDING_DINO_WEIGHTS
from tracking_scenarios import concept_settings_of, settings_of

import open_vocabulary_segmentation
from open_vocabulary_segmentation import (
    ConceptTrackerLoader,
    DetectionThresholds,
    DetectorBackend,
    DetectorSettings,
    Device,
    MaskGeneratorLoader,
    MaskGeneratorSettings,
    ObjectTrackerBackend,
    ObjectTrackerLoader,
    PromptableBackend,
    PromptableSegmenter,
    PromptableSegmenterSettings,
    RuntimeKind,
    RuntimeSettings,
    SegmenterBackend,
    SegmenterSettings,
    load_promptable_segmenter,
    load_segmenter,
)
from open_vocabulary_segmentation.backends.sam.mask_decoder.export.onnx import (
    PromptableSegmenterOnnxExporter,
)
from open_vocabulary_segmentation.backends.sam.memory_tracker.export import ExportedObjectTrackerModels
from open_vocabulary_segmentation.backends.sam.models.sam3.concept_export import ExportedConceptModels
from open_vocabulary_segmentation.backends.sam.models.sam3.concept_tracker_export import ExportedConceptTrackerModels

PRESET_DIRECTORY: Path = Path(open_vocabulary_segmentation.__file__).parent / "config"
COMMERCIAL_USE: ModelDownloader = ModelDownloader(
    use_policy=UsePolicy(
        intended_use=IntendedUse(
            is_commercial=True,
            is_research_only=False,
            is_used_for_ai_training=False,
            is_modified=False,
            is_combined=False,
            is_redistributed=False,
            is_offered_over_network=False,
        )
    )
)


ONNX_ON_CPU: RuntimeSettings = RuntimeSettings(device=Device.CPU, runtime=RuntimeKind.ONNX)
DETECTION_THRESHOLDS: DetectionThresholds = DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None)


def refuse_to_load_a_detector(settings: DetectorSettings, model_downloader: ModelDownloader | None = None) -> None:
    raise AssertionError("the box detector was loaded first.")


def box_prompted_settings(weights_name: str, execution: RuntimeSettings) -> SegmenterSettings:
    return SegmenterSettings(
        backend=SegmenterBackend.SAM2,
        weights=WeightsSettings(name=weights_name),
        thresholds=DETECTION_THRESHOLDS,
        box_detector=DetectorSettings(
            backend=DetectorBackend.GROUNDING_DINO,
            weights=WeightsSettings(name="grounding-dino-tiny"),
            thresholds=DETECTION_THRESHOLDS,
        ),
        execution=execution,
    )


def local_settings(checkpoint: Path, license: License | None = None) -> PromptableSegmenterSettings:
    return PromptableSegmenterSettings(
        backend=PromptableBackend.SAM2,
        weights=WeightsSettings(name=str(checkpoint), license=license),
        execution=RuntimeSettings(device=Device.CPU),
    )


@pytest.mark.parametrize("family", ["promptable", "tracker"])
def test_presets_of_a_backend_name_every_checkpoint_it_declares(family: str) -> None:
    for backend in PromptableBackend if family == "promptable" else ObjectTrackerBackend:
        names: set[str] = {
            yaml.safe_load(path.read_text(encoding="utf-8"))[
                "promptable_segmenter" if family == "promptable" else "object_tracker"
            ]["weights"]["name"]
            for path in (PRESET_DIRECTORY / family / backend.value).glob("*.yaml")
        }
        # The SAM License of SAM 3 is not in license_kit, so its presets name the Hub repositories. No tracker runs 3.1.
        sam3_names: set[str] = {"facebook/sam3", "facebook/sam3.1"} if family == "promptable" else {"facebook/sam3"}
        assert names == (set(backend.catalog.names) or sam3_names)


def test_box_detectors_of_the_presets_are_declared_by_the_detector_package() -> None:
    names: set[str] = {
        yaml.safe_load(path.read_text(encoding="utf-8"))["segmenter"]["box_detector"]["weights"]["name"]
        for backend in SegmenterBackend
        if backend.is_box_prompted
        for path in (PRESET_DIRECTORY / backend.value).glob("*.yaml")
    }
    assert names == {"grounding-dino-tiny"}
    assert names <= set(GROUNDING_DINO_WEIGHTS.names)


def test_catalogs_give_the_license_with_the_known_training_datasets() -> None:
    def license_of(catalog: ModelCatalog, name: str) -> object:
        return catalog.license_of(WeightsSettings(name=name))

    assert license_of(PromptableBackend.SAM.catalog, "facebook/sam-vit-base") is License.APACHE_2_0
    assert license_of(ObjectTrackerBackend.SAM2.catalog, "sam2.1-hiera-tiny") is License.APACHE_2_0
    assert license_of(ObjectTrackerBackend.EDGETAM.catalog, "edgetam-hf") == LicenseCombination(
        parts=(License.APACHE_2_0, DatasetTerms.IMAGENET_1K)
    )
    assert license_of(ObjectTrackerBackend.SAM3.catalog, "facebook/sam3") is UNDECLARED_LICENSE


def test_loaded_models_show_the_license_of_their_weights(
    sam_checkpoints: dict[PromptableBackend, Path],
    tracker_checkpoints: dict[ObjectTrackerBackend, Path],
    sam3_video_checkpoint: Path,
) -> None:
    settings: PromptableSegmenterSettings = local_settings(sam_checkpoints[PromptableBackend.SAM2], License.MIT)
    assert load_promptable_segmenter(settings, COMMERCIAL_USE).license is License.MIT
    assert MaskGeneratorLoader.load(MaskGeneratorSettings(segmenter=settings)).license is License.MIT
    tracker_settings = settings_of(ObjectTrackerBackend.SAM2, tracker_checkpoints[ObjectTrackerBackend.SAM2])
    assert ObjectTrackerLoader.load(tracker_settings).license is UNDECLARED_LICENSE
    assert ConceptTrackerLoader.load(concept_settings_of(sam3_video_checkpoint)).license is UNDECLARED_LICENSE


def test_a_use_the_license_does_not_permit_is_refused(
    sam_checkpoints: dict[PromptableBackend, Path], sam3_video_checkpoint: Path, tmp_path: Path
) -> None:
    settings: PromptableSegmenterSettings = local_settings(sam_checkpoints[PromptableBackend.SAM2])
    with pytest.raises(UseRestrictionError):
        load_promptable_segmenter(settings, COMMERCIAL_USE)
    with pytest.raises(UseRestrictionError):
        ConceptTrackerLoader.load(concept_settings_of(sam3_video_checkpoint), COMMERCIAL_USE)
    with pytest.raises(UseRestrictionError):
        PromptableSegmenterOnnxExporter().export(settings, tmp_path / "onnx", model_downloader=COMMERCIAL_USE)
    assert not (tmp_path / "onnx").exists()


def test_an_export_has_the_license_of_the_weights_it_was_made_from(
    sam_checkpoints: dict[PromptableBackend, Path], tmp_path: Path
) -> None:
    settings: PromptableSegmenterSettings = local_settings(sam_checkpoints[PromptableBackend.SAM2])
    PromptableSegmenterOnnxExporter().export(settings, tmp_path)
    exported: PromptableSegmenterSettings = dataclasses.replace(
        settings,
        weights=WeightsSettings(name=str(tmp_path), license=License.MIT),
        execution=RuntimeSettings(device=Device.CPU, runtime=RuntimeKind.ONNX),
    )
    segmenter: PromptableSegmenter = load_promptable_segmenter(exported, COMMERCIAL_USE)
    assert segmenter.license is License.MIT
    assert segmenter.weights_name == settings.weights.name
    with pytest.raises(UseRestrictionError):
        load_promptable_segmenter(
            dataclasses.replace(exported, weights=WeightsSettings(name=str(tmp_path))), COMMERCIAL_USE
        )
    exported_models: Path = tmp_path / "promptable_export.json"
    exported_models.write_text(
        exported_models.read_text(encoding="utf-8").replace(settings.weights.name, "facebook/sam2.1-hiera-tiny"),
        encoding="utf-8",
    )
    catalog_export: PromptableSegmenterSettings = dataclasses.replace(
        exported, weights=WeightsSettings(name=str(tmp_path))
    )
    assert load_promptable_segmenter(catalog_export, COMMERCIAL_USE).license is License.APACHE_2_0


def test_a_box_prompted_segmenter_is_refused_before_its_detector_is_downloaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("open_vocabulary_segmentation.loading.segmenter.load_detector", refuse_to_load_a_detector)
    with pytest.raises(UseRestrictionError):
        load_segmenter(box_prompted_settings("someone/sam2", RuntimeSettings(device=Device.CPU)), COMMERCIAL_USE)
    with pytest.raises(FileNotFoundError):
        load_segmenter(box_prompted_settings(str(tmp_path / "missing"), ONNX_ON_CPU))


def test_the_use_of_an_export_is_refused_before_its_models_are_opened(tmp_path: Path) -> None:
    # The records name models that do not exist, so opening any of them would fail with another error.
    for exported_models_class in (ExportedConceptModels, ExportedObjectTrackerModels, ExportedConceptTrackerModels):
        roles: list[str] = [
            field.name
            for field in dataclasses.fields(exported_models_class)
            if field.name not in ("runtime", "source_weights_path")
        ]
        exported_models_class.of_models(
            "someone/weights", RuntimeKind.ONNX, {role: f"{role}.onnx" for role in roles}
        ).write(tmp_path)
    weights: WeightsSettings = WeightsSettings(name=str(tmp_path))
    with pytest.raises(UseRestrictionError):
        load_segmenter(
            SegmenterSettings(
                backend=SegmenterBackend.SAM3, weights=weights, thresholds=DETECTION_THRESHOLDS, execution=ONNX_ON_CPU
            ),
            COMMERCIAL_USE,
        )
    with pytest.raises(UseRestrictionError):
        ObjectTrackerLoader.load(
            dataclasses.replace(settings_of(ObjectTrackerBackend.SAM2, tmp_path), execution=ONNX_ON_CPU),
            COMMERCIAL_USE,
        )
    with pytest.raises(UseRestrictionError):
        ConceptTrackerLoader.load(
            dataclasses.replace(concept_settings_of(tmp_path), execution=ONNX_ON_CPU), COMMERCIAL_USE
        )
