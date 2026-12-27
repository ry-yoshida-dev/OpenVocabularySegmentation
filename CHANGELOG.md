# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

### Added

- `PromptableSegmenter.encode_images(images, batch_size=...)`: the most images per forward pass, instead of
  `settings.execution.batch_size`.
- `checkpoint_loader()` of `SegmenterSettings`, `PromptableSegmenterSettings`, `ObjectTrackerSettings` and
  `ConceptTrackerSettings`, the `TransformersLoader` of [ModelLoader](https://github.com/ry-yoshida-dev/ModelLoader)
  that reads the configuration, processor and safetensors weights of `weights_path`.

### Changed

- **Breaking:** weights are read only from safetensors, which every preset has. A `box_detector` whose checkpoint holds
  only a pickle needs `is_pickle_allowed: true` in its section.
- The Hugging Face Hub is reached with the defaults of `HubSettings` of
  [HuggingFaceAccount](https://github.com/ry-yoshida-dev/HuggingFaceAccount). `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, the
  stored login, `HF_ENDPOINT`, `HF_HUB_CACHE` and `HF_HUB_OFFLINE` work as before, but:
  - `HF_HUB_DISABLE_IMPLICIT_TOKEN` no longer keeps the token from being sent, and tokens of `HF_OIDC_RESOURCE` and
    Google Colab secrets are no longer used;
  - a token variable with whitespace inside the token raises `ValueError`;
  - `~` in the `weights_path` of a local checkpoint is expanded.
- **Breaking:** `load_modules` and `load_processor` of the segmenters, `Florence2Engine` and
  `CheckpointConfig.require_model_type` take a `TransformersLoader`, such as that of `checkpoint_loader()`, instead of
  the weights path.
- **Breaking:** how a segmenter or tracker runs is in a section of its own, `execution`, which is the `RuntimeSettings`
  of [InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine) 0.4.0, also importable from the package:
  `device`, `precision`, `batch_size`, `runtime`, `onnx_runtime`, `triton_url` and `triton_protocol` move there, in YAML
  files and Hydra overrides too (`segmenter.device` is `segmenter.execution.device`). `SegmenterSettings(device=...)` is
  `SegmenterSettings(execution=RuntimeSettings(device=...))`. The presets keep their batch sizes; settings that give
  none run 16 images per forward pass instead of 4. `PromptableSegmenterSettings`, `ObjectTrackerSettings`,
  `ConceptTrackerSettings` and `box_detector` have the section too. Trackers ignore its `batch_size`.
- **Breaking:** `export` of every exporter takes the `OnnxExportSettings` of
  [InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine) 0.3.0, the new name of `GraphExportSettings`,
  which is also importable from `open_vocabulary_segmentation` under the new name only. Exports made before still load.
- **Breaking:** towers built by hand take a `ModelRuntime`, the new name of `GraphRuntime`.

### Removed

- **Breaking:** `CheckpointConfig.read_model_type`; use `checkpoint_loader().load_model_type()`.

### Fixed

- The batch sizes of a box-prompted segmenter, its own and that of `box_detector`, reach both models when `settings` is
  replaced after loading; each model split the images by the size it was loaded with.

## [0.1.0] - 2026-12-27

### Added

- `GraphExportSettings` of `inference_engine`, also importable from `open_vocabulary_segmentation`: the runtime, opset,
  and Triton names and serving options of an export, for `export` of every exporter.

### Changed

- **Breaking:** exports are written by the exporters instead of the settings, for ONNX Runtime and Triton alike. Each
  exporter sits with the code it exports instead of in `exports`, with its loader and manifest. Directories exported
  before still load.

  | Before, from `open_vocabulary_segmentation.exports` | After, from `open_vocabulary_segmentation.backends` |
  | --------------------------------------------------- | --------------------------------------------------- |
  | `PromptableSegmenterOnnxExporter`, `PromptableExportLoader`, `PromptableExportManifest` | `mask_decoder.export` |
  | `Sam3ConceptOnnxExporter`, `ConceptExportLoader`, `ConceptExportManifest` | `sam3.concept_export` |
  | `TrackerOnnxExporter`, `TrackerExportLoader`, `TrackerExportManifest` | `memory_tracker.export` |
  | `ConceptTrackerOnnxExporter`, `ConceptTrackerExportLoader`, `ConceptTrackerExportManifest` | `sam3.concept_tracker_export` |
  | `GraphCallRecorder` | `tracker_export` |

  | Before | After |
  | ------ | ----- |
  | `PromptableSegmenterSettings.export_onnx(directory)` | `PromptableSegmenterOnnxExporter().export(settings, directory)` |
  | `SegmenterSettings.export_onnx(directory)` of SAM 3 | `Sam3ConceptOnnxExporter().export(settings, directory)` |
  | `SegmenterSettings.export_onnx(directory)` of a box-prompted backend | `PromptableSegmenterOnnxExporter().export(settings.promptable_settings(), directory)` |
  | `ObjectTrackerSettings.export_onnx(directory)` | `TrackerOnnxExporter().export(settings, directory)` |
  | `ConceptTrackerSettings.export_onnx(directory)` | `ConceptTrackerOnnxExporter().export(settings, directory)` |
  | `export_triton(directory, prefix, config)` of any settings | `export` of the same exporter with `GraphExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix=prefix, triton_model=config)` as third argument |
  | `export_triton(settings, directory, prefix, config)` of any exporter | as above |
  | `<exporter>(exporter=OnnxExporter(opset_version=n))` | `GraphExportSettings(opset_version=n)` given to `export` |
  | `exports.ExportTargets` | `GraphExportSettings`; `TRITON_REPOSITORY_DIRECTORY` is on every manifest |

- **Breaking:** modules no longer repeat the name of their folder. Names imported from a sub-package, such as
  `from open_vocabulary_segmentation.result import SegmentationResult`, stay where they were; only imports of the modules
  themselves change.

  | Folder | Before | After |
  | ------ | ------ | ----- |
  | `backends.florence2` | `promptable_segmenter`, `referring_segmenter` | `promptable`, `referring` |
  | `backends.mask_decoder` | `prompt_mask`, `mask_decoder_graph` | `prediction`, `prompt_graph` |
  | `backends.memory_tracker.graphs` | `graph_adapter`, `memory_attention_graph`, `memory_attention_adapter`, `memory_encoder_graph`, `memory_encoder_adapter`, `mask_decoder_graph`, `vision_graph` | `adapter`, `attention`, `attention_adapter`, `encoder`, `encoder_adapter`, `mask_decoder`, `vision` |
  | `backends.sam3` | `promptable_segmenter` | `promptable` |
  | `backends.sam3.graphs` | `detector_graph`, `geometry_graph`, `text_graph`, `video_vision_graph`, `vision_graph` | `detector`, `geometry`, `text`, `video_vision`, `vision` |
  | `exemplars` | `box_exemplars`, `image_exemplars` | `boxes`, `per_image` |
  | `image` | `rgb_image` | `rgb` |
  | `object_prompt` | `object_appearance`, `mask_prompt`, `object_prompt` | `appearance`, `mask`, `target` |
  | `promptable` | `promptable_input` | `input` |
  | `result` | `segmentation_result`, `mask_generation_result`, `object_segmentation`, `object_segmentation_result`, `semantic_segmentation_result` | `instances`, `mask_generation`, `object`, `objects`, `semantic` |
  | `video.concept_tracking` | `concept_frame`, `tracked_segmentation` | `frame`, `instance` |
  | `video.object_tracking` | `tracked_frame`, `tracked_object` | `frame`, `object` |

- **Breaking:** `ImageSize` is that of the `image-size` package, still importable from `open_vocabulary_segmentation`.
- Images are converted to RGB by `image_container`: transparent pixels are composited over white. Before, transparency was
  dropped. Single-channel images of more than 8 bits are stretched to 8 bits as before.
- `MaskOverlayRenderer` draws with `image_drawing` instead of OpenCV. Outlines and prompt markers may differ by pixels at
  their edges.
- `Sam3ConceptOnnxExporter` given a box-prompted backend names the exporter and settings to use instead.
- An invalid Triton model name is reported after the checkpoint is loaded, no longer before.
- Requires `open-vocabulary-detector>=0.1.0`, `inference-engine>=0.2.0`, `geometry>=0.3.0`, `image-container>=0.4.0`,
  `image-size>=0.1.0`, `color>=0.2.0` and `image-drawing>=0.3.0`.

### Removed

- **Breaking:** `export_onnx` and `export_triton` of `PromptableSegmenterSettings`, `SegmenterSettings`,
  `ObjectTrackerSettings` and `ConceptTrackerSettings`, replaced as above.
- **Breaking:** `image.image_input`; import `ImageInput` from `open_vocabulary_segmentation.image`.
