# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

### Added

- Video object tracking with SAM 3.1 through `ObjectTrackerLoader` and the `tracker/sam3/v3_1` preset, offline and
  streaming, from points, boxes and masks, with PyTorch only. Objects given by masks on one frame are tracked up to 16 in
  one pass. SAM 3 stays the default of the `sam3` backend. Concept tracking and the export of the object tracker still
  refuse SAM 3.1.

### Changed

- **License:** the package is now under `MIT AND LicenseRef-SAM`. The new folder
  `backends/sam/models/sam3/multiplex_tracker` is a derivative work of Meta's SAM 3 under the SAM License, whose text and
  notice are in the folder and in the wheel; everything else stays under the MIT License.
- Building the package needs setuptools 77.

## [0.5.0] - 2026-12-31

### Added

- SAM 3.1 (`facebook/sam3.1`): concept segmentation, promptable segmentation and mask generation through the `sam3`
  backend, with exports and the `v3_1` presets. Meta's checkpoint file is converted in memory while it is loaded; it is a
  pickle, so the settings need `weights.is_pickle_allowed: true`. Its video tracker is not supported, and both trackers
  refuse it.
- `Checkpoint.has_file` and `Checkpoint.load_pickled_tensors`, which scans a pickle before it reads its tensors.

### Changed

- **Breaking:** exports of SAM 3 concept segmentation and concept tracking made before must be made again: their vision
  part now also returns `cls_token`, and exports without it are refused.

### Fixed

- **Breaking:** SAM 3, SAM 3.1 and SAM 3-LiteText give the scores and masks of Meta's code for text and visual queries,
  in images and in concept tracking. Prompts without box exemplars lacked the CLS token of the geometry encoder, as they
  do in `transformers`. Scores of found objects move by about 0.01 to 0.13, so check your thresholds; prompts with box
  exemplars give the same results as before.

## [0.4.0] - 2026-12-29

### Added

- `postprocessing.MaskBinarizer` upscales predicted masks to the image and binarizes them a few at a time.

### Changed

- Needs OpenVocabularyDetector 0.5.0, InferenceEngine 0.8.0, ModelDownloader 0.6.0, ModelLoader 0.2.0,
  ImageContainer 0.5.1 and ImageTools 0.3.0.
- The presets list `fixed_batch_size` of the Core ML settings.
- **Breaking:** `SegmentationResult` and `MaskGenerationResult` refuse confidences and scores outside `[0, 1]`, which
  they always documented, and `SegmentationResult.from_masks` refuses masks of another height and width than the image
  instead of reshaping them into scrambled ones.
- `segment_semantic_images` of SAM 3 no longer builds the instance masks it does not return.
- **Breaking:** `Florence2Engine.detect_regions`, `segment_regions` and `segment_referred` take the image features of the
  new `encode_images` instead of pixel values, and the Florence-2 `EncodedImage` holds them.
- Florence-2 encodes each image once for all its queries and boxes instead of once per generation.
- In half precision, Florence-2 polygons no longer depend on how many boxes are generated together, so they can differ
  from those of 0.3.0.
- In half precision, SAM 3 instance masks are upscaled in 32 bits, which moves a few pixels at their borders.

### Fixed

- `PromptableSegmenter.segment_images` and `OpenVocabularySegmenter.segment_images` check the prompts, encodings and
  exemplars of every image before the first one is encoded, as documented; a mistake in the last image used to discard
  the work on all the others. Florence-2 refuses an unsupported `MaskOutput` before it reads the image.
- `Sam3Segmenter` could segment with the prompt of another thread when it was called from several.
- SAM 3 and the object trackers upscale 8 masks at a time instead of all at once, and SAM-family segmenters no longer
  hold every full-size mask twice.
- Automatic mask generation with crop layers failed on images a few pixels wide or high.
- NaN passed the range checks of scores and probabilities.
- `load_segmenter` checks the use of the SAM-family weights, or opens their export, before it downloads the box
  detector, and exports of SAM 3 concept segmentation and of the video trackers are refused before their models are
  opened.
- The streaming examples write each frame when it is tracked instead of keeping the whole rendered video in memory.
- A text longer than the 32 tokens SAM 3 reads is refused with its name instead of an error about tensor shapes.
- A text Florence-2 cannot read, because it is too long or contains the image token, is refused with its name instead of
  an error about tensor indices.
- SAM failed on images more than 2048 times as long as they are wide, or the reverse.
- Offline sessions of the object and concept trackers read frames 1 or 3 pixels high with their axes swapped.
- `segment_directory.py` names an overlay after the whole file name, `photo.jpg_overlay.png`, as `photo.jpg` and
  `photo.png` overwrote each other's, and refuses to write into the image directory.
- `track_video.py` and `track_concepts.py` refuse to overwrite the video they read and tell when the output cannot be
  written; `track_video.py` refuses an object given twice and a `--frame` the video does not have, which it ignored with
  `--stream`. `segment_objects.py` refuses a second box and a box in `--refine`, which it ignored. The examples read
  their prompts before they load a model.

## [0.3.0] - 2026-12-28

Needs InferenceEngine 0.6.0 and OpenVocabularyDetector 0.4.0.

### Changed

- **Breaking:** `generation` is `postprocessing.mask_generation`, and the presets under `config/generation` are under
  `config/mask_generation`. `CropBox` is in `preprocessing` and `RegionCleaner` in `postprocessing`.
- **Breaking:** modules are grouped by role; everything exported at the top level still is, except the classes
  `SegmenterLoader` and `PromptableSegmenterLoader`, which are the functions `load_segmenter` and
  `load_promptable_segmenter`.

  | Before | After |
  | ------ | ----- |
  | `object_prompt`, `exemplars` | `prompt` |
  | `segmenter` | `backends.segmenter` |
  | `segmenter_loader.SegmenterLoader.load(settings)` | `loading.load_segmenter(settings)` |
  | `promptable.PromptableSegmenter` | `backends.promptable_segmenter` |
  | `promptable.PromptableSegmenterLoader.load(settings)` | `loading.load_promptable_segmenter(settings)` |
  | `promptable.EncodedImage` | `results` |
  | `promptable.PromptableSegmenterSettings` | `settings` |
  | `promptable.MaskOutput` | `prompt` |
  | `promptable.ModelInputPlacement` | `preprocessing` |
  | `backends.checkpoint` | `loading.checkpoint` |
  | `backends.PromptElement` | `prompt` |
  | `backends.sam` | `backends.sam.models.sam1` |
  | `backends.sam2`, `sam3`, `edgetam` | `backends.sam.models.sam2`, `sam3`, `edgetam` |
  | `backends.mask_decoder`, `memory_tracker`, `parts`, `tracker_export` | the same names in `backends.sam` |

- **Breaking:** what was called an export manifest is named after what it holds, as in InferenceEngine. The JSON files
  are unchanged, so existing exports load.

  | Before | After |
  | ------ | ----- |
  | `backends.export_manifest.SegmenterExportManifest` | `export.ExportedSegmenterModels` |
  | `PromptableExportManifest` | `ExportedPromptableModels` |
  | `ObjectTrackerExportManifest` | `ExportedObjectTrackerModels` |
  | `ConceptExportManifest` | `ExportedConceptModels` |
  | `ConceptTrackerExportManifest` | `ExportedConceptTrackerModels` |
  | `manifest` in the `export` folders | `models` in the same folders |

- **Breaking:** `RegionCleaner` cleans and deduplicates a `MaskGenerationResult` with `clean`, and takes the
  `iou_threshold` of the deduplication; one mask is cleaned by `clean_mask`, which replaces `clean` and `remove`.
- `AutomaticMaskGenerator` encodes `execution.batch_size` crops at once, across images in `generate_images`.

### Fixed

- Masks cleaned of small regions are deduplicated by the larger of `box_nms_threshold` and `crop_nms_threshold`, as in
  SAM, instead of `box_nms_threshold`.

### Removed

- **Breaking:** `PromptableInput`. Write `ImageInput | EncodedImage`, which it stood for.
- **Breaking:** `open_vocabulary_segmentation.image`. Import `ImageInput` from `open_vocabulary_segmentation` or
  `image_container`, and replace `RgbConverter.from_input(image)` with
  `PILImageContainer.from_input(image, high_bit_depth=HighBitDepth.STRETCH).value` of `image_container`. How images are
  converted is unchanged.

## [0.2.0] - 2026-12-28

### Changed

- **Breaking:** classes are named after what they do, and their modules with them. What they do, the settings and the
  directories exported before are unchanged.

  | In `open_vocabulary_segmentation` | Before | After |
  | --------------------------------- | ------ | ----- |
  | top level, `backends` | `TrackerBackend` | `ObjectTrackerBackend` |
  | top level, `video` | `TrackingSession` | `ObjectTrackingSession` |
  | `image` | `RgbImage` | `RgbConverter` |
  | `promptable` | `ModelFrame` | `ModelInputPlacement` |
  | `results` | `MaskBounds` | `MaskBoundsCalculator` |
  | `results` | `MaskContour` | `MaskContourTracer` |
  | `results` | `MaskOverlap` | `MaskIouCalculator` |
  | `results` | `MaskSuppression` | `MaskSuppressor` |
  | `results` | `SourceImage` | `SourceImageValidator` |
  | `backends.florence2` | `LocationTokens` | `LocationTokenWriter` |
  | `backends.memory_tracker.export` | `TrackerExportLoader` | `ObjectTrackerExportLoader` |
  | `backends.memory_tracker.export` | `TrackerExportManifest` | `ObjectTrackerExportManifest` |
  | `backends.memory_tracker.export.onnx` | `TrackerOnnxExporter` | `ObjectTrackerOnnxExporter` |
  | `backends.memory_tracker.parts` | `ExportableRotaryEncoding` | `RotaryEncodingPatcher` |
  | `backends.model_weights_serializer` | `ExportedModelWeights` | `ModelWeightsSerializer` |
  | `backends.sam3` | `Sam3Prediction` | `Sam3PredictionAccumulator` |
  | `backends.tracker_export` | `NoiseFrames` | `NoiseFrameGenerator` |

  Fields and parameters holding one of them, or a `TorchDevicePlacement` of `inference_engine`, follow:

  | Before | After |
  | ------ | ----- |
  | `EncodedImage.frame`, `frame` of `PromptArrays.build` | `placement` |
  | `runtime` of `Florence2Engine`, `MemoryObjectTracker`, `MemoryTrackingSession`, `Sam3ConceptTracker`, `Sam3ConceptTrackingSession`, `RecordedParts` and the `to_runtime` methods | `device_placement` |

- **Breaking:** `ImageSize` is that of the `image-tools` package, which replaces `image-size` as a dependency. It is still
  importable from `open_vocabulary_segmentation`.
- **Breaking:** settings are plain values, and a loader per settings class loads what they describe, in
  place of `build()`:

  | Before | After |
  | ------ | ----- |
  | `segmenter_settings.build()` | `SegmenterLoader.load(segmenter_settings)` |
  | `promptable_settings.build()` | `PromptableSegmenterLoader.load(promptable_settings)` |
  | `mask_generator_settings.build()` | `MaskGeneratorLoader.load(mask_generator_settings)` |
  | `object_tracker_settings.build()` | `ObjectTrackerLoader.load(object_tracker_settings)` |
  | `concept_tracker_settings.build()` | `ConceptTrackerLoader.load(concept_tracker_settings)` |
  | `PromptableSegmenterSettings.segmenter_class()` | `PromptableBackend.segmenter_class` |

- **Breaking:** how a model runs is the field `execution` of every settings class, a `RuntimeSettings` of
  `inference_engine`, which the settings no longer inherit from. It holds `device`, `precision`, `batch_size`, `runtime`,
  `onnx_runtime`, `triton_url` and `triton_protocol`; the names of the fields are unchanged. The box detector has its
  own.

  | Before | After |
  | ------ | ----- |
  | `SegmenterSettings(..., device=d, batch_size=2)` | `SegmenterSettings(..., execution=RuntimeSettings(device=d, batch_size=2))` |
  | `settings.precision` | `settings.execution.precision` |
  | `replace(settings, runtime=r)` | `replace(settings, execution=replace(settings.execution, runtime=r))` |
  | `device: cuda` in a YAML section | `execution:` with `device: cuda` below it |
  | the override `segmenter.runtime=onnx` | `segmenter.execution.runtime=onnx` |

  Settings built without `batch_size` run 16 images per forward pass instead of 4. The presets keep the batch sizes they
  had.
- **Breaking:** the checkpoint is the field `weights` of every settings class, the `WeightsSettings` of ModelDownloader,
  imported from `model_downloader`, with the sections `name`, `license`, `revision` and `is_pickle_allowed`. Pickled
  weights are refused unless `is_pickle_allowed` is set. Directories exported before still load.

  | Before | After |
  | ------ | ----- |
  | `weights_path="facebook/sam2.1-hiera-tiny"` | `weights=WeightsSettings(name="sam2.1-hiera-tiny")`; the repository id is found too |
  | `weights_path: facebook/sam3` in a YAML section | `weights:` with `name: facebook/sam3` below it |
  | `weights_path` of `EncodedImage`, `MaskLogits` and `ObjectAppearance` | `weights_name` |
  | `PromptableSegmenter.source_weights_path` | `PromptableSegmenter.weights_name` |

- **Breaking:** `open_vocabulary_segmentation.result` is `open_vocabulary_segmentation.results`.
- **Breaking:** every segmenter, tracker and mask generator has a required `license`, that of its weights with the terms
  of their training datasets; a box-prompted segmenter combines those of its detector and its segmenter. The loaders take
  a `ModelDownloader` as second argument and the exporters as `model_downloader`, whose use policy refuses weights before
  they are downloaded.
- The checkpoints of SAM, SAM 2.1 and EdgeTAM are declared in `backends.<backend>.weights`, pinned to a commit and
  verified, and those of Florence-2 are the ones of `open_vocabulary_detector`. SAM 3 and SAM 3-LiteText are not declared:
  their SAM License is not in `license_kit`.
- **Breaking:** backends load from a `backends.checkpoint.Checkpoint`, a checkpoint whose use has been checked:

  | Before, in `open_vocabulary_segmentation.backends` | After |
  | -------------------------------------------------- | ----- |
  | `checkpoint_config.CheckpointConfig.require_model_type(path, model_types)` | `Checkpoint.require_model_type(model_types)` |
  | `SamPromptableSegmenter(settings)` and the other promptable segmenters | `SamPromptableSegmenter.from_checkpoint(settings, checkpoint)` |
  | `Sam3Segmenter(settings)`, `MemoryObjectTracker(settings)`, `Sam3ConceptTracker(settings)` | the same with `.from_checkpoint(settings, checkpoint)` |
  | `Florence2Segmenter(settings)`, `Florence2ReferringSegmenter(settings)` | the same with `settings`, `license` and `engine=Florence2Engine.from_checkpoint(checkpoint, settings.execution)` |
  | `load_modules(weights_path)`, `load_processor(weights_path)` | `load_modules(checkpoint)`, `load_processor(checkpoint)` |
  | `MemoryObjectTracker.load_model(settings)`, `Sam3ConceptTracker.load_model(settings)` | `load_model(backend, checkpoint)`, `load_model(checkpoint)` |

- **Breaking:** what depends on the backend is refused with a `ValueError` by the loader, before anything is downloaded,
  instead of by the settings: a `box_detector` missing for a box-prompted backend or given for another one, and
  Florence-2 with ONNX Runtime or Triton.
- **Breaking:** the thresholds of `SegmenterSettings` are the `DetectionThresholds` of `open_vocabulary_detector`.
  `SegmentationThresholds`, a subclass adding nothing, is gone: write `DetectionThresholds` with the same fields.
- **Breaking:** exports are written through the `OnnxCheckpointExporter` of `inference_engine`, and
  `GraphExportSettings` is its `OnnxExportSettings`, with the same fields. The exporters moved to a folder `onnx`, so that
  exports open without what writing one needs. Directories exported before still load.

  | Exporter | Before, from `open_vocabulary_segmentation.backends` | After |
  | -------- | ---------------------------------------------------- | ----- |
  | `PromptableSegmenterOnnxExporter` | `mask_decoder.export` | `mask_decoder.export.onnx` |
  | `Sam3ConceptOnnxExporter` | `sam3.concept_export` | `sam3.concept_export.onnx` |
  | `TrackerOnnxExporter` | `memory_tracker.export` | `memory_tracker.export.onnx` |
  | `ConceptTrackerOnnxExporter` | `sam3.concept_tracker_export` | `sam3.concept_tracker_export.onnx` |

- **Breaking:** `open_vocabulary_segmentation.options` is split; the names below stay importable from
  `open_vocabulary_segmentation`.

  | Name | Now in |
  | ---- | ------ |
  | `SegmenterBackend`, `PromptableBackend`, `TrackerBackend`, `PromptElement` | `open_vocabulary_segmentation.backends` |
  | `MaskOutput` | `open_vocabulary_segmentation.promptable` |
  | `PropagationDirection` | `open_vocabulary_segmentation.video` |

- **Breaking:** the models a segmenter or tracker is split into are called parts, and those of one checkpoint are one
  class instead of a `*Modules` and a `*Towers` class with the same fields:

  | Before, in `open_vocabulary_segmentation.backends` | After |
  | -------------------------------------------------- | ----- |
  | `mask_decoder.MaskDecoderModules`, `mask_decoder.MaskDecoderTowers` | `mask_decoder.MaskDecoderParts` |
  | `memory_tracker.graphs`, `sam3.graphs` | `memory_tracker.parts`, `sam3.parts` |
  | the graph base classes of `mask_decoder` | `parts.SegmenterModule`, `parts.ImageEncoderModule`, `parts.ModelParts` |
  | `tracker_export.GraphCallRecorder` | `tracker_export.CallRecorder` |

- **Breaking:** segmenters and trackers are dataclasses of what they run, already loaded, and constructing one loads
  nothing; `BoxPromptedSegmenter` takes its box detector and promptable segmenter. The loader of an export rebuilds its
  model.
- **Breaking:** the Florence-2 promptable segmenter refuses `MaskOutput.BEST_OF_MULTIPLE` and `ALL_CANDIDATES` with a
  `ValueError`. It writes one mask per box and ignored them.
- **Breaking:** `RegionCleaner.remove(mask, is_hole=True)` replaces `remove(mask, RegionKind.HOLE)`, and `is_hole=False`
  replaces `RegionKind.ISLAND`.
- `MaskGenerationResult` and `TrackedFrame` reject masks that are not boolean, as the other results do.

### Removed

- **Breaking:** `ObjectTracker.BACKENDS`, which every tracker filled with every backend, and its check.
- Internal types repeating what other types say: `PromptSignature`, `PromptMask`, `CropCandidates`, `PreprocessedImages`,
  `PretrainedProcessor`, `QueryGroup`, `ExemplarTensors`, `ReferenceGeometry`, `Sam3VideoFeatures`, `AreaRange` and
  `RegionKind`.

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
