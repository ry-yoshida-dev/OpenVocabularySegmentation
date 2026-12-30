# tests

## Overview

Unit tests that run without downloading model weights, plus smoke tests of every backend on real checkpoints
(marked `slow`, skipped unless `pytest --run-slow` is given).

## Components

| Component | Description |
| --------- | ----------- |
| [conftest.py](./conftest.py) | Shared fixtures (a prompt mixing text and visual queries, tiny random SAM, SAM 2, EdgeTAM and SAM 3 tracker checkpoints, tiny random SAM 2, SAM 3 tracker and EdgeTAM video checkpoints, and tiny SAM 3 concept, SAM 3 video and SAM 3.1 checkpoints with a tokenizer of single letters) and the `--run-slow` option. |
| [stub_promptable.py](./stub_promptable.py) | `StubPromptableSegmenter`: a SAM-family segmenter on stub parts, the decoder painting the mask prompt, boxes and points into its logits, and patching the architecture of a checkpoint. |
| [test_sam_family_parts.py](./test_sam_family_parts.py) | The parts of SAM, SAM 2, EdgeTAM and the SAM 3 tracker decoding points, boxes, both, single points, masks and appearances as the `transformers` models do, with both mask heads. |
| [test_sam_family_export.py](./test_sam_family_export.py) | ONNX and Triton (HTTP and gRPC, on an in-process server) exports of SAM, SAM 2, EdgeTAM and the SAM 3 tracker matching PyTorch over image mini-batches, every prompt kind, and the masks and appearances of the PyTorch segmenter; export files and serving configs, runtime and backend checks. |
| [test_promptable_segmenter.py](./test_promptable_segmenter.py) | Prompt mapping into the model input, head selection per `MaskOutput`, grouping and passes, encoding reuse, refinement and validation. |
| [test_object_prompt.py](./test_object_prompt.py) | `ObjectPrompt`, `MaskLogits`, `ModelInputPlacement`, `PromptArrays` token layouts, `DecodedMasks` and `MaskOutput`. |
| [test_object_segmentation_result.py](./test_object_segmentation_result.py) | `ObjectSegmentationResult` items, filters, best candidates, NMS and maps; mask bounds and suppression; `SemanticSegmentationResult`. |
| [test_exemplars.py](./test_exemplars.py) | `BoxExemplars`, `ImageExemplars`, the box inputs of the SAM 3 geometry part and prediction accumulation. |
| [test_mask_binarizer.py](./test_mask_binarizer.py) | Upscaling and binarizing masks a few at a time, equal to one interpolation. |
| [test_mask_generation.py](./test_mask_generation.py) | Crop layout, point grids, cut detection, region cleanup, generation options, the generator, its encoder batches and its result. |
| [test_video_tracking.py](./test_video_tracking.py) | `TrackedFrame`, `ConceptFrame`, offline and streaming session validation, propagation passes, resets and stream history pruning. |
| [test_image_conversion.py](./test_image_conversion.py) | Every segmenter, mask generator and tracker stretching high bit depth grayscale images and reading containers in their channel order. |
| [test_configuration.py](./test_configuration.py) | Every YAML preset matching its settings schema recursively with every ONNX Runtime option at its default, preset coverage of every backend, backend capabilities, settings validation and the promptable settings of box-prompted backends. |
| [test_segmenter.py](./test_segmenter.py) | Shared mini-batching, post-processing (threshold, mask NMS, sorting), merging of queries per class, `ImageContainer` inputs, exemplar validation, query kind and backend checks. |
| [test_segmentation_result.py](./test_segmentation_result.py) | `SegmentationResult` construction, boxes from masks, selection by class, query, area and rank, mask NMS, class and union masks, label maps, counts, and `MaskIouCalculator`. |
| [test_segmentation.py](./test_segmentation.py) | `Segmentation` crop slices, crops keeping the container type, cutouts in RGB, size checks and polygons. |
| [test_overlay_renderer.py](./test_overlay_renderer.py) | `MaskOverlayRenderer` tinting, blending of overlapping masks, outlines, prompts and every result type. |
| [test_box_prompted.py](./test_box_prompted.py) | Detector boxes masked by a promptable segmenter with the detector's confidences and queries, skipped images, shared passes, clipping, checkpoint checks and the licenses of both models. |
| [local_checkpoint.py](./local_checkpoint.py) | `checkpoint_of`: the checkpoint of a local folder, as the loaders find it. |
| [test_weights.py](./test_weights.py) | Presets naming the declared checkpoints, licenses of catalogs, loaded models and exports, and uses refused before loading. |
| [test_florence2_engine.py](./test_florence2_engine.py) | Florence-2 on a tiny checkpoint: images encoded once for every query and box, generating what `transformers` generates from the pixels. |
| [test_florence2_promptable.py](./test_florence2_promptable.py) | The mask outputs the Florence-2 box segmenter refuses. |
| [test_florence2_polygons.py](./test_florence2_polygons.py) | Florence-2 polygon parsing, rasterization and location tokens of region prompts. |
| [stub_sam3.py](./stub_sam3.py) | `StubSam3`: SAM 3 concept parts and a processor whose features reveal texts and geometry calls. |
| [test_sam3_concept_export.py](./test_sam3_concept_export.py) | SAM 3 concept segmentation exported to ONNX and Triton (HTTP and gRPC) giving the detector outputs and semantic maps of PyTorch for text, visual and exemplar queries; record, server batching, runtime checks. |
| [recording_runtime.py](./recording_runtime.py) | `RecordingRuntime`: runs a part and records its inputs and outputs. |
| [test_call_recorder.py](./test_call_recorder.py) | Parts that record another reporting the device its outputs stay on. |
| [triton_serving.py](./triton_serving.py) | `serve`: the Triton repository of an export served in process. |
| [tracking_scenarios.py](./tracking_scenarios.py) | Noise frames, prompts, offline and streaming tracking scenarios and frame comparisons shared by the object and concept tracker tests. |
| [test_concept_tracker_export.py](./test_concept_tracker_export.py) | SAM 3 video concept tracking exported to ONNX and Triton (HTTP and gRPC) tracking text and visual queries as with PyTorch, the files of an export, unbatched Triton models and runtime checks. |
| [test_tracker_export.py](./test_tracker_export.py) | Video trackers exported to ONNX and Triton (HTTP and gRPC) tracking as with PyTorch, the files of an export, unbatched Triton models and runtime checks. |
| [test_tracker_parts.py](./test_tracker_parts.py) | Video trackers on parts tracking exactly as the `transformers` models alone, offline and streaming, with box and mask prompts, and the memory attention taking whole memory frames. |
| [test_sam3_concept_parts.py](./test_sam3_concept_parts.py) | The SAM 3 concept parts giving the outputs of `Sam3Model.forward`, run with the CLS token of its geometry encoder, for text queries, exemplars of several images padded to the longest, and the geometry of visual references; the CLS token of SAM 3 and SAM 3-LiteText. |
| [multiplex_checkpoint_writer.py](./multiplex_checkpoint_writer.py) | `write_multiplex_weights`: the weights of a tiny SAM 3 video model and of a tiny SAM 3.1 tracker with the file and tensor names Meta publishes SAM 3.1 with. |
| [test_multiplex_checkpoint.py](./test_multiplex_checkpoint.py) | SAM 3.1 checkpoints giving the detector and the promptable model every weight, segmenting and exported; unknown, missing and doubled tensors, unsafe or disallowed pickles, concept tracking and tracker exports refused. |
| [test_multiplex_tracker.py](./test_multiplex_tracker.py) | SAM 3.1 object tracking: every weight loaded, slots, the frames attended to, attention in blocks, streams equal to whole videos, pruning, objects sharing and leaving buckets, removal, and refused overrides. |
| [test_sam3_video_parts.py](./test_sam3_video_parts.py) | SAM 3 video concept tracking on parts tracking exactly as the `transformers` video model alone with the CLS token in its prompts, offline and streaming, and the parts it runs. |
| [test_sam3_prompt_encoder.py](./test_sam3_prompt_encoder.py) | SAM 3 visual queries as the visual text plus reference geometry, padding and geometry reuse. |
| [test_sam3_prompt_encoding.py](./test_sam3_prompt_encoding.py) | The row of a query in the SAM 3 prompt features, and their validation. |
| [test_package_import.py](./test_package_import.py) | Importing the package loads no backend (`transformers` models). |
| [test_real_models.py](./test_real_models.py) | `slow`: every interface on real checkpoints: open-vocabulary backends, promptable segmentation with refinement, Florence-2 boxes, mask generation, object tracking with corrections and backward passes, concept tracking with track removal, SAM 3 exemplars and semantics; masks are checked by IoU and blank images must stay empty; SAM 3 and SAM 3.1 are skipped until their gated weights are cached. |
