# tests

## Overview

Unit tests that run without downloading model weights, plus smoke tests of every backend on real checkpoints
(marked `slow`, skipped unless `pytest --run-slow` is given).

## Components

| Component | Description |
| --------- | ----------- |
| [conftest.py](./conftest.py) | Shared fixtures (a prompt mixing text and visual queries, tiny random SAM, SAM 2, EdgeTAM and SAM 3 tracker checkpoints, tiny random SAM 2, SAM 3 tracker and EdgeTAM video checkpoints, and tiny SAM 3 concept and SAM 3 video checkpoints with a tokenizer of single letters) and the `--run-slow` option. |
| [stub_promptable.py](./stub_promptable.py) | `StubPromptableSegmenter`: a SAM-family segmenter on stub graphs, the decoder painting the mask prompt, boxes and points into its logits, and checkpoint patching. |
| [test_sam_family_graphs.py](./test_sam_family_graphs.py) | The graphs of SAM, SAM 2, EdgeTAM and the SAM 3 tracker decoding points, boxes, both, single points, masks and appearances as the `transformers` models do, with both mask heads. |
| [test_sam_family_export.py](./test_sam_family_export.py) | ONNX and Triton (HTTP and gRPC, on an in-process server) exports of SAM, SAM 2, EdgeTAM and the SAM 3 tracker matching PyTorch over image mini-batches, every prompt kind, and the masks and appearances of the PyTorch segmenter; export files and serving configs, runtime and backend checks. |
| [test_promptable_segmenter.py](./test_promptable_segmenter.py) | Prompt mapping into the model frame, head selection per `MaskOutput`, grouping and passes, encoding reuse, refinement and validation. |
| [test_object_prompt.py](./test_object_prompt.py) | `ObjectPrompt`, `MaskLogits`, `ModelFrame`, `PromptSignature`, `PromptArrays` token layouts, `DecodedMasks` and `MaskOutput`. |
| [test_object_segmentation_result.py](./test_object_segmentation_result.py) | `ObjectSegmentationResult` items, filters, best candidates, NMS and maps; mask bounds and suppression; `SemanticSegmentationResult`. |
| [test_exemplars.py](./test_exemplars.py) | `BoxExemplars`, `ImageExemplars`, SAM 3 exemplar tensors and prediction accumulation. |
| [test_mask_generation.py](./test_mask_generation.py) | Crop layout, point grids, cut detection, region cleanup, generation options, the generator and its result. |
| [test_video_tracking.py](./test_video_tracking.py) | `TrackedFrame`, `ConceptFrame`, offline and streaming session validation, propagation passes, resets and stream history pruning. |
| [test_rgb_image.py](./test_rgb_image.py) | `RgbImage` conversion of RGB, channel-ordered containers, high bit depth grayscale and transparent images. |
| [test_configuration.py](./test_configuration.py) | Every YAML preset matching its settings schema recursively with every ONNX Runtime option at its default, preset coverage of every backend, backend capabilities, settings validation and the promptable settings of box-prompted backends. |
| [test_checkpoint_loader.py](./test_checkpoint_loader.py) | The checkpoint loader of every settings class, and pickled weights refused by every SAM-family segmenter and tracker. |
| [test_segmenter.py](./test_segmenter.py) | Shared mini-batching, post-processing (threshold, mask NMS, sorting), merging of queries per class, `ImageContainer` inputs, exemplar validation, query kind and backend checks. |
| [test_segmentation_result.py](./test_segmentation_result.py) | `SegmentationResult` construction, boxes from masks, selection by class, query, area and rank, mask NMS, class and union masks, label maps, counts, and `MaskOverlap`. |
| [test_segmentation.py](./test_segmentation.py) | `Segmentation` crop slices, crops keeping the container type, cutouts in RGB, size checks and polygons. |
| [test_overlay_renderer.py](./test_overlay_renderer.py) | `MaskOverlayRenderer` tinting, blending of overlapping masks, outlines, prompts and every result type. |
| [test_box_prompted.py](./test_box_prompted.py) | Detector boxes masked by a promptable segmenter with the detector's confidences and queries, skipped images, shared passes, clipping and checkpoint checks. |
| [test_florence2_polygons.py](./test_florence2_polygons.py) | Florence-2 polygon parsing, rasterization and location tokens of region prompts. |
| [stub_sam3.py](./stub_sam3.py) | `StubSam3`: SAM 3 concept graphs and a processor whose features reveal texts and geometry calls. |
| [test_sam3_concept_export.py](./test_sam3_concept_export.py) | SAM 3 concept segmentation exported to ONNX and Triton (HTTP and gRPC) giving the detector outputs and semantic maps of PyTorch for text, visual and exemplar queries; manifest, server batching, runtime checks. |
| [recording_graph.py](./recording_graph.py) | `RecordingGraph`: runs a graph and records its inputs and outputs. |
| [test_graph_call_recorder.py](./test_graph_call_recorder.py) | Graphs that record another reporting the device its outputs stay on. |
| [triton_serving.py](./triton_serving.py) | `serve`: the Triton repository of an export served in process. |
| [tracking_scenarios.py](./tracking_scenarios.py) | Noise frames, prompts, offline and streaming tracking scenarios and frame comparisons shared by the object and concept tracker tests. |
| [test_concept_tracker_export.py](./test_concept_tracker_export.py) | SAM 3 video concept tracking exported to ONNX and Triton (HTTP and gRPC) tracking text and visual queries as with PyTorch, the files of an export, unbatched Triton models and runtime checks. |
| [test_tracker_export.py](./test_tracker_export.py) | Video trackers exported to ONNX and Triton (HTTP and gRPC) tracking as with PyTorch, the files of an export, unbatched Triton models and runtime checks. |
| [test_tracker_graphs.py](./test_tracker_graphs.py) | Video trackers on graphs tracking exactly as the `transformers` models alone, offline and streaming, with box and mask prompts, and the memory attention taking whole memory frames. |
| [test_sam3_concept_graphs.py](./test_sam3_concept_graphs.py) | The SAM 3 concept graphs giving the outputs of `Sam3Model.forward` for text queries, exemplars of several images padded to the longest, and the geometry of visual references. |
| [test_sam3_video_graphs.py](./test_sam3_video_graphs.py) | SAM 3 video concept tracking on graphs tracking exactly as the `transformers` video model alone, offline and streaming, and the graphs it runs. |
| [test_sam3_prompt_encoder.py](./test_sam3_prompt_encoder.py) | SAM 3 visual queries as the visual text plus reference geometry, padding and geometry reuse. |
| [test_sam3_prompt_encoding.py](./test_sam3_prompt_encoding.py) | SAM 3 text features repeated per image, reuse per prompt and validation. |
| [test_package_import.py](./test_package_import.py) | Importing the package loads no backend (`transformers` models), ModelLoader or HuggingFaceAccount. |
| [test_real_models.py](./test_real_models.py) | `slow`: every interface on real checkpoints: open-vocabulary backends, promptable segmentation with refinement, Florence-2 boxes, mask generation, object tracking with corrections and backward passes, concept tracking with track removal, SAM 3 exemplars and semantics; masks are checked by IoU and blank images must stay empty; SAM 3 is skipped until its gated weights are cached. |
