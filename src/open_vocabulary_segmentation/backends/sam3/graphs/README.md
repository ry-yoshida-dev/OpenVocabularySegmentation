# graphs

## Overview

SAM 3 concept segmentation as four graphs, run by PyTorch or exported to ONNX: the PyTorch modules wrapping the
`transformers` detector are the graphs exported. Together they compute `Sam3Model.forward` (and
`Sam3LiteTextModel.forward`) exactly.

- **Vision**: `pixel_values` of a mini-batch in, the three FPN levels the detector reads and the position encoding of
  the last one out.
- **Text**: token ids and attention masks in, the text features projected to the detector width out.
- **Geometry**: the normalized CXCYWH boxes of one image with their labels, and the last FPN level of that image in,
  one token per box followed by the CLS token out. The batch is one image, since `roi_align` pools from a list of
  boxes per image whose length an exported graph would fix; boxes of several images are encoded image by image.
- **Detector**: the image features and one prompt row per image in, the outputs of `Sam3Model.forward` out (mask,
  box, match and presence logits, semantic map). It is `Sam3Model.forward` itself, given the rows as `text_embeds`.

Image, text, box and token counts stay dynamic.

Video concept tracking (`Sam3VideoModel`) runs the same detector graphs and the memory tracker graphs of its tracker
([memory_tracker/graphs/](../../memory_tracker/graphs/README.md)). Its vision graph encodes a frame once for both: the
FPN levels of the detector, then the tracker neck on the same backbone features. `Sam3VideoTowers.install` puts
adapters in place of the detector and of the tracker features, so the video model keeps its session and its fusion of
detections and tracks.

## Components

| Component | Description |
| --------- | ----------- |
| [vision_graph.py](./vision_graph.py) | `Sam3VisionGraph`: the vision encoder. |
| [text_graph.py](./text_graph.py) | `Sam3TextGraph`: the text encoder and its projection. |
| [geometry_graph.py](./geometry_graph.py) | `Sam3GeometryGraph`: the geometry encoder of the boxes of one image. |
| [detector_graph.py](./detector_graph.py) | `Sam3DetectorGraph`: DETR encoder and decoder, scoring and mask decoder on prompt rows. |
| [modules.py](./modules.py) | `Sam3ConceptModules`: the PyTorch modules of the four graphs, wrapping one detector. |
| [towers.py](./towers.py) | `Sam3ConceptTowers`: the four graphs, run by any `GraphRuntime`. |
| [video_vision_graph.py](./video_vision_graph.py) | `Sam3VideoVisionGraph`: the vision encoder of SAM 3 video, giving the detector and tracker features of a frame. |
| [video_features.py](./video_features.py) | `Sam3VideoFeatures`: the outputs of the video vision graph, standing in for the vision outputs of the detector. |
| [detector_adapter.py](./detector_adapter.py) | `DetectorAdapter`: runs the vision and detector graphs in place of the detector of the video model. |
| [tracker_features_adapter.py](./tracker_features_adapter.py) | `TrackerFeaturesAdapter`: gives the tracker features of a frame from the video vision graph. |
| [video_modules.py](./video_modules.py) | `Sam3VideoModules`: the PyTorch modules of the concept and tracker graphs, wrapping one video model. |
| [video_towers.py](./video_towers.py) | `Sam3VideoTowers`: the concept and tracker graphs of SAM 3 video and their installation in the model. |
