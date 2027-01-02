# parts

## Overview

SAM 3 concept segmentation as four parts, run by PyTorch or exported to ONNX: the PyTorch modules wrapping the
`transformers` detector are the parts exported. Together they compute what Meta's code does: `Sam3Model.forward` (and
`Sam3LiteTextModel.forward`), except that a prompt without boxes on the image also reads the CLS token of its geometry.

- **Vision**: `pixel_values` of a mini-batch in, the three FPN levels the detector reads (all of SAM 3.1, all but the
  last of SAM 3), the position encoding of the last one and the CLS token the geometry encoder gives each image without
  boxes out. The token depends on the image alone, so it is encoded here once for all queries.
- **Text**: token ids and attention masks in, the text features projected to the detector width out.
- **Geometry**: the normalized CXCYWH boxes of one image with their labels, and the last FPN level of that image in,
  one token per box followed by the CLS token out. The batch is one image, since `roi_align` pools from a list of
  boxes per image whose length an exported part would fix; boxes of several images are encoded image by image.
- **Detector**: the image features and one prompt row per image in, the outputs of `Sam3Model.forward` out (mask,
  box, match and presence logits, semantic map). It is `Sam3Model.forward` itself, given the rows as `text_embeds`.

Image, text, box and token counts stay dynamic.

Video concept tracking (`Sam3VideoModel`) runs the same detector parts and the memory tracker parts of its tracker
([memory_tracker/parts/](../../../memory_tracker/parts/README.md)). Its vision part encodes a frame once for both: the
FPN levels of the detector, then the tracker neck on the same backbone features. `Sam3VideoParts.install` puts
adapters in place of the detector and of the tracker features, so the video model keeps its session and its fusion of
detections and tracks.

## Components

| Component | Description |
| --------- | ----------- |
| [concept.py](./concept.py) | `Sam3ConceptParts`: the four parts of concept segmentation, as PyTorch modules or run by any `ModelRuntime`. |
| [video.py](./video.py) | `Sam3VideoParts`: the concept and tracker parts of SAM 3 video, as PyTorch modules or run by any `ModelRuntime`, and their installation in the model. |
| [vision.py](./vision.py) | `Sam3VisionModule`: the vision encoder, with the CLS token of each image. |
| [cls_token.py](./cls_token.py) | `ClsTokenEncoder`: the token the geometry encoder gives an image without boxes. |
| [text.py](./text.py) | `Sam3TextModule`: the text encoder and its projection. |
| [geometry.py](./geometry.py) | `Sam3GeometryModule`: the geometry encoder of the boxes of one image. |
| [detector.py](./detector.py) | `Sam3DetectorModule`: DETR encoder and decoder, scoring and mask decoder on prompt rows. |
| [video_vision.py](./video_vision.py) | `Sam3VideoVisionModule`: the vision encoder of SAM 3 video, giving the detector and tracker features of a frame. |
| [detector_adapter.py](./detector_adapter.py) | `DetectorAdapter`: runs the vision and detector parts in place of the detector of the video model, ending each prompt with the CLS token of the frame. |
| [tracker_features_adapter.py](./tracker_features_adapter.py) | `TrackerFeaturesAdapter`: gives the tracker features of a frame from the video vision part. |
