# sam2

## Overview

SAM 2 and SAM 2.1 through `transformers.Sam2Model` (`PromptableBackend.SAM2`). The image is stretched over the
1024x1024 input and the embedding is multi-scale. The published checkpoints are video checkpoints (`model_type`
`sam2_video`); their image part is loaded here, and the video predictor lives in
[memory_tracker/](../memory_tracker/README.md). EdgeTAM and the SAM 3 tracker reuse this segmenter and
its graphs with their own model ([edgetam/](../edgetam/README.md), [sam3/](../sam3/README.md)).

## Components

| Component | Description |
| --------- | ----------- |
| [segmenter.py](./segmenter.py) | `Sam2PromptableSegmenter`. |
| [image_encoder.py](./image_encoder.py) | `Sam2ImageEncoder`: graph of the two high-resolution feature maps and the main embedding; `Sam2FamilyModel`, the models it wraps. |
| [mask_decoder_graph.py](./mask_decoder_graph.py) | `Sam2MaskDecoderGraph`: prompt encoder and mask decoder graph of one mask head, with the stability fallback of the one-mask head. |
| [processor.py](./processor.py) | `Sam2FamilyProcessor`: what the segmenter uses of `Sam2Processor` and `Sam3TrackerProcessor`. |
