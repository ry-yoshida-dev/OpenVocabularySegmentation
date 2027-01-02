from transformers import Sam3LiteTextModel, Sam3Model
from transformers.models.sam3.modeling_sam3 import (
    Sam3GeometryEncoder,
    Sam3ImageSegmentationOutput,
    Sam3VisionEncoderOutput,
)
from transformers.models.sam3_lite_text.modeling_sam3_lite_text import (
    Sam3LiteTextGeometryEncoder,
    Sam3LiteTextImageSegmentationOutput,
    Sam3LiteTextVisionEncoderOutput,
)

type Sam3ConceptModel = Sam3Model | Sam3LiteTextModel
type Sam3GeometryEncoderModel = Sam3GeometryEncoder | Sam3LiteTextGeometryEncoder
type Sam3VisionOutput = Sam3VisionEncoderOutput | Sam3LiteTextVisionEncoderOutput
type Sam3SegmentationOutput = Sam3ImageSegmentationOutput | Sam3LiteTextImageSegmentationOutput
