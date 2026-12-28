import pytest
import torch

from open_vocabulary_segmentation import Prompt
from open_vocabulary_segmentation.backends.sam.models.sam3 import PromptEncoding

PROMPT: Prompt = Prompt.from_texts({"car": ("car", "suv"), "dog": ("dog",)})


def build_encoding() -> PromptEncoding:
    features: torch.Tensor = torch.arange(3 * 4 * 2, dtype=torch.float32).reshape(3, 4, 2)
    attention_mask: torch.Tensor = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0], [1, 0, 0, 0]])
    return PromptEncoding(prompt=PROMPT, features=features, attention_mask=attention_mask)


def test_query_features_and_mask_are_read_as_one_row() -> None:
    encoding: PromptEncoding = build_encoding()
    pooler_output = encoding.text_embeddings(query_id=1).pooler_output
    assert pooler_output is not None
    assert torch.equal(pooler_output, encoding.features[1:2])
    assert encoding.query_attention_mask(query_id=2).tolist() == [[1, 0, 0, 0]]


def test_rows_must_match_the_queries() -> None:
    with pytest.raises(ValueError, match="features must have shape"):
        PromptEncoding(prompt=PROMPT, features=torch.zeros(2, 4, 2), attention_mask=torch.ones(2, 4))
    with pytest.raises(ValueError, match="attention_mask must have shape"):
        PromptEncoding(prompt=PROMPT, features=torch.zeros(3, 4, 2), attention_mask=torch.ones(3, 5))
