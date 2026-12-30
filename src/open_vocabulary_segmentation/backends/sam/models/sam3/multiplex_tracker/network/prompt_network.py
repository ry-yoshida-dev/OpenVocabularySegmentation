from typing import ClassVar, cast

import torch
from transformers import Sam3TrackerModel, Sam3VisionModel

from .frame_features import FrameFeatures
from .object_masks import ObjectMasks
from .object_pointers import ObjectPointers


class PromptNetwork(torch.nn.Module):
    """
    Segments prompted objects on a frame, one at a time and without looking at the memory.

    Attributes
    ----------
    promptable : Sam3TrackerModel
        Promptable segmentation model, whose backbone encodes the frames.
    mask_downsampling : torch.nn.Conv2d
        Reduces a mask prompt to the resolution of the mask logits.
    pointers : ObjectPointers
        Projections to object pointers.
    """

    MASK_REDUCTION: ClassVar[int] = 4
    MASK_PRESENCE_LOGIT: ClassVar[float] = 10.0
    """Presence of an object prompted by a mask, which is certain; its negative stands for an empty mask."""

    def __init__(self, promptable: Sam3TrackerModel, pointers: ObjectPointers) -> None:
        """
        Parameters
        ----------
        promptable : Sam3TrackerModel
            Promptable segmentation model.
        pointers : ObjectPointers
            Projections to object pointers, shared with the tracked objects.
        """
        super().__init__()
        self.promptable: Sam3TrackerModel = promptable
        self.mask_downsampling: torch.nn.Conv2d = torch.nn.Conv2d(
            1, 1, kernel_size=self.MASK_REDUCTION, stride=self.MASK_REDUCTION
        )
        self.pointers: ObjectPointers = pointers

    @property
    def mask_input_size(self) -> int:
        """
        Side of the mask ``segment_mask`` reads.

        Returns
        -------
        int
            Side in pixels.
        """
        return self.MASK_REDUCTION * self.mask_logit_size

    @property
    def mask_logit_size(self) -> int:
        """
        Side of the predicted masks.

        Returns
        -------
        int
            Side in pixels.
        """
        return cast(tuple[int, int], self.promptable.prompt_encoder.mask_input_size)[0]

    @property
    def input_size(self) -> int:
        """
        Side of the frames ``encode_image`` reads, on which the points lie.

        Returns
        -------
        int
            Side in pixels.
        """
        return cast(int, self.promptable.prompt_encoder.input_image_size)

    def encode_image(self, pixels: torch.Tensor) -> torch.Tensor:
        """
        Run the backbone on a frame.

        Parameters
        ----------
        pixels : torch.Tensor
            Preprocessed frame, shape (1, 3, S, S).

        Returns
        -------
        torch.Tensor
            Backbone output, shape (1, D, H, W), which every feature pyramid starts from.
        """
        tokens: torch.Tensor = cast(torch.Tensor, self._vision_encoder.backbone(pixels).last_hidden_state)
        height, width = cast(tuple[int, int], self.promptable.prompt_encoder.image_embedding_size)
        return tokens.transpose(1, 2).view(1, -1, height, width)

    def features_of(self, backbone_features: torch.Tensor) -> FrameFeatures:
        """
        Compute the feature pyramid of prompted segmentation.

        Parameters
        ----------
        backbone_features : torch.Tensor
            Output of ``encode_image``, shape (1, D, H, W).

        Returns
        -------
        FrameFeatures
            Features of the frame, as the mask decoder of ``promptable`` reads them.
        """
        pyramid: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] = self._vision_encoder.neck(
            backbone_features
        )
        levels, positions = pyramid
        return FrameFeatures(
            fine=self.promptable.mask_decoder.conv_s0(levels[0]),
            middle=self.promptable.mask_decoder.conv_s1(levels[1]),
            embedding=levels[2] + self.promptable.no_memory_embedding[0, 0, :, None, None],
            position=positions[2],
        )

    def segment_points(
        self, features: FrameFeatures, points: torch.Tensor, labels: torch.Tensor, is_multimask: bool
    ) -> ObjectMasks:
        """
        Segment one object prompted by points and the corners of a box.

        Parameters
        ----------
        features : FrameFeatures
            Features of the frame.
        points : torch.Tensor
            Points in the model input, shape (T, 2).
        labels : torch.Tensor
            ``PointLabel`` of each point, shape (T,).
        is_multimask : bool
            Whether to take the best of three candidate masks.

        Returns
        -------
        ObjectMasks
            Prediction of the object.
        """
        sparse, dense = self.promptable.prompt_encoder(points[None, None], labels[None, None], None, None)
        return self._decode(features, sparse, dense, is_multimask)

    def segment_mask(self, features: FrameFeatures, mask: torch.Tensor) -> ObjectMasks:
        """
        Compute the object pointer of an object given by its mask.

        Parameters
        ----------
        features : FrameFeatures
            Features of the frame.
        mask : torch.Tensor
            Share of each pixel the object covers, shape (``mask_input_size``, ``mask_input_size``).

        Returns
        -------
        ObjectMasks
            Prediction of the object. Its mask is what the model makes of the prompt, not the prompt.
        """
        points: torch.Tensor = mask.new_zeros(1, 1, 1, 2)
        labels: torch.Tensor = torch.full((1, 1, 1), -1, device=mask.device)
        sparse, dense = self.promptable.prompt_encoder(points, labels, None, self.mask_downsampling(mask[None, None]))
        prediction: ObjectMasks = self._decode(features, sparse, dense, is_multimask=False)
        is_covering: torch.Tensor = (mask > 0).any()[None]
        return ObjectMasks(
            mask_logits=prediction.mask_logits,
            presence_logits=torch.where(is_covering, self.MASK_PRESENCE_LOGIT, -self.MASK_PRESENCE_LOGIT),
            pointers=self.pointers.mark_absent(prediction.pointers, is_covering),
        )

    @property
    def _vision_encoder(self) -> Sam3VisionModel:
        return cast(Sam3VisionModel, self.promptable.vision_encoder)

    def _decode(
        self, features: FrameFeatures, sparse: torch.Tensor, dense: torch.Tensor, is_multimask: bool
    ) -> ObjectMasks:
        masks, ious, tokens, presence_logits = self.promptable.mask_decoder(
            image_embeddings=features.embedding,
            image_positional_embeddings=self.promptable.get_image_wide_positional_embeddings(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=is_multimask,
            high_resolution_features=[features.fine, features.middle],
        )
        best: int = int(ious[0, 0].argmax())
        presence: torch.Tensor = presence_logits[0, :, 0]
        return ObjectMasks(masks[0, :, best], presence, self.pointers.of_prompted(tokens[0, :, best], presence > 0))
