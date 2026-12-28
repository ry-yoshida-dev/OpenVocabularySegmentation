from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Self

import numpy as np
from array_type import BoolArray
from image_container import BinaryImage, HighBitDepth, ImageInput, PILImageContainer
from image_tools import ImageSize
from license_kit import LicenseExpression
from PIL import Image

from ..backends import PromptableBackend
from ..prompt import MaskLogits, MaskOutput, ObjectAppearance, ObjectPrompt, PromptElement
from ..results import EncodedImage, ObjectSegmentationResult
from ..settings import PromptableSegmenterSettings

if TYPE_CHECKING:
    from ..loading.checkpoint import Checkpoint


@dataclass(eq=False)
class PromptableSegmenter(ABC):
    """
    Common base of every promptable segmenter: segments the single object each ``ObjectPrompt`` marks.

    An image is encoded once (``encode``), then prompted any number of times; ``segment`` also accepts raw images
    and encodes them on the fly. Prompts are validated against the image and the backend before any computation, those
    of every image before the first one is encoded:
    unsupported prompt elements, coordinates off the image, binary masks of another size and mask logits of another
    checkpoint or image are rejected, as are appearances of another checkpoint.

    Backends supporting ``PromptElement.APPEARANCE`` segment an object shown once on a reference image in other
    images (PerSAM): ``learn_appearance`` turns the reference mask into an ``ObjectAppearance``, ``locate`` turns it
    into a prompt on another image, and the appearance guides the decoder wherever a prompt carries it.

    Attributes
    ----------
    settings : PromptableSegmenterSettings
        Backend, weights, batching, device and precision.
    weights_name : str
        Name of the weights, which encodings, mask logits and appearances record: an exported model has that of the
        checkpoint it was exported from, so its results and those of the checkpoint run with PyTorch mix.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.

    Raises
    ------
    ValueError
        If the settings are for another backend.
    """

    BACKEND: ClassVar[PromptableBackend]

    settings: PromptableSegmenterSettings
    weights_name: str
    license: LicenseExpression

    def __post_init__(self) -> None:
        if self.settings.backend is not self.BACKEND:
            raise ValueError(f"{type(self).__name__} needs {self.BACKEND} settings. got {self.settings.backend}")

    @classmethod
    @abstractmethod
    def from_checkpoint(cls, settings: PromptableSegmenterSettings, checkpoint: "Checkpoint") -> Self:
        """
        Load the model of a checkpoint and run it with PyTorch.

        Parameters
        ----------
        settings : PromptableSegmenterSettings
            Backend, batching, device and precision.
        checkpoint : Checkpoint
            Checkpoint of ``settings.weights``.

        Returns
        -------
        Self
            Loaded segmenter.

        Raises
        ------
        ValueError
            If the settings are for another backend or the checkpoint has an architecture of another one.
        """

    @property
    def supported_prompt_elements(self) -> frozenset[PromptElement]:
        """
        Prompt elements the segmenter accepts.

        Returns
        -------
        frozenset[PromptElement]
            Elements of ``BACKEND``.
        """
        return self.BACKEND.supported_prompt_elements

    def encode(self, image: ImageInput) -> EncodedImage:
        """
        Encode one image for repeated prompting.

        Parameters
        ----------
        image : ImageInput
            PIL image of any mode or ``image_container`` container of any channel order.

        Returns
        -------
        EncodedImage
            Image embedding of this segmenter.
        """
        return self.encode_images([image])[0]

    def encode_images(self, images: Sequence[ImageInput]) -> list[EncodedImage]:
        """
        Encode many images, ``settings.execution.batch_size`` per forward pass.

        Parameters
        ----------
        images : Sequence[ImageInput]
            Input images of arbitrary size.

        Returns
        -------
        list[EncodedImage]
            One encoding per image, in input order.
        """
        encodings: list[EncodedImage] = []
        for start in range(0, len(images), self.settings.execution.batch_size):
            mini_batch: Sequence[ImageInput] = images[start : start + self.settings.execution.batch_size]
            encodings.extend(
                self._encode_mini_batch(
                    [
                        PILImageContainer.from_input(image, high_bit_depth=HighBitDepth.STRETCH).value
                        for image in mini_batch
                    ]
                )
            )
        return encodings

    def learn_appearance(self, reference: ImageInput | EncodedImage, mask: BinaryImage) -> ObjectAppearance:
        """
        Learn the appearance of the object a mask covers on a reference image.

        Parameters
        ----------
        reference : ImageInput | EncodedImage
            Raw reference image, or an encoding of this segmenter to skip the image encoder.
        mask : BinaryImage
            Mask of the object on the reference image.

        Raises
        ------
        ValueError
            If the backend does not support appearances, the encoding is from another segmenter, or the mask does
            not cover the image or is empty.

        Returns
        -------
        ObjectAppearance
            Appearance valid for this segmenter on any image.
        """
        self._require_appearance_support()
        reference_input: EncodedImage | Image.Image
        image_size: ImageSize
        if isinstance(reference, EncodedImage):
            reference_input = reference
            image_size = reference.image_size
        else:
            reference_input = PILImageContainer.from_input(reference, high_bit_depth=HighBitDepth.STRETCH).value
            image_size = ImageSize.from_image(reference_input)
        mask_value: BoolArray = np.asarray(mask.value, dtype=np.bool_)
        if mask_value.shape != (image_size.height, image_size.width):
            raise ValueError(f"mask must have shape ({image_size.height}, {image_size.width}). got {mask_value.shape}")
        if not bool(mask_value.any()):
            raise ValueError("the reference mask is empty.")
        return self._learn_appearance(self._encodings_of([reference_input])[0], mask_value)

    def locate(self, image: ImageInput | EncodedImage, appearances: Sequence[ObjectAppearance]) -> list[ObjectPrompt]:
        """
        Build the prompt of every appearance on an image: PerSAM's location prior and target guidance.

        Each prompt has a positive point where the image is most similar to the appearance, a negative point where
        it is least similar, and the appearance itself, which guides the decoder. Refining the resulting masks with
        their logits (``ObjectSegmentation.refine``) is PerSAM's cascaded post-refinement. The object is assumed to
        be on the image; low ``score`` values of the segmentation hint that it is not.

        Parameters
        ----------
        image : ImageInput | EncodedImage
            Raw image, or an encoding of this segmenter; pass the encoding to ``segment`` as well to encode once.
        appearances : Sequence[ObjectAppearance]
            Appearances learned by this segmenter.

        Raises
        ------
        ValueError
            If the backend does not support appearances, the encoding is from another segmenter, or an appearance
            comes from another checkpoint.

        Returns
        -------
        list[ObjectPrompt]
            One prompt per appearance, in input order.
        """
        self._require_appearance_support()
        for appearance in appearances:
            self._validate_appearance(appearance)
        if not appearances:
            return []
        return self._locate(self._encodings_of([image])[0], appearances)

    def segment(
        self,
        image: ImageInput | EncodedImage,
        prompts: Sequence[ObjectPrompt],
        mask_output: MaskOutput = MaskOutput.AUTO,
    ) -> ObjectSegmentationResult:
        """
        Segment the object of every prompt in one image.

        Parameters
        ----------
        image : ImageInput | EncodedImage
            Raw image, or an encoding of this segmenter to skip the image encoder.
        prompts : Sequence[ObjectPrompt]
            One prompt per object.
        mask_output : MaskOutput, optional
            Which predicted masks to return per prompt.

        Raises
        ------
        ValueError
            If a prompt is invalid for the image or the backend, or the encoding is from another segmenter.

        Returns
        -------
        ObjectSegmentationResult
            Masks in prompt order.
        """
        return self.segment_images([image], [prompts], mask_output)[0]

    def segment_images(
        self,
        images: Sequence[ImageInput | EncodedImage],
        prompts_per_image: Sequence[Sequence[ObjectPrompt]],
        mask_output: MaskOutput = MaskOutput.AUTO,
    ) -> list[ObjectSegmentationResult]:
        """
        Segment the prompted objects of many images; raw images are encoded ``settings.execution.batch_size`` at a time.

        Parameters
        ----------
        images : Sequence[ImageInput | EncodedImage]
            Raw images or encodings of this segmenter.
        prompts_per_image : Sequence[Sequence[ObjectPrompt]]
            Prompts of each image, in image order.
        mask_output : MaskOutput, optional
            Which predicted masks to return per prompt.

        Raises
        ------
        ValueError
            If the numbers of images and prompt lists differ, a prompt is invalid for its image or the backend, an
            encoding is from another segmenter, or the backend cannot give ``mask_output``.

        Returns
        -------
        list[ObjectSegmentationResult]
            One result per image, in input order.
        """
        if len(images) != len(prompts_per_image):
            raise ValueError(f"expected prompts for {len(images)} images. got {len(prompts_per_image)}")
        self._validate_mask_output(mask_output)
        for image, prompts in zip(images, prompts_per_image, strict=True):
            self._validate_elements(prompts)
            if isinstance(image, EncodedImage):
                self._validate_encoding(image)
                self._validate_prompts(image.image_size, prompts)
            else:
                self._validate_prompts(ImageSize(width=image.width, height=image.height), prompts)
        results: list[ObjectSegmentationResult] = []
        for start in range(0, len(images), self.settings.execution.batch_size):
            mini_batch: Sequence[ImageInput | EncodedImage] = images[start : start + self.settings.execution.batch_size]
            encodings: list[EncodedImage] = self._encodings_of(mini_batch)
            for encoding, prompts in zip(
                encodings, prompts_per_image[start : start + self.settings.execution.batch_size], strict=True
            ):
                results.append(self._segment_encoded(encoding, prompts, mask_output))
        return results

    @abstractmethod
    def _encode_mini_batch(self, images: Sequence[Image.Image]) -> list[EncodedImage]:
        """
        Encode at most ``settings.execution.batch_size`` RGB images.

        Parameters
        ----------
        images : Sequence[Image.Image]
            RGB images.

        Returns
        -------
        list[EncodedImage]
            One encoding per image, in input order.
        """

    @abstractmethod
    def _segment_encoded(
        self, encoding: EncodedImage, prompts: Sequence[ObjectPrompt], mask_output: MaskOutput
    ) -> ObjectSegmentationResult:
        """
        Segment validated prompts on an encoded image.

        Parameters
        ----------
        encoding : EncodedImage
            Encoding of this segmenter.
        prompts : Sequence[ObjectPrompt]
            Prompts valid for the image and the backend.
        mask_output : MaskOutput
            Which predicted masks to return per prompt.

        Returns
        -------
        ObjectSegmentationResult
            Masks in prompt order.
        """

    def _learn_appearance(self, encoding: EncodedImage, mask: BoolArray) -> ObjectAppearance:
        """
        Learn the appearance under a validated mask; backends supporting appearances override it.

        Parameters
        ----------
        encoding : EncodedImage
            Encoding of the reference image by this segmenter.
        mask : BoolArray
            Non-empty mask of the reference image, shape (H, W).

        Raises
        ------
        NotImplementedError
            If the backend declares appearance support without implementing it.

        Returns
        -------
        ObjectAppearance
            Appearance of the masked object.
        """
        raise NotImplementedError(f"{type(self).__name__} does not learn appearances.")

    def _locate(self, encoding: EncodedImage, appearances: Sequence[ObjectAppearance]) -> list[ObjectPrompt]:
        """
        Build the prompts of validated appearances; backends supporting appearances override it.

        Parameters
        ----------
        encoding : EncodedImage
            Encoding of the image by this segmenter.
        appearances : Sequence[ObjectAppearance]
            At least one appearance of this segmenter.

        Raises
        ------
        NotImplementedError
            If the backend declares appearance support without implementing it.

        Returns
        -------
        list[ObjectPrompt]
            One prompt per appearance.
        """
        raise NotImplementedError(f"{type(self).__name__} does not locate appearances.")

    def _validate_mask_output(self, mask_output: MaskOutput) -> None:
        """
        Check that the backend can give a mask output; backends without candidate masks override it.

        Parameters
        ----------
        mask_output : MaskOutput
            Which predicted masks to return per prompt.
        """

    def _require_appearance_support(self) -> None:
        if PromptElement.APPEARANCE not in self.supported_prompt_elements:
            raise ValueError(f"{type(self).__name__} does not support appearance prompts.")

    def _validate_appearance(self, appearance: ObjectAppearance) -> None:
        if not appearance.is_compatible_with(self.BACKEND, self.weights_name):
            raise ValueError(
                f"appearances must come from this segmenter: got {appearance.backend} {appearance.weights_name}."
            )

    def _encodings_of(self, images: Sequence[ImageInput | EncodedImage]) -> list[EncodedImage]:
        for image in images:
            if isinstance(image, EncodedImage):
                self._validate_encoding(image)
        raw_images: list[Image.Image] = [
            PILImageContainer.from_input(image, high_bit_depth=HighBitDepth.STRETCH).value
            for image in images
            if not isinstance(image, EncodedImage)
        ]
        encoded_raw: Iterator[EncodedImage] = iter(self._encode_mini_batch(raw_images) if raw_images else [])
        return [image if isinstance(image, EncodedImage) else next(encoded_raw) for image in images]

    def _validate_encoding(self, encoding: EncodedImage) -> None:
        if encoding.backend is not self.BACKEND or encoding.weights_name != self.weights_name:
            raise ValueError(
                f"the image was encoded by {encoding.backend} {encoding.weights_name}; this segmenter runs "
                + f"{self.BACKEND} {self.weights_name}."
            )

    def _validate_elements(self, prompts: Sequence[ObjectPrompt]) -> None:
        for prompt in prompts:
            unsupported_elements: frozenset[PromptElement] = prompt.elements - self.supported_prompt_elements
            if unsupported_elements:
                raise ValueError(
                    f"{type(self).__name__} does not support {sorted(element.value for element in unsupported_elements)} "
                    + f"prompts. supported: {sorted(element.value for element in self.supported_prompt_elements)}"
                )
            if prompt.elements == frozenset({PromptElement.MASK}) and not self.BACKEND.is_mask_only_prompt_supported:
                raise ValueError(
                    f"{self.BACKEND} cannot segment from a mask alone; add points or a box to the mask prompt."
                )
            if prompt.appearance is not None:
                self._validate_appearance(prompt.appearance)

    def _validate_prompts(self, image_size: ImageSize, prompts: Sequence[ObjectPrompt]) -> None:
        for prompt in prompts:
            prompt.validate_for(image_size)
            if isinstance(prompt.mask, MaskLogits) and not prompt.mask.is_compatible_with(
                self.BACKEND, self.weights_name, image_size
            ):
                raise ValueError(
                    "mask logits must come from this segmenter and an image of the same size: got "
                    + f"{prompt.mask.backend} {prompt.mask.weights_name} for a "
                    + f"{prompt.mask.image_size.width}x{prompt.mask.image_size.height} image."
                )
