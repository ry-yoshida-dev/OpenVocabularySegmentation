from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array, UInt8Array
from color.container import Hex
from image_container import ArrayImageContainer, ChannelOrder, ImageContainerType
from image_drawing import BoxStyle, Canvas, LineStyle, MaskStyle, PillowDrawer, PointStyle
from image_drawing import ChannelOrder as DrawingChannelOrder
from image_tools import ImageSize

from ..object_prompt import ObjectPrompt
from ..results import (
    MaskContourTracer,
    MaskGenerationResult,
    ObjectSegmentationResult,
    SegmentationResult,
    SourceImageValidator,
)
from ..video import ConceptFrame, TrackedFrame


@dataclass(frozen=True)
class MaskOverlayRenderer:
    """
    Draws masks over their source image: instances by class, prompted objects, tracked objects and tracks, generated
    regions.

    Every mask is tinted with a palette color, blended over the masks drawn before it, and optionally outlined.
    Prompted objects can show their prompts: positive points, negative points and boxes. The renderer chooses the
    masks, colors and order; ``image_drawing`` draws them.

    Attributes
    ----------
    opacity : float
        Weight of the mask color in tinted pixels, in ``[0, 1]``.
    contour_thickness : int
        Outline width in pixels; ``0`` draws no outline.
    palette : tuple[tuple[int, int, int], ...]
        RGB colors; color id ``k`` uses ``palette[k % len(palette)]``.
    positive_point_color : tuple[int, int, int]
        RGB color of positive prompt points.
    negative_point_color : tuple[int, int, int]
        RGB color of negative prompt points.
    point_radius : int
        Radius of prompt point markers in pixels.

    Raises
    ------
    ValueError
        If ``opacity`` is outside ``[0, 1]``, ``contour_thickness`` is negative, ``point_radius`` is not positive, or
        a color has a channel outside ``[0, 255]``.
    """

    opacity: float = 0.5
    contour_thickness: int = 2
    palette: tuple[tuple[int, int, int], ...] = (
        (230, 25, 75),
        (60, 180, 75),
        (0, 130, 200),
        (245, 130, 48),
        (145, 30, 180),
        (70, 240, 240),
        (240, 50, 230),
        (210, 245, 60),
        (250, 190, 212),
        (0, 128, 128),
    )
    positive_point_color: tuple[int, int, int] = (0, 220, 0)
    negative_point_color: tuple[int, int, int] = (230, 0, 0)
    point_radius: int = 5

    def __post_init__(self) -> None:
        if not 0.0 <= self.opacity <= 1.0:
            raise ValueError(f"opacity must be in [0, 1]. got {self.opacity}")
        if self.contour_thickness < 0:
            raise ValueError(f"contour_thickness must not be negative. got {self.contour_thickness}")
        if self.point_radius <= 0:
            raise ValueError(f"point_radius must be positive. got {self.point_radius}")
        if not self.palette:
            raise ValueError("palette must have at least one color.")
        colors: list[tuple[int, int, int]] = [*self.palette, self.positive_point_color, self.negative_point_color]
        if any(not 0 <= channel <= 255 for color in colors for channel in color):
            raise ValueError(f"color channels must be in [0, 255]. got {colors}")

    def color_of(self, color_id: int) -> tuple[int, int, int]:
        """
        Palette color of a class, prompt, object or track.

        Parameters
        ----------
        color_id : int
            Non-negative identifier.

        Returns
        -------
        tuple[int, int, int]
            RGB color.
        """
        return self.palette[color_id % len(self.palette)]

    def render(self, image: ImageContainerType, result: SegmentationResult) -> ArrayImageContainer:
        """
        Draw every instance in its class color, the most confident instance on top.

        Parameters
        ----------
        image : ImageContainerType
            Source image of the result, any container type and channel order.
        result : SegmentationResult
            Instances to draw.

        Raises
        ------
        ValueError
            If the image size differs from the mask size.

        Returns
        -------
        ArrayImageContainer
            RGB image with tinted and outlined instances.
        """
        drawing_order: Int64Array = np.argsort(result.confidences, kind="stable").astype(np.int64)
        return self.render_masks(image, result.image_size, result.masks, result.class_ids, drawing_order)

    def render_objects(
        self, image: ImageContainerType, result: ObjectSegmentationResult, is_prompt_drawn: bool = True
    ) -> ArrayImageContainer:
        """
        Draw the mask of every object prompt in the color of its prompt, optionally with the prompts.

        Parameters
        ----------
        image : ImageContainerType
            Source image of the result, any container type and channel order.
        result : ObjectSegmentationResult
            Masks to draw.
        is_prompt_drawn : bool, optional
            Whether to draw the boxes in the prompt color and the points in the point colors.

        Raises
        ------
        ValueError
            If the image size differs from the mask size.

        Returns
        -------
        ArrayImageContainer
            RGB image with tinted masks and prompts.
        """
        drawing_order: Int64Array = np.argsort(result.scores, kind="stable").astype(np.int64)
        canvas: Canvas[UInt8Array] = self._open_canvas(image, result.image_size)
        self._draw_masks(canvas, result.masks, result.prompt_indices, drawing_order)
        if is_prompt_drawn:
            prompt_colors: UInt8Array = self._colors_of(np.arange(len(result.prompts), dtype=np.int64))
            for prompt, color in zip(result.prompts, prompt_colors, strict=True):
                self._draw_prompt(canvas, prompt, color)
        return ArrayImageContainer(value=canvas.render(), channel_order=ChannelOrder.RGB)

    def render_tracked(self, image: ImageContainerType, frame: TrackedFrame) -> ArrayImageContainer:
        """
        Draw every tracked object of a video frame in the color of its object id.

        Parameters
        ----------
        image : ImageContainerType
            The video frame, any container type and channel order.
        frame : TrackedFrame
            Objects to draw.

        Raises
        ------
        ValueError
            If the image size differs from the mask size.

        Returns
        -------
        ArrayImageContainer
            RGB image with tinted objects.
        """
        drawing_order: Int64Array = np.arange(len(frame), dtype=np.int64)
        return self.render_masks(image, frame.image_size, frame.masks, frame.object_ids, drawing_order)

    def render_concepts(self, image: ImageContainerType, frame: ConceptFrame) -> ArrayImageContainer:
        """
        Draw every tracked instance of a video frame in the color of its track, so identities stay recognizable.

        Parameters
        ----------
        image : ImageContainerType
            The video frame, any container type and channel order.
        frame : ConceptFrame
            Instances to draw.

        Raises
        ------
        ValueError
            If the image size differs from the mask size.

        Returns
        -------
        ArrayImageContainer
            RGB image with tinted instances.
        """
        instances: SegmentationResult = frame.instances
        drawing_order: Int64Array = np.argsort(instances.confidences, kind="stable").astype(np.int64)
        return self.render_masks(image, instances.image_size, instances.masks, frame.track_ids, drawing_order)

    def render_generated(self, image: ImageContainerType, result: MaskGenerationResult) -> ArrayImageContainer:
        """
        Draw every generated region, large regions first so small ones stay visible.

        Parameters
        ----------
        image : ImageContainerType
            Source image of the result, any container type and channel order.
        result : MaskGenerationResult
            Regions to draw.

        Raises
        ------
        ValueError
            If the image size differs from the mask size.

        Returns
        -------
        ArrayImageContainer
            RGB image with tinted regions.
        """
        drawing_order: Int64Array = np.argsort(-result.areas, kind="stable").astype(np.int64)
        return self.render_masks(
            image, result.image_size, result.masks, np.arange(len(result), dtype=np.int64), drawing_order
        )

    def render_masks(
        self,
        image: ImageContainerType,
        image_size: ImageSize,
        masks: BoolArray,
        color_ids: Int64Array,
        drawing_order: Int64Array,
    ) -> ArrayImageContainer:
        """
        Draw arbitrary masks in palette colors.

        Parameters
        ----------
        image : ImageContainerType
            Source image of the masks, any container type and channel order.
        image_size : ImageSize
            Size of the masks.
        masks : BoolArray
            Masks, shape (N, H, W).
        color_ids : Int64Array
            Palette color id of each mask, shape (N,).
        drawing_order : Int64Array
            Indices of the masks in drawing order; later masks cover earlier ones.

        Raises
        ------
        ValueError
            If the image size differs from ``image_size`` or the color ids do not match the masks.

        Returns
        -------
        ArrayImageContainer
            RGB image with tinted and outlined masks.
        """
        if color_ids.shape != (masks.shape[0],):
            raise ValueError(f"color_ids must have shape ({masks.shape[0]},). got {color_ids.shape}")
        canvas: Canvas[UInt8Array] = self._open_canvas(image, image_size)
        self._draw_masks(canvas, masks, color_ids, drawing_order)
        return ArrayImageContainer(value=canvas.render(), channel_order=ChannelOrder.RGB)

    @staticmethod
    def _open_canvas(image: ImageContainerType, image_size: ImageSize) -> Canvas[UInt8Array]:
        # Without supersampling, outlines and markers have hard edges in exactly the palette and point colors.
        drawer: PillowDrawer = PillowDrawer(supersampling=1)
        pixels: UInt8Array = SourceImageValidator.rgb_array(image, image_size)
        return Canvas.open(pixels, channel_order=DrawingChannelOrder.RGB, drawer=drawer)

    def _colors_of(self, color_ids: Int64Array) -> UInt8Array:
        return np.array(self.palette, dtype=np.uint8)[color_ids % len(self.palette)]

    def _draw_masks(
        self, canvas: Canvas[UInt8Array], masks: BoolArray, color_ids: Int64Array, drawing_order: Int64Array
    ) -> None:
        colors: UInt8Array = self._colors_of(color_ids[drawing_order])
        canvas.draw_masks(masks[drawing_order], MaskStyle(opacity=self.opacity, is_overlap_blended=True), colors=colors)
        if self.contour_thickness == 0:
            return
        # Only outer boundaries are outlined, so pinholes of predicted masks do not clutter the image.
        polygons: list[list[Float64Array]] = [MaskContourTracer.polygons(masks[index]) for index in drawing_order]
        polygon_counts: Int64Array = np.array([len(mask_polygons) for mask_polygons in polygons], dtype=np.int64)
        canvas.draw_polylines(
            [polygon for mask_polygons in polygons for polygon in mask_polygons],
            LineStyle(thickness=self.contour_thickness),
            is_closed=True,
            colors=np.repeat(colors, polygon_counts, axis=0),
        )

    def _draw_prompt(self, canvas: Canvas[UInt8Array], prompt: ObjectPrompt, color: UInt8Array) -> None:
        if prompt.xyxy is not None:
            canvas.draw_boxes(
                prompt.xyxy[np.newaxis], BoxStyle(thickness=max(1, self.contour_thickness)), colors=color[np.newaxis]
            )
        point_colors: UInt8Array = np.where(
            prompt.is_point_positive[:, np.newaxis], self.positive_point_color, self.negative_point_color
        ).astype(np.uint8)
        canvas.draw_points(
            prompt.point_xy,
            PointStyle(radius=float(self.point_radius), border_color=Hex(value="#ffffff"), border_thickness=1),
            colors=point_colors,
        )
