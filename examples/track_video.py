"""
Track objects prompted on one frame through a video file and write a video of the tracked masks.

Usage
-----
python examples/track_video.py VIDEO OUTPUT.mp4 --backend sam2 --weights sam2.1-hiera-tiny \
    --frame 0 --object "1:point=420,310" --object "2:box=50,60,300,400"

Each ``--object`` is ``id:elements`` with any number of ``point=x,y`` and ``negative=x,y`` and at most one
``box=x_min,y_min,x_max,y_max``, drawn on ``--frame``. By default the whole video is loaded and the objects are
propagated forward and backward from that frame; ``--stream`` reads the video frame by frame instead, prompting on
``--frame`` when it arrives, with bounded memory.
"""

import argparse
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from image_container import ArrayImageContainer, ChannelOrder, ImageContainer, ImageContainerType
from model_downloader import WeightsSettings

from open_vocabulary_segmentation import (
    Device,
    MaskOverlayRenderer,
    ObjectPrompt,
    ObjectTracker,
    ObjectTrackerBackend,
    ObjectTrackerLoader,
    ObjectTrackerSettings,
    ObjectTrackingSession,
    Precision,
    PropagationDirection,
    RuntimeSettings,
    TrackedFrame,
)

OBJECT_SEPARATOR: str = ":"
ELEMENT_SEPARATOR: str = "="
COORDINATE_SEPARATOR: str = ","
VIDEO_CODEC: str = "mp4v"


@dataclass(frozen=True)
class PromptedObject:
    """
    Object prompt of one ``--object`` argument.

    Attributes
    ----------
    object_id : int
        Identifier of the object.
    prompt : ObjectPrompt
        Points and box of the object.
    """

    object_id: int
    prompt: ObjectPrompt


def read_frames(path: Path) -> Iterator[ImageContainerType]:
    """
    Read the frames of a video file one by one.

    Parameters
    ----------
    path : Path
        Video file readable by OpenCV.

    Raises
    ------
    FileNotFoundError
        If the video cannot be opened.

    Yields
    ------
    ImageContainerType
        BGR frames in order.
    """
    capture: cv2.VideoCapture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    try:
        while True:
            is_read, frame = capture.read()
            if not is_read:
                return
            yield ImageContainer.register(np.ascontiguousarray(frame, dtype=np.uint8), ChannelOrder.BGR)
    finally:
        capture.release()


def frame_rate_of(path: Path) -> float:
    """
    Frame rate of a video file.

    Parameters
    ----------
    path : Path
        Video file readable by OpenCV.

    Returns
    -------
    float
        Frames per second; 30 when the file does not tell.
    """
    capture: cv2.VideoCapture = cv2.VideoCapture(str(path))
    frame_rate: float = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    return frame_rate if frame_rate > 0 else 30.0


def check_output(video: Path, output: Path) -> None:
    """
    Refuse an output that would destroy the video it is made from.

    Parameters
    ----------
    video : Path
        Video to track.
    output : Path
        Video to write.

    Raises
    ------
    ValueError
        If both are the same file.
    """
    if output.exists() and video.exists() and output.samefile(video):
        raise ValueError(f"the output must not be the video itself. got {output}")


def parse_object(description: str) -> PromptedObject:
    """
    Read one ``id:point=x,y negative=x,y box=x_min,y_min,x_max,y_max`` argument.

    Parameters
    ----------
    description : str
        Object id, a colon, then space-separated prompt elements.

    Raises
    ------
    ValueError
        If an element is unknown or malformed, or there is more than one box.

    Returns
    -------
    PromptedObject
        Object id and its prompt.
    """
    object_id, _, elements = description.partition(OBJECT_SEPARATOR)
    positive_points: list[tuple[float, float]] = []
    negative_points: list[tuple[float, float]] = []
    box_xyxy: tuple[float, float, float, float] | None = None
    for element in elements.split():
        key, _, value = element.partition(ELEMENT_SEPARATOR)
        numbers: list[float] = [float(number) for number in value.split(COORDINATE_SEPARATOR)]
        match key, len(numbers):
            case "point", 2:
                positive_points.append((numbers[0], numbers[1]))
            case "negative", 2:
                negative_points.append((numbers[0], numbers[1]))
            case "box", 4 if box_xyxy is None:
                box_xyxy = (numbers[0], numbers[1], numbers[2], numbers[3])
            case _:
                raise ValueError(f"malformed or repeated prompt element {element!r}")
    return PromptedObject(
        object_id=int(object_id),
        prompt=ObjectPrompt.from_coordinates(
            positive_points=positive_points, negative_points=negative_points, box_xyxy=box_xyxy
        ),
    )


def parse_objects(descriptions: Sequence[str]) -> dict[int, ObjectPrompt]:
    """
    Read every ``--object`` argument.

    Parameters
    ----------
    descriptions : Sequence[str]
        Arguments as ``parse_object`` reads them.

    Raises
    ------
    ValueError
        If an argument is malformed or two describe the same object.

    Returns
    -------
    dict[int, ObjectPrompt]
        Prompt of every object, by object id.
    """
    prompts: dict[int, ObjectPrompt] = {}
    for prompted in map(parse_object, descriptions):
        if prompted.object_id in prompts:
            raise ValueError(f"object {prompted.object_id} is given twice; put its elements into one --object.")
        prompts[prompted.object_id] = prompted.prompt
    return prompts


def write_video(path: Path, frames: Iterable[ArrayImageContainer], frame_rate: float) -> None:
    """
    Write RGB renderings as a video file, each as soon as it is rendered.

    Parameters
    ----------
    path : Path
        Output video file.
    frames : Iterable[ArrayImageContainer]
        Rendered frames in order, all of one size; no file is written without any.
    frame_rate : float
        Frames per second.

    Raises
    ------
    OSError
        If the file cannot be written.
    """
    writer: cv2.VideoWriter | None = None
    try:
        for frame in frames:
            if writer is None:
                height, width = frame.value.shape[:2]
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*VIDEO_CODEC), frame_rate, (width, height))
                if not writer.isOpened():
                    raise OSError(f"cannot write video {path}")
            writer.write(frame.to_array(ChannelOrder.BGR))
    finally:
        if writer is not None:
            writer.release()


def render_stream(
    session: ObjectTrackingSession,
    frames: Iterable[ImageContainerType],
    prompted_frame_index: int,
    prompts: Mapping[int, ObjectPrompt],
) -> Iterator[ArrayImageContainer]:
    """
    Track frames as they arrive and render each one, keeping none.

    Parameters
    ----------
    session : ObjectTrackingSession
        Stream without frames yet.
    frames : Iterable[ImageContainerType]
        Video frames in order.
    prompted_frame_index : int
        Frame the objects are prompted on.
    prompts : Mapping[int, ObjectPrompt]
        Prompt of every object, by object id.

    Raises
    ------
    ValueError
        If the video ends before the prompted frame.

    Yields
    ------
    ArrayImageContainer
        Rendering of each frame.
    """
    renderer: MaskOverlayRenderer = MaskOverlayRenderer()
    frame_count: int = 0
    for frame_index, frame in enumerate(frames):
        frame_count += 1
        tracked: TrackedFrame = session.track_next(frame, prompts if frame_index == prompted_frame_index else None)
        print(f"frame {frame_index}: objects {tracked.visible_objects().object_ids.tolist()}")
        yield renderer.render_tracked(frame, tracked)
    if frame_count <= prompted_frame_index:
        raise ValueError(f"frame {prompted_frame_index} was never prompted: the video has {frame_count} frames.")


def main() -> None:
    """
    Parse arguments, track the prompted objects and write the overlay video.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", type=ObjectTrackerBackend, choices=list(ObjectTrackerBackend), required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--object", dest="objects", action="append", required=True)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--device", type=Device, choices=list(Device), default=Device.AUTO)
    parser.add_argument("--precision", type=Precision, choices=list(Precision), default=Precision.FLOAT32)
    arguments: argparse.Namespace = parser.parse_args()

    check_output(arguments.video, arguments.output)
    if arguments.frame < 0:
        raise ValueError(f"--frame must not be negative. got {arguments.frame}")
    prompts: dict[int, ObjectPrompt] = parse_objects(arguments.objects)

    tracker: ObjectTracker = ObjectTrackerLoader.load(
        ObjectTrackerSettings(
            backend=arguments.backend,
            weights=WeightsSettings(name=arguments.weights),
            execution=RuntimeSettings(device=arguments.device, precision=arguments.precision),
        )
    )
    frame_rate: float = frame_rate_of(arguments.video)

    if arguments.stream:
        write_video(
            arguments.output,
            render_stream(tracker.start_stream(), read_frames(arguments.video), arguments.frame, prompts),
            frame_rate,
        )
    else:
        renderer: MaskOverlayRenderer = MaskOverlayRenderer()
        rendered: dict[int, ArrayImageContainer] = {}
        frames: list[ImageContainerType] = list(read_frames(arguments.video))
        session: ObjectTrackingSession = tracker.start_session(frames)
        session.prompt_objects(arguments.frame, prompts)
        for tracked in session.propagate(PropagationDirection.BIDIRECTIONAL, start_frame_index=arguments.frame):
            rendered[tracked.frame_index] = renderer.render_tracked(frames[tracked.frame_index], tracked)
            print(f"frame {tracked.frame_index}: objects {tracked.visible_objects().object_ids.tolist()}")
        write_video(arguments.output, [rendered[index] for index in sorted(rendered)], frame_rate)


if __name__ == "__main__":
    main()
