"""
EdgeTAM checkpoint and its license, for the promptable segmenter and the object tracker.

The model card and the original repository declare Apache-2.0. The image encoder was pre-trained on ImageNet; the other
training datasets, SA-1B, SA-V, DAVIS, MOSE and YouTube-VOS, are not in ``license_kit.DatasetTerms``.

Pinned to the commit read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile, TransformersFile, TransformersWeightsFactory

_YONIGOZLAN: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="yonigozlan",
    origin=WorkOrigin(
        authors="Chong Zhou et al., Meta Reality Labs",
        project_url="https://github.com/facebookresearch/EdgeTAM",
        paper_url="https://arxiv.org/abs/2501.07256",
    ),
    weights_license=License.APACHE_2_0,
)

_PROCESSOR_FILES: tuple[SnapshotFile, ...] = (
    SnapshotFile(
        path=TransformersFile.IMAGE_PROCESSOR,
        sha256="247f7be8f3979e98bc8e89b94c3e6542f6f1506070c97fbcc983f53a64a9bf86",
        size_bytes=721,
    ),
    SnapshotFile(
        path=TransformersFile.PROCESSOR,
        sha256="f8a68e865cfad115c1c2763f3d93eca7b1c622da06da2a9273eb437fb2389b6d",
        size_bytes=95,
    ),
    SnapshotFile(
        path=TransformersFile.VIDEO_PROCESSOR,
        sha256="0b05a4bdcd7bb31e7bc12d5882e6a4f4ea7fcc8063d2240ab225e57561658233",
        size_bytes=711,
    ),
)

EDGETAM_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _YONIGOZLAN.weights(
            name="EdgeTAM-hf",
            revision="c266ce53b3fc00f0f495b583f6a116c4e57f53bb",
            files=(
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="8858f8e4757b0b96dab8763f296ecffd845efbbbf698f64163cfa20a63d5fff4",
                    size_bytes=55_912_824,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="0827d003132f67efc496928f4fe5dd4125fcac518950c4eabe1d1f85e245c82a",
                    size_bytes=38_595,
                ),
                *_PROCESSOR_FILES,
            ),
            training_datasets=(DatasetTerms.IMAGENET_1K,),
        ),
    )
)
