"""
SAM 2.1 checkpoints and their license, for the promptable segmenter and the object tracker.

The model cards and the original repository declare Apache-2.0. The weights were trained on SA-1B, SA-V, video object
segmentation datasets and internal data of Meta, whose terms ``license_kit.DatasetTerms`` does not have.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile, TransformersFile, TransformersWeightsFactory

_META: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="facebook",
    origin=WorkOrigin(
        authors="Nikhila Ravi et al., Meta AI",
        project_url="https://github.com/facebookresearch/sam2",
        paper_url="https://arxiv.org/abs/2408.00714",
    ),
    weights_license=License.APACHE_2_0,
)

_PROCESSOR_FILES: tuple[SnapshotFile, ...] = (
    SnapshotFile(
        path=TransformersFile.IMAGE_PROCESSOR,
        sha256="6ebf229ee259368ce4a8d4f2fe893a72b053023710853e257253939e601f583d",
        size_bytes=683,
    ),
    SnapshotFile(
        path=TransformersFile.PROCESSOR,
        sha256="f8a68e865cfad115c1c2763f3d93eca7b1c622da06da2a9273eb437fb2389b6d",
        size_bytes=95,
    ),
    SnapshotFile(
        path=TransformersFile.VIDEO_PROCESSOR,
        sha256="9fccfe5f464ec38c2f236d0e6a68e95511c80c22132fc2fa4b9f7b65f24fad95",
        size_bytes=705,
    ),
)

SAM2_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _META.weights(
            name="sam2.1-hiera-tiny",
            revision="de431c4043854a71d8101e17995dfe596bf101a5",
            files=(
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7",
                    size_bytes=155_908_064,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="860aff9751b139d83a4ad7df1e5535416fded533e0ead02625edbefcb9953cce",
                    size_bytes=5_695,
                ),
                *_PROCESSOR_FILES,
            ),
        ),
        _META.weights(
            name="sam2.1-hiera-small",
            revision="ee5bba1d82bb8749febdf90f45e84b687142ba03",
            files=(
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60",
                    size_bytes=184_305_280,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="97ff9f65b76d107acda4247885f0a5555d0048850ae3c5f97183df289aaecde9",
                    size_bytes=5_698,
                ),
                *_PROCESSOR_FILES,
            ),
        ),
        _META.weights(
            name="sam2.1-hiera-base-plus",
            revision="b7320756a13354e7530a63935656d35b2f91a290",
            files=(
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="2012733a0de5d03efd1bba550a2847c4551be9ef2e0d497c83074df66189f780",
                    size_bytes=323_476_296,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="8e24a93b6a40d4dad86eaec383ce7b4044f37ec6360136460f5ff2ce55f87390",
                    size_bytes=5_705,
                ),
                *_PROCESSOR_FILES,
            ),
        ),
        _META.weights(
            name="sam2.1-hiera-large",
            revision="665f8e2ad61cf5f53d65644ff27c8ee525124610",
            files=(
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230",
                    size_bytes=897_897_416,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="00446988cf4d617118d2d347eabe2c46aebed744628facdd540508be30b69ec3",
                    size_bytes=5_705,
                ),
                *_PROCESSOR_FILES,
            ),
        ),
    )
)
