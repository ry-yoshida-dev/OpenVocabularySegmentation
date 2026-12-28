"""
SAM checkpoints and their license.

The model cards and the original repository declare Apache-2.0. The weights were trained on SA-1B, whose terms
``license_kit.DatasetTerms`` does not have.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile, TransformersFile, TransformersWeightsFactory

_META: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="facebook",
    origin=WorkOrigin(
        authors="Alexander Kirillov et al., Meta AI",
        project_url="https://github.com/facebookresearch/segment-anything",
        paper_url="https://arxiv.org/abs/2304.02643",
    ),
    weights_license=License.APACHE_2_0,
)

_IMAGE_PROCESSOR: SnapshotFile = SnapshotFile(
    path=TransformersFile.IMAGE_PROCESSOR,
    sha256="225545a743c654e3c495ec6f545a0eaba57c8ba3fbbd8483b3cb1c0fc58db517",
    size_bytes=466,
)

SAM_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _META.weights(
            name="sam-vit-base",
            revision="70c1a07f894ebb5b307fd9eaaee97b9dfc16068f",
            files=(
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="892c410e496344e527255ccdcb2cb7244a609acb5389c7c4fdba1288f861c579",
                    size_bytes=374_979_480,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="5ebd0d8643b486f3a716bf17c2a15531eb818b2b96ff0c6c5dcc88fa015161af",
                    size_bytes=6_566,
                ),
                _IMAGE_PROCESSOR,
            ),
        ),
        _META.weights(
            name="sam-vit-large",
            revision="6851e0441005b0fb96f2cc4dfac472f3d1b14af1",
            files=(
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="a57e1b13cd1545938dfcbc9fb26df7f60de6650237a9383382a874a623564b81",
                    size_bytes=1_249_428_136,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="6233c14c4d2f51e0214161c1e27828949c3a6710588a0908a5651be4872c5592",
                    size_bytes=6_570,
                ),
                _IMAGE_PROCESSOR,
            ),
        ),
        _META.weights(
            name="sam-vit-huge",
            revision="87aecf0df4ce6b30cd7de76e87673c49644bdf67",
            files=(
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="edfb0462392541fca9af44ff039bfb32dbd0c939997f3abb77a26e23af7afd7c",
                    size_bytes=2_564_432_288,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="5ee4455a3a2a8b3728a739e6c2e4a1bf6920c83b2177affeb623fa8ec7d4ad82",
                    size_bytes=6_569,
                ),
                _IMAGE_PROCESSOR,
            ),
        ),
    )
)
