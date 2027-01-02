"""
SAM 3 checkpoints, none of which the package declares.

SAM 3 and SAM 3.1 are published under the SAM License of Meta, which ``license_kit`` does not have. The model cards of SAM3-LiteText
declare Apache-2.0, but these checkpoints hold the image encoder of SAM 3. Settings may declare a license of their own;
otherwise the weights count as undeclared.
"""

from model_downloader import ModelCatalog

SAM3_WEIGHTS: ModelCatalog = ModelCatalog(())
