from model_downloader import ModelDownloader

from ...loading import load_promptable_segmenter
from ...prompt import PromptElement
from .generator import AutomaticMaskGenerator
from .settings import MaskGeneratorSettings


class MaskGeneratorLoader:
    """
    Loads the promptable segmenter of its settings and wraps it in a mask generator.
    """

    @staticmethod
    def load(
        settings: MaskGeneratorSettings, model_downloader: ModelDownloader | None = None
    ) -> AutomaticMaskGenerator:
        """
        Load a mask generator.

        Parameters
        ----------
        settings : MaskGeneratorSettings
            Promptable segmenter and options.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        AutomaticMaskGenerator
            Ready mask generator.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license of the weights, for an export of those it was made from, does not permit the intended use.
        ValueError
            If the backend does not accept point prompts, before anything is downloaded, or its segmenter cannot be
            loaded (``load_promptable_segmenter``).
        """
        if PromptElement.POINT not in settings.segmenter.backend.supported_prompt_elements:
            raise ValueError(
                f"mask generation needs point prompts, which {settings.segmenter.backend} does not accept."
            )
        return AutomaticMaskGenerator(load_promptable_segmenter(settings.segmenter, model_downloader), settings.options)
