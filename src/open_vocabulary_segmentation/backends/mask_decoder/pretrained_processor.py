from typing import Protocol


class PretrainedProcessor(Protocol):
    """
    What every SAM-family segmenter needs of its processor beyond its own steps: saving it next to exported graphs.
    """

    def save_pretrained(self, save_directory: str) -> object:
        """
        Save the processor files.

        Parameters
        ----------
        save_directory : str
            Directory to write.

        Returns
        -------
        object
            Written files, unused.
        """
        ...
