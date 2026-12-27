from open_vocabulary_detector.backends.checkpoint_config import CheckpointConfig as DetectorCheckpointConfig


class CheckpointConfig(DetectorCheckpointConfig):
    """
    Checks the ``model_type`` stored in a checkpoint's ``config.json`` before its weights are loaded.

    Weights of another architecture fail with a clear error instead of loading partially.
    """

    @classmethod
    def require_model_type(cls, weights_path: str, model_types: frozenset[str]) -> str:
        """
        Check that a checkpoint has one of the expected architectures.

        Parameters
        ----------
        weights_path : str
            Hugging Face Hub model id or local checkpoint directory.
        model_types : frozenset[str]
            Accepted ``model_type`` values.

        Raises
        ------
        ValueError
            If the checkpoint has another ``model_type``.

        Returns
        -------
        str
            ``model_type`` of the checkpoint.
        """
        model_type: str = cls.read_model_type(weights_path)
        if model_type not in model_types:
            raise ValueError(f"{weights_path} is a {model_type!r} checkpoint. expected one of {sorted(model_types)}")
        return model_type
