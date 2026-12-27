from model_loader.transformers import TransformersLoader


class CheckpointConfig:
    """
    Checks the ``model_type`` stored in a checkpoint's ``config.json`` before its weights are loaded.

    Weights of another architecture fail with a clear error instead of loading partially.
    """

    @staticmethod
    def require_model_type(loader: TransformersLoader, model_types: frozenset[str]) -> str:
        """
        Check that a checkpoint has one of the expected architectures.

        Parameters
        ----------
        loader : TransformersLoader
            Loader of the checkpoint.
        model_types : frozenset[str]
            Accepted ``model_type`` values.

        Raises
        ------
        ValueError
            If the checkpoint has another ``model_type`` or none.

        Returns
        -------
        str
            ``model_type`` of the checkpoint.
        """
        model_type: str = loader.load_model_type()
        if model_type not in model_types:
            raise ValueError(f"{loader.location} is a {model_type!r} checkpoint. expected one of {sorted(model_types)}")
        return model_type
