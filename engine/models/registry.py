"""
Model registry for Portfolio Predict.

Provides factory pattern for model instantiation and registration.
"""

from typing import Any, Dict, Optional, Type

from engine.models.base import BaseModel


class ModelRegistry:
    """Registry for prediction models."""

    _models: Dict[str, Type[BaseModel]] = {}

    @classmethod
    def register(cls, name: str, model_class: Type[BaseModel]) -> None:
        """Register a model class.

        Args:
            name: Model name
            model_class: Model class
        """
        cls._models[name] = model_class

    @classmethod
    def get(cls, name: str, **kwargs: Any) -> BaseModel:
        """Get a model instance by name.

        Args:
            name: Model name
            **kwargs: Model hyperparameters

        Returns:
            Model instance

        Raises:
            ValueError: If model not found
        """
        if name not in cls._models:
            raise ValueError(
                f"Unknown model: {name}. Available: {list(cls._models.keys())}"
            )

        return cls._models[name](**kwargs)

    @classmethod
    def list_models(cls) -> Dict[str, str]:
        """List registered models.

        Returns:
            Dictionary mapping name to model class name
        """
        return {name: model.__name__ for name, model in cls._models.items()}

    @classmethod
    def get_model_class(cls, name: str) -> Type[BaseModel]:
        """Get model class by name.

        Args:
            name: Model name

        Returns:
            Model class
        """
        if name not in cls._models:
            raise ValueError(f"Unknown model: {name}")
        return cls._models[name]


def _register_default_models() -> None:
    """Register default models."""
    from engine.models.ridge import RidgeModel
    from engine.models.elastic_net import ElasticNetModel
    from engine.models.rolling_corr import RollingCorrelationModel

    ModelRegistry.register("ridge", RidgeModel)
    ModelRegistry.register("elastic_net", ElasticNetModel)
    ModelRegistry.register("rolling_corr", RollingCorrelationModel)


# Register default models on import
_register_default_models()


def get_model(
    model_type: str,
    config: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> BaseModel:
    """Convenience function to get a model.

    Args:
        model_type: Model type name
        config: Optional model configuration dict
        **kwargs: Additional hyperparameters

    Returns:
        Model instance
    """
    # Merge config and kwargs
    params = {}
    if config:
        params.update(config)
    params.update(kwargs)

    return ModelRegistry.get(model_type, **params)
