"""Construct the Ridge model using the shared sklearn adapter."""


def create_ridge_model(**parameters):
    from sklearn.linear_model import Ridge
    from ..models_sklearn_model import SklearnModel

    return SklearnModel(Ridge(**parameters))
