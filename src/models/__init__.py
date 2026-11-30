"""Model registry for the six Phase 2 PyMAL baselines."""

from .base import BASE
from .mal import MoAE, NATAL
from .mtl import MMoE, PLE, ShareBottom

MODEL_REGISTRY = {model.__name__: model for model in (BASE, ShareBottom, MMoE, PLE, NATAL, MoAE)}


def build_model(model_name, vocab_sizes, hidden_dim=16, main_view="last", aux_views=(), **kwargs):
    return MODEL_REGISTRY[model_name](vocab_sizes, hidden_dim, main_view, aux_views, **kwargs)
