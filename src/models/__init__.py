"""Model registry for the PyMAL baselines and Phase 3 variants."""

from .base import BASE
from .improved import GatedMoAE, ImprovedMoAE
from .mal import MoAE, NATAL
from .mtl import MMoE, PLE, ShareBottom

PYMAL_MODELS = {model.__name__: model for model in (BASE, ShareBottom, MMoE, PLE, NATAL, MoAE)}
MODEL_REGISTRY = PYMAL_MODELS | {model.__name__: model for model in (ImprovedMoAE, GatedMoAE)}


def build_model(model_name, vocab_sizes, hidden_dim=16, main_view="last", aux_views=(), **kwargs):
    return MODEL_REGISTRY[model_name](vocab_sizes, hidden_dim, main_view, aux_views, **kwargs)
