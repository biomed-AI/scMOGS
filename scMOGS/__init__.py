"""scMOGS: integration of single-cell multi-omics and GWAS."""

__all__ = ['HGNN', 'MultimodalFeatureEncoder', 'IntegratedOmicTrainer', 'OmicTrainerPred']


def __getattr__(name):
    if name in __all__:
        from . import model
        return getattr(model, name)
    raise AttributeError(name)
