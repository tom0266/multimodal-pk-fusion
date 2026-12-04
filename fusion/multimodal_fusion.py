"""Module alias kept so that released checkpoints load.

Fine-tuned checkpoints (``seed_N/model.pt``) pickle the whole model object, and
a pickle records the module in which each class was defined at training time.
That module was named ``multimodal_fusion``; the file is called
``fusion_pretrain`` in this release. Without this alias ``torch.load`` raises
``ModuleNotFoundError: No module named 'multimodal_fusion'``.

Both names refer to the same objects, so new code should import from
``fusion_pretrain`` directly.
"""

from fusion_pretrain import (  # noqa: F401
    AttentionFusion,
    FusionEncoder,
    FusionV3Model,
    GatedFusion,
    IdentityAggregation,
    MultiModalDataset,
    WinsorizeStdevN,
    load_fusion_encoder,
    load_single_encoder,
    standard_scale,
)
