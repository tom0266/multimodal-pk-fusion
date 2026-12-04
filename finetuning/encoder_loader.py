"""Load a pre-trained encoder checkpoint and freeze its message-passing layers.

Two kinds of checkpoint are supported, distinguished by the ``arch`` field of the
``encoder_config.json`` that sits next to the weights:

``fusion``
    An attention/gated/concat fusion encoder produced by ``fusion/fusion_pretrain.py``.
``bondmp``
    A single-modality D-MPNN encoder produced by any script in ``pretraining/``.

If no config file is present the architecture is inferred from the state dict.
"""

import json
import sys
from pathlib import Path

import torch
from chemprop.nn import BondMessagePassing
from chemprop.nn.agg import MeanAggregation
from lightning import Callback

FUSION_DIR = Path(__file__).resolve().parent.parent / "fusion"


class FreezeMessagePassingCallback(Callback):
    """Keep the message-passing block frozen for the first ``freeze_epochs`` epochs."""

    def __init__(self, freeze_epochs: int):
        super().__init__()
        self.freeze_epochs = freeze_epochs

    def on_fit_start(self, trainer, pl_module):
        for param in pl_module.message_passing.parameters():
            param.requires_grad = False
        print(f"  [Freeze] Message passing frozen for first {self.freeze_epochs} epochs.")

    def on_train_epoch_start(self, trainer, pl_module):
        if self.freeze_epochs > 0 and trainer.current_epoch == self.freeze_epochs:
            for param in pl_module.message_passing.parameters():
                param.requires_grad = True
            print(f"  [Freeze] Message passing unfrozen after {self.freeze_epochs} epochs.")


def _detect_hidden_dim_from_state_dict(state_dict: dict) -> tuple[int, int]:
    hidden_dim = None
    PRETRAIN_DEPTH = 6
    for key, tensor in state_dict.items():
        if 'message_passing.W_i.weight' in key or key == 'W_i.weight':
            hidden_dim = tensor.shape[0]
            break
    if hidden_dim is None:
        for key, tensor in state_dict.items():
            if 'W_h.weight' in key:
                hidden_dim = tensor.shape[0]
                break
    if hidden_dim is None:
        raise ValueError("Could not infer hidden_dim from the state dict.")
    return hidden_dim, PRETRAIN_DEPTH


def load_pretrained_mpnn(checkpoint_path: str):
    """Return ``(message_passing, aggregation, output_dim)`` for a checkpoint."""
    checkpoint_path = str(checkpoint_path)
    ckpt_dir = Path(checkpoint_path).parent
    print(f"Loading weights from {checkpoint_path}...")

    config_path = ckpt_dir / "encoder_config.json"
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)
        arch = config.get("arch", "bondmp")
        d_h = config["d_h"]
        depth = config["depth"]
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(state_dict, dict) and 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
        if arch == "fusion":
            sys.path.insert(0, str(FUSION_DIR))
            from fusion_pretrain import load_fusion_encoder
            return load_fusion_encoder(config, state_dict)
        else:
            mp = BondMessagePassing(d_h=d_h, depth=depth)
            mp.load_state_dict(state_dict, strict=False)
            print(f"  Loaded BondMP encoder (d_h={d_h}, depth={depth})")
            return mp, MeanAggregation(), d_h

    state_dict_payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(state_dict_payload, dict):
        state_dict = state_dict_payload.get('state_dict', state_dict_payload)
        hidden_dim, depth = _detect_hidden_dim_from_state_dict(state_dict)
        mp = BondMessagePassing(d_h=hidden_dim, depth=depth)
        agg = MeanAggregation()
        mp_state = {k.replace('message_passing.', ''): v for k, v in state_dict.items()
                    if 'message_passing.' in k or k.startswith('W_') or k.startswith('b_')}
        mp.load_state_dict(mp_state, strict=False)
        return mp, agg, hidden_dim
    else:
        return state_dict_payload.message_passing, state_dict_payload.agg, state_dict_payload.message_passing.output_dim
