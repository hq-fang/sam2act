from pathlib import Path

import pytest
import torch

import sam2act.mvt.config as mvt_config
from sam2act.mvt.sam2_train.build_sam import build_sam2_custom_select

CONFIGS = Path(mvt_config.__file__).parent / "configs"


def test_sam2_backbone_builds_without_weights():
    cfg = mvt_config.get_cfg_defaults()
    cfg.merge_from_file(str(CONFIGS / "sam2act_plus.yaml"))
    sam2 = build_sam2_custom_select(
        cfg.sam2_config,
        ckpt_path=None,
        device="cpu",
        image_size=256,
        num_maskmem=cfg.num_maskmem,
        memory_in_dim=128,
    )
    assert type(sam2).__name__ == "SAM2Custom"
    assert sam2.num_maskmem == cfg.num_maskmem
    assert sam2.image_size == 256
    assert sam2.memory_attention.d_model == 128


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the model and its renderer need a GPU")
@pytest.mark.parametrize("name", ["sam2act.yaml", "sam2act_plus.yaml"])
def test_full_model_builds_without_weights(name):
    pytest.importorskip("point_renderer._C")
    from sam2act.mvt.mvt_sam2 import MVT_SAM2

    cfg = mvt_config.get_cfg_defaults()
    cfg.merge_from_file(str(CONFIGS / name))
    cfg.sam2_ckpt = None
    model = MVT_SAM2(renderer_device="cuda:0", rank=0, **cfg)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    sam2 = {n for n in trainable if n.startswith("sam2.")}
    if cfg.use_memory:
        # stage two: SAM2 without its image encoder, and the upsampling layer of the first MVT
        assert not any("image_encoder" in n for n in trainable)
        assert any("memory_attention" in n for n in sam2)
        assert any("memory_encoder" in n for n in sam2)
        assert trainable - sam2 == {n for n, _ in model.named_parameters() if n.startswith("mvt1.up0.")}
    else:
        # stage one: of SAM2, only the LoRA layers of the image encoder
        assert sam2
        assert all("image_encoder" in n and ("linear_a_" in n or "linear_b_" in n) for n in sam2)
        assert any(n.startswith("mvt1.") for n in trainable)
        assert any(n.startswith("mvt2.") for n in trainable)
