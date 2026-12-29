from pathlib import Path

import pytest

import sam2act.config as exp_config
import sam2act.mvt.config as mvt_config

PACKAGE = Path(exp_config.__file__).parent


def load(module, path):
    cfg = module.get_cfg_defaults()
    cfg.merge_from_file(str(PACKAGE / path))  # raises on a key that has no default
    return cfg


@pytest.mark.parametrize("name", ["sam2act.yaml", "sam2act_plus.yaml"])
def test_configs_only_use_known_keys(name):
    load(exp_config, f"configs/{name}")
    load(mvt_config, f"mvt/configs/{name}")


def test_only_the_plus_model_uses_memory():
    assert load(mvt_config, "mvt/configs/sam2act.yaml").use_memory is False
    assert load(mvt_config, "mvt/configs/sam2act_plus.yaml").use_memory is True


def test_plus_batch_holds_whole_memory_sequences():
    bs = load(exp_config, "configs/sam2act_plus.yaml").bs
    num_maskmem = load(mvt_config, "mvt/configs/sam2act_plus.yaml").num_maskmem
    assert bs % (num_maskmem + 1) == 0


def test_defaults_are_not_shared():
    exp_config.get_cfg_defaults().merge_from_list(["bs", 1234])
    assert exp_config.get_cfg_defaults().bs != 1234
