import pytest
from omegaconf import OmegaConf

import sam2act  # noqa: F401  (adds the vendored libraries to the path)

pytest.importorskip("pyrep.backend._sim_cffi", reason="PyRep is not built")
pytest.importorskip("colosseum", reason="the colosseum package is not installed")
import sam2act.utils.colosseum_env as module  # noqa: E402


def factors(task, perturbation, seed=None):
    env_config = module.get_env_config(task, perturbation, seed)
    # resolves every interpolation, as the simulator does when a task is loaded
    root = OmegaConf.to_container(env_config, resolve=True)
    return root["scene"]["factors"]


def test_every_combination_has_a_complete_config():
    tasks = module.get_colosseum_tasks()
    assert len(tasks) == 20
    count = 0
    for task in tasks:
        for perturbation in module.get_perturbations(task):
            enabled = [f for f in factors(task, perturbation) if f.get("enabled")]
            assert bool(enabled) == (perturbation != module.NO_PERTURBATION), task
            assert all(isinstance(f["seed"], int) for f in enabled)
            count += 1
    assert count == 235


def test_seed_is_passed_on():
    seeds = {f["seed"] for f in factors("insert_onto_square_peg", "distractor", 7)}
    assert seeds == {7, 8}
