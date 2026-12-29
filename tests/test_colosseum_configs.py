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


# combinations that the benchmark lists for a task although its config has no such
# factor, or lists without switching the factor on
WITHOUT_EFFECT = {
    ("get_ice_from_fridge", "camera_pose"),
    ("turn_oven_on", "distractor"),
    ("wipe_desk", "recv_obj_color"),
}


def test_every_combination_has_a_complete_config(capsys):
    tasks = module.get_colosseum_tasks()
    assert len(tasks) == 20
    count, without_effect = 0, set()
    for task in tasks:
        for perturbation in module.get_perturbations(task):
            enabled = [f for f in factors(task, perturbation) if f.get("enabled")]
            # the friction of wipe_desk is the only factor without a seed
            assert all(
                isinstance(f.get("seed"), int)
                or (task, f["variation"]) == ("wipe_desk", "object_friction")
                for f in enabled
            )
            warned = "change nothing in the scene" in capsys.readouterr().out
            if perturbation == module.NO_PERTURBATION:
                assert not enabled and not warned
            else:
                assert warned == (not enabled)
                if warned:
                    without_effect.add((task, perturbation))
            count += 1
    assert count == 235
    assert without_effect == WITHOUT_EFFECT


def test_seed_is_passed_on():
    seeds = {f["seed"] for f in factors("insert_onto_square_peg", "distractor", 7)}
    assert seeds == {7, 8}
