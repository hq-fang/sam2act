from types import SimpleNamespace

import pytest

import sam2act  # noqa: F401  (adds the vendored libraries to the path)

pytest.importorskip("pyrep.backend._sim_cffi", reason="PyRep is not built")
pytest.importorskip("colosseum", reason="the colosseum package is not installed")
import sam2act.eval_colosseum as module  # noqa: E402

HEADER = "task,perturbation,episodes,success rate,length\n"
COMPLETE = (
    HEADER
    + "open_drawer,no_variations,25,80.0,5.0\n"
    + "open_drawer,table_color,25,60.0,5.0\n"
    + "hockey,no_variations,25,20.0,9.0\n"
    + "hockey,table_color,25,0.0,9.0\n"
    + "stack_cups,no_variations,25,50.0,9.0\n"
)


def write(tmp_path, text):
    path = tmp_path / "colosseum_results.csv"
    path.write_text(text)
    return str(path)


def test_results_include_a_success_rate_of_zero(tmp_path):
    results = module.read_results(write(tmp_path, COMPLETE))
    assert results[("hockey", "table_color")] == 0.0
    assert len(results) == 5
    assert module.read_results(str(tmp_path / "missing.csv")) == {}


@pytest.mark.parametrize(
    "text",
    [
        COMPLETE + "wipe_desk,no_var",
        COMPLETE + "wipe_desk,a,25,1",
        COMPLETE + "wipe_desk,no_variations,,80.0,5.0\n",
        COMPLETE + "wipe_desk,no_variations,bad,80.0,5.0\n",
        COMPLETE + "wipe_desk,no_variations,25,80.0,oops\n",
        COMPLETE + "wipe_desk,no_variations,25,nan,5.0\n",
        COMPLETE + ",no_variations,25,80.0,5.0\n",
        HEADER[:9],
        "",
    ],
)
def test_an_incomplete_file_is_refused(tmp_path, text):
    with pytest.raises(ValueError, match="incomplete or malformed"):
        module.read_results(write(tmp_path, text))


def test_change_is_relative_to_the_same_tasks(tmp_path):
    rows = module.summarize(module.read_results(write(tmp_path, COMPLETE)))
    row = {r["perturbation"]: r for r in rows}["table_color"]
    # stack_cups has no result with this perturbation, so it is not in the baseline
    assert row["tasks"] == 2
    assert row["success rate"] == 30.0
    assert row["same tasks, no perturbation"] == 50.0
    assert row["change in %"] == -40.0


def test_a_damaged_file_stops_the_run_before_anything_is_written(tmp_path, monkeypatch):
    log_dir = tmp_path / "eval" / "x" / "model_89"
    log_dir.mkdir(parents=True)
    (log_dir / "eval_config.yaml").write_text("from the first run")
    (log_dir / "colosseum_results.csv").write_text(COMPLETE + "wipe_desk,no_var")
    monkeypatch.setattr(module, "load_agent", lambda **kwargs: pytest.fail("loaded"))
    args = ["--model-folder", str(tmp_path), "--model-name", "model_89.pth"]
    args = module.get_parser().parse_args(args + ["--log-name", "x"])
    with pytest.raises(ValueError, match="incomplete or malformed"):
        module.main(args)
    assert (log_dir / "eval_config.yaml").read_text() == "from the first run"


@pytest.mark.parametrize("fails_at", ["launch", "reset_to_demo"])
def test_the_simulator_is_shut_down_after_an_error(fails_at):
    calls = []

    def call(name):
        def method(*args):
            calls.append(name)
            if name == fails_at:
                raise RuntimeError("failed at " + name)

        return method

    env = SimpleNamespace(
        **{name: call(name) for name in ("launch", "reset_to_demo", "shutdown")}
    )
    stage = SimpleNamespace(reset_memory_bank=lambda: None)
    agent = SimpleNamespace(_network=SimpleNamespace(mvt1=stage, mvt2=stage))
    args = ["--model-folder", "x", "--model-name", "x", "--eval-episodes", "2"]
    with pytest.raises(RuntimeError, match="failed at " + fails_at):
        module.eval_perturbation(agent, env, module.get_parser().parse_args(args))
    assert calls[-1] == "shutdown" and calls.count("shutdown") == 1
