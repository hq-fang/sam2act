from types import SimpleNamespace

import pytest
import yaml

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


@pytest.mark.parametrize(
    "failures, error, same_sample, starts",
    [
        (0, "TaskEnvironmentError", True, 1),
        (1, "TaskEnvironmentError", True, 2),
        (2, "TaskEnvironmentError", True, None),
        (1, "TaskEnvironmentError", False, None),
        (1, "KeyError", True, None),
    ],
)
def test_an_episode_without_a_place_gets_one_new_simulator(
    monkeypatch, failures, error, same_sample, starts
):
    calls = []

    def call(self, name, *args):
        calls.append(name)
        if name == "reset_to_demo" and calls.count(name) <= failures:
            raise RuntimeError(f"Error in the simulator process:\n{error}: ...")
        return args

    cls = module.ColosseumEnvProcess
    monkeypatch.setattr(cls, "_start", lambda self: calls.append("start"))
    monkeypatch.setattr(cls, "shutdown", lambda self: calls.append("shutdown"))
    monkeypatch.setattr(cls, "_call", call)
    env = cls(same_sample=same_sample)
    env.launch()
    if starts is None:
        with pytest.raises(RuntimeError, match=error):
            env.reset_to_demo(3)
        return
    assert env.reset_to_demo(3) == (3,)
    assert calls.count("start") == calls.count("launch") == starts
    assert calls.count("shutdown") == starts - 1


@pytest.mark.parametrize("renderer", ["opengl", "opengl3"])
def test_the_renderer_is_set_for_every_camera(renderer):
    config = module.get_obs_config(renderer)
    for camera in module.CAMERAS:
        mode = getattr(config, f"{camera}_camera").render_mode
        assert mode.name.lower() == renderer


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


@pytest.fixture
def finished_run(tmp_path, monkeypatch):
    """a run of open_drawer without a simulator and a model; returns its caller"""
    evaluated = []
    monkeypatch.setattr(
        module, "load_agent", lambda **k: SimpleNamespace(eval=int, load_clip=int)
    )
    monkeypatch.setattr(module, "ColosseumEnvProcess", lambda **k: SimpleNamespace(**k))

    def eval_perturbation(agent, env, args):
        evaluated.append((env.task, env.perturbation))
        return [100.0] * args.eval_episodes, [3] * args.eval_episodes

    monkeypatch.setattr(module, "eval_perturbation", eval_perturbation)

    def run(*options, tasks=("open_drawer",)):
        evaluated.clear()
        args = ["--model-folder", str(tmp_path), "--model-name", "model_89.pth"]
        args += ["--log-name", "x", "--perturbations", "no_variations", "table_color"]
        module.main(module.get_parser().parse_args([*args, *options, "--tasks", *tasks]))
        return list(evaluated)

    run.log_dir = tmp_path / "eval" / "x" / "model_89"
    assert len(run("--eval-episodes", "5")) == 2
    return run


def test_the_same_protocol_continues_a_run(finished_run):
    assert finished_run("--eval-episodes", "5") == []
    added = finished_run("--eval-episodes", "5", tasks=("open_drawer", "hockey"))
    assert added == [("hockey", "no_variations"), ("hockey", "table_color")]


@pytest.mark.parametrize(
    "options",
    [
        ("--eval-episodes", "25"),
        ("--eval-episodes", "5", "--start-episode", "5"),
        ("--eval-episodes", "5", "--episode-length", "10"),
        ("--eval-episodes", "5", "--perturbation-sampling", "per_episode"),
        ("--eval-episodes", "5", "--perturbation-seed", "55"),
        ("--eval-episodes", "5", "--renderer", "opengl3"),
        ("--eval-episodes", "5", "--eval-datafolder", "other"),
        ("--eval-episodes", "5", "--model-name", "model_89.old.pth"),
    ],
)
def test_another_protocol_is_refused(finished_run, options):
    files = {p: p.read_text() for p in finished_run.log_dir.iterdir()}
    with pytest.raises(ValueError, match="another protocol"):
        finished_run(*options)
    assert files == {p: p.read_text() for p in finished_run.log_dir.iterdir()}


def test_results_without_a_recorded_protocol_are_refused(finished_run):
    (finished_run.log_dir / "eval_config.yaml").unlink()
    with pytest.raises(ValueError, match="another protocol"):
        finished_run("--eval-episodes", "5")


def test_rows_with_another_number_of_episodes_are_refused(finished_run):
    config_path = finished_run.log_dir / "eval_config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config_path.write_text(yaml.dump({**config, "eval_episodes": 25}))
    with pytest.raises(ValueError, match="episodes in the results"):
        finished_run("--eval-episodes", "25")
