from types import SimpleNamespace

import pytest

import sam2act  # noqa: F401  (adds the vendored libraries to the path)

pytest.importorskip("pyrep.backend._sim_cffi", reason="PyRep is not built")
import sam2act.eval as eval_module  # noqa: E402

HEADER = "task,success rate,length,total_transitions\n"
COMPLETE = HEADER + "open_drawer,0.0,25.0,625\naverage,0.0,,\n"


def write(tmp_path, text):
    path = tmp_path / "eval_results.csv"
    path.write_text(text)
    return path


def test_a_success_rate_of_zero_is_a_result(tmp_path):
    rows = eval_module.read_eval_results(write(tmp_path, COMPLETE))
    assert eval_module.get_evaluated_tasks(rows) == {"open_drawer"}


def test_a_task_without_success_rate_is_not_a_result(tmp_path):
    rows = eval_module.read_eval_results(write(tmp_path, HEADER + "open_drawer,,,\n"))
    assert eval_module.get_evaluated_tasks(rows) == set()


@pytest.mark.parametrize(
    "text",
    [
        COMPLETE + "close_jar,1",
        COMPLETE + "close_jar,100.0,8.2,10",
        COMPLETE + "close_jar,1\n",
        COMPLETE + "close_jar,1turn_tap,72.0,8.0,52\n",
        "task,succ",
        "",
    ],
)
def test_an_incomplete_file_is_refused_and_left_as_it_is(tmp_path, text):
    path = write(tmp_path, text)
    with pytest.raises(ValueError, match="incomplete or malformed"):
        eval_module.read_eval_results(path)
    assert path.read_text() == text


@pytest.mark.parametrize("skip", [True, False])
def test_nothing_is_appended_to_an_incomplete_file(tmp_path, monkeypatch, skip):
    log_dir = tmp_path / "eval" / "x" / "model_89"
    log_dir.mkdir(parents=True)
    path = write(log_dir, COMPLETE + "close_jar,1")
    args = ["--model-folder", str(tmp_path), "--model-name", "model_89.pth"]
    args += ["--tasks", "close_jar", "turn_tap"] + (["--skip"] if skip else [])
    args = eval_module.get_eval_parser().parse_args(args)
    args.eval_log_dir = str(tmp_path / "eval" / "x")
    monkeypatch.setattr(eval_module, "load_agent", lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(eval_module, "eval", lambda **kwargs: pytest.fail("evaluated"))
    with pytest.raises(ValueError, match="incomplete or malformed"):
        eval_module._eval(args)
    assert path.read_text() == COMPLETE + "close_jar,1"
