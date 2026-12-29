import sys

import pytest
import torch

from sam2act import remove_optim


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model.pth"
    torch.save(
        {
            "epoch": 3,
            "model_state": {"weight": torch.arange(4.0)},
            "optimizer_state": {"state": torch.zeros(1000)},
            "lr_sched_state": {"last_epoch": 3},
        },
        path,
    )
    return path


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["remove_optim.py", *map(str, args)])
    remove_optim.main()


def test_only_the_optimizer_state_is_removed(checkpoint, tmp_path, monkeypatch):
    output = tmp_path / "new_folder" / "model.pth"
    run(monkeypatch, checkpoint, output)
    stripped = torch.load(output)
    assert set(stripped) == {"epoch", "model_state", "lr_sched_state"}
    assert stripped["epoch"] == 3
    assert torch.equal(stripped["model_state"]["weight"], torch.arange(4.0))
    assert "optimizer_state" in torch.load(checkpoint)  # the input is left alone


def test_extra_keys_can_be_removed(checkpoint, tmp_path, monkeypatch):
    output = tmp_path / "out.pth"
    run(monkeypatch, checkpoint, output, "--remove-key", "lr_sched_state")
    assert set(torch.load(output)) == {"epoch", "model_state"}


def test_the_input_is_never_overwritten(checkpoint, monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch, checkpoint, checkpoint)


def test_a_checkpoint_that_is_not_a_dict_is_refused(tmp_path):
    path = tmp_path / "list.pth"
    torch.save([1, 2], path)
    with pytest.raises(TypeError):
        remove_optim.strip_optimizer_state(path, tmp_path / "out.pth")
