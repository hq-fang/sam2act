"""
Evaluate a trained SAM2Act on The Colosseum.

    python eval_colosseum.py --model-folder runs/sam2act_colosseum \
        --model-name model_89.pth --eval-datafolder ./data_colosseum/test \
        --tasks all --perturbations all --log-name test/1 --device 0 --headless
"""
import argparse
import csv
import os
from multiprocessing import Value

import numpy as np
import torch
import yaml

from sam2act.eval import load_agent
from sam2act.libs.peract.helpers import utils
from sam2act.utils.colosseum_env import (
    NO_PERTURBATION,
    PERTURBATIONS,
    ColosseumEnvProcess,
    get_colosseum_tasks,
    get_perturbations,
)
from sam2act.utils.peract_utils import CAMERAS, IMAGE_SIZE
from sam2act.utils.rlbench_planning import EndEffectorPoseViaPlanning2

from pyrep.const import RenderMode
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.gripper_action_modes import Discrete
from yarr.utils.rollout_generator import RolloutGenerator

FIELDS = ["task", "perturbation", "episodes", "success rate", "length"]

# The options that decide what a success rate means. Results in one log folder have
# to agree in them; tasks and perturbations can be added later.
PROTOCOL = [
    "model_name",
    "eval_datafolder",
    "start_episode",
    "eval_episodes",
    "episode_length",
    "perturbation_sampling",
    "perturbation_seed",
    "renderer",
]


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-folder", type=str, required=True)
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--eval-datafolder", type=str, default="./data_colosseum/test")
    parser.add_argument("--tasks", type=str, nargs="+", default=["all"])
    parser.add_argument(
        "--perturbations",
        type=str,
        nargs="+",
        default=["all"],
        choices=["all", *PERTURBATIONS],
        help="a perturbation that the benchmark does not define for a task is skipped",
    )
    parser.add_argument("--start-episode", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=25)
    parser.add_argument("--episode-length", type=int, default=25)
    parser.add_argument(
        "--perturbation-sampling",
        type=str,
        default="fixed",
        choices=["fixed", "per_episode"],
        help=(
            "fixed: all episodes of a task and perturbation show the same sample "
            "(for example the same color), as in the benchmark's RVT baseline. "
            "per_episode: every episode draws a new sample"
        ),
    )
    parser.add_argument(
        "--perturbation-seed",
        type=int,
        default=None,
        help="default: the seed in the benchmark's configs",
    )
    parser.add_argument(
        "--renderer",
        type=str,
        default="opengl",
        choices=["opengl", "opengl3"],
        help=(
            "opengl3 has shadows; the benchmark's configs name it and the pictures of "
            "its test set are made with it. opengl is what the benchmark's RVT "
            "baseline evaluates with"
        ),
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument("--log-name", type=str, default="none")
    return parser


def get_obs_config(renderer):
    obs_config = utils.create_obs_config(
        CAMERAS, [IMAGE_SIZE, IMAGE_SIZE], method_name="", use_mask_from_replay=False
    )
    for camera in CAMERAS:
        config = getattr(obs_config, f"{camera}_camera")
        config.render_mode = RenderMode[renderer.upper()]
    return obs_config


@torch.no_grad()
def eval_perturbation(agent, env, args):
    """:return: the return and the length of every episode"""
    rollout_generator = RolloutGenerator(f"cuda:{args.device}")
    returns, lengths = [], []
    try:
        env.launch()
        for ep in range(args.start_episode, args.start_episode + args.eval_episodes):
            agent._network.mvt1.reset_memory_bank()
            agent._network.mvt2.reset_memory_bank()
            rollout = list(
                rollout_generator.generator(
                    step_signal=Value("i", -1),
                    env=env,
                    agent=agent,
                    episode_length=args.episode_length,
                    timesteps=1,
                    eval=True,
                    eval_demo_seed=ep,
                    record_enabled=False,
                )
            )
            returns.append(float(rollout[-1].reward))
            lengths.append(len(rollout))
            print(
                f"Episode {ep} | Score: {returns[-1]} | Episode Length: {lengths[-1]} "
                f"| Lang Goal: {env._lang_goal}"
            )
    finally:
        env.shutdown()
    return returns, lengths


def read_results(path):
    """:return: success rate for every (task, perturbation) in the results file"""
    if not os.path.exists(path):
        return {}
    with open(path, "r") as fp:
        text = fp.read()
    rows = list(csv.reader(text.splitlines()))
    try:
        # an evaluation that was interrupted while it wrote leaves an incomplete line
        if not text.endswith("\n") or rows[0] != FIELDS:
            raise ValueError
        results = {}
        for task, perturbation, episodes, success_rate, length in rows[1:]:
            numbers = [int(episodes), float(success_rate), float(length)]
            if not (task and perturbation and np.all(np.isfinite(numbers))):
                raise ValueError
            results[(task, perturbation)] = float(success_rate)
        return results
    except ValueError:
        raise ValueError(
            f"{path} has an incomplete or malformed row. Correct or remove the row (a "
            "complete file ends with a line break), or use another --log-name."
        ) from None


def check_protocol(args, log_dir):
    """Refuses to add to results that were made with other options."""
    results_path = os.path.join(log_dir, "colosseum_results.csv")
    if len(read_results(results_path)) == 0:
        return
    config_path = os.path.join(log_dir, "eval_config.yaml")
    config = {}
    if os.path.exists(config_path):
        with open(config_path, "r") as fp:
            config = yaml.safe_load(fp) or {}
    differences = [
        f"{key}: {config.get(key, 'not recorded')} -> {getattr(args, key)}"
        for key in PROTOCOL
        if key not in config or config[key] != getattr(args, key)
    ]
    with open(results_path, "r") as fp:
        episodes = {int(row["episodes"]) for row in csv.DictReader(fp)}
    if episodes != {args.eval_episodes}:
        differences.append(f"episodes in the results: {sorted(episodes)}")
    if len(differences) > 0:
        raise ValueError(
            f"{log_dir} has results of another protocol ({'; '.join(differences)}). "
            "Use another --log-name."
        )


def summarize(results):
    """
    For every perturbation: the average success rate over the tasks that have it,
    the average of the same tasks without perturbation, and the relative change.
    """
    rows = []
    for name in PERTURBATIONS:
        tasks = [
            t for (t, p) in results if p == name and (t, NO_PERTURBATION) in results
        ]
        if len(tasks) == 0:
            continue
        score = float(np.mean([results[(t, name)] for t in tasks]))
        base = float(np.mean([results[(t, NO_PERTURBATION)] for t in tasks]))
        rows.append(
            {
                "perturbation": name,
                "tasks": len(tasks),
                "success rate": round(score, 2),
                "same tasks, no perturbation": round(base, 2),
                "change in %": round((score / base - 1) * 100, 2) if base > 0 else "",
            }
        )
    return rows


def main(args):
    all_tasks = get_colosseum_tasks()
    tasks = all_tasks if args.tasks[0] == "all" else args.tasks
    for task in tasks:
        if task not in all_tasks:
            raise ValueError(f"Task {task} is not a task of The Colosseum: {all_tasks}")
    wanted = list(PERTURBATIONS) if "all" in args.perturbations else args.perturbations

    log_dir = os.path.join(
        args.model_folder, "eval", args.log_name, args.model_name.split(".")[0]
    )
    results_path = os.path.join(log_dir, "colosseum_results.csv")
    check_protocol(args, log_dir)  # before anything is written or loaded
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "eval_config.yaml"), "w") as fp:
        yaml.dump(args.__dict__, fp)

    agent = load_agent(
        model_path=os.path.join(args.model_folder, args.model_name),
        eval_log_dir=log_dir,
        device=args.device,
    )
    agent.eval()
    agent.load_clip()

    for task in tasks:
        for name in [p for p in get_perturbations(task) if p in wanted]:
            if (task, name) in read_results(results_path):
                print(f"[Evaluation] {task} | {name} is already in {results_path}")
                continue
            env = ColosseumEnvProcess(
                task=task,
                perturbation=name,
                observation_config=get_obs_config(args.renderer),
                action_mode=MoveArmThenGripper(EndEffectorPoseViaPlanning2(), Discrete()),
                dataset_root=args.eval_datafolder,
                headless=args.headless,
                perturbation_seed=args.perturbation_seed,
                same_sample=args.perturbation_sampling == "fixed",
                episode_length=args.episode_length,
                include_lang_goal_in_obs=True,
                time_in_state=True,
                record_every_n=-1,
            )
            returns, lengths = eval_perturbation(agent, env, args)
            write_header = not os.path.exists(results_path)
            with open(results_path, "a") as fp:
                writer = csv.DictWriter(fp, fieldnames=FIELDS)
                if write_header:
                    writer.writeheader()
                writer.writerow(
                    {
                        "task": task,
                        "perturbation": name,
                        "episodes": len(returns),
                        "success rate": np.mean(returns),
                        "length": np.mean(lengths),
                    }
                )
            print(f"[Evaluation] {task} | {name} | Final Score: {np.mean(returns)}")

    summary = summarize(read_results(results_path))
    if len(summary) > 0:
        with open(os.path.join(log_dir, "colosseum_summary.csv"), "w") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        for row in summary:
            print(" | ".join(f"{k}: {v}" for k, v in row.items()))


if __name__ == "__main__":
    main(get_parser().parse_args())
