
<p align="center">
    <h1 align="center">
        <img src="https://sam2act.github.io/static/images/img_logo.png" width="25px"/>
        SAM2Act:
        <br>
        Integrating Visual Foundation Model with 
        <br>
        A Memory Architecture for Robotic Manipulation
    </h1>
</p>

<p align="center">
  <a href="https://hq-fang.github.io">Haoquan Fang</a>, 
  <a href="https://www.markusgrotz.com">Markus Grotz</a>, 
  <a href="https://wpumacay.github.io">Wilbert Pumacay</a>, 
  <a href="https://helen9975.github.io">Yi Ru Wang</a>, 
  <br>
  <a href="https://homes.cs.washington.edu/~fox">Dieter Fox*</a>, 
  <a href="https://ranjaykrishna.com">Ranjay Krishna*</a>, 
  <a href="https://duanjiafei.com">Jiafei Duan*</a>
  <br>
  *Equal Advising
</p>

<div align="center">
  <p>
    <a href="https://sam2act.github.io/">
      <img src="https://img.shields.io/badge/Website-grey?logo=google-chrome&logoColor=white&labelColor=blue">
    </a>
    <a href="https://arxiv.org/abs/2501.18564">
      <img src="https://img.shields.io/badge/arXiv-grey?logo=arxiv&logoColor=white&labelColor=red">
    </a>
    <a href="https://huggingface.co/hqfang/sam2act-models">
      <img src="https://img.shields.io/badge/Models-grey?logo=huggingface&logoColor=white&labelColor=yellow">
    </a>
    <a href="https://huggingface.co/datasets/hqfang/sam2act-datasets">
      <img src="https://img.shields.io/badge/Datasets-grey?logo=huggingface&logoColor=white&labelColor=yellow">
    </a>
    <a href="https://huggingface.co/datasets/hqfang/memorybench">
      <img src="https://img.shields.io/badge/MemoryBench-grey?logo=huggingface&logoColor=white&labelColor=yellow">
    </a>
    <a href="https://x.com/DJiafei/status/1884954101697699940">
      <img src="https://img.shields.io/badge/Post-grey?logo=x&logoColor=white&labelColor=black">
    </a>
  </p>
</div>

<br>

<p align="center">
  <a href="https://sam2act.github.io/static/videos/vid_intro.mp4">
    <img src="./vid_intro.gif" alt="Watch the video" width="600">
  </a>
</p>


SAM2Act is a multi-view robotics transformer-based policy that enhances feature representation by integrating multi-resolution upsampling with visual embeddings from large-scale foundation model. Built on the RVT-2 multi-view transformer, SAM2Act achieves strong multitask success and generalization. Building on this foundation, we introduce SAM2Act+, which incorporates a memory-based architecture inspired by SAM2's approach. Using a memory bank, an encoder, and an attention mechanism, SAM2Act+ enables episodic recall to solve spatial memory-dependent manipulation tasks.

---

This is the official repository of [SAM2Act](https://sam2act.github.io). If you find our work useful, please consider citing our paper:
```
@misc{fang2025sam2act,
      title={SAM2Act: Integrating Visual Foundation Model with A Memory Architecture for Robotic Manipulation}, 
      author={Haoquan Fang and Markus Grotz and Wilbert Pumacay and Yi Ru Wang and Dieter Fox and Ranjay Krishna and Jiafei Duan},
      year={2025},
      eprint={2501.18564},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2501.18564}, 
}
```

## Table of Contents

- [Environment Setup](#environment-setup)
- [Training](#training)
- [Evaluation](#evaluation)
- [Common Questions](#common-questions)
- [Acknowledgement](#acknowledgement)

## Environment Setup

### Install
- Tested (Recommended) Versions: Python 3.10. We used CUDA 11.8. 

- **Step 1 (Optional):**
We recommend using [conda](https://docs.conda.io/en/latest/miniconda.html) and creating a virtual environment.
```
conda create --name sam2act python=3.10
conda activate sam2act
```

- **Step 2:** Install PyTorch. Make sure the PyTorch version is compatible with the CUDA version. One recommended version compatible with CUDA 11.8 and PyTorch3D can be installed with the following command. More instructions to install PyTorch can be found [here](https://pytorch.org/).
```
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu118
```
Without the version numbers, this index gives PyTorch 2.7.1, which requires `triton` 3.3.1. The `bitsandbytes==0.38.1` that `setup.py` installs cannot be imported next to that version (`No module named 'triton.ops'`), but can next to `triton` 2.3.1, which PyTorch 2.3.1 requires.

- **Step 3:** Install PyTorch3D.

This step is required: SAM2Act renders with the custom Point-Renderer, but the PerAct code that training and evaluation use imports PyTorch3D.

One recommended version that is compatible with the rest of the library can be installed as follows. Note that this might take some time; the build is faster when `ninja` is installed (`pip install ninja`). For more instructions visit [here](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md).
```
FORCE_CUDA=1 pip install --no-build-isolation 'git+https://github.com/facebookresearch/pytorch3d.git@stable'
```
Without `--no-build-isolation`, the build cannot find PyTorch.

- **Step 4:** Install CoppeliaSim. PyRep requires version **4.1** of CoppeliaSim. Download and unzip CoppeliaSim: 
- [Ubuntu 16.04](https://downloads.coppeliarobotics.com/previousVersions/V4_1_0/CoppeliaSim_Player_V4_1_0_Ubuntu16_04.tar.xz)
- [Ubuntu 18.04](https://downloads.coppeliarobotics.com/previousVersions/V4_1_0/CoppeliaSim_Player_V4_1_0_Ubuntu18_04.tar.xz)
- [Ubuntu 20.04](https://downloads.coppeliarobotics.com/previousVersions/V4_1_0/CoppeliaSim_Player_V4_1_0_Ubuntu20_04.tar.xz)

Once you have downloaded CoppeliaSim, add the following to your *~/.bashrc* file. (__NOTE__: the 'EDIT ME' in the first line)

```
export COPPELIASIM_ROOT=<EDIT ME>/PATH/TO/COPPELIASIM/INSTALL/DIR
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$COPPELIASIM_ROOT
export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
export DISPLAY=:1.0
```
Remember to source your .bashrc (`source ~/.bashrc`) or  .zshrc (`source ~/.zshrc`) after this.

Note that when you are using a headless device, it seems that the last line is unnecessary, and sometimes even cause problems.

- **Step 5:** Clone this repository and install sam2act and other submodules.

To locally install the repository, you can either `pip install -e '.[xformers]'` to install the library with [xformers](https://github.com/facebookresearch/xformers) or `pip install -e .` to install without it. We recommend using the former as improves speed. However, sometimes the installation might fail due to the xformers dependency. In that case, you can install the library without xformers. The performance difference between the two is minimal but speed could be slower without xformers.
```
pip install -e '.[xformers]' 
```
Note that for bug-free implementation, we still suggest installing without `xformers` as below.
```
pip install -e .
```
Install, required libraries for PyRep, RLBench, YARR, PerAct Colab, and Point Renderer.
```
pip install -e sam2act/libs/PyRep 
pip install -e sam2act/libs/RLBench 
pip install -e sam2act/libs/YARR 
pip install -e sam2act/libs/peract_colab
pip install -e sam2act/libs/point-renderer
``` 

- **Step 6:** Download SAM2 weights and dataset.
    - Before starting, download the SAM2 pretrained weights that SAM2Act loads (`sam2.1_hiera_base_plus.pt`) using the following command. To download all SAM2 and SAM2.1 weights instead, run `bash download_ckpts.sh` in the same folder.
    ```
    cd sam2act/mvt/sam2_train/checkpoints
    curl -L -O https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt
    ``` 

    - For experiments on RLBench, we use [pre-generated dataset](https://drive.google.com/drive/folders/0B2LlLwoO3nfZfkFqMEhXWkxBdjJNNndGYl9uUDQwS1pfNkNHSzFDNGwzd1NnTmlpZXR1bVE?resourcekey=0-jRw5RaXEYRLe2W6aNrNFEQ) provided by [PerAct](https://github.com/peract/peract#download). If downloading from Google Drive encounters any limits, we also provide a mirror of the same dataset in [Hugging Face](https://huggingface.co/datasets/hqfang/rlbench-18-tasks). Please download and place them under `sam2act/sam2act/data/xxx` where `xxx` is either `train`, `test`, or `val`.  

    - Additionally, building upon PerAct's dataloader, we create a new dataloader that can sample observation sequences of a given size, and it also supports the same functionality as PerAct's. Same as PerAct, our dataloader is also based on [YARR](https://github.com/stepjam/YARR). YARR creates a replay buffer on the fly which can increase the startup time, so we provide pre-generated replay buffers in [hqfang/sam2act-data](https://huggingface.co/datasets/hqfang/sam2act-data). RLBench replay buffers are under `replay_temporal/replay_train`, and MemoryBench replay buffers are under `replay_temporal_memory/replay_train`. After downloading the `.tar.xz` file(s), uncompress the replay buffer(s) using `tar -xf <task_name>.tar.xz` and place them under the matching local folder: `sam2act/sam2act/replay_temporal/replay_train` for RLBench or `sam2act/sam2act/replay_temporal_memory/replay_train` for MemoryBench. These buffers are useful only if you want to train from scratch and are not needed for evaluating pretrained models.

    - If you prefer using dataloader same as PerAct's, you can refer to the step 6 of this [instruction](https://github.com/NVlabs/RVT?tab=readme-ov-file#getting-started). You also need to change `get_dataset_temporal` to `get_dataset` in `train.py` and remove its last two arguments (`num_maskmem` and `rank`). The two dataloaders use different replay buffers, so do not point `get_dataset` to a `replay_temporal*` folder that already has buffers in it. Again, note that this is not necessary because our dataloader preserves all functionality of PerAct's.

    - For experiments on MemoryBench, we also provide a [pre-generated dataset](https://huggingface.co/datasets/hqfang/memorybench). Please download and place the train and test zip files under `sam2act/sam2act/data_memory/xxx` where `xxx` is either `train` or `test`. The current MemoryBench data is rendered with OpenGL to match the evaluation environment.


## Training 
### Training SAM2Act on RLBench

To train SAM2Act on all RLBench tasks, use the following command (from folder `sam2act/sam2act`):
```
WANDB_MODE="offline" \
torchrun --nproc_per_node="8" --nnodes="1" \
  train.py \
  --exp_cfg_opts "data_source rlbench18 tasks all" \
  --exp_cfg_path configs/sam2act.yaml \
  --mvt_cfg_path mvt/configs/sam2act.yaml
```
In this example, we use 8 H100 GPUs on 1 node. Change the `nproc_per_node` and `nnodes` flags depending on available compute. Note that `bs` in config denotes batch size per GPU, and `lr` will be adjusted by total batch size by default following previous works. Be careful when using different number of GPUs.

The released RLBench checkpoint and the paper use a total batch size of 256 (`bs 8` on 32 GPUs). The command above gives 8 x 8 = 64. To train with the released setting on 8 GPUs, add `bs 32` to `--exp_cfg_opts`. The number of training samples is the same in both cases: `train_iter` is divided by the total batch size.

If a total batch size of 256 does not fit on your GPUs, use gradient accumulation: with `grad_accum_steps N` the optimizer steps once every N forward passes, on the mean gradient of the N batches. For example, on 8 GPUs
```
  --exp_cfg_opts "data_source rlbench18 tasks all bs 8 grad_accum_steps 4" \
```
runs 64 samples per forward pass and steps the optimizer once every 4 passes, so the total batch size is 256. The learning rate is scaled by this total batch size (3.2e-3, as in the released setting), and `epochs`, `warmup_steps`, the learning-rate schedule, the progress bar and the logged steps all count optimizer steps, one for every N forward passes: 625 per epoch and 56.25K in 90 epochs, which take 4 times as many forward passes (225K). `train_plus.py` has the same option. With mixed precision, a step is counted even if it is skipped: when the gradients of any of the N passes overflow, the weights stay as they are and the loss scale is halved, but the schedule and the logs still move on, as they do without accumulation.

Accumulation gives the gradient of N times as many GPUs with the same `bs`, not that of a larger `bs`: batch normalization in the rotation head only sees the `bs` samples of one forward pass on one GPU. The released run used `bs 8`, so keep `bs 8` and change `grad_accum_steps` to reach 256. The running averages of batch normalization, which are used in evaluation, are updated in every forward pass, so N times per optimizer step.

Two more things differ from one larger batch. In `train_plus.py`, the position encoding of the coarse memory branch depends on the place of a sample in the batch, so two passes with `bs 8` are not exactly one pass with `bs 16`; they match two GPUs with `bs 8`. The random draws (sampling, augmentation, dropout) are also not the same ones, but they follow the same distributions.

When you resume a run, keep `bs`, `grad_accum_steps`, the number of GPUs and `epochs` unchanged. The default is 1 (no accumulation).

### Training SAM2Act on The Colosseum
[The Colosseum](https://robot-colosseum.github.io/) trains on 100 demonstrations of each of its 20 tasks without any perturbation; the perturbations are only used for evaluation. Download the [training set](https://huggingface.co/datasets/colosseum/colosseum-challenge/tree/main/training_dataset) and unpack it so that the tasks are under `sam2act/sam2act/data_colosseum/train/<task_name>` (from folder `sam2act/sam2act`):
```
mkdir -p data_colosseum
cat <download_folder>/train.tar.gz_part* | tar -xz -C data_colosseum
```
Then use the same recipe as for RLBench:
```
WANDB_MODE="offline" \
torchrun --nproc_per_node="8" --nnodes="1" \
  train.py \
  --exp_cfg_opts "data_source colosseum tasks all exp_name colosseum bs 32" \
  --exp_cfg_path configs/sam2act.yaml \
  --mvt_cfg_path mvt/configs/sam2act.yaml
```
The paper uses the same hyperparameters as for RLBench (appendix, table "Training Hyperparameters of SAM2Act on RLBench and The Colosseum"): a total batch size of 256 for 90 epochs (56.25K steps); `bs` is per GPU, so set it to 256 divided by the number of GPUs. The replay buffers are built from the demonstrations on the first run and stored under `replay_temporal_colosseum/replay_train`.

### Training SAM2Act on MemoryBench
The training code selects RLBench or MemoryBench through `data_source`, so no code edits are needed. To train SAM2Act on one MemoryBench task, use the following command (from folder `sam2act/sam2act`):
```
WANDB_MODE="offline" \
torchrun --nproc_per_node="8" --nnodes="1" \
  train.py \
  --exp_cfg_opts "data_source memorybench tasks <memorybench_task_name> epochs 10" \
  --exp_cfg_path configs/sam2act.yaml \
  --mvt_cfg_path mvt/configs/sam2act.yaml
```
This overrides the data source, the task name and the number of epochs in `configs/sam2act.yaml`. The released MemoryBench checkpoints use 10 epochs for this stage; the default of 90 is for RLBench. The MemoryBench tasks are `put_block_back`, `rearrange_block`, and `reopen_drawer`. `tasks all` is not expanded for MemoryBench, so pass the MemoryBench task explicitly. For more instruction on how to override config, see more below. You can also directly change the variables in `configs/sam2act.yaml`.

### Training SAM2Act+ on MemoryBench
Make sure that Stage 1 training is done by following previous instruction. Then, to train SAM2Act+ on MemoryBench, use the following command (from folder `sam2act/sam2act`):
```
WANDB_MODE="offline" \
torchrun --nproc_per_node="8" --nnodes="1" \
  train_plus.py \
  --exp_cfg_opts "data_source memorybench tasks <memorybench_task_name>" \
  --exp_cfg_path configs/sam2act_plus.yaml \
  --mvt_cfg_path mvt/configs/sam2act_plus.yaml
```
By default, we use task `put_block_back` in `configs/sam2act_plus.yaml`. You can override this with any task in MemoryBench. Make sure that `exp_id` and `exp_name` match the Stage 1 run, or set `resume` to the Stage 1 checkpoint, because the second stage training starts from the Stage 1 weights. Only the weights are taken from a Stage 1 checkpoint; to continue an interrupted Stage 2 run, set `resume` to its `model_plus_*.pth` file or keep the same run folder. The key differences between `mvt/configs/sam2act.yaml` and `mvt/configs/sam2act_plus.yaml` are that `use_memory` is set to `True` and `memory_target_source` is set to `gt` in `mvt/configs/sam2act_plus.yaml`. Make sure that `bs` in `configs/sam2act_plus.yaml` is a multiple of `num_maskmem + 1`: each batch is cut into `bs / (num_maskmem + 1)` observation sequences. The default is one sequence per GPU (`bs: 8`, `num_maskmem: 7`).

Recent MemoryBench and SAM2Act+ updates: we made several training code updates, and the memory-conditioned model is now trained with ground-truth translation heatmaps for memory conditioning. We also apply the same pointcloud augmentation across each sequence. MemoryBench has been updated so that the data is rendered in OpenGL to match the evaluation environment, and we made minimal waypoint updates for each MemoryBench task to reduce information leak during execution. As a result, the tasks now need memory capability: without it, performance should be very close to random, roughly 25% for `put_block_back`, 50% for `rearrange_block`, and 33% for `reopen_drawer`.

### More details about `train.py` and `train_plus.py`
- wandb in offline mode is used by default, if you want to attach your wandb api key, please change the first line of training command and use the following command:
```
WANDB_API_KEY="<your_wandb_api_key>" \
torchrun --nproc_per_node="8" --nnodes="1" \
  train.py \
  --exp_cfg_path configs/sam2act.yaml \
  --mvt_cfg_path mvt/configs/sam2act.yaml
```
  - if you want to turn wandb off, you can either change `wandb` in `configs/sam2act.yaml` and `configs/sam2act_plus.yaml` to `False`, or override it as:
  ```
  torchrun --nproc_per_node="8" --nnodes="1" \
    train.py \
    --exp_cfg_opts "wandb False" \
    --exp_cfg_path configs/sam2act.yaml \
    --mvt_cfg_path mvt/configs/sam2act.yaml
  ```
- default parameters for an `experiment` are defined [here](https://github.com/sam2act/sam2act/blob/master/sam2act/config.py).
- default parameters for `rvt` are defined [here](https://github.com/sam2act/sam2act/blob/master/sam2act/mvt/config.py).
- the parameters in for `experiment` and `rvt` can be overwritten by two ways:
    - specifying the path of a yaml file
    - manually overwriting using a `opts` string of format `<param1> <val1> <param2> <val2> ..`
- Manual overwriting has higher precedence over the yaml file.

```
WANDB_MODE="offline" \
torchrun --nproc_per_node="8" --nnodes="1" \
  train.py \
  --exp_cfg_opts <> \
  --mvt_cfg_opts <> \
  --exp_cfg_path <> \
  --mvt_cfg_path <>
```

The following command overwrites the parameters for the `experiment` with the `configs/sam2act.yaml` file. It also overwrites the `bs` parameters through the command line.
```
WANDB_MODE="offline" \
torchrun --nproc_per_node="8" --nnodes="1" \
  train.py \
  --exp_cfg_opts "bs 4" \
  --exp_cfg_path configs/sam2act.yaml \
  --mvt_cfg_path mvt/configs/sam2act.yaml
```

## Evaluation
### Evaluate SAM2Act on RLBench
Download the [pretrained SAM2Act RLBench model](https://huggingface.co/hqfang/sam2act-models/tree/main/sam2act_rlbench). Place the model (`model_89.pth` trained for 90 epochs or 56.25K steps with batch size 256 using 32 A100 GPUs) and the config files under the folder `sam2act/sam2act/runs/sam2act_rlbench/`. The model checkpoint excludes optimizer state to save disk space. Run evaluation using (from folder `sam2act/sam2act`):
```
python eval.py \
  --model-folder runs/sam2act_rlbench \
  --eval-datafolder ./data/test \
  --data-source rlbench18 \
  --tasks all \
  --eval-episodes 25 \
  --log-name test/1 \
  --device 0 \
  --headless \
  --model-name model_89.pth
```

Note that the training process involves significant randomness, primarily due to how data is sampled in each batch (retraining may get different results as well). Additionally, randomness is introduced during evaluation by the sampling-based motion planner used in RLBench. As a result, the evaluation results of the pretrained SAM2Act may not be perfectly aligned with those reported in the paper, but they remain nearly identical. We evaluated the newly trained model four times, obtaining an average success rate of 86.8 ± 1.1.

### Evaluate SAM2Act+ on MemoryBench
Download the [pretrained SAM2Act+ MemoryBench models](https://huggingface.co/hqfang/sam2act-models/tree/main/sam2act_memorybench). Place the `sam2act_memorybench` folder under `sam2act/sam2act/runs/`. Each task folder contains the stage-1 checkpoint (`model_9.pth`), stage-2 checkpoint (`model_plus_19.pth`), and the corresponding config files. Run evaluation using (from folder `sam2act/sam2act`):
```
python eval.py \
  --model-folder runs/sam2act_memorybench/sam2act_<memorybench_task_name> \
  --eval-datafolder ./data_memory/test \
  --data-source memorybench \
  --tasks <memorybench_task_name> \
  --eval-episodes 25 \
  --log-name test/1 \
  --device 0 \
  --headless \
  --model-name model_plus_19.pth
```

### Evaluate SAM2Act on The Colosseum
[The Colosseum](https://robot-colosseum.github.io/) evaluates 20 RLBench tasks under perturbations of the scene. The tasks and the perturbations come from the benchmark's own package. Install it from a clone (a plain `pip install` leaves out the files that list the perturbations of each task), and without its dependencies, because this repository already contains RLBench and PyRep:
```
git clone https://github.com/robot-colosseum/robot-colosseum.git
pip install --no-deps -e robot-colosseum
```
Download the [test set](https://huggingface.co/datasets/colosseum/colosseum-challenge/tree/main) (one archive per task). Only the recorded state of each episode is needed, not the images (from folder `sam2act/sam2act`):
```
mkdir -p data_colosseum/test
for f in <download_folder>/*.tar.gz; do tar -xzf $f -C data_colosseum/test --wildcards '*low_dim_obs.pkl'; done
```
Then evaluate a model that was trained on the unperturbed Colosseum tasks:
```
python eval_colosseum.py \
  --model-folder runs/<your_run> \
  --model-name model_89.pth \
  --eval-datafolder ./data_colosseum/test \
  --tasks all \
  --perturbations all \
  --eval-episodes 25 \
  --log-name test/1 \
  --device 0 \
  --headless
```
This runs the 13 perturbations of the paper (12 single ones and all of them together) and the unperturbed tasks, 235 combinations of task and perturbation in total, since not every perturbation applies to every task. Three of them change nothing in the scene, because the benchmark's configs of these tasks lack the setting: `get_ice_from_fridge` with `camera_pose`, `turn_oven_on` with `distractor` and `wipe_desk` with `recv_obj_color`; the command prints a warning for them. `--tasks` and `--perturbations` select a part, for example `--tasks open_drawer --perturbations no_variations table_color`. Results are appended to `colosseum_results.csv` in the log folder, and combinations that are already there are skipped, so the command can be repeated after an interruption. A log folder holds one protocol: a call with another checkpoint, number of episodes, or sampling of the perturbation is refused and needs a new `--log-name`. `colosseum_summary.csv` gives, for every perturbation, the average success rate and its relative change against the same tasks without perturbation.

By default all 25 episodes of a combination show the same sample of the perturbation (for example the same object color), as in the benchmark's [RVT baseline](https://github.com/robot-colosseum/rvt_colosseum), which starts the simulator, and with it the seeded random generators of the perturbations, again for every episode. `--perturbation-sampling per_episode` draws a new sample for every episode instead.

`--renderer opengl3` renders the cameras with shadows. The benchmark's configs name this renderer and the pictures of its test set are made with it; the default `opengl` (no shadows) is what the RVT baseline evaluates with.

## Real-world experiments

For inference please see `sam2act/real/sam2act_cli.py` for a convenient command-line interface integration.
You need to install additional dependencies with `pip install -e ".[real]"`. For more information about the setup, please see the [SAM2Act section](https://robits.ai/en/latest/sam2act.html) of the [RoBits documentation](https://robits.ai).

After the installation the command is available as `sam2act-agent` (`sam2act-agent --help` lists the options). Some things to know before you use it:
- The model code imports RLBench and PyRep, so CoppeliaSim and PyRep (steps 4 and 5 of the environment setup) are needed on the robot machine as well, although no simulator is started.
- The camera (`front`), its resolution (640 x 480) and the workspace bounds (x from 0 to 1, y from -0.5 to 0.5, z from 0 to 1) are constants at the top of `sam2act/real/sam2act_agent.py`; change them there for a different setup.
- `--instruction` offers the language instructions of our tasks. The list is `used_intructions` in `sam2act/real/sam2act_cli.py`; without the option the instruction is "push the buttons in the following order: red, green, blue.".
- The command runs one episode of at most 25 actions and exits. The memory of SAM2Act+ starts empty with the process, so start the command again for every episode.

## Common Questions
We are running our code mainly on a headless server. Here are some solutions to the issues we met.
- If you get error like `cannot find file libcoppeliaSim.so.1`, this might because that library specifically looks for `libcoppeliaSim.so.1`, but the actual shared library file is named `libcoppeliaSim.so`. Try running:
```
ln -sf /path/CoppeliaSim/libcoppeliaSim.so /path/CoppeliaSim/libcoppeliaSim.so.1
```
- If you get error saying no display found when running evaluation, make sure you have added the `headless` flag, then try to install `xvfb`, and run the eval command as something like:
```
xvfb-run -a -s "-screen 0 1400x900x24" \
  python eval.py \
  ...
```
Below are some common questions when running RVT's repository. Since our repository is built upon it, those problems might also be valuable.
- If you face issues installing `xformers` and PyTorch3D, information in this issue might be useful https://github.com/NVlabs/RVT/issues/45.

- If you get qt plugin error like `qt.qpa.plugin: Could not load the Qt platform plugin "xcb" <somepath>/cv2/qt/plugins" even though it was found`, try uninstalling opencv-python and installing opencv-python-headless

```
pip uninstall opencv-python
pip install opencv-python-headless
```

- If you are having issues running evaluation on a headless server, please refer to https://github.com/NVlabs/RVT/issues/2#issuecomment-1620704943.

- If you want to generate visualization videos with `--save-video`, we recommend installing `imageio-ffmpeg`:

```
pip install --upgrade imageio-ffmpeg
```

  The video saver will first try the bundled ffmpeg binary from `imageio-ffmpeg`, then fall back to a system `ffmpeg` if one is available on `PATH`, and finally fall back to OpenCV's `mp4v` writer. So the only new Python package we recommend for more reliable MP4 export is `imageio-ffmpeg`.

If these still cannot solve your issue, please try search on RVT's [issues](https://github.com/NVlabs/RVT/issues). If the problem still persists after that, please feel free to raise an issue to this repository.
## Acknowledgement
We sincerely thank the authors of the following repositories for sharing their code.

- [PerAct](https://github.com/peract/peract)
- [PerAct Colab](https://github.com/peract/peract_colab/tree/master)
- [PyRep](https://github.com/stepjam/PyRep)
- [RLBench](https://github.com/stepjam/RLBench/tree/master)
- [YARR](https://github.com/stepjam/YARR)
- [RVT](https://github.com/NVlabs/RVT)
- [SAM-E](https://github.com/pipixiaqishi1/SAM-E)
- [SAM2](https://github.com/facebookresearch/sam2)
- [The COLOSSEUM](https://robot-colosseum.github.io/)
