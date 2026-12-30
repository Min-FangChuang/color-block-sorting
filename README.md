# Color Block Sorting

A simulated Franka Panda picks up one red or blue cube and releases it in the matching bin. Cases A and B place the blue bin on camera left. C and D reverse the bins. A and C use a red cube. B and D use a blue cube. The policy receives wrist and front RGB plus nine joint positions. The evaluator alone uses ground truth to score placements.

## File guide

In Advanced/, collect_to_* builds the cumulative dataset, train_policy_* validates and trains, and evaluate_checkpoint_* runs development trials. The number before _demos is the total demonstration count. The two final evaluation scripts use the 800-demo policy. See results/holdout for in-range trials, results/ood for out-of-range trials and results/outer_vs_out_of_range_pairs.csv for matched starts.

## Check the reported results without a GPU

Run `python verify_evaluation_results.py` with Python 3.11. This checks the supplied summaries, exposure to the training region, case IDs and paired seeds. It does not replay physics or prove the frame-level speed criterion. To check a new run pass the two timestamped result directories as arguments, holdout first.

| 400k evaluation | Starts × cases | Lifted | Placed |
|---|---:|---:|---:|
| Inner | 15 × 4 | 29 | 28 |
| Outer | 15 × 4 | 38 | 30 |
| Outside training area | 15 × 4 | 8 | 5 |

The training center is (3.30, 0.80) m with ±30 mm on each axis. Inner offsets are at most 19 mm. Outer offsets exceed 20 mm on at least one axis. For the paired test, move the larger absolute offset 15 mm farther from the center. Hold the other coordinate and diffusion seed fixed. See results/*/plan.json for exact positions. Position seeds 940101–940115 and 980101–980115 use diffusion seeds 1700001–1700030. Each start is shared across A–D. The 40 development trials are excluded.

Score a lift at 80 mm above the settled start. Within 1,200 control steps at 60 Hz, require 30 consecutive steps within ±56 mm of the target on each horizontal axis and ±8 mm of initial height, with finger gap ≥60 mm and cube speed below 25 mm/s.

## Environment

This is an extension to the [course repository](https://github.com/HCIS-lab/physical-ai26-course-project), not a standalone simulator. Use course commit 60e3e6ec4c347115e1da25fcbc75410c79f1bafd with Isaac Lab submodule 4df6560e187f2cc66685b41b21b259f4485d0c22. In each checkout run:

~~~sh
git checkout 60e3e6ec4c347115e1da25fcbc75410c79f1bafd
git submodule update --init --recursive
~~~

Use Python 3.11. On Linux/WSL, install uv and FFmpeg and run `make install-gen` in the course checkout. Training uses its .venv and LeRobot 0.4.4. For Windows simulation use the course Franka scene assets and an existing working Isaac Sim 5.1.0 environment with Isaac Lab, leisaac, simulator, Torch 2.7 CUDA, LeRobot 0.4.4, Pillow, PyArrow, NumPy 1.26 and PyAV with AV1. The Windows workflow uses D3D12. The upstream Linux installer does not provision this Windows environment. No vendor binaries or scene assets are included.

Place Advanced/ under a Windows workspace such as C:/Users/User/IsaacLab, alongside .venv-course/, checkpoints/ and physical-ai26-course-project/. Keep Windows and WSL checkouts at the same revision. Run PowerShell from that workspace. Use a separate workspace for regenerated data or retrained models.

## Evaluate the 400k model

Use the Hugging Face CLI to download the published revision, or use an existing local export. Model files and processors must be at the checkpoint root.

~~~powershell
hf download rice106/color-block-sorting-diffusion-policy --repo-type model --revision bae2b2cd06b921af14200fcd960a14f7e4960f04 --local-dir checkpoints/sort800_b4_400000
$py = ".\.venv-course\Scripts\python.exe"
& $py Advanced/evaluate_out_of_range_60_trials.py --plan
& $py Advanced/evaluate_in_range_120_trials.py
& $py Advanced/evaluate_out_of_range_60_trials.py
~~~

Each evaluator creates a new directory in Advanced/policy_eval800_holdout or Advanced/policy_eval800_ood. Preserve plan.json, summary.json, scores.json and results.csv. Use analyze_failures_800_demos.py with a run folder to inspect local JSONL traces. The OOD evaluator uses the original Outer outcomes only for its historical comparison. For new paired outcomes use verify_evaluation_results.py with both new folders.

## Verify and train from the merged dataset

From the WSL course checkout, adjust ADV for your Windows path. Use the mounted workspace copy of Advanced so the data and exported model land beside it.

~~~bash
ADV=/mnt/c/Users/User/IsaacLab/Advanced
DATA="$ADV/../physical-ai26-course-project/datasets/local/advanced_sort800_v3"
hf download rice106/color-block-sorting-dataset --repo-type dataset --revision 4c2d7f74c6d58cb23c5b1802477dee9035a4ddc5 --local-dir "$DATA"
export SORT800_MERGED=1
.venv/bin/python "$ADV/train_policy_800_demos.py" check
.venv/bin/python "$ADV/train_policy_800_demos.py" train
.venv/bin/python "$ADV/evaluate_checkpoint_800_demos.py" 400
~~~

Require both SORT_DATA_OK and COURSE_POSE_OK. The merged flag skips aggregation only. Validate the manifest, trajectories, color-layout counts and the 5 × 5 position specification. Reference TTL and count files are in verification/. Training uses all 800 demonstrations with seed 2027 and one sampled window per case per batch. The export checks existing files and refuses to replace different weights. The Windows command `evaluate_checkpoint_800_demos.py 400 5` is a separate development evaluation. Use 300 instead of 400 for the earlier checkpoint after exporting it.

## Optional collection from scratch

Start with empty output directories. For each row run the Windows collector with argument test, then collect. In the WSL checkout run the matching trainer with check to validate or aggregate before the next row. Unset SORT800_MERGED for this path. Use train to fit each policy. The collectors use local scratch storage and later stages remove their own temporary episode archives after export.

| Stage | Windows collector | WSL trainer | Dataset |
|---|---|---|---|
| 100 | collect_to_100_demos.py | train_policy_100_demos.py | 100 trials, 25 per case |
| 400 | collect_to_400_demos.py | train_policy_400_demos.py | Retain 100 and add 300 |
| 800 | collect_to_800_demos.py | train_policy_800_demos.py | Retain 400 and add 400 |

Each accepted episode contains 750 frames after 35 settling steps. Episodes 0–99 and 0–399 are the earlier subsets. experiments/ contains logged losses and configurations with local training paths normalized. Training and simulator outputs may vary across machines.
