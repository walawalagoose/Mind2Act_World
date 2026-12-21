# Mind2Act World paired evaluation

Live runs use the r4 task templates and local image tags in [deployment.json](deployment.json). Use the r4 adapter to prepare both splits and a fresh runtime. Source the host exports from the adapter README first. The runner verifies the read-only Docker volume against --data and passes the volume name, device token and GPU ID to Harbor. Do not add an oracle overlay or verifier override.

The offline audit compares the archived builds. For this audit only, set ADAPTER to [the r3 source](https://github.com/walawalagoose/adapters/tree/e3bb75fe9453bcf9d8dc8a1ff05930382d278a9c/src/mind2act) and DATASETS to [the corresponding task export](https://github.com/walawalagoose/harbor-datasets/tree/a4c9d309729d51b53c16c889c73d5d9e47968480/datasets). The observed images in runner.json refer to that evidence. For a separate regression check with the r4 grader, set ROBOT_EXPECT_JOINTS=1 only for the 90 oracle receipts and leave the default of 0 for all other controls.

This fork adds the standalone reference for [Harbor Index PR #95](https://github.com/harbor-index/adapters/pull/95). The reference runs the Mind2Act HTTP simulator directly in Docker, builds the instruction from the public scene and template, and scores the final state with the official v1.0.7 evaluator. The Harbor path runs the generated task and checks the independent verifier against the same evaluator. Both paths use Claude Code and the same joint-level SDK. These scores are specific to this interface and cannot be compared with the upstream cuRobo Agent leaderboard.

## Check the evidence without a GPU or an API key

Use Python 3.11 or newer from this directory. Set `EVIDENCE` to the downloaded `adapters/mind2act` directory from the evidence PR linked in the [adapter](https://github.com/harbor-index/adapters/pull/95). Include the ZIP files as well as the JSON files. Use the archived revisions linked above for the optional dataset and runtime checks.

```bash
python3 -I -B verify_results.py "$EVIDENCE"
python3 -I -B verify_results.py "$EVIDENCE" --datasets "$DATASETS"
python3 -I -B verify_results.py "$EVIDENCE" --datasets "$DATASETS" --adapter "$ADAPTER"
```

The verifier reads the archives in memory. It checks source round continuity and retry timing, request counts and token totals, reminder flags, trial rewards and outcomes, job summaries, the six run means and sample SEM, and the two three-run sensitivity windows. It also checks 90 replays, 90 no-action controls, a forced timeout, isolation and five pairs of SDK controls. For each of the 95 directories the verifier recomputes the [Harbor 0.28.0 content hash](https://github.com/harbor-framework/harbor/blob/956fcb575dcc0cc21810c18445f68f38a4efb22a/src/harbor/publisher/packager.py#L87-L100). It checks the hidden ownership marker separately. It also compares each replay with its recorded SHA-256 and the five duplicate task trees byte for byte. The adapter check compares the shipped runtime and evaluator inventory against the compatibility record.

The archives include unmodified simulator outcomes, Harbor grades and job summaries. Trial JSON omits configuration and host-specific fields. Per-request records contain timing, counters, tool-name counts and fingerprints. They omit dialogue, model reasoning, tool arguments and authentication data. Missing raw fields cannot be recovered from their hashes. The checks establish consistency of the published records. Running the model again requires a separate experiment.

To audit the two small upstream archives without downloading the scenes, put the [official wheel](https://github.com/Mind2Act-Benchmark/Mind2Act_World/releases/download/v1.0.7/mind2act_dev-1.0.7-py3-none-any.whl) and the [action archive](https://huggingface.co/datasets/walawalagoose/mind2act-harbor-oracles/resolve/fe10b9ecf1eb4be5be437b4039a6a523b2d585db/oracles-v1.0.2.zip) in one directory, keeping their original names. Add `--inputs "$INPUTS"` to the command with `--adapter`, where `INPUTS` points to that directory. The check reads the embedded commit, compares all 544 evaluator file hashes with the adapter inventory and matches all 90 action sequences to the oracle results. It does not execute the wheel.

To reproduce the reward check, use the [original grader](https://github.com/walawalagoose/adapters/blob/a560656ca8ee869df024a79744856a231cfdaf0f/src/mind2act/src/mind2act/task-template/tests/grade.py) and the archived r3 adapter’s `src/mind2act/task-template/tests/grade.py`. The `reward_conversion` field in `results_collection/compatibility.json` records both file hashes. For each Harbor model trial and each of the 182 current controls (oracle, no action, timeout and isolation), place its unmodified `trial/artifacts/simulation/outcome.json` alone in a fresh `$RUNS` directory. Run `python3 -I -B "$GRADER" "$RUNS" "$EMPTY_LOG_DIR"` with a new log directory per call. Compare the resulting `reward.txt`, if present, with the archived reward, ignoring the final newline. Keep missing rewards distinct from zero. The offline script checks the source hashes and recorded counts. It does not execute either grader.

The offline configuration check in `results_collection/compatibility.json` loads the public YAML with Harbor 0.28.0 `JobConfig` and `AgentFactory`. It captures the planned settings upload and launch arguments in memory with command execution disabled. The three hook definitions and appended system prompt match the YAML. The separate clock check executes the hooks at simulated elapsed times. Neither check makes a model request or verifies a historical transcript.

## Reproduce the interface

Use an isolated Linux GPU host with NVIDIA Container Toolkit, an RTX GPU, Docker Compose v2, Python 3.12 and PyYAML 6.0.3. Follow the adapter README to install [Harbor 0.28.0 at 956fcb5](https://github.com/harbor-framework/harbor/tree/956fcb575dcc0cc21810c18445f68f38a4efb22a), prepare the public v1.0.7 evaluator and release-v1.0.2 training scenes and build the client and simulator images. Use the same host, images and data for both paths. A local Harbor nop run prepares the matching Docker egress sidecar. See [runner.json](runner.json) for the required tags and [config.yaml](config.yaml) for the paired agent settings.

Set `DATA` to the directory made by `mind2act-prepare data`, `RUNTIME` to the one made by `mind2act-prepare runtime`, `TASKS` to the full generated set or its parity subset and `OUT` to a private output directory. Start in this directory.

```bash
python3 -B run_comparison.py --data "$DATA" --tasks "$TASKS" --runtime "$RUNTIME" --check
```

The check verifies the five public layouts, reconstructed instructions, template, network policy, replay settings and image references. It makes no provider request. For a live comparison the next commands each start **one billable session**. The runner prompts for a 2077 AI credential without echo. It can also read `M2A_2077_KEY` from the host process. Keep the key out of source files, command arguments and task containers.

```bash
python3 -B run_comparison.py --data "$DATA" --tasks "$TASKS" --runtime "$RUNTIME" \
  --cell PR1/easy --gpu 0 --side original --out "$OUT/check/pr1-easy/original"
python3 -B run_comparison.py --data "$DATA" --tasks "$TASKS" --runtime "$RUNTIME" \
  --cell PR1/easy --gpu 0 --side harbor --out "$OUT/check/pr1-easy/harbor"
```

The reference invokes Claude Code in `/app` outside Harbor. It writes the same settings object as Harbor's `agents[0].kwargs.config` to `/tmp/claude-code-settings/settings.json` and passes it with `--settings`. The gateway accepts only the selected Messages API routes and model, with a fresh client credential. The provider credential stays in the host gateway. Only the simulator has the read-only data mount and GPU. Both paths disable oracle replay and use each task's default Agent tick budget.

## Matched protocol

- The five instances are PR1/easy, DR2/easy, DR2/hard, E2/easy and PR2/medium. For a new experiment use a paired check, one full repetition on both sides, then extend to three and finally six scored repetitions on both sides. Use fresh sessions and simulators. Keep the same images and prompt throughout.
- Both clients run Claude Code 2.1.332, with 150 turns and 1,800 seconds per session. SessionStart starts the monotonic clock. PostToolUse sends reminders from 900 seconds and asks for the final answer from 1,350 seconds. PreToolUse denies new calls from 1,500 seconds. The appended time-management text and exact hooks are in the config.
- Request `deepseek-v4.1-flash` through 2077 AI on both sides. Pair by the requested alias. Preserve the provider response IDs in the receipts. Both CLIs set `MAX_THINKING_TOKENS=1024`. The recorded Messages requests use adaptive thinking, high effort, an 8,192-token output ceiling and provider defaults for temperature and top-p. The observed requests establish no fixed reasoning-token cap or provider seed.
- Keep every valid result in the selected window, including zero and valid early stops. Investigate missing outcomes and record the attempt and its usage before retrying. A failed request inside a session does not by itself invalidate an official simulator outcome.
- The five-instance comparison is retrospective. Match the original and Harbor trials on the source batch, source round, instance, agent, requested model and configuration. Use the first valid attempt per side and the first six pairs for each instance in source order. The ten check sessions remain separate. E2/easy uses source rounds 1 to 3 in both batches 3 and 4.
- Group by eligible repetition number across five source batches. Each group gives the five instances equal weight on a 0-100 scale. Sample SEM is the sample standard deviation of the six group means divided by the square root of six. Compare the inclusive ranges. This is a service-level estimate for the five instances.

## Check the ordinary device interface

The paired SDK controls replace the model with the same fixed action inputs in two fresh simulators on one GPU per pair. Both use the normal agent settings. Read the public state and three cameras, then split the public rows into consecutive blocks of at most 300. For each block use the following SDK call in the isolated client. The host supplies only the numerical targets for this control. No solution directory is mounted in the client.

```python
from device_sdk import DualArm

DualArm().execute_joint_trajectory(
    [row[:6] + row[7:13] for row in block],
    [[row[6], row[13]] for row in block],
)
```

Compare termination, ticks, score, state after each call and the separate Harbor reward. These deterministic checks exercise the ordinary trajectory endpoint with replay disabled. They do not enter the model means.

For the cross-build controls, compare the ordinary Harbor endpoint on the measured build with the same endpoint on the submitted build. Use the same GPU and targets for each pair. Inspect the five comparisons in `oracle/sdk.json` under `build_comparison.records`.

The separate cold-start check uses no motion commands. Hash each field returned by `get_spec()` and the initial robot state as compact, sorted JSON. Capture the three cameras twice with a three-second pause between passes. Resize to 32 by 24 with a BOX filter and report the mean absolute RGB difference on a 0–255 scale. The archive carries image hashes and statistics, without pixels. The verifier can compare the recorded field hashes and validate the bounds of the reported errors. It cannot reconstruct the images. See `build_comparison.initial_observations`.

The 70 model sessions used a common simulator and client on both sides. The r3 control build records actual simulator switches and validates more failure cases. Historical outcomes omit these fields. All five scene hashes and the evaluator inventory are unchanged. See `results_collection/compatibility.json` for the image and task comparisons. Rebuilding the images can change local image IDs. The reference commands check tags and input hashes. The recorded IDs identify the images used on the experiment host.
