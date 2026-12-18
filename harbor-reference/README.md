# Mind2Act World paired evaluation

This fork adds the standalone reference for [Harbor Index PR #95](https://github.com/harbor-index/adapters/pull/95). The reference runs the Mind2Act HTTP simulator directly in Docker, builds the instruction from the public scene and template, and scores the final state with the official v1.0.7 evaluator. The Harbor path runs the generated task and checks the independent verifier against the same evaluator. Both paths use Claude Code and the same joint-level SDK. These scores are specific to this interface and cannot be compared with the upstream cuRobo Agent leaderboard.

## Check the evidence without a GPU or an API key

Use Python 3.11 or newer from this directory. Set `EVIDENCE` to the downloaded `adapters/mind2act` directory from the evidence PR linked in the [adapter](https://github.com/harbor-index/adapters/pull/95). Optionally set `DATASETS` to the `datasets` directory in the tasks PR.

```bash
python3 -I -B verify_results.py "$EVIDENCE"
python3 -I -B verify_results.py "$EVIDENCE" --datasets "$DATASETS"
```

This recomputes scores, sample SEM, range overlap and token costs, checks matched input fingerprints, checks stage order within each source batch and verifies 90 oracle outcomes, 90 nop outcomes, a forced timeout and five paired SDK controls. The optional dataset check compares the published manifest digests with the job locks, hashes the replay files and compares the five task directories byte for byte. All checks operate on recorded evidence.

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
- Request `deepseek-v4.1-flash` through 2077 AI. Keep each pair on the same served ID. The provider alias resolved to different deployments over time. The recorded IDs are in `runner.json` and the per-session results. The CLI thinking setting was 1,024 tokens. The observed Messages requests used adaptive thinking with high effort, a maximum of 8,192 output tokens and provider defaults for temperature and top-p. No reproducible provider seed was available.
- A valid outcome keeps its score, including zero, a policy stop or a valid time or turn-limit stop. Inspect `score.json` for the actual termination, execution settings and served model. Record attempts without a valid outcome separately. Record protocol mismatches separately. Pair within the same deployment. A missing result needs investigation before a retry.
- The five-instance comparison is retrospective. Within the formal runs for each instance, use the first six eligible pairs in chronological order. Match the original and Harbor trials on the source batch, source round, instance, served ID and configuration. Preserve the first valid outcome for each scheduled side. The pair carries its original identifiers in the evidence. The ten check sessions stay separate.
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

The model trials used the same simulator build on both sides. The current build adds an execution receipt for the joint switch, client binding and physics settings. The new scene release changes only P2 among the 90 layouts. No P2 task is in the comparison. See the evidence summary for the measured and current image IDs.
