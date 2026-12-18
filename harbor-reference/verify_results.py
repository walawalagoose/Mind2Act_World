"""Offline verification of the Mind2Act World calibration, oracle and control receipts."""

import argparse
import hashlib
import json
import math
import statistics
import tomllib
import zipfile
from collections import Counter
from datetime import datetime
from itertools import pairwise
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(a, b, label):
    require(math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-10), label)


def usd(u):
    return (
        0.15 * (u["input_tokens"] + u["cache_creation_input_tokens"])
        + 0.003 * u["cache_read_input_tokens"]
        + 0.60 * u["output_tokens"]
    ) / 1e6


def compare(root):
    cfg = read(Path(__file__).with_name("runner.json"))
    require(
        digest(root / "config.yaml") == digest(Path(__file__).with_name("config.yaml")),
        "agent config",
    )
    results = root / "results_collection"
    report = read(results / "summary.json")
    items = {t["cell"]: t for t in cfg["selection"]}
    cells = set(items)
    require(cells == set(report["instances"]) and len(cells) == 5, "sample")
    for cell in cells:
        coords = report["source_batches"][cell]
        first, second = coords[0][0], coords[4][0]
        require(1 <= first < second <= 5, cell)
        require(
            coords
            == [[first, i] for i in range(4)] + [[second, i] for i in range(1, 4)],
            f"{cell} round gap",
        )
    entries = {}
    bounds = {}
    costs = 0
    ids = set()
    for side in ("original", "harbor"):
        trials = read(root / (side + "_parity") / "trials.json")
        require(
            len(trials) == 35,
            "expected a paired check and six repetitions for each of five instances",
        )
        by_key = {}
        usage = Counter()
        for t in trials:
            i = t["id"]
            key = (t["repetition"], t["cell"])
            require(
                i not in ids
                and key not in by_key
                and key[0] in range(7)
                and key[1] in cells,
                i,
            )
            ids.add(i)
            by_key[key] = t
            select = items[key[1]]
            require(
                [t["batch"], t["source_round"]]
                == report["source_batches"][key[1]][key[0]],
                i,
            )
            require(t["phase"] == ("check" if key[0] == 0 else "scored"), i)
            require(
                t["side"] == side and t["valid"] is True and 0 <= t["score"] <= 100, i
            )
            require(
                t["agent"] == report["agent"] and t["model"] == cfg["requested_model"],
                i,
            )
            require(
                report["model"] == cfg["requested_model"]
                and len(t["returned_models"]) == 1
                and t["returned_models"][0] in cfg["observed_models"],
                i,
            )
            require(
                t["instance_id"] == select["instance_id"]
                and t["runtime_spec_sha256"] == select["runtime_spec_sha256"],
                i,
            )
            require(t["instruction_sha256"] == cfg["prompt_hashes"][t["cell"]], i)
            require(
                t["runner_settings"]
                == {"oracle_enabled": False, "physics_override": False},
                i,
            )
            require(t["isolation_passed"] and 0 <= t["ticks"] <= t["physics_ticks"], i)
            require(t["separate_verifier"] == (side == "harbor"), i)
            if side == "harbor":
                equal(t["reward"] * 100, t["score"], i)
            equal(usd(t["usage"]), t["reference_usd"], i)
            usage.update(t["usage"])
            costs += t["reference_usd"]
        entries[side] = by_key
        totals = report["sides"][side]
        equal(usd(usage), totals["estimated_usd"], side + " cost")
        require(usage == Counter(totals["usage_including_checks"]), side + " usage")
        values = []
        for j in range(1, 7):
            group = read(results / f"result_{side}_trial{j}.json")
            expected = {by_key[j, c]["id"] for c in cells}
            require(
                group["side"] == side
                and group["repetition"] == j
                and len(group["tasks"]) == 5
                and {r["id"] for r in group["tasks"]} == expected,
                "bad group",
            )
            for r in group["tasks"]:
                t = by_key[j, r["cell"]]
                require(all(t[k] == v for k, v in r.items()), r["id"])
            score = statistics.mean(by_key[j, c]["score"] for c in cells)
            equal(score, group["score"], "task mean")
            equal(score, totals["runs"][j - 1], "round score")
            values.append(score)
        require(len(totals["runs"]) == 6, side)
        avg = statistics.mean(values)
        sem = statistics.stdev(values) / math.sqrt(len(values))
        equal(avg, totals["mean"], "mean")
        equal(sem, totals["sample_sem"], "sample SEM")
        bounds[side] = [min(values), max(values)]
        require(bounds[side] == totals["range"], "reported range")
        for cell in cells:
            scores = [by_key[j, cell]["score"] for j in range(1, 7)]
            matches = report["by_cell"][cell]
            require(scores == matches[side], cell)
            equal(statistics.mean(scores), matches[side + "_mean"], cell)
        print(f"{side}: {avg:.5f} +/- {sem:.5f}")
    for k, x in entries["original"].items():
        y = entries["harbor"][k]
        for field in [
            "batch",
            "source_round",
            "model",
            "instance_id",
            "physics_ticks",
            "system_sha256",
            "tools_sha256",
            "instruction_sha256",
            "agent",
            "decoding",
            "source_task_checksum",
            "runtime_spec_sha256",
        ]:
            require(x[field] == y[field], f"{k} {field}")
    trials = [r for e in entries.values() for r in e.values()]
    require(report["number_of_runs"] == 6 and len(ids) == 70, "paired sample size")
    sensitivity(report, entries)
    for field in ("tools_sha256", "system_sha256", "decoding", "model"):
        require(len({json.dumps(t[field], sort_keys=True) for t in trials}) == 1, field)
    for side, records in entries.items():
        for cell in cells:
            ordered = [records[(i, cell)] for i in range(7)]
            require(len({(t["batch"], t["source_round"]) for t in ordered}) == 7, cell)
            require(len({t["physics_ticks"] for t in ordered}) == 1, cell)
            for earlier, later in pairwise(ordered):
                require(
                    datetime.fromisoformat(earlier["ended_at"])
                    <= datetime.fromisoformat(later["started_at"]),
                    f"chronology {side} {cell}",
                )
    for batch in {t["batch"] for t in trials}:
        part = [t for t in trials if t["batch"] == batch]
        stages = sorted({t["source_round"] for t in part})
        for a, b in pairwise(stages):
            end = max(
                datetime.fromisoformat(t["ended_at"])
                for t in part
                if t["source_round"] == a
            )
            start = min(
                datetime.fromisoformat(t["started_at"])
                for t in part
                if t["source_round"] == b
            )
            require(end <= start, f"stage order in batch {batch}")
    failures = read(results / "infrastructure.json")
    for side, values in entries.items():
        verify_receipts(root, side, values.values(), failures)
    for t in failures:
        require(
            t["id"] not in ids and t["replacement"] in ids and "score" not in t,
            "failure ledger",
        )
        costs += usd(t["usage"])
        replacement = entries[t["side"]][(t["repetition"], t["cell"])]
        require(replacement["id"] == t["replacement"], "replacement")
        require(
            all(
                replacement[key] == t[key] for key in ("batch", "source_round", "phase")
            ),
            "replacement slot",
        )
        require(
            datetime.fromisoformat(t["started_at"])
            <= datetime.fromisoformat(t["ended_at"])
            <= datetime.fromisoformat(replacement["started_at"]),
            "retry timing",
        )
        equal(usd(t["usage"]), t["reference_usd"], "unscored usage")
    equal(costs, report["estimated_total_usd"], "total cost")
    lo = max(r[0] for r in bounds.values())
    hi = min(r[1] for r in bounds.values())
    require([lo, hi] == report["range_intersection"], "intersection")
    print(
        f"Observed overlap: {lo <= hi}. Reference cost: {costs:.5f} USD including failed attempts."
    )
    print(
        "Harbor sessions with clock reminders:",
        sum(t["clock_notice"] for t in entries["harbor"].values()),
    )
    return entries["harbor"]


def payload_digest(files):
    """Harbor 0.28.0 Packager content hash for these generated task folders."""
    h = hashlib.sha256()
    for path, file_hash in sorted(files.items()):
        # Harbor's filter excludes the adapter's dotfile. Check it separately.
        if path != ".mind2act-generated.json":
            h.update(f"{path}\0{file_hash}\n".encode())
    return "sha256:" + h.hexdigest()


def check_task_files(folder, name, expected):
    require(folder.is_dir() and not folder.is_symlink(), name)
    files = {}
    for path in folder.rglob("*"):
        require(not path.is_symlink(), name)
        if path.is_file():
            files[path.relative_to(folder).as_posix()] = digest(path)
    marker = read(folder / ".mind2act-generated.json")
    require(marker == {"task": name, "adapter_version": "0.1.0"}, f"{name} ownership")
    require(payload_digest(files) == expected, f"{name} task payload")
    return files


def controls(root, harbor, datasets):
    folder = root / "oracle"
    oracle = read(folder / "trials.json")
    nop = read(folder / "nop.json")
    timeout = read(folder / "timeout.json")
    require(len(oracle) == len(nop) == 90, "expected 90 replay and 90 nop trials")
    index = {t["cell"]: t for t in oracle}
    require(len(index) == 90 and set(index) == {r["cell"] for r in nop}, "coverage")
    require(
        Counter(c.split("/")[0] for c in index).most_common()[0][1] == 3
        and len({c.split("/")[0] for c in index}) == 30,
        "task count",
    )
    for kind, values in (("oracle", oracle), ("nop", nop), ("timeout", [timeout])):
        for t in values:
            c = t["cell"]
            ref = index[c]
            require(
                t["kind"] == kind and t["valid"] is True and t["reward_valid"] is True,
                c,
            )
            require(t["verifier_environment_mode"] == "separate", c)
            require(
                all(
                    t[k] == ref[k]
                    for k in (
                        "task_digest",
                        "task_checksum",
                        "instance_id",
                        "physics_ticks",
                    )
                ),
                c,
            )
            require(0 <= t["score"] <= 100 and 0 <= t["ticks"] <= t["physics_ticks"], c)
            equal(t["reward"] * 100, t["score"], c)
            cfg = t["execution"]
            require(
                cfg["bind_agent_ip"] is True
                and cfg["allow_joints"] is (kind == "oracle"),
                c,
            )
            require(cfg["physics_ticks_override"] is None, c)
            require(
                cfg["effective_physics_ticks"]
                == cfg["task_physics_ticks"]
                == t["physics_ticks"],
                c,
            )
            if kind == "oracle":
                equal(t["score"], 100, c)
    require(
        timeout["exception"] == "AgentTimeoutError"
        and timeout["termination"] == "policy_stop",
        "timeout control",
    )
    for t in harbor.values():
        ref = index[t["cell"]]
        require(
            ref["instance_id"] == t["instance_id"]
            and ref["physics_ticks"] == t["physics_ticks"],
            t["id"],
        )
    verify_controls(folder, [*oracle, *nop, timeout, read(folder / "isolation.json")])
    if datasets:

        def table(base):
            manifest = tomllib.loads((base / "dataset.toml").read_text(encoding="utf8"))
            m = {t["name"]: t["digest"] for t in manifest["tasks"]}
            require(len(m) == len(manifest["tasks"]), "duplicate task")
            return m

        full = datasets / "mind2act"
        split = datasets / "mind2act-parity"
        a, b = table(full), table(split)
        require(len(a) == 90 and len(b) == 5, "dataset sizes")
        inventories = {}
        for t in oracle:
            require(a[t["task_name"]] == t["task_digest"], t["cell"])
            task = full / t["task_name"].split("/")[1]
            inventories[t["task_name"]] = check_task_files(
                task, t["task_name"], t["task_digest"]
            )
            require(digest(task / "solution/rows.json") == t["rows_sha256"], t["cell"])
        for cell in {x["cell"] for x in harbor.values()}:
            task = index[cell]["task_name"]
            require(b[task] == a[task], cell)

            copy = check_task_files(split / task.split("/")[1], task, b[task])
            require(inventories[task] == copy, cell)
        print("Recomputed 95 task payload digests and checked 95 ownership markers.")
    print("Verified 90 perfect replays, 90 scored nop trials and one valid timeout.")


def device_controls(root, harbor):
    controls = read(root / "oracle" / "sdk.json")
    pairs = controls["pairs"]
    require(
        len(pairs) == 5
        and {t["cell"] for t in pairs} == {r["cell"] for r in harbor.values()},
        "SDK controls",
    )
    replay = {t["cell"]: t for t in read(root / "oracle" / "trials.json")}
    for row in pairs:
        cell = row["cell"]
        task = replay[cell]
        x, y = row["standalone"], row["harbor"]
        require(
            row["same_gpu"] and row["initial_state_equal"] and row["public_spec_equal"],
            cell,
        )
        require(
            x["public_spec_sha256"] == y["public_spec_sha256"]
            and x["initial_state_sha256"] == y["initial_state_sha256"],
            cell,
        )
        require(
            row["instance_id"] == task["instance_id"]
            and row["rows_sha256"] == task["rows_sha256"],
            cell,
        )
        require(
            row["rows"] * 4 == task["recorded_ticks"]
            and sum(row["chunk_lengths"]) == row["rows"]
            and all(0 < t <= 300 for t in row["chunk_lengths"]),
            cell,
        )
        require(
            x["valid"]
            and y["valid"]
            and x["termination"] == y["termination"] == task["termination"],
            cell,
        )
        require(
            x["score"] == y["score"] == task["score"]
            and x["ticks"] == y["ticks"] == task["ticks"],
            cell,
        )
        require(y["task_checksum"] == task["task_checksum"], cell)
        equal(y["reward"] * 100, y["score"], cell)
        cfg = row["execution"]
        require(
            cfg["allow_joints"] is False
            and cfg["physics_ticks_override"] is None
            and cfg["bind_agent_ip"] is True,
            cell,
        )
        require(
            x["physics_ticks"]
            == y["physics_ticks"]
            == cfg["effective_physics_ticks"]
            == cfg["task_physics_ticks"]
            == task["physics_ticks"],
            cell,
        )
        require(
            set(row["camera_checks"]) == {"head", "left_wrist", "right_wrist"}, cell
        )
        for c, d in row["camera_checks"].items():
            require(
                d["pixels_equal"]
                == (x["initial_rgb_sha256"][c] == y["initial_rgb_sha256"][c]),
                cell,
            )
            require(0 <= d["downsampled_mae_0_255"] <= 255, cell)
        require(
            row["max_abs_initial_joint_and_gripper_error"] == 0
            and len(row["max_abs_joint_and_gripper_error_per_chunk"])
            == len(row["chunk_lengths"]),
            cell,
        )
    print("Verified five matched SDK controls on the ordinary trajectory endpoint.")


def archive(path):
    """Read only named records into memory. Never extract paths or run artifact code."""
    with zipfile.ZipFile(path) as z:
        require(
            len(set(z.namelist())) == len(z.namelist()), f"duplicate names in {path}"
        )
        require(sum(i.file_size for i in z.infolist()) < 64 * 1024**2, "archive size")
        contents = {name: z.read(name) for name in z.namelist()}
    lines = contents.pop("SHA256SUMS").decode("ascii").splitlines()
    actual = [
        hashlib.sha256(data).hexdigest() + "  " + name
        for name, data in sorted(contents.items())
    ]
    require(lines == actual, f"archive manifest {path}")
    return contents


def record(files, path, expected):
    data = files.pop(path)
    require(hashlib.sha256(data).hexdigest() == expected, path)
    return json.loads(data)


def simulator(files, base, t, paired_model=False):
    outcome = record(files, base + "/simulation/outcome.json", t["outcome_sha256"])
    for k in ("valid", "termination", "ticks", "physics_ticks", "score", "instance_id"):
        require(outcome[k] == t[k], f"{base} {k}")
    require(
        type(outcome["score"]) in (float, int) and 0 <= outcome["score"] <= 100, base
    )
    if paired_model:
        require(
            "execution" not in outcome,
            f"{base}: historical outcome unexpectedly modified",
        )
    else:
        require(outcome["execution"] == t["execution"], base)
    return outcome


def harbor_record(files, base, t, paired_model=False):
    job = record(files, base + "/job/result.json", t["job_sha256"])
    trial = record(files, base + "/trial/result.json", t["public_trial_sha256"])
    outcome = simulator(files, base + "/trial/artifacts", t, paired_model)
    grade = record(files, base + "/trial/verifier/grade.json", t["grade_sha256"])
    reward = record(files, base + "/trial/verifier/reward.txt", t["reward_sha256"])
    expected = t["source_task_checksum"] if paired_model else t["task_checksum"]
    require(t["valid"] is True and outcome["valid"] is True, base)
    require(
        type(outcome["ticks"]) is int
        and type(outcome["physics_ticks"]) is int
        and 0 <= outcome["ticks"] <= outcome["physics_ticks"],
        base,
    )
    if not paired_model:
        require(
            all(
                type(outcome["execution"][k]) is int
                for k in ("task_physics_ticks", "effective_physics_ticks")
            ),
            base,
        )
    require(trial["task_checksum"] == expected, base)
    for key in ("exception_info", "reward_valid", "verifier_environment_mode"):
        require(trial[key] == t[key], f"{base} {key}")
    require(
        trial["reward_valid"] is True
        and trial["verifier_environment_mode"] == "separate",
        base,
    )
    require(
        datetime.fromisoformat(trial["started_at"])
        <= datetime.fromisoformat(trial["finished_at"]),
        base,
    )
    if not paired_model:
        require(
            all(t[key] == trial[key] for key in ("started_at", "finished_at")), base
        )
    exception = (trial["exception_info"] or {}).get("exception_type")
    require(exception == t.get("exception"), f"{base}: exception")
    require(job["n_total_trials"] == 1 and job["stats"]["n_retries"] == 0, base)
    if not exception:
        require(
            job["stats"]["n_completed_trials"] == 1
            and not job["stats"]["n_errored_trials"],
            base,
        )
        (evaluation,) = job["stats"]["evals"].values()
        bins = evaluation["reward_stats"]["reward"]
        require(
            any(
                float(k) == reward and trial["trial_name"] in v for k, v in bins.items()
            ),
            base,
        )
    require(type(reward) in (int, float), base)
    require(grade["outcome"] == outcome, f"{base}: altered outcome")
    if not paired_model:
        require(grade["execution"] == outcome["execution"], base)
    for value in (
        t["reward"],
        trial["verifier_result"]["rewards"]["reward"],
        grade["reward"],
        reward,
    ):
        equal(value, outcome["score"] / 100, base)


def meter(files, base, t):
    rows = record(files, base + "/meter.json", t["meter_sha256"])
    done = [x for x in rows if x.get("finished")]
    require(len(rows) == t["requests"] and len(done) == t["completed_responses"], base)
    for key in (
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    ):
        require(sum(x.get(key, 0) for x in rows) == t["usage"][key], f"{base}: {key}")
    if "score" not in t:
        return
    require(set(t["returned_models"]) == {r["returned"] for r in done}, base)
    require(rows[0]["tools"] == t["tools_sha256"], base)
    require(all(r["system_without_billing"] == t["system_sha256"] for r in done), base)
    require(any(r["clock_reminder"] for r in done) == t["clock_notice"], base)
    require(any(r["clock_limit"] for r in done) == t["clock_limit"], base)
    counts = sum((Counter(r["tool_counts"]) for r in done), Counter())
    require(counts == Counter(t["tools"]), f"{base}: tool counts")


def timing(files, base, t, report):
    timing = json.loads(files.pop(base + "/timing.json"))
    ms = timing["cli_duration_ms"]
    require(type(ms) is int and 0 < ms <= 1800000, base)
    elapsed = datetime.fromisoformat(t["ended_at"]) - datetime.fromisoformat(
        t["started_at"]
    )
    require(elapsed.total_seconds() + 0.001 >= ms / 1000, base)
    if elapsed.total_seconds() > 1800:
        (item,) = [
            row
            for row in report["request_audit"]["elapsed_over_1800_s"]
            if row["id"] == t["id"]
        ]
        equal(item["elapsed_s"], elapsed.total_seconds(), base)
        require(ms == item["cli_duration_ms"], base)


def verify_receipts(root, side, trials, failures):
    report = read(root / "results_collection" / "summary.json")
    files = archive(root / (side + "_parity") / "receipts.zip")
    for t in trials:
        base = "sessions/" + t["id"]
        meter(files, base, t)
        if side == "harbor":
            harbor_record(files, base, t, True)
        else:
            require(
                all(
                    t[k] is None
                    for k in (
                        "exception_info",
                        "reward_valid",
                        "verifier_environment_mode",
                    )
                ),
                base,
            )
            timing(files, base, t, report)
            simulator(files, base, t, True)
    for t in failures:
        if t["side"] == side:
            meter(files, "infrastructure/" + t["id"], t)
    require(not files, f"{side}: unexpected records")


def initial_conditions(files, audit, task_info):
    extra = audit["initial_observations"]
    rows = extra["records"]
    probes = {r["cell"]: r for r in audit["records"]}
    expected = {
        (cell, i) for cell in probes for i in range(1, 4 if cell == "E2/easy" else 2)
    }
    require(
        len(extra["pairs"]) == len(expected) == 7 and len(rows) == 14, "fresh starts"
    )
    index = {}
    for row in rows:
        cell, build, sample = row["cell"], row["build"], row["sample"]
        require(build in ("historical", "r3") and (cell, sample) in expected, cell)
        ref = probes[cell]
        label = "measured" if build == "historical" else "current"
        require(row["instance_id"] == ref["instance_id"], cell)
        require(
            row["source_task_checksum"]
            == row["task_checksum"]
            == task_info[cell][build]["checksum"],
            cell,
        )
        require(row["same_gpu"] and row["unchanged_state"], cell)
        require(
            row["matches_motion_spec"]
            == (row["spec_sha256"] == ref[label + "_spec_sha256"]),
            cell,
        )
        require(
            row["matches_motion_state"]
            == (row["state_sha256"] == ref[label + "_state_sha256"]),
            cell,
        )
        require(
            row["ticks"] == 4
            and row["valid"] is True
            and row["termination"] == "policy_stop",
            cell,
        )
        require(set(row["cameras"]) == {"head", "left_wrist", "right_wrist"}, cell)
        require(
            all(0 <= v["repeat_mae_32x24"] <= 255 for v in row["cameras"].values()),
            cell,
        )
        if build == "r3":
            cfg = row["execution"]
            require(
                cfg["allow_joints"] is False
                and cfg["physics_ticks_override"] is None
                and cfg["bind_agent_ip"] is True,
                cell,
            )
        harbor_record(files, row["evidence_path"], row, build == "historical")
        index[(cell, sample, build)] = row
    require(len(index) == 14, "duplicate initial checks")
    for pair in extra["pairs"]:
        cell, i = pair["cell"], pair["sample"]
        expected.remove((cell, i))
        x, y = (index[(cell, i, k)] for k in ("historical", "r3"))
        first, second = x["spec_field_sha256"], y["spec_field_sha256"]
        changed = sorted(
            k for k in first.keys() | second.keys() if first.get(k) != second.get(k)
        )
        require(changed == pair["changed_spec_fields"], cell)
        require(
            changed == ["devices"]
            and x["spec_without_devices_sha256"] == y["spec_without_devices_sha256"],
            cell,
        )
        require(x["state_sha256"] == y["state_sha256"], cell)
        errors = pair["first_rgb_mae_32x24"]
        require(
            set(errors) == set(x["cameras"])
            and all(0 <= v <= 255 for v in errors.values()),
            cell,
        )
    require(not expected, "missing initial observations")
    print(
        "Verified 14 initial observations, device field hashes and no-action outcomes."
    )


def failed_controls(files, folder):
    ledger = read(folder / "infrastructure.json")
    for row in ledger:
        require(row["has_outcome"] is False and "score" not in row, "startup ledger")
        if "evidence_path" not in row:
            continue
        base = row["evidence_path"]
        job = record(files, base + "/job/result.json", row["job_sha256"])
        trial = record(files, base + "/trial/result.json", row["public_trial_sha256"])
        require(
            job["n_total_trials"] == 1 and job["stats"]["n_errored_trials"] == 1, base
        )
        require(
            trial["verifier_result"] is None and trial["reward_valid"] is False, base
        )
        for key in (
            "started_at",
            "finished_at",
            "verifier_environment_mode",
            "exception_info",
            "reward_valid",
        ):
            require(row[key] == trial[key], base)
        require(trial["exception_info"]["exception_type"] == row["exception"], base)
        require(row["result_sha256"] == row["raw_trial_sha256"], base)
        require(
            datetime.fromisoformat(row["started_at"])
            <= datetime.fromisoformat(row["finished_at"]),
            base,
        )
    print(f"Verified {len(ledger)} unscored startup records.")


def verify_controls(folder, rows):
    files = archive(folder / "receipts.zip")
    for t in rows:
        harbor_record(files, t["evidence_path"], t)
    for pair in read(folder / "sdk.json")["pairs"]:
        for side in ("standalone", "harbor"):
            t = dict(
                pair[side], instance_id=pair["instance_id"], execution=pair["execution"]
            )
            check = simulator if side == "standalone" else harbor_record
            check(files, t["evidence_path"], t)

    sdk = read(folder / "sdk.json")
    comparison = sdk["build_comparison"]["records"]
    matched = {p["cell"]: p for p in sdk["pairs"]}
    require(
        len(comparison) == 5 and {t["cell"] for t in comparison} == set(matched),
        "build coverage",
    )
    tasks = read(folder.parent / "results_collection" / "compatibility.json")["tasks"]
    for row in comparison:
        cell = row["cell"]
        pair = matched[cell]
        require(
            row["rows_sha256"] == pair["rows_sha256"] and row["same_gpu"] is True, cell
        )
        require(
            row["initial_state_equal"]
            and row["measured_state_sha256"] == row["current_state_sha256"],
            cell,
        )
        require(
            row["public_spec_equal"]
            == (row["measured_spec_sha256"] == row["current_spec_sha256"]),
            cell,
        )
        require(
            row["source_task_checksum"]
            == row["task_checksum"]
            == tasks[cell]["historical"]["checksum"],
            cell,
        )
        require(row["instance_id"] == pair["instance_id"], cell)
        for key in ("score", "ticks", "termination", "physics_ticks", "reward"):
            require(row[key] == pair["harbor"][key], f"{cell}: cross-build {key}")
        harbor_record(files, row["evidence_path"], row, True)
    print(
        "Verified five fixed-action comparisons on the measured and current Harbor builds."
    )
    initial_conditions(files, sdk["build_comparison"], tasks)
    failed_controls(files, folder)
    require(not files, "unexpected control records")
    print("Verified job summaries, trial fields, outcomes, grades and rewards.")


def sensitivity(report, entries):
    reported = report["sensitivity"]
    for side, records in entries.items():
        for check, block in ((False, "scored_receipts"), (True, "check_receipts")):
            groups = {}
            for (j, _), t in records.items():
                if (j == 0) == check:
                    groups.setdefault(t["returned_models"][0], []).append(t["score"])
            require(set(groups) == set(reported[block][side]), side)
            for label, values in groups.items():
                want = reported[block][side][label]
                require(want["n"] == len(values), label)
                equal(want["mean"], statistics.mean(values), label)
    matched = sum(
        t["returned_models"] == entries["harbor"][key]["returned_models"]
        for key, t in entries["original"].items()
        if key[0]
    )
    require(
        matched == reported["matching_response_ids_in_scored_pairs"], "response counts"
    )
    for label, first, end in (
        ("all", 0, 6),
        ("repetitions_1_3", 0, 3),
        ("repetitions_4_6", 3, 6),
    ):
        target = reported["groups"][label]
        for side in entries:
            values = report["sides"][side]["runs"][first:end]
            avg = statistics.mean(values)
            sem = statistics.stdev(values) / math.sqrt(len(values))
            equal(avg, target[side]["mean"], label)
            equal(sem, target[side]["sample_sem"], label)
            require(target[side]["range"] == [min(values), max(values)], label)
            for a, b in zip(
                target[side]["sem_interval"], [avg - sem, avg + sem], strict=True
            ):
                equal(a, b, label)
        for col, key in (("range", "raw_overlap"), ("sem_interval", "sem_overlap")):
            x, y = target["original"][col], target["harbor"][col]
            lo, hi = max(x[0], y[0]), min(x[1], y[1])
            require(target[key] == ([lo, hi] if lo <= hi else None), label)
    diff = [
        x["score"] - entries["harbor"][k]["score"]
        for k, x in entries["original"].items()
        if k[0]
    ]
    record_diff = reported["paired_differences"]
    require(
        len(diff) == record_diff["n"] == 30
        and record_diff["range"] == [min(diff), max(diff)],
        "pair count",
    )
    equal(statistics.mean(diff), record_diff["mean"], "paired difference")
    equal(statistics.stdev(diff), record_diff["sd"], "paired SD")
    equal(
        statistics.stdev(diff) / math.sqrt(len(diff)),
        record_diff["sample_sem"],
        "paired SEM",
    )


def compatibility(root, harbor, dataset, adapter):
    audit = read(root / "results_collection" / "compatibility.json")
    summary = read(root / "results_collection" / "summary.json")
    oracle = {x["cell"]: x for x in read(root / "oracle" / "trials.json")}
    cfg = read(Path(__file__).with_name("runner.json"))
    require(
        audit["images"]["simulator"][0] == summary["measured_images"]["sim"],
        "measured image",
    )
    require(audit["images"]["simulator"][-1] == cfg["images"]["sim"], "control image")
    require(summary["rerun_images"] == cfg["images"], "control images")
    require(
        audit["clock"]["settings_sha256"] == cfg["settings_sha256"], "clock settings"
    )
    require(
        audit["images"]["clients"][0] == summary["measured_images"]["client"],
        "measured client",
    )
    require(audit["images"]["clients"][-1] == cfg["images"]["client"], "control client")
    conversion = audit["reward_conversion"]
    for key, tag in (("original_sha256", "historical"), ("submitted_sha256", "r3")):
        require(
            {item[tag]["files"]["tests/grade.py"] for item in audit["tasks"].values()}
            == {conversion[key]},
            "grader checksums",
        )
    require(
        conversion["model_harbor"]
        == {"records": 35, "original_grader_matches": 35, "submitted_no_reward": 35}
        and conversion["controls"]
        == {
            "records": 182,
            "original_grader_matches": 182,
            "submitted_grader_matches": 182,
        },
        "grader comparison",
    )
    launch = audit["command_construction"]
    require(
        launch["job_config_sha256"] == digest(root / "config.yaml")
        and launch["harbor"] == "0.28.0"
        and launch["settings_match"] is True
        and launch["settings_flag"] is True
        and launch["append_system_prompt_match"] is True
        and launch["hooks"] == ["PostToolUse", "PreToolUse", "SessionStart"]
        and launch["allowed_tools"] == "Bash,Read,Write,Edit"
        and launch["disallowed_tools"] == "Agent,Task,WebSearch,WebFetch"
        and launch["max_turns"] == 150
        and launch["max_thinking_tokens"] == 1024,
        "Harbor command-construction check",
    )
    for row in audit["clock"]["cases"]:
        require(
            row["pre_tool_deny"] == (row["simulated_elapsed_seconds"] >= 1500),
            "deadline",
        )
        require(
            row["post_tool_reminder"] == (row["simulated_elapsed_seconds"] >= 900),
            "reminder",
        )
    for t in harbor.values():
        cell = t["cell"]
        item = audit["tasks"][cell]
        old, new = item["historical"], item["r3"]
        require(t["source_task_checksum"] == old["checksum"], cell)
        require(
            all(payload_digest(r["files"]) == r["digest"] for r in (old, new)), cell
        )
        require(
            oracle[cell]["task_digest"] == new["digest"]
            and oracle[cell]["task_checksum"] == new["checksum"],
            cell,
        )
        require(
            audit["inputs"]["instances"][cell]["runtime_spec_sha256"]
            == t["runtime_spec_sha256"],
            cell,
        )
        changes = sorted(
            k
            for k in old["files"].keys() | new["files"].keys()
            if old["files"].get(k) != new["files"].get(k)
        )
        require(changes == item["changed_files"], cell)
    components = audit["client_dependency_check"]
    wheels = components["wheel_contents"]
    require(
        wheels["measured_and_current"] == wheels["clean_build"]
        and set(wheels["clean_build"]) == set(components["locked_client_packages"]),
        "client wheels",
    )
    require(
        summary["agent"] == "claude-code@" + components["claude_code"], "client CLI"
    )
    if adapter:
        package = adapter / "src" / "mind2act"
        docker = package / "runtime" / "docker" / "client"
        requirements = docker / "requirements.lock"
        require(
            digest(requirements) == components["requirements_sha256"],
            "client requirements",
        )
        source = (docker / "Dockerfile").read_text(encoding="utf8")
        require(
            components["python_image"] in source
            and "@anthropic-ai/claude-code@" + components["claude_code"] in source,
            "client image inputs",
        )
        pins = dict(
            line.split()[0].split("==", 1)
            for line in requirements.read_text(encoding="utf8").splitlines()
            if "==" in line and not line.startswith(" ")
        )
        require(pins == components["locked_client_packages"], "client package versions")
        lock = read(package / "sources.lock.json")
        require(
            digest(package / "evaluator-files.json")
            == audit["inputs"]["evaluator_manifest_sha256"],
            "evaluator",
        )
        require(lock["evaluator"]["sha256"] == audit["inputs"]["wheel_sha256"], "wheel")
        for name, row in audit["images"]["files"].items():
            require(
                digest(package / "runtime" / name)
                == row["r3_sha256"]
                == lock["http_runtime"]["inventory"][name],
                name,
            )
    if dataset:
        for cell, item in audit["tasks"].items():
            folder = dataset / "mind2act" / oracle[cell]["task_name"].split("/")[1]
            files = {
                p.relative_to(folder).as_posix(): digest(p)
                for p in folder.rglob("*")
                if p.is_file()
            }
            require(files == item["r3"]["files"], cell)
    print("Verified the link between the five measured and submitted task definitions.")


def check_inputs(root, adapter, inputs):
    """Check the two small public archives without installing or extracting them."""
    package = adapter / "src" / "mind2act"
    pins = read(package / "sources.lock.json")
    evaluator = pins["evaluator"]
    wheel = inputs / Path(evaluator["url"]).name
    require(digest(wheel) == evaluator["sha256"], "evaluator wheel digest")
    with zipfile.ZipFile(wheel) as z:
        require(z.testzip() is None, "wheel CRC")
        require(
            z.read("mind2act_eval/SOURCE_COMMIT").decode().strip()
            == evaluator["code_commit"],
            "upstream commit",
        )
        files = {
            f"code/{name}": hashlib.sha256(z.read(name)).hexdigest()
            for name in z.namelist()
            if name.startswith("mind2act_eval/") and not name.endswith("/")
        }
        require(files == read(package / "evaluator-files.json"), "wheel contents")
    actions = pins["oracles"]
    archive = inputs / actions["archive"]
    require(digest(archive) == actions["archive_sha256"], "oracle archive digest")
    trials = {t["cell"]: t for t in read(root / "oracle" / "trials.json")}
    with zipfile.ZipFile(archive) as z:
        manifest = z.read("manifest.json")
        require(
            hashlib.sha256(manifest).hexdigest() == actions["manifest_sha256"],
            "oracle manifest",
        )
        entries = json.loads(manifest)["entries"]
        require(
            {r["cell"] for r in entries} == trials.keys()
            and len(entries) == len(trials) == 90,
            "oracle coverage",
        )
        for entry in entries:
            t = trials[entry["cell"]]
            require(
                all(
                    t[key] == entry[key]
                    for key in ("instance_id", "recorded_ticks", "trajectory_kind")
                )
                and t["rows_sha256"]
                == entry["rows_sha256"]
                == hashlib.sha256(z.read(entry["rows_path"])).hexdigest(),
                entry["cell"],
            )
    print(f"Verified {len(files)} evaluator files and 90 archived action sequences.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "evidence",
        type=Path,
        help="Path to adapters/mind2act in the evidence repository",
    )
    p.add_argument(
        "--datasets", type=Path, help="Path to datasets/ in the tasks repository"
    )
    p.add_argument(
        "--adapter",
        type=Path,
        help="Path to the adapter directory containing sources and pyproject.toml",
    )
    p.add_argument(
        "--inputs",
        type=Path,
        help="Directory with the evaluator wheel and oracle ZIP, requires --adapter",
    )
    args = p.parse_args()
    if args.inputs and not args.adapter:
        p.error("--inputs requires --adapter")
    harbor = compare(args.evidence)
    controls(args.evidence, harbor, args.datasets)
    device_controls(args.evidence, harbor)
    compatibility(args.evidence, harbor, args.datasets, args.adapter)
    if args.inputs:
        check_inputs(args.evidence, args.adapter, args.inputs)


if __name__ == "__main__":
    main()
