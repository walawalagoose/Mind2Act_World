"""Offline verification of the Mind2Act World calibration, oracle and control receipts."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import tomllib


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
    require(digest(root / "config.yaml") == digest(Path(__file__).with_name("config.yaml")), "agent config")
    results = root / "results_collection"
    report = read(results / "summary.json")
    items = {t["cell"]: t for t in cfg["selection"]}
    cells = set(items)
    require(cells == set(report["instances"]) and len(cells) == 5, "sample")
    entries = {}
    bounds = {}
    costs = 0
    ids = set()
    for side in ("original", "harbor"):
        trials = read(root / (side + "_parity") / "trials.json")
        require(len(trials) == 35, "expected a paired check and six repetitions for each of five instances")
        by_key = {}
        usage = Counter()
        for t in trials:
            i = t["id"]
            key = (t["repetition"], t["cell"])
            require(i not in ids and key not in by_key and key[0] in range(7) and key[1] in cells, i)
            ids.add(i)
            by_key[key] = t
            select = items[key[1]]
            require([t["batch"], t["source_round"]] == report["source_batches"][key[1]][key[0]], i)
            require(t["phase"] == ("check" if key[0] == 0 else "scored"), i)
            require(t["side"] == side and t["valid"] is True and 0 <= t["score"] <= 100, i)
            require(t["agent"] == report["agent"] and t["model"] == cfg["requested_model"], i)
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
            require(t["runner_settings"] == {"oracle_enabled": False, "physics_override": False}, i)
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
            "returned_models",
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
    names = Counter(
        t["returned_models"][0] for t in trials if t["side"] == "harbor" and t["phase"] == "scored"
    )
    require(names == Counter(report["served_pairs"]), "responses per deployment")
    for field in ("tools_sha256", "system_sha256", "decoding", "model"):
        require(len({json.dumps(t[field], sort_keys=True) for t in trials}) == 1, field)
    for side, records in entries.items():
        for cell in cells:
            ordered = [records[(i, cell)] for i in range(7)]
            require(len({(t["batch"], t["source_round"]) for t in ordered}) == 7, cell)
            require(len({t["physics_ticks"] for t in ordered}) == 1, cell)
            for earlier, later in zip(ordered, ordered[1:]):
                require(
                    datetime.fromisoformat(earlier["ended_at"])
                    <= datetime.fromisoformat(later["started_at"]),
                    f"chronology {side} {cell}",
                )
    for batch in {t["batch"] for t in trials}:
        part = [t for t in trials if t["batch"] == batch]
        stages = sorted({t["source_round"] for t in part})
        for a, b in zip(stages, stages[1:]):
            end = max(datetime.fromisoformat(t["ended_at"]) for t in part if t["source_round"] == a)
            start = min(datetime.fromisoformat(t["started_at"]) for t in part if t["source_round"] == b)
            require(end <= start, f"stage order in batch {batch}")
    failures = read(results / "infrastructure.json")
    for t in failures:
        require(t["id"] not in ids and t["replacement"] in ids and "score" not in t, "failure ledger")
        costs += usd(t["usage"])
    equal(costs, report["estimated_total_usd"], "total cost")
    lo = max(r[0] for r in bounds.values())
    hi = min(r[1] for r in bounds.values())
    require([lo, hi] == report["range_intersection"], "intersection")
    print(f"Observed overlap: {lo <= hi}. Reference cost: {costs:.5f} USD including failed attempts.")
    print("Harbor sessions with clock reminders:", sum(t["clock_notice"] for t in entries["harbor"].values()))
    return entries["harbor"]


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
            require(t["kind"] == kind and t["valid"] is True and t["reward_valid"] is True, c)
            require(t["verifier_environment_mode"] == "separate", c)
            require(
                all(t[k] == ref[k] for k in ("task_digest", "task_checksum", "instance_id", "physics_ticks")),
                c,
            )
            require(0 <= t["score"] <= 100 and 0 <= t["ticks"] <= t["physics_ticks"], c)
            equal(t["reward"] * 100, t["score"], c)
            cfg = t["execution"]
            require(cfg["bind_agent_ip"] is True and cfg["allow_joints"] is (kind == "oracle"), c)
            require(cfg["physics_ticks_override"] is None, c)
            require(cfg["effective_physics_ticks"] == cfg["task_physics_ticks"] == t["physics_ticks"], c)
            if kind == "oracle":
                equal(t["score"], 100, c)
    require(
        timeout["exception"] == "AgentTimeoutError" and timeout["termination"] == "policy_stop",
        "timeout control",
    )
    for t in harbor.values():
        ref = index[t["cell"]]
        require(
            ref["instance_id"] == t["instance_id"] and ref["physics_ticks"] == t["physics_ticks"], t["id"]
        )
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
        for t in oracle:
            require(a[t["task_name"]] == t["task_digest"], t["cell"])
            task = full / t["task_name"].split("/")[1]
            require(digest(task / "solution/rows.json") == t["rows_sha256"], t["cell"])
        for cell in {x["cell"] for x in harbor.values()}:
            task = index[cell]["task_name"]
            require(b[task] == a[task], cell)

            def hashes(base):
                d = base / task.split("/")[1]
                return {p.relative_to(d): digest(p) for p in d.rglob("*") if p.is_file()}

            require(hashes(full) == hashes(split), cell)
    print("Verified 90 perfect replays, 90 scored nop trials and one valid timeout.")


def device_controls(root, harbor):
    controls = read(root / "oracle" / "sdk.json")
    pairs = controls["pairs"]
    require(
        len(pairs) == 5 and {t["cell"] for t in pairs} == {r["cell"] for r in harbor.values()}, "SDK controls"
    )
    replay = {t["cell"]: t for t in read(root / "oracle" / "trials.json")}
    for row in pairs:
        cell = row["cell"]
        task = replay[cell]
        x, y = row["standalone"], row["harbor"]
        require(row["same_gpu"] and row["initial_state_equal"] and row["public_spec_equal"], cell)
        require(
            x["public_spec_sha256"] == y["public_spec_sha256"]
            and x["initial_state_sha256"] == y["initial_state_sha256"],
            cell,
        )
        require(row["instance_id"] == task["instance_id"] and row["rows_sha256"] == task["rows_sha256"], cell)
        require(
            row["rows"] * 4 == task["recorded_ticks"]
            and sum(row["chunk_lengths"]) == row["rows"]
            and all(0 < t <= 300 for t in row["chunk_lengths"]),
            cell,
        )
        require(
            x["valid"] and y["valid"] and x["termination"] == y["termination"] == task["termination"], cell
        )
        require(x["score"] == y["score"] == task["score"] and x["ticks"] == y["ticks"] == task["ticks"], cell)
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
        require(set(row["camera_checks"]) == {"head", "left_wrist", "right_wrist"}, cell)
        for c, d in row["camera_checks"].items():
            require(d["pixels_equal"] == (x["initial_rgb_sha256"][c] == y["initial_rgb_sha256"][c]), cell)
            require(0 <= d["downsampled_mae_0_255"] <= 255, cell)
        require(
            row["max_abs_initial_joint_and_gripper_error"] == 0
            and len(row["max_abs_joint_and_gripper_error_per_chunk"]) == len(row["chunk_lengths"]),
            cell,
        )
    print("Verified five matched SDK controls on the ordinary trajectory endpoint.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path, help="Path to adapters/mind2act in the evidence repository")
    p.add_argument("--datasets", type=Path, help="Path to datasets/ in the tasks repository")
    args = p.parse_args()
    harbor = compare(args.evidence)
    controls(args.evidence, harbor, args.datasets)
    device_controls(args.evidence, harbor)


if __name__ == "__main__":
    main()
