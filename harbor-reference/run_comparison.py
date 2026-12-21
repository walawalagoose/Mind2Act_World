"""Compare the standalone public Mind2Act simulator and Harbor, one isolated trial per invocation."""

from pathlib import Path
import argparse
import getpass
import hashlib
import json
import math
import os
import re
import secrets
import subprocess
import time
import tomllib
import sys
import yaml

from relay import Gateway

P = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


cfg = yaml.safe_load((P / "config.yaml").read_text())
agent = cfg["agents"][0]
recipe = read(P / "runner.json")
deployment = read(P / "deployment.json")
imgs = deployment["images"]
sidecar = recipe["sidecar"]
CLI_FLAGS = recipe["cli_flags"]
model = recipe["requested_model"]
simenv = recipe["sim_env"]
base_url = agent["base_url"]
limit = agent["override_timeout_sec"]
output = str(recipe["max_output_tokens"])
thinking = agent["kwargs"]["max_thinking_tokens"]


def host_config(gpu):
    return dict(
        services=dict(
            simulator=dict(
                shm_size="4gb",
                volumes=[dict(type="bind", source=str(DATA), target="/data", read_only=True)],
                deploy=dict(
                    resources=dict(
                        reservations=dict(
                            devices=[dict(driver="nvidia", device_ids=[str(gpu)], capabilities=["gpu"])]
                        )
                    )
                ),
            ),
            main=dict(cap_drop=["ALL"], security_opt=["no-new-privileges:true"]),
        )
    )


def prepare(item):
    folders = [
        p.parent
        for p in TASKS.glob("*/task.toml")
        if tomllib.loads(p.read_text())["metadata"]["instance_id"] == item["instance_id"]
    ]
    require(len(folders) == 1, "expected one generated task")
    task = folders[0]
    require(task.resolve().parent == TASKS, "invalid task root")
    rows = [r for r in read(DATA / "INSTANCE-MAP.json") if r["instance_id"] == item["instance_id"]]
    require(len(rows) == 1, "ambiguous instance")
    row = rows[0]
    require(row["task"] + "/" + row["difficulty"] == item["cell"], "wrong cell")
    row = dict(row, spec=row.get("runtime_spec", row["spec"]))
    spec = DATA / row["spec"]
    require(spec.resolve().is_relative_to(DATA) and sha(spec) == item["runtime_spec_sha256"], "layout drift")
    text = read(spec)["config"]["instruction"].strip()
    t = RUNTIME / "harbor/template/instruction.md"
    require(sha(t) == recipe["template"], "unexpected instruction template")
    prompt = t.read_text().replace("{{INSTRUCTION}}", text)
    require(prompt == (task / "instruction.md").read_text(), "task instruction drift")
    require(
        hashlib.sha256(prompt.encode()).hexdigest() == recipe["prompt_hashes"][item["cell"]], "prompt drift"
    )
    require(sha(task / "environment/gost.yaml") == sha(P / "gost.yaml"), "egress policy drift")
    compose = (task / "environment/docker-compose.yaml").read_text()
    require(
        all("M2A_" + k.upper() + ": /data/" + row[k] + "\n" in compose for k in ("spec", "asset_root")),
        "mount disagreement",
    )
    opts = yaml.safe_load(compose)["services"]["simulator"]["environment"]
    verifier = tomllib.loads((task / "task.toml").read_text())["verifier"]
    require(verifier["env"]["ROBOT_EXPECT_JOINTS"] == "0", "unsafe verifier authorization")
    require(opts["M2A_ALLOW_JOINTS"] == "0" and opts["M2A_PHYSICS_TICKS"] == "", "unsafe replay controls")
    require(
        yaml.safe_load(compose)["services"]["simulator"]["image"] == imgs["sim"]["tag"],
        "simulator image drift",
    )
    require(
        tomllib.loads((task / "task.toml").read_text())["environment"]["docker_image"]
        == imgs["client"]["tag"],
        "client image drift",
    )
    settings = (json.dumps(agent["kwargs"]["config"], indent=2, ensure_ascii=False) + "\n").encode()
    require(hashlib.sha256(settings).hexdigest() == recipe["settings_sha256"], "clock settings drift")
    return dict(row=row, prompt=prompt, task=task, checksum=deployment["checksums"][item["cell"]])


def docker(*args, timeout=70, env=None, check=True):
    q = subprocess.run(
        ["docker", *args], env=env, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    if check and q.returncode:
        txt = q.stderr.decode(errors="replace")
        kind = next(
            (
                i
                for i in [
                    "No such container",
                    "not running",
                    "network",
                    "permission denied",
                    "no space left",
                    "not found",
                    "mount",
                    "address already in use",
                    "conflict",
                    "unhealthy",
                    "timed out",
                    "no available",
                    "not supported",
                ]
                if i.lower() in txt.lower()
            ),
            "other",
        )
        raise RuntimeError("docker " + args[0] + " " + kind + " exit " + str(q.returncode))
    return q.stdout.decode(errors="replace").strip()


def inspect(name):
    return json.loads(docker("inspect", name))[0]


def setup_gateway(out, ctx, net, cred, secret):
    gateway = json.loads(docker("network", "inspect", net))[0]
    require(gateway["Internal"], "network not internal")
    ip = gateway["IPAM"]["Config"][0]["Gateway"]
    srv = Gateway(ip, cred, secret, model, ctx["prompt"], out)
    return ip, srv


def native(out, ctx, gpu, net, ip, cred, token):
    # Start the standalone simulator directly, independent of the generated Harbor task environment.
    sid = net + "-sim"
    proxy = net + "-egress"
    client = net + "-client"
    created = []
    security = ["--cap-drop=ALL", "--security-opt=no-new-privileges:true"]
    host = host_config(gpu)
    spec = ctx["row"]
    env = {**os.environ, "M2A_TOKEN": token, "ROBOT_DEVICE_TOKEN": token, "ANTHROPIC_AUTH_TOKEN": cred}
    env_flags = lambda o: sum((["-e", k + "=" + v] for k, v in o.items()), [])

    def start(name, extra):
        docker(
            "run",
            "-d",
            "--pull=never",
            "--name",
            name,
            "--label",
            "mind2act.parity=" + net,
            *extra,
            env=env,
            timeout=130
        )
        created.append(name)

    try:
        # Keep the simulator on an internal-only network. Only the restricted egress service has a second internal NIC.
        simnet = net + "-simnet"
        docker("network", "create", "--internal", simnet)
        vols = []
        for v in host["services"]["simulator"]["volumes"]:
            if v["target"] == "/data" or ("/data/" + spec["spec"]).startswith(v["target"] + "/"):
                vols += [
                    "--mount",
                    "type=bind,source=" + v["source"] + ",target=" + v["target"] + ",readonly",
                ]
        start(
            sid,
            [
                "--network",
                simnet,
                "--network-alias",
                "simulator",
                *security,
                "--gpus",
                "device=" + str(gpu),
                "--shm-size=4g",
                *vols,
                "-e",
                "M2A_TOKEN",
                *env_flags(simenv),
                "-e",
                "M2A_SPEC=/data/" + spec["spec"],
                "-e",
                "M2A_ASSET_ROOT=/data/" + spec["asset_root"],
                "--entrypoint",
                "bash",
                imgs["sim"]["tag"],
                "/opt/m2a/bin/run.sh",
            ],
        )
        start(
            proxy,
            [
                "--network",
                simnet,
                "--init",
                "--cap-add",
                "NET_ADMIN",
                "--cap-add",
                "NET_RAW",
                "--add-host",
                "model-gateway:" + ip,
                "-e",
                "EGRESS_CONTROL_INITIAL_NETWORK_MODE=allowlist",
                "-e",
                "EGRESS_CONTROL_INITIAL_ALLOWED_HOSTS=simulator model-gateway",
                "--mount",
                "type=bind,source=" + str(P / "gost.yaml") + ",target=/opt/egress-sidecar/gost.yaml,readonly",
                "--entrypoint",
                "/opt/egress-sidecar/entrypoint.sh",
                sidecar,
            ],
        )
        docker("network", "connect", net, proxy)
        for _ in range(35):
            if (
                docker(
                    "exec",
                    proxy,
                    "sh",
                    "-c",
                    "test -f /tmp/harbor-docker-egress-control-sidecar.ready && echo ready",
                    check=False,
                )
                == "ready"
            ):
                break
            time.sleep(1)
        else:
            raise RuntimeError("native egress readiness")
        start(
            client,
            [
                "--network",
                "container:" + proxy,
                *security,
                "-e",
                "ROBOT_DEVICE_TOKEN",
                "-e",
                "ROBOT_DEVICE_URL=http://simulator:8765",
                "-e",
                "OPENBLAS_NUM_THREADS=1",
                "-e",
                "OMP_NUM_THREADS=1",
                "-e",
                "MKL_NUM_THREADS=1",
                "--entrypoint",
                "sleep",
                imgs["client"]["tag"],
                "infinity",
            ],
        )
        detail = inspect(client)
        cfg = detail["HostConfig"]
        require(
            not cfg["Privileged"]
            and not cfg["DeviceRequests"]
            and "ALL" in cfg["CapDrop"]
            and not detail["Mounts"],
            "native isolation",
        )
        require("no-new-privileges:true" in cfg["SecurityOpt"], "privileges")
        require(
            all(not m["RW"] for m in inspect(sid)["Mounts"] if m["Destination"].startswith("/data")),
            "native read-only mount",
        )
        require(
            json.loads(docker("network", "inspect", simnet))[0]["Internal"]
            and len(inspect(sid)["NetworkSettings"]["Networks"]) == 1,
            "native internal networking",
        )
        docker(
            "exec",
            client,
            "python3",
            "-c",
            """import os,glob
assert all(not os.path.lexists(p) for p in ['/solution','/data','/runs','/tests','/var/run/docker.sock'])
assert not glob.glob('/dev/nvidia*')
assert int(next(l.split(':',1)[1].strip() for l in open('/proc/self/status') if l.startswith('CapEff:')),16)==0""",
        )
        write(
            out / "live-main-isolation.json",
            dict(
                status="passed",
                simulator_networks_internal=True,
                simulator_public_data_read_only=True,
                unprivileged_caps=True,
                no_client_mounts=True,
                no_gpu=True,
            ),
        )
        deadline = time.monotonic() + 930
        while time.monotonic() < deadline:
            ans = docker(
                "exec",
                client,
                "curl",
                "-fsS",
                "-m",
                "5",
                "-o",
                "/dev/null",
                "-w",
                "%{http_code}",
                "http://simulator:8765/healthz",
                check=False,
            )
            if ans == "200":
                break
            if not inspect(sid)["State"]["Running"]:
                raise RuntimeError("native simulator launch")
            time.sleep(5)
        else:
            raise RuntimeError("native simulator not ready")
        cli_env = dict(
            ANTHROPIC_MODEL=model,
            ANTHROPIC_API_KEY="",
            ANTHROPIC_BASE_URL=base_url,
            CLAUDE_CODE_OAUTH_TOKEN="",
            CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
            IS_SANDBOX="1",
            CLAUDE_CONFIG_DIR="/logs/agent/sessions",
            MAX_THINKING_TOKENS=str(thinking),
            CLAUDE_CODE_MAX_OUTPUT_TOKENS=output,
            CLAUDE_CODE_SUBAGENT_MODEL=model,
        )
        for tier in ["OPUS", "SONNET", "HAIKU", "FABLE"]:
            cli_env["ANTHROPIC_DEFAULT_" + tier + "_MODEL"] = model
        docker(
            "exec",
            client,
            "mkdir",
            "-p",
            *[
                "/logs/agent/sessions/" + p
                for p in ["debug", "projects/-app", "shell-snapshots", "statsig", "todos", "skills"]
            ]
        )
        settings_file = "/tmp/claude-code-settings/settings.json"
        docker(
            "exec",
            client,
            "python3",
            "-I",
            "-c",
            "from pathlib import Path;import sys;p=Path(sys.argv[1]);p.parent.mkdir(exist_ok=True);p.write_text(sys.argv[2])",
            settings_file,
            json.dumps(agent["kwargs"]["config"], indent=2),
        )
        args = [
            "docker",
            "exec",
            "-i",
            "-w",
            "/app",
            "-e",
            "ANTHROPIC_AUTH_TOKEN",
            *env_flags(cli_env),
            client,
            "claude",
            "--verbose",
            "--output-format=stream-json",
            *CLI_FLAGS,
            "--print",
        ]
        stream = out / "native-stream.jsonl"
        exit_code = None
        try:
            with stream.open("wb") as f:
                run = subprocess.run(
                    args,
                    input=ctx["prompt"].encode(),
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    timeout=limit,
                )
                exit_code = run.returncode
        except subprocess.TimeoutExpired:
            # Stopping docker exec alone can leave the CLI alive inside the container.
            docker("pause", client, check=False)
        # Preserve the CLI end condition without recording model prose in the results.
        end = {}
        with stream.open("rb") as f:
            for line in f:
                if not line.startswith(b"{"):
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if msg.get("type") == "result":
                    end = {k: msg.get(k) for k in ["subtype", "is_error", "num_turns", "duration_ms"]}
        if exit_code is None:
            end["subtype"] = "AgentTimeoutError"
        write(out / "native-exit.json", dict(code=exit_code, **end))
        # Let the public simulator finalize while it is still alive. Sending a
        # signal first can interrupt the evaluator before the atomic write.
        finish = (
            "if [[ ! -e /runs/finalized ]]; then touch /runs/finalize.request; fi; "
            "for ((j=0; j<150; j++)); do "
            "if [[ -f /runs/finalized && -s /runs/outcome.json ]]; then exit 0; fi; "
            "sleep 2; done; exit 2"
        )
        docker("exec", sid, "bash", "-c", finish, timeout=325)
        runs = out / "simulation"
        runs.mkdir()
        docker("cp", sid + ":/runs/outcome.json", str(runs / "outcome.json"))
        docker("kill", "--signal=USR1", sid, check=False)
        docker("wait", sid, timeout=335, check=False)
        return (
            runs,
            None,
            dict(
                cli_end=end.get("subtype"),
                cli_turns=end.get("num_turns"),
                exit_code=exit_code,
                separate_verifier=False,
            ),
        )
    finally:
        for name in reversed(created):
            if inspect(name)["Config"]["Labels"].get("mind2act.parity") == net:
                docker("rm", "-f", name, check=False)
        docker("network", "rm", simnet, check=False)


def harbor(out, ctx, gpu, net, ip, cred, token):
    home = out / "host"
    home.mkdir()
    # The task owns the simulator mount and device reservation.
    host = {"services": {"main": {"cap_drop": ["ALL"], "security_opt": ["no-new-privileges:true"]}}}
    host["networks"] = {"default": {"internal": True}, "model-api-egress": {"external": True, "name": net}}
    host["services"]["harbor-docker-egress-control-sidecar"] = {
        "networks": ["default", "model-api-egress"],
        "extra_hosts": {"model-gateway": ip},
    }
    write(out / "host.yaml", host)
    trial = dict(cfg)
    trial.pop("datasets")
    trial.update(
        tasks=[dict(path=str(ctx["task"]))],
        job_name="trial",
        jobs_dir=str(out / "jobs"),
        environment=dict(type="docker", delete=True, extra_docker_compose=[str(out / "host.yaml")]),
    )
    write(out / "job.yaml", trial)
    env = dict(
        PATH=os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        HOME=str(home),
        LANG="C.UTF-8",
        XDG_CACHE_HOME=str(home / ".cache"),
        XDG_CONFIG_HOME=str(home / ".config"),
        DOCKER_CONFIG=str(home / "docker"),
        M2A_TOKEN=token,
        M2A_DATA_VOLUME=os.environ["M2A_DATA_VOLUME"],
        M2A_GPU_ID=str(gpu),
        M2A_ALLOW_JOINTS="0",
        M2A_ORACLE_PHYSICS_TICKS="",
        DEEPSEEK_API_KEY=cred,
        CLAUDE_CODE_MAX_OUTPUT_TOKENS=output,
        LITELLM_LOCAL_MODEL_COST_MAP="True",
    )
    with (out / "harbor.log").open("wb") as log:
        subprocess.run(
            ["harbor", "run", "--yes", "-c", str(out / "job.yaml")],
            cwd=out,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=limit + 1250,
        )
    (result,) = (out / "jobs/trial").glob("*/result.json")
    r = read(result)
    # Harbor can report AgentTimeoutError and a valid end-state score in the same trial.
    require(r["reward_valid"] and r["verifier_environment_mode"] == "separate", "missing valid Harbor reward")
    require(r["task_checksum"] == ctx["checksum"], "task checksum mismatch")
    path = result.parent / "artifacts/simulation"
    g = read(result.parent / "verifier/grade.json")
    require(
        g["expected_joints"] == "0"
        and g["execution"]["allow_joints"] is False
        and g["outcome"] == read(path / "outcome.json")
        and g["reward"] == r["verifier_result"]["rewards"]["reward"],
        "grade mismatch",
    )
    return (
        path,
        g["reward"],
        dict(separate_verifier=True, cli_end=(r.get("exception_info") or {}).get("exception_type")),
    )


def main():
    global DATA, TASKS, RUNTIME
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "tasks", "runtime"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="verify public manifests and instructions only")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--side", choices=["original", "harbor"])
    parser.add_argument("--cell", choices=[i["cell"] for i in recipe["selection"]])
    parser.add_argument("--out", type=Path, help="new output directory, one private trial")
    opts = parser.parse_args()
    DATA = opts.data.resolve(strict=True)
    TASKS = opts.tasks.resolve(strict=True)
    RUNTIME = opts.runtime.resolve(strict=True)
    if opts.check:
        for item in recipe["selection"]:
            prepare(item)
        print("Matched all five instances and prompt hashes.")
        return
    if not opts.side or not opts.cell or not opts.out or opts.gpu < 0:
        parser.error("set --side, --cell, --out and a valid --gpu")
    if not (DATA / "PUBLIC-SOURCES.json").is_file():
        parser.error("use a complete public package prepared with mind2act-prepare data")
    (item,) = [i for i in recipe["selection"] if i["cell"] == opts.cell]
    ctx = prepare(item)
    dst = opts.out.resolve()
    require(not dst.exists(), "output exists")
    for image in [imgs[k]["tag"] for k in ("client", "sim")] + [sidecar]:
        docker("image", "inspect", image, "--format", "{{.Id}}")
    if opts.side == "harbor":
        volume = os.environ.get("M2A_DATA_VOLUME", "")
        require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]+", volume), "source the prepared host exports")
        info, = json.loads(docker("volume", "inspect", volume))
        require(
            info.get("Driver") == "local"
            and info.get("Options") == {"type": "none", "o": "rbind,ro", "device": str(DATA)},
            "the read-only Docker volume must match --data",
        )
    secret = os.environ.pop("M2A_2077_KEY", None) or getpass.getpass("2077 API key: ")
    require(secret and not any(c.isspace() for c in secret), "missing provider key")
    dst.mkdir(parents=True)
    token, cred = secrets.token_hex(24), secrets.token_hex(24)
    network = "m2a-" + secrets.token_hex(6)
    docker("network", "create", "--internal", network)
    gateway = None
    try:
        ip, gateway = setup_gateway(dst, ctx, network, cred, secret)
        run = native if opts.side == "original" else harbor
        sim, rew, details = run(dst, ctx, opts.gpu, network, ip, cred, token)
        y = read(sim / "outcome.json")
        require(
            y["instance_id"] == item["instance_id"]
            and y["valid"]
            and not y.get("error")
            and 0 <= y["score"] <= 100,
            "invalid simulation",
        )
        if opts.side == "harbor":
            require(math.isclose(100 * rew, y["score"], abs_tol=1e-9), "reward mismatch")
        flags = y["execution"]
        require(
            flags["allow_joints"] is False
            and flags["physics_ticks_override"] is None
            and flags["bind_agent_ip"] is True
            and flags["task_physics_ticks"] == flags["effective_physics_ticks"] == y["physics_ticks"],
            "unexpected simulator execution settings",
        )
        audit = dst / "requests.jsonl"
        events = (
            [json.loads(l) for l in audit.read_text().splitlines() if l.strip()] if audit.is_file() else []
        )
        done = [e for e in events if e.get("finished")]
        ids = sorted({e["returned"] for e in done if e.get("returned")})
        z = dict(
            side=opts.side,
            cell=opts.cell,
            official_score=y["score"],
            reward=rew,
            termination=y["termination"],
            valid=True,
            execution=flags,
            returned_models=ids,
            observed_deployment=(len(ids) == 1 and ids[0] in recipe["observed_models"]),
            task_observed=any(e.get("task_in_request") for e in done),
            clock_notice=any(e.get("clock_reminder") for e in done),
            clock_limit=any(e.get("clock_limit") for e in done),
            **details
        )
        write(dst / "score.json", z)
        print(json.dumps(z))
        if not z["observed_deployment"] or not z["task_observed"]:
            print(
                "Keep the valid score. Flag this trial for protocol review before pooling.", file=sys.stderr
            )
    except Exception as exc:
        write(dst / "failure.json", dict(side=opts.side, cell=opts.cell, exception=type(exc).__name__))
        raise
    finally:
        if gateway:
            gateway.close()
        docker("network", "rm", network, check=False)


if __name__ == "__main__":
    main()
