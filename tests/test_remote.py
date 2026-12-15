"""Clusters over SSH, with an ``ssh`` that runs the commands here."""

import json
import os
import stat
import sys

import pytest

from sweeper.cli import app
from sweeper.remote import Cluster, load_cluster, merge_resources, shell_quote

TOUCH = "{python} -c \"import sys; p = sys.argv[-1].split('=', 1)[1]; open(p, 'w')\""


def _executable(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """A cluster whose ``remote`` directory is mounted here as ``mnt``."""
    remote, home = tmp_path / "remote", tmp_path / "home"
    remote.mkdir()
    home.mkdir()
    (tmp_path / "mnt").symlink_to(remote)
    ssh = _executable(tmp_path / "fake_ssh", '#!/bin/bash\nexec bash -c "${@: -1}"\n')
    config = tmp_path / "config.yaml"
    config.write_text(f"""
default: fake
clusters:
  fake:
    host: login
    ssh: {ssh}
    workdir: {remote}
    prelude: |
      export HOME={home}
      export SCRATCH={remote}
    sweep: {sys.executable} -m sweeper --local
    mounts:
      {tmp_path / "mnt"}: {remote}
    resources:
      account: abc@h100
      setup: module load cuda
      slurm: {{wckey: mine}}
""")
    monkeypatch.setenv("SWEEPER_CONFIG", str(config))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_shell_quote_keeps_variables():
    assert shell_quote('$WORK/a "b"') == '"$WORK/a \\"b\\""'


def test_paths_follow_the_mounts():
    c = Cluster.from_dict("c", {"host": "h", "mounts": {"/m/w": "/l/w", "/m": "/l"}})
    assert c.to_remote("--data=/m/w/a.h5,/m/b") == "--data=/l/w/a.h5,/l/b"
    assert c.to_remote("/m/wx") == "/l/wx"
    assert c.to_remote("/other/m") == "/other/m"
    assert c.to_local("/l/w/x") == "/m/w/x"


def test_merge_resources_and_overrides(tmp_path):
    merged = merge_resources(
        {"account": "a", "setup": "one\ntwo", "slurm": {"wckey": "w", "hint": "h"}},
        {"account": "b", "setup": ["three"], "slurm": {"wckey": "x"}},
    )
    assert merged == {
        "account": "b",
        "setup": ["one", "two", "three"],
        "slurm": {"wckey": "x", "hint": "h"},
    }
    config = tmp_path / "c.json"
    config.write_text(json.dumps({"clusters": {"a": {"host": "h", "workdir": "/w"}}}))
    assert load_cluster(None, config) is None
    assert load_cluster("none", config) is None
    over = load_cluster(None, config, {"name": "a", "workdir": "/v"})
    assert (over.host, over.workdir) == ("h", "/v")
    with pytest.raises(ValueError, match="Unknown cluster 'b'"):
        load_cluster("b", config)
    with pytest.raises(ValueError, match="unknown keys"):
        Cluster.from_dict("x", {"host": "h", "hots": 1})
    with pytest.raises(FileNotFoundError):
        load_cluster("a", tmp_path / "missing.yaml")


def test_remote_dry_run_rewrites_paths(cluster, capfd):
    data = cluster / "mnt" / "data"
    data.mkdir()
    (data / "a.h5").write_text("")
    code = app(
        [
            "--grid",
            f"data=glob({data}/*.h5)",
            "--grid",
            "reg=1,2",
            "--out",
            "mnt/sweep",
            "--dry-run",
            "--program",
            TOUCH,
            "run",
        ]
    )
    text = capfd.readouterr().out
    assert code == 0
    assert "[fake] login:" in text
    assert "2 runs" in text
    assert f"--data={cluster / 'remote' / 'data' / 'a.h5'}" in text
    assert f"--output={cluster / 'remote' / 'sweep'}/000_reg-1" in text
    spec = json.loads(next((cluster / "home").rglob("*.json")).read_text())
    assert spec["resources"]["account"] == "abc@h100"
    assert spec["resources"]["setup"] == ["module load cuda"]
    assert spec["out"] == str(cluster / "remote" / "sweep")


def test_remote_run_then_status(cluster, capsys):
    spec = cluster / "study.yaml"
    spec.write_text(f"program: {json.dumps(TOUCH)}\ncommand: run\n")
    code = app(
        [
            "--spec",
            str(spec),
            "--zip",
            "Nc=20,30",
            "--zip",
            "center.seed=20000,30000",
            "--out",
            "$SCRATCH/dyn",
            "--gpus",
            "0",
        ]
    )
    assert code == 0, capsys.readouterr()
    remote = cluster / "remote" / "dyn"
    assert sorted(p.name for p in remote.iterdir() if p.name[0] == "0") == [
        "000_Nc-20_seed-20000",
        "001_Nc-30_seed-30000",
    ]
    capsys.readouterr()
    assert app(["status", str(cluster / "mnt" / "dyn")]) == 0
    assert "2 DONE" in capsys.readouterr().out
    assert app(["status", str(remote)]) == 0  # a cluster path, through ssh
    assert "2 DONE" in capsys.readouterr().out
    assert app(["status", str(cluster / "nowhere")]) == 1


def test_status_reads_sacct(tmp_path, monkeypatch, capsys):
    out = tmp_path / "sweep"
    out.mkdir()
    (out / "manifest.csv").write_text(
        "index,name,output,log,command\n"
        f"0,a,{out}/a,{out}/logs/a.log,x\n1,b,{out}/b,{out}/logs/b.log,x\n"
    )
    (out / "logs").mkdir()
    (out / "logs" / "b.log").write_text("step 1\nstep 2\n")
    (out / "a").write_text("")
    (out / "sweep.json").write_text(
        json.dumps({"backend": "slurm", "run_jobs": {"a": "7_0", "b": "7_1"}})
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _executable(
        bin_dir / "sacct",
        "#!/bin/bash\necho '7_0|COMPLETED|00:01:00'\n" "echo '7_1|RUNNING|00:02:00'\n",
    )
    _executable(bin_dir / "scancel", f'#!/bin/bash\necho "$@" > {tmp_path}/cancelled\n')
    _executable(bin_dir / "sbatch", "#!/bin/bash\n")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    assert app(["status", str(out), "--tail", "1"]) == 0
    text = capsys.readouterr().out
    assert "RUNNING    7_1" in text and "00:02:00" in text and "step 2" in text
    assert "1 DONE, 1 RUNNING" in text
    assert app(["cancel", str(out)]) == 0
    assert (tmp_path / "cancelled").read_text().strip() == "7"
