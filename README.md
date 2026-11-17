# sweeper

Run **any** command-line program once for every combination of values — locally or
as a SLURM job array — with a reproducible record of what ran.

`sweeper` was extracted from `nsrec sweep` so that other packages can reuse the
same, versioned sweep machinery instead of copying it. Each run is a plain
subprocess with its own log, output and row in a manifest, so a sweep behaves
exactly like the commands typed by hand.

```bash
sweeper --program nsrec \
  --grid 'data=glob(raw_data/*.dat)' \
  --grid 'reg=logspace(3,-3,7)' \
  --set  'physics.orc.field-map=../b0/{data.stem}_b0.nii.gz' \
  --pack 4 --out sweeps/reg --local \
  -- cg --trajectory traj --max-iter 30
```

## Install

```bash
pip install -e .                 # core (cyclopts)
pip install -e '.[all]'          # + submitit (SLURM) + pyyaml (YAML specs)
```

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --all-extras
```

## Concepts

| Option | Meaning |
| --- | --- |
| `--program` | Command that starts your program (`nsrec`, or `"{python} -m mypkg.cli"`). Can be set once in `MYTOOL_PROGRAM` / `SWEEPER_PROGRAM`. |
| `--grid key=values` | Repeatable; keys are combined as a Cartesian product. |
| `--zip key=values` | Repeatable; values change together and must have the same length. |
| `--set key=template` | A per-run value computed from the others. |
| `--pack k` | `k` runs share one GPU: `k` tasks of one SLURM job, or `k` local processes per GPU. |
| `--local` | Run here instead of submitting to SLURM. |
| `--dry-run` | Print the commands without running anything. |
| `--spec FILE` | Read the sweep from YAML, TOML or JSON; CLI options override it. |
| `--out DIR` | Where outputs, logs and the manifest go. Default `sweep_<date>`. |

The base command goes after `--`. Keys are option names without their dashes
(`physics.girf.delay`), or `data` for the positional input file. The output flag is
added by the sweeper, so do not pass it in the base command.

## Values

```text
a,b,c                         literal values (escape a comma as \,)
range(0,10,2)                 start, stop [, step] — like numpy.arange
linspace(0,1,5)               start, stop, count — like numpy.linspace
logspace(-3,3,7)              exponents, base 10 — like numpy.logspace
glob(raw/*.dat)               sorted matching paths, made absolute
0,logspace(-6,-2,5)           mixes of the above
```

Quote expressions containing `*` or parentheses in the shell.

## Per-run templates

`--set` computes a value for each run with `str.format`:

```bash
--set 'physics.orc.field-map=../b0/{data.stem}_b0.nii.gz'
--set 'physics.girf.file=girf_{physics.girf.girf_affine}_{index}.mat'
```

Available: every swept key (dotted keys become nested attributes, dashes become
underscores), `{index}`, and path helpers on values: `{data.path}`, `{data.name}`,
`{data.stem}`, `{data.parent}`, `{data.suffix}`.

## What a sweep writes

```text
sweeps/reg/
├── 000_a_reg-1000.nii.gz     one output per run
├── 001_a_reg-100.nii.gz
├── logs/                     full stdout+stderr of each run
│   └── 000_a_reg-1000.log
├── manifest.csv              index, values, output, log and command per run
└── sweep.json                the spec, settings, resources, job ids and environment
```

`sweep.json` records the cwd, the exact program and settings, Python version and
executable, platform, hostname, and the git commit/dirty state of the working
directory. Together with `manifest.csv` this is enough to reconstruct a sweep.
Finished runs (existing outputs) are skipped, so re-running resumes a sweep; use
`--no-skip-done` to run everything again.

## SLURM

Without `--local`, the sweeper submits one job array with `submitit`; `--pack k`
puts `k` runs in each job, one task each, sharing `--gpus` GPUs.

```bash
export SWEEPER_SLURM_PARTITION=gpu
export SWEEPER_SLURM_ACCOUNT=my_account
export SWEEPER_SLURM_QOS=default
export SWEEPER_SLURM_CONSTRAINT=a100
export SWEEPER_SLURM_SETUP="module load cuda/12.8"   # ';'-separated lines
```

`--partition`, `--account`, `--qos` and `--constraint` override the environment;
`--cpus` (per run), `--mem-gb` (per job), `--time-min` and `--max-parallel` size
the jobs. If `sbatch` is not available, the sweeper refuses to run instead of
silently running locally.

## Spec files

The same sweep as a file, for versioning next to the code:

```yaml
# study.yaml
program: nsrec
command: cg --trajectory traj --max-iter 30
grid:
  data: glob(raw_data/*.dat)
  reg: logspace(3,-3,7)
  physics.girf.delay: [0, -2e-6]
set:
  physics.orc.field-map: ../b0/{data.stem}_b0.nii.gz
out: sweeps/reg
pack: 4
resources:
  cpus: 8
  mem_gb: 64
  time_min: 120
```

```bash
sweeper --spec study.yaml --local
sweeper --spec study.yaml --grid 'reg=1,0.1' --dry-run    # CLI overrides the file
```

## Using it for another package

The core is program independent. Describe your program with `Settings`, then use
the library API or build a command with your defaults baked in.

```python
from sweeper import Settings, SweepSpec, expand_runs, run_local

settings = Settings(
    program=("{python}", "-m", "mypkg.cli"),  # pinned to this interpreter
    output_option="--out",
    output_extension=".json",
    data_key="input",
    env_prefix="MYPKG",  # MYPKG_SLURM_PARTITION, ...
)
spec = SweepSpec(
    command=["recon"], grid={"input": ["a.h5", "b.h5"], "reg": ["1", "0.1"]}
)
runs = expand_runs(spec, "sweeps/reg", settings)
failures = run_local(runs, ".", gpus=["0"], pack=2)
```

To expose the full CLI inside a package, build an app bound to its settings:

```python
from sweeper.cli import make_app
from sweeper.config import Settings

sweep_app = make_app(
    Settings(
        program="mypkg",
        output_option="--out",
        output_extension=".json",
        data_key="input",
        env_prefix="MYPKG",
    ),
    name="sweep",
)
# register `sweep_app` as a subcommand of your own cyclopts/typer application
```

`nsrec` does exactly this: its `nsrec sweep` subcommand is a thin binding of this
package (`program=nsrec`, `output_option=--output`, `env_prefix=NSREC`).

## Development

```bash
uv sync --all-extras
uv run pytest
uv run ruff check .
uv run ruff format .
```
