# Introduction
The CHERI benchplot tool/library is an attempt to build a flexible system to
run CHERI experiments on CheriBSD and process the results.
Ideally the structure is modular and reusable enough that it can be adapted
to speed-up data analysis or used as a starting point for custom data analysis
and visualization.

## Installation

The framework depends on Python 3.11+ due to the use of some newer features.
Furthermore, the `tools` directory contains some C++ tools that are used to
accelerate parsing of DWARF structures and QEMU protobuf traces.
These are optionally needed, depending what analysis is being run.
The DWARF scraper tool requires the CHERI LLVM libraries to be installed
in the CHERISDK directory and the `boost` libraries.

The following commands should install the dependencies and the pycheribenchplot package:
```
# This must point to the root of the cherisdk, containing the rootfs and the 'sdk' directory.
# It is recommended to setup a virtual environment
$ virtualenv my-env
$ source my-env/bin/activate
(my-env) $ pip install .
# To check that the installation succeeded:
(my-env) $ benchplot-cli -h
```

It is possible to run tests as follows:
```
(my-env) $ pytest tests
```

> [!WARNING]
> Currently, the top-level makefile is only used to produce the documentation pages.
> It should be extended to build the tools automatically.

## Approach
The benchplot framework organisise data in _sessions_. A _session_ is a self-contained directory tree containing the following artefacts:
 - Generated scripts to run the benchmark data collection.
 - Data produced during the benchmark run.
 - Plots and other artefacts that are produced during analysis.
 - Any other supporting assets that may be required.

Each _session_ is created from a specific _pipeline configuration_ (`core.config.PipelineConfig`) file,
which defines the benchmark parameterisation axes and the combinations of benchmark configurations to run.
A separate _user configuration_ (`core.config.BenchplotUserConfig`) file is used to resolve artefacts
that may vary from system to system; this allows to move an existing session to a different machine
for analisys and still get useful results without baking local paths into the internal state.

The main entry point is the `benchplot-cli` tool. This provides a number of subcommands:
```
(my-env) $ benchplot-cli
usage: benchplot-cli [-h] [-v] [-l LOGFILE] [-w WORKERS] [-c CONFIG] {session,info} ...

CHERI plot and data analysis tool benchplot-cli

positional arguments:
  {session,info}        command
    session             Manage and ispect sessions.
    info                Display information about tasks.

options:
  -h, --help            show this help message and exit
  -v, --verbose         Verbose output
  -l LOGFILE, --logfile LOGFILE
                        logfile
  -w WORKERS, --workers WORKERS
                        Override max number of workers from configuration file
  -c CONFIG, --config CONFIG
                        User environment configuration file. Defaults to ~/.config/cheri-benchplot.json
```

The workflow is organised in the following phases:
 1. Write or reuse and existing _pipeline configuration_.
 2. Create a new session from the _pipeline configuration_
    `benchplot-cli session create /path/to/config.json path/to/session`.
 3. Generate benchmark run scripts for the session
    `benchplot-cli session generate path/to/session`.
    This step will populate the `<session>/run` directory with run scripts.
 4. Bundle the session
    `benchplot-cli session bundle -o bundles/path path/to/session`.
    This will produce a `bundles/path/session.tar.gz`, but you can always manually do this step.
 5. Move the bundle to the benchmark host and untar it.
 6. On the benchmark host, enter the `<session>/run` directory and run the appropriate script for the host.
    This will generate output files in the `<session>/run` directory tree.
 7. Once all the benchmarks have run, collect the session directory tree back to the analysis host.
 8. Write or reuse an existing _analysis configuration_.
 9. Run the analysis pass on your data
    `benchplot-cli session analyse -a path/to/analysis-config.json path/to/session`.
    This will populate plots and output artefrats in the `<session>/plots` directory.

Note that the benchmark host has minimal dependencies, we only require that it can
run shell scripts and the benchmark executable. Depending on the data collected,
we may require some auxiliary commands to be available; for example, collecting
hardware performance counters may require the FreeBSD `pmcstat` utility.

### Merging Sessions

The `benchplot-cli session merge` command allows you to merge data from related sessions.
This is particularly useful when you need to add new data to an existing session by extending
the parameterization space with new axes or values.

#### Common Use Case: Extending a Session

When you need to add new data to an existing session, you typically:

1. Identify the new parameterization axes or values you want to add
2. Create a new "superset" session that includes both old and new parameterization combinations
3. Use `session merge --by-key` to transfer data from the old session to the new one
4. Use the `-x` option to specify where the old data fits in the expanded parameterization space

#### Example

Suppose you have an existing session with parameterization `{"arch": "aarch64"}` and want to
extend it with a new `variant` axis that has values "base" and "purecap". You would:

1. Create a new session with parameterization including both `arch` and `variant` axes
2. Merge the old session data into the new session:

```
benchplot-cli session merge --by-key -x variant=base path/to/new-session path/to/old-session
```

This tells benchplot to match data from the old session by the `arch` parameterization key,
and place it in the new session where `variant=base`.

#### Merge Command Options

```
benchplot-cli session merge [options] <target-session> <source-session> [<source-session> ...]

Options:
  --by-key, -k          Merge by parameterization keys instead of dataset UUIDs.
                        This is the recommended mode for extending sessions.

  --extra-param, -x     Specify additional parameterization axis values as key=value.
                        Can be repeated for multiple axes. Requires --by-key.
                        Use this to place source data in the correct position within
                        the target's expanded parameterization space.

  --decode, -d          Interpret sources as base64-encoded tarballs containing only
                        the run directory. Cannot be used with --by-key.
```

#### Validation Rules

When using `--by-key`, the merge operation validates that:

- Source parameterization axes must be a subset of target session axes
- Source parameter values must exist in the target session
- Extended parameters (`-x`) must complete the parameterization space (all missing axes must be specified)
- Extended parameters must not contain reserved names (except `target`)

If validation fails, the merge operation will report detailed error messages indicating
which constraints were violated.

### Updating Sessions

`benchplot-cli session update` replaces the deployment and benchmark configuration of an
existing session in place, keeping the run data of matched benchmarks and the session
identity (UUID and name).

```
benchplot-cli session update <session-path> <pipeline-config> [-f|--force]

Options:
  -f, --force    Discard benchmark data for removed parameterizations and truncate
                 iteration counts. Does not relax configuration validation.
```

`<pipeline-config>` is a complete pipeline configuration file, in the same format used by
`session create`. The deployment and benchmark sections are always replaced together.

#### Kept and regenerated state

- Kept: run data of matched benchmarks, plots, assets, metadata, deployment sources and
  downloads that the new configuration still produces, and existing build and SDK
  directories.
- Removed: generated run scripts (top-level autorun scripts and every per-benchmark
  `runner-script.sh`), `deploy/dist/`, `deploy/extra-files/`, fetch destinations the new
  configuration no longer produces, and the entire `deploy/` tree if the new pipeline has
  no `deploy` section.
- Regenerated: `deploy/cheribuild.json`.

Removed scripts and distribution artefacts are rebuilt by the follow-up commands:

```
benchplot-cli session generate <session-path>
benchplot-cli session deploy <session-path>
```

#### Matching rules

- Existing benchmarks are matched to the new configuration by parameterization key.
  Matched rows keep their UUID and run data; new rows get fresh UUIDs.
- Renaming the benchmark or removing a parameterization axis is always rejected, with or
  without `-f`.
- Adding a parameterization axis matches existing rows to the first value the new
  configuration generates for that axis. For example, updating a `{target, arch}` matrix
  with `variant=["base", "fast"]` places the existing data at `variant="base"` and adds
  the `fast` rows as new parameterizations. This default may not always be the intended
  placement of the old data.
- Without `-f`, updates that would drop existing benchmarks or reduce an iteration count
  are rejected. With `-f`, the dropped benchmark data is deleted and excess iteration
  directories are removed.

#### Interruptions

A rejected update leaves the session untouched. An update interrupted while modifying the
session is completed by re-running the same `session update` command; the update is safe to
retry and converges to the same state. Do not use `session deploy` to complete an
interrupted update.

Retained run data, plots and assets may have been produced by older generator or
deployment configurations and may be incompatible with new runs.

### Deploy Fetch Sources

A deployment fetches external sources into the session `deploy/` tree. Ordinary git
fetch targets can either clone into the session, or share one bare repository across
sessions via the `use_worktree` flag.

#### Worktree fetch targets

Set `use_worktree` on an ordinary git fetch target to materialize its checkout as a
detached worktree of a shared bare repository instead of a full per-session clone:

```
{
    "deploy": {
        "fetch": {
            "llvm": {
                "url": "https://github.com/llvm/llvm-project.git",
                "revision": "llvmorg-17.0.0",
                "use_worktree": true,
                "dest": "src/llvm/llvm-project"
            }
        }
    }
}
```

- The checkout lands at the usual fetch destination (`deploy/src/<key>`, or `dest`
  when given) and a `revision` is required, as for any git fetch target.
- `use_worktree` is rejected for `cheribuild://` and archive/digest fetch targets. To
  share a cheribuild target, specify the upstream git URL directly in an ordinary
  fetch entry and set `dest` to cheribuild's expected source layout relative to the
  session source root (for example `src/llvm/llvm-project`).

#### Shared repository cache

Shared bare repositories live under the `deploy_shared_repo_path` user configuration
entry (default `~/.cache/cheri-benchplot/shared-repos`), created lazily on first use.
The cache holds one bare repository per origin URL.

The location is derived from the fetch URL:

- `http://`, `https://`, `ssh://` and scp-style `git@host:path` spellings of the same
  repository share one location, so different spellings and different fetch keys reuse
  the same bare repository (each key still gets its own worktree checkout).
- Any other scheme, such as `file://`, gets a scheme-qualified location that cannot
  alias the normalized spellings.

#### Origin changes

An existing repository whose origin URL differs from the fetch URL is never silently
re-remoted: the deploy fails and reports the mismatch. `session update` is the
supported way to change a fetch entry's URL: it removes the old checkout destination,
and the next `session deploy` materializes a fresh checkout from the new URL's shared
bare repository. The old shared bare repository stays in the cache.

To recover manually:

- Session-local clone: `session clean --deploy`, then re-deploy.
- Tampered cache entry (shared bare repository with a modified origin): remove the
  repository from `deploy_shared_repo_path` manually, then re-deploy.

#### Cleanup behaviour

- The fetcher never deletes a checkout that contains a git repository. A full clone or
  a foreign worktree at a worktree destination is reported as an error instead; use
  `session clean --deploy` to discard it explicitly.
- A checkout path that exists but contains no git repository, such as a worktree left
  behind when its shared bare repository was removed externally, is fetcher-managed
  debris and is removed before the worktree is re-created.
- Shared bare repositories with no registered worktrees are reported in the deploy
  log. Nothing in the cache is removed automatically; delete stale repositories
  manually.

> [!NOTE]
> There is no concurrency enforcement around the shared cache: concurrent deploys
> that touch one repository rely on git's native behaviour. Deleting or cleaning a
> session removes its worktree directories without notifying git, stranding worktree
> metadata in the shared repository; the next fetch prunes it automatically.

### Pipeline Configuration

The pipeline configuration is the user-facing description of the desired
benchmark parameterisation. This describes the benchmark parameterisation axes
and how these are used to generate the benchmark workload combinations to execute.
Below is a worked example that produces a configuration that generates the generic
workload executor.

The JSON pipeline configuration has the following shape:

```
{
    "version": "1.0",
    "benchmark": {
        "name": "my-generic-example",
        "desc": "Description for humans",
        "iterations": 1,
        "parameterize": {},
        "command_hooks": {},
        "generators": []
    }
}
```

The key fields in this file are:

 - *parameterize*: describes the parameterization axes as a dictionary of
 "axis name" => [axis values]. For example, `{ "buffer-size"; [1, 1024, 2048 ]}`
 defines a single benchmarking axis named "buffer-size" with values 1, 1024 and 2048.
 This means that the pipeline configuration will be expanded to produce three benchmark
 executions, each with its own buffer-size value.
 - *deploy*: (top level, optional) defines the "target" assignment for different
  parameter combinations via its `system` mapping.
  This is intended to describe if/how different parameterisations map to the
  platform on which they run. For instance, if we have a `"platform": ["arm", "riscv"]`
  parameter axis, we probably want all "arm" benchmark workloads to run on an ARM
  benchmark host. Similarly, this can be done to differentiate benchmark workloads that
  require booting the host with different kernels or boot-time tunables.
 - *command_hooks*: describes additional commands to be injected at different
 stages of the benchmark run script. This is useful, for instance, to load kernel
 modules or set sysctl values corresponding to different parameterisations.
 - *generators*: configures the tasks that generate the benchmark executor scripts.
 These can be further inspected using the `benchplot-cli info task` command.

> [!TIP]
> Some parameterisation axis names are reserved and will result in errors.
> The name "iteration" is reserved for internal use (the benchmark iteration number).
> The name "descriptor" is reserved for internal use.
> The name "target" is semi-reserved, the value is automatically generated from the
> `deploy.system` mapping, but can be forced if the axis is explicitly
> specificed.

The `benchplot-cli` tool is your friend, this can be used to show
a description for the various fields as `benchplot-cli info config --desc pipeline`.
This will produce a description of the pipeline configuration; furthermore,
`benchplot-cli info config --generate pipeline` will emit a default empty
pipeline configuration.
Note that the configuration descriptions will include all the nested configuration
objects.

#### Example -- pipeline configuration using the _generic_ task

In this example, we will use the benchplot `generic` task to collect timing of an
arbitrary workload that can be run from the shell. In this case, suppose we want to
time the execution of `git clone` with and without CHERI temporal safety enabled.
We start by using the configuration skeleton shown above.

First, we will add a `generator` configuration that produces the scripts to run
the benchmark workload. In this case, we are fine with a _generic_ generator,
so let's find out how to configure it:

```
$ benchplot-cli info task generic.exec
# generic.exec (GenericExecTask):

This is a simple generic executor that uses the run_options configuration entry to run
a custom command and collect the output to the output file.

    Task configuration: GenericTaskConfig
GenericTaskConfig(timing_mode: pycheribenchplot.generic.timing.TimingTool = <TimingTool.HYPERFINE: 'hyperfine'>, command: str = None, collect_stdout: bool = False)
    #: Timing tool to use
    timing_mode: TimingTool = TimingTool.HYPERFINE

    #: Workload command to execute
    command: str <required>

    #: Collect command stdout, note this is incompatible with timing
    collect_stdout: bool = False
```

This tells us that the `generic.exec` task expects a `command` configuration parameter,
which is the command to run. So let's start filling the pipeline configuration,
in this case, we will use `git clone` as the workload. Now, we need to collect
execution time, to do so, we will use the existing integration of the
`generic.exec` task with the `timing` module. Since we don't want to depend on
hyperfine for collecting timing results, we will set `timing_tool` to "time".

```
{
    "version": "1.0",
    "benchmark": {
        "name": "my-generic-example",
        "desc": "Description for humans",
        "iterations": 1,
        "parameterize": {},
        "command_hooks": {},
        "generators": [{
            "handler": "generic.exec",
            "task_options": {
                "command": "git clone https://github.com/CTSRD-CHERI/cheribsd-ports.git",
                "timing_mode": "time"
            }
        }]
    }
}
```

Now that we have this ironed out, we need to determine where we are running and
what benchmark combinations we have. In this example, we want to collect the run
time depending on temporal safety. There are multiple ways to go about this,
but we will pick one that I think is convenient enough.

> [!TIP]
> The parameterisation configuration is completely left to the user, except for
> the reserved parameter axes. Generally, it may be useful to define one or two
> parameter axes for the platform architecture and other boot-time variants.
> The parameterisation tuple will then uniquely identify a benchmark execution,
> and it is internally associated to a unique value of the "dataset_id"
> dataframe column.

First, we determine the benchmark host on which we are going to run,
a Morello machine in this case, and we decide to use the `host` parameter axis
for this. The `host` parameter axis is also used to provide a matching
`deploy.system` allocation descriptor for the host.
The `deploy.system.name` field will be used to populate the internal `target`
parameterisation axis.
Then, we add a `revocation` axis with values "enabled" and "disabled". This is
used to switch on and off CHERI temporal safety.
Finally we move the git repository URL in the `repo` axis.

> [!TIP]
> While it is possible to specify directly the `target` parameterisation axis
> in place of `host`, here we highlight the existence of the deployment system
> configuration. The `deploy.system` mappings give us a place to specify where
> to run different benchmark parameterisations (i.e. if we have multiple host
> machines with different architectures), as well as the boot-time kernel and
> environment used for autorun execution on each target.

As we move the repository URL into a parameter axis, we need a way to reference
its value in the command template string for the `task_options`.
This is done by using the configuration template mechanism, which allows to
substitute the value of a parameter anywhere within the benchmark configuration.
This means that when the benchmark combinations are generated, the
`task_options.command` string, the `{repo}` template is substituted with the
value of the `repo` parameter axis assigned to the specific benchmark combination.

```
{
    "version": "1.0",
    "benchmark": {
        "name": "my-generic-example",
        "desc": "Description for humans",
        "iterations": 1,
        "parameterize": {
            "host": ["morello"],
            "revocation": ["enable", "disable"],
            "repo": ["https://github.com/CTSRD-CHERI/cheribsd-ports.git"]
        },
        "command_hooks": {},
        "generators": [{
            "handler": "generic.exec",
            "task_options": {
                "command": "git clone {repo}",
                "timing_mode": "time"
            }
        }]
    },
    "deploy": {
        "system": [{
            "name": "morello",
            "matches": { "host": "morello" },
            "autorun": {
                "kernel": "GENERIC-MORELLO-PURECAP-BENCHMARK-NODEBUG"
            }
        }]
    }
}
```

Now, we need to enable and disable revocation based on the `revocation` axis.
In order to do so, we first disable revocation globally and then use
`proccontrol` command to switch revocation on.
To disable revocation we want to run a `sysctl` command before starting any
of the benchmarking. This can be accomplished by adding a hook in the setup
phase.
Note that the `command_hooks.setup[0].matches` field can be used to restrict
the hook to a specific parameterisation, however we leave it empty here to
match any parameterisation tuple.

Finally, we update the `command` to run `proccontrol` and we use template
substitution to use the `revocation` axis as an argument to `proccontrol`.

```
{
    "version": "1.0",
    "benchmark": {
        "name": "my-generic-example",
        "desc": "Description for humans",
        "iterations": 1,
        "parameterize": {
            "host": ["morello"],
            "revocation": ["enable", "disable"],
            "repo": ["https://github.com/CTSRD-CHERI/cheribsd-ports.git"]
        },
        "command_hooks": {
            "setup": [{
                "matches": {},
                "commands": ["sysctl security.cheri.runtime_revocation_default=0"]
            }]
        },
        "generators": [{
            "handler": "generic.exec",
            "task_options": {
                "command": "proccontrol -m cherirevoke -s {revocation} git clone {repo}",
                "timing_mode": "time"
            }
        }]
    },
    "deploy": {
        "system": [{
            "name": "morello",
            "matches": { "host": "morello" },
            "autorun": {
                "kernel": "GENERIC-MORELLO-PURECAP-BENCHMARK-NODEBUG"
            }
        }]
    }
}
```

We have now completed our [pipeline configuration](./demo.json), so we can use
it to generate our first _session_ as follows:

```
$ benchplot-cli session create demo.json out/demo
[INFO] cheri-benchplot: Create new session 6e01b402-dbca-47f4-a9bd-5f11ab83641d
```

We can now inspect what benchmark combinations have been generated and
verify that the parameters have been assigned as expected.

```
$ bechplot-cli.py info session out/demo
Session demo (6e01b402-dbca-47f4-a9bd-5f11ab83641d):
        my-generic-example (6cd68504-4704-4542-ac73-f04067581e1c) on morello
                Parameterization:
                 - host = morello
                 - revocation = enable
                 - repo = https://github.com/CTSRD-CHERI/cheribsd-ports.git
                 - target = morello
                Generators:
                 - generic.exec
        my-generic-example (58de55db-1d8a-4976-9bd9-88f44d5fc387) on morello
                Parameterization:
                 - host = morello
                 - revocation = disable
                 - repo = https://github.com/CTSRD-CHERI/cheribsd-ports.git
                 - target = morello
                Generators:
                 - generic.exec
```


### Analysis

The analysis phase is used to configure post-processing tasks that operate on
the data collected by the benchmark execution.
For this, we use a separate analysis configuration, which can be tweaked
and modified without re-running the benchmark.

Similarly to the pipeline configuration, the analysis configuration is
documented by `benchplot-cli info config --desc analysis`.

The JSON analysis configuration has the following shape:

```
{
    "plot": {
        "plot_output_format": ["pdf"]
    },
    "parameter_constants": {},
    "baseline": null,
    "tasks": []
}
```

The key fields are:

 - *plot*: describes general plotting configuration, such as the plot output
 file extensions.
 - *tasks*: configures the analysis tasks that should run.

Analysis tasks provide a way to configure how the parameterisation axes are
used within the various plots.
The `analysis.dynamic` task is used to separate the parameter axes in two groups,
a set of _fixed axes_ and _free axes_. This task will take a cross section of the
benchmark data grouping on the _fixed axes_, and running child analysis tasks on
the data cross section. The child analysis tasks are configured in the
`task_options.broadcast` field.
Each instance of the child analysis tasks will produce a separate plot,
corresponding to each possible combination of the _fixed axes_.

#### Example -- analysis configuration for the _generic_ task

Continuing the example above, we want to produce a plot that shows the timing
from the `git clone` command.

We start from the analysis configuration skeleton and we add the `analysis.dynamic`
handler. We also set the baseline selector, this will be used by all analysis
tasks to determine which slice of the dataset contains the baseline measurements.
Note that we don't have any _fixed axes_ in this case, because we will use all
the parameterisation dimensions within the plot.

```
{
    "plot": {
        "plot_output_format": ["pdf"]
    },
    "baseline": { "host": "morello", "revocation": "disable" },
    "tasks": [{
        "handler": "analysis.dynamic",
        "task_options": {
            "broadcast": [],
            "fixed_axes": []
        }
    }]
}
```

Now that we have the basic structure done, we add the task configuration for
the plot we want to produce. In this case, we use the `timing.plot-slice` task.
This is a generic timing plot that interoperates with the `analysis.dynamic` task
to produce a plot for a given _free axes_ cross section.

Again, we can see what parameters are supported using
`benchplot-cli info task timing.bar-plot-slice`.

The plot is generated on a grid. The grid columns and rows can be tiled using
values from one of the _free axes_.

All plots use the base grid tiling configuration `PlotGridConfig`. This supports
flexible columns transformations to produce data suitable for visualization.
The grid configuration describes:
    1. How to tile the data across plots. This assigns columns to the
       grid row, column and hue dimensions. Some plots (e.g. bar plots) support
       additional dimentions, such as stacking and twin axes that can increase the
       data dimensionality displayed within each tile.
    2. How to post-process data and metadata columns to produce human-readable
       axis, grid and legend labels.
    3. How to sort the data in order to have a stable and custom output ordering.
    4. Any additional presentation aspects, such as custom matplotlib style
       tunables.

The tiling configuration fields accept `ColRef` (column reference) strings. These
are symbolic column names in angular brackets, such as `<my_param>`. This allows to
separate the configuration key (`<my_param>`) from the presentation value of the
column, which may be re-mapped to the string "My Interesting Value (Bytes)" and further
changed without altering the symbolic column reference within the configuration file.

The post-processing is modeled with derived columns.
The `PlotGridConfig.derived_columns` describes new columns (and corresponding
`ColRef` keys) which allow to rename all metadata axes to change the plot
presentation of grid, axes and legend labels.

In this case, we use:
 - the "revocation" axis as the grid column ID,
 - the implicit "target" axis as the tile X axis, for all grid subplots

Finally, we tune the aspect-ratio of the tiles to a more pleasant shape.

```
{
    "plot": {
        "plot_output_format": ["pdf"]
    },
    "baseline": { "host": "morello", "revocation": "disable" },
    "tasks": [{
        "handler": "analysis.dynamic",
        "task_options": {
            "broadcast": [{
                "handler": "timing.bar-plot-slice",
                "task_options": {
                    "dependent_variable": "times",
                    "tile_aspect": 2.0,
                    "tile_col": "<revocation>",
                    "tile_xaxis": "<target>"
                }
            }],
            "fixed_axes": []
        }
    }]
}
```

> [!TIP]
> Plot tasks that inherit from `DependentVariableConfig` (such as `timing.bar-plot-slice`) support the `dependent_variable` parameter in `task_options`. This allows selecting which data column from the loader dataset is mapped to the dependent variable (the Y-axis/metric of the plot).
> Available data columns are exposed dynamically by the data loaders of dependencies (via their `data_columns` property) and are validated at configuration load-time.

> [!TIP]
> The plot task options are fairly involved and allow a very arbitrary reshaping
> of the plot grid. This includes the ability to tweak the human-visible text of
> all labels that are plotted.
> Furthermore, the output depends on the sorting of the plot input data. The
> ordering is completely tunable by assigning different weights to different
> parameter axes.
