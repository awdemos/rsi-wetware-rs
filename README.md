# wetware (Rust) with a recursive self-improvement loop

<!-- product-intro-video -->
<a href="https://github.com/awdemos/rsi-wetware-rs/releases/download/intro-video/awdemos-rsi-wetware-rs-intro.mp4?v=3"><img src="https://github.com/awdemos/rsi-wetware-rs/releases/download/intro-video/awdemos-rsi-wetware-rs-preview.gif?v=3" alt="Wetware RSI intro video preview (click for full video with sound)" width="100%"></a>

<p align="center"><a href="https://github.com/awdemos/rsi-wetware-rs/releases/download/intro-video/awdemos-rsi-wetware-rs-intro.mp4?v=3">Watch or download the intro video with sound (MP4)</a> | <a href="https://github.com/awdemos/rsi-wetware-rs/releases/download/intro-video/awdemos-rsi-wetware-rs-poster.jpg?v=3">Poster image</a></p>
<!-- /product-intro-video -->


A fixed larval fruit fly connectome (2952 neurons) is used as a reservoir, and only a thin linear readout on top of it is ever trained. Around that fixed system this repository adds a search and evaluation loop that tunes the harness, reshapes the training data, adapts the readout online under drift, and keeps a record of past winners so later runs start from better settings.

This is a Rust crate named `wetware` (edition 2024). It builds on the Python [`wetware`](https://github.com/Roxx0x/wetware) package and the earlier Rust port [awdemos/wetware-rs](https://github.com/awdemos/wetware-rs); the loop described below is the part added here.

## What it does

Reservoir computing means driving a fixed recurrent network with your input, recording how each unit responds over time, and fitting a linear layer to read the answer back out. Nothing in the recurrent network changes. In this repo the recurrent network is the published larval *Drosophila* (fruit fly) connectome: 2952 neurons and roughly 110,000 connections, mapped at synapse resolution.

Two tasks ship with it:

| task | what the reservoir does | rough result |
|---|---|---|
| `digits` | read 8x8 handwritten digits | about 90 percent accuracy, against a 10 percent baseline |
| `timeseries` | predict a nonlinear series (NARMA style) | roughly twice as good as predicting the mean |

Exact accuracy moves by about a percent depending on the random seed used to assign excitatory/inhibitory (E/I) signs, so treat the figures above as approximate.

## The loop (L1 to L5)

The loop is labelled L1 to L5 after the ladder described in the essay *The Last AI Built by Humans*. In this repository the levels mean:

| level | what it changes |
|---|---|
| L1 | the harness knobs (random search) |
| L2 | where the search looks (search distribution) |
| L3 | what the learner trains on (training weighting) |
| L4 | how the readout adapts after training (online adaptation) |
| L5 | what later runs inherit (experience bank) |

| piece | file | level |
|---|---|---|
| `optimize <task>`, the improvement loop | `src/rsi/optimize.rs` | L1 to L5 |
| `adapt`, online adaptation under drift, naive vs gated | `src/rsi/adapt.rs` | L4 |
| `bank`, the experience bank and its derived policy | `src/rsi/bank.rs` | L5 |
| unified verifier: seeded shuffles, validation-only search, one-shot test | `src/rsi/evaluate.rs` | none |
| event stream (JSONL plus stderr) for every loop decision | `src/rsi/observe.rs` | none |
| weighted ridge, online RLS readout, retention gate | `src/rsi/learn.rs` | L3/L4 |
| the editable surface (search space) | `src/rsi/config.rs` | none |

JSONL here means comma-separated JSON lines, one record per line. RLS means recursive least squares, an online update rule for a linear fit.

- **L1** runs a seeded random search over the harness knobs (`spectral_radius`, `leak`, `ridge`, `input_scale`, `inhibitory_fraction`, `seed`). The spectral radius is the largest magnitude eigenvalue of the wiring matrix and controls how long activity persists; two knobs the earlier demo did not expose are plumbed through `FeatParams` in `src/tasks/digits.rs`.
- **L2** takes over where to search: each round samples from the top quartile of everything tried so far, and diagnostics (generalization gap raises ridge, underfitting asks for more dynamics, stagnation triggers uniform re-exploration) are emitted as events.
- **L3** takes over what to learn from: the training pool is reweighted toward what the readout actually misses, using training confusions and per-class validation errors, and the best weighting is re-validated before it is kept.
- **L4** rehearses deployment: a drifting stream (digits 0 to 4, then 5 to 9) adapts the readout online by recursive least squares. The naive readout keeps every update; the gated one only persists a change that beats the accepted readout on a fixed validation set. Rollbacks are logged as events rather than silent state loss.
- **L5** is inheritance: accepted champions are appended to an experience bank (default `~/.cache/wetware/rsi-bank.jsonl`), and the top quartile of the bank defines a policy, a warm-start distribution that shapes where the next run begins. The policy carries a version, and runs record which version they built on.

## Verification discipline

This is fixed infrastructure rather than a level:

- Trials are scored on a validation split. The test set is touched once, at final acceptance. Splits are seeded shuffles, because the digits CSV is grouped by class and row-order splits would be an easy thing for a search loop to exploit.
- Acceptance uses the median validation score over several seeds, which limits seed cherry-picking. `--verify-seeds` controls how many.
- Every decision, including trials, diagnostics, curriculum focus, adaptations, rollbacks and policy loads or updates, is written as an event: a human-readable line on stderr, and JSONL when you pass `--log`.

## Prerequisites

- A Rust toolchain new enough for edition 2024, which means Rust 1.85 or later.
- Network access on first use of the real tasks: `wetware download` fetches and caches the connectome, and the `digits` task fetches its small dataset once.
- No network needed for `--sample` runs, which use a small synthetic network with similar statistics instead of the real connectome.

## Build and install

From a checkout of this repository:

```console
cargo build --release
cargo install --path .
cargo test            # offline, on the synthetic sample
```

## Usage

Offline first, so you can check the build without downloading anything:

```console
wetware --sample info
wetware --sample run digits
wetware --sample optimize timeseries --level l5 --budget 12
```

Then the real connectome:

```console
wetware download              # fetch and cache the connectome (needs network)
wetware info                  # neurons, connections, density
wetware run digits            # read handwriting on the real connectome
wetware run timeseries        # predict a series on the real connectome
wetware optimize digits --budget 16 --level l5 --log run.jsonl
wetware adapt                 # L4 drift demo
wetware bank                  # what has been retained so far
```

`optimize`, `adapt` and `bank` on the real tasks need the connectome cached first. `bank` only reads the bank file, so it works offline once at least one run has written to it.

As a library:

```rust
use wetware::tasks::{digits, timeseries};

let brain = wetware::load()?;   // downloads the connectome once, then cached
println!("{:?}", digits::demo(&brain, &Default::default()));
println!("{:?}", timeseries::demo(&brain, &Default::default()));
# Ok::<(), wetware::WetwareError>(())
```

There is also an example:

```console
cargo run --release --example read_digits
```

## How it works

1. **Load** the connectome as a weighted wiring matrix `W`, where a weight is the number of synapses between two neurons.
2. **Fix it.** Scale it into the echo-state regime, the setting where activity persists without exploding or dying out, and never modify it again.
3. **Drive it** with your input and record every neuron's response over time.
4. **Train** a single linear readout by ridge regression, a closed-form solve with no backpropagation.

Swap the task, keep the reservoir. To add your own task, build `(inputs, targets)`, run them through a `Reservoir`, and fit a `Readout`.

## Layout

| Python (upstream) | Rust |
|---|---|
| `wetware/data.py` | `src/data.rs`, download, parse and cache the connectome (`.npz` compatible with the Python cache) plus the synthetic sample |
| `wetware/reservoir.py` | `src/reservoir.rs`, echo-state dynamics on a CSR matrix (compressed sparse rows) |
| `wetware/readout.py` | `src/readout.rs`, closed-form ridge regression |
| `wetware/tasks/` | `src/tasks/`, `digits` and `timeseries` |
| `wetware/cli.py` | `src/main.rs`, clap CLI with matching subcommands and JSON output |
| `tests/test_wetware.py` | `tests/wetware.rs`, offline tests on the sample |
| `examples/read_digits.py` | `examples/read_digits.rs` |

The loop lives in `src/rsi/`, with integration tests in `tests/rsi.rs`, `tests/cli.rs` and `tests/wetware.rs`.

Differences from the Python original:

- **Digits data.** scikit-learn is Python-only, so the same `digits.csv.gz` that scikit-learn bundles is downloaded once and cached instead of imported.
- **Spectral radius.** Found by power iteration, with a full eigendecomposition as fallback.
- **Random numbers.** ChaCha (`StdRng`) instead of numpy's PCG64. Same distributions, different draws, which is the source of the roughly one percent accuracy variation.

## Dependencies

Declared in `Cargo.toml`: `clap` (CLI), `faer` (linear algebra), `flate2` and `zip` (decompression), `rand` and `rand_distr` (sampling), `serde` and `serde_json` (event and bank records), `ureq` (HTTP for downloads).

## Performance

Release build against the real 2952-neuron connectome on a single laptop: `wetware run timeseries` takes on the order of a second and `wetware run digits` a few seconds. The recurrence uses a hand-rolled CSR matrix-vector product on top of `faer`.

## The science

- **The connectome:** the complete larval *Drosophila* wiring diagram, [Winding et al., *Science* 2023](https://www.science.org/doi/10.1126/science.add9330), the first whole-brain synaptic wiring diagram of any animal.
- **The method:** connectome as reservoir, sometimes called a Biological Processing Unit. See [Biological Processing Units (arXiv 2507.10951)](https://arxiv.org/pdf/2507.10951), [The Connectome of a Fly as a Computational Reservoir (ESA ACT)](https://www.esa.int/gsp/ACT/projects/fly_connectome/), and [the Drosophila connectome for time-series prediction (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12109256/).
- **The recurrence:** echo-state networks, where a fixed recurrent reservoir plus a linear readout is enough to compute as long as the spectral radius keeps it in the echo-state regime.

More in [docs/the-science.md](docs/the-science.md).

## Limits and honest caveats

- **It is the larval brain, not the adult.** The larval connectome has 2952 neurons and runs on a laptop.
- **The E/I signs are assigned, not measured.** The published matrix is unsigned synapse counts, so a fraction of neurons is given an inhibitory sign to give the reservoir usable dynamics. The wiring is measured; the sign pattern is a modelling choice.
- **This is reservoir computing, not the fly thinking.** The wiring is used as a fixed dynamical system and read out by an artificial linear layer.
- **Weights are synapse counts.** Connection strength is the number of synapses between two neurons.

### Current limits

- **Scale.** The loop is built and verified for single-machine runs. L1 evaluations are independent and could be parallelized, but L2 rounds, L3 rounds, L4 streams and L5 generations are dependency chains, so wall clock is dominated by the sequential tail.
- **The verifier becomes the target.** Median over seeds limits RNG cherry-picking, not validation-set fitting. At very high trial counts the validation set becomes the surface being queried adaptively. Rotating or nested validation is not implemented.
- **Single writer.** The bank and event stream are append-only JSONL with a flush per event. Concurrent runs race on version bumps and can inherit stale policies, and the log volume grows quickly.
- **No retirement.** The bank is append-only with no eviction, so accumulated entries degrade retrieval over time, and curriculum judgments come from the readout's own errors.
- **Unvalidated policy.** Champions are gated by median over seeds, but the derived policy itself is never validated. An A/B comparison of warm-start versus uniform under matched budgets is future work.
- **Bounded expressiveness.** A fixed 2952-neuron reservoir with a linear readout has a ceiling, and heavy search eventually approaches an asymptote.

### Failure modes expected at scale, not implemented

- **Policy homogenization.** Every worker warm-starting from the same top-quartile center would cluster the population; islands with periodic exchange would address it.
- **Bank pollution.** Flat rounds retained as fallback entries would make the derived policy mushy over thousands of runs.
- **Rule exploitation.** Once search pressure is high enough, the diagnostic thresholds themselves become part of the optimization surface.

## License

MIT. See `LICENSE`.
