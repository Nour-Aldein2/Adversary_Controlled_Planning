# AdversarialMDPs.jl

<table>
  <tr>
    <td width="50%">
      <video src="PASTE-THE-VIDEO-LINK-HERE" controls muted loop width="100%"></video>
    </td>
    <td width="50%">
      <img src="figures/double/static.png" alt="Final Double Oracle solution on a 540 × 960 room" width="100%">
    </td>
  </tr>
  <tr>
    <td align="center">Double Oracle, iteration by iteration</td>
    <td align="center">Final solution: the robot's paths and the adversary's sensors</td>
  </tr>
</table>

A Julia implementation of path planning in a Markov decision process (MDP) whose costs are controlled
by an adversary, reproducing *Planning in the Presence of Cost Functions Controlled by an Adversary*
(McMahan, Gordon and Blum, ICML 2003).

A robot must reach a goal while an adversary places a sensor to watch it. Being seen costs the robot,
so the problem is a zero-sum game: the robot mixes over paths and the adversary mixes over sensor
placements. Three solution methods from the paper are implemented:

- **Direct LP** (Equation 4): the whole game as one linear programme.
- **Single Oracle** (Section 4.1): Benders' decomposition; every sensor is in the game from the start,
  and the robot's oracle adds one new path per iteration.
- **Double Oracle** (Section 4.2): both players' oracles add new strategies, so the game stays small.

## Implementation: Julia, JuMP and HiGHS

### About this implementation

The implementation adds the following components:

- **Custom environments of any size**, with walls and potential sensor placements chosen at random
  (seeded), to test the algorithms beyond the paper's single map.
- **A large-scale test** (a 540 × 960 grid with 50 sensors), with a static figure and videos of every
  iteration for each method.
- **Value iteration as the robot's oracle**, instead of the paper's Dijkstra's algorithm.

### Linear programmes with JuMP and HiGHS

All linear programmes (the master LP of the oracle methods and the direct LP) are written with
[JuMP](https://jump.dev), Julia's modelling language for optimisation, and solved with
[HiGHS](https://highs.dev), an open-source LP solver.

- **Free and open source.** HiGHS needs no licence, unlike CPLEX, which the paper used, so anyone
  can reproduce the results.
- **Solver-independent.** The model is written once in JuMP. To switch solvers, change one line:

  ```julia
  model = Model(HiGHS.Optimizer)      # e.g. Model(Gurobi.Optimizer) if you have a licence
  ```

- **No external calls.** The paper's Java code called CPLEX as an external program, and left that
  overhead out of its times. Here JuMP calls HiGHS directly inside the same process, and the reported
  times include everything.
- **Duals for free.** The robot's mixed strategy p is read from the dual values of the master LP's
  constraints (`-dual.(rows)`, normalised), exactly as the paper derives it.

### Why Julia

- **Fast plain loops.** Julia compiles to native code, so the value iteration that serves as the
  robot's oracle is written as simple loops over states and actions, with no need to vectorise it or
  rewrite it in C.
- **Multiple dispatch.** One function name can have a method for each type, which mirrors the paper:
  `best_response(room, c)` is the robot's oracle (a path for a cost vector) and
  `best_response(adv, f̄)` is the adversary's (a sensor for a robot mix). Likewise,
  `single_oracle(M)` solves a plain matrix game and `single_oracle(room, adv)` solves the planning game.
- **Sparse matrices built in.** The cost vectors have |S|·|A| entries (8.3 million on the 540 × 960
  grid) but are mostly zeros, so they are stored as `SparseVector`s and `SparseMatrixCSC`s from the
  standard library.
- **Notation close to the paper.** Unicode names such as `f̄`, `θ` and `v_ℓ` keep the code readable
  next to the equations.
- **Reproducible environment.** `Project.toml` and `Manifest.toml` pin every package version;
  `Pkg.instantiate()` recreates the exact environment, and `Pkg.test()` runs the test suite.

## Requirements

- Julia 1.11 or later (the scripts use `@main`)
- The packages in `Project.toml` (JuMP, HiGHS, Plots and others), installed with:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Usage

All commands are run from the repository's root folder.

### Tests

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

### Benchmark: reproduce Table 1 and Figure 2

```bash
julia --project=. scripts/run_benchmark.jl [options]
```

Problems A–G are one map at seven resolutions (54 × 45 up to 269 × 226), as in the paper. Each problem
is solved with the direct LP, the Single Oracle and the Double Oracle.

| Option | Default | What it does |
|---|---|---|
| `--no-lp` | off | Skip the direct LP |
| `--runs=N` | `1` | Average the times over `N` runs (the paper used 5) |
| `--only=LETTERS` | `ABCDEFG` | Run only these problems, e.g. `--only=AD` |
| `--range=R` | `12` | Sensor range on the 54 × 45 grid; scaled up with the grid size |
| `--seed=S` | `1` | Random seed for the sensor locations |

Outputs: `results/table1.txt` and `figures/figure2.png`.

| Example | What it does |
|---|---|
| `julia --project=. scripts/run_benchmark.jl --only=A` | Quick check on problem A |
| `julia --project=. scripts/run_benchmark.jl --runs=5` | Average over 5 runs, as in the paper |
| `julia --project=. scripts/run_benchmark.jl --no-lp --range=20` | Oracles only, longer sensor range |

### Large test: a random room with figures and videos

```bash
julia --project=. scripts/run_large.jl [h w sensors range seed] [options]
```

The five numbers are optional and must come in this order:

| Number | Default | What it sets |
|---|---|---|
| `h w` | `540 960` | Room size in cells (rows, columns) |
| `sensors` | `50` | Number of sensors (or of sensor locations with `--all-directions`) |
| `range` | `150` | Sensor range in cells |
| `seed` | `1` | Random seed for the walls and sensors |

| Option | Default | What it does |
|---|---|---|
| `--compare` | off | Also solve with the Single Oracle |
| `--direct` | off | Also solve with the direct LP (can take many hours on large rooms) |
| `--animate` | off | Make a video with one frame per iteration, for each method |
| `--playout` | off | Make a video of the robot walking its best reply at every iteration, for each method |
| `--steps=N` | `12` | Frames per walk in the `--playout` video |
| `--every=N` | `1` | Videos show only every `N`-th iteration (faster to draw) |
| `--all-directions` | off | Place each sensor location in all 8 directions |
| `--plot-only` | off | Reuse the saved solutions instead of solving again |

Outputs, one folder per method (`figures/double/`, `figures/single/`, `figures/direct/`): `static.png`,
`static.pdf`, `iterations.mp4` and `playout.mp4`. A comparison table (value, iterations, time) is
printed in the terminal.

| Example | What it does |
|---|---|
| `julia --project=. scripts/run_large.jl` | Double Oracle and the static figure |
| `julia --project=. scripts/run_large.jl --compare --animate --playout` | Both oracles and all four videos |
| `julia --project=. scripts/run_large.jl 270 480 30 80 2 --compare` | A smaller room with another seed |
| `julia --project=. scripts/run_large.jl --plot-only --playout --every=2` | Redraw only, without solving again |

## Results

All three methods reach the same game value on every problem. Run times differ from the paper's for
four reasons:

- a different LP solver (HiGHS instead of CPLEX 7.1);
- value iteration instead of Dijkstra's algorithm as the robot's oracle;
- a different map, sensor positions and sensor ranges, since the paper's map is not available;
- different hardware (an Apple M1 Max).

![Run time of each method on problems A–G](figures/figure2.png)

| | Grid | k | Range | LP (s) | Single (s) | Double (s) | Iter. S | Iter. D | Value |
|---|---|---|---|---|---|---|---|---|---|
| A | 54 × 45 | 32 | 12 | 0.87 | 0.01 | 0.01 | 1 | 1 | 44.839 |
| B | 54 × 45 | 328 | 12 | 8.34 | 3.68 | 2.34 | 142 | 155 | 96.302 |
| C | 94 × 79 | 136 | 21 | 27.86 | 5.89 | 5.63 | 127 | 137 | 149.919 |
| D | 135 × 113 | 32 | 30 | 67.02 | 0.09 | 0.08 | 1 | 1 | 112.095 |
| E | 135 × 113 | 92 | 30 | 181.61 | 7.48 | 8.27 | 79 | 87 | 204.492 |
| F | 269 × 226 | 16 | 60 | 1003.89 | 0.34 | 0.36 | 1 | 1 | 222.772 |
| G | 269 × 226 | 32 | 60 | 2853.79 | 0.44 | 0.41 | 1 | 1 | 222.772 |

Both oracle methods are one to three orders of magnitude faster than the direct LP, and the gap grows
with the grid size. Problems A, D, F and G finish in one iteration: with this map's sensor locations,
the robot's shortest path is never seen, so these games are trivial.

## Licence

Released under the MIT Licence; see [LICENSE](LICENSE).

## Reference

McMahan, H. B., Gordon, G. J. and Blum, A. (2003). Planning in the presence of cost functions
controlled by an adversary. *Proceedings of the 20th International Conference on Machine Learning
(ICML)*.# AdversarialMDPs.jl

<table>
  <tr>
    <td width="50%">
      <video src="PASTE-THE-VIDEO-LINK-HERE" controls muted loop width="100%"></video>
    </td>
    <td width="50%">
      <img src="figures/double/static.png" alt="Final Double Oracle solution on a 540 × 960 room" width="100%">
    </td>
  </tr>
  <tr>
    <td align="center">Double Oracle, iteration by iteration</td>
    <td align="center">Final solution: the robot's paths and the adversary's sensors</td>
  </tr>
</table>

A Julia implementation of path planning in a Markov decision process (MDP) whose costs are controlled
by an adversary, reproducing *Planning in the Presence of Cost Functions Controlled by an Adversary*
(McMahan, Gordon and Blum, ICML 2003).

A robot must reach a goal while an adversary places a sensor to watch it. Being seen costs the robot,
so the problem is a zero-sum game: the robot mixes over paths and the adversary mixes over sensor
placements. Three solution methods from the paper are implemented:

- **Direct LP** (Equation 4): the whole game as one linear programme.
- **Single Oracle** (Section 4.1): Benders' decomposition; every sensor is in the game from the start,
  and the robot's oracle adds one new path per iteration.
- **Double Oracle** (Section 4.2): both players' oracles add new strategies, so the game stays small.

## Implementation: Julia, JuMP and HiGHS

### About this implementation

The implementation adds the following components:

- **Custom environments of any size**, with walls and potential sensor placements chosen at random
  (seeded), to test the algorithms beyond the paper's single map.
- **A large-scale test** (a 540 × 960 grid with 50 sensors), with a static figure and videos of every
  iteration for each method.
- **Value iteration as the robot's oracle**, instead of the paper's Dijkstra's algorithm.

### Linear programmes with JuMP and HiGHS

All linear programmes (the master LP of the oracle methods and the direct LP) are written with
[JuMP](https://jump.dev), Julia's modelling language for optimisation, and solved with
[HiGHS](https://highs.dev), an open-source LP solver.

- **Free and open source.** HiGHS needs no licence, unlike CPLEX, which the paper used, so anyone
  can reproduce the results.
- **Solver-independent.** The model is written once in JuMP. To switch solvers, change one line:

  ```julia
  model = Model(HiGHS.Optimizer)      # e.g. Model(Gurobi.Optimizer) if you have a licence
  ```

- **No external calls.** The paper's Java code called CPLEX as an external program, and left that
  overhead out of its times. Here JuMP calls HiGHS directly inside the same process, and the reported
  times include everything.
- **Duals for free.** The robot's mixed strategy p is read from the dual values of the master LP's
  constraints (`-dual.(rows)`, normalised), exactly as the paper derives it.

### Why Julia

- **Fast plain loops.** Julia compiles to native code, so the value iteration that serves as the
  robot's oracle is written as simple loops over states and actions, with no need to vectorise it or
  rewrite it in C.
- **Multiple dispatch.** One function name can have a method for each type, which mirrors the paper:
  `best_response(room, c)` is the robot's oracle (a path for a cost vector) and
  `best_response(adv, f̄)` is the adversary's (a sensor for a robot mix). Likewise,
  `single_oracle(M)` solves a plain matrix game and `single_oracle(room, adv)` solves the planning game.
- **Sparse matrices built in.** The cost vectors have |S|·|A| entries (8.3 million on the 540 × 960
  grid) but are mostly zeros, so they are stored as `SparseVector`s and `SparseMatrixCSC`s from the
  standard library.
- **Notation close to the paper.** Unicode names such as `f̄`, `θ` and `v_ℓ` keep the code readable
  next to the equations.
- **Reproducible environment.** `Project.toml` and `Manifest.toml` pin every package version;
  `Pkg.instantiate()` recreates the exact environment, and `Pkg.test()` runs the test suite.

## Requirements

- Julia 1.11 or later (the scripts use `@main`)
- The packages in `Project.toml` (JuMP, HiGHS, Plots and others), installed with:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Usage

All commands are run from the repository's root folder.

### Tests

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

### Benchmark: reproduce Table 1 and Figure 2

```bash
julia --project=. scripts/run_benchmark.jl [options]
```

Problems A–G are one map at seven resolutions (54 × 45 up to 269 × 226), as in the paper. Each problem
is solved with the direct LP, the Single Oracle and the Double Oracle.

| Option | Default | What it does |
|---|---|---|
| `--no-lp` | off | Skip the direct LP |
| `--runs=N` | `1` | Average the times over `N` runs (the paper used 5) |
| `--only=LETTERS` | `ABCDEFG` | Run only these problems, e.g. `--only=AD` |
| `--range=R` | `12` | Sensor range on the 54 × 45 grid; scaled up with the grid size |
| `--seed=S` | `1` | Random seed for the sensor locations |

Outputs: `results/table1.txt` and `figures/figure2.png`.

| Example | What it does |
|---|---|
| `julia --project=. scripts/run_benchmark.jl --only=A` | Quick check on problem A |
| `julia --project=. scripts/run_benchmark.jl --runs=5` | Average over 5 runs, as in the paper |
| `julia --project=. scripts/run_benchmark.jl --no-lp --range=20` | Oracles only, longer sensor range |

### Large test: a random room with figures and videos

```bash
julia --project=. scripts/run_large.jl [h w sensors range seed] [options]
```

The five numbers are optional and must come in this order:

| Number | Default | What it sets |
|---|---|---|
| `h w` | `540 960` | Room size in cells (rows, columns) |
| `sensors` | `50` | Number of sensors (or of sensor locations with `--all-directions`) |
| `range` | `150` | Sensor range in cells |
| `seed` | `1` | Random seed for the walls and sensors |

| Option | Default | What it does |
|---|---|---|
| `--compare` | off | Also solve with the Single Oracle |
| `--direct` | off | Also solve with the direct LP (can take many hours on large rooms) |
| `--animate` | off | Make a video with one frame per iteration, for each method |
| `--playout` | off | Make a video of the robot walking its best reply at every iteration, for each method |
| `--steps=N` | `12` | Frames per walk in the `--playout` video |
| `--every=N` | `1` | Videos show only every `N`-th iteration (faster to draw) |
| `--all-directions` | off | Place each sensor location in all 8 directions |
| `--plot-only` | off | Reuse the saved solutions instead of solving again |

Outputs, one folder per method (`figures/double/`, `figures/single/`, `figures/direct/`): `static.png`,
`static.pdf`, `iterations.mp4` and `playout.mp4`. A comparison table (value, iterations, time) is
printed in the terminal.

| Example | What it does |
|---|---|
| `julia --project=. scripts/run_large.jl` | Double Oracle and the static figure |
| `julia --project=. scripts/run_large.jl --compare --animate --playout` | Both oracles and all four videos |
| `julia --project=. scripts/run_large.jl 270 480 30 80 2 --compare` | A smaller room with another seed |
| `julia --project=. scripts/run_large.jl --plot-only --playout --every=2` | Redraw only, without solving again |

## Results

All three methods reach the same game value on every problem. Run times differ from the paper's for
four reasons:

- a different LP solver (HiGHS instead of CPLEX 7.1);
- value iteration instead of Dijkstra's algorithm as the robot's oracle;
- a different map, sensor positions and sensor ranges, since the paper's map is not available;
- different hardware (an Apple M1 Max).

![Run time of each method on problems A–G](figures/figure2.png)

| | Grid | k | Range | LP (s) | Single (s) | Double (s) | Iter. S | Iter. D | Value |
|---|---|---|---|---|---|---|---|---|---|
| A | 54 × 45 | 32 | 12 | 0.87 | 0.01 | 0.01 | 1 | 1 | 44.839 |
| B | 54 × 45 | 328 | 12 | 8.34 | 3.68 | 2.34 | 142 | 155 | 96.302 |
| C | 94 × 79 | 136 | 21 | 27.86 | 5.89 | 5.63 | 127 | 137 | 149.919 |
| D | 135 × 113 | 32 | 30 | 67.02 | 0.09 | 0.08 | 1 | 1 | 112.095 |
| E | 135 × 113 | 92 | 30 | 181.61 | 7.48 | 8.27 | 79 | 87 | 204.492 |
| F | 269 × 226 | 16 | 60 | 1003.89 | 0.34 | 0.36 | 1 | 1 | 222.772 |
| G | 269 × 226 | 32 | 60 | 2853.79 | 0.44 | 0.41 | 1 | 1 | 222.772 |

Both oracle methods are one to three orders of magnitude faster than the direct LP, and the gap grows
with the grid size. Problems A, D, F and G finish in one iteration: with this map's sensor locations,
the robot's shortest path is never seen, so these games are trivial.

## Licence

Released under the MIT Licence; see [LICENSE](LICENSE).

## Reference

McMahan, H. B., Gordon, G. J. and Blum, A. (2003). Planning in the presence of cost functions
controlled by an adversary. *Proceedings of the 20th International Conference on Machine Learning
(ICML)*.