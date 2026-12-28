<p align="center">
  <img src="pentimento-logo.png" alt="Pentimento emblem with two hands reaching for an Othello disc" width="360">
</p>

# Pentimento

Pentimento is a Rust engine for 8×8 Othello. It plays clocked games, analyzes positions, and solves endgames for the exact final disc margin. It runs over standard input and output and supports both a UCI-style protocol for Othello and NBoard 2.

## Build and run

The repository uses Rust nightly for portable SIMD. Install Rust with `rustup` and have a native linker available for your platform. On Windows, use the MSVC build tools. The repository's toolchain file selects nightly automatically.

```sh
git clone https://github.com/sophiathedev/pentimento.git
cd pentimento
cargo build --locked --release
```

Launch the engine in its default UCI mode or pass `--nboard` to start directly in NBoard mode.

```sh
./target/release/pentimento
./target/release/pentimento --nboard
```

On Windows, use `.\target\release\pentimento.exe` and the same arguments. The evaluation tables are embedded in the executable. The engine needs no evaluation file or training data at runtime.

### Release downloads

Each tagged release contains these archives. Extract the archive for your platform and run the executable inside. [GitHub Releases](https://github.com/sophiathedev/pentimento/releases)

| Platform | Rust target | Archive |
| --- | --- | --- |
| macOS ARM64 | `aarch64-apple-darwin` | `Pentimento-<version>-macos-arm64.tar.gz` |
| Linux x86-64 | `x86_64-unknown-linux-gnu` | `Pentimento-<version>-linux-x86_64.tar.gz` |
| Windows x86-64 | `x86_64-pc-windows-msvc` | `Pentimento-<version>-windows-x86_64.zip` |

The ARM64 build uses NEON. The x86-64 builds select AVX-512F for move generation when available and use AVX-512CD for the vectorized flip calculation when supported. CPUs without these features use the portable implementation.

## UCI

Launch `pentimento` without arguments. Type the following commands interactively and wait for `bestmove` before changing the position or exiting.

```text
uci
isready
setoption name Threads value 1
position startpos
go depth 4
```

The response includes an engine handshake, search information, and a final move. The following excerpt omits the option list and earlier iterations. Timing and node rates depend on the machine.

```text
id name Pentimento 0.1.0
uciok
readyok
info string option Threads = 1
info depth 4 selectivity 4@95% score cp 2 nodes 226 nps 44372 hashfull 0 time 5 pv d3 c5 d6 c3
bestmove d3
```

| Command or option | Purpose |
| --- | --- |
| `position startpos moves d3 c3` | Replay legal moves from the standard opening. Use `pass` for a forced pass under the Othello rule. |
| `position fen <diagram> <side>` | Load 64 squares in order from `a1` through `h8`, using `X` for Black, `O` for White, and `-` for empty. Use `X` or `O` for the side to move. |
| `go depth 12`, `go nodes 100000`, `go movetime 1000` | Set a depth, node, or fixed-time limit. Time is in milliseconds. |
| `go btime 8000 wtime 8000 binc 100 winc 100` | Search with each side's remaining time and increment in milliseconds. |
| `go depth 8 searchmoves d3 c4` | Restrict the candidate moves at the root. |
| `go moves`, `eval`, `d` | List legal moves, print the static evaluation, or display the board. |
| `stop`, `ucinewgame`, `quit` | Stop a regular search, reset for a new game, or exit. |
| `Hash` | Transposition table size in MiB. The default is 64 and the range is 1–1024. |
| `Threads` | Search workers. The default is 4 and the range is 1–64. |
| `Rule` | `Othello` allows a forced pass. In `Reversi` mode the game ends when the side to move has no legal move. |

`score cp` reports a whole-disc estimate from the perspective of the side to move at the root. `pv` is the engine's current principal variation. The engine reports its search selectivity as `depth@percentage`, with `?%` for iterations without a reported percentage. Exact endgame proofs report `100%`.

See the protocol reference for the full command syntax. [UCI wiki](https://github.com/sophiathedev/pentimento/wiki/UCI)

## NBoard and GUI integration

Set the engine command in your NBoard-compatible GUI or connector to the executable followed by `--nboard`. You can also switch a running UCI session with `nboard 2`.

An interactive NBoard session can start with these commands. `ping` is sent before `go` because it stops any active search before sending `pong`.

```text
ping 1
set depth 4
go
```

The output includes the engine name, a `pong`, depth updates, and the final move.

```text
set myname Pentimento
pong 1
status depth 4@95%
=== d3/2/0.001
```

The final line gives the move, score in discs, and elapsed time in seconds. For analysis, `hint 1` streams `search` and `nodestats` messages. A connector can send `set game <GGF>` to supply the position, move history, and clocks, and `move <square>` to advance the game. A forced pass is written as `PA` in NBoard.

For a local engine process, set `PENTIMENTO_HASH_MIB` and `PENTIMENTO_THREADS` before launch. The NBoard defaults are 512 MiB and 4 threads. A clockless search uses depth 12 by default. A clocked game uses the supplied clock to budget its search, and `set depth` can cap the depth.

See the protocol reference for GGF, clock fields, and complete message examples. [NBoard wiki](https://github.com/sophiathedev/pentimento/wiki/NBoard)

## Exact solving and perft

`go solve` solves Othello positions with up to 24 empty squares. It reports the proven final disc margin for the side to move and a move that achieves it. Clocked play uses smaller endgame thresholds and time budgets. The following example solves a position with two empty squares that White can win by 12 discs.

```text
position fen --XXXXOXXXXXXOOXXOXOOOOXXOXOOOOXXOOOXOOXXOXOOXOXXOOOOOXXXOOXXXXX O
go solve
```

```text
info string 2@100% exact margin +12 nodes 4 time 0.000169 s
bestmove a1
```

For move-generation checks, `go perft` prints a count for each root move and a total. From `position startpos`, `go perft 6 nocache` gives four lines of 2,050 nodes each, for a total of 8,200. Use `nocache` when comparing uncached workloads.

| Perft mode | Counting rule |
| --- | --- |
| `go perft <depth>` | Count paths that reach the requested ply. Forced passes spend a ply. |
| `go perft <depth> mode 1` | Count early game overs and spend a ply on each forced pass. |
| `go perft <depth> mode 2` | Count early game overs and spend depth only on placements. |

The numbered modes are available under `Rule=Othello`.

## Engine design

| Component | Implementation |
| --- | --- |
| Board | Two `u64` bitboards store discs from the side-to-move perspective. Move generation, flips, and board symmetries live in [`src/board.rs`](src/board.rs). |
| Search | Iterative-deepening negamax with alpha–beta pruning, aspiration windows, principal variation search, selective cutoffs, and move ordering. See [`src/search.rs`](src/search.rs). |
| Parallel search | The first root move is searched before remaining work is split across workers. See [`src/ybwc.rs`](src/ybwc.rs). |
| Evaluation | Game-phase weights combine mobility, frontier discs, corner access, and other board features with fitted pattern tables. See [`src/eval.rs`](src/eval.rs) and [`src/eval/patterns.rs`](src/eval/patterns.rs). |
| Endgame | A dedicated solver uses parity, stability bounds, and a separate transposition table to prove the final margin. See [`src/solver.rs`](src/solver.rs). |

Evaluation fitting is done offline. The `fit_patterns` example can fit pattern tables from self-play or XOT transcripts. The `fit_phase_rank` example tunes handcrafted weights across phases. Their source headers document the inputs and invocation syntax. [Pattern fitter](examples/fit_patterns.rs) · [Phase-weight fitter](examples/fit_phase_rank.rs)

## Test changes

```sh
cargo fmt --all -- --check
cargo test --locked --all-targets
cargo clippy --locked --all-targets -- -D warnings
```

Use perft and exact positions to check board and solver changes. For search performance, record the positions, search limits, hash size, and thread count. Use paired matches to measure playing strength.

The SPRT wrapper builds a baseline commit and the current working tree into separate directories, then runs a FastOthello match with each opening played from both colors. Put `fastothello` on `PATH` or set `FASTOTHELLO` to its executable path. Set `BASELINE` to the commit you want to compare against.

```sh
BASELINE=HEAD~1
./sprt.sh "$BASELINE" --depth 8 --games 200 --hash 64 \
  --threads 1 --engine-threads 1 --opening-seed 42
```

The default protocol is NBoard 2. Use `--protocol uci` for a UCI-only baseline or flags such as a fixed node limit. The default suite is the large XOT set. You can supply a local suite with `--openings`. Game records are saved as `games.jsonl` in the printed run directory under `target/sprt/`. Run `./sprt.sh --help` for time controls, opening seeds, and SPRT parameters.

## Publish a release

Push a version tag on the commit to release. The workflow tests and builds all three platforms before publishing their archives together. Tag `v1` produces the title **Pentimento 1**, and `v2` produces **Pentimento 2**. Dotted versions such as `v2.1.0` and pre-release tags such as `v3-rc.1` are also supported. [Release workflow](.github/workflows/release.yml)

## Further documentation

- [Wiki home](https://github.com/sophiathedev/pentimento/wiki)
- [Build guide](https://github.com/sophiathedev/pentimento/wiki/Build)
- [Contributor guide](https://github.com/sophiathedev/pentimento/wiki/Contribute)
- [UCI protocol](https://github.com/sophiathedev/pentimento/wiki/UCI)
- [NBoard protocol](https://github.com/sophiathedev/pentimento/wiki/NBoard)
