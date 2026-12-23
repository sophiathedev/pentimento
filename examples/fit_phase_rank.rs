//! Fit phase weights from pairwise search labels.
//! cargo run --release --example fit_phase_rank -- GAMES DEPTH SEED THREADS XOT OUTPUT

use pentimento::board::{Board, Color, Square, squares};
use pentimento::eval::{
    MODEL_UNITS_PER_DISC, PHASE_WEIGHTS, evaluate, evaluation_terms, model_score_in_discs, patterns,
};
use pentimento::perft::Rule;
use pentimento::search::{Limits, TERMINAL_UNIT, search_with_table};
use pentimento::tt::TranspositionTable;
use std::collections::HashSet;
use std::error::Error;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const TUNED: [usize; 5] = [0, 1, 2, 4, 5];
const MIN_GAP: i32 = 16;
const TEMPERATURE: f64 = 48.0;
const XOT_COUNT: usize = 160;
const BASELINE_MARGIN: f64 = 0.0005;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut bits = self.0;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        bits ^ (bits >> 31)
    }

    fn pick(&mut self, n: usize) -> usize {
        self.next() as usize % n
    }
}

fn choose(board: Board, moves: u64, rng: &mut Rng) -> Square {
    if board.count() < 12 || rng.pick(8) == 0 {
        return squares(moves)
            .nth(rng.pick(moves.count_ones() as usize))
            .unwrap();
    }
    squares(moves)
        .max_by_key(|&square| {
            let child = board.play(square);
            -evaluate(child, child.moves()) + rng.pick(9) as i32
        })
        .unwrap()
}

fn advance(board: Board, rng: &mut Rng) -> Option<Board> {
    let moves = board.moves();
    if moves != 0 {
        Some(board.play(choose(board, moves, rng)))
    } else if board.can_pass() {
        Some(board.passed())
    } else {
        None
    }
}

fn game_positions(game: usize, seed: u64) -> Vec<Board> {
    let mut rng = Rng(seed ^ (game as u64).wrapping_mul(0xd1b5_4a32_d192_ed03));
    let targets = [
        50 + rng.pick(7) as u32,
        33 + rng.pick(15) as u32,
        17 + rng.pick(15) as u32,
        9 + rng.pick(7) as u32,
    ];
    let mut positions = Vec::with_capacity(targets.len());
    let mut board = Board::start();
    while 64 - board.count() >= targets[3] {
        if targets.contains(&(64 - board.count())) && board.moves().count_ones() >= 2 {
            positions.push(board);
        }
        let Some(next) = advance(board, &mut rng) else {
            break;
        };
        board = next;
    }
    positions
}

fn xot_positions(path: &str, seed: u64) -> Result<Vec<Board>, Box<dyn Error>> {
    let openings = std::fs::read_to_string(path)?;
    let mut openings: Vec<_> = openings
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    if openings.is_empty() {
        return Err("XOT suite is empty".into());
    }
    let mut rng = Rng(seed);
    for i in (1..openings.len()).rev() {
        openings.swap(i, rng.pick(i + 1));
    }
    let mut positions = HashSet::new();
    let mut ordered = Vec::new();
    for line in openings.into_iter().take(XOT_COUNT) {
        let mut board = Board::start();
        let line = line.trim().as_bytes();
        if line.len() != 16 {
            return Err("expected an eight-move XOT line in compact coordinates".into());
        }
        for token in line.as_chunks::<2>().0 {
            let square = Square::parse(std::str::from_utf8(token)?).ok_or("invalid XOT square")?;
            if board.moves() & square.bit() == 0 {
                return Err("illegal XOT move".into());
            }
            board = board.play(square);
        }
        while 64 - board.count() >= 13 {
            if matches!(64 - board.count(), 52 | 44 | 28 | 13)
                && board.moves().count_ones() >= 2
                && positions.insert(board.canonical())
            {
                ordered.push(board);
            }
            if let Some(next) = advance(board, &mut rng) {
                board = next;
            } else {
                break;
            }
        }
    }
    Ok(ordered)
}

struct Move {
    terms: [i32; 8],
    pattern: i32,
    teacher: i32,
}

struct Position {
    phase: usize,
    moves: Vec<Move>,
}

fn label(board: Board, depth: u8) -> Position {
    let mut table = TranspositionTable::new(1).unwrap();
    let stop = AtomicBool::new(false);
    let moves = squares(board.moves())
        .filter_map(|square| {
            let child = board.play(square);
            let legal = child.moves();
            let (terms, pattern) = evaluation_terms(child, legal);
            let mut score = None;
            search_with_table(
                child,
                Color::White,
                Rule::Othello,
                Limits {
                    depth,
                    nodes: None,
                    time: None,
                    soft_time: None,
                    root_moves: None,
                },
                &stop,
                &mut table,
                |iteration| score = Some(iteration.score),
            );
            let score = score?;
            Some(Move {
                terms: terms.map(|value| -value),
                pattern: -pattern,
                teacher: if score.abs() >= TERMINAL_UNIT {
                    -score / TERMINAL_UNIT * MODEL_UNITS_PER_DISC
                } else {
                    -score * MODEL_UNITS_PER_DISC
                },
            })
        })
        .collect();
    Position {
        phase: patterns::phase(63 - board.count()),
        moves,
    }
}

fn label_set(boards: &[Board], depth: u8, threads: usize) -> Vec<Position> {
    let done = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads.min(boards.len()))
            .map(|worker| {
                let done = &done;
                scope.spawn(move || {
                    (worker..boards.len())
                        .step_by(threads)
                        .map(|i| {
                            let record = label(boards[i], depth);
                            let count = done.fetch_add(1, Ordering::Relaxed) + 1;
                            if count.is_multiple_of(250) || count == boards.len() {
                                eprintln!("labelled {count}/{} positions", boards.len());
                            }
                            (i, record)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut data: Vec<_> = handles
            .into_iter()
            .flat_map(|handle| handle.join().unwrap())
            .collect();
        data.sort_unstable_by_key(|(index, _)| *index);
        data.into_iter()
            .map(|(_, record)| record)
            .filter(|record| record.moves.len() >= 2)
            .collect()
    })
}

struct Pair<'a> {
    better: &'a Move,
    worse: &'a Move,
    terms: [f64; 8],
    pattern: f64,
    weight: f64,
}

fn pairs(data: &[Position], phase: usize) -> Vec<Pair<'_>> {
    let mut pairs = Vec::new();
    for position in data.iter().filter(|p| p.phase == phase) {
        let start = pairs.len();
        for better in &position.moves {
            for worse in &position.moves {
                let gap = better.teacher - worse.teacher;
                if gap >= MIN_GAP {
                    pairs.push(Pair {
                        better,
                        worse,
                        terms: std::array::from_fn(|i| f64::from(better.terms[i] - worse.terms[i])),
                        pattern: f64::from(better.pattern - worse.pattern),
                        weight: f64::from(gap.min(64)) / 32.0,
                    });
                }
            }
        }
        let count = (pairs.len() - start) as f64;
        for pair in &mut pairs[start..] {
            pair.weight /= count;
        }
    }
    pairs
}

fn logits(pair: &Pair<'_>, weights: &[f64; 8]) -> f64 {
    (pair.pattern
        + pair
            .terms
            .iter()
            .zip(weights)
            .map(|(value, weight)| value * weight)
            .sum::<f64>())
        / TEMPERATURE
}

fn score(mv: &Move, weights: &[i32; 8]) -> i32 {
    model_score_in_discs(
        mv.pattern
            + mv.terms
                .iter()
                .zip(weights)
                .map(|(a, b)| a * b)
                .sum::<i32>(),
    )
}

fn loss(data: &[Pair<'_>], weights: &[i32; 8]) -> f64 {
    data.iter()
        .map(|p| {
            let gap = score(p.better, weights) - score(p.worse, weights);
            p.weight
                * (-f64::from(gap * MODEL_UNITS_PER_DISC) / TEMPERATURE)
                    .exp()
                    .ln_1p()
        })
        .sum()
}

fn fit(data: &[Pair<'_>], validation: &[Pair<'_>], prior: [i32; 8]) -> [i32; 8] {
    if data.is_empty() || validation.is_empty() {
        return prior;
    }
    // Optimize smooth logits before tuning integer weights against rounded scores.
    let mut weights = prior.map(f64::from);
    let total: f64 = data.iter().map(|p| p.weight).sum();
    for _ in 0..160 {
        let mut grad = [0.0; 8];
        for pair in data {
            let error = pair.weight / (1.0 + logits(pair, &weights).exp()) / TEMPERATURE;
            for i in TUNED {
                grad[i] += error * pair.terms[i];
            }
        }
        for i in TUNED {
            let base = f64::from(prior[i]);
            let slack = base.abs() / 2.0;
            weights[i] = (weights[i]
                + 16.0 * (grad[i] / total - BASELINE_MARGIN * (weights[i] - base)))
                .clamp(base - slack, base + slack);
        }
    }
    let mut fitted = [0.0, 0.25, 0.5, 0.75, 1.0]
        .into_iter()
        .map(|blend| {
            std::array::from_fn(|i| {
                let base = f64::from(prior[i]);
                (base + blend * (weights[i] - base)).round() as i32
            })
        })
        .min_by(|a, b| loss(data, a).total_cmp(&loss(data, b)))
        .unwrap();
    let mut fitted_loss = loss(data, &fitted);
    for _ in 0..2 {
        for i in TUNED {
            for delta in [-1, 1] {
                let mut trial = fitted;
                trial[i] += delta;
                if (trial[i] - prior[i]).abs() > (prior[i].abs() + 1) / 2 {
                    continue;
                }
                let trial_loss = loss(data, &trial);
                if trial_loss < fitted_loss {
                    fitted = trial;
                    fitted_loss = trial_loss;
                }
            }
        }
    }
    [
        prior,
        std::array::from_fn(|i| (prior[i] + fitted[i]) / 2),
        fitted,
    ]
    .into_iter()
    .min_by(|a, b| loss(validation, a).total_cmp(&loss(validation, b)))
    .unwrap()
}

fn report(data: &[Position], phase: usize, prior: &[i32; 8], weights: &[i32; 8]) {
    let data: Vec<_> = data.iter().filter(|p| p.phase == phase).collect();
    let hits = |weights: &[i32; 8]| {
        data.iter()
            .filter(|pos| {
                let best = pos.moves.iter().map(|m| m.teacher).max().unwrap();
                let chosen = pos.moves.iter().max_by_key(|m| score(m, weights)).unwrap();
                chosen.teacher == best
            })
            .count()
    };
    let regret = |weights: &[i32; 8]| {
        data.iter()
            .map(|pos| {
                let chosen = pos.moves.iter().max_by_key(|m| score(m, weights)).unwrap();
                pos.moves.iter().map(|m| m.teacher).max().unwrap() - chosen.teacher
            })
            .sum::<i32>() as f64
            / data.len().max(1) as f64
    };
    eprintln!(
        "XOT phase {phase}: n={} top-1 {} -> {} mean teacher regret (discs) {:.2} -> {:.2}",
        data.len(),
        hits(prior),
        hits(weights),
        regret(prior) / f64::from(MODEL_UNITS_PER_DISC),
        regret(weights) / f64::from(MODEL_UNITS_PER_DISC)
    );
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [games, depth, seed, threads, xot, output] = args.as_slice() else {
        return Err("usage: fit_phase_rank GAMES DEPTH SEED THREADS XOT OUTPUT".into());
    };
    let (games, depth, seed, threads): (usize, u8, u64, usize) = (
        games.parse()?,
        depth.parse()?,
        seed.parse()?,
        threads.parse()?,
    );
    if games < 40 || !(4..=10).contains(&depth) || threads == 0 {
        return Err("GAMES >= 40, DEPTH 4..=10 and THREADS >= 1 required".into());
    }
    let xot = xot_positions(xot, seed)?;
    let mut seen: HashSet<_> = xot.iter().map(|board| board.canonical()).collect();
    let (mut train, mut validation) = (Vec::new(), Vec::new());
    for game in 0..games {
        let split = if game.is_multiple_of(8) {
            &mut validation
        } else {
            &mut train
        };
        for board in game_positions(game, seed) {
            if seen.insert(board.canonical()) {
                split.push(board);
            }
        }
    }
    eprintln!(
        "label depth {depth}: training={}, validation={}, held-out XOT={}",
        train.len(),
        validation.len(),
        xot.len()
    );
    let train = label_set(&train, depth, threads);
    let validation = label_set(&validation, depth, threads);
    let xot = label_set(&xot, depth, threads);
    let mut weights = PHASE_WEIGHTS;
    for (phase, phase_weights) in weights.iter_mut().enumerate() {
        let prior = *phase_weights;
        let train = pairs(&train, phase);
        let validation = pairs(&validation, phase);
        *phase_weights = fit(&train, &validation, prior);
        eprintln!(
            "phase {phase}: {} train pairs, {} validation pairs, loss {:.2} -> {:.2}, weights {:?}",
            train.len(),
            validation.len(),
            loss(&validation, &prior),
            loss(&validation, phase_weights),
            phase_weights,
        );
        report(&xot, phase, &prior, phase_weights);
    }
    let mut source = String::from("pub const PHASE_WEIGHTS: [[i32; 8]; 4] = [\n");
    for phase in &weights {
        source.push_str(&format!("    {phase:?},\n"));
    }
    source.push_str("];\n");
    std::fs::write(output, source)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_loss_uses_the_rounded_scores_of_both_moves() {
        let loss_with_patterns = |better, worse| {
            let data = [Position {
                phase: 0,
                moves: vec![
                    Move {
                        terms: [0; 8],
                        pattern: better,
                        teacher: MIN_GAP,
                    },
                    Move {
                        terms: [0; 8],
                        pattern: worse,
                        teacher: 0,
                    },
                ],
            }];
            loss(&pairs(&data, 0), &[0; 8])
        };
        assert!(loss_with_patterns(4, 3) < loss_with_patterns(3, 2));
    }
}
