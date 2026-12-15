//! Fit static pattern residuals from self-play or per-move XOT search labels.
//! cargo run --release --example fit_patterns -- GAMES SEED THREADS OUTPUT [XOT DEPTH]

use pentimento::board::{Board, Color, Square, squares};
use pentimento::eval::patterns::{
    FEATURES, LEGACY_WEIGHTS_PER_PHASE, MODEL_PHASES, PHASES, STATES, WEIGHTS_PER_PHASE, indices,
    model_phase,
};
use pentimento::eval::{evaluate, evaluate_handcrafted, evaluation_terms};
use pentimento::perft::Rule;
use pentimento::search::{Limits, TERMINAL_UNIT, search_with_table};
use pentimento::solver;
use pentimento::tt::TranspositionTable;
use std::collections::HashSet;
use std::error::Error;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const EXACT_EMPTIES: u32 = 10;
const TEACHER_EXACT_EMPTIES: u32 = 11;
const DISC_UNIT: i16 = 8;
const EPOCHS: usize = 12;
const BLENDS: [f32; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
const PRIOR: &[u8; PHASES * WEIGHTS_PER_PHASE] = include_bytes!("../src/eval/patterns-v2.bin");

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut bits = self.0;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        bits ^ (bits >> 31)
    }
}

#[derive(Clone, Copy)]
struct Sample {
    features: [i32; FEATURES],
    phase: usize,
    residual: i16,
    target: i16,
}

// A signed index ties color swaps and, for edges, ties reversals in the same table.
fn feature_map() -> Vec<i32> {
    fn transform(mut id: usize, cells: usize) -> (usize, usize) {
        let mut swapped = 0;
        let mut symmetric = 0;
        for power in 0..cells {
            let digit = id % 3;
            id /= 3;
            swapped += ((3 - digit) % 3) * 3usize.pow(power as u32);
            let square = if cells == 9 {
                (power % 3) * 3 + power / 3
            } else {
                cells - 1 - power
            };
            symmetric += digit * 3usize.pow(square as u32);
        }
        (swapped, symmetric)
    }
    (0..WEIGHTS_PER_PHASE)
        .map(|index| {
            let offset = if index >= LEGACY_WEIGHTS_PER_PHASE {
                LEGACY_WEIGHTS_PER_PHASE
            } else {
                index / STATES * STATES
            };
            let id = index - offset;
            let cells = if offset == LEGACY_WEIGHTS_PER_PHASE {
                9
            } else {
                8
            };
            let (swapped, symmetric) = transform(id, cells);
            let (own, other) = if offset != STATES {
                (
                    id.min(symmetric),
                    swapped.min(transform(symmetric, cells).0),
                )
            } else {
                (id, swapped)
            };
            match own.cmp(&other) {
                std::cmp::Ordering::Less => (offset + own + 1) as i32,
                std::cmp::Ordering::Greater => -((offset + other + 1) as i32),
                std::cmp::Ordering::Equal => 0,
            }
        })
        .collect()
}

fn static_score(board: Board) -> i32 {
    let moves = board.moves();
    if moves != 0 {
        return evaluate_handcrafted(board, moves);
    }
    let passed = board.passed();
    let moves = passed.moves();
    if moves != 0 {
        -evaluate_handcrafted(passed, moves)
    } else {
        let (own, other) = board.bitboards();
        (own.count_ones() as i32 - other.count_ones() as i32) * 1_000
    }
}

fn choose(board: Board, moves: u64, rng: &mut Rng) -> Square {
    let roll = rng.next();
    if board.count() < 10 || roll.is_multiple_of(8) {
        return squares(moves)
            .nth((roll >> 32) as usize % moves.count_ones() as usize)
            .unwrap();
    }
    squares(moves)
        .max_by_key(|&square| {
            let child = board.play(square);
            let replies = child.moves();
            let score = squares(replies)
                .map(|reply| static_score(child.play(reply)))
                .min()
                .unwrap_or_else(|| -static_score(child));
            score + (rng.next() % 9) as i32 - 4
        })
        .unwrap()
}

fn handcrafted_score(board: Board, moves: u64) -> i16 {
    let (_, pattern) = evaluation_terms(board, moves);
    (evaluate(board, moves) - pattern) as i16
}

fn play_game(seed: u64, game: usize, map: &[i32]) -> Vec<Sample> {
    let mut rng = Rng(seed ^ (game as u64).wrapping_mul(0xd1b5_4a32_d192_ed03));
    let (mut board, mut black) = (Board::start(), true);
    let mut samples = Vec::with_capacity(52);
    loop {
        let moves = board.moves();
        let empties = 64 - board.count();
        if (moves != 0 && board.count() >= 8) || empties <= EXACT_EMPTIES {
            samples.push((
                black,
                Sample {
                    features: indices(board).map(|id| map[usize::from(id)]),
                    phase: model_phase(empties),
                    residual: -handcrafted_score(board, moves),
                    target: 0,
                },
            ));
        }
        if empties <= EXACT_EMPTIES || (moves == 0 && !board.can_pass()) {
            let margin = i16::from(solver::solve(board).map_or_else(
                || {
                    let (own, other) = board.bitboards();
                    own.count_ones() as i8 - other.count_ones() as i8
                },
                |solution| solution.margin,
            ));
            return samples
                .into_iter()
                .map(|(turn, mut sample)| {
                    sample.target = if turn == black { margin } else { -margin } * DISC_UNIT;
                    sample.residual += sample.target;
                    sample
                })
                .collect();
        }
        board = if moves == 0 {
            board.passed()
        } else {
            board.play(choose(board, moves, &mut rng))
        };
        black = !black;
    }
}

fn xot_games(path: &str, games: usize, seed: u64) -> Result<Vec<Vec<Board>>, Box<dyn Error>> {
    let mut openings = Vec::new();
    let mut seen = HashSet::new();
    for line in std::fs::read_to_string(path)?
        .lines()
        .filter(|line| !line.trim().is_empty())
    {
        let line = line.trim().as_bytes();
        if line.len() != 16 {
            return Err("expected compact eight-move XOT openings".into());
        }
        let mut board = Board::start();
        for token in line.as_chunks::<2>().0 {
            let square = Square::parse(std::str::from_utf8(token)?).ok_or("invalid XOT square")?;
            if board.moves() & square.bit() == 0 {
                return Err("illegal XOT move".into());
            }
            board = board.play(square);
        }
        if seen.insert(board.canonical()) {
            openings.push(board);
        }
    }
    if games > openings.len() {
        return Err(format!(
            "requested {games} games, only {} distinct XOT positions",
            openings.len()
        )
        .into());
    }
    let mut rng = Rng(seed);
    for i in (1..openings.len()).rev() {
        openings.swap(i, rng.next() as usize % (i + 1));
    }
    seen.clear();
    Ok(openings
        .into_iter()
        .take(games)
        .map(|mut board| {
            let targets = [
                8,
                9 + (rng.next() % 4) as u32,
                17 + (rng.next() % 8) as u32,
                25 + (rng.next() % 8) as u32,
                33 + (rng.next() % 8) as u32,
                41 + (rng.next() % 8) as u32,
                49 + (rng.next() % 4) as u32,
            ];
            let mut positions = Vec::with_capacity(targets.len());
            while 64 - board.count() >= targets[0] {
                let moves = board.moves();
                if moves.count_ones() >= 2
                    && targets.contains(&(64 - board.count()))
                    && seen.insert(board.canonical())
                {
                    positions.push(board);
                }
                board = if moves != 0 {
                    board.play(choose(board, moves, &mut rng))
                } else if board.can_pass() {
                    board.passed()
                } else {
                    break;
                };
            }
            positions
        })
        .collect())
}

fn label_moves(
    board: Board,
    depth: u8,
    map: &[i32],
    table: &mut TranspositionTable,
) -> Vec<Sample> {
    let stop = AtomicBool::new(false);
    squares(board.moves())
        .map(|square| {
            let child = board.play(square);
            let empties = 64 - child.count();
            let target = if let Some(solution) =
                (empties <= TEACHER_EXACT_EMPTIES).then(|| solver::solve(child).unwrap())
            {
                i16::from(solution.margin) * DISC_UNIT
            } else {
                let mut score = 0;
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
                    table,
                    |iteration| score = iteration.score,
                );
                if score.abs() >= TERMINAL_UNIT {
                    (score / TERMINAL_UNIT) as i16 * DISC_UNIT
                } else {
                    score as i16
                }
            };
            Sample {
                features: indices(child).map(|id| map[usize::from(id)]),
                phase: model_phase(empties),
                residual: target - handcrafted_score(child, child.moves()),
                target,
            }
        })
        .collect()
}

fn initial_weights(map: &[i32]) -> Vec<Vec<f32>> {
    PRIOR
        .as_chunks::<WEIGHTS_PER_PHASE>()
        .0
        .iter()
        .flat_map(|phase| std::iter::repeat_n(phase, MODEL_PHASES / PHASES))
        .map(|phase| {
            let mut weights = vec![0.0; WEIGHTS_PER_PHASE + 1];
            for (&value, &index) in phase.iter().zip(map) {
                weights[index.unsigned_abs() as usize] =
                    f32::from(value as i8) * index.signum() as f32;
            }
            weights
        })
        .collect()
}

fn fit(samples: &[Sample], seed: u64, initial: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut weights = initial.to_vec();
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut rng = Rng(seed);
    for epoch in 0..EPOCHS {
        for i in (1..order.len()).rev() {
            order.swap(i, rng.next() as usize % (i + 1));
        }
        let step = 0.008 / (1.0 + epoch as f32 * 0.12);
        for &index in &order {
            let sample = samples[index];
            let weights = &mut weights[sample.phase];
            let prediction: f32 = sample
                .features
                .iter()
                .map(|&f| weights[f.unsigned_abs() as usize] * f.signum() as f32)
                .sum();
            let delta = (f32::from(sample.residual) - prediction).clamp(-160.0, 160.0) * step;
            for &feature in &sample.features {
                let id = feature.unsigned_abs() as usize;
                let weight = &mut weights[id];
                *weight += delta * feature.signum() as f32
                    - (*weight - initial[sample.phase][id]) * step * 0.008;
            }
        }
    }
    weights
}

fn quantize(weights: &[f32], initial: &[f32], blend: f32) -> Vec<i8> {
    weights
        .iter()
        .zip(initial)
        .map(|(&weight, &base)| {
            (base + (weight - base) * blend)
                .round()
                .clamp(-127.0, 127.0) as i8
        })
        .collect()
}

fn residual_error(sample: &Sample, weights: &[i8]) -> i32 {
    let prediction: i32 = sample
        .features
        .iter()
        .map(|&f| i32::from(weights[f.unsigned_abs() as usize]) * f.signum())
        .sum();
    i32::from(sample.residual) - prediction
}

fn ranking(groups: &[&[Sample]], weights: &[i8]) -> (usize, i64) {
    let mut hits = 0;
    let mut regret = 0;
    for group in groups {
        let best = group.iter().map(|sample| sample.target).min().unwrap();
        let chosen = group
            .iter()
            .min_by_key(|sample| i32::from(sample.target) - residual_error(sample, weights))
            .unwrap()
            .target;
        hits += usize::from(best == chosen);
        regret += i64::from(chosen - best);
    }
    (hits, regret)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [games, seed, threads, output, options @ ..] = args.as_slice() else {
        return Err("usage: fit_patterns GAMES SEED THREADS OUTPUT [XOT DEPTH]".into());
    };
    let (games, seed, threads): (usize, u64, usize) =
        (games.parse()?, seed.parse()?, threads.parse()?);
    if games < 100 || threads == 0 {
        return Err("GAMES must be at least 100 and THREADS must be positive".into());
    }
    let teacher = match options {
        [] => None,
        [xot, depth] => {
            let depth = depth.parse::<u8>()?;
            if !(1..=10).contains(&depth) {
                return Err("DEPTH must be between 1 and 10".into());
            }
            Some((xot_games(xot, games, seed)?, depth))
        }
        _ => return Err("expected XOT and DEPTH together".into()),
    };
    let map = feature_map();
    let done = AtomicUsize::new(0);
    let (train, validation, test) = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads.min(games))
            .map(|worker| {
                let (map, done, teacher) = (&map, &done, &teacher);
                scope.spawn(move || {
                    let mut games_in_worker = Vec::new();
                    for game in (worker..games).step_by(threads) {
                        let groups = if let Some((positions, depth)) = teacher {
                            let mut table = TranspositionTable::new(1).unwrap();
                            let depth = *depth + u8::from(game % 10 == 1);
                            positions[game]
                                .iter()
                                .map(|&board| label_moves(board, depth, map, &mut table))
                                .collect()
                        } else {
                            vec![play_game(seed, game, map)]
                        };
                        games_in_worker.push((game, groups));
                        let completed = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if completed.is_multiple_of(2_000) || completed == games {
                            eprintln!("generated {completed}/{games} games");
                        }
                    }
                    games_in_worker
                })
            })
            .collect();
        let mut all: Vec<_> = handles
            .into_iter()
            .flat_map(|handle| handle.join().unwrap())
            .collect();
        all.sort_unstable_by_key(|(game, _)| *game);
        let (mut train, mut validation, mut test) = (Vec::new(), Vec::new(), Vec::new());
        for (game, samples) in all {
            match game % 10 {
                0 => validation.extend(samples.into_iter().flatten()),
                1 => test.extend(samples),
                _ => train.extend(samples.into_iter().flatten()),
            }
        }
        (train, validation, test)
    });
    eprintln!(
        "samples train={} validation={} test={}",
        train.len(),
        validation.len(),
        test.iter().map(Vec::len).sum::<usize>()
    );
    let initial = initial_weights(&map);
    let weights = fit(&train, seed, &initial);
    let mut bytes = Vec::with_capacity(MODEL_PHASES * WEIGHTS_PER_PHASE);
    for (phase, weights) in weights.iter().enumerate() {
        let val: Vec<_> = validation.iter().filter(|s| s.phase == phase).collect();
        let test_samples: Vec<_> = test.iter().flatten().filter(|s| s.phase == phase).collect();
        let (blend, fitted, _) = BLENDS
            .into_iter()
            .map(|blend| {
                let quantized = quantize(weights, &initial[phase], blend);
                let loss: f64 = val
                    .iter()
                    .map(|s| f64::from(residual_error(s, &quantized)).powi(2))
                    .sum();
                (blend, quantized, loss)
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .unwrap();
        let initial = quantize(&initial[phase], &initial[phase], 0.0);
        let base: f64 = test_samples
            .iter()
            .map(|s| f64::from(residual_error(s, &initial)).powi(2))
            .sum();
        let fitted_loss: f64 = test_samples
            .iter()
            .map(|s| f64::from(residual_error(s, &fitted)).powi(2))
            .sum();
        if test_samples.is_empty() {
            eprintln!("phase {phase} blend {blend:.2}, no held-out samples");
        } else {
            eprintln!(
                "phase {phase} blend {blend:.2} test n={} RMSE {:.2} -> {:.2}",
                test_samples.len(),
                (base / test_samples.len() as f64).sqrt(),
                (fitted_loss / test_samples.len() as f64).sqrt()
            );
        }
        if teacher.is_some() && !test_samples.is_empty() {
            let groups: Vec<_> = test
                .iter()
                .filter(|group| group.first().is_some_and(|sample| sample.phase == phase))
                .map(Vec::as_slice)
                .collect();
            let (old_hits, old_regret) = ranking(&groups, &initial);
            let (new_hits, new_regret) = ranking(&groups, &fitted);
            let count = groups.len();
            eprintln!(
                "phase {phase} held-out XOT n={count} top-1 {old_hits} -> {new_hits}, mean regret {:.2} -> {:.2}",
                old_regret as f64 / count as f64,
                new_regret as f64 / count as f64
            );
        }
        bytes.extend(
            map.iter()
                .map(|&f| (fitted[f.unsigned_abs() as usize] * f.signum() as i8) as u8),
        );
    }
    std::fs::write(output, bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untouched_model_phases_export_the_original_weights() {
        let map = feature_map();
        for (phase, weights) in initial_weights(&map).iter().enumerate() {
            let offset = phase / 2 * WEIGHTS_PER_PHASE;
            let prior = &PRIOR[offset..offset + WEIGHTS_PER_PHASE];
            let quantized = quantize(weights, weights, 0.0);
            assert!(map.iter().zip(prior).all(|(&feature, &expected)| {
                (quantized[feature.unsigned_abs() as usize] * feature.signum() as i8) as u8
                    == expected
            }));
        }
    }
}
