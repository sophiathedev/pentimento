//! Fit static pattern residuals from Pentimento self-play.
//! cargo run --release --example fit_patterns -- GAMES SEED THREADS OUTPUT

use pentimento::board::{Board, Square, squares};
use pentimento::eval::evaluate_handcrafted;
use pentimento::eval::patterns::{PHASES, STATES, WEIGHTS_PER_PHASE, indices, phase};
use pentimento::solver;
use std::error::Error;
use std::sync::atomic::{AtomicUsize, Ordering};

const EXACT_EMPTIES: u32 = 10;
const DISC_UNIT: i16 = 8;
const EPOCHS: usize = 12;
const BLENDS: [f32; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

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
    features: [i16; 12],
    phase: usize,
    residual: i16,
}

// A signed index ties color swaps and, for edges, ties reversals in the same table.
fn feature_map() -> Vec<i16> {
    fn transform(mut id: usize) -> (usize, usize) {
        let mut swapped = 0;
        let mut reversed = 0;
        for power in 0..8 {
            let digit = id % 3;
            id /= 3;
            swapped += ((3 - digit) % 3) * 3usize.pow(power);
            reversed = 3 * reversed + digit;
        }
        (swapped, reversed)
    }
    (0..WEIGHTS_PER_PHASE)
        .map(|index| {
            let id = index % STATES;
            let offset = index - id;
            let (swapped, reversed) = transform(id);
            let (own, other) = if offset == 0 {
                (id.min(reversed), swapped.min(transform(reversed).0))
            } else {
                (id, swapped)
            };
            match own.cmp(&other) {
                std::cmp::Ordering::Less => (offset + own + 1) as i16,
                std::cmp::Ordering::Greater => -((offset + other + 1) as i16),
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

fn play_game(seed: u64, game: usize, map: &[i16]) -> Vec<Sample> {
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
                    phase: phase(empties),
                    residual: -(evaluate_handcrafted(board, moves) as i16),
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
                    sample.residual += if turn == black { margin } else { -margin } * DISC_UNIT;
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

fn fit(samples: &[Sample], seed: u64) -> Vec<Vec<f32>> {
    let mut weights = vec![vec![0.0; WEIGHTS_PER_PHASE + 1]; PHASES];
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut rng = Rng(seed);
    for epoch in 0..EPOCHS {
        for i in (1..order.len()).rev() {
            order.swap(i, rng.next() as usize % (i + 1));
        }
        let step = 0.014 / (1.0 + epoch as f32 * 0.12);
        for &index in &order {
            let sample = samples[index];
            let weights = &mut weights[sample.phase];
            let prediction: f32 = sample
                .features
                .iter()
                .map(|&f| weights[usize::from(f.unsigned_abs())] * f.signum() as f32)
                .sum();
            let delta = (f32::from(sample.residual) - prediction).clamp(-160.0, 160.0) * step;
            for &feature in &sample.features {
                let weight = &mut weights[usize::from(feature.unsigned_abs())];
                *weight += delta * feature.signum() as f32 - *weight * step * 0.008;
            }
        }
    }
    weights
}

fn quantize(weights: &[f32], blend: f32) -> Vec<i8> {
    weights
        .iter()
        .map(|weight| (weight * blend).round().clamp(-127.0, 127.0) as i8)
        .collect()
}

fn error(sample: &Sample, weights: &[i8]) -> f64 {
    let prediction: i32 = sample
        .features
        .iter()
        .map(|&f| i32::from(weights[usize::from(f.unsigned_abs())]) * i32::from(f.signum()))
        .sum();
    f64::from(i32::from(sample.residual) - prediction).powi(2)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [games, seed, threads, output] = args.as_slice() else {
        return Err("usage: fit_patterns GAMES SEED THREADS OUTPUT".into());
    };
    let (games, seed, threads): (usize, u64, usize) =
        (games.parse()?, seed.parse()?, threads.parse()?);
    if games < 100 || threads == 0 {
        return Err("GAMES must be at least 100 and THREADS must be positive".into());
    }
    let map = feature_map();
    let done = AtomicUsize::new(0);
    let (train, validation, test) = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads.min(games))
            .map(|worker| {
                let (map, done) = (&map, &done);
                scope.spawn(move || {
                    let mut games_in_worker = Vec::new();
                    for game in (worker..games).step_by(threads) {
                        games_in_worker.push((game, play_game(seed, game, map)));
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
                0 => validation.extend(samples),
                1 => test.extend(samples),
                _ => train.extend(samples),
            }
        }
        (train, validation, test)
    });
    eprintln!(
        "samples train={} validation={} test={}",
        train.len(),
        validation.len(),
        test.len()
    );
    let weights = fit(&train, seed);
    let mut bytes = Vec::with_capacity(PHASES * WEIGHTS_PER_PHASE);
    for (phase, weights) in weights.iter().enumerate() {
        let val: Vec<_> = validation.iter().filter(|s| s.phase == phase).collect();
        let test: Vec<_> = test.iter().filter(|s| s.phase == phase).collect();
        let (blend, fitted, _) = BLENDS
            .into_iter()
            .map(|blend| {
                let quantized = quantize(weights, blend);
                let loss: f64 = val.iter().map(|s| error(s, &quantized)).sum();
                (blend, quantized, loss)
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .unwrap();
        let base: f64 = test.iter().map(|s| f64::from(s.residual).powi(2)).sum();
        let fitted_loss: f64 = test.iter().map(|s| error(s, &fitted)).sum();
        eprintln!(
            "phase {phase} blend {blend:.2} test n={} RMSE {:.2} -> {:.2}",
            test.len(),
            (base / test.len() as f64).sqrt(),
            (fitted_loss / test.len() as f64).sqrt()
        );
        bytes.extend(
            map.iter()
                .map(|&f| (fitted[usize::from(f.unsigned_abs())] * f.signum() as i8) as u8),
        );
    }
    std::fs::write(output, bytes)?;
    Ok(())
}
