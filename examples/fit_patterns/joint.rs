use super::{
    DISC_UNIT, EDGE_X, Family, INNER_LINE, PHASE8, Rng, THIRD_LINE, feature_map, label_move,
    xot_games,
};
use pentimento::board::{Board, squares};
use pentimento::eval::patterns::{
    CORNER_2X5_STATES, CORNER_STATES, EDGE_X_STATES, EDW10_STATES, LEGACY_WEIGHTS_PER_PHASE,
    MODEL_PHASES, STATES, WEIGHTS_PER_PHASE, corner_2x5_indices, edge_x_indices, edw10_indices,
    indices, inner_line_indices, model_phase, phase, third_line_indices,
};
use pentimento::eval::{PHASE_WEIGHTS, evaluation_terms, model_score_in_discs};
use pentimento::tt::TranspositionTable;
use std::error::Error;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

#[path = "replay.rs"]
pub(super) mod replay;

const FAMILY_SIZES: [usize; 6] = [
    EDGE_X_STATES,
    CORNER_2X5_STATES,
    CORNER_STATES,
    STATES,
    STATES,
    EDW10_STATES,
];
const CORNER_2X5: &[u8] = include_bytes!("../../src/eval/patterns-corner-2x5.bin");
const BASE_FEATURES: usize = 24;
const FEATURES: usize = BASE_FEATURES + 8;
const EPOCHS: usize = 14;

struct Sample {
    features: [i32; FEATURES],
    phase: usize,
    fixed: i32,
    target: i16,
    terminal: bool,
    played: bool,
}

fn feature_maps() -> [Vec<i32>; 6] {
    let corner3 = feature_map(Family::Original);
    let mut maps = [
        feature_map(Family::EdgeX),
        feature_map(Family::Corner2x5),
        corner3[LEGACY_WEIGHTS_PER_PHASE..].to_vec(),
        feature_map(Family::InnerLine),
        feature_map(Family::ThirdLine),
        (0..EDW10_STATES)
            .map(|id| {
                let mut raw = id;
                let mut swapped = 0;
                let mut factor = 1;
                for _ in 0..10 {
                    swapped += (3 - raw % 3) % 3 * factor;
                    raw /= 3;
                    factor *= 3;
                }
                (swapped as i32 - id as i32).signum() * (1 + id.min(swapped) as i32)
            })
            .collect(),
    ];
    let mut offset = 0;
    for (family, map) in maps.iter_mut().enumerate() {
        let source_offset = if family == 2 {
            LEGACY_WEIGHTS_PER_PHASE
        } else {
            0
        };
        for id in map {
            *id += id.signum() * (offset as i32 - source_offset as i32);
        }
        offset += FAMILY_SIZES[family];
    }
    maps
}

fn encode(board: Board, target: i16, maps: &[Vec<i32>; 6]) -> Sample {
    let moves = board.moves();
    let empties = 64 - board.count();
    let (handcrafted, _) = evaluation_terms(board, moves);
    let fixed = handcrafted
        .iter()
        .zip(PHASE_WEIGHTS[phase(empties)])
        .map(|(term, weight)| term * weight)
        .sum();
    let mut features = [0; FEATURES];
    let corner3 = indices(board);
    let groups: [&[u16]; 6] = [
        &edge_x_indices(board),
        &corner_2x5_indices(board),
        &corner3[12..],
        &inner_line_indices(board),
        &third_line_indices(board),
        &edw10_indices(board),
    ];
    let mut output = features.iter_mut();
    for (family, ids) in groups.into_iter().enumerate() {
        for &id in ids {
            let raw = usize::from(id)
                - if family == 2 {
                    LEGACY_WEIGHTS_PER_PHASE
                } else {
                    0
                };
            *output.next().unwrap() = maps[family][raw];
        }
    }
    Sample {
        features,
        phase: model_phase(empties),
        fixed,
        target,
        terminal: moves == 0 && !board.can_pass(),
        played: false,
    }
}

fn prior(maps: &[Vec<i32>; 6]) -> Vec<Vec<i8>> {
    (0..MODEL_PHASES)
        .map(|stage| {
            let slice = |file: &'static [u8], size| &file[stage * size..(stage + 1) * size];
            let original: [&[u8]; 5] = [
                slice(EDGE_X, EDGE_X_STATES),
                slice(CORNER_2X5, CORNER_2X5_STATES),
                &slice(PHASE8, WEIGHTS_PER_PHASE)[LEGACY_WEIGHTS_PER_PHASE..],
                slice(INNER_LINE, STATES),
                slice(THIRD_LINE, STATES),
            ];
            let mut weights = vec![0; 1 + FAMILY_SIZES.iter().sum::<usize>()];
            for (map, table) in maps.iter().zip(original) {
                for (&id, &byte) in map.iter().zip(table) {
                    if id > 0 {
                        weights[id as usize] = byte as i8;
                    }
                }
                assert!(map.iter().zip(table).all(|(&id, &byte)| i16::from(
                    weights[id.unsigned_abs() as usize]
                ) * id.signum() as i16
                    == i16::from(byte as i8)));
            }
            weights
        })
        .collect()
}

fn predict(sample: &Sample, weights: &[i8], features: usize) -> i32 {
    if sample.terminal {
        return i32::from(sample.target);
    }
    sample.fixed
        + sample.features[..features]
            .iter()
            .map(|&id| i32::from(weights[id.unsigned_abs() as usize]) * id.signum())
            .sum::<i32>()
}

// Keep the disc-score fit and add a capped penalty for inversions among close moves.
fn fit_rank_pairs(group: &[Sample], weights: &mut [f32], features: usize, step: f32, target: i16) {
    let estimate = |sample: &Sample, weights: &[f32]| {
        sample.fixed as f32
            + sample.features[..features]
                .iter()
                .map(|&id| weights[id.unsigned_abs() as usize] * id.signum() as f32)
                .sum::<f32>()
    };
    let Some(best) = group
        .iter()
        .filter(|sample| !sample.terminal && sample.target == target)
        .min_by(|a, b| estimate(a, weights).total_cmp(&estimate(b, weights)))
    else {
        return;
    };
    let rivals: Vec<_> = group
        .iter()
        .filter(|sample| {
            !sample.terminal && (2 * DISC_UNIT..=8 * DISC_UNIT).contains(&(sample.target - target))
        })
        .collect();
    let step = step * 0.35 / rivals.len().max(1) as f32;
    for rival in rivals {
        let gap = estimate(rival, weights) - estimate(best, weights);
        let margin = f32::from((rival.target - target).min(3 * DISC_UNIT));
        let adjustment = step * (margin - gap).clamp(0.0, 96.0);
        for &id in &best.features[..features] {
            weights[id.unsigned_abs() as usize] -= adjustment * id.signum() as f32;
        }
        for &id in &rival.features[..features] {
            weights[id.unsigned_abs() as usize] += adjustment * id.signum() as f32;
        }
    }
}

fn fit(
    train: &[Vec<Sample>],
    validation: &[Vec<Sample>],
    prior: &[Vec<i8>],
    features: usize,
    seed: u64,
    rank_moves: bool,
    phase_smoothing: f32,
) -> Vec<Vec<i8>> {
    let mut weights: Vec<Vec<f32>> = prior
        .iter()
        .map(|phase| phase.iter().copied().map(f32::from).collect())
        .collect();
    let mut order: Vec<_> = train.iter().collect();
    let mut rng = Rng(seed);
    let shared = if phase_smoothing > 0.0 {
        let mut seen = vec![vec![false; prior[0].len()]; prior.len()];
        for sample in train.iter().flatten().filter(|sample| !sample.terminal) {
            for &id in &sample.features[..features] {
                seen[sample.phase][id.unsigned_abs() as usize] = true;
            }
        }
        seen.windows(2)
            .map(|phases| {
                (1..prior[0].len())
                    .filter(|&id| phases[0][id] && phases[1][id])
                    .collect()
            })
            .collect::<Vec<Vec<usize>>>()
    } else {
        Vec::new()
    };
    for epoch in 0..EPOCHS {
        for i in (1..order.len()).rev() {
            order.swap(i, rng.next() as usize % (i + 1));
        }
        let decay = 1.0 + epoch as f32 * 0.18;
        let step = 0.018 / decay;
        for group in &order {
            let best = group.iter().map(|sample| sample.target).min().unwrap();
            let mistake = group
                .iter()
                .any(|sample| sample.played && sample.target - best >= 2 * DISC_UNIT);
            for sample in group.iter().filter(|sample| !sample.terminal) {
                let weights = &mut weights[sample.phase];
                let active = &sample.features[..features];
                let prediction = sample.fixed as f32
                    + active
                        .iter()
                        .map(|&id| weights[id.unsigned_abs() as usize] * id.signum() as f32)
                        .sum::<f32>();
                let importance = if sample.target - best <= 4 * DISC_UNIT {
                    1.0
                } else {
                    0.5
                };
                let delta = (f32::from(sample.target) - prediction).clamp(-96.0, 96.0)
                    * importance
                    * if mistake { 1.5 } else { 1.0 };
                for &id in active.iter().filter(|&&id| id != 0) {
                    let index = id.unsigned_abs() as usize;
                    let deviation = weights[index] - f32::from(prior[sample.phase][index]);
                    weights[index] += step * (delta * id.signum() as f32 - 0.08 * deviation);
                }
            }
            if rank_moves {
                fit_rank_pairs(group, &mut weights[group[0].phase], features, step, best);
            }
        }
        if !shared.is_empty() {
            smooth_phases(&mut weights, &shared, phase_smoothing / decay);
        }
    }
    weights
        .iter()
        .zip(prior)
        .enumerate()
        .map(|(stage, (weights, prior))| {
            let mut best = (i64::MAX, prior.clone());
            let samples: Vec<_> = validation
                .iter()
                .flatten()
                .filter(|sample| sample.phase == stage && !sample.terminal)
                .collect();
            for blend in [0.0, 0.25, 0.5, 0.75, 1.0] {
                let candidate: Vec<_> = weights
                    .iter()
                    .zip(prior)
                    .map(|(&weight, &base)| {
                        let base = f32::from(base);
                        (base + (weight - base) * blend)
                            .round()
                            .clamp(-127.0, 127.0) as i8
                    })
                    .collect();
                let loss = samples
                    .iter()
                    .map(|sample| {
                        i64::from(predict(sample, &candidate, features) - i32::from(sample.target))
                            .pow(2)
                    })
                    .sum();
                if loss < best.0 {
                    best = (loss, candidate);
                }
            }
            best.1
        })
        .collect()
}

fn smooth_phases(weights: &mut [Vec<f32>], shared: &[Vec<usize>], rate: f32) {
    // Use the same snapshot for both neighbors of a phase.
    let before = weights.to_vec();
    for (phase, ids) in shared.iter().enumerate() {
        for &id in ids {
            let delta = rate * (before[phase + 1][id] - before[phase][id]);
            weights[phase][id] += delta;
            weights[phase + 1][id] -= delta;
        }
    }
}

fn report(name: &str, groups: &[Vec<Sample>], weights: &[Vec<i8>], features: usize) {
    let mut overall = (0, 0, 0);
    for (phase, weights) in weights.iter().enumerate() {
        let mut count = 0;
        let mut hits = 0;
        let mut regret = 0;
        let mut n = 0;
        let mut error = 0;
        for group in groups.iter().filter(|group| group[0].phase == phase) {
            let best = group.iter().map(|s| s.target).min().unwrap();
            let chosen = group
                .iter()
                .min_by_key(|s| model_score_in_discs(predict(s, weights, features)))
                .unwrap();
            count += 1;
            hits += usize::from(best == chosen.target);
            regret += i64::from(chosen.target - best);
            for sample in group.iter().filter(|sample| !sample.terminal) {
                error +=
                    i64::from(predict(sample, weights, features) - i32::from(sample.target)).pow(2);
                n += 1;
            }
        }
        if count == 0 {
            continue;
        }
        overall.0 += count;
        overall.1 += hits;
        overall.2 += regret;
        eprintln!(
            "{name} phase={phase} positions={count} top1={hits} regret={:.3} rmse={:.3}",
            regret as f64 / count as f64 / f64::from(DISC_UNIT),
            (error as f64 / n.max(1) as f64).sqrt() / f64::from(DISC_UNIT),
        );
    }
    let (count, hits, regret) = overall;
    eprintln!(
        "{name} overall positions={count} top1={hits} regret={:.3}",
        regret as f64 / count as f64 / f64::from(DISC_UNIT)
    );
}

fn export(
    output: &Path,
    weights: &[Vec<i8>],
    maps: &[Vec<i32>; 6],
    with_edw10: bool,
) -> std::io::Result<()> {
    std::fs::create_dir_all(output)?;
    for (family, name) in [
        "patterns-edge-x.bin",
        "patterns-corner-2x5.bin",
        "patterns-phase8.bin",
        "patterns-inner-line.bin",
        "patterns-third-line.bin",
        "patterns-edw10.bin",
    ]
    .into_iter()
    .enumerate()
    .take(5 + usize::from(with_edw10))
    {
        let mut bytes = Vec::new();
        for (stage, weights) in weights.iter().enumerate() {
            if family == 2 {
                let start = stage * WEIGHTS_PER_PHASE;
                bytes.extend_from_slice(&PHASE8[start..start + LEGACY_WEIGHTS_PER_PHASE]);
            }
            bytes.extend(maps[family].iter().map(|&id| {
                (i16::from(weights[id.unsigned_abs() as usize]) * id.signum() as i16) as u8
            }));
        }
        std::fs::write(output.join(name), bytes)?;
    }
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    let [games, seed, threads, output, xot, depth] = args else {
        return Err("usage: fit_patterns --joint GAMES SEED THREADS OUTPUT_DIR XOT DEPTH".into());
    };
    let (games, seed, threads, depth): (usize, u64, usize, u8) = (
        games.parse()?,
        seed.parse()?,
        threads.parse()?,
        depth.parse()?,
    );
    if games < 100 || threads == 0 || !(1..=10).contains(&depth) {
        return Err("require GAMES >= 100, THREADS > 0 and DEPTH between 1 and 10".into());
    }
    let output = Path::new(output);
    let games_data = xot_games(xot, games, seed)?;
    let maps = feature_maps();
    let prior = prior(&maps);
    let done = AtomicUsize::new(0);
    eprintln!(
        "labeling games={games} seed={seed} threads={threads} depth={depth}/{}",
        depth + 1
    );
    let mut labeled = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.min(games))
            .map(|worker| {
                let (games_data, maps, done) = (&games_data, &maps, &done);
                scope.spawn(move || {
                    let mut table = TranspositionTable::new(1).unwrap();
                    let mut result = Vec::new();
                    for game in (worker..games).step_by(threads) {
                        let depth = depth + u8::from(game % 10 == 1);
                        let groups = games_data[game]
                            .positions
                            .iter()
                            .map(|&board| {
                                squares(board.moves())
                                    .map(|square| {
                                        let child = board.play(square);
                                        let target = label_move(child, depth, &mut table);
                                        encode(child, target, maps)
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .collect::<Vec<_>>();
                        result.push((game, groups));
                        let count = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if count.is_multiple_of(200) || count == games {
                            eprintln!("labeled {count}/{games} games");
                        }
                    }
                    result
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>()
    });
    labeled.sort_unstable_by_key(|(game, _)| *game);
    let mut train = Vec::new();
    let mut validation = Vec::new();
    let mut test = Vec::new();
    let mut openings = String::new();
    for (game, groups) in labeled {
        match game % 10 {
            0 => validation.extend(groups),
            1 => {
                test.extend(groups);
                let opening = &games_data[game].opening;
                for index in (0..opening.len()).step_by(2) {
                    if index != 0 {
                        openings.push(' ');
                    }
                    openings.push_str(&opening[index..index + 2]);
                }
                openings.push('\n');
            }
            _ => train.extend(groups),
        }
    }
    eprintln!(
        "positions train={} validation={} test={}",
        train.len(),
        validation.len(),
        test.len()
    );
    report("baseline", &test, &prior, BASE_FEATURES);
    for (name, features) in [("joint", BASE_FEATURES), ("edw10", FEATURES)] {
        let weights = fit(&train, &validation, &prior, features, seed, false, 0.0);
        report(name, &test, &weights, features);
        export(&output.join(name), &weights, &maps, features == FEATURES)?;
    }
    std::fs::write(output.join("held-out-openings.txt"), openings)?;
    std::fs::write(
        output.join("config.txt"),
        format!("games={games}\nseed={seed}\nthreads={threads}\ndepth={depth}\nxot={xot}\n"),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothing_uses_the_original_neighbors_and_only_shared_patterns() {
        let mut weights = vec![vec![8.0, 0.0], vec![32.0, 8.0], vec![64.0, 24.0]];
        smooth_phases(&mut weights, &[vec![1], vec![1]], 0.25);
        assert_eq!(
            weights,
            [vec![8.0, 2.0], vec![32.0, 10.0], vec![64.0, 20.0]]
        );
    }

    #[test]
    fn ranking_loss_moves_a_reversed_pair_toward_teacher_order() {
        let sample = |id, target| {
            let mut features = [0; FEATURES];
            features[0] = id;
            Sample {
                features,
                phase: 0,
                fixed: 0,
                target,
                terminal: false,
                played: false,
            }
        };
        let group = [
            sample(1, 0),
            sample(2, 2 * DISC_UNIT),
            sample(3, 12 * DISC_UNIT),
        ];
        let mut weights = [0.0, 4.0, -4.0, 0.0];
        fit_rank_pairs(&group, &mut weights, 1, 1.0, 0);
        assert!(weights[1] < 4.0 && weights[2] > -4.0);
        assert_eq!(weights[3], 0.0);
    }
    use pentimento::eval::evaluate;

    #[test]
    fn refit_prior_matches_the_engine() {
        let maps = feature_maps();
        let prior = prior(&maps);
        let mut board = Board::start();
        let mut rng = Rng(164_001);
        for _ in 0..60 {
            let moves = board.moves();
            if moves == 0 {
                if !board.can_pass() {
                    break;
                }
                board = board.passed();
                continue;
            }
            let sample = encode(board, 0, &maps);
            assert_eq!(
                predict(&sample, &prior[sample.phase], BASE_FEATURES),
                evaluate(board, moves)
            );
            let square = squares(moves)
                .nth((rng.next() % u64::from(moves.count_ones())) as usize)
                .unwrap();
            board = board.play(square);
        }
    }
}
