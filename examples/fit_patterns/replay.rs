use super::{BASE_FEATURES, Sample, encode, export, feature_maps, fit, prior, report};
use crate::{Rng, label_move, xot_openings};
use pentimento::board::{Board, Color, Square, squares};
use pentimento::eval::patterns::{MODEL_PHASES, model_phase};
use pentimento::tt::TranspositionTable;
use std::collections::{BTreeSet, HashSet};
use std::error::Error;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

#[path = "deep_labels.rs"]
mod deep_labels;
use deep_labels::{DeepLabels, MAX_LABEL_DEPTH};

const EARLY_XOT_MIN_EMPTIES: u32 = 45;
const EARLY_XOT_MAX_EMPTIES: u32 = 52;
const PHASE_SMOOTHING: f32 = 0.075;

struct Game {
    opening: Board,
    positions: Vec<(Board, Square)>,
    early_positions: Vec<(Board, Square)>,
}

fn diagram(value: &str) -> Result<(Board, Color), Box<dyn Error>> {
    let (cells, side) = value.split_once(' ').ok_or("expected diagram and side")?;
    let side = match side {
        "black" => Color::Black,
        "white" => Color::White,
        _ => return Err("invalid side".into()),
    };
    Ok((
        Board::from_diagram(cells, side).ok_or("invalid diagram")?,
        side,
    ))
}

// FastOthello records the absolute opening and final board, then all actions between them.
fn replay(line: &str, rng: &mut Rng, early_xot: bool) -> Result<Game, Box<dyn Error>> {
    let mut fields = line.split('\t');
    let (opening, mut side) = diagram(fields.next().ok_or("missing opening")?)?;
    let end = diagram(fields.next().ok_or("missing final position")?)?;
    let transcript = fields.next().ok_or("missing moves")?;
    if fields.next().is_some() || opening.count() != 12 || side != Color::Black {
        return Err("expected a 12-disc XOT game".into());
    }
    let mut board = opening;
    let mut early_positions = Vec::new();
    let mut phases: [Vec<_>; MODEL_PHASES] = std::array::from_fn(|_| Vec::new());
    for token in transcript.split_whitespace() {
        let moves = board.moves();
        if token == "pass" {
            if moves != 0 || !board.can_pass() {
                return Err("illegal pass".into());
            }
            board = board.passed();
        } else {
            let square = Square::parse(token).ok_or("invalid move")?;
            if moves & square.bit() == 0 {
                return Err(format!("illegal move {token}").into());
            }
            let empties = 64 - board.count();
            if !moves.is_power_of_two() {
                if (24..EARLY_XOT_MIN_EMPTIES).contains(&empties) {
                    phases[model_phase(empties - 1)].push((board, square));
                } else if early_xot
                    && (EARLY_XOT_MIN_EMPTIES..=EARLY_XOT_MAX_EMPTIES).contains(&empties)
                {
                    early_positions.push((board, square));
                }
            }
            board = board.play(square);
        }
        side = side.other();
    }
    if (board, side) != end || board.has_moves() || board.can_pass() {
        return Err("replay did not reach the recorded terminal position".into());
    }
    let mut positions = Vec::new();
    for (phase, samples) in phases.iter_mut().enumerate() {
        let count = samples
            .len()
            .min(if matches!(phase, 3 | 4) { 2 } else { 1 });
        for i in 0..count {
            let j = i + rng.next() as usize % (samples.len() - i);
            samples.swap(i, j);
            positions.push(samples[i]);
        }
    }
    Ok(Game {
        opening: opening.canonical(),
        positions,
        early_positions,
    })
}

pub(crate) enum ReplayMode {
    Standard,
    EarlyXot,
    RankMoves,
    SmoothPhases,
}

pub(crate) fn run(args: &[String], mode: ReplayMode) -> Result<(), Box<dyn Error>> {
    let early_xot = matches!(mode, ReplayMode::EarlyXot);
    let smooth_phases = matches!(mode, ReplayMode::SmoothPhases);
    let rank_moves = matches!(mode, ReplayMode::RankMoves) || smooth_phases;
    let [input, seed, threads, output, xot, depth] = args else {
        return Err(
            "usage: fit_patterns [--joint-replay|--joint-replay-xot|--joint-replay-rank|--joint-replay-smooth] GAMES_TSV SEED THREADS OUTPUT_DIR XOT DEPTH".into(),
        );
    };
    let (seed, threads, depth): (u64, usize, u8) =
        (seed.parse()?, threads.parse()?, depth.parse()?);
    if threads == 0 || !(2..=MAX_LABEL_DEPTH).contains(&depth) {
        return Err("require positive THREADS and DEPTH between 2 and 24".into());
    }
    let fixed_depth = depth >= 18;
    let test_depth = if fixed_depth { depth } else { depth + 2 };
    let mut rng = Rng(seed);
    let mut games = std::fs::read_to_string(input)?
        .lines()
        .enumerate()
        .map(|(i, line)| {
            replay(line, &mut rng, early_xot).map_err(|err| format!("{input}:{}: {err}", i + 1))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let played_openings: BTreeSet<_> = games.iter().map(|game| game.opening).collect();
    if played_openings.len() < 10 {
        return Err("at least ten distinct opening positions are needed".into());
    }
    let mut openings: Vec<_> = played_openings.iter().copied().collect();
    for i in (1..openings.len()).rev() {
        openings.swap(i, rng.next() as usize % (i + 1));
    }
    // Sort test and validation first so a transposition is never used for training too.
    let split = |board| match openings
        .iter()
        .position(|&opening| opening == board)
        .unwrap()
        % 10
    {
        0 => 0,
        1 => 1,
        _ => 2,
    };
    games.sort_by_key(|game| split(game.opening));
    let mut seen = HashSet::new();
    let visits: [usize; 3] = std::array::from_fn(|partition| {
        openings
            .iter()
            .filter(|&&board| split(board) == partition)
            .count()
    });
    for game in &mut games {
        game.positions
            .retain(|&(board, _)| seen.insert(board.canonical()));
        game.early_positions
            .retain(|&(board, _)| seen.insert(board.canonical()));
    }
    let maps = feature_maps();
    let prior = prior(&maps);
    let output = Path::new(output);
    let mut unseen = Vec::new();
    for (text, board) in xot_openings(xot)? {
        if !played_openings.contains(&board.canonical()) {
            let cells = text.as_bytes().as_chunks::<2>().0;
            for (i, square) in cells.iter().enumerate() {
                if i != 0 {
                    unseen.push(b' ');
                }
                unseen.extend_from_slice(square);
            }
            unseen.push(b'\n');
        }
    }
    if unseen.is_empty() {
        return Err("XOT list has no unused opening positions".into());
    }
    std::fs::create_dir_all(output)?;
    std::fs::write(output.join("sprt-openings.txt"), unseen)?;
    let deep = if fixed_depth {
        let labels = games
            .iter()
            .flat_map(|game| game.positions.iter().chain(&game.early_positions))
            .map(|(board, _)| board.moves().count_ones() as usize)
            .sum();
        Some(DeepLabels::open(output, labels, depth)?)
    } else {
        None
    };
    eprintln!(
        "games={} openings(test/validation/train)={visits:?} positions={} depth={depth}/{test_depth}",
        games.len(),
        seen.len()
    );
    let done = AtomicUsize::new(0);
    let next_game = AtomicUsize::new(0);
    let results = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.min(games.len()))
            .map(|worker| {
                let (games, maps, done, next_game, deep) =
                    (&games, &maps, &done, &next_game, &deep);
                scope.spawn(move || {
                    let mut result = Vec::new();
                    let mut standard = (worker..games.len()).step_by(threads);
                    let indices = std::iter::from_fn(|| {
                        if deep.is_some() {
                            let i = next_game.fetch_add(1, Ordering::Relaxed);
                            (i < games.len()).then_some(i)
                        } else {
                            standard.next()
                        }
                    });
                    for i in indices {
                        let game = &games[i];
                        let partition = split(game.opening);
                        // Keep label searches for a game independent of other openings.
                        let label_positions =
                            |positions: &[(Board, Square)]| -> std::io::Result<Vec<Vec<Sample>>> {
                                let mut table = TranspositionTable::new(1).unwrap();
                                let depth = if partition == 0 { test_depth } else { depth };
                                positions
                                    .iter()
                                    .map(|&(board, played)| {
                                        squares(board.moves())
                                            .map(|square| {
                                                let child = board.play(square);
                                                let target = match deep {
                                                    Some(labels) => labels.label(child)?,
                                                    None => label_move(child, depth, &mut table),
                                                };
                                                let mut sample = encode(child, target, maps);
                                                sample.played = square == played;
                                                Ok(sample)
                                            })
                                            .collect()
                                    })
                                    .collect()
                            };
                        let groups = label_positions(&game.positions)?;
                        let early_groups = if early_xot {
                            label_positions(&game.early_positions)?
                        } else {
                            Vec::new()
                        };
                        result.push((i, partition, groups, early_groups));
                        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if n.is_multiple_of(50) || n == games.len() {
                            eprintln!("labeled {n}/{} games", games.len());
                        }
                    }
                    Ok(result)
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect::<std::io::Result<Vec<_>>>()
    });
    let mut labeled: Vec<_> = results?.into_iter().flatten().collect();
    labeled.sort_unstable_by_key(|(i, _, _, _)| *i);
    let mut partitions: [Vec<Vec<Sample>>; 3] = std::array::from_fn(|_| Vec::new());
    let mut early_partitions: [Vec<Vec<Sample>>; 3] = std::array::from_fn(|_| Vec::new());
    for (_, partition, groups, early_groups) in labeled {
        partitions[partition].extend(groups);
        early_partitions[partition].extend(early_groups);
    }
    let [test, mut validation, mut train] = partitions;
    if test.is_empty() || validation.is_empty() || train.is_empty() {
        return Err("each partition needs at least one labeled position".into());
    }
    eprintln!(
        "positions train={} validation={} test={}",
        train.len(),
        validation.len(),
        test.len()
    );
    report("baseline", &test, &prior, BASE_FEATURES);
    let weights = fit(&train, &validation, &prior, BASE_FEATURES, seed, false, 0.0);
    report("replay", &test, &weights, BASE_FEATURES);
    export(&output.join("replay"), &weights, &maps, false)?;
    if early_xot {
        let [early_test, mut early_validation, mut early_train] = early_partitions;
        if early_test.is_empty() || early_validation.is_empty() || early_train.is_empty() {
            return Err("each partition needs an early XOT position".into());
        }
        eprintln!(
            "early XOT positions train={} validation={} test={}",
            early_train.len(),
            early_validation.len(),
            early_test.len()
        );
        report("early-current", &early_test, &prior, BASE_FEATURES);
        report("early-control", &early_test, &weights, BASE_FEATURES);
        train.append(&mut early_train);
        validation.append(&mut early_validation);
        let mut candidate = fit(&train, &validation, &prior, BASE_FEATURES, seed, false, 0.0);
        // Share the control weights in phases that contain no early XOT labels.
        let first = model_phase(EARLY_XOT_MIN_EMPTIES - 1);
        let end = model_phase(EARLY_XOT_MAX_EMPTIES - 1) + 1;
        candidate[..first].clone_from_slice(&weights[..first]);
        candidate[end..].clone_from_slice(&weights[end..]);
        report("early-candidate", &early_test, &candidate, BASE_FEATURES);
        report("midgame-candidate", &test, &candidate, BASE_FEATURES);
        export(&output.join("replay-xot"), &candidate, &maps, false)?;
    }
    if rank_moves {
        let candidate = fit(&train, &validation, &prior, BASE_FEATURES, seed, true, 0.0);
        report("replay-rank", &test, &candidate, BASE_FEATURES);
        export(&output.join("replay-rank"), &candidate, &maps, false)?;
    }
    let phase_smoothing = if smooth_phases { PHASE_SMOOTHING } else { 0.0 };
    if smooth_phases {
        let candidate = fit(
            &train,
            &validation,
            &prior,
            BASE_FEATURES,
            seed,
            true,
            phase_smoothing,
        );
        report("replay-smooth", &test, &candidate, BASE_FEATURES);
        export(&output.join("replay-smooth"), &candidate, &maps, false)?;
    }
    let mut config = std::fs::File::create(output.join("config.txt"))?;
    writeln!(
        config,
        "input={input}\nseed={seed}\nthreads={threads}\nxot={xot}\ndepth={depth}\nearly_xot={early_xot}\nrank_moves={rank_moves}"
    )?;
    if smooth_phases {
        writeln!(config, "phase_smoothing={phase_smoothing}")?;
    }
    if deep.is_some() {
        writeln!(config, "test_depth={test_depth}")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transcript_checks_moves_and_terminal_board() {
        let mut board = Board::start();
        for token in ["f5", "d6", "c4", "d3", "c5", "f4", "e3", "c3"] {
            board = board.play(Square::parse(token).unwrap());
        }
        fn absolute(board: Board, color: Color) -> String {
            let (first, second) = board.bitboards();
            let (black, white) = if color == Color::Black {
                (first, second)
            } else {
                (second, first)
            };
            let diagram = (0..64)
                .map(|index| {
                    let bit = 1 << index;
                    if black & bit != 0 {
                        'X'
                    } else if white & bit != 0 {
                        'O'
                    } else {
                        '-'
                    }
                })
                .collect::<String>();
            format!(
                "{diagram} {}",
                if color == Color::Black {
                    "black"
                } else {
                    "white"
                }
            )
        }
        let opening = absolute(board, Color::Black);
        let mut color = Color::Black;
        let mut moves = Vec::new();
        loop {
            if let Some(square) = squares(board.moves()).next() {
                moves.push(square.to_string());
                board = board.play(square);
            } else if board.can_pass() {
                moves.push("pass".to_owned());
                board = board.passed();
            } else {
                break;
            }
            color = color.other();
        }
        let end = absolute(board, color);
        let transcript = format!("{opening}\t{end}\t{}", moves.join(" "));
        let game = replay(&transcript, &mut Rng(42), false).unwrap();
        let with_xot = replay(&transcript, &mut Rng(42), true).unwrap();
        assert!(!game.positions.is_empty());
        assert_eq!(game.positions, with_xot.positions);
        assert!(game.early_positions.is_empty());
        assert!(!with_xot.early_positions.is_empty());
        for (board, square) in with_xot.early_positions {
            assert!((45..=52).contains(&(64 - board.count())));
            assert_ne!(board.moves() & square.bit(), 0);
        }
        assert!(replay(&format!("{opening}\t{end}\tpass"), &mut Rng(42), true).is_err());
        assert!(
            replay(
                &format!("{opening}\t{opening}\t{}", moves.join(" ")),
                &mut Rng(42),
                true,
            )
            .is_err()
        );
    }
}
