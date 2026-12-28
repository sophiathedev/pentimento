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

struct Game {
    opening: Board,
    positions: Vec<(Board, Square)>,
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
fn replay(line: &str, rng: &mut Rng) -> Result<Game, Box<dyn Error>> {
    let mut fields = line.split('\t');
    let (opening, mut side) = diagram(fields.next().ok_or("missing opening")?)?;
    let end = diagram(fields.next().ok_or("missing final position")?)?;
    let transcript = fields.next().ok_or("missing moves")?;
    if fields.next().is_some() || opening.count() != 12 || side != Color::Black {
        return Err("expected a 12-disc XOT game".into());
    }
    let mut board = opening;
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
            if (24..=44).contains(&empties) && !moves.is_power_of_two() {
                phases[model_phase(empties - 1)].push((board, square));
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
    })
}

pub(crate) enum ReplayMode {
    Standard,
    RankMoves,
}

pub(crate) fn run(args: &[String], mode: ReplayMode) -> Result<(), Box<dyn Error>> {
    let rank_moves = matches!(mode, ReplayMode::RankMoves);
    let [input, seed, threads, output, xot, depth] = args else {
        return Err(
            "usage: fit_patterns [--joint-replay|--joint-replay-rank] GAMES_TSV SEED THREADS OUTPUT_DIR XOT DEPTH".into(),
        );
    };
    let (seed, threads, depth): (u64, usize, u8) =
        (seed.parse()?, threads.parse()?, depth.parse()?);
    if threads == 0 || !(2..=14).contains(&depth) {
        return Err("require positive THREADS and DEPTH between 2 and 14".into());
    }
    let mut rng = Rng(seed);
    let mut games = std::fs::read_to_string(input)?
        .lines()
        .enumerate()
        .map(|(i, line)| replay(line, &mut rng).map_err(|err| format!("{input}:{}: {err}", i + 1)))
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
    eprintln!(
        "games={} openings(test/validation/train)={visits:?} positions={} depth={depth}/{}",
        games.len(),
        seen.len(),
        depth + 2
    );
    let done = AtomicUsize::new(0);
    let mut labeled = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.min(games.len()))
            .map(|worker| {
                let (games, maps, done) = (&games, &maps, &done);
                scope.spawn(move || {
                    let mut result = Vec::new();
                    for i in (worker..games.len()).step_by(threads) {
                        let game = &games[i];
                        let partition = split(game.opening);
                        // Keep label searches for a game independent of other openings.
                        let mut table = TranspositionTable::new(1).unwrap();
                        let groups = game
                            .positions
                            .iter()
                            .map(|&(board, played)| {
                                squares(board.moves())
                                    .map(|square| {
                                        let child = board.play(square);
                                        let target = label_move(
                                            child,
                                            depth + 2 * u8::from(partition == 0),
                                            &mut table,
                                        );
                                        let mut sample = encode(child, target, maps);
                                        sample.played = square == played;
                                        sample
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .collect::<Vec<_>>();
                        result.push((i, partition, groups));
                        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if n.is_multiple_of(50) || n == games.len() {
                            eprintln!("labeled {n}/{} games", games.len());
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
    labeled.sort_unstable_by_key(|(i, _, _)| *i);
    let mut partitions: [Vec<Vec<Sample>>; 3] = std::array::from_fn(|_| Vec::new());
    for (_, partition, groups) in labeled {
        partitions[partition].extend(groups);
    }
    let [test, validation, train] = partitions;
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
    let weights = fit(&train, &validation, &prior, BASE_FEATURES, seed, false);
    report("replay", &test, &weights, BASE_FEATURES);
    export(&output.join("replay"), &weights, &maps, false)?;
    if rank_moves {
        let candidate = fit(&train, &validation, &prior, BASE_FEATURES, seed, true);
        report("replay-rank", &test, &candidate, BASE_FEATURES);
        export(&output.join("replay-rank"), &candidate, &maps, false)?;
    }
    let mut config = std::fs::File::create(output.join("config.txt"))?;
    writeln!(
        config,
        "input={input}\nseed={seed}\nthreads={threads}\nxot={xot}\ndepth={depth}\nrank_moves={rank_moves}"
    )?;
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
        let game = replay(
            &format!("{opening}\t{end}\t{}", moves.join(" ")),
            &mut Rng(42),
        )
        .unwrap();
        assert!(!game.positions.is_empty());
        assert!(replay(&format!("{opening}\t{end}\tpass"), &mut Rng(42)).is_err());
        assert!(
            replay(
                &format!("{opening}\t{opening}\t{}", moves.join(" ")),
                &mut Rng(42)
            )
            .is_err()
        );
    }
}
