use std::fmt;
use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use pentimento::board::{Action, Board, Color, Square};
use pentimento::perft::Rule;
use pentimento::search::{self, Limits, MAX_THREADS};
use pentimento::solver;
use pentimento::tt::{MAX_HASH_MIB, TranspositionTable};

const DEFAULT_DEPTH: u8 = 12;
const DEFAULT_HASH_MIB: usize = 512;

pub fn run(
    lines: impl Iterator<Item = io::Result<String>>,
    legacy: bool,
    default_threads: usize,
) -> io::Result<()> {
    let hash_mib = std::env::var_os("PENTIMENTO_HASH_MIB")
        .map(|value| {
            value
                .to_str()
                .and_then(|text| text.parse::<usize>().ok())
                .filter(|mib| (1..=MAX_HASH_MIB).contains(mib))
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("PENTIMENTO_HASH_MIB must be between 1 and {MAX_HASH_MIB}"),
                    )
                })
        })
        .transpose()?
        .unwrap_or(DEFAULT_HASH_MIB);
    let threads = std::env::var_os("PENTIMENTO_THREADS")
        .map(|value| {
            value
                .to_str()
                .and_then(|text| text.parse::<usize>().ok())
                .filter(|threads| (1..=MAX_THREADS).contains(threads))
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("PENTIMENTO_THREADS must be between 1 and {MAX_THREADS}"),
                    )
                })
        })
        .transpose()?
        .unwrap_or(default_threads);
    let mut session = Session {
        game: Game::default(),
        depth: None,
        hash_mib,
        threads,
        legacy,
        worker: None,
        tables: [None, None],
    };
    send(format_args!("set myname Pentimento"))?;
    for line in lines {
        if !session.command(line?.trim())? {
            break;
        }
    }
    Ok(())
}

struct Session {
    game: Game,
    depth: Option<u8>,
    hash_mib: usize,
    threads: usize,
    legacy: bool,
    worker: Option<Worker>,
    tables: [Option<TranspositionTable>; 2],
}

struct Worker {
    stop: Arc<AtomicBool>,
    thread: JoinHandle<Option<TranspositionTable>>,
    table_slot: usize,
}

impl Session {
    fn command(&mut self, line: &str) -> io::Result<bool> {
        let (command, arg) = command_arg(line);
        let (command, arg) = match command {
            "set" => match command_arg(arg) {
                (name @ ("game" | "depth"), value) => (name, value),
                _ => return Ok(true),
            },
            _ => (command, arg),
        };

        let result = match command {
            "quit" | "exit" | "eof" => return Ok(false),
            "ping" => {
                self.cancel();
                send(format_args!("pong {arg}"))?;
                Ok(())
            }
            "game" => Game::parse(arg).map(|game| {
                self.cancel();
                self.game = game;
            }),
            "depth" => arg
                .parse::<u8>()
                .ok()
                .filter(|depth| (1..=64).contains(depth))
                .ok_or("depth must be between 1 and 64")
                .map(|depth| {
                    self.cancel();
                    self.depth = Some(depth);
                }),
            "move" => self.play(arg),
            "go" | "hint" => {
                self.cancel();
                self.start(command == "hint")?;
                Ok(())
            }
            "learn" => {
                self.cancel();
                send(format_args!("learned"))?;
                Ok(())
            }
            "stop" => {
                self.cancel();
                Ok(())
            }
            command if self.legacy && arg.is_empty() && Square::parse(command).is_some() => {
                self.play(command)
            }
            "pa" | "PA" if self.legacy && arg.is_empty() => self.play(command),
            _ => Ok(()),
        };
        if let Err(error) = result {
            send(format_args!("status {error}"))?;
        }
        Ok(true)
    }

    fn play(&mut self, arg: &str) -> Result<(), &'static str> {
        let mut game = self.game;
        game.play(arg)?;
        self.cancel();
        self.game = game;
        Ok(())
    }

    fn start(&mut self, hint: bool) -> io::Result<()> {
        let start = Instant::now();
        let game = self.game;
        let depth = self.depth;
        let hash_mib = self.hash_mib;
        let threads = self.threads;
        // FlipSight can reuse this process for a match at a different time control.
        let table_slot = usize::from(!hint && game.one_minute_game());
        let mut table = self.tables[table_slot].take();
        let stop = Arc::new(AtomicBool::new(false));
        let cancel = Arc::clone(&stop);
        let thread = thread::Builder::new()
            .name("nboard-search".into())
            .spawn(move || {
                think(
                    game, depth, hash_mib, threads, hint, &cancel, &mut table, start,
                );
                table
            })?;
        self.worker = Some(Worker {
            stop,
            thread,
            table_slot,
        });
        Ok(())
    }

    fn cancel(&mut self) {
        if let Some(worker) = self.worker.take() {
            worker.stop.store(true, Ordering::Relaxed);
            self.tables[worker.table_slot] = worker.thread.join().ok().flatten();
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[allow(clippy::too_many_arguments)]
fn think(
    game: Game,
    depth: Option<u8>,
    hash_mib: usize,
    threads: usize,
    hint: bool,
    stop: &AtomicBool,
    table: &mut Option<TranspositionTable>,
    start: Instant,
) {
    let emit = |args: fmt::Arguments<'_>| {
        if !stop.load(Ordering::Relaxed) {
            let _ = send(args);
        }
    };
    let budget = if hint { None } else { game.budget() };
    let hard = budget.as_ref().map(|budget| budget.hard);
    let depth = depth.unwrap_or(if hard.is_some() { 64 } else { DEFAULT_DEPTH });
    let board = game.board;
    let cached = table
        .as_ref()
        .and_then(TranspositionTable::known_endgame)
        .filter(|(position, _)| !hint && *position == board)
        .map(|(_, mut proof)| {
            proof.nodes = 0;
            proof
        });
    let exact = cached.or_else(|| {
        let exact = budget.as_ref()?.exact;
        if exact < Duration::from_millis(10) {
            return None;
        }
        solver::solve_until(board, start.checked_add(exact)?, stop)
    });
    if let Some(solution) = exact {
        let seconds = start.elapsed().as_secs_f64();
        table
            .get_or_insert_with(TranspositionTable::default)
            .remember_endgame(board, solution);
        let score = solution.margin;
        let action = action_text(solution.action);
        let depth = 64 - board.count();
        emit(format_args!("nodestats {} {seconds:.3}", solution.nodes));
        emit(format_args!(
            "status depth {depth}@{}",
            search::Selectivity::Exact
        ));
        emit(format_args!("=== {action}/{score}/{seconds:.3}"));
        return;
    }
    if stop.load(Ordering::Relaxed) {
        return;
    }
    let mut temporary = None;
    let table = crate::hash_for_search(
        table,
        &mut temporary,
        hash_mib,
        hard.map(|budget| budget.saturating_sub(start.elapsed())),
        || {
            emit(format_args!(
                "status could not allocate Hash {hash_mib} MiB"
            ))
        },
    );
    let elapsed = start.elapsed();
    let mut score = None;
    let search_game = if hard.is_some() && game.opening_cutoffs() {
        search::search_with_opening_cutoffs
    } else {
        search::search_with_threads
    };
    let action = search_game(
        board,
        game.side,
        Rule::Othello,
        Limits {
            depth,
            time: hard.map(|budget| budget.saturating_sub(elapsed)),
            soft_time: budget.map(|budget| budget.soft.saturating_sub(elapsed)),
            nodes: None,
            root_moves: None,
        },
        stop,
        table,
        threads,
        |iteration: search::Iteration| {
            let eval = search::score_in_discs(iteration.score).clamp(-64, 64);
            score = Some(eval);
            let depth = iteration.depth;
            let selectivity = iteration.selectivity;
            if iteration.complete {
                emit(format_args!("status depth {depth}@{selectivity}"));
            } else {
                emit(format_args!(
                    "status verified root move at depth {depth}@{selectivity}"
                ));
            }
            if hint && iteration.action != Action::GameOver {
                let pv = if iteration.pv.is_empty() {
                    action_text(iteration.action)
                } else {
                    iteration.pv.into_iter().map(action_text).collect()
                };
                emit(format_args!(
                    "nodestats {} {:.3}",
                    iteration.nodes,
                    start.elapsed().as_secs_f64()
                ));
                emit(format_args!("search {pv} {eval} 0 {}", iteration.depth));
            }
        },
    );
    if !hint && let Some(action) = action {
        let action = action_text(action);
        let score = score.map_or_else(String::new, |score| score.to_string());
        emit(format_args!(
            "=== {action}/{score}/{:.3}",
            start.elapsed().as_secs_f64()
        ));
    }
}

fn send(args: fmt::Arguments<'_>) -> io::Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "{args}")?;
    out.flush()
}

fn action_text(action: Action) -> String {
    match action {
        Action::Play(square) => square.to_string(),
        Action::Pass => "PA".into(),
        Action::GameOver => "--".into(),
    }
}

fn command_arg(text: &str) -> (&str, &str) {
    text.split_once(char::is_whitespace)
        .map_or((text, ""), |(command, arg)| (command, arg.trim_start()))
}

#[derive(Clone, Copy)]
struct Game {
    board: Board,
    side: Color,
    clocks: [Option<Clock>; 2],
    one_minute_clock: bool,
}

impl Default for Game {
    fn default() -> Self {
        Self {
            board: Board::start(),
            side: Color::Black,
            clocks: [None; 2],
            one_minute_clock: false,
        }
    }
}

impl Game {
    fn parse(ggf: &str) -> Result<Self, &'static str> {
        let mut rest = ggf
            .strip_prefix("(;")
            .and_then(|value| value.strip_suffix(')'))
            .ok_or("invalid GGF game")?;
        let mut game = Self::default();
        loop {
            rest = rest.trim_start_matches(|ch: char| ch.is_whitespace() || ch == ';');
            if rest.is_empty() {
                return Ok(game);
            }
            let (tag, body) = rest.split_once('[').ok_or("invalid GGF property")?;
            if tag.is_empty() || !tag.bytes().all(|byte| byte.is_ascii_alphabetic()) {
                return Err("invalid GGF property");
            }
            let mut escaped = false;
            let end = body
                .find(|ch| {
                    let closing = ch == ']' && !escaped;
                    escaped = ch == '\\' && !escaped;
                    closing
                })
                .ok_or("unterminated GGF property")?;
            let value = body[..end].trim();
            rest = &body[end + 1..];
            match tag {
                "GM" if !value.eq_ignore_ascii_case("Othello") => {
                    return Err("expected an Othello game");
                }
                "TY" if value != "8" => return Err("only standard 8x8 Othello is supported"),
                "BO" => {
                    let (size, body) = command_arg(value);
                    let (cells, side) = body
                        .rsplit_once(char::is_whitespace)
                        .ok_or("missing GGF side to move")?;
                    if size != "8" {
                        return Err("only an 8x8 GGF board is supported");
                    }
                    game.side = if side == "*" {
                        Color::Black
                    } else {
                        Color::parse(side).ok_or("invalid GGF side to move")?
                    };
                    game.board =
                        Board::from_diagram(cells, game.side).ok_or("invalid GGF board")?;
                }
                "TI" => {
                    let clock = Clock::parse(value)?;
                    let timed = !clock.remaining.is_zero() || !clock.increment.is_zero();
                    game.clocks = [timed.then_some(clock); 2];
                    game.one_minute_clock =
                        clock.remaining == Duration::from_secs(60) && clock.increment.is_zero();
                }
                "TB" => game.clocks[Color::Black as usize] = Some(Clock::parse(value)?),
                "TW" => game.clocks[Color::White as usize] = Some(Clock::parse(value)?),
                "B" | "W" => {
                    if Color::parse(tag) != Some(game.side) {
                        return Err("GGF move color does not match the side to move");
                    }
                    game.play(value)?;
                }
                _ => {}
            }
        }
    }

    fn play(&mut self, text: &str) -> Result<(), &'static str> {
        let mut fields = text.split('/');
        let mv = fields.next().unwrap_or_default().trim();
        let elapsed = fields
            .nth(1)
            .filter(|time| !time.is_empty())
            .map(parse_time)
            .transpose()?
            .unwrap_or_default();
        self.board =
            if mv.eq_ignore_ascii_case("pa") || mv.eq_ignore_ascii_case("pass") || mv == "--" {
                if !self.board.can_pass() {
                    return Err("illegal pass");
                }
                self.board.passed()
            } else {
                let square = Square::parse(mv)
                    .filter(|square| self.board.moves() & square.bit() != 0)
                    .ok_or("illegal move")?;
                self.board.play(square)
            };
        if let Some(clock) = &mut self.clocks[self.side as usize] {
            clock.remaining = clock
                .remaining
                .saturating_sub(elapsed)
                .saturating_add(clock.increment);
        }
        self.side = self.side.other();
        Ok(())
    }

    fn one_minute_game(self) -> bool {
        self.one_minute_clock
            && self
                .clocks
                .iter()
                .flatten()
                .all(|clock| clock.increment.is_zero())
    }

    fn opening_cutoffs(self) -> bool {
        self.one_minute_game() && (12..=18).contains(&self.board.count())
    }

    fn budget(self) -> Option<crate::game_clock::Budget> {
        let clock = self.clocks[self.side as usize]?;
        Some(crate::game_clock::allocate(
            64 - self.board.count(),
            clock.remaining,
            clock.increment,
        ))
    }
}

#[derive(Clone, Copy)]
struct Clock {
    remaining: Duration,
    increment: Duration,
}

impl Clock {
    fn parse(text: &str) -> Result<Self, &'static str> {
        let mut parts = text.split('/');
        let remaining = parse_time(parts.next().unwrap_or_default())?;
        let increment = parts
            .next()
            .filter(|value| !value.is_empty())
            .map(parse_time)
            .transpose()?
            .unwrap_or_default();
        Ok(Self {
            remaining,
            increment,
        })
    }
}

fn parse_time(text: &str) -> Result<Duration, &'static str> {
    let seconds = text.split(':').try_fold(0.0, |total, part| {
        let number = part.parse::<f64>().ok().filter(|number| *number >= 0.0)?;
        Some(total * 60.0 + number)
    });
    seconds
        .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
        .ok_or("invalid GGF time")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggf_replays_moves_and_updates_clocks() {
        let game = Game::parse(
            r"(;GM[Othello]TY[8]C[escaped \] bracket]TI[1:00/0.5]TW[40]B[D3//2]W[C3//3];)",
        )
        .unwrap();
        let expected = Board::start()
            .play(Square::parse("d3").unwrap())
            .play(Square::parse("c3").unwrap());
        assert_eq!(game.board, expected);
        assert_eq!(game.side, Color::Black);
        assert_eq!(
            game.clocks[0].unwrap().remaining,
            Duration::from_millis(58_500)
        );
        assert_eq!(game.clocks[1].unwrap().remaining, Duration::from_secs(37));
    }

    #[test]
    fn ggf_snapshot_handles_flip_sight_clock_and_forced_pass() {
        let diagram = format!("*O-{}", "*".repeat(61));
        let ggf = format!("(;GM[Othello]PC[FlipSight]TI[0:00]TY[8]BO[8 {diagram} O];)");
        let mut game = Game::parse(&ggf).unwrap();
        assert!(game.budget().is_none());
        assert_eq!(game.side, Color::White);
        assert!(game.board.can_pass());
        game.play("PA").unwrap();
        assert!(game.play("PA").is_err());
        assert_eq!(game.side, Color::Black);
        assert_eq!(game.board.moves(), Square::parse("c1").unwrap().bit());
        game.play("C1/64.00/0.01").unwrap();
        assert_eq!(game.board.count(), 64);
        assert!(Game::parse("(;GM[Othello]TY[10];)").is_err());
        assert!(Game::parse("(;GM[Othello]TY[8]BO[8 - *];)").is_err());
    }

    #[test]
    fn ggf_snapshot_budgets_each_turn_from_its_own_game_clock() {
        let game = Game::parse("(;GM[Othello]TB[180.025]TW[1.025];)").unwrap();
        let budget = game.budget().unwrap();
        assert_eq!(budget.soft, Duration::from_millis(179_650) / 21);
        assert_eq!(budget.hard, budget.soft * 2);
        let mut game = game;
        game.play("D3//1").unwrap();
        let budget = game.budget().unwrap();
        assert_eq!(budget.soft, Duration::from_millis(650) / 21);
        assert_eq!(budget.hard, budget.soft * 2);
        let exhausted = Game::parse("(;GM[Othello]TB[0]TW[180];)").unwrap();
        let budget = exhausted.budget().unwrap();
        assert_eq!((budget.soft, budget.hard), (Duration::ZERO, Duration::ZERO));
    }

    #[test]
    fn opening_cutoffs_require_an_explicit_minute_without_increment() {
        let diagram = "------------------X--OO----XXOX----OOX-----OX-------------------";
        for (clocks, enabled) in [
            ("TI[60/0]TB[57]TW[55]", true),
            ("TI[180/0]TB[57]TW[55]", false),
            ("TB[57]TW[55]", false),
            ("TI[60/1]TB[57]TW[55]", false),
            ("TI[60/0]TB[57]TW[55/1]", false),
        ] {
            let mut game =
                Game::parse(&format!("(;GM[Othello]{clocks}BO[8 {diagram} *];)")).unwrap();
            assert_eq!(game.board.count(), 12);
            assert_eq!(game.opening_cutoffs(), enabled, "{clocks}");
            assert_eq!(game.clocks[0].unwrap().remaining, Duration::from_secs(57));
            while game.board.count() < 19 {
                let square = pentimento::board::squares(game.board.moves())
                    .next()
                    .unwrap();
                game.play(&square.to_string()).unwrap();
            }
            assert!(!game.opening_cutoffs(), "{clocks}");
        }
    }
}
