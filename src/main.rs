use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant};

use pentimento::board::{Board, Color, Square, squares};
use pentimento::eval::{evaluate, model_score_in_discs};
use pentimento::perft::{PerftMode, Rule, divide_with_mode};
use pentimento::search::{DEFAULT_THREADS, MAX_THREADS};
use pentimento::solver;
use pentimento::tt::{DEFAULT_HASH_MIB, MAX_HASH_MIB, TranspositionTable, zobrist_key};

mod game_clock;
mod nboard;
mod uci_search;

use uci_search::{Worker, action_text};

fn temporary_hash(hash_mib: usize, time_left: Option<Duration>) -> Option<TranspositionTable> {
    let time_left = time_left?;
    // Allow time for search after a cold allocation touches the table's pages.
    let setup = Duration::from_millis(25 + (hash_mib as u64).div_ceil(8));
    (time_left < setup).then(|| {
        if time_left >= Duration::from_millis(8) {
            TranspositionTable::new(1).unwrap_or_default()
        } else {
            TranspositionTable::default()
        }
    })
}

fn hash_for_search<'a>(
    table: &'a mut Option<TranspositionTable>,
    temporary: &'a mut Option<TranspositionTable>,
    hash_mib: usize,
    time_left: Option<Duration>,
    allocation_failed: impl FnOnce(),
) -> &'a mut TranspositionTable {
    let table = table.get_or_insert_with(TranspositionTable::default);
    if !table.has_hash()
        && let Some(mut smaller) = temporary_hash(hash_mib, time_left)
    {
        if let Some((board, proof)) = table.known_endgame() {
            smaller.remember_endgame(board, proof);
        }
        return temporary.insert(smaller);
    }
    if table.ensure_hash(hash_mib).is_err() {
        allocation_failed();
    }
    table
}

const PERFT_USAGE: &str = "info error: expected 'go perft <depth> [mode 1|2] [nocache]'";

struct Uci {
    board: Board,
    side: Color,
    rule: Rule,
    worker: Option<Worker>,
    hash_mib: usize,
    threads: usize,
    table: Option<TranspositionTable>,
}

impl Default for Uci {
    fn default() -> Self {
        Self {
            board: Board::start(),
            side: Color::Black,
            rule: Rule::Othello,
            worker: None,
            hash_mib: DEFAULT_HASH_MIB,
            threads: DEFAULT_THREADS,
            table: None,
        }
    }
}

fn main() -> io::Result<()> {
    let mut lines = io::stdin().lock().lines();
    if std::env::args_os().skip(1).any(|arg| arg == "--nboard") {
        return nboard::run(lines, false, DEFAULT_THREADS);
    }

    let mut uci = Uci::default();
    while let Some(line) = lines.next() {
        let line = line?;
        let tokens: Vec<_> = line.split_ascii_whitespace().collect();
        let mut response = Vec::new();
        match tokens.as_slice() {
            ["quit" | "exit"] => break,
            ["nboard", version @ ("1" | "2")] => {
                uci.finish_search(false);
                return nboard::run(lines, *version == "1", uci.threads);
            }
            _ => uci.command(&tokens, &mut response)?,
        }
        if !response.is_empty() {
            let mut out = io::stdout().lock();
            out.write_all(&response)?;
            out.flush()?;
        }
    }
    Ok(())
}

impl Uci {
    fn command(&mut self, tokens: &[&str], out: &mut impl Write) -> io::Result<()> {
        if matches!(tokens, ["ucinewgame" | "setoption" | "position" | "go", ..])
            && tokens != ["go", "moves"]
        {
            self.finish_search(false);
        }
        match tokens {
            ["uci"] => writeln!(
                out,
                "id name Pentimento {}\nid author Pentimento\noption name Rule type combo default Othello var Othello var Reversi\noption name Hash type spin default {DEFAULT_HASH_MIB} min 1 max {MAX_HASH_MIB}\noption name Threads type spin default {DEFAULT_THREADS} min 1 max {MAX_THREADS}\nuciok",
                env!("CARGO_PKG_VERSION"),
            )?,
            ["isready"] => writeln!(out, "readyok")?,
            ["ucinewgame"] => {
                self.board = Board::start();
                self.side = Color::Black;
                self.table = None;
            }
            ["setoption", "name", "Hash", "value", value] => match value.parse::<usize>() {
                Ok(mib) if (1..=MAX_HASH_MIB).contains(&mib) => {
                    if self.hash_mib != mib {
                        self.hash_mib = mib;
                        self.table = None;
                    }
                    writeln!(out, "info string option Hash = {mib}")?;
                }
                _ => writeln!(
                    out,
                    "info error: 'Hash' must be between 1 and {MAX_HASH_MIB} MiB"
                )?,
            },
            ["setoption", "name", "Threads", "value", value] => match value.parse::<usize>() {
                Ok(threads) if (1..=MAX_THREADS).contains(&threads) => {
                    self.threads = threads;
                    writeln!(out, "info string option Threads = {threads}")?;
                }
                _ => writeln!(
                    out,
                    "info error: 'Threads' must be between 1 and {MAX_THREADS}"
                )?,
            },
            [
                "setoption",
                "name",
                "Rule",
                "value",
                rule @ ("Othello" | "Reversi"),
            ] => {
                self.rule = if *rule == "Othello" {
                    Rule::Othello
                } else {
                    Rule::Reversi
                };
                writeln!(out, "info string option Rule = {rule}")?;
            }
            ["position", args @ ..] => match position(args, self.rule) {
                Ok((board, side)) => (self.board, self.side) = (board, side),
                Err(error) => writeln!(out, "info error: {error}")?,
            },
            ["go", "perft", args @ ..] => match args {
                [depth, rest @ ..] if let Ok(depth) = depth.parse::<u32>() => {
                    let (rest, cached) = rest
                        .strip_suffix(&["nocache"])
                        .map_or((rest, true), |r| (r, false));
                    match rest {
                        [] => self.perft(depth, cached, PerftMode::ExactPly, out)?,
                        ["mode", "1" | "2"] if self.rule != Rule::Othello => {
                            writeln!(out, "info error: perft modes 1 and 2 require Rule=Othello")?;
                        }
                        ["mode", "1"] => self.perft(depth, cached, PerftMode::Leaves, out)?,
                        ["mode", "2"] => self.perft(depth, cached, PerftMode::Placements, out)?,
                        _ => writeln!(out, "{PERFT_USAGE}")?,
                    }
                }
                _ => writeln!(out, "{PERFT_USAGE}")?,
            },
            ["go", "solve"] => self.solve(out)?,
            ["go", "moves"] => self.list_moves(out)?,
            ["go", args @ ..] => match uci_search::plan(args, self.board, self.side, self.rule) {
                Ok(job) => match Worker::start(
                    self.board,
                    self.side,
                    self.rule,
                    job,
                    self.hash_mib,
                    self.threads,
                    self.table.take(),
                ) {
                    Ok(worker) => self.worker = Some(worker),
                    Err(error) => writeln!(out, "info error: could not start search: {error}")?,
                },
                Err(error) => writeln!(out, "info error: {error}")?,
            },
            ["debug", "on" | "off"] => {}
            ["eval"] => writeln!(
                out,
                "info string heuristic {:+}",
                model_score_in_discs(evaluate(self.board, self.board.moves()))
            )?,
            ["d" | "display" | "board"] => self.display(out)?,
            ["stop"] => {
                if self
                    .worker
                    .as_ref()
                    .is_some_and(|worker| !worker.is_exact())
                {
                    self.finish_search(true);
                }
            }
            [] => {}
            [command, ..] => writeln!(out, "info error: unknown command '{command}'")?,
        }
        Ok(())
    }

    fn finish_search(&mut self, publish: bool) {
        if let Some(worker) = self.worker.take() {
            self.table = worker.finish(publish);
        }
    }

    fn list_moves(&self, out: &mut impl Write) -> io::Result<()> {
        write!(out, "info string moves")?;
        let moves = self.board.moves();
        if moves != 0 {
            for square in squares(moves) {
                write!(out, " {square}")?;
            }
        } else if self.rule == Rule::Othello && self.board.can_pass() {
            write!(out, " pass")?;
        }
        writeln!(out)
    }

    fn solve(&mut self, out: &mut impl Write) -> io::Result<()> {
        if self.rule != Rule::Othello {
            return writeln!(out, "info error: 'go solve' requires Rule=Othello");
        }
        let start = Instant::now();
        let Some(solution) = solver::solve(self.board) else {
            return writeln!(
                out,
                "info error: 'go solve' requires at most {} empty squares",
                solver::MAX_EMPTIES
            );
        };
        let elapsed = start.elapsed().as_secs_f64();
        self.table
            .get_or_insert_with(TranspositionTable::default)
            .remember_endgame(self.board, solution);
        let depth = 64 - self.board.count();
        writeln!(
            out,
            "info string {depth}@100% exact margin {:+} nodes {} time {elapsed:.6} s",
            solution.margin, solution.nodes
        )?;
        writeln!(out, "bestmove {}", action_text(solution.action))
    }

    fn perft(
        &self,
        depth: u32,
        cached: bool,
        mode: PerftMode,
        out: &mut impl Write,
    ) -> io::Result<()> {
        if depth == 0 {
            return writeln!(out, "Nodes searched: 1\nTime: 0.000000000 s");
        }
        let start = Instant::now();
        let lines = divide_with_mode(self.board, depth, self.rule, cached, mode);
        let elapsed = start.elapsed().as_secs_f64();
        let mut total = 0;
        if lines.is_empty() {
            writeln!(out, "(game over)")?;
        }
        for (square, nodes) in lines {
            if let Some(square) = square {
                writeln!(out, "{square}: {nodes}")?;
            } else if self.board.can_pass() {
                writeln!(out, "pass: {nodes}")?;
            } else {
                writeln!(out, "(game over)")?;
            }
            total += nodes;
        }
        let nps = if elapsed > 0.0 {
            (total as f64 / elapsed).round() as u64
        } else {
            0
        };
        writeln!(
            out,
            "\nNodes searched: {}\nTime: {elapsed:.9} s\nSpeed: {} N/s",
            grouped(total),
            grouped(nps)
        )
    }

    fn display(&self, out: &mut impl Write) -> io::Result<()> {
        let diagram = self.board.diagram(self.side);
        let moves = self.board.moves();
        let side = if self.side == Color::Black { 'X' } else { 'O' };
        let rule = if self.rule == Rule::Othello {
            "Othello"
        } else {
            "Reversi"
        };
        let legal = if moves != 0 {
            squares(moves)
                .map(|square| square.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        } else if self.rule == Rule::Othello && self.board.can_pass() {
            "pass".to_owned()
        } else {
            "game over".to_owned()
        };
        let key = zobrist_key(self.board, self.side, self.rule);
        let score = model_score_in_discs(evaluate(self.board, moves));
        let info = [
            format!("FEN: {diagram} {side}"),
            format!("Zobrist key: 0x{key:016X}"),
            format!("Side to move: {:?} ({side})", self.side),
            format!(
                "Discs: X {}, O {}",
                diagram.matches('X').count(),
                diagram.matches('O').count()
            ),
            format!("Empty squares: {}", 64 - self.board.count()),
            format!("Legal moves: {legal}"),
            format!("Static eval: {score:+} (side to move)"),
            format!("Rule: {rule}"),
        ];

        writeln!(out, "  +-----------------+")?;
        let (rows, _) = diagram.as_bytes().as_chunks::<8>();
        for ((rank, row), info) in rows.iter().enumerate().zip(info) {
            write!(out, "{} |", rank + 1)?;
            for (file, &cell) in row.iter().enumerate() {
                let cell = if moves & (1 << (rank * 8 + file)) != 0 {
                    '*'
                } else if cell == b'-' {
                    '.'
                } else {
                    char::from(cell)
                };
                write!(out, " {cell}")?;
            }
            writeln!(out, " |  {info}")?;
        }
        writeln!(out, "  +-----------------+\n    A B C D E F G H")
    }
}

impl Drop for Uci {
    fn drop(&mut self) {
        self.finish_search(false);
    }
}

fn position(args: &[&str], rule: Rule) -> Result<(Board, Color), String> {
    let (mut board, mut side, rest) = match args {
        ["startpos", rest @ ..] => (Board::start(), Color::Black, rest),
        ["fen", diagram, side, rest @ ..] => {
            let side = Color::parse(side).ok_or("invalid side to move")?;
            let board = Board::from_diagram(diagram, side).ok_or("invalid diagram")?;
            (board, side, rest)
        }
        ["fen", ..] => return Err("'position fen' needs <diagram> <side-to-move>".into()),
        _ => return Err("expected 'startpos' or 'fen'".into()),
    };
    match rest {
        [] => {}
        ["moves", moves @ ..] => {
            for &token in moves {
                if matches!(token, "pass" | "PASS" | "--" | "@@") {
                    if rule != Rule::Othello || !board.can_pass() {
                        return Err("illegal pass".into());
                    }
                    board = board.passed();
                } else {
                    let square = Square::parse(token)
                        .filter(|square| board.moves() & square.bit() != 0)
                        .ok_or_else(|| format!("illegal move '{token}'"))?;
                    board = board.play(square);
                }
                side = side.other();
            }
        }
        _ => return Err("expected 'moves'".into()),
    }
    Ok((board, side))
}

fn grouped(number: u64) -> String {
    let mut digits = number.to_string();
    let mut split = digits.len();
    while split > 3 {
        split -= 3;
        digits.insert(split, ',');
    }
    digits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_hash_allocation_accounts_for_table_size_and_remaining_time() {
        let short_budget = Some(Duration::from_millis(50));
        assert!(temporary_hash(64, short_budget).is_none());
        assert!(temporary_hash(512, short_budget).is_some());
        assert!(temporary_hash(512, Some(Duration::from_millis(100))).is_none());
        assert!(temporary_hash(512, None).is_none());
    }

    #[test]
    fn invalid_position_preserves_the_previous_board() -> io::Result<()> {
        let mut uci = Uci::default();
        let mut out = Vec::new();
        uci.command(&["position", "startpos", "moves", "D3", "c3"], &mut out)?;
        let previous = (uci.board, uci.side);
        assert_ne!(previous.0, Board::start());
        assert_eq!(previous.1, Color::Black);
        assert!(out.is_empty());
        uci.command(&["position", "startpos", "moves", "d3", "h8"], &mut out)?;
        assert_eq!((uci.board, uci.side), previous);
        assert_eq!(out, b"info error: illegal move 'h8'\n");
        out.clear();
        uci.command(&["eval"], &mut out)?;
        let score = model_score_in_discs(evaluate(previous.0, previous.0.moves()));
        assert_eq!(out, format!("info string heuristic {score:+}\n").as_bytes());
        Ok(())
    }

    #[test]
    fn display_shows_the_position_and_respects_the_pass_rule() -> io::Result<()> {
        let mut uci = Uci::default();
        let mut out = Vec::new();
        uci.command(&["position", "startpos", "moves", "d3"], &mut out)?;
        uci.command(&["d"], &mut out)?;
        let display = std::str::from_utf8(&out).unwrap();
        let ranks: Vec<_> = display
            .lines()
            .skip(1)
            .take(8)
            .map(|line| line.as_bytes()[0])
            .collect();
        assert_eq!(ranks, b"12345678");
        let fen = display
            .lines()
            .find_map(|line| line.split_once("FEN: "))
            .unwrap()
            .1;
        let (diagram, side) = fen.split_once(' ').unwrap();
        assert_eq!(
            position(&["fen", diagram, side], Rule::Othello).unwrap(),
            (uci.board, uci.side)
        );
        assert!(display.contains("Side to move: White (O)"));
        assert!(display.contains("Discs: X 4, O 1"));
        assert!(display.contains("3 | . . * X * . . . |"));
        assert!(display.contains("Legal moves: c3 e3 c5"));
        assert!(display.contains(&format!(
            "Zobrist key: 0x{:016X}",
            zobrist_key(uci.board, uci.side, uci.rule)
        )));

        let diagram = format!("XO{}", "-".repeat(62));
        out.clear();
        uci.command(&["position", "fen", &diagram, "O"], &mut out)?;
        uci.command(&["display"], &mut out)?;
        assert!(
            std::str::from_utf8(&out)
                .unwrap()
                .contains("Legal moves: pass")
        );
        out.clear();
        uci.command(&["setoption", "name", "Rule", "value", "Reversi"], &mut out)?;
        uci.command(&["d"], &mut out)?;
        assert!(
            std::str::from_utf8(&out)
                .unwrap()
                .contains("Legal moves: game over")
        );
        Ok(())
    }
}
