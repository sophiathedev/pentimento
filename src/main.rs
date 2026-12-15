use std::io::{self, BufRead, Write};
use std::time::Instant;

use pentimento::board::{Board, Color, Square, squares};
use pentimento::eval::evaluate;
use pentimento::perft::{PerftMode, Rule, divide_with_mode};
use pentimento::solver;
use pentimento::tt::{DEFAULT_HASH_MIB, MAX_HASH_MIB, TranspositionTable};

mod uci_search;
use uci_search::{Worker, action_text};

const PERFT_USAGE: &str = "info error: expected 'go perft <depth> [mode 1|2] [nocache]'";

struct Uci {
    board: Board,
    side: Color,
    rule: Rule,
    debug: bool,
    worker: Option<Worker>,
    hash_mib: usize,
    table: Option<TranspositionTable>,
}

fn main() -> io::Result<()> {
    let mut uci = Uci {
        board: Board::start(),
        side: Color::Black,
        rule: Rule::Othello,
        debug: false,
        worker: None,
        hash_mib: DEFAULT_HASH_MIB,
        table: None,
    };
    for line in io::stdin().lock().lines() {
        let line = line?;
        let tokens: Vec<_> = line.split_ascii_whitespace().collect();
        let mut response = Vec::new();
        match tokens.as_slice() {
            ["quit" | "exit"] => break,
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
                "id name Pentimento {}\nid author Pentimento\noption name Rule type combo default Othello var Othello var Reversi\noption name Hash type spin default {DEFAULT_HASH_MIB} min 1 max {MAX_HASH_MIB}\nuciok",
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
                    self.table.take(),
                ) {
                    Ok(worker) => self.worker = Some(worker),
                    Err(error) => writeln!(out, "info error: could not start search: {error}")?,
                },
                Err(error) => writeln!(out, "info error: {error}")?,
            },
            ["debug", "on"] => self.debug = true,
            ["debug", "off"] => self.debug = false,
            ["eval"] => writeln!(
                out,
                "info string heuristic {:+}",
                evaluate(self.board, self.board.moves())
            )?,
            ["d" | "display" | "board"] if self.debug => self.display(out)?,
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

    fn solve(&self, out: &mut impl Write) -> io::Result<()> {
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
        writeln!(
            out,
            "info string exact margin {:+} nodes {} time {elapsed:.6} s",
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
        writeln!(out, "  a b c d e f g h")?;
        let (rows, _) = diagram.as_bytes().as_chunks::<8>();
        for (rank, row) in rows.iter().enumerate() {
            write!(out, "{} ", rank + 1)?;
            for (file, &cell) in row.iter().enumerate() {
                let cell = if moves & (1 << (rank * 8 + file)) != 0 {
                    b'*'
                } else {
                    cell
                };
                write!(out, "{} ", char::from(cell))?;
            }
            writeln!(out)?;
        }
        writeln!(
            out,
            "{:?} to move  |  X:{} O:{}  |  moves:{}",
            self.side,
            diagram.matches('X').count(),
            diagram.matches('O').count(),
            moves.count_ones()
        )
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
    fn invalid_position_preserves_the_previous_board() -> io::Result<()> {
        let mut uci = Uci {
            board: Board::start(),
            side: Color::Black,
            rule: Rule::Othello,
            debug: false,
            worker: None,
            hash_mib: DEFAULT_HASH_MIB,
            table: None,
        };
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
        let score = evaluate(previous.0, previous.0.moves());
        assert_eq!(out, format!("info string heuristic {score:+}\n").as_bytes());
        Ok(())
    }
}
