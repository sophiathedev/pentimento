use std::io::{self, BufRead, Write};
use std::time::Instant;

use kiloman::board::{Board, Color, Square};
use kiloman::perft::{Rule, divide};
use kiloman::solver::{self, Action};

struct Uci {
    board: Board,
    side: Color,
    rule: Rule,
    debug: bool,
}

fn main() -> io::Result<()> {
    let mut uci = Uci {
        board: Board::start(),
        side: Color::Black,
        rule: Rule::Othello,
        debug: false,
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let tokens: Vec<_> = line.split_ascii_whitespace().collect();
        match tokens.as_slice() {
            ["quit" | "exit"] => break,
            _ => uci.command(&tokens, &mut out)?,
        }
        out.flush()?;
    }
    Ok(())
}

impl Uci {
    fn command(&mut self, tokens: &[&str], out: &mut impl Write) -> io::Result<()> {
        match tokens {
            ["uci"] => writeln!(
                out,
                "id name Kiloman {}\nid author Kiloman\noption name Rule type combo default Othello var Othello var Reversi\nuciok",
                env!("CARGO_PKG_VERSION")
            )?,
            ["isready"] => writeln!(out, "readyok")?,
            ["ucinewgame"] => {
                self.board = Board::start();
                self.side = Color::Black;
            }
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
            ["go", "perft", depth, args @ ..] => {
                let cached = args.is_empty();
                if let Ok(depth) = depth.parse::<u32>()
                    && (cached || args == ["nocache"])
                {
                    self.perft(depth, cached, out)?;
                } else {
                    writeln!(out, "info error: expected 'go perft <depth> [nocache]'")?;
                }
            }
            ["go", "solve"] => self.solve(out)?,
            ["go", ..] => writeln!(
                out,
                "info error: expected 'go perft <depth> [nocache]' or 'go solve'"
            )?,
            ["debug", "on"] => self.debug = true,
            ["debug", "off"] => self.debug = false,
            ["d" | "display" | "board"] if self.debug => self.display(out)?,
            ["stop"] | [] => {}
            [command, ..] => writeln!(out, "info error: unknown command '{command}'")?,
        }
        Ok(())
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
        match solution.action {
            Action::Play(square) => writeln!(out, "bestmove {square}"),
            Action::Pass => writeln!(out, "bestmove pass"),
            Action::GameOver => writeln!(out, "bestmove 0000"),
        }
    }

    fn perft(&self, depth: u32, cached: bool, out: &mut impl Write) -> io::Result<()> {
        if depth == 0 {
            return writeln!(out, "Nodes searched: 1\nTime: 0.000000000 s");
        }
        let start = Instant::now();
        let lines = divide(self.board, depth, self.rule, cached);
        let elapsed = start.elapsed().as_secs_f64();
        let mut total = 0;
        if lines.is_empty() {
            writeln!(out, "(game over)")?;
        }
        for (square, nodes) in lines {
            if let Some(square) = square {
                writeln!(out, "{square}: {nodes}")?;
            } else {
                writeln!(out, "pass: {nodes}")?;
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
        Ok(())
    }
}
