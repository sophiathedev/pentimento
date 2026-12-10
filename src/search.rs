use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::board::{Action, Board, Color, Square, squares};
use crate::perft::Rule;
use crate::tt::{Bound, DEFAULT_HASH_MIB, Position, TranspositionTable};

const INF: i32 = 100_000;
const CORNERS: u64 = 0x8100_0000_0000_0081;
const MAX_PLY: usize = 129;
pub const TERMINAL_UNIT: i32 = 1_000;

pub struct Limits {
    pub depth: u8,
    pub nodes: Option<u64>,
    pub time: Option<Duration>,
    pub root_moves: Option<u64>,
}

pub struct Iteration {
    pub depth: u8,
    pub score: i32,
    pub nodes: u64,
    pub time: Duration,
    pub action: Action,
    pub hashfull: usize,
    pub pv: Vec<Action>,
}

/// Return the best action from the deepest completed iteration, or a legal
/// fallback if stopped earlier. A root mask without a legal move returns None.
pub fn search(
    board: Board,
    rule: Rule,
    limits: Limits,
    stop: &AtomicBool,
    report: impl FnMut(Iteration),
) -> Option<Action> {
    let mut table = TranspositionTable::new(DEFAULT_HASH_MIB).unwrap_or_default();
    search_with_table(board, Color::Black, rule, limits, stop, &mut table, report)
}

pub fn search_with_table(
    board: Board,
    side: Color,
    rule: Rule,
    limits: Limits,
    stop: &AtomicBool,
    table: &mut TranspositionTable,
    mut report: impl FnMut(Iteration),
) -> Option<Action> {
    let moves = board.moves();
    let allowed = match limits.root_moves {
        Some(mask) if mask & moves == 0 => return None,
        Some(mask) => mask & moves,
        None => moves,
    };
    let mut best = match squares(allowed).next() {
        Some(square) => Action::Play(square),
        None if rule == Rule::Othello && board.passed().has_moves() => Action::Pass,
        None => Action::GameOver,
    };
    if best == Action::GameOver {
        report(Iteration {
            depth: 0,
            score: terminal(board),
            nodes: 0,
            time: Duration::ZERO,
            action: best,
            hashfull: table.hashfull(),
            pv: Vec::new(),
        });
        return Some(best);
    }

    table.new_search();
    let root = Position::new(board, side, rule);
    let mut search = Search {
        rule,
        stop,
        start: Instant::now(),
        limits,
        nodes: 0,
        table,
        pv: vec![Vec::new(); MAX_PLY],
    };
    let max_depth = search.limits.depth.min((64 - board.count()) as u8);
    for depth in 1..=max_depth {
        let result = match best {
            Action::Play(previous) => search.root(root, allowed, depth, previous),
            Action::Pass => search
                .negamax(root, depth, 0, -INF, INF)
                .map(|score| (score, Action::Pass)),
            Action::GameOver => unreachable!(),
        };
        let Some((score, action)) = result else {
            break;
        };
        best = action;
        report(Iteration {
            depth,
            score,
            nodes: search.nodes,
            time: search.start.elapsed(),
            action,
            hashfull: search.table.hashfull(),
            pv: search.pv[0].clone(),
        });
        if search.expired() {
            break;
        }
    }
    Some(best)
}

struct Search<'a> {
    rule: Rule,
    stop: &'a AtomicBool,
    start: Instant,
    limits: Limits,
    nodes: u64,
    table: &'a mut TranspositionTable,
    pv: Vec<Vec<Action>>,
}

impl Search<'_> {
    fn expired(&self) -> bool {
        self.limits
            .time
            .is_some_and(|limit| self.start.elapsed() >= limit)
    }

    #[inline]
    fn visit(&mut self) -> Option<()> {
        if self.stop.load(Ordering::Relaxed)
            || self.limits.nodes.is_some_and(|limit| self.nodes >= limit)
            || (self.nodes.is_multiple_of(256) && self.expired())
        {
            return None;
        }
        self.nodes += 1;
        Some(())
    }

    fn root(
        &mut self,
        position: Position,
        moves: u64,
        depth: u8,
        previous: Square,
    ) -> Option<(i32, Action)> {
        self.visit()?;
        let mut score = -INF;
        let mut best = previous;
        for square in ordered(moves, Some(previous)) {
            let value = self.search_child(
                position.play(square, depth > 2),
                depth - 1,
                1,
                score,
                INF,
                score == -INF,
            )?;
            if value > score {
                score = value;
                best = square;
                self.set_pv(0, Action::Play(square));
            }
        }
        Some((score, Action::Play(best)))
    }

    #[inline]
    fn search_child(
        &mut self,
        child: Position,
        depth: u8,
        ply: usize,
        alpha: i32,
        beta: i32,
        first: bool,
    ) -> Option<i32> {
        if !first && depth != 0 && alpha + 1 < beta {
            // Only a move that improves alpha without cutting off needs a full re-search.
            let probe = -self.negamax(child, depth, ply, -alpha - 1, -alpha)?;
            if probe <= alpha || probe >= beta {
                return Some(probe);
            }
        }
        Some(-self.negamax(child, depth, ply, -beta, -alpha)?)
    }

    fn negamax(
        &mut self,
        position: Position,
        depth: u8,
        ply: usize,
        mut alpha: i32,
        beta: i32,
    ) -> Option<i32> {
        self.visit()?;
        let pv_node = alpha + 1 < beta;
        if pv_node {
            self.pv[ply].clear();
        }
        // Positions below the TT depth cannot reach a keyed node again.
        let entry = if depth >= 2 {
            self.table.get(position)
        } else {
            None
        };
        if let Some(hit) = entry
            && !pv_node
            && hit.depth == depth
            && match hit.bound {
                Bound::Exact => true,
                Bound::Lower => hit.score >= beta,
                Bound::Upper => hit.score <= alpha,
            }
        {
            return Some(hit.score);
        }

        let board = position.board;
        let moves = board.moves();
        if moves == 0 {
            let passed = board.passed();
            if self.rule == Rule::Othello && passed.has_moves() {
                // Search depth counts placements, so a forced pass keeps the depth.
                let score = -self.negamax(position.passed(), depth, ply + 1, -beta, -alpha)?;
                if pv_node {
                    self.set_pv(ply, Action::Pass);
                }
                return Some(score);
            }
            return Some(terminal(board));
        }
        if depth == 0 {
            return Some(evaluate(board, moves));
        }

        let original_alpha = alpha;
        let mut score = -INF;
        let mut best = squares(moves).next().unwrap();
        for square in ordered(moves, entry.map(|hit| hit.best())) {
            let value = self.search_child(
                position.play(square, depth > 2),
                depth - 1,
                ply + 1,
                alpha,
                beta,
                score == -INF,
            )?;
            if value > score {
                score = value;
                best = square;
            }
            if pv_node && alpha < value && value < beta {
                self.set_pv(ply, Action::Play(square));
            }
            alpha = alpha.max(value);
            if alpha >= beta {
                break;
            }
        }
        if depth >= 2 {
            let bound = if score <= original_alpha {
                Bound::Upper
            } else if score >= beta {
                Bound::Lower
            } else {
                Bound::Exact
            };
            self.table.store(position, depth, score, best, bound);
        }
        Some(score)
    }

    fn set_pv(&mut self, ply: usize, action: Action) {
        let (before, after) = self.pv.split_at_mut(ply + 1);
        let line = &mut before[ply];
        line.clear();
        line.push(action);
        line.extend_from_slice(&after[0]);
    }
}

fn ordered(moves: u64, preferred: Option<Square>) -> impl Iterator<Item = Square> {
    let first = preferred.map_or(0, Square::bit) & moves;
    let corners = moves & CORNERS & !first;
    squares(first)
        .chain(squares(corners))
        .chain(squares(moves & !(first | corners)))
}

fn difference(player: u64, opponent: u64) -> i32 {
    player.count_ones() as i32 - opponent.count_ones() as i32
}

fn terminal(board: Board) -> i32 {
    let (player, opponent) = board.bitboards();
    difference(player, opponent) * TERMINAL_UNIT
}

fn evaluate(board: Board, moves: u64) -> i32 {
    let (player, opponent) = board.bitboards();
    let mobility = difference(moves, board.passed().moves());
    let corners = difference(player & CORNERS, opponent & CORNERS);
    let discs = difference(player, opponent);
    let disc_weight = if (player | opponent).count_ones() >= 48 {
        4
    } else {
        0
    };
    14 * mobility + 90 * corners + disc_weight * discs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Color;

    fn reference(board: Board, depth: u8) -> i32 {
        let moves = board.moves();
        if moves == 0 {
            return if board.can_pass() {
                -reference(board.passed(), depth)
            } else {
                terminal(board)
            };
        }
        if depth == 0 {
            return evaluate(board, moves);
        }
        squares(moves)
            .map(|square| -reference(board.play(square), depth - 1))
            .max()
            .unwrap()
    }

    #[test]
    fn matches_full_minimax_at_each_depth() {
        let board = Board::start()
            .play(Square::parse("d3").unwrap())
            .play(Square::parse("c3").unwrap());
        let mut last = 0;
        let action = search(
            board,
            Rule::Othello,
            Limits {
                depth: 5,
                time: None,
                nodes: None,
                root_moves: None,
            },
            &AtomicBool::new(false),
            |iteration| {
                assert_eq!(iteration.depth, last + 1);
                assert_eq!(iteration.score, reference(board, iteration.depth));
                let Action::Play(square) = iteration.action else {
                    panic!("expected a move");
                };
                assert_eq!(
                    -reference(board.play(square), iteration.depth - 1),
                    iteration.score
                );
                assert_eq!(iteration.pv.first(), Some(&iteration.action));
                let mut positions = board;
                let mut plays = 0;
                for action in iteration.pv {
                    match action {
                        Action::Play(square) => {
                            assert_ne!(positions.moves() & square.bit(), 0);
                            positions = positions.play(square);
                            plays += 1;
                        }
                        Action::Pass => {
                            assert!(positions.can_pass());
                            positions = positions.passed();
                        }
                        Action::GameOver => panic!("game over is not a PV move"),
                    }
                }
                assert_eq!(plays, iteration.depth);
                last = iteration.depth;
            },
        );
        assert!(action.is_some());
        assert_eq!(last, 5);
    }

    #[test]
    fn limits_and_forced_pass_preserve_legal_actions() {
        let stop = AtomicBool::new(false);
        let square = Square::parse("e6").unwrap();
        let action = search(
            Board::start(),
            Rule::Othello,
            Limits {
                depth: 5,
                time: Some(Duration::ZERO),
                nodes: None,
                root_moves: Some(square.bit()),
            },
            &stop,
            |_| panic!("zero time cannot complete an iteration"),
        );
        assert_eq!(action, Some(Action::Play(square)));

        let diagram = format!("XO-{}", "X".repeat(61));
        let board = Board::from_diagram(&diagram, Color::White).unwrap();
        for (rule, expected) in [
            (Rule::Othello, Action::Pass),
            (Rule::Reversi, Action::GameOver),
        ] {
            let result = search(
                board,
                rule,
                Limits {
                    depth: 1,
                    time: None,
                    nodes: None,
                    root_moves: None,
                },
                &stop,
                |iteration| {
                    let score = if rule == Rule::Othello {
                        -64_000
                    } else {
                        -61_000
                    };
                    assert_eq!(iteration.score, score);
                    if rule == Rule::Othello {
                        assert_eq!(
                            iteration.pv,
                            [Action::Pass, Action::Play(Square::parse("c1").unwrap())]
                        );
                    } else {
                        assert!(iteration.pv.is_empty());
                    }
                },
            );
            assert_eq!(result, Some(expected));
        }
    }
}
