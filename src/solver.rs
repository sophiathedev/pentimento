pub use crate::board::Action;
use crate::board::{Board, Square, squares};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const MAX_EMPTIES: u32 = 18;
pub const TIMED_MAX_EMPTIES: u32 = MAX_EMPTIES + 1;
const INF: i8 = 65;
const CORNERS: u64 = 0x8100_0000_0000_0081;
const TABLE_BITS: u32 = 17;
const MIN_TT_EMPTIES: u32 = 7;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Solution {
    pub action: Action,
    pub margin: i8,
    pub nodes: u64,
}

/// Solve Othello from the side to move, using the actual final disc difference.
/// Returns `None` when more than 18 squares are empty.
pub fn solve(board: Board) -> Option<Solution> {
    solve_with(board, MAX_EMPTIES, |_| true)
}

/// Solve at most one placement earlier, returning a result only if the proof finishes in time.
pub fn solve_until(board: Board, deadline: Instant, stop: &AtomicBool) -> Option<Solution> {
    let alive = || !stop.load(Ordering::Relaxed) && Instant::now() < deadline;
    if !alive() {
        return None;
    }
    let mut next_check = 0;
    let solution = solve_with(board, TIMED_MAX_EMPTIES, |nodes| {
        if nodes < next_check {
            return true;
        }
        next_check = nodes + 256;
        alive()
    })?;
    alive().then_some(solution)
}

fn solve_with(board: Board, max_empties: u32, alive: impl FnMut(u64) -> bool) -> Option<Solution> {
    let empties = empty_squares(board);
    let remaining = empties.count_ones();
    if remaining > max_empties {
        return None;
    }
    let mut search = Search {
        table: if remaining >= MIN_TT_EMPTIES {
            vec![None; 1 << (remaining - 1).clamp(10, TABLE_BITS)]
        } else {
            Vec::new()
        },
        nodes: 0,
        alive,
    };
    let (margin, action) = search.negamax(board, None, empties, -INF, INF)?;
    Some(Solution {
        action,
        margin,
        nodes: search.nodes,
    })
}

#[derive(Clone, Copy)]
enum Bound {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy)]
struct Entry {
    board: Board,
    score: i8,
    best: Square,
    bound: Bound,
}

struct Search<F> {
    table: Vec<Option<Entry>>,
    nodes: u64,
    alive: F,
}

#[derive(Clone, Copy)]
struct Child {
    board: Board,
    moves: u64,
    square: Square,
    order: i16,
}

impl<F: FnMut(u64) -> bool> Search<F> {
    fn negamax(
        &mut self,
        board: Board,
        moves: Option<u64>,
        empties: u64,
        mut alpha: i8,
        beta: i8,
    ) -> Option<(i8, Action)> {
        if !(self.alive)(self.nodes) {
            return None;
        }
        let remaining = empties.count_ones();
        if remaining == 1 {
            return Some(self.last(board, squares(empties).next().unwrap()));
        }
        self.nodes += 1;
        if remaining == 2 {
            if let Some((score, square)) = self.last_pair(board, empties, beta) {
                return Some((score, Action::Play(square)));
            }
            if let Some((score, _)) = self.last_pair(board.passed(), empties, -alpha) {
                self.nodes += 1;
                return Some((-score, Action::Pass));
            }
            return Some((margin(board), Action::GameOver));
        }
        let moves = moves.unwrap_or_else(|| board.moves());
        if moves == 0 {
            let passed = board.passed();
            if empties != 0 {
                let replies = passed.moves();
                if replies != 0 {
                    let (margin, _) =
                        self.negamax(passed, Some(replies), empties, -beta, -alpha)?;
                    return Some((-margin, Action::Pass));
                }
            }
            return Some((margin(board), Action::GameOver));
        }

        let first = squares(moves).next().unwrap();
        let slot =
            (remaining >= MIN_TT_EMPTIES).then(|| table_slot(board) & (self.table.len() - 1));
        let entry = slot.and_then(|slot| self.table[slot].filter(|hit| hit.board == board));
        if let Some(hit) = entry
            && match hit.bound {
                Bound::Exact => true,
                Bound::Lower => hit.score >= beta,
                Bound::Upper => hit.score <= alpha,
            }
        {
            return Some((hit.score, Action::Play(hit.best)));
        }

        let original_alpha = alpha;
        let mut best = first;
        let mut score = -INF;
        let mut visit = |square: Square, child: Board, replies| {
            let rest = empties ^ square.bit();
            let value = if remaining >= 6 && score != -INF && alpha + 1 < beta {
                // A later move only needs a full window if it improves alpha without cutting off.
                let probe = -self.negamax(child, replies, rest, -alpha - 1, -alpha)?.0;
                if probe > alpha && probe < beta {
                    -self.negamax(child, replies, rest, -beta, -alpha)?.0
                } else {
                    probe
                }
            } else {
                -self.negamax(child, replies, rest, -beta, -alpha)?.0
            };
            if value > score {
                score = value;
                best = square;
            }
            alpha = alpha.max(value);
            Some(alpha >= beta)
        };

        if remaining >= 6 {
            let odd = odd_quadrants(empties);
            let mut children = [Child {
                board,
                moves,
                square: first,
                order: 0,
            }; TIMED_MAX_EMPTIES as usize];
            let count = moves.count_ones() as usize;
            for (child, square) in children.iter_mut().zip(squares(moves)) {
                let board = board.play(square);
                let replies = board.moves();
                let square_bit = square.bit();
                let order = if entry.is_some_and(|hit| hit.best == square) {
                    -1024
                } else {
                    8 * replies.count_ones() as i16 + 8 * (replies & CORNERS).count_ones() as i16
                        - 32 * i16::from(square_bit & CORNERS != 0)
                        - 4 * i16::from(square_bit & odd != 0)
                };
                *child = Child {
                    board,
                    moves: replies,
                    square,
                    order,
                };
            }
            children[..count].sort_unstable_by_key(|child| child.order);
            for child in &children[..count] {
                if visit(child.square, child.board, Some(child.moves))? {
                    break;
                }
            }
        } else {
            let priority = moves & (CORNERS | odd_quadrants(empties));
            for square in squares(priority).chain(squares(moves ^ priority)) {
                let child = board.play(square);
                if visit(square, child, None)? {
                    break;
                }
            }
        }

        if let Some(slot) = slot {
            let bound = if score <= original_alpha {
                Bound::Upper
            } else if score >= beta {
                Bound::Lower
            } else {
                Bound::Exact
            };
            self.table[slot] = Some(Entry {
                board,
                score,
                best,
                bound,
            });
        }
        Some((score, Action::Play(best)))
    }

    #[inline]
    fn last(&mut self, board: Board, square: Square) -> (i8, Action) {
        self.nodes += 1;
        let score = margin(board);
        let flips = board.flips(square).count_ones() as i8;
        if flips != 0 {
            return (score + 1 + 2 * flips, Action::Play(square));
        }
        let flips = board.passed().flips(square).count_ones() as i8;
        if flips != 0 {
            self.nodes += 1;
            return (score - 1 - 2 * flips, Action::Pass);
        }
        (score, Action::GameOver)
    }

    #[inline]
    fn last_pair(&mut self, board: Board, empties: u64, beta: i8) -> Option<(i8, Square)> {
        let mut best = None;
        for square in squares(empties) {
            let flips = board.flips(square);
            if flips == 0 {
                continue;
            }
            let last = squares(empties ^ square.bit()).next().unwrap();
            let score = -self.last(board.play_flipped(square, flips), last).0;
            if score >= beta {
                return Some((score, square));
            }
            if best.is_none_or(|(best, _)| score > best) {
                best = Some((score, square));
            }
        }
        best
    }
}

fn empty_squares(board: Board) -> u64 {
    let (player, opponent) = board.bitboards();
    !(player | opponent)
}

fn margin(board: Board) -> i8 {
    let (player, opponent) = board.bitboards();
    player.count_ones() as i8 - opponent.count_ones() as i8
}

fn table_slot(board: Board) -> usize {
    let (player, opponent) = board.bitboards();
    let hash = player.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ opponent.wrapping_mul(0xbf58_476d_1ce4_e5b9).rotate_left(23);
    (hash >> (64 - TABLE_BITS)) as usize
}

fn odd_quadrants(empties: u64) -> u64 {
    // Fold each 4×4 quadrant to its low bit, then spread the parity across the quadrant.
    let rows = empties ^ (empties >> 16);
    let rows = rows ^ (rows >> 8);
    let cols = rows ^ (rows >> 2);
    let cols = cols ^ (cols >> 1);
    (cols & 0x0000_0011_0000_0011).wrapping_mul(0x0f0f_0f0f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Color;

    #[test]
    fn finds_the_exact_winning_move() {
        let diagram = "XXOO-XO-XXXXXXO-O-OXXX---OXXOXX--XXOXO--OOOOOOO-XXXXXXX-XXXXX---";
        let board = Board::from_diagram(diagram, Color::Black).unwrap();
        let solution = solve(board).unwrap();
        assert_eq!(solution.margin, 16);
        assert_eq!(solution.action, Action::Play(Square::parse("e1").unwrap()));
    }

    #[test]
    fn handles_passes_and_early_game_over() {
        let diagram = format!("XO-{}", "X".repeat(61));
        for (side, action, margin) in [
            (Color::Black, Action::Play(Square::parse("c1").unwrap()), 64),
            (Color::White, Action::Pass, -64),
        ] {
            let board = Board::from_diagram(&diagram, side).unwrap();
            let result = solve(board).unwrap();
            assert_eq!((result.action, result.margin), (action, margin));
        }

        let diagram = format!("{}{}", "X".repeat(46), "-".repeat(18));
        let board = Board::from_diagram(&diagram, Color::Black).unwrap();
        let result = solve(board).unwrap();
        assert_eq!((result.action, result.margin), (Action::GameOver, 46));
        let too_early = format!("{}{}", "X".repeat(45), "-".repeat(19));
        assert!(solve(Board::from_diagram(&too_early, Color::Black).unwrap()).is_none());
    }

    #[test]
    fn solves_two_empty_squares_with_a_forced_pass() {
        let diagram = "--XXXXOXXXXXXOOXXOXOOOOXXOXOOOOXXOOOXOOXXOXOOXOXXOOOOOXXXOOXXXXX";
        let board = Board::from_diagram(diagram, Color::Black).unwrap();
        let black = solve(board).unwrap();
        let white = solve(board.passed()).unwrap();
        assert_eq!((black.action, black.margin), (Action::Pass, -12));
        assert_eq!(
            (white.action, white.margin),
            (Action::Play(Square::parse("a1").unwrap()), 12)
        );
    }

    #[test]
    fn timed_solver_returns_only_a_finished_proof() {
        let diagram = concat!(
            "XO-XXXXX", "XXXXXXXX", "XXXXXXXX", "XXXXXXXX", "XX--XX--", "-X----X-", "-X-----X",
            "XX--XXXX",
        );
        let board = Board::from_diagram(diagram, Color::White).unwrap();
        assert_eq!(empty_squares(board).count_ones(), TIMED_MAX_EMPTIES);
        assert!(solve(board).is_none());
        let stop = AtomicBool::new(false);
        assert!(solve_until(board, Instant::now(), &stop).is_none());
        assert!(solve_with(board, TIMED_MAX_EMPTIES, |nodes| nodes < 1).is_none());

        let future = Instant::now() + std::time::Duration::from_secs(1);
        let best = solve_until(board, future, &stop).unwrap();
        assert_eq!(best.action, Action::Pass);
        let child = board.passed().play(Square::parse("c1").unwrap());
        assert_eq!(best.margin, solve(child).unwrap().margin);
        stop.store(true, Ordering::Relaxed);
        assert!(solve_until(board, future, &stop).is_none());
    }
}
