pub use crate::board::Action;
use crate::board::{Board, Square, squares};
use crate::eval::{CORNERS, patterns};
use std::cell::Cell;
use std::num::NonZeroU8;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub const MAX_EMPTIES: u32 = 18;
pub const TIMED_MAX_EMPTIES: u32 = MAX_EMPTIES + 1;
pub const SELECTIVE_MAX_EMPTIES: u32 = TIMED_MAX_EMPTIES + 1;
const INF: i8 = 65;
const TABLE_BITS: u32 = 17;
const MIN_TT_EMPTIES: u32 = 7;
const MIN_PATTERN_ORDER_EMPTIES: u32 = 11;
const PATTERN_ORDER_DIVISOR: i32 = 16;
const SELECTIVE_MIN_EMPTIES: u32 = 12;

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
    let solution = solve_with(board, TIMED_MAX_EMPTIES, timed_checks(|| deadline, stop))?;
    alive().then_some(solution)
}

/// Seed an exact search with a selective search to terminal. Return only a completed proof.
pub fn solve_staged_until(board: Board, deadline: Instant, stop: &AtomicBool) -> Option<Solution> {
    let empties = empty_squares(board);
    let remaining = empties.count_ones();
    let now = Instant::now();
    if remaining > SELECTIVE_MAX_EMPTIES || now >= deadline || stop.load(Ordering::Relaxed) {
        return None;
    }
    let stage_deadline = Cell::new(now + ((deadline - now) / 4).min(Duration::from_millis(12)));
    let mut search = Search::new(remaining, timed_checks(|| stage_deadline.get(), stop));
    if let Some((_, Action::Play(square))) = search.negamax::<true>(board, None, empties, -INF, INF)
    {
        search.remember_move(board, square);
    }
    stage_deadline.set(deadline);
    if Instant::now() >= deadline || stop.load(Ordering::Relaxed) {
        return None;
    }
    let (margin, action) = search.negamax::<false>(board, None, empties, -INF, INF)?;
    (Instant::now() < deadline && !stop.load(Ordering::Relaxed)).then_some(Solution {
        action,
        margin,
        nodes: search.nodes,
    })
}

fn timed_checks(deadline: impl Fn() -> Instant, stop: &AtomicBool) -> impl FnMut(u64) -> bool {
    let mut next_check = 0;
    move |nodes| {
        if nodes < next_check {
            return true;
        }
        next_check = nodes + 256;
        !stop.load(Ordering::Relaxed) && Instant::now() < deadline()
    }
}

fn solve_with(board: Board, max_empties: u32, alive: impl FnMut(u64) -> bool) -> Option<Solution> {
    let empties = empty_squares(board);
    let remaining = empties.count_ones();
    if remaining > max_empties {
        return None;
    }
    let mut search = Search::new(remaining, alive);
    let (margin, action) = search.negamax::<false>(board, None, empties, -INF, INF)?;
    Some(Solution {
        action,
        margin,
        nodes: search.nodes,
    })
}

#[derive(Clone, Copy)]
struct Entry {
    board: Board,
    lower: i8,
    upper: i8,
    best: NonZeroU8,
}

impl Entry {
    fn new(board: Board, best: Square) -> Self {
        Self {
            board,
            lower: -INF,
            upper: INF,
            best: Self::encode(best),
        }
    }

    fn encode(square: Square) -> NonZeroU8 {
        NonZeroU8::new(square.index() as u8 + 1).unwrap()
    }

    fn best(self) -> Square {
        Square::from_index(self.best.get() - 1)
    }

    fn merge(&mut self, score: i8, best: Square, alpha: i8, beta: i8) {
        if score < beta {
            self.upper = self.upper.min(score);
        }
        if score > alpha && score >= self.lower {
            self.lower = score;
            self.best = Self::encode(best);
        } else if self.lower == -INF {
            // An upper bound can suggest an ordering move until a witness is available.
            self.best = Self::encode(best);
        }
        debug_assert!(self.lower <= self.upper);
    }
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
    fn new(remaining: u32, alive: F) -> Self {
        Self {
            table: if remaining >= MIN_TT_EMPTIES {
                vec![None; 1 << (remaining - 1).clamp(10, TABLE_BITS)]
            } else {
                Vec::new()
            },
            nodes: 0,
            alive,
        }
    }

    fn remember_move(&mut self, board: Board, best: Square) {
        if self.table.is_empty() {
            return;
        }
        let index = table_slot(board) & (self.table.len() - 1);
        let slot = &mut self.table[index];
        if slot.is_none_or(|hit| hit.board != board) {
            *slot = Some(Entry::new(board, best));
        }
    }

    fn negamax<const SELECTIVE: bool>(
        &mut self,
        board: Board,
        moves: Option<u64>,
        empties: u64,
        mut alpha: i8,
        mut beta: i8,
    ) -> Option<(i8, Action)> {
        if !(self.alive)(self.nodes) {
            return None;
        }
        let remaining = empties.count_ones();
        match remaining {
            1 => return Some(self.last(board, squares(empties).next().unwrap())),
            2 => return Some(self.last_two(board, empties, alpha, beta)),
            3 => return self.last_small::<false>(board, empties, alpha, beta),
            4 => return self.last_small::<true>(board, empties, alpha, beta),
            _ => {}
        }
        self.nodes += 1;
        let moves = moves.unwrap_or_else(|| board.moves());
        if moves == 0 {
            let passed = board.passed();
            if empties != 0 {
                let replies = passed.moves();
                if replies != 0 {
                    let (margin, _) =
                        self.negamax::<SELECTIVE>(passed, Some(replies), empties, -beta, -alpha)?;
                    return Some((-margin, Action::Pass));
                }
            }
            return Some((margin(board), Action::GameOver));
        }

        let first = squares(moves).next().unwrap();
        let slot =
            (remaining >= MIN_TT_EMPTIES).then(|| table_slot(board) & (self.table.len() - 1));
        let entry = slot.and_then(|slot| self.table[slot].filter(|hit| hit.board == board));
        let selective = SELECTIVE && remaining >= SELECTIVE_MIN_EMPTIES;
        if let Some(hit) = entry {
            if hit.lower == hit.upper || hit.lower >= beta {
                return Some((hit.lower, Action::Play(hit.best())));
            }
            if hit.upper <= alpha {
                return Some((hit.upper, Action::Play(hit.best())));
            }
            if !selective {
                alpha = alpha.max(hit.lower);
                beta = beta.min(hit.upper);
            }
        }

        let original_alpha = alpha;
        let mut best = first;
        let mut score = -INF;
        let mut visit = |square: Square, child: Board, replies| {
            let rest = empties ^ square.bit();
            let value = if remaining >= 6 && score != -INF && alpha + 1 < beta {
                // A later move only needs a full window if it improves alpha without cutting off.
                let probe = -self
                    .negamax::<SELECTIVE>(child, replies, rest, -alpha - 1, -alpha)?
                    .0;
                if probe > alpha && probe < beta {
                    -self
                        .negamax::<SELECTIVE>(child, replies, rest, -beta, -alpha)?
                        .0
                } else {
                    probe
                }
            } else {
                -self
                    .negamax::<SELECTIVE>(child, replies, rest, -beta, -alpha)?
                    .0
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
            }; SELECTIVE_MAX_EMPTIES as usize];
            let count = moves.count_ones() as usize;
            let use_patterns = remaining >= MIN_PATTERN_ORDER_EMPTIES && count > 1;
            for (child, square) in children.iter_mut().zip(squares(moves)) {
                let board = board.play(square);
                let replies = board.moves();
                let square_bit = square.bit();
                let order = if entry.is_some_and(|hit| hit.best() == square) {
                    -1024
                } else {
                    // The child is from the opponent's viewpoint. Lower scores sort first.
                    let pattern = if use_patterns {
                        (patterns::evaluate_ordering(board, remaining - 1) / PATTERN_ORDER_DIVISOR)
                            as i16
                    } else {
                        0
                    };
                    8 * replies.count_ones() as i16 + 8 * (replies & CORNERS).count_ones() as i16
                        - 32 * i16::from(square_bit & CORNERS != 0)
                        - 4 * i16::from(square_bit & odd != 0)
                        + pattern
                };
                *child = Child {
                    board,
                    moves: replies,
                    square,
                    order,
                };
            }
            children[..count].sort_unstable_by_key(|child| child.order);
            let width = if remaining == SELECTIVE_MAX_EMPTIES {
                4
            } else {
                2
            };
            let visit_count = if selective { count.min(width) } else { count };
            for child in &children[..visit_count] {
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

        // Only full-width subtrees provide bounds that the proof can reuse.
        if !selective && let Some(slot) = slot {
            let mut hit = entry.unwrap_or_else(|| Entry::new(board, best));
            hit.merge(score, best, original_alpha, beta);
            self.table[slot] = Some(hit);
            if hit.lower == hit.upper {
                return Some((hit.lower, Action::Play(hit.best())));
            }
        }
        Some((score, Action::Play(best)))
    }

    fn last_small<const FOUR: bool>(
        &mut self,
        board: Board,
        empties: u64,
        alpha: i8,
        beta: i8,
    ) -> Option<(i8, Action)> {
        self.nodes += 1;
        let priority = empties & (CORNERS | odd_quadrants(empties));
        for passed in [false, true] {
            let (position, mut alpha, beta) = if passed {
                (board.passed(), -beta, -alpha)
            } else {
                (board, alpha, beta)
            };
            let mut best = None;
            let mut score = -INF;
            for square in squares(priority).chain(squares(empties ^ priority)) {
                let flips = position.flips(square);
                if flips == 0 {
                    continue;
                }
                if passed && best.is_none() {
                    self.nodes += 1;
                }
                if !(self.alive)(self.nodes) {
                    return None;
                }
                let child = position.play_flipped(square, flips);
                let rest = empties ^ square.bit();
                let value = if FOUR {
                    -self.last_small::<false>(child, rest, -beta, -alpha)?.0
                } else {
                    -self.last_two(child, rest, -beta, -alpha).0
                };
                if value > score {
                    score = value;
                    best = Some(square);
                }
                if score >= beta {
                    break;
                }
                alpha = alpha.max(score);
            }
            if let Some(square) = best {
                return Some(if passed {
                    (-score, Action::Pass)
                } else {
                    (score, Action::Play(square))
                });
            }
        }
        Some((margin(board), Action::GameOver))
    }

    #[inline]
    fn last_two(&mut self, board: Board, empties: u64, alpha: i8, beta: i8) -> (i8, Action) {
        self.nodes += 1;
        if let Some((score, square)) = self.last_pair(board, empties, beta) {
            return (score, Action::Play(square));
        }
        if let Some((score, _)) = self.last_pair(board.passed(), empties, -alpha) {
            self.nodes += 1;
            return (-score, Action::Pass);
        }
        (margin(board), Action::GameOver)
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
    fn complementary_bounds_keep_the_lower_bound_move() {
        let board = Board::start();
        let mut moves = squares(board.moves());
        let witness = moves.next().unwrap();
        let upper_move = moves.next().unwrap();
        let mut hit = Entry::new(board, upper_move);
        assert_eq!(
            std::mem::size_of::<Option<Entry>>(),
            std::mem::size_of::<Entry>()
        );
        hit.merge(12, witness, 11, 12);
        hit.merge(14, upper_move, 14, 15);
        assert_eq!((hit.lower, hit.upper, hit.best()), (12, 14, witness));
        hit.merge(12, upper_move, 12, 13);
        assert_eq!((hit.lower, hit.upper, hit.best()), (12, 12, witness));

        let mut hit = Entry::new(board, upper_move);
        hit.merge(-4, upper_move, -4, -3);
        hit.merge(-4, witness, -5, -4);
        assert_eq!((hit.lower, hit.upper, hit.best()), (-4, -4, witness));
    }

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
    fn specialized_leaves_match_exhaustive_search() {
        fn exhaustive(board: Board) -> i8 {
            let moves = board.moves();
            if moves == 0 {
                return if board.can_pass() {
                    -exhaustive(board.passed())
                } else {
                    margin(board)
                };
            }
            squares(moves)
                .map(|square| -exhaustive(board.play(square)))
                .max()
                .unwrap()
        }

        let mut seed = 15213u64;
        for _ in 0..64 {
            let mut board = Board::start();
            while board.count() < 60 {
                let moves = board.moves();
                if moves == 0 {
                    if !board.can_pass() {
                        break;
                    }
                    board = board.passed();
                    continue;
                }
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let index = (seed >> 32) as usize % moves.count_ones() as usize;
                board = board.play(squares(moves).nth(index).unwrap());
            }
            if board.count() != 60 {
                continue;
            }
            for position in [board, board.passed()] {
                let result = solve(position).unwrap();
                assert_eq!(result.margin, exhaustive(position));
                match result.action {
                    Action::Play(square) => {
                        assert_ne!(position.moves() & square.bit(), 0);
                        assert_eq!(result.margin, -exhaustive(position.play(square)));
                    }
                    Action::Pass => assert!(position.can_pass()),
                    Action::GameOver => assert_eq!(position.moves() | position.passed().moves(), 0),
                }
            }
        }

        for empties in 3..=4 {
            let diagram = format!("XO{}{}", "-".repeat(empties), "X".repeat(62 - empties));
            let board = Board::from_diagram(&diagram, Color::White).unwrap();
            assert!(board.can_pass());
            assert_eq!(solve(board).unwrap().action, Action::Pass);
            assert_eq!(solve(board).unwrap().margin, -((65 - empties) as i8));
        }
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

    #[test]
    fn staged_solver_rechecks_a_wrong_selective_result() {
        let board = Board::from_diagram(
            "--OXXX--XOOOXX-XXOOXOOXXXXXOOXXXXXXXOXOXXOXXXOXX--XXOX--OOOO-X--",
            Color::Black,
        )
        .unwrap();
        let empties = empty_squares(board);
        let mut search = Search::new(empties.count_ones(), |_| true);
        let (guess, action) = search
            .negamax::<true>(board, None, empties, -INF, INF)
            .unwrap();
        let Action::Play(preferred) = action else {
            panic!("expected a selective move");
        };
        assert_eq!(guess, -18);
        assert!(
            search
                .table
                .iter()
                .flatten()
                .all(|entry| { empty_squares(entry.board).count_ones() < SELECTIVE_MIN_EMPTIES })
        );
        search.remember_move(board, preferred);
        let proven = search
            .negamax::<false>(board, None, empties, -INF, INF)
            .unwrap();
        assert_eq!(proven, (-12, Action::Play(Square::parse("b1").unwrap())));

        let stop = AtomicBool::new(false);
        let deadline = Instant::now() + Duration::from_secs(1);
        let solution = solve_staged_until(board, deadline, &stop).unwrap();
        assert_eq!((solution.margin, solution.action), proven);
        assert!(solve_staged_until(board, Instant::now(), &stop).is_none());
        stop.store(true, Ordering::Relaxed);
        assert!(solve_staged_until(board, deadline, &stop).is_none());
    }
}
