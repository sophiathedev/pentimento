pub use crate::board::Action;
use crate::board::{Board, Square, squares};
use crate::eval::{CORNERS, evaluate_with_moves, model_score_in_discs, neighbors, patterns};
use std::cell::Cell;
use std::num::NonZeroU8;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

mod last_flip;

pub const MAX_EMPTIES: u32 = 24;
pub const CLOCK_EXACT_EMPTIES: u32 = 18;
pub const TIMED_MAX_EMPTIES: u32 = CLOCK_EXACT_EMPTIES + 1;
pub const SELECTIVE_MAX_EMPTIES: u32 = TIMED_MAX_EMPTIES + 1;
pub(crate) const HANDOFF_EMPTIES: u32 = 12;
const INF: i8 = 65;
const TABLE_BITS: u32 = 17;
const ANALYSIS_TABLE_BITS: u32 = 19;
const MIN_TT_EMPTIES: u32 = 7;
const MIN_CHILD_CUTOFF_EMPTIES: u32 = 12;
const MIN_PATTERN_ORDER_EMPTIES: u32 = 11;
const REGION_PARITY_EMPTIES: std::ops::RangeInclusive<u32> = 13..=18;
const MIN_SHALLOW_ORDER_EMPTIES: u32 = 21;
const PATTERN_ORDER_DIVISOR: i32 = 16;
const SELECTIVE_MIN_EMPTIES: u32 = 12;
const MIN_STABILITY_EMPTIES: u32 = 8;
const A_FILE: u64 = 0x0101_0101_0101_0101;
const H_FILE: u64 = A_FILE << 7;
const EDGES: u64 = 0xff81_8181_8181_81ff;
const STABLE_EDGE_COUNTS: [u8; 256] = {
    let mut counts = [0; 256];
    let mut index = 0;
    while index < counts.len() {
        let bits = index as u8;
        let low = 0xff_u16 >> (8 - bits.trailing_ones());
        let high = 0xff_u16 << (8 - bits.leading_ones());
        let stable = (low | high) as u8;
        counts[index] = stable.count_ones() as u8 | ((stable & 0x7e).count_ones() as u8) << 4;
        index += 1;
    }
    counts
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Solution {
    pub action: Action,
    pub margin: i8,
    pub nodes: u64,
}

/// Solve Othello from the side to move, using the actual final disc difference.
/// Returns `None` when more than [`MAX_EMPTIES`] squares are empty.
pub fn solve(board: Board) -> Option<Solution> {
    if 64 - board.count() <= SELECTIVE_MAX_EMPTIES {
        solve_with::<{ SELECTIVE_MAX_EMPTIES as usize }>(board, SELECTIVE_MAX_EMPTIES, |_| true)
    } else {
        solve_with::<{ MAX_EMPTIES as usize }>(board, MAX_EMPTIES, |_| true)
    }
}

/// Solve up to [`TIMED_MAX_EMPTIES`] empties, returning only a proof completed in time.
pub fn solve_until(board: Board, deadline: Instant, stop: &AtomicBool) -> Option<Solution> {
    let alive = || !stop.load(Ordering::Relaxed) && Instant::now() < deadline;
    if !alive() {
        return None;
    }
    let solution = solve_with::<{ SELECTIVE_MAX_EMPTIES as usize }>(
        board,
        TIMED_MAX_EMPTIES,
        timed_checks(|| deadline, stop),
    )?;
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
    let mut search = Search::<_>::new(remaining, timed_checks(|| stage_deadline.get(), stop));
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

fn solve_with<const CHILD_CAPACITY: usize>(
    board: Board,
    max_empties: u32,
    mut alive: impl FnMut(u64) -> bool,
) -> Option<Solution> {
    let empties = empty_squares(board);
    let remaining = empties.count_ones();
    if remaining > max_empties {
        return None;
    }
    debug_assert!(remaining as usize <= CHILD_CAPACITY);
    let root_moves = (CHILD_CAPACITY > SELECTIVE_MAX_EMPTIES as usize).then(|| board.moves());
    if root_moves == Some(0) && !board.passed().has_moves() {
        return alive(0).then(|| Solution {
            action: Action::GameOver,
            margin: margin(board),
            nodes: 1,
        });
    }
    let mut search = Search::<_, CHILD_CAPACITY>::new(remaining, alive);
    let (margin, action) = search.negamax::<false>(board, root_moves, empties, -INF, INF)?;
    Some(Solution {
        action,
        margin,
        nodes: search.nodes,
    })
}

#[derive(Default)]
pub(crate) struct Endgame {
    table: Vec<Option<Entry>>,
    known: Option<(Board, Solution)>,
}

impl Endgame {
    pub(crate) fn new(known: Option<(Board, Solution)>) -> Self {
        Self {
            known,
            ..Self::default()
        }
    }

    pub(crate) fn has_proofs(&self) -> bool {
        self.known.is_some() || !self.table.is_empty()
    }

    pub(crate) fn probe(&self, board: Board, [alpha, beta]: [i8; 2]) -> Option<(i8, Action)> {
        if let Some((position, proof)) = self.known
            && position == board
        {
            return Some((proof.margin, proof.action));
        }
        let mask = self.table.len().checked_sub(1)?;
        let hit = self.table[table_slot(board, TABLE_BITS) & mask]?;
        if hit.board != board {
            return None;
        }
        let score = if hit.lower == hit.upper || hit.lower >= beta {
            hit.lower
        } else if hit.upper <= alpha {
            hit.upper
        } else {
            return None;
        };
        Some((score, Action::Play(hit.best())))
    }

    pub(crate) fn search(
        &mut self,
        board: Board,
        moves: u64,
        [alpha, beta]: [i8; 2],
        mut account: impl FnMut(u64, bool) -> bool,
    ) -> Option<(i8, Action)> {
        let empties = empty_squares(board);
        debug_assert!(empties.count_ones() <= HANDOFF_EMPTIES);
        if !account(0, false) {
            return None;
        }
        let alive = |nodes| account(nodes, false);
        let mut search = if self.table.is_empty() {
            Search::<_, { HANDOFF_EMPTIES as usize }>::new(HANDOFF_EMPTIES, alive)
        } else {
            Search {
                table: std::mem::take(&mut self.table),
                nodes: 0,
                alive,
            }
        };
        let result = search.negamax::<false>(board, Some(moves), empties, alpha, beta);
        let Search { nodes, table, .. } = search;
        self.table = table;
        if account(nodes, true) { result } else { None }
    }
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
        let raises_lower = (score > alpha) & (score >= self.lower);
        // An upper bound can suggest an ordering move until a witness is available.
        let update_move = raises_lower | (self.lower == -INF);
        self.best = if update_move {
            Self::encode(best)
        } else {
            self.best
        };
        self.lower = if raises_lower { score } else { self.lower };
        self.upper = if score < beta {
            self.upper.min(score)
        } else {
            self.upper
        };
        debug_assert!(self.lower <= self.upper);
    }
}

struct Search<F, const CHILD_CAPACITY: usize = { SELECTIVE_MAX_EMPTIES as usize }> {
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

impl<F: FnMut(u64) -> bool, const CHILD_CAPACITY: usize> Search<F, CHILD_CAPACITY> {
    const ANALYSIS: bool = CHILD_CAPACITY > SELECTIVE_MAX_EMPTIES as usize;
    const TABLE_BITS: u32 = if Self::ANALYSIS {
        ANALYSIS_TABLE_BITS
    } else {
        TABLE_BITS
    };

    fn new(remaining: u32, alive: F) -> Self {
        Self {
            table: if remaining >= MIN_TT_EMPTIES {
                vec![None; 1 << (remaining - 1).clamp(10, Self::TABLE_BITS)]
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
        let index = table_slot(board, Self::TABLE_BITS) & (self.table.len() - 1);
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
            1 => return Some(self.last(board, squares(empties).next().unwrap(), -INF)),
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
        let slot = (remaining >= MIN_TT_EMPTIES)
            .then(|| table_slot(board, Self::TABLE_BITS) & (self.table.len() - 1));
        let entry = slot.and_then(|slot| self.table[slot].filter(|hit| hit.board == board));
        let selective = SELECTIVE && remaining >= SELECTIVE_MIN_EMPTIES;
        // A stability bound has no best-move witness, so cut only against the caller's alpha.
        let requested_alpha = alpha;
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
        let extend_stability = Self::ANALYSIS && remaining <= 12;
        if !SELECTIVE
            && remaining >= MIN_STABILITY_EMPTIES
            && requested_alpha >= 8
            && let Some(upper) = stable_upper_bound(board, requested_alpha, extend_stability)
        {
            return Some((upper, Action::Play(first)));
        }
        if Self::ANALYSIS
            && !SELECTIVE
            && remaining >= MIN_STABILITY_EMPTIES
            && beta <= -8
            && let Some(upper) = stable_upper_bound(board.passed(), -beta, extend_stability)
        {
            // Every legal move preserves the current player's stable discs.
            return Some((-upper, Action::Play(first)));
        }

        let original_alpha = alpha;
        let mut best = first;
        let mut score = -INF;
        let mut visit = |search: &mut Self, square: Square, child: Board, replies| {
            let rest = empties ^ square.bit();
            let value = if remaining >= 6 && score != -INF && alpha + 1 < beta {
                // A later move only needs a full window if it improves alpha without cutting off.
                let probe = -search
                    .negamax::<SELECTIVE>(child, replies, rest, -alpha - 1, -alpha)?
                    .0;
                if probe > alpha && probe < beta {
                    -search
                        .negamax::<SELECTIVE>(child, replies, rest, -beta, -alpha)?
                        .0
                } else {
                    probe
                }
            } else {
                -search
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

        let mut moves = moves;
        if Self::ANALYSIS && remaining >= 6 {
            // A successful hash move can cut without evaluating its siblings.
            if let Some(square) = entry
                .map(Entry::best)
                .or_else(|| moves.is_power_of_two().then_some(first))
            {
                if visit(self, square, board.play(square), None)? {
                    moves = 0;
                } else {
                    moves ^= square.bit();
                }
            }
        }
        if remaining >= 6 && moves != 0 {
            let count = moves.count_ones() as usize;
            let odd = if !SELECTIVE && REGION_PARITY_EMPTIES.contains(&remaining) && count > 1 {
                odd_region_moves(empties, moves)
            } else {
                odd_quadrants(empties)
            };
            let mut children = [Child {
                board,
                moves,
                square: first,
                order: 0,
            }; CHILD_CAPACITY];
            let use_patterns = remaining >= MIN_PATTERN_ORDER_EMPTIES && count > 1;
            let shallow_order =
                Self::ANALYSIS && !SELECTIVE && remaining >= MIN_SHALLOW_ORDER_EMPTIES && count > 1;
            let check_children = Self::ANALYSIS
                && !SELECTIVE
                && remaining >= MIN_CHILD_CUTOFF_EMPTIES
                && beta == original_alpha + 1
                && count > 1;
            let mut child_cutoff = None;
            for (child, square) in children.iter_mut().zip(squares(moves)) {
                let board = board.play(square);
                if check_children
                    && let Some(hit) =
                        self.table[table_slot(board, Self::TABLE_BITS) & (self.table.len() - 1)]
                    && hit.board == board
                    && hit.upper <= -beta
                {
                    // The child's proven upper bound is a lower bound for this move.
                    child_cutoff = Some((-hit.upper, square));
                    break;
                }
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
                    let potential = if Self::ANALYSIS && use_patterns {
                        let (player, opponent) = board.bitboards();
                        let rest = empties ^ square_bit;
                        (rest & neighbors(opponent)).count_ones() as i16
                            - (rest & neighbors(player)).count_ones() as i16
                    } else {
                        0
                    };
                    let shallow = if shallow_order {
                        shallow_order_score(board, replies, &mut self.nodes)
                    } else {
                        0
                    };
                    8 * replies.count_ones() as i16 + 8 * (replies & CORNERS).count_ones() as i16
                        - 32 * i16::from(square_bit & CORNERS != 0)
                        - 4 * i16::from(square_bit & odd != 0)
                        + pattern
                        + 3 * potential
                        + 4 * shallow
                };
                *child = Child {
                    board,
                    moves: replies,
                    square,
                    order,
                };
            }
            if let Some((bound, square)) = child_cutoff {
                score = bound;
                best = square;
            } else {
                children[..count].sort_unstable_by_key(|child| child.order);
                let width = if remaining == SELECTIVE_MAX_EMPTIES {
                    4
                } else {
                    2
                };
                let visit_count = if selective { count.min(width) } else { count };
                for child in &children[..visit_count] {
                    if visit(self, child.square, child.board, Some(child.moves))? {
                        break;
                    }
                }
            }
        } else if moves != 0 {
            let priority = moves & (CORNERS | odd_quadrants(empties));
            for square in squares(priority).chain(squares(moves ^ priority)) {
                let child = board.play(square);
                if visit(self, square, child, None)? {
                    break;
                }
            }
        }

        // Only full-width subtrees provide bounds that the proof can reuse.
        if !selective && let Some(slot) = slot {
            let mut hit = entry.unwrap_or_else(|| Entry::new(board, best));
            hit.merge(score, best, original_alpha, beta);
            let cell = &mut self.table[slot];
            // Prefer the costlier proof when analyses collide with a shallower node.
            if !Self::ANALYSIS || cell.is_none_or(|old| old.board.count() + 2 >= board.count()) {
                *cell = Some(hit);
            }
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
    fn last(&mut self, board: Board, square: Square, score_only_alpha: i8) -> (i8, Action) {
        self.nodes += 1;
        let (player, opponent) = board.bitboards();
        let score = 2 * player.count_ones() as i8 - 63;
        let flips = last_flip::count(player, square);
        if flips != 0 {
            return (score + 1 + 2 * flips, Action::Play(square));
        }
        // Only last_pair requests this bound. A pass can only lower the score.
        if Self::ANALYSIS && score <= score_only_alpha {
            return (score, Action::GameOver);
        }
        let flips = last_flip::count(opponent, square);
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
            let score = -self.last(board.play_flipped(square, flips), last, -beta).0;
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

fn shallow_order_score(board: Board, moves: u64, nodes: &mut u64) -> i16 {
    *nodes += 1;
    if moves == 0 {
        let passed = board.passed();
        let replies = passed.moves();
        return if replies == 0 {
            i16::from(margin(board))
        } else {
            -shallow_order_score(passed, replies, nodes)
        };
    }
    squares(moves)
        .map(|square| {
            *nodes += 1;
            let child = board.play(square);
            let (ours, theirs) = child.moves_both();
            if ours | theirs == 0 {
                -i16::from(margin(child))
            } else {
                -model_score_in_discs(evaluate_with_moves(child, ours, theirs)).clamp(-64, 64)
                    as i16
            }
        })
        .max()
        .unwrap()
}

#[inline]
fn stable_upper_bound(board: Board, alpha: i8, extend: bool) -> Option<i8> {
    let (player, opponent) = board.bitboards();
    let required = (65 - alpha) / 2;
    let slack = if extend { 4 } else { 0 };
    if (opponent & EDGES).count_ones() as i8 + slack < required {
        return None;
    }
    let occupied = player | opponent;
    let stable_edges = stable_edge_count(opponent, occupied);
    if stable_edges >= required {
        return Some(64 - 2 * stable_edges);
    }
    if extend
        && stable_edges + slack >= required
        && (opponent & CORNERS).count_ones() >= 2
        && opponent.count_ones() >= required as u32
    {
        let stable = stable_mask(opponent, occupied).count_ones() as i16;
        let upper = 64 - 2 * stable;
        return (upper <= i16::from(alpha)).then_some(upper as i8);
    }
    None
}

fn stable_mask(discs: u64, occupied: u64) -> u64 {
    const RANK_EDGES: u64 = 0xff00_0000_0000_00ff;
    let rows = occupied & (occupied >> 4);
    let rows = rows & (rows >> 2);
    let rows = ((rows & (rows >> 1)) & A_FILE).wrapping_mul(0xff);
    let cols = occupied & (occupied >> 32);
    let cols = cols & (cols >> 16);
    let cols = ((cols & (cols >> 8)) & 0xff).wrapping_mul(A_FILE);
    let mut stable = discs & CORNERS;
    loop {
        let east = stable & !H_FILE;
        let west = stable & !A_FILE;
        // Each axis needs a full line, a board edge, or a stable neighbor of this color.
        let next = stable
            | (discs
                & (rows | A_FILE | H_FILE | (east << 1) | (west >> 1))
                & (cols | RANK_EDGES | (stable << 8) | (stable >> 8))
                & (EDGES | (west << 7) | (east >> 7))
                & (EDGES | (east << 9) | (west >> 9)));
        if next == stable {
            return stable;
        }
        stable = next;
    }
}

fn stable_edge_count(discs: u64, occupied: u64) -> i8 {
    fn file<const SHIFT: u32>(bits: u64) -> u8 {
        (((bits >> SHIFT) & A_FILE).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
    }

    fn count<const INNER: bool>(bits: u8, full: bool) -> u8 {
        if full {
            return (if INNER { bits & 0x7e } else { bits }).count_ones() as u8;
        }
        let count = STABLE_EDGE_COUNTS[usize::from(bits)];
        if INNER { count >> 4 } else { count & 15 }
    }

    // Full edges cannot be flipped. On other edges only runs anchored at a corner count.
    (count::<false>(discs as u8, occupied as u8 == u8::MAX)
        + count::<false>((discs >> 56) as u8, occupied >> 56 == u64::from(u8::MAX))
        + count::<true>(file::<0>(discs), occupied & A_FILE == A_FILE)
        + count::<true>(file::<7>(discs), occupied & H_FILE == H_FILE)) as i8
}

fn empty_squares(board: Board) -> u64 {
    let (player, opponent) = board.bitboards();
    !(player | opponent)
}

fn margin(board: Board) -> i8 {
    let (player, opponent) = board.bitboards();
    player.count_ones() as i8 - opponent.count_ones() as i8
}

fn table_slot(board: Board, bits: u32) -> usize {
    let (player, opponent) = board.bitboards();
    let hash = player.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ opponent.wrapping_mul(0xbf58_476d_1ce4_e5b9).rotate_left(23);
    (hash >> (64 - bits)) as usize
}

fn odd_quadrants(empties: u64) -> u64 {
    // Fold each 4×4 quadrant to its low bit, then spread the parity across the quadrant.
    let rows = empties ^ (empties >> 16);
    let rows = rows ^ (rows >> 8);
    let cols = rows ^ (rows >> 2);
    let cols = cols ^ (cols >> 1);
    (cols & 0x0000_0011_0000_0011).wrapping_mul(0x0f0f_0f0f)
}

#[inline]
fn orthogonal_neighbors(bits: u64) -> u64 {
    ((bits & !H_FILE) << 1) | ((bits & !A_FILE) >> 1) | (bits << 8) | (bits >> 8)
}

fn odd_region_moves(empties: u64, moves: u64) -> u64 {
    let linked = empties & orthogonal_neighbors(empties);
    let mut pending = moves & linked;
    let mut odd = moves & !linked;
    // Isolated squares are already odd. Grow only regions with a candidate move.
    while pending != 0 {
        let mut region = pending.isolate_lowest_one();
        loop {
            let grown = region | (orthogonal_neighbors(region) & linked);
            if grown == region {
                break;
            }
            region = grown;
        }
        if region.count_ones() & 1 != 0 {
            odd |= region & pending;
        }
        pending &= !region;
    }
    odd
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Color;

    #[test]
    fn odd_regions_follow_edges_across_quadrants_without_wrapping() {
        let bits = |squares: &[&str]| {
            squares.iter().fold(0, |mask, square| {
                mask | Square::parse(square).unwrap().bit()
            })
        };
        let empties = bits(&["d1", "e1", "e2", "f3", "g5", "h5", "h7", "a8"]);
        let candidates = bits(&["d1", "e2", "f3", "g5", "h7", "a8"]);
        assert_eq!(
            odd_region_moves(empties, candidates),
            bits(&["d1", "e2", "f3", "h7", "a8"])
        );
    }

    #[test]
    fn stability_counts_corner_runs_and_full_edges() {
        assert_eq!(stable_edge_count(CORNERS, CORNERS), 4);
        assert_eq!(stable_edge_count(EDGES, EDGES), 28);
        assert_eq!(stable_edge_count(0x55, 0x55), 1);
        assert_eq!(stable_edge_count(0x55, 0xff), 4);
        assert_eq!(stable_mask(0xffff, 0xffff), 0xffff);
        assert_eq!(stable_mask(u64::MAX, u64::MAX), u64::MAX);
    }

    #[test]
    fn stability_upper_bound_preserves_the_raw_terminal_margin() {
        let mut diagram = [b'X'; 64];
        diagram[1] = b'O';
        for square in [2, 18, 20, 26, 28, 34, 36, 42] {
            diagram[square] = b'-';
        }
        let board =
            Board::from_diagram(std::str::from_utf8(&diagram).unwrap(), Color::Black).unwrap();
        let best = Action::Play(Square::parse("c1").unwrap());
        let exact = solve(board).unwrap();
        assert_eq!((exact.margin, exact.action), (57, best));

        let node = board.passed();
        let mut search = Search::<_>::new(8, |_| true);
        let (score, action) = search
            .negamax::<false>(node, None, empty_squares(node), 12, 13)
            .unwrap();
        assert_eq!(score, 12);
        assert_eq!(search.nodes, 1);
        assert!(matches!(action, Action::Play(square) if square.bit() & node.moves() != 0));

        let mut analysis = Search::<_, { MAX_EMPTIES as usize }>::new(8, |_| true);
        let (score, action) = analysis
            .negamax::<false>(board, None, empty_squares(board), -13, -12)
            .unwrap();
        assert_eq!(score, -12);
        assert_eq!(analysis.nodes, 1);
        assert_eq!(action, best);
    }

    #[test]
    fn interior_stability_can_prove_a_bound_the_edges_cannot() {
        let diagram = concat!(
            "XXXXXXXX", "XXXXXXXX", "XXXXXXXX", "-OO--OO-", "-XO--OO-", "OOOOOOOO", "OOOOOOOO",
            "XXXXXXXX",
        );
        let board = Board::from_diagram(diagram, Color::White).unwrap();
        assert!(board.has_moves());
        assert_eq!(stable_upper_bound(board, 20, false), None);
        assert_eq!(stable_upper_bound(board, 20, true), Some(0));
        assert!(solve(board).unwrap().margin <= 0);
    }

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
    fn child_cutoff_requires_a_matching_proven_upper_bound() {
        let board = Board::from_diagram(
            "--OXXX--XOOOXX-XXOOXOOXXXXXOOXXXXXXXOXOXXOXXXOXX--XXOX--OOOO-X--",
            Color::Black,
        )
        .unwrap();
        let empties = empty_squares(board);
        let square = Square::parse("b1").unwrap();
        let child = board.play(square);
        let reply = squares(child.moves()).next().unwrap();
        let beta = -solve(child).unwrap().margin;
        assert!(empties.count_ones() >= MIN_CHILD_CUTOFF_EMPTIES);

        for (cached_board, lower, upper, cuts) in [
            (child, -INF, -beta, true),
            (child, -beta, INF, false),
            (child, -INF, -beta + 1, false),
            (child.passed(), -INF, -beta, false),
        ] {
            let mut search =
                Search::<_, { MAX_EMPTIES as usize }>::new(empties.count_ones(), |nodes| {
                    nodes == 0
                });
            let mask = search.table.len() - 1;
            search.table[table_slot(child, ANALYSIS_TABLE_BITS) & mask] = Some(Entry {
                board: cached_board,
                lower,
                upper,
                best: Entry::encode(reply),
            });
            let bound = search.negamax::<false>(board, None, empties, beta - 1, beta);
            assert_eq!(bound, cuts.then_some((beta, Action::Play(square))));
            assert_eq!(search.nodes, 1);
            if cuts {
                let parent = search.table[table_slot(board, ANALYSIS_TABLE_BITS) & mask].unwrap();
                assert_eq!(
                    (parent.board, parent.lower, parent.best()),
                    (board, beta, square)
                );
            }
        }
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
        for empties in [1, 24] {
            let diagram = format!("XO{}{}", "-".repeat(empties), "X".repeat(62 - empties));
            let margin = 65 - empties as i8;
            for (side, action, expected) in [
                (
                    Color::Black,
                    Action::Play(Square::parse("c1").unwrap()),
                    margin,
                ),
                (Color::White, Action::Pass, -margin),
            ] {
                let board = Board::from_diagram(&diagram, side).unwrap();
                let result = solve(board).unwrap();
                assert_eq!((result.action, result.margin), (action, expected));
            }
        }

        let diagram = format!("{}{}", "X".repeat(40), "-".repeat(24));
        let board = Board::from_diagram(&diagram, Color::Black).unwrap();
        let result = solve(board).unwrap();
        assert_eq!((result.action, result.margin), (Action::GameOver, 40));
        let too_early = format!("{}{}", "X".repeat(39), "-".repeat(25));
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
    fn last_square_bound_can_stop_before_counting_the_opponents_flips() {
        let diagram = format!("XO-{}", "X".repeat(61));
        let board = Board::from_diagram(&diagram, Color::White).unwrap();
        let square = Square::parse("c1").unwrap();
        let mut search = Search::<_, { MAX_EMPTIES as usize }>::new(1, |_| true);
        assert_eq!(search.last(board, square, -61).0, -61);
        assert_eq!(search.nodes, 1);
        assert_eq!(search.last(board, square, -62), (-64, Action::Pass));
        assert_eq!(search.nodes, 3);
    }

    #[test]
    fn shallow_order_counts_passes_and_scores_raw_terminal_discs() {
        let diagram = format!("XO{}{}", "-".repeat(24), "X".repeat(38));
        let board = Board::from_diagram(&diagram, Color::White).unwrap();
        let mut nodes = 0;
        assert_eq!(shallow_order_score(board, board.moves(), &mut nodes), -41);
        assert_eq!(nodes, 3);
    }

    #[test]
    fn exact_search_matches_exhaustive_search() {
        fn exhaustive(board: Board, fixed_player: u64, fixed_opponent: u64) -> i8 {
            let (player, opponent) = board.bitboards();
            assert_eq!(player & fixed_player, fixed_player);
            assert_eq!(opponent & fixed_opponent, fixed_opponent);
            let moves = board.moves();
            if moves == 0 {
                return if board.can_pass() {
                    -exhaustive(board.passed(), fixed_opponent, fixed_player)
                } else {
                    margin(board)
                };
            }
            squares(moves)
                .map(|square| -exhaustive(board.play(square), fixed_opponent, fixed_player))
                .max()
                .unwrap()
        }

        let mut seed = 15213u64;
        for i in 0..96 {
            let occupied = if i < 64 { 60 } else { 56 };
            let mut board = Board::start();
            while board.count() < occupied {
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
            if board.count() != occupied {
                continue;
            }
            for position in [board, board.passed()] {
                let result =
                    solve_with::<{ MAX_EMPTIES as usize }>(position, MAX_EMPTIES, |_| true)
                        .unwrap();
                let (player, opponent) = position.bitboards();
                let ours = stable_mask(player, player | opponent);
                let theirs = stable_mask(opponent, player | opponent);
                assert_eq!(result.margin, exhaustive(position, ours, theirs));
                match result.action {
                    Action::Play(square) => {
                        assert_ne!(position.moves() & square.bit(), 0);
                        assert_eq!(
                            result.margin,
                            -exhaustive(position.play(square), theirs, ours)
                        );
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
        let stop = AtomicBool::new(false);
        let above = Board::from_diagram(&diagram.replacen('X', "-", 1), Color::White).unwrap();
        let future = Instant::now() + Duration::from_secs(1);
        assert!(solve_until(above, future, &stop).is_none());
        assert!(solve(above).is_some());
        assert!(solve_until(board, Instant::now(), &stop).is_none());
        assert!(
            solve_with::<{ SELECTIVE_MAX_EMPTIES as usize }>(board, TIMED_MAX_EMPTIES, |nodes| {
                nodes < 1
            })
            .is_none()
        );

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
        let mut search = Search::<_>::new(empties.count_ones(), |_| true);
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
