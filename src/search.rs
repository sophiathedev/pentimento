use std::cmp::Reverse;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::board::{Action, Board, Color, Square, squares};
use crate::eval::{
    CORNERS, MODEL_UNITS_PER_DISC, difference, evaluate, evaluate_with_moves, model_score_in_discs,
    neighbors,
};
use crate::perft::Rule;
use crate::solver::{Endgame, HANDOFF_EMPTIES};
use crate::tt::{Bound, DEFAULT_HASH_MIB, Entry, Position, SearchTable, TranspositionTable};

#[path = "ybwc.rs"]
mod ybwc;
pub use ybwc::{DEFAULT_THREADS, MAX_THREADS, search_with_opening_cutoffs, search_with_threads};

const INF: i32 = 100_000;
const MAX_PLY: usize = 129;
const ASPIRATION_MIN_DEPTH: u8 = 5;
const ASPIRATION_MARGIN: i32 = 7;
const ASPIRATION_LATEST_MARGIN: i32 = 5;
const MOBILITY_ORDER_MIN_DEPTH: u8 = 4;
const DEFER_MOBILITY_SORT_MIN_MOVES: usize = 6;
const MOBILITY_CACHE_CAPACITY: usize = 16;
const CORNER_REPLY_PENALTY: u32 = 2;
const SHALLOW_ORDER_MIN_DEPTH: u8 = 7;
const SHALLOW_ORDER_MIN_MOVES: u32 = 7;
const SHALLOW_ORDER_CANDIDATES: usize = 3;
const LMR_MIN_DEPTH: u8 = 4;
const LMR_FIRST_MOVE: usize = 3;
const CONTINUATION_LIMIT: i32 = 1_024;
const CONTINUATION_MIN_SCORE: i16 = 24;
const ADAPTIVE_LMR_MIN_EMPTIES: u32 = 24;
const DEEP_LMR_OPENING_MARGIN: i32 = 3;
const DEEP_LMR_MARGIN: i32 = 4;
const ROOT_LMR_MIN_DEPTH: u8 = 10;
const ROOT_LMR_FIRST_MOVE: usize = 3;
const ROOT_LMR_MARGIN: i32 = 2;
const ROOT_CONTENDER_GAP: i32 = 3;
const PV_LMR_MIN_DEPTH: u8 = 6;
const PV_LMR_FIRST_MOVE: usize = 7;
const PV_LMR_MARGIN: i32 = 4;
const PROBCUT_MIN_DEPTH: u8 = 6;
const OTHELLO_PROBCUT_MIN_DEPTH: u8 = 3;
const PROBCUT_MIN_EMPTIES: u32 = 24;
const OTHELLO_PROBCUT_MARGIN_PERCENT: i32 = 40;
const MULTI_PROBCUT_MIN_DEPTH: u8 = 10;
const MULTI_PROBCUT_MAX_DEPTH: u8 = 13;
const ETC_MIN_DEPTH: u8 = 7;
const SINGULAR_MIN_DEPTH: u8 = 8;
const SINGULAR_MAX_PLY: usize = 2;
const SINGULAR_MARGIN: i32 = 4;
const DEEP_TT_MARGIN: i32 = 16;
const DEEP_TT_ODD_MARGIN: i32 = 32;
const TT_PREFETCH_MIN_DEPTH: u8 = 6;
pub const TERMINAL_UNIT: i32 = 1_000;

fn endgame_window(alpha: i32, beta: i32) -> [i8; 2] {
    // Exact scores are multiples of TERMINAL_UNIT, including draws at zero.
    [
        alpha.div_euclid(TERMINAL_UNIT).clamp(-65, 64) as i8,
        (-(-beta).div_euclid(TERMINAL_UNIT)).clamp(-64, 65) as i8,
    ]
}

/// Decode the whole-disc score for protocols and training labels.
pub fn score_in_discs(score: i32) -> i32 {
    if score.abs() >= TERMINAL_UNIT {
        score / TERMINAL_UNIT
    } else {
        score
    }
}

// Margins fitted in model units round up when used in whole-disc search.
fn margin_in_discs(units: i32) -> i32 {
    (units + MODEL_UNITS_PER_DISC - 1) / MODEL_UNITS_PER_DISC
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selectivity {
    Exact,
    /// Target fail-high agreement against full-depth search on sampled XOT windows.
    MultiProbCut95,
    Unspecified,
}

impl std::fmt::Display for Selectivity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Exact => "100%",
            Self::MultiProbCut95 => "95%",
            Self::Unspecified => "?%",
        })
    }
}

pub struct Limits {
    pub depth: u8,
    pub nodes: Option<u64>,
    /// Hard limit, checked during the search.
    pub time: Option<Duration>,
    /// Target time for iterative deepening, adjusted between completed iterations.
    pub soft_time: Option<Duration>,
    pub root_moves: Option<u64>,
}

pub struct Iteration {
    pub depth: u8,
    pub selectivity: Selectivity,
    /// False when a verified root move is reported from an interrupted iteration.
    pub complete: bool,
    pub seldepth: usize,
    /// Whole discs, with nonzero proven terminal margins encoded using `TERMINAL_UNIT`.
    pub score: i32,
    pub nodes: u64,
    pub time: Duration,
    pub action: Action,
    pub hashfull: usize,
    pub pv: Vec<Action>,
}

/// Return the best verified root action, or a legal fallback if stopped earlier.
/// A root mask without a legal move returns None.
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
    report: impl FnMut(Iteration),
) -> Option<Action> {
    search_with_table_inner::<false>(board, side, rule, limits, stop, table, report)
}

fn search_with_table_inner<const OPENING_CUTOFFS: bool>(
    board: Board,
    side: Color,
    rule: Rule,
    limits: Limits,
    stop: &AtomicBool,
    table: &mut TranspositionTable,
    report: impl FnMut(Iteration),
) -> Option<Action> {
    table.new_search();
    iterative_deepening(
        Position::new(board, side, rule),
        Search::<_, OPENING_CUTOFFS>::new(rule, limits, stop, table),
        Search::root,
        report,
    )
}

#[derive(Clone, Copy)]
struct Root {
    position: Position,
    moves: u64,
    depth: u8,
    previous: Square,
    window: [i32; 2],
}

struct RootStats {
    effort: [u64; 64],
    scores: [Option<i32>; 64],
}

impl RootStats {
    fn new() -> Self {
        Self {
            effort: [0; 64],
            scores: [None; 64],
        }
    }

    fn record(&mut self, square: Square, nodes: u64, value: Option<i32>, alpha: i32) {
        let index = square.index();
        self.effort[index] += nodes;
        // A result at the scout boundary may only have echoed alpha.
        self.scores[index] = value.filter(|&value| value != alpha);
    }

    fn close_moves(&self, moves: u64, best: i32) -> u64 {
        if best.abs() >= TERMINAL_UNIT {
            return 0;
        }
        squares(moves & !CORNERS)
            .filter(|square| {
                self.scores[square.index()]
                    .is_some_and(|value| (1..=ROOT_CONTENDER_GAP).contains(&(best - value)))
            })
            .fold(0, |mask, square| mask | square.bit())
    }
}

fn iterative_deepening<'a, const OPENING_CUTOFFS: bool>(
    root: Position,
    mut search: Search<'a, TranspositionTable, OPENING_CUTOFFS>,
    mut search_root: impl FnMut(
        &mut Search<'a, TranspositionTable, OPENING_CUTOFFS>,
        Root,
        &mut RootStats,
    ) -> Option<(i32, Action)>,
    mut report: impl FnMut(Iteration),
) -> Option<Action> {
    let board = root.board;
    let rule = search.rule;
    let moves = board.moves();
    let allowed = match search.limits.root_moves {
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
            selectivity: Selectivity::Exact,
            complete: true,
            seldepth: 0,
            score: terminal(board),
            nodes: 0,
            time: Duration::ZERO,
            action: best,
            hashfull: search.table.hashfull(),
            pv: Vec::new(),
        });
        return Some(best);
    }

    let occupied = board.count();
    let empties = (64 - occupied) as u8;
    let max_depth = search.limits.depth.min(empties);
    // Standard XOT starts at 12 discs after eight placements.
    let opening_clock = rule == Rule::Othello && (12..=24).contains(&occupied);
    let mut scores = [None; 4];
    let mut stable_iterations = 0;
    let mut previous_finish = Duration::ZERO;
    let mut previous_cost = Duration::ZERO;
    for depth in 1..=max_depth {
        let window = aspiration_window(depth, scores);
        let (score, action, complete) =
            match search.iteration(root, allowed, depth, best, window, &mut search_root) {
                Some((score, action)) => (score, action, true),
                None if rule == Rule::Othello
                    && search.limits.time.is_some()
                    && !search.stop.load(Ordering::Relaxed) =>
                {
                    let Some((score, action)) = search.partial_root else {
                        break;
                    };
                    (score, action, false)
                }
                None => break,
            };
        let stable = action == best
            && scores[1]
                .or(scores[0])
                .is_some_and(|previous| score >= previous - 3);
        stable_iterations = if stable { stable_iterations + 1 } else { 0 };
        best = action;
        scores.rotate_right(1);
        scores[0] = Some(score);
        let finished = search.start.elapsed();
        report(Iteration {
            depth,
            selectivity: if complete && depth == empties {
                Selectivity::Exact
            } else if rule == Rule::Othello
                && depth > OTHELLO_PROBCUT_MIN_DEPTH
                && u32::from(empties) > PROBCUT_MIN_EMPTIES
            {
                Selectivity::MultiProbCut95
            } else {
                Selectivity::Unspecified
            },
            complete,
            seldepth: search.seldepth,
            score,
            nodes: search.nodes,
            time: finished,
            action,
            hashfull: search.table.hashfull(),
            pv: search.pv[0].clone(),
        });
        if !complete || search.expired() {
            break;
        }
        if let Some(soft) = search.limits.soft_time {
            let lead = match action {
                Action::Play(square) if stable_iterations >= 4 => {
                    let effort = search.root_effort[square.index()];
                    let total: u64 = search.root_effort.iter().sum();
                    effort >= 64 && effort >= total - total / 3
                }
                _ => false,
            };
            let target = adjusted_soft_time(soft, stable_iterations, opening_clock, lead);
            let elapsed = search.start.elapsed();
            let cost = finished - previous_finish;
            if (depth >= 2 && elapsed >= target)
                || (depth >= 5
                    && stable_iterations >= 2
                    && elapsed >= target - target / 4
                    && search.limits.time.is_some_and(|hard| {
                        estimate_next_iteration(cost, previous_cost) > hard.saturating_sub(elapsed)
                    }))
            {
                break;
            }
            previous_finish = finished;
            previous_cost = cost;
        }
    }
    Some(best)
}

fn adjusted_soft_time(
    budget: Duration,
    stable_iterations: u8,
    opening: bool,
    lead: bool,
) -> Duration {
    match (stable_iterations, opening, lead) {
        (0, _, _) | (1, true, _) => budget.saturating_add(budget / 2),
        (1, false, _) => budget.saturating_add(budget / 4),
        (4.., _, true) | (5.., true, _) => budget - budget / 8,
        _ => budget,
    }
}

fn estimate_next_iteration(last: Duration, previous: Duration) -> Duration {
    // The next iteration shares leaf parity with the one before the last.
    previous.saturating_mul(3).max(last)
}

#[cold]
#[inline(never)]
fn deadline_reached(start: Instant, limit: Duration) -> bool {
    start.elapsed() >= limit
}

fn aspiration_window(depth: u8, scores: [Option<i32>; 4]) -> [i32; 2] {
    let [previous, same_parity, _, older_same_parity] = scores;
    if depth < ASPIRATION_MIN_DEPTH || previous.is_some_and(|score| score.abs() >= TERMINAL_UNIT) {
        return [-INF, INF];
    }
    let is_heuristic = |score: &i32| score.abs() < TERMINAL_UNIT;
    let same_parity = same_parity.filter(is_heuristic);
    let Some(center) = same_parity.or(previous) else {
        return [-INF, INF];
    };
    // The d-2 and d-4 evaluations put the same side to move at a typical leaf.
    let parity_change = same_parity
        .zip(older_same_parity.filter(is_heuristic))
        .map_or(0, |(recent, older)| (recent - older).abs());
    // Allow space around the latest score when it disagrees with the parity estimate.
    let latest_change =
        previous.map_or(0, |score| (score - center).abs() + ASPIRATION_LATEST_MARGIN);
    let margin = parity_change
        .max(latest_change)
        .clamp(ASPIRATION_MARGIN, 2 * ASPIRATION_MARGIN);
    [center - margin, center + margin]
}

struct Search<'a, T = TranspositionTable, const OPENING_CUTOFFS: bool = false> {
    rule: Rule,
    stop: &'a AtomicBool,
    split_stop: Option<&'a AtomicBool>,
    node_budget: Option<&'a AtomicU64>,
    start: Instant,
    limits: Limits,
    nodes: u64,
    seldepth: usize,
    root_effort: [u64; 64],
    root_contenders: [u64; 2],
    partial_root: Option<(i32, Action)>,
    continuation: ContinuationHistory,
    cutoff_history: [CutoffHistory; 2],
    endgame: Endgame,
    table: &'a mut T,
    pv: Vec<Vec<Action>>,
}

#[derive(Clone)]
struct ContinuationHistory {
    scores: [[i16; 64]; 64],
    replies: [u64; 64],
}

impl ContinuationHistory {
    const fn new() -> Self {
        Self {
            scores: [[0; 64]; 64],
            replies: [0; 64],
        }
    }

    fn record_cutoff(&mut self, previous: usize, reply: Square, depth: u8, tried: u64) {
        let bonus = i32::from(depth).pow(2).min(CONTINUATION_LIMIT / 4);
        self.update_reply(previous, reply, bonus);
        for earlier in squares(tried) {
            self.update_reply(previous, earlier, -bonus / 2);
        }
    }

    fn update_reply(&mut self, previous: usize, reply: Square, bonus: i32) {
        let score = i32::from(self.scores[previous][reply.index()]);
        let updated = (score + bonus - score * bonus.abs() / CONTINUATION_LIMIT) as i16;
        self.scores[previous][reply.index()] = updated;
        if updated >= CONTINUATION_MIN_SCORE {
            self.replies[previous] |= reply.bit();
        } else {
            self.replies[previous] &= !reply.bit();
        }
    }
}

#[derive(Clone, Copy)]
struct CutoffHistory {
    rates: [u8; 64],
    preferred: u64,
    replies: [CutoffReply; 64],
}

#[derive(Clone, Copy)]
struct CutoffReply {
    square: u8,
    confidence: u8,
}

impl CutoffReply {
    fn record(&mut self, square: Square, cutoff: bool) {
        let index = square.index() as u8;
        if self.square == index {
            self.confidence = if cutoff {
                (self.confidence + 1).min(3)
            } else {
                self.confidence.saturating_sub(1)
            };
        } else if cutoff {
            if self.confidence <= 1 {
                self.square = index;
                self.confidence = 1;
            } else {
                self.confidence -= 1;
            }
        }
    }
}

impl CutoffHistory {
    const fn new() -> Self {
        Self {
            rates: [112; 64],
            preferred: 0,
            replies: [CutoffReply {
                square: 0,
                confidence: 0,
            }; 64],
        }
    }

    #[inline]
    fn first(&self, ordinary: u64, previous: Option<usize>) -> u64 {
        if let Some(previous) = previous {
            let reply = self.replies[previous];
            let bit = 1 << reply.square;
            if reply.confidence >= 2 && bit & ordinary != 0 {
                return bit;
            }
        }
        (ordinary & self.preferred).isolate_lowest_one()
    }

    #[inline]
    fn record(&mut self, square: Square, cutoff: bool) {
        let rate = &mut self.rates[square.index()];
        // Exponential average with 1/16 weight on the latest trial.
        *rate = ((15 * u16::from(*rate) + 256 * u16::from(cutoff) + 8) >> 4) as u8;
        let bit = square.bit();
        self.preferred = (self.preferred & !bit) | (u64::from(*rate >= 128).wrapping_neg() & bit);
    }
}

impl<'a, T: SearchTable, const OPENING_CUTOFFS: bool> Search<'a, T, OPENING_CUTOFFS> {
    fn new(rule: Rule, limits: Limits, stop: &'a AtomicBool, table: &'a mut T) -> Self {
        Self {
            rule,
            stop,
            split_stop: None,
            node_budget: None,
            start: Instant::now(),
            limits,
            nodes: 0,
            seldepth: 0,
            root_effort: [0; 64],
            root_contenders: [0; 2],
            partial_root: None,
            continuation: ContinuationHistory::new(),
            cutoff_history: [CutoffHistory::new(); 2],
            endgame: Endgame::new(table.known_endgame()),
            table,
            pv: vec![Vec::new(); MAX_PLY],
        }
    }

    fn expired(&self) -> bool {
        self.limits
            .time
            .is_some_and(|limit| deadline_reached(self.start, limit))
    }

    #[inline]
    fn visit(&mut self) -> Option<()> {
        if self.stop.load(Ordering::Relaxed)
            || (T::SHARED
                && self
                    .split_stop
                    .is_some_and(|stop| stop.load(Ordering::Relaxed)))
            || self.limits.nodes.is_some_and(|limit| self.nodes >= limit)
            || (self.nodes.is_multiple_of(256) && self.expired())
            || (T::SHARED
                && self.node_budget.is_some_and(|nodes| {
                    nodes
                        .try_update(Ordering::Relaxed, Ordering::Relaxed, |remaining| {
                            remaining.checked_sub(1)
                        })
                        .is_err()
                }))
        {
            return None;
        }
        self.nodes += 1;
        Some(())
    }

    fn endgame_budget(&self) -> u64 {
        let local = self
            .limits
            .nodes
            .map_or(u64::MAX, |limit| limit - self.nodes);
        local.min(
            self.node_budget
                .map_or(u64::MAX, |budget| budget.load(Ordering::Relaxed)),
        )
    }

    fn account_endgame(&mut self, delta: u64) -> bool {
        let mut spend = self.endgame_budget().min(delta);
        if let Some(budget) = self.node_budget
            && spend != 0
        {
            let before = budget
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                    Some(left.saturating_sub(spend))
                })
                .unwrap();
            spend = spend.min(before);
        }
        self.nodes += spend;
        spend == delta
            && !self.stop.load(Ordering::Relaxed)
            && !self
                .split_stop
                .is_some_and(|stop| stop.load(Ordering::Relaxed))
            && !self.expired()
    }

    fn solve_endgame(&mut self, board: Board, moves: u64, window: [i8; 2]) -> Option<(i8, Action)> {
        let mut endgame = std::mem::take(&mut self.endgame);
        let (mut checked, mut next_check) = (0, 0);
        let result = endgame.search(board, moves, window, |nodes, finished| {
            if !finished && nodes < next_check {
                return true;
            }
            let alive = self.account_endgame(nodes - checked);
            checked = nodes;
            let budget = self.endgame_budget();
            next_check = nodes + budget.min(128);
            alive && (finished || budget > 0)
        });
        self.endgame = endgame;
        result
    }

    fn proven_score(&mut self, result: (i8, Action), ply: usize, [alpha, beta]: [i32; 2]) -> i32 {
        let (margin, action) = result;
        let score = i32::from(margin) * TERMINAL_UNIT;
        if alpha < score && score < beta && action != Action::GameOver {
            self.pv[ply].push(action);
        }
        score
    }

    fn iteration(
        &mut self,
        position: Position,
        moves: u64,
        depth: u8,
        mut preferred: Action,
        mut window: [i32; 2],
        mut search_root: impl FnMut(&mut Self, Root, &mut RootStats) -> Option<(i32, Action)>,
    ) -> Option<(i32, Action)> {
        self.seldepth = 0;
        let incumbent = preferred;
        let mut stats = RootStats::new();
        let mut margin = (window[1] - window[0]) / 2;

        loop {
            self.partial_root = None;
            stats.scores.fill(None);
            let [alpha, beta] = window;
            let result = match preferred {
                Action::Play(previous) => search_root(
                    self,
                    Root {
                        position,
                        moves,
                        depth,
                        previous,
                        window,
                    },
                    &mut stats,
                ),
                Action::Pass => self
                    .negamax(position, depth, 0, alpha, beta)
                    .map(|score| (score, Action::Pass)),
                Action::GameOver => unreachable!(),
            };
            if preferred != incumbent {
                self.partial_root = None;
            }
            let (score, action) = result?;
            // An aspiration retry cannot carry over a move from a failed window.
            if score <= alpha {
                window[0] = (score - margin).max(-INF);
            } else if score >= beta {
                window[1] = (score + margin).min(INF);
                preferred = action;
            } else {
                self.root_effort = stats.effort;
                self.root_contenders[usize::from(depth & 1)] = stats.close_moves(moves, score);
                return Some((score, action));
            }
            self.partial_root = None;
            if self.expired() {
                return None;
            }
            margin = (margin * 2).min(2 * INF);
        }
    }

    fn root_contenders(&self, root: Root) -> u64 {
        if self.rule == Rule::Othello
            && root.depth >= ROOT_LMR_MIN_DEPTH
            && u32::from(root.depth) < 64 - root.position.board.count()
        {
            self.root_contenders[usize::from(root.depth & 1)]
        } else {
            0
        }
    }

    fn root(&mut self, root: Root, stats: &mut RootStats) -> Option<(i32, Action)> {
        self.visit()?;
        self.pv[0].clear();
        let Root {
            position,
            moves,
            depth,
            previous,
            window,
        } = root;
        let [mut alpha, beta] = window;
        let mut score = -INF;
        let mut best = previous;
        let mut skipped = false;
        for (index, mv) in root_order(
            position.board,
            moves,
            previous,
            depth,
            &self.root_effort,
            self.root_contenders(root),
        )
        .enumerate()
        {
            let square = mv.square;
            let before = self.nodes;
            let value = self.root_move(root, mv, index, alpha)?;
            stats.record(square, self.nodes - before, value, alpha);
            let Some(value) = value else {
                skipped = true;
                continue;
            };
            if value > score {
                score = value;
                best = square;
            }
            if value >= beta {
                break;
            }
            if value > alpha {
                alpha = value;
                let action = Action::Play(square);
                self.set_pv(0, action);
                if index != 0 {
                    // This full-window result beat the incumbent, which was searched first.
                    self.partial_root = Some((value, action));
                }
            }
        }
        if skipped {
            // Preserve the original upper bound when reduced moves were screened on a fail-low.
            score = score.max(window[0]);
        }
        Some((score, Action::Play(best)))
    }

    fn root_move(
        &mut self,
        root: Root,
        mv: OrderedMove,
        index: usize,
        alpha: i32,
    ) -> Option<Option<i32>> {
        let Root {
            position,
            depth,
            previous,
            window: [original_alpha, beta],
            ..
        } = root;
        let square = mv.square;
        let child = mv.play(position, depth > 2);
        if !T::SHARED && depth >= TT_PREFETCH_MIN_DEPTH {
            self.table.prefetch(child);
        }
        if depth >= ROOT_LMR_MIN_DEPTH
            && u32::from(depth) < 64 - position.board.count()
            && original_alpha.abs().max(beta.abs()) < TERMINAL_UNIT
            && index >= ROOT_LMR_FIRST_MOVE
            && square.bit() & CORNERS == 0
            && alpha.abs() < TERMINAL_UNIT
            && (64..=self.root_effort[previous.index()] / 4)
                .contains(&self.root_effort[square.index()])
        {
            let threshold = alpha - ROOT_LMR_MARGIN;
            let reduced = -self.negamax(child, depth - 3, 1, -threshold - 1, -threshold)?;
            if reduced <= threshold {
                return Some(None);
            }
        }
        self.search_child(child, depth - 1, 1, alpha, beta, index == 0)
            .map(Some)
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

    #[inline]
    fn negamax(
        &mut self,
        position: Position,
        depth: u8,
        ply: usize,
        alpha: i32,
        beta: i32,
    ) -> Option<i32> {
        if depth == 0 {
            self.horizon(position.board, position.quiescence, ply, alpha, beta)
        } else {
            self.negamax_inner(position, depth, ply, alpha, beta)
        }
    }

    fn horizon(
        &mut self,
        board: Board,
        quiescence: bool,
        ply: usize,
        alpha: i32,
        beta: i32,
    ) -> Option<i32> {
        self.visit()?;
        self.seldepth = self.seldepth.max(ply);
        let pv_node = alpha + 1 < beta;
        if pv_node {
            self.pv[ply].clear();
        }
        if quiescence
            && self.endgame.has_proofs()
            && let Some(proof) = self.endgame.probe(board, endgame_window(alpha, beta))
        {
            return Some(self.proven_score(proof, ply, [alpha, beta]));
        }
        let (moves, opponent_moves) = board.moves_both();
        if moves == 0 {
            if self.rule == Rule::Othello && opponent_moves != 0 {
                let score = -self.horizon(board.passed(), quiescence, ply + 1, -beta, -alpha)?;
                if pv_node {
                    self.set_pv(ply, Action::Pass);
                }
                return Some(score);
            }
            return Some(terminal(board));
        }
        if !quiescence || moves & CORNERS == 0 {
            return Some(model_score_in_discs(evaluate_with_moves(
                board,
                moves,
                opponent_moves,
            )));
        }
        self.search_horizon_moves(board, moves, false, ply, alpha, beta)
    }

    fn search_horizon_moves(
        &mut self,
        board: Board,
        moves: u64,
        quiescence: bool,
        ply: usize,
        mut alpha: i32,
        beta: i32,
    ) -> Option<i32> {
        let pv_node = alpha + 1 < beta;
        let corners = moves & CORNERS;
        let mut score = -INF;
        for square in squares(corners).chain(squares(moves ^ corners)) {
            let child = board.play(square);
            let value = -self.horizon(child, quiescence, ply + 1, -beta, -alpha)?;
            score = score.max(value);
            if value > alpha {
                if pv_node && value < beta {
                    self.set_pv(ply, Action::Play(square));
                }
                alpha = value;
                if alpha >= beta {
                    break;
                }
            }
        }
        Some(score)
    }

    fn depth_one_null_window(
        &mut self,
        position: Position,
        moves: u64,
        ply: usize,
        beta: i32,
    ) -> Option<i32> {
        let side = usize::from(position.side == Color::White);
        let corners = moves & CORNERS;
        let ordinary = moves ^ corners;
        let previous = position.previous_square.map(usize::from);
        let first = self.cutoff_history[side].first(ordinary, previous);
        let mut score = -INF;
        for square in squares(corners)
            .chain(squares(first))
            .chain(squares(ordinary ^ first))
        {
            let child = position.board.play(square);
            let value = -self.horizon(child, position.quiescence, ply + 1, -beta, 1 - beta)?;
            let cutoff = value >= beta;
            let history = &mut self.cutoff_history[side];
            history.record(square, cutoff);
            if let Some(previous) = previous
                && square.bit() & ordinary != 0
            {
                history.replies[previous].record(square, cutoff);
            }
            if cutoff {
                return Some(value);
            }
            score = score.max(value);
        }
        Some(score)
    }

    fn negamax_inner(
        &mut self,
        position: Position,
        depth: u8,
        ply: usize,
        mut alpha: i32,
        beta: i32,
    ) -> Option<i32> {
        self.visit()?;
        self.seldepth = self.seldepth.max(ply);
        let pv_node = alpha + 1 < beta;
        if pv_node {
            self.pv[ply].clear();
        }
        let board = position.board;
        if position.quiescence
            && self.endgame.has_proofs()
            && let Some(proof) = self.endgame.probe(board, endgame_window(alpha, beta))
        {
            return Some(self.proven_score(proof, ply, [alpha, beta]));
        }
        // Positions below the TT depth cannot reach a keyed node again.
        let entry = if depth >= 2 {
            self.table.get(position)
        } else {
            None
        };
        if let Some(hit) = entry
            && !pv_node
        {
            if hit.depth == depth
                && match hit.bound() {
                    Bound::Exact => true,
                    Bound::Lower => hit.score >= beta,
                    Bound::Upper => hit.score <= alpha,
                }
            {
                return Some(hit.score);
            }
            if position.quiescence
                && let Some(bound) = deeper_tt_cutoff(hit, depth, alpha, beta)
                && u32::from(hit.depth) < 64 - position.board.count()
            {
                return Some(bound);
            }
        }

        let moves = position.moves();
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
        if depth == 1 {
            if !pv_node && moves.count_ones() > 1 {
                return self.depth_one_null_window(position, moves, ply, beta);
            }
            return self.search_horizon_moves(board, moves, position.quiescence, ply, alpha, beta);
        }
        let empties = 64 - board.count();
        if position.quiescence && empties <= HANDOFF_EMPTIES && u32::from(depth) >= empties {
            let proof = self.solve_endgame(board, moves, endgame_window(alpha, beta))?;
            return Some(self.proven_score(proof, ply, [alpha, beta]));
        }
        if !pv_node
            && position.quiescence
            && depth >= ETC_MIN_DEPTH
            && moves.count_ones() > 1
            && let Some(square) = self.etc_move(position, moves, depth - 1, beta)
        {
            self.table
                .store(position, depth, beta, square, Bound::Lower);
            return Some(beta);
        }

        let mut preferred = entry.map(|hit| hit.best());
        let probcut_min_depth = if self.rule == Rule::Othello && position.quiescence {
            OTHELLO_PROBCUT_MIN_DEPTH
        } else {
            PROBCUT_MIN_DEPTH
        };
        if !pv_node && depth >= probcut_min_depth && beta.abs() < TERMINAL_UNIT {
            let empties = 64 - board.count();
            if empties >= PROBCUT_MIN_EMPTIES && u32::from(depth) < empties {
                let margin = probcut_margin(self.rule, empties, depth) + i32::from(depth == 3);
                let probe_beta = beta + margin;
                if probe_beta < TERMINAL_UNIT
                    && model_score_in_discs(evaluate(board, moves)) >= beta + (margin + 1) / 2
                {
                    // Match leaf parity. Depth 2–3 is below both LMR and ProbCut.
                    let probe_depth = if depth == 3 { 1 } else { 2 + depth % 2 };
                    // Keep the static leaf scores used to set the ProbCut margins.
                    let probe_position = position.without_quiescence();
                    let probe =
                        self.negamax(probe_position, probe_depth, ply, probe_beta - 1, probe_beta)?;
                    if probe >= probe_beta {
                        return Some(beta);
                    }
                    let verify_depth = probe_depth + 2;
                    // Prefer recent full-depth TT evidence over the shallow estimate.
                    if self.rule == Rule::Othello
                        && let Some(margin) = multi_probcut_margin(empties, depth, probe - beta)
                        && entry.is_none_or(|hit| hit.depth <= depth - 2)
                    {
                        let verify_beta = beta + margin;
                        if self.negamax(
                            probe_position,
                            verify_depth,
                            ply,
                            verify_beta - 1,
                            verify_beta,
                        )? >= verify_beta
                        {
                            return Some(beta);
                        }
                    } else if depth >= MULTI_PROBCUT_MIN_DEPTH
                        && entry.is_none_or(|hit| hit.depth <= verify_depth)
                    {
                        let verify_beta =
                            beta + probcut_verification_margin(self.rule, empties, depth);
                        // A much weaker first probe rarely pays for a second search.
                        if probe >= verify_beta {
                            let verify = self.negamax(
                                probe_position,
                                verify_depth,
                                ply,
                                verify_beta - 1,
                                verify_beta,
                            )?;
                            if verify >= verify_beta
                                && let Some(hit) = self.table.get(probe_position)
                                && hit.depth == verify_depth
                                && matches!(hit.bound(), Bound::Exact | Bound::Lower)
                                && hit.score >= verify_beta
                            {
                                // Try this move first so it reaches full depth before any cutoff.
                                preferred = Some(hit.best());
                            }
                        }
                    }
                }
            }
        }

        if !pv_node
            && self.rule == Rule::Othello
            && position.quiescence
            && depth <= 3
            && preferred.is_none()
            && moves & CORNERS == 0
            && moves.count_ones() > 1
        {
            let side = usize::from(position.side == Color::White);
            let previous = position.previous_square.map(usize::from);
            preferred = squares(self.cutoff_history[side].first(moves, previous)).next();
        }

        // A TT move or a legal corner already gives the search a cheap first candidate.
        if preferred.is_none()
            && depth >= SHALLOW_ORDER_MIN_DEPTH
            && moves & CORNERS == 0
            && moves.count_ones() >= SHALLOW_ORDER_MIN_MOVES
        {
            preferred = Some(self.shallow_preferred(position, moves, ply)?);
        }

        let original_alpha = alpha;
        let mut score = -INF;
        let mut skipped_reduced_move = false;
        let mut best = squares(moves).next().unwrap();
        let singular = if pv_node
            && position.quiescence
            && (1..=SINGULAR_MAX_PLY).contains(&ply)
            && depth >= SINGULAR_MIN_DEPTH
            && u32::from(depth) + 1 < empties
            && let Some(hit) = entry
            && hit.depth.saturating_add(2) >= depth
            && u32::from(hit.depth) < empties
            && matches!(hit.bound(), Bound::Exact | Bound::Lower)
            && hit.score.abs() < TERMINAL_UNIT
            && hit.best().bit() & moves != 0
            && moves.count_ones() > 1
        {
            let verify = (depth / 2).min(6);
            let verify = verify - ((verify ^ hit.depth) & 1);
            let threshold = hit.score - SINGULAR_MARGIN - margin_in_discs(i32::from(depth));
            let alternatives = moves ^ hit.best().bit();
            self.alternatives_below(position, alternatives, verify, ply, threshold)?
                .then_some(hit.best())
        } else {
            None
        };
        // Static Othello probes use unreduced scores for Multi-ProbCut.
        let first_reduced = first_reduced_move(depth, pv_node, ply).filter(|_| {
            u32::from(depth) < empties && (position.quiescence || self.rule != Rule::Othello)
        });
        let full_depth = first_reduced.unwrap_or(0);
        let adaptive_lmr = !pv_node && empties >= ADAPTIVE_LMR_MIN_EMPTIES;
        let previous =
            if !pv_node && position.quiescence && alpha.abs() < TERMINAL_UNIT && full_depth != 0 {
                position.previous_square.map(usize::from)
            } else {
                None
            };
        let replies = previous.map_or(0, |previous| self.continuation.replies[previous]);
        let mut tried = 0;
        for (index, mv) in ordered(
            board,
            moves,
            preferred,
            depth,
            (replies, full_depth),
            !pv_node,
        )
        .enumerate()
        {
            let square = mv.square;
            let child = mv.play(position, depth > 2);
            if !T::SHARED && depth >= TT_PREFETCH_MIN_DEPTH {
                self.table.prefetch(child);
            }
            if first_reduced.is_some_and(|first| index >= first)
                && square.bit() & CORNERS == 0
                && alpha.abs() < TERMINAL_UNIT
            {
                let reduction = late_move_reduction(depth, index, adaptive_lmr);
                let probe_alpha = alpha
                    - match reduction {
                        4 if empties >= 40 => DEEP_LMR_OPENING_MARGIN,
                        4 => DEEP_LMR_MARGIN,
                        _ if pv_node => PV_LMR_MARGIN,
                        _ => 0,
                    };
                let probe = -self.negamax(
                    child,
                    depth - 1 - reduction,
                    ply + 1,
                    -probe_alpha - 1,
                    -probe_alpha,
                )?;
                // A borderline four-ply reduction needs a deeper probe with the same leaf parity.
                if probe <= probe_alpha
                    || (reduction == 4
                        && -self.negamax(child, depth - 3, ply + 1, -alpha - 1, -alpha)? <= alpha)
                {
                    skipped_reduced_move = true;
                    continue;
                }
            }
            let child_depth = depth - 1 + u8::from(singular == Some(square));
            let value =
                self.search_child(child, child_depth, ply + 1, alpha, beta, score == -INF)?;
            best = if value > score { square } else { best };
            score = score.max(value);
            if pv_node && alpha < value && value < beta {
                self.set_pv(ply, Action::Play(square));
            }
            alpha = alpha.max(value);
            if alpha >= beta {
                if let Some(previous) = previous
                    && square.bit() & CORNERS == 0
                {
                    self.continuation
                        .record_cutoff(previous, square, depth, tried);
                }
                break;
            }
            if index < full_depth {
                tried |= square.bit() & !CORNERS;
            }
        }
        // Skipped moves were screened against alpha. Preserve that upper bound on a fail-low.
        let score = if skipped_reduced_move {
            score.max(original_alpha)
        } else {
            score
        };
        let bound = if score <= original_alpha {
            Bound::Upper
        } else if score >= beta {
            Bound::Lower
        } else {
            Bound::Exact
        };
        self.table.store(position, depth, score, best, bound);
        Some(score)
    }

    fn alternatives_below(
        &mut self,
        position: Position,
        alternatives: u64,
        depth: u8,
        ply: usize,
        threshold: i32,
    ) -> Option<bool> {
        // Search the children directly so the excluded node never probes or stores its TT bound.
        let child_depth = depth - 1;
        for mv in ordered(position.board, alternatives, None, depth, (0, 0), false) {
            let child = mv.play(position, child_depth >= 2);
            let score = -self.negamax(child, child_depth, ply + 1, -threshold, 1 - threshold)?;
            if score >= threshold {
                return Some(false);
            }
        }
        Some(true)
    }

    fn etc_move(
        &self,
        position: Position,
        moves: u64,
        child_depth: u8,
        beta: i32,
    ) -> Option<Square> {
        squares(moves).find(|&square| {
            let child = position.play(square, true);
            // The child's upper bound becomes a lower bound for this move after negation.
            self.table.get(child).is_some_and(|hit| {
                hit.depth == child_depth
                    && matches!(hit.bound(), Bound::Exact | Bound::Upper)
                    && hit.score <= -beta
            })
        })
    }

    fn shallow_preferred(&mut self, position: Position, moves: u64, ply: usize) -> Option<Square> {
        let candidates =
            rank_by_mobility(position.board, moves, None, false).take(SHALLOW_ORDER_CANDIDATES);
        let mut best = None;
        let mut score = -INF;
        for mv in candidates {
            let child = mv.play(position, false).without_quiescence();
            // A candidate only needs to prove it beats the current ordering score.
            let value = -self.negamax(child, 1, ply + 1, -INF, -score)?;
            if value > score {
                score = value;
                best = Some(mv.square);
            }
        }
        best
    }

    fn set_pv(&mut self, ply: usize, action: Action) {
        let (before, after) = self.pv.split_at_mut(ply + 1);
        let line = &mut before[ply];
        line.clear();
        line.push(action);
        line.extend_from_slice(&after[0]);
    }
}

fn deeper_tt_cutoff(hit: Entry, depth: u8, alpha: i32, beta: i32) -> Option<i32> {
    if hit.depth <= depth
        || hit.score.abs() >= TERMINAL_UNIT
        || alpha.abs().max(beta.abs()) >= TERMINAL_UNIT
    {
        return None;
    }
    // A change in leaf parity needs more slack than an even depth gap.
    let gap = hit.depth - depth;
    let margin = margin_in_discs(if gap.is_multiple_of(2) {
        DEEP_TT_MARGIN + 4 * i32::from(gap - 2)
    } else {
        DEEP_TT_ODD_MARGIN + 4 * i32::from(gap - 1)
    });
    if matches!(hit.bound(), Bound::Exact | Bound::Lower) && hit.score >= beta + margin {
        Some(beta)
    } else if matches!(hit.bound(), Bound::Exact | Bound::Upper) && hit.score <= alpha - margin {
        Some(alpha)
    } else {
        None
    }
}

fn calibrated_probcut_margin(rule: Rule, margin: i32) -> i32 {
    if rule == Rule::Othello {
        (margin * OTHELLO_PROBCUT_MARGIN_PERCENT + 99) / 100
    } else {
        margin
    }
}

fn probcut_margin(rule: Rule, empties: u32, depth: u8) -> i32 {
    let (shallow_margin, deep_margin) = match empties {
        44.. => (56, 64),
        32..=43 => (88, 104),
        _ => (112, 152),
    };
    let phase_margin = if depth == PROBCUT_MIN_DEPTH {
        shallow_margin
    } else {
        deep_margin
    };
    calibrated_probcut_margin(
        rule,
        margin_in_discs(phase_margin) + i32::from(depth.saturating_sub(10)),
    )
}

fn probcut_verification_margin(rule: Rule, empties: u32, depth: u8) -> i32 {
    let phase_margin = match empties {
        44.. => 44,
        32..=43 => 88,
        _ => 112,
    };
    // This probe only chooses an ordering move, so keep it below the cutoff threshold.
    calibrated_probcut_margin(
        rule,
        phase_margin / MODEL_UNITS_PER_DISC
            + i32::from(depth.saturating_sub(MULTI_PROBCUT_MIN_DEPTH)),
    )
}

fn multi_probcut_margin(empties: u32, depth: u8, scout_gap: i32) -> Option<i32> {
    // At these shallower nodes, limit the extra work to the four-ply check.
    if depth != 8 && !(MULTI_PROBCUT_MIN_DEPTH..=MULTI_PROBCUT_MAX_DEPTH).contains(&depth) {
        return None;
    }
    // Same-parity 4–5 ply cutoffs fitted against full-width XOT search windows.
    let (scout_floor, margin) = match empties {
        44.. => (28, 48),
        32..=43 => (64, 64),
        _ => (96, 96),
    };
    let scout_floor = calibrated_probcut_margin(Rule::Othello, margin_in_discs(scout_floor));
    (scout_gap >= scout_floor).then_some(calibrated_probcut_margin(
        Rule::Othello,
        margin_in_discs(margin + 4 * i32::from(depth.saturating_sub(11))),
    ))
}

fn first_reduced_move(depth: u8, pv_node: bool, ply: usize) -> Option<usize> {
    if pv_node {
        return (ply != 0 && depth >= PV_LMR_MIN_DEPTH).then_some(PV_LMR_FIRST_MOVE);
    }
    match depth {
        0..LMR_MIN_DEPTH => None,
        LMR_MIN_DEPTH => Some(6),
        _ => Some(LMR_FIRST_MOVE),
    }
}

fn late_move_reduction(depth: u8, index: usize, adaptive: bool) -> u8 {
    // The first eligible moves at shallow depth get a more reliable probe.
    match (adaptive, depth, index) {
        (true, 4, 6..=7) | (true, 5, 3..=4) => 1,
        (true, 8.., 6..) => 4,
        _ => 2,
    }
}

#[derive(Clone, Copy)]
struct OrderedMove {
    flipped: u64,
    replies: u64,
    square: Square,
}

impl OrderedMove {
    fn unranked(square: Square) -> Self {
        Self {
            flipped: 0,
            replies: 0,
            square,
        }
    }

    #[inline]
    fn play(self, parent: Position, keyed: bool) -> Position {
        // A legal placement always flips at least one disc.
        if self.flipped == 0 {
            parent.play(self.square, keyed)
        } else {
            parent.play_flipped(self.square, self.flipped, self.replies, keyed)
        }
    }
}

fn ordered(
    board: Board,
    moves: u64,
    preferred: Option<Square>,
    depth: u8,
    continuation: (u64, usize),
    defer_sort: bool,
) -> impl Iterator<Item = OrderedMove> {
    let (replies, full_depth) = continuation;
    let mut first = preferred.map_or(0, Square::bit) & moves;
    let corners = moves & CORNERS & !first;
    if replies != 0 && (first | corners) == 0 && moves.count_ones() as usize <= full_depth {
        let reply = replies & moves;
        if reply.is_power_of_two() {
            // With every move unreduced, this reply can cut off before mobility scoring.
            first = reply;
        }
    }
    let rest = moves & !(first | corners);
    let rank = depth >= MOBILITY_ORDER_MIN_DEPTH && rest.count_ones() > 1;
    let promotion = if replies & rest != 0 {
        let slots = full_depth.saturating_sub((first | corners).count_ones() as usize);
        (slots > 1).then_some((replies, slots))
    } else {
        None
    };
    let mut prefix = squares(first).chain(squares(corners));
    let mut tail = squares(rest);
    let mut ranked = None;
    std::iter::from_fn(move || {
        // Defer mobility scoring in case the preferred move or a corner cuts off.
        if let Some(square) = prefix.next() {
            Some(OrderedMove::unranked(square))
        } else if rank {
            ranked
                .get_or_insert_with(|| rank_by_mobility(board, rest, promotion, defer_sort))
                .next()
        } else {
            tail.next().map(OrderedMove::unranked)
        }
    })
}

fn root_order(
    board: Board,
    moves: u64,
    previous: Square,
    depth: u8,
    effort: &[u64; 64],
    contenders: u64,
) -> impl Iterator<Item = OrderedMove> + use<> {
    let first = moves & previous.bit();
    let corners = moves & CORNERS & !first;
    let mut remaining = moves & !(first | corners);
    let mut ranked = [(Reverse(0), 0); 64];
    let mut count = 0;
    if depth >= MOBILITY_ORDER_MIN_DEPTH {
        for square in squares(remaining) {
            let nodes = effort[square.index()];
            if nodes != 0 {
                ranked[count] = (Reverse(nodes), square.index());
                count += 1;
                remaining &= !square.bit();
            }
        }
        ranked[..count].sort_unstable();
    }
    let slots = ROOT_LMR_FIRST_MOVE.saturating_sub((first | corners).count_ones() as usize);
    if contenders != 0 && slots > 0 && slots < count {
        let is_contender = |&(_, index): &(Reverse<u64>, usize)| contenders & (1 << index) != 0;
        if !ranked[..slots].iter().any(is_contender)
            && let Some(offset) = ranked[slots..count].iter().position(is_contender)
        {
            // Give at most one contender the last unreduced slot.
            ranked[slots - 1..=slots + offset].rotate_right(1);
        }
    }
    squares(first)
        .chain(squares(corners))
        .chain(
            ranked
                .into_iter()
                .take(count)
                .map(|(_, index)| Square::from_index(index as u8)),
        )
        .map(OrderedMove::unranked)
        .chain(ordered(board, remaining, None, depth, (0, 0), false))
}

fn rank_by_mobility(
    board: Board,
    moves: u64,
    promotion: Option<(u64, usize)>,
    defer_sort: bool,
) -> impl Iterator<Item = OrderedMove> {
    let mut ranked = [0u32; 64];
    // Keep the per-node buffer small even on positions with many legal moves.
    let mut children = [(0, 0); MOBILITY_CACHE_CAPACITY];
    let len = moves.count_ones() as usize;
    for (index, (entry, square)) in ranked.iter_mut().zip(squares(moves)).enumerate() {
        let flipped = board.flips(square);
        let child = board.play_flipped(square, flipped);
        let replies = child.moves();
        let mobility =
            replies.count_ones() + CORNER_REPLY_PENALTY * (replies & CORNERS).count_ones();
        let (player, opponent) = child.bitboards();
        // In the child, opponent holds the discs of the side that just moved.
        let potential = (!(player | opponent) & neighbors(opponent)).count_ones();
        if let Some(child) = children.get_mut(index) {
            *child = (flipped, replies);
        }
        // Sorting one integer preserves the priority of the four fields.
        *entry = u32::from_be_bytes([
            mobility as u8,
            potential as u8,
            square.index() as u8,
            index as u8,
        ]);
    }
    // A continuation promotion needs the sorted unreduced prefix before the first move.
    let defer_sort = defer_sort && promotion.is_none() && len >= DEFER_MOBILITY_SORT_MIN_MOVES;
    if defer_sort {
        let (best, _) = ranked[..len]
            .iter()
            .enumerate()
            .min_by_key(|&(_, rank)| *rank)
            .unwrap();
        ranked.swap(0, best);
    } else {
        ranked[..len].sort_unstable();
    }
    if let Some((replies, slots)) = promotion
        && let Some(index) = ranked[..len.min(slots)]
            .iter()
            .position(|&rank| replies & (1 << rank.to_be_bytes()[2]) != 0)
    {
        // Only promote a move already scheduled for an unreduced search.
        ranked[..=index].rotate_right(1);
    }
    let mut next = 0;
    std::iter::from_fn(move || {
        if next == len {
            return None;
        }
        if next == 1 && defer_sort {
            ranked[1..len].sort_unstable();
        }
        let [_, _, square, index] = ranked[next].to_be_bytes();
        next += 1;
        let square = Square::from_index(square);
        Some(
            if let Some(&(flipped, replies)) = children.get(usize::from(index)) {
                OrderedMove {
                    flipped,
                    replies,
                    square,
                }
            } else {
                OrderedMove::unranked(square)
            },
        )
    })
}

fn terminal(board: Board) -> i32 {
    let (player, opponent) = board.bitboards();
    difference(player, opponent) * TERMINAL_UNIT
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
            return model_score_in_discs(evaluate(board, moves));
        }
        squares(moves)
            .map(|square| -reference(board.play(square), depth - 1))
            .max()
            .unwrap()
    }

    #[test]
    fn depth_one_cutoff_history_learns_from_tried_moves_for_the_side_to_move() {
        let board = Board::start();
        let moves = board.moves();
        let preferred = squares(moves).last().unwrap();
        let position = Position::new(board, Color::White, Rule::Othello);
        let mut table = TranspositionTable::default();
        let stop = AtomicBool::new(false);
        let mut search = Search::<_> {
            rule: Rule::Othello,
            stop: &stop,
            split_stop: None,
            node_budget: None,
            start: Instant::now(),
            limits: Limits {
                depth: 1,
                nodes: None,
                time: None,
                soft_time: None,
                root_moves: None,
            },
            nodes: 0,
            seldepth: 0,
            root_effort: [0; 64],
            root_contenders: [0; 2],
            partial_root: None,
            continuation: ContinuationHistory::new(),
            cutoff_history: [CutoffHistory::new(); 2],
            endgame: Endgame::default(),
            table: &mut table,
            pv: vec![Vec::new(); MAX_PLY],
        };
        for _ in 0..2 {
            search.cutoff_history[1].record(preferred, true);
        }
        assert_eq!(search.cutoff_history[1].preferred, preferred.bit());

        let beta = reference(board, 1);
        assert_eq!(search.negamax(position, 1, 0, beta - 1, beta), Some(beta));
        assert_eq!(search.nodes, 2);
        let rates = search.cutoff_history[1].rates;
        for square in squares(moves ^ preferred.bit()) {
            assert_eq!(rates[square.index()], CutoffHistory::new().rates[0]);
        }

        assert_eq!(search.negamax(position, 1, 0, beta, beta + 1), Some(beta));
        assert_eq!(search.nodes, 3 + u64::from(moves.count_ones()));
        for square in squares(moves) {
            assert!(search.cutoff_history[1].rates[square.index()] < rates[square.index()]);
        }
        assert_eq!(search.cutoff_history[0].rates, CutoffHistory::new().rates);
    }

    #[test]
    fn depth_one_uses_a_legal_contextual_reply_after_repeated_cutoffs() {
        let board = Board::start();
        let moves = board.moves();
        let global = squares(moves).next().unwrap();
        let reply = squares(moves).last().unwrap();
        let previous = Square::parse("e4").unwrap().index();
        let mut position = Position::new(board, Color::Black, Rule::Othello);
        position.previous_square = Some(previous as u8);
        let mut table = TranspositionTable::default();
        let stop = AtomicBool::new(false);
        let limits = Limits {
            depth: 1,
            nodes: None,
            time: None,
            soft_time: None,
            root_moves: None,
        };
        let mut search = Search::<_>::new(Rule::Othello, limits, &stop, &mut table);
        let history = &mut search.cutoff_history[0];
        for _ in 0..2 {
            history.record(global, true);
        }
        history.replies[previous].record(reply, true);
        assert_eq!(history.first(moves, Some(previous)), global.bit());
        history.replies[previous].record(reply, true);
        assert_eq!(
            history.first(moves ^ reply.bit(), Some(previous)),
            global.bit()
        );
        assert_eq!(
            history.first(moves, position.passed().previous_square.map(usize::from)),
            global.bit()
        );
        let global_rate = history.rates[global.index()];

        let beta = reference(board, 1);
        assert_eq!(search.negamax(position, 1, 0, beta - 1, beta), Some(beta));
        let history = &search.cutoff_history[0];
        assert_eq!(search.nodes, 2);
        assert_eq!(history.replies[previous].confidence, 3);
        assert_ne!(history.rates[reply.index()], CutoffHistory::new().rates[0]);
        assert_eq!(history.rates[global.index()], global_rate);

        for _ in 0..2 {
            assert_eq!(search.negamax(position, 1, 0, beta, beta + 1), Some(beta));
        }
        assert_eq!(search.cutoff_history[0].replies[previous].confidence, 1);
    }

    #[test]
    fn opening_cutoffs_try_the_learned_reply_first_at_depth_two() {
        fn first<const OPENING_CUTOFFS: bool>(position: Position, learned: Square) -> Square {
            let stop = AtomicBool::new(false);
            let mut table = TranspositionTable::new(1).unwrap();
            let mut search = Search::<_, OPENING_CUTOFFS>::new(
                Rule::Othello,
                Limits {
                    depth: 2,
                    nodes: None,
                    time: None,
                    soft_time: None,
                    root_moves: None,
                },
                &stop,
                &mut table,
            );
            search.cutoff_history[0].preferred = learned.bit();
            let beta = 1 - TERMINAL_UNIT;
            assert!(search.negamax(position, 2, 0, beta - 1, beta).unwrap() >= beta);
            search.table.get(position).unwrap().best()
        }

        let position = Position::new(Board::start(), Color::Black, Rule::Othello);
        let moves = position.moves();
        let learned = squares(moves).last().unwrap();
        assert_eq!(first::<false>(position, learned), learned);
        assert_eq!(first::<true>(position, learned), learned);
    }

    #[test]
    fn root_effort_keeps_pv_and_corners_first() {
        let board = Board::from_diagram(
            "----------XXO---OOOOO---OOOXO---OOOXOOO-OOXXXO--O-OOXX---OOO-XX-",
            Color::Black,
        )
        .unwrap()
        .play(Square::parse("b2").unwrap());
        let moves = board.moves();
        let previous = Square::parse("e8").unwrap();
        assert_ne!(moves & CORNERS, 0);
        assert_ne!(previous.bit() & moves, 0);
        let depth = 4;
        let mut effort = [0; 64];
        let initial: Vec<_> = ordered(board, moves, Some(previous), depth, (0, 0), false)
            .map(|mv| mv.square)
            .collect();
        let late = *initial.last().unwrap();
        assert_eq!(late.bit() & CORNERS, 0);
        effort[late.index()] = 1_000;
        let ranked: Vec<_> = root_order(board, moves, previous, depth, &effort, 0)
            .map(|mv| mv.square)
            .collect();
        let prefix = 1 + (moves & CORNERS).count_ones() as usize;
        assert_eq!(ranked[..prefix], initial[..prefix]);
        assert_eq!(ranked[prefix], late);
    }

    #[test]
    fn root_promotes_one_close_move_into_the_last_unreduced_slot() {
        let board = Board::from_diagram(
            "----------XXO---OOOOO---OOOXO---OOOXOOO-OOXXXO--O-OOXX---OOO-XX-",
            Color::Black,
        )
        .unwrap()
        .play(Square::parse("b2").unwrap());
        let moves = board.moves();
        let previous = Square::parse("e8").unwrap();
        let mut stats = RootStats::new();
        for square in squares(moves) {
            stats.record(square, 1, None, 5);
        }
        let order = |stats: &RootStats, contenders| {
            root_order(board, moves, previous, 10, &stats.effort, contenders)
                .map(|mv| mv.square)
                .collect::<Vec<_>>()
        };
        let original = order(&stats, 0);
        let promoted = original[ROOT_LMR_FIRST_MOVE];
        let boundary = original[ROOT_LMR_FIRST_MOVE + 1];
        stats.record(promoted, 0, Some(3), 5);
        stats.record(boundary, 0, Some(5), 5);
        let mask = stats.close_moves(moves, 6);
        assert_eq!(mask, promoted.bit());
        let changed = order(&stats, mask);
        let slot = ROOT_LMR_FIRST_MOVE - 1;
        assert_eq!(changed[..slot], original[..slot]);
        assert_eq!(changed[slot], promoted);
        assert_eq!(changed[slot + 1], original[slot]);
        assert_eq!(changed[slot + 2..], original[slot + 2..]);
        assert_eq!(stats.close_moves(moves, TERMINAL_UNIT), 0);
    }

    #[test]
    fn mobility_order_preserves_the_preferred_move_and_all_legal_moves() {
        let board = Board::start()
            .play(Square::parse("d3").unwrap())
            .play(Square::parse("c3").unwrap());
        let moves = board.moves();
        let preferred = squares(moves).last().unwrap();
        let ranked: Vec<_> = ordered(
            board,
            moves,
            Some(preferred),
            MOBILITY_ORDER_MIN_DEPTH,
            (0, 0),
            false,
        )
        .map(|mv| mv.square)
        .collect();
        assert_eq!(ranked[0], preferred);
        assert_eq!(ranked.len(), moves.count_ones() as usize);
        assert_eq!(
            ranked.iter().fold(0, |mask, square| mask | square.bit()),
            moves
        );

        let counts: Vec<_> = ranked[1..]
            .iter()
            .map(|&square| board.play(square).moves().count_ones())
            .collect();
        assert!(counts.is_sorted());
        assert!(counts.first() < counts.last());
    }

    #[test]
    fn continuation_changes_only_the_order_of_full_depth_moves() {
        let board = Board::start();
        let moves = board.moves();
        let baseline: Vec<_> = ordered(board, moves, None, 6, (0, 0), false)
            .map(|mv| mv.square)
            .collect();
        let mut history = ContinuationHistory::new();
        history.record_cutoff(0, baseline[1], 6, 0);
        assert!(
            ordered(
                board,
                moves,
                None,
                6,
                (history.replies[0], LMR_FIRST_MOVE),
                true
            )
            .map(|mv| mv.square)
            .eq([baseline[1], baseline[0], baseline[2], baseline[3]])
        );
        assert!(
            ordered(
                board,
                moves,
                None,
                6,
                (baseline[3].bit(), LMR_FIRST_MOVE),
                true
            )
            .map(|mv| mv.square)
            .eq(baseline.iter().copied())
        );
        assert!(
            ordered(
                board,
                moves,
                Some(baseline[0]),
                6,
                (baseline[2].bit(), LMR_FIRST_MOVE),
                true,
            )
            .map(|mv| mv.square)
            .eq([baseline[0], baseline[2], baseline[1], baseline[3]])
        );
        assert!(
            ordered(board, moves, None, 4, (baseline[3].bit(), 6), true)
                .map(|mv| mv.square)
                .eq([baseline[3], baseline[0], baseline[1], baseline[2]])
        );
    }

    #[test]
    fn mobility_order_prioritizes_corner_safety_then_potential_replies() {
        let board = Board::from_diagram(
            "----OOO----OO-----XXOX-----XOO-X---XO-X--XXOOX-----O-------O----",
            Color::White,
        )
        .unwrap();
        let risky = Square::parse("b2").unwrap();
        let safe = Square::parse("f2").unwrap();
        let moves = risky.bit() | safe.bit();
        assert_eq!(board.moves() & moves, moves);
        let risky_replies = board.play(risky).moves();
        let safe_replies = board.play(safe).moves();
        assert_eq!(risky_replies.count_ones() + 1, safe_replies.count_ones());
        assert_ne!(risky_replies & CORNERS, 0);
        assert_eq!(safe_replies & CORNERS, 0);
        assert!(
            rank_by_mobility(board, moves, None, false)
                .map(|mv| mv.square)
                .eq([safe, risky])
        );

        let fewer_targets = Square::parse("g3").unwrap();
        let moves = risky.bit() | fewer_targets.bit();
        assert_eq!(board.moves() & moves, moves);
        let replies = board.play(fewer_targets).moves();
        assert_eq!(
            replies.count_ones() + CORNER_REPLY_PENALTY * (replies & CORNERS).count_ones(),
            risky_replies.count_ones()
                + CORNER_REPLY_PENALTY * (risky_replies & CORNERS).count_ones()
        );
        assert!(
            rank_by_mobility(board, moves, None, false)
                .map(|mv| mv.square)
                .eq([fewer_targets, risky])
        );
    }

    #[test]
    fn ranked_move_keeps_the_child_key_and_replies() {
        let terminal_move = Board::from_diagram(
            "XO--------------------------------------------------------------",
            Color::Black,
        )
        .unwrap();
        let many_moves = Board::from_diagram(
            "---O--O--OXOO-O-XXXXXXO--XOOXO----XOOO----XO-O----O--O---O---O--",
            Color::Black,
        )
        .unwrap();
        let moves = many_moves.moves();
        assert!(moves.count_ones() as usize > MOBILITY_CACHE_CAPACITY);
        let mut expected: Vec<_> = squares(moves).collect();
        expected.sort_unstable_by_key(|&square| {
            let child = many_moves.play(square);
            let replies = child.moves();
            let (player, opponent) = child.bitboards();
            (
                replies.count_ones() + CORNER_REPLY_PENALTY * (replies & CORNERS).count_ones(),
                (!(player | opponent) & neighbors(opponent)).count_ones(),
                square.index(),
            )
        });
        assert!(
            rank_by_mobility(many_moves, moves, None, true)
                .map(|mv| mv.square)
                .eq(expected)
        );
        for board in [Board::start(), terminal_move, many_moves] {
            let position = Position::new(board, Color::Black, Rule::Othello);
            let mut table = TranspositionTable::new(1).unwrap();
            let mut cached = 0;
            for mv in rank_by_mobility(board, board.moves(), None, true) {
                cached += usize::from(mv.flipped != 0);
                let child = mv.play(position, true);
                let expected = position.play(mv.square, true);
                assert_eq!(child.board, expected.board);
                assert_eq!(child.moves(), expected.board.moves());
                table.store(expected, 2, 13, mv.square, Bound::Exact);
                assert_eq!(table.get(child).unwrap().score, 13);
            }
            assert_eq!(
                cached,
                (board.moves().count_ones() as usize).min(MOBILITY_CACHE_CAPACITY)
            );
        }
    }

    #[test]
    fn deferred_mobility_sort_preserves_move_order_and_cached_data() {
        let board = Board::from_diagram(
            "---O--O--OXOO-O-XXXXXXO--XOOXO----XOOO----XO-O----O--O---O---O--",
            Color::Black,
        )
        .unwrap();
        let moves = board.moves();
        let data = |mv: OrderedMove| (mv.square, mv.flipped, mv.replies);
        let reply = rank_by_mobility(board, moves, None, false)
            .nth(2)
            .unwrap()
            .square;
        assert!(moves.count_ones() as usize >= DEFER_MOBILITY_SORT_MIN_MOVES);
        for promotion in [None, Some((reply.bit(), 3))] {
            assert!(
                rank_by_mobility(board, moves, promotion, true)
                    .map(data)
                    .eq(rank_by_mobility(board, moves, promotion, false).map(data))
            );
        }
    }

    #[test]
    fn shallow_order_selects_the_best_candidate_within_the_node_limit() {
        let board = Board::from_diagram(
            "-------------------XXOX----OOOO---OOXX---OO---------------------",
            Color::Black,
        )
        .unwrap();
        let moves = board.moves();
        assert_eq!(moves.count_ones(), SHALLOW_ORDER_MIN_MOVES);
        assert_eq!(moves & CORNERS, 0);
        let ranked: Vec<_> = rank_by_mobility(board, moves, None, false)
            .take(SHALLOW_ORDER_CANDIDATES)
            .map(|mv| mv.square)
            .collect();
        let selected = ranked
            .iter()
            .copied()
            .rev()
            .max_by_key(|&square| -reference(board.play(square), 1))
            .unwrap();

        let mut table = TranspositionTable::default();
        let stop = AtomicBool::new(false);
        let mut search = Search::<_> {
            rule: Rule::Othello,
            stop: &stop,
            split_stop: None,
            node_budget: None,
            start: Instant::now(),
            limits: Limits {
                depth: SHALLOW_ORDER_MIN_DEPTH,
                nodes: None,
                time: None,
                soft_time: None,
                root_moves: None,
            },
            nodes: 0,
            seldepth: 0,
            root_effort: [0; 64],
            root_contenders: [0; 2],
            partial_root: None,
            continuation: ContinuationHistory::new(),
            cutoff_history: [CutoffHistory::new(); 2],
            endgame: Endgame::default(),
            table: &mut table,
            pv: vec![Vec::new(); MAX_PLY],
        };
        let position = Position::new(board, Color::Black, Rule::Othello);
        assert_eq!(search.shallow_preferred(position, moves, 0), Some(selected));
        assert_eq!(search.seldepth, 2);
        assert!(search.table.get(position).is_none());
        search.limits.nodes = Some(search.nodes + 1);
        assert!(search.shallow_preferred(position, moves, 0).is_none());
        assert_eq!(Some(search.nodes), search.limits.nodes);
    }

    #[test]
    fn shallow_lmr_waits_until_the_seventh_move() {
        assert_eq!(first_reduced_move(3, false, 1), None);
        assert_eq!(first_reduced_move(4, false, 1), Some(6));
        assert_eq!(first_reduced_move(5, false, 1), Some(3));
        assert_eq!(first_reduced_move(12, false, 1), Some(3));
    }

    #[test]
    fn reductions_scale_with_depth_and_move_index_at_non_pv_nodes() {
        for (depth, index, reduction) in [
            (4, 6, 1),
            (4, 8, 2),
            (5, 4, 1),
            (5, 5, 2),
            (7, 6, 2),
            (8, 5, 2),
            (8, 6, 4),
            (11, 10, 4),
            (12, 10, 4),
        ] {
            assert_eq!(late_move_reduction(depth, index, true), reduction);
            assert_eq!(late_move_reduction(depth, index, false), 2);
            assert!(reduction < depth);
        }
    }

    #[test]
    fn shallow_lmr_fail_low_keeps_the_bound_of_skipped_moves() {
        let board = Board::from_diagram(
            "------------XO-----XXXX----XXXX----OXXOO--OOOOO-----------------",
            Color::Black,
        )
        .unwrap();
        let depth = 4;
        let alpha = reference(board, depth);
        let position = Position::new(board, Color::Black, Rule::Othello);
        let mut table = TranspositionTable::new(1).unwrap();
        let mut search = Search::<_> {
            rule: Rule::Othello,
            stop: &AtomicBool::new(false),
            split_stop: None,
            node_budget: None,
            start: Instant::now(),
            limits: Limits {
                depth,
                nodes: None,
                time: None,
                soft_time: None,
                root_moves: None,
            },
            nodes: 0,
            seldepth: 0,
            root_effort: [0; 64],
            root_contenders: [0; 2],
            partial_root: None,
            continuation: ContinuationHistory::new(),
            cutoff_history: [CutoffHistory::new(); 2],
            endgame: Endgame::default(),
            table: &mut table,
            pv: vec![Vec::new(); MAX_PLY],
        };
        assert_eq!(
            search.negamax(position, depth, 0, alpha, alpha + 1),
            Some(alpha)
        );
        let entry = search.table.get(position).unwrap();
        assert_eq!(entry.score, alpha);
        assert!(matches!(entry.bound(), Bound::Upper));
    }

    #[test]
    fn deeper_tt_cutoffs_require_more_margin_when_parity_changes() {
        let board = Board::start();
        let position = Position::new(board, Color::Black, Rule::Othello);
        let square = squares(board.moves()).next().unwrap();
        let mut table = TranspositionTable::new(1).unwrap();
        table.store(position, 6, 0, square, Bound::Exact);
        let mut hit = table.get(position).unwrap();
        for (score, bound, alpha, expected) in [
            (4, Bound::Lower, 1, Some(2)),
            (3, Bound::Lower, 1, None),
            (4, Bound::Upper, 1, None),
            (-4, Bound::Upper, -2, Some(-2)),
            (-3, Bound::Upper, -2, None),
            (-4, Bound::Exact, -2, Some(-2)),
            (TERMINAL_UNIT, Bound::Exact, 1, None),
        ] {
            hit.score = score;
            hit.set_bound(bound);
            assert_eq!(deeper_tt_cutoff(hit, 4, alpha, alpha + 1), expected);
            assert_eq!(deeper_tt_cutoff(hit, 5, alpha, alpha + 1), None);
            assert_eq!(deeper_tt_cutoff(hit, 6, alpha, alpha + 1), None);
        }
        hit.score = 6;
        hit.set_bound(Bound::Lower);
        assert_eq!(deeper_tt_cutoff(hit, 5, 1, 2), Some(2));
        assert_eq!(deeper_tt_cutoff(hit, 5, 2, 3), None);
    }

    #[test]
    fn etc_uses_only_same_depth_child_upper_bounds_in_a_null_window() {
        let board = Board::start();
        let position = Position::new(board, Color::Black, Rule::Othello);
        let square = squares(board.moves()).last().unwrap();
        let child = position.play(square, true);
        let reply = squares(child.board.moves()).next().unwrap();
        let depth = ETC_MIN_DEPTH;
        let beta = 10;
        for (target, child_depth, score, bound, alpha, cuts) in [
            (child, depth - 1, -beta, Bound::Upper, beta - 1, true),
            (child, depth - 1, -beta - 1, Bound::Exact, beta - 1, true),
            (child, depth - 1, -beta + 1, Bound::Upper, beta - 1, false),
            (child, depth - 1, -beta, Bound::Lower, beta - 1, false),
            (child, depth - 2, -beta, Bound::Upper, beta - 1, false),
            (child, depth, -beta, Bound::Upper, beta - 1, false),
            (child, depth - 1, -beta, Bound::Upper, beta - 2, false),
            (
                child.without_quiescence(),
                depth - 1,
                -beta,
                Bound::Upper,
                beta - 1,
                false,
            ),
        ] {
            let mut table = TranspositionTable::new(1).unwrap();
            table.store(target, child_depth, score, reply, bound);
            let mut search = Search::<_> {
                rule: Rule::Othello,
                stop: &AtomicBool::new(false),
                split_stop: None,
                node_budget: None,
                start: Instant::now(),
                limits: Limits {
                    depth,
                    nodes: Some(1),
                    time: None,
                    soft_time: None,
                    root_moves: None,
                },
                nodes: 0,
                seldepth: 0,
                root_effort: [0; 64],
                root_contenders: [0; 2],
                partial_root: None,
                continuation: ContinuationHistory::new(),
                cutoff_history: [CutoffHistory::new(); 2],
                endgame: Endgame::default(),
                table: &mut table,
                pv: vec![Vec::new(); MAX_PLY],
            };
            assert_eq!(
                search.negamax(position, depth, 0, alpha, beta),
                cuts.then_some(beta)
            );
            if cuts {
                let hit = search.table.get(position).unwrap();
                assert!(matches!(hit.bound(), Bound::Lower));
                assert_eq!((hit.depth, hit.score, hit.best()), (depth, beta, square));
            } else {
                assert!(search.table.get(position).is_none());
            }
        }
    }

    #[test]
    fn multi_probcut_extends_to_depth_eight_with_phase_margins() {
        for (empties, floor, margin) in [(44, 2, 3), (32, 4, 4), (24, 5, 5)] {
            assert_eq!(multi_probcut_margin(empties, 8, floor - 1), None);
            assert_eq!(multi_probcut_margin(empties, 8, floor), Some(margin));
        }
        for depth in [7, 9] {
            assert_eq!(multi_probcut_margin(44, depth, 4), None);
        }
    }

    #[test]
    fn probcut_probes_keep_their_bounds_shallow() {
        let board = Board::start();
        let position = Position::new(board, Color::Black, Rule::Othello);
        let probe_position = position.without_quiescence();
        let best = squares(board.moves()).next().unwrap();
        let depth = PROBCUT_MIN_DEPTH;
        let beta = -25;
        let probe_beta = beta + probcut_margin(Rule::Othello, 60, depth);
        assert_eq!(probe_beta, beta + 3);
        assert_eq!(probcut_margin(Rule::Othello, 60, depth + 1), 4);
        assert_eq!(probcut_margin(Rule::Reversi, 60, depth), 7);
        let mut table = TranspositionTable::new(1).unwrap();
        let mut search = Search::<_> {
            rule: Rule::Othello,
            stop: &AtomicBool::new(false),
            split_stop: None,
            node_budget: None,
            start: Instant::now(),
            limits: Limits {
                depth,
                nodes: Some(2),
                time: None,
                soft_time: None,
                root_moves: None,
            },
            nodes: 0,
            seldepth: 0,
            root_effort: [0; 64],
            root_contenders: [0; 2],
            partial_root: None,
            continuation: ContinuationHistory::new(),
            cutoff_history: [CutoffHistory::new(); 2],
            endgame: Endgame::default(),
            table: &mut table,
            pv: vec![Vec::new(); MAX_PLY],
        };
        search
            .table
            .store(probe_position, 2, probe_beta - 1, best, Bound::Exact);
        assert_eq!(search.negamax(position, depth, 0, beta - 1, beta), None);
        *search.table = TranspositionTable::new(1).unwrap();
        search
            .table
            .store(probe_position, 2, probe_beta, best, Bound::Lower);
        assert!(search.table.get(position).is_none());
        search.nodes = 0;
        assert_eq!(
            search.negamax(position, depth, 0, beta - 1, beta),
            Some(beta)
        );
        assert_eq!(search.table.get(probe_position).unwrap().depth, 2);
        search.nodes = 0;
        assert_eq!(search.negamax(position, depth, 0, beta - 2, beta), None);
        search.nodes = 0;
        assert_eq!(search.negamax(position, depth - 1, 0, beta - 1, beta), None);

        *search.table = TranspositionTable::new(1).unwrap();
        search.limits.nodes = Some(3);
        search.nodes = 0;
        let shallow_beta = -90;
        assert_eq!(
            search.negamax(position, 3, 0, shallow_beta - 1, shallow_beta),
            Some(shallow_beta)
        );
        search.nodes = 0;
        assert_eq!(
            search.negamax(probe_position, 3, 0, shallow_beta - 1, shallow_beta),
            None
        );
        search.limits.nodes = Some(2);

        let depth = 4;
        let probe_beta = beta + probcut_margin(Rule::Othello, 60, depth);
        *search.table = TranspositionTable::new(1).unwrap();
        search
            .table
            .store(probe_position, 2, probe_beta, best, Bound::Lower);
        for (position, depth, expected) in [
            (position, depth, Some(beta)),
            (position, depth - 1, None),
            (probe_position, depth, None),
        ] {
            search.nodes = 0;
            assert_eq!(search.negamax(position, depth, 0, beta - 1, beta), expected);
        }

        let depth = MULTI_PROBCUT_MIN_DEPTH;
        *search.table = TranspositionTable::new(1).unwrap();
        search.limits.nodes = None;
        let verify_beta = search.negamax(probe_position, 2, 0, -INF, INF).unwrap();
        let beta = verify_beta - probcut_verification_margin(Rule::Othello, 60, depth);
        let threshold = beta + probcut_margin(Rule::Othello, 60, depth);
        search
            .table
            .store(probe_position, 4, verify_beta, best, Bound::Lower);
        search.nodes = 0;
        let first = search
            .negamax(probe_position, 2, 0, threshold - 1, threshold)
            .unwrap();
        assert!((verify_beta..threshold).contains(&first));

        let before_verification = search.nodes + 1;
        search.limits.nodes = Some(before_verification);
        search.nodes = 0;
        assert_eq!(search.negamax(position, depth, 0, beta - 1, beta), None);
        search.limits.nodes = Some(before_verification + 1);
        search.nodes = 0;
        assert_eq!(search.negamax(position, depth, 0, beta - 1, beta), None);
        assert_eq!(search.nodes, before_verification + 1);
        assert_eq!(search.table.get(probe_position).unwrap().depth, 4);

        let cut_beta = beta + multi_probcut_margin(60, depth, first - beta).unwrap();
        assert!(verify_beta < cut_beta);
        search
            .table
            .store(probe_position, 4, cut_beta, best, Bound::Lower);
        search.nodes = 0;
        assert_eq!(
            search.negamax(position, depth, 0, beta - 1, beta),
            Some(beta)
        );
        assert!(search.table.get(position).is_none());
        assert_eq!(search.table.get(probe_position).unwrap().depth, 4);

        search
            .table
            .store(position, depth - 1, beta - 1, best, Bound::Upper);
        search.nodes = 0;
        assert_eq!(search.negamax(position, depth, 0, beta - 1, beta), None);

        let board = Board::from_diagram(
            "------------O---OOO-O-----OXO-----OOO-----X-O----XXX------------",
            Color::Black,
        )
        .unwrap();
        search.rule = Rule::Reversi;
        let position = Position::new(board, Color::Black, search.rule);
        let probe_position = position.without_quiescence();
        search.limits.nodes = None;
        let empties = 64 - board.count();
        let margin = probcut_margin(search.rule, empties, depth);
        let verify_margin = probcut_verification_margin(search.rule, empties, depth);
        let shallow = search.negamax(probe_position, 2, 0, -INF, INF).unwrap();
        let beta = (model_score_in_discs(evaluate(board, board.moves())) - (margin + 1) / 2)
            .min(shallow - verify_margin);
        let best = search.table.get(probe_position).unwrap().best();
        search
            .table
            .store(probe_position, 4, beta + verify_margin, best, Bound::Lower);
        let first = search
            .negamax(probe_position, 2, 0, beta + margin - 1, beta + margin)
            .unwrap();
        assert!((beta + verify_margin..beta + margin).contains(&first));
        let value = search.negamax(position, depth, 0, beta - 1, beta).unwrap();
        assert!(
            value < beta,
            "score {value}, beta {beta}, scout {first}, full-depth entry {:?}",
            search.table.get(position).map(|hit| (hit.depth, hit.score))
        );
        let deep = search.table.get(position).unwrap();
        assert_eq!(deep.depth, depth);
        assert!(matches!(deep.bound(), Bound::Upper));
    }

    #[test]
    fn corner_quiescence_can_choose_a_non_corner_and_stops_after_one_placement() {
        let board = Board::from_diagram(
            "----------XXO---OOOOO---OOOXO---OOOXOOO-OOXXXO--O-OOXX---OOO-XX-",
            Color::Black,
        )
        .unwrap();
        let root = Square::parse("b2").unwrap();
        let reply = Square::parse("e8").unwrap();
        let leaf = board.play(root);
        assert_ne!(leaf.moves() & CORNERS, 0);
        assert_eq!(reply.bit() & CORNERS, 0);
        assert_ne!(leaf.play(reply).moves() & CORNERS, 0);
        let expected = reference(leaf, 1);
        assert_eq!(expected, -reference(leaf.play(reply), 0));

        for nodes in [None, Some(2)] {
            let mut report = None;
            let result = search(
                board,
                Rule::Othello,
                Limits {
                    depth: 1,
                    time: None,
                    soft_time: None,
                    nodes,
                    root_moves: Some(root.bit()),
                },
                &AtomicBool::new(false),
                |iteration| report = Some(iteration),
            );
            assert_eq!(result, Some(Action::Play(root)));
            if nodes.is_some() {
                assert!(report.is_none());
            } else {
                let iteration = report.unwrap();
                assert_eq!(iteration.score, -expected);
                assert_eq!((iteration.depth, iteration.seldepth), (1, 2));
                assert_eq!(iteration.pv, [Action::Play(root), Action::Play(reply)]);
            }
        }
    }

    #[test]
    fn forced_pass_at_the_horizon_keeps_the_corner_extension() {
        let board = Board::from_diagram(
            "OOOOOOOOOOXXXXO-OXOOOOOOOOXOOOOOOOOOOOXOXOOXXOOOXOOOOOO-X-OOOO--",
            Color::Black,
        )
        .unwrap();
        let root = Square::parse("h2").unwrap();
        let leaf = board.play(root);
        assert!(leaf.can_pass());
        assert_ne!(leaf.passed().moves() & CORNERS, 0);

        let result = search(
            board,
            Rule::Othello,
            Limits {
                depth: 1,
                time: None,
                soft_time: None,
                nodes: None,
                root_moves: Some(root.bit()),
            },
            &AtomicBool::new(false),
            |iteration| {
                assert_eq!(iteration.score, reference(leaf.passed(), 1));
                assert!(iteration.seldepth >= 4);
                let [
                    Action::Play(first),
                    Action::Pass,
                    Action::Play(reply),
                    rest @ ..,
                ] = iteration.pv.as_slice()
                else {
                    panic!("expected the forced pass and the extended reply");
                };
                assert_eq!(*first, root);
                assert_ne!(leaf.passed().moves() & reply.bit(), 0);
                let expected_tail: &[Action] = if leaf.passed().play(*reply).can_pass() {
                    &[Action::Pass]
                } else {
                    &[]
                };
                assert_eq!(rest, expected_tail);
            },
        );
        assert_eq!(result, Some(Action::Play(root)));
    }

    #[test]
    fn pv_reduction_is_reserved_for_very_late_moves_below_root() {
        assert_eq!(first_reduced_move(6, true, 0), None);
        assert_eq!(first_reduced_move(5, true, 1), None);
        assert_eq!(first_reduced_move(6, true, 1), Some(7));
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
                soft_time: None,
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
    fn search_to_terminal_matches_the_exact_solver() {
        let board = endgame_fixture();
        let depth = (64 - board.count()) as u8;
        let solution = crate::solver::solve(board).unwrap();
        let mut completed = None;
        let action = search(
            board,
            Rule::Othello,
            Limits {
                depth,
                time: None,
                soft_time: None,
                nodes: None,
                root_moves: None,
            },
            &AtomicBool::new(false),
            |iteration| completed = Some((iteration.depth, iteration.score)),
        );
        assert_eq!(
            completed,
            Some((depth, i32::from(solution.margin) * TERMINAL_UNIT))
        );
        let Some(Action::Play(square)) = action else {
            panic!("expected an optimal placement");
        };
        assert_eq!(
            -crate::solver::solve(board.play(square)).unwrap().margin,
            solution.margin
        );
    }

    fn endgame_fixture() -> Board {
        Board::from_diagram(
            concat!(
                "XXXXXXXX", "XXOXXXXX", "XOOOXXOX", "XXOXXOOX", "XXOXXOOX", "XOXOOOO-", "OX--OOO-",
                "----OOOO",
            ),
            Color::Black,
        )
        .unwrap()
    }

    #[test]
    fn endgame_window_preserves_cutoffs_between_disc_scores() {
        for [alpha, beta] in [
            [-INF, INF],
            [-1010, -1001],
            [-1001, -1000],
            [-3, -2],
            [-1, 0],
            [0, 1],
            [2, 3],
            [999, 1000],
            [1000, 1001],
            [-INF, -64_000],
            [64_000, INF],
        ] {
            let [lower, upper] = endgame_window(alpha, beta);
            assert!(lower < upper);
            for margin in -64..=64 {
                let encoded = i32::from(margin) * TERMINAL_UNIT;
                assert_eq!(margin <= lower, encoded <= alpha);
                assert_eq!(margin >= upper, encoded >= beta);
            }
        }
    }

    #[test]
    fn endgame_handoff_reuses_a_completed_proof_at_the_horizon() {
        let board = endgame_fixture();
        let empties = (64 - board.count()) as u8;
        assert!((7..=HANDOFF_EMPTIES as u8).contains(&empties));
        assert!(board.has_moves());
        let best = crate::solver::solve(board).unwrap();
        let expected = i32::from(best.margin) * TERMINAL_UNIT;
        let stop = AtomicBool::new(false);
        let mut table = TranspositionTable::default();
        let mut search = Search::<_>::new(
            Rule::Othello,
            Limits {
                depth: empties,
                nodes: None,
                time: None,
                soft_time: None,
                root_moves: None,
            },
            &stop,
            &mut table,
        );
        let position = Position::new(board, Color::Black, Rule::Othello);
        assert_eq!(
            search.negamax(position, empties, 0, -INF, INF),
            Some(expected)
        );
        assert!(search.endgame.has_proofs());
        let before = search.nodes;
        assert_eq!(search.negamax(position, 0, 0, -INF, INF), Some(expected));
        assert_eq!(search.nodes, before + 1);
        let Action::Play(square) = search.pv[0][0] else {
            panic!("expected a placement");
        };
        assert_eq!(
            -crate::solver::solve(board.play(square)).unwrap().margin,
            best.margin
        );
    }

    #[test]
    fn endgame_handoff_stops_at_a_shared_node_budget() {
        let board = endgame_fixture();
        let stop = AtomicBool::new(false);
        let remaining = AtomicU64::new(2);
        let mut table = TranspositionTable::default();
        let shared = table.share();
        let mut handle = &shared;
        let depth = (64 - board.count()) as u8;
        let mut search = Search::<_>::new(
            Rule::Othello,
            Limits {
                depth,
                nodes: None,
                time: None,
                soft_time: None,
                root_moves: None,
            },
            &stop,
            &mut handle,
        );
        search.node_budget = Some(&remaining);
        assert_eq!(
            search.negamax(
                Position::new(board, Color::Black, Rule::Othello),
                depth,
                0,
                -INF,
                INF
            ),
            None
        );
        assert_eq!(search.nodes, 2);
        assert_eq!(remaining.load(Ordering::Relaxed), 0);
        assert!(search.pv[0].is_empty());
    }

    #[test]
    fn cached_24_empty_proof_is_available_before_heuristic_evaluation() {
        let diagram = format!("XO{}{}", "-".repeat(24), "X".repeat(38));
        let board = Board::from_diagram(&diagram, Color::White).unwrap();
        let proof = crate::solver::solve(board).unwrap();
        assert_eq!((proof.margin, proof.action), (-41, Action::Pass));
        let mut table = TranspositionTable::default();
        table.remember_endgame(board, proof);
        let stop = AtomicBool::new(false);
        let mut search = Search::<_>::new(
            Rule::Othello,
            Limits {
                depth: 1,
                nodes: None,
                time: None,
                soft_time: None,
                root_moves: None,
            },
            &stop,
            &mut table,
        );
        let position = Position::new(board, Color::White, Rule::Othello);
        assert_eq!(search.negamax(position, 0, 0, -INF, INF), Some(-41_000));
        assert_eq!(search.nodes, 1);
        assert_eq!(search.pv[0], [Action::Pass]);
        assert_ne!(
            search.negamax(position.without_quiescence(), 0, 0, -INF, INF),
            Some(-41_000)
        );
    }

    #[test]
    fn singular_probe_excludes_the_tt_move_and_extends_only_after_fail_low() {
        let board = Board::start();
        let position = Position::new(board, Color::Black, Rule::Othello);
        let moves = board.moves();
        let preferred = squares(moves).next().unwrap();
        let alternatives = moves ^ preferred.bit();
        let reply = squares(alternatives).next().unwrap();
        let verify = 3;
        let alternative_score = -reference(board.play(reply), verify - 1);
        let depth = SINGULAR_MIN_DEPTH;
        let child = position.play(preferred, true);

        for extends in [false, true] {
            let threshold = alternative_score + i32::from(extends);
            let hit_score = threshold + SINGULAR_MARGIN + margin_in_discs(i32::from(depth));
            let mut table = TranspositionTable::new(1).unwrap();
            table.store(position, depth - 1, hit_score, preferred, Bound::Lower);
            let mut search = Search::<_> {
                rule: Rule::Othello,
                stop: &AtomicBool::new(false),
                split_stop: None,
                node_budget: None,
                start: Instant::now(),
                limits: Limits {
                    depth,
                    nodes: None,
                    time: None,
                    soft_time: None,
                    root_moves: None,
                },
                nodes: 0,
                seldepth: 0,
                root_effort: [0; 64],
                root_contenders: [0; 2],
                partial_root: None,
                continuation: ContinuationHistory::new(),
                cutoff_history: [CutoffHistory::new(); 2],
                endgame: Endgame::default(),
                table: &mut table,
                pv: vec![Vec::new(); MAX_PLY],
            };
            assert_eq!(
                search.alternatives_below(position, alternatives, verify, 1, threshold),
                Some(extends)
            );
            assert_eq!(search.table.get(position).unwrap().score, hit_score);
            assert!(search.table.get(child).is_none());

            search.limits.nodes = Some(search.nodes);
            assert_eq!(
                search.alternatives_below(position, alternatives, verify, 1, threshold),
                None
            );
            search.limits.nodes = None;
            assert!(search.negamax(position, depth, 1, -INF, INF).is_some());
            assert_eq!(
                search.table.get(child).unwrap().depth,
                depth - 1 + u8::from(extends)
            );
        }
    }

    #[test]
    fn aspiration_uses_the_previous_scores_at_matching_parity() {
        assert_eq!(
            aspiration_window(5, [Some(-3), Some(5), Some(1), Some(3)]),
            [-8, 18]
        );
        assert_eq!(
            aspiration_window(6, [Some(3), Some(2), Some(5), Some(-8)]),
            [-8, 12]
        );
        assert_eq!(
            aspiration_window(7, [Some(4), Some(5), Some(2), Some(-13)]),
            [-9, 19]
        );
        assert_eq!(
            aspiration_window(5, [Some(1), Some(TERMINAL_UNIT), None, None]),
            [-6, 8]
        );
        assert_eq!(
            aspiration_window(5, [Some(TERMINAL_UNIT), Some(30), None, None]),
            [-INF, INF]
        );
        assert_eq!(aspiration_window(4, [Some(20); 4]), [-INF, INF]);
    }

    #[test]
    fn aspiration_retries_both_bounds_and_discards_an_interrupted_retry() {
        let board = Board::start().play(Square::parse("d3").unwrap());
        let position = Position::new(board, Color::White, Rule::Othello);
        let moves = board.moves();
        let square = squares(moves).next().unwrap();
        let depth = ASPIRATION_MIN_DEPTH;
        let expected = reference(board, depth);
        let stop = AtomicBool::new(false);

        for guess in [
            expected - 3 * ASPIRATION_MARGIN,
            expected + 3 * ASPIRATION_MARGIN,
        ] {
            let mut table = TranspositionTable::default();
            let mut search = Search::<_> {
                rule: Rule::Othello,
                stop: &stop,
                split_stop: None,
                node_budget: None,
                start: Instant::now(),
                limits: Limits {
                    depth,
                    nodes: None,
                    time: None,
                    soft_time: None,
                    root_moves: None,
                },
                nodes: 0,
                seldepth: 0,
                root_effort: [0; 64],
                root_contenders: [0; 2],
                partial_root: None,
                continuation: ContinuationHistory::new(),
                cutoff_history: [CutoffHistory::new(); 2],
                endgame: Endgame::default(),
                table: &mut table,
                pv: vec![Vec::new(); MAX_PLY],
            };
            let window = [guess - ASPIRATION_MARGIN, guess + ASPIRATION_MARGIN];
            let (bound, _) = search
                .root(
                    Root {
                        position,
                        moves,
                        depth,
                        previous: square,
                        window,
                    },
                    &mut RootStats::new(),
                )
                .unwrap();
            assert!(if guess < expected {
                bound >= window[1]
            } else {
                bound <= window[0]
            });

            search.limits.nodes = Some(2 * search.nodes);
            let preferred = Action::Play(square);
            assert!(
                search
                    .iteration(position, moves, depth, preferred, window, Search::root)
                    .is_none()
            );
            assert_eq!(Some(search.nodes), search.limits.nodes);
            assert_eq!(search.root_effort, [0; 64]);

            search.limits.nodes = None;
            let (score, action) = search
                .iteration(position, moves, depth, preferred, window, Search::root)
                .unwrap();
            assert_eq!(score, expected);
            assert_eq!(search.pv[0].first(), Some(&action));
            assert!(search.root_effort.iter().any(|&nodes| nodes != 0));
        }
    }

    #[test]
    fn timed_search_keeps_a_verified_root_improvement_on_interruption() {
        let board = ["f5", "f4", "g3", "g4", "f3", "e6", "f6", "g6"]
            .into_iter()
            .fold(Board::start(), |board, square| {
                board.play(Square::parse(square).unwrap())
            });
        assert_eq!(board.count(), 12);
        let incumbent = Action::Play(Square::parse("h3").unwrap());
        let challenger = Action::Play(Square::parse("d7").unwrap());
        let run = |nodes, time| {
            let mut seen = Vec::new();
            let action = search_with_table(
                board,
                Color::Black,
                Rule::Othello,
                Limits {
                    depth: 3,
                    nodes: Some(nodes),
                    time,
                    soft_time: None,
                    root_moves: None,
                },
                &AtomicBool::new(false),
                &mut TranspositionTable::new(1).unwrap(),
                |iteration| {
                    assert_eq!(iteration.pv.first(), Some(&iteration.action));
                    seen.push((iteration.depth, iteration.complete, iteration.action));
                },
            );
            (action, seen)
        };
        let time = Some(Duration::from_secs(5));
        let (action, seen) = run(338, time);
        assert_eq!(action, Some(challenger));
        assert_eq!(seen[1..], [(2, true, incumbent), (3, false, challenger)]);
        for (nodes, time) in [(60, time), (338, None)] {
            let (action, seen) = run(nodes, time);
            assert_eq!(action, Some(incumbent));
            assert_eq!(seen.last(), Some(&(2, true, incumbent)));
        }
    }

    #[test]
    fn root_lmr_retains_a_full_depth_score_for_the_principal_move() {
        let board = Board::from_diagram(
            "-------------------X-O-----XOOX---OOXO------XO------------------",
            Color::Black,
        )
        .unwrap();
        assert_eq!(board.count(), 12);
        let run = |root_moves| {
            let mut final_result = None;
            let action = search_with_table(
                board,
                Color::Black,
                Rule::Othello,
                Limits {
                    depth: ROOT_LMR_MIN_DEPTH,
                    nodes: None,
                    time: None,
                    soft_time: None,
                    root_moves,
                },
                &AtomicBool::new(false),
                &mut TranspositionTable::new(1).unwrap(),
                |info| {
                    if info.depth == OTHELLO_PROBCUT_MIN_DEPTH {
                        assert_eq!(info.selectivity, Selectivity::Unspecified);
                    }
                    if info.depth == OTHELLO_PROBCUT_MIN_DEPTH + 1 {
                        assert_eq!(info.selectivity, Selectivity::MultiProbCut95);
                    }
                    final_result = Some(info);
                },
            );
            (action.unwrap(), final_result.unwrap())
        };
        let (action, info) = run(None);
        let Action::Play(best) = action else {
            panic!("expected a principal move");
        };
        let (_, full_depth) = run(Some(best.bit()));
        assert!(info.complete);
        assert_eq!(info.selectivity, Selectivity::MultiProbCut95);
        assert_eq!(info.depth, ROOT_LMR_MIN_DEPTH);
        assert_eq!(info.score, full_depth.score);
        assert_eq!(info.pv.first(), Some(&action));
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
                soft_time: None,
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
                    soft_time: None,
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
                    assert_eq!(iteration.selectivity, Selectivity::Exact);
                    if rule == Rule::Othello {
                        assert_eq!((iteration.depth, iteration.seldepth), (1, 2));
                        assert_eq!(
                            iteration.pv,
                            [Action::Pass, Action::Play(Square::parse("c1").unwrap())]
                        );
                    } else {
                        assert_eq!((iteration.depth, iteration.seldepth), (0, 0));
                        assert!(iteration.pv.is_empty());
                    }
                },
            );
            assert_eq!(result, Some(expected));
        }
    }

    #[test]
    fn clock_budget_extends_unstable_roots_and_saves_time_for_a_sustained_lead() {
        let soft = Duration::from_millis(240);
        assert_eq!(
            adjusted_soft_time(soft, 0, false, false),
            Duration::from_millis(360)
        );
        assert_eq!(
            adjusted_soft_time(soft, 1, false, false),
            Duration::from_millis(300)
        );
        assert_eq!(
            adjusted_soft_time(soft, 1, true, false),
            Duration::from_millis(360)
        );
        assert_eq!(adjusted_soft_time(soft, 2, true, false), soft);
        assert_eq!(adjusted_soft_time(soft, 4, false, false), soft);
        assert_eq!(
            adjusted_soft_time(soft, 4, false, true),
            Duration::from_millis(210)
        );
    }

    #[test]
    fn next_iteration_estimate_uses_same_parity_and_last_cost() {
        let estimate = |last, previous| {
            estimate_next_iteration(Duration::from_millis(last), Duration::from_millis(previous))
        };
        assert_eq!(estimate(10, 8), Duration::from_millis(24));
        assert_eq!(estimate(40, 8), Duration::from_millis(40));
    }

    #[test]
    fn expired_soft_budget_returns_a_completed_stable_iteration() {
        let board = Board::start();
        let mut completed = Vec::new();
        let action = search(
            board,
            Rule::Othello,
            Limits {
                depth: 5,
                nodes: None,
                time: None,
                soft_time: Some(Duration::ZERO),
                root_moves: None,
            },
            &AtomicBool::new(false),
            |iteration| completed.push((iteration.depth, iteration.action)),
        );
        let square = Square::parse("d3").unwrap();
        assert_eq!(action, Some(Action::Play(square)));
        assert_eq!(
            completed,
            [(1, Action::Play(square)), (2, Action::Play(square))]
        );
    }
}
