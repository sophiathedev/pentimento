use std::sync::atomic::{AtomicI32, AtomicUsize};
use std::thread;

use super::*;

pub const DEFAULT_THREADS: usize = 4;
pub const MAX_THREADS: usize = 64;
const MIN_SPLIT_DEPTH: u8 = 6;

#[allow(clippy::too_many_arguments)]
pub fn search_with_threads(
    board: Board,
    side: Color,
    rule: Rule,
    limits: Limits,
    stop: &AtomicBool,
    table: &mut TranspositionTable,
    threads: usize,
    report: impl FnMut(Iteration),
) -> Option<Action> {
    search_with_threads_inner::<false>(board, side, rule, limits, stop, table, threads, report)
}

/// Reuse cutoff history to order shallow null-window nodes in short-clock openings.
#[allow(clippy::too_many_arguments)]
pub fn search_with_opening_cutoffs(
    board: Board,
    side: Color,
    rule: Rule,
    limits: Limits,
    stop: &AtomicBool,
    table: &mut TranspositionTable,
    threads: usize,
    report: impl FnMut(Iteration),
) -> Option<Action> {
    search_with_threads_inner::<true>(board, side, rule, limits, stop, table, threads, report)
}

#[allow(clippy::too_many_arguments)]
fn search_with_threads_inner<const OPENING_CUTOFFS: bool>(
    board: Board,
    side: Color,
    rule: Rule,
    limits: Limits,
    stop: &AtomicBool,
    table: &mut TranspositionTable,
    threads: usize,
    report: impl FnMut(Iteration),
) -> Option<Action> {
    let threads = threads.clamp(1, MAX_THREADS);
    if threads == 1 || limits.depth < MIN_SPLIT_DEPTH {
        return search_with_table_inner::<OPENING_CUTOFFS>(
            board, side, rule, limits, stop, table, report,
        );
    }

    table.new_search();
    iterative_deepening(
        Position::new(board, side, rule),
        Search::<_, OPENING_CUTOFFS>::new(rule, limits, stop, table),
        |search, root, stats| split_root(search, root, stats, threads),
        report,
    )
}

struct Split {
    next: AtomicUsize,
    alpha: AtomicI32,
    cutoff: AtomicBool,
    budget: Option<AtomicU64>,
}

struct Sibling {
    index: usize,
    square: Square,
    nodes: u64,
    score: Option<i32>,
    alpha: i32,
    pv: Option<Vec<Action>>,
}

#[derive(Default)]
struct Work {
    siblings: Vec<Sibling>,
    nodes: u64,
    seldepth: usize,
    interrupted: bool,
}

fn split_root<const OPENING_CUTOFFS: bool>(
    search: &mut Search<'_, TranspositionTable, OPENING_CUTOFFS>,
    root: Root,
    stats: &mut RootStats,
    threads: usize,
) -> Option<(i32, Action)> {
    if root.depth < MIN_SPLIT_DEPTH || root.moves.count_ones() < 3 {
        return search.root(root, stats);
    }
    search.visit()?;
    search.pv[0].clear();
    let [alpha, beta] = root.window;
    let mut ordered = root_order(
        root.position.board,
        root.moves,
        root.previous,
        root.depth,
        &search.root_effort,
        search.root_contenders(root),
    );
    let first = ordered.next().unwrap();
    let before = search.nodes;
    let first_score = search.root_move(root, first, 0, alpha)?.unwrap();
    stats.record(
        first.square,
        search.nodes - before,
        Some(first_score),
        alpha,
    );
    if first_score >= beta {
        return Some((first_score, Action::Play(first.square)));
    }
    if first_score > alpha {
        search.set_pv(0, Action::Play(first.square));
    }

    // Establish alpha with the eldest child before making any siblings available.
    let remaining: Vec<_> = ordered.collect();
    let split = Split {
        next: AtomicUsize::new(0),
        alpha: AtomicI32::new(alpha.max(first_score)),
        cutoff: AtomicBool::new(false),
        budget: search
            .limits
            .nodes
            .map(|nodes| AtomicU64::new(nodes - search.nodes)),
    };
    let work = {
        let Search {
            table,
            rule,
            limits,
            stop,
            start,
            root_effort,
            continuation,
            cutoff_history,
            ..
        } = search;
        // The eldest child used exclusive access. Share the hash only while helpers are active.
        let table = table.share();
        thread::scope(|scope| {
            let run = || {
                let mut table = &table;
                let mut search = Search::<_, OPENING_CUTOFFS>::new(
                    *rule,
                    Limits {
                        depth: root.depth,
                        nodes: None,
                        time: limits.time,
                        soft_time: None,
                        root_moves: None,
                    },
                    stop,
                    &mut table,
                );
                search.start = *start;
                search.split_stop = Some(&split.cutoff);
                search.node_budget = split.budget.as_ref();
                search.root_effort = *root_effort;
                search.continuation = continuation.clone();
                search.cutoff_history = *cutoff_history;
                search_siblings(search, root, &remaining, &split)
            };
            let helpers: Vec<_> = (1..threads.min(remaining.len()))
                .filter_map(|_| thread::Builder::new().spawn_scoped(scope, run).ok())
                .collect();
            let mut work = run();
            for helper in helpers {
                let result = helper.join().unwrap();
                work.siblings.extend(result.siblings);
                work.nodes += result.nodes;
                work.seldepth = work.seldepth.max(result.seldepth);
                work.interrupted |= result.interrupted;
            }
            work
        })
    };

    search.nodes += work.nodes;
    search.seldepth = search.seldepth.max(work.seldepth);
    let mut exact = (first_score > alpha).then_some((first_score, 0));
    let mut upper = (first_score, 0);
    let mut skipped = false;
    let mut cutoff = None;
    for sibling in &work.siblings {
        stats.record(sibling.square, sibling.nodes, sibling.score, sibling.alpha);
        match sibling.score {
            None => skipped = true,
            Some(value) if value >= beta => {
                if cutoff.is_none_or(|(_, index)| sibling.index < index) {
                    cutoff = Some((value, sibling.index));
                }
            }
            Some(value) if sibling.pv.is_some() => {
                if exact.is_none_or(|(best, index)| {
                    value > best || (value == best && sibling.index < index)
                }) {
                    exact = Some((value, sibling.index));
                }
            }
            Some(value) => {
                if value > upper.0 || (value == upper.0 && sibling.index < upper.1) {
                    upper = (value, sibling.index);
                }
            }
        }
    }
    if let Some((score, index)) = cutoff {
        return Some((score, Action::Play(remaining[index - 1].square)));
    }
    if let Some((score, index)) = exact.filter(|&(_, index)| index != 0) {
        let best = work
            .siblings
            .into_iter()
            .find(|sibling| sibling.index == index)
            .unwrap();
        let action = Action::Play(best.square);
        search.pv[0].clear();
        search.pv[0].push(action);
        search.pv[0].extend(best.pv.unwrap());
        search.partial_root = Some((score, action));
        return (!work.interrupted).then_some((score, action));
    }
    if work.interrupted {
        return None;
    }
    let (score, index) =
        exact.unwrap_or_else(|| (if skipped { upper.0.max(alpha) } else { upper.0 }, upper.1));
    let square = if index == 0 {
        first.square
    } else {
        remaining[index - 1].square
    };
    Some((score, Action::Play(square)))
}

fn search_siblings<T: SearchTable, const OPENING_CUTOFFS: bool>(
    mut search: Search<'_, T, OPENING_CUTOFFS>,
    root: Root,
    remaining: &[OrderedMove],
    split: &Split,
) -> Work {
    let mut work = Work::default();
    while !split.cutoff.load(Ordering::Relaxed) {
        let offset = split.next.fetch_add(1, Ordering::Relaxed);
        let Some(&mv) = remaining.get(offset) else {
            break;
        };
        let index = offset + 1;
        let alpha = split.alpha.load(Ordering::Relaxed);
        let before = search.nodes;
        let Some(score) = search.root_move(root, mv, index, alpha) else {
            work.interrupted = true;
            break;
        };
        let mut pv = None;
        if let Some(value) = score {
            if value >= root.window[1] {
                split.cutoff.store(true, Ordering::Relaxed);
            } else if value > alpha {
                // Only a completed full-window improvement can raise the shared alpha.
                split.alpha.fetch_max(value, Ordering::Relaxed);
                pv = Some(search.pv[1].clone());
            }
        }
        work.siblings.push(Sibling {
            index,
            square: mv.square,
            nodes: search.nodes - before,
            score,
            alpha,
            pv,
        });
    }
    work.nodes = search.nodes;
    work.seldepth = search.seldepth;
    work
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_search_matches_the_solver_and_reports_a_legal_pv() {
        let board = Board::from_diagram(
            concat!(
                "XXXXXXXX", "XXOXXXXX", "XOOOXXOX", "XXOXXOOX", "XXOXXOOX", "XOXOOOO-", "OX--OOO-",
                "----OOOO"
            ),
            Color::Black,
        )
        .unwrap();
        let depth = (64 - board.count()) as u8;
        assert!(depth >= MIN_SPLIT_DEPTH && board.moves().count_ones() >= 3);
        let expected = crate::solver::solve(board).unwrap().margin;
        let mut final_iteration = None;
        let action = search_with_threads(
            board,
            Color::Black,
            Rule::Othello,
            Limits {
                depth,
                nodes: None,
                time: None,
                soft_time: None,
                root_moves: None,
            },
            &AtomicBool::new(false),
            &mut TranspositionTable::new(1).unwrap(),
            DEFAULT_THREADS,
            |iteration| final_iteration = Some(iteration),
        )
        .unwrap();
        let result = final_iteration.unwrap();
        assert!(result.complete);
        assert_eq!(
            (result.depth, result.score),
            (depth, i32::from(expected) * TERMINAL_UNIT)
        );
        assert_eq!(result.pv.first(), Some(&action));
        let Action::Play(square) = action else {
            panic!("expected a root move");
        };
        assert_eq!(
            -crate::solver::solve(board.play(square)).unwrap().margin,
            expected
        );
        let mut board = board;
        for action in result.pv {
            match action {
                Action::Play(square) => {
                    assert_ne!(board.moves() & square.bit(), 0);
                    board = board.play(square);
                }
                Action::Pass => {
                    assert!(board.can_pass());
                    board = board.passed();
                }
                Action::GameOver => panic!("terminal action in PV"),
            }
        }
    }

    #[test]
    fn siblings_share_the_node_budget_and_account_for_interruption() {
        let board = Board::start();
        let moves = board.moves();
        let previous = squares(moves).next().unwrap();
        let root = Root {
            position: Position::new(board, Color::Black, Rule::Othello),
            moves,
            depth: MIN_SPLIT_DEPTH,
            previous,
            window: [-INF, INF],
        };
        let limits = || Limits {
            depth: root.depth,
            nodes: None,
            time: None,
            soft_time: None,
            root_moves: None,
        };
        let stop = AtomicBool::new(false);
        let mut table = TranspositionTable::default();
        let mut serial = Search::<_>::new(Rule::Othello, limits(), &stop, &mut table);
        serial
            .root_move(root, OrderedMove::unranked(previous), 0, -INF)
            .unwrap();
        let max_nodes = serial.nodes + 8;
        let mut parallel = Search::<_>::new(Rule::Othello, limits(), &stop, &mut table);
        parallel.limits.nodes = Some(max_nodes);
        let mut stats = RootStats::new();
        assert_eq!(
            split_root(&mut parallel, root, &mut stats, DEFAULT_THREADS),
            None
        );
        assert!(stats.effort[previous.index()] > 0);
        assert_eq!(parallel.nodes, max_nodes);
    }
}
