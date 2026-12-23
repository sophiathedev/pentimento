use std::fmt;
use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use pentimento::board::{Action, Board, Color, Square};
use pentimento::perft::Rule;
use pentimento::search::{self, Limits};
use pentimento::solver;
use pentimento::tt::TranspositionTable;

pub struct Go {
    pub limits: Limits,
    pub infinite: bool,
}

pub enum Job {
    Exact,
    Negamax(Go),
}

pub fn plan(args: &[&str], board: Board, side: Color, rule: Rule) -> Result<Job, String> {
    if rule == Rule::Othello && 64 - board.count() <= solver::MAX_EMPTIES {
        return Ok(Job::Exact);
    }
    parse(args, board, side).map(Job::Negamax)
}

fn timed_solver_budget(board: Board, rule: Rule, limits: &Limits) -> Option<Duration> {
    let empties = 64 - board.count();
    if rule != Rule::Othello
        || u32::from(limits.depth) < empties
        || limits.nodes.is_some()
        || limits.root_moves.is_some()
    {
        return None;
    }
    let budget = match empties {
        solver::TIMED_MAX_EMPTIES => limits.soft_time? / 2,
        solver::SELECTIVE_MAX_EMPTIES => limits.soft_time.or(limits.time)? / 4,
        _ => return None,
    };
    (budget >= Duration::from_millis(20)).then_some(budget)
}

const OPTIONS: [&str; 10] = [
    "depth",
    "nodes",
    "movetime",
    "wtime",
    "btime",
    "winc",
    "binc",
    "movestogo",
    "moves",
    "searchmoves",
];

pub fn parse(args: &[&str], board: Board, side: Color) -> Result<Go, String> {
    let mut args = args.iter().copied().peekable();
    let mut depth = None;
    let mut nodes = None;
    let mut movetime = None;
    let mut wtime = None;
    let mut btime = None;
    let mut winc = None;
    let mut binc = None;
    let mut movestogo = None;
    let mut infinite = false;
    let mut root_moves = None;

    while let Some(option) = args.next() {
        match option {
            "infinite" => infinite = true,
            "moves" | "searchmoves" => {
                let legal = board.moves();
                let mut mask = 0;
                while let Some(&token) = args.peek() {
                    if token == "infinite" || OPTIONS.contains(&token) {
                        break;
                    }
                    args.next();
                    let square = Square::parse(token)
                        .filter(|square| square.bit() & legal != 0)
                        .ok_or_else(|| format!("illegal root move '{token}'"))?;
                    mask |= square.bit();
                }
                if mask == 0 {
                    return Err(format!("'{option}' requires at least one legal square"));
                }
                root_moves = Some(root_moves.unwrap_or(0) | mask);
            }
            option if OPTIONS.contains(&option) => {
                let number = args
                    .next()
                    .and_then(|value| value.parse::<u64>().ok())
                    .ok_or_else(|| format!("'{option}' requires a non-negative integer"))?;
                match option {
                    "depth" if (1..=64).contains(&number) => depth = Some(number as u8),
                    "depth" => return Err("'depth' must be between 1 and 64".into()),
                    "nodes" => nodes = Some(number),
                    "movetime" => movetime = Some(number),
                    "wtime" => wtime = Some(number),
                    "btime" => btime = Some(number),
                    "winc" => winc = Some(number),
                    "binc" => binc = Some(number),
                    "movestogo" if number != 0 => movestogo = Some(number),
                    "movestogo" => return Err("'movestogo' must be positive".into()),
                    _ => unreachable!(),
                }
            }
            _ => return Err(format!("unknown go option '{option}'")),
        }
    }

    let (clock, increment) = match side {
        Color::White => (wtime, winc),
        Color::Black => (btime, binc),
    };
    let clock_options = wtime.is_some()
        || btime.is_some()
        || winc.is_some()
        || binc.is_some()
        || movestogo.is_some();
    if infinite && (clock_options || depth.is_some() || nodes.is_some() || movetime.is_some()) {
        return Err("'infinite' cannot be combined with search limits".into());
    }
    if clock_options && clock.is_none() {
        return Err("clock search requires the side-to-move clock".into());
    }

    let clock_budget = clock.map(|clock| {
        let remaining =
            movestogo.unwrap_or_else(|| u64::from((64 - board.count()).div_ceil(2).max(1)));
        let increment = increment.unwrap_or(0);
        let available = clock - (clock / 10).min(25);
        let soft = (clock / remaining)
            .saturating_add(increment - increment / 4)
            .min(available);
        let hard = soft.saturating_mul(2).min((clock / 4).max(soft));
        (soft, hard)
    });
    let (soft_time, time) = match (movetime, clock_budget) {
        (Some(fixed), clock) => (None, Some(clock.map_or(fixed, |(soft, _)| fixed.min(soft)))),
        (None, Some((soft, hard))) => (Some(soft), Some(hard)),
        (None, None) => (None, None),
    };
    let limited = infinite || nodes.is_some() || time.is_some();
    Ok(Go {
        limits: Limits {
            depth: depth.unwrap_or(if limited { 64 } else { 6 }),
            nodes,
            time: time.map(Duration::from_millis),
            soft_time: soft_time.map(Duration::from_millis),
            root_moves,
        },
        infinite,
    })
}

pub struct Worker {
    control: Arc<Control>,
    thread: JoinHandle<Option<TranspositionTable>>,
    exact: bool,
}

#[derive(Default)]
struct Control {
    stop: AtomicBool,
    discard: AtomicBool,
}

impl Worker {
    pub fn start(
        board: Board,
        side: Color,
        rule: Rule,
        job: Job,
        hash_mib: usize,
        threads: usize,
        mut table: Option<TranspositionTable>,
    ) -> io::Result<Self> {
        let start = Instant::now();
        let control = Arc::new(Control::default());
        let run = Arc::clone(&control);
        let exact = matches!(job, Job::Exact);
        let thread = thread::Builder::new()
            .name("search".into())
            .spawn(move || {
                let action = match job {
                    Job::Exact => run.exact(board),
                    Job::Negamax(go) => 'search: {
                        if let Some(action) = run.timed_exact(board, rule, &go.limits, start) {
                            break 'search Some(action);
                        }
                        let table = table.get_or_insert_with(|| {
                            TranspositionTable::new(hash_mib).unwrap_or_else(|_| {
                                run.emit(format_args!(
                                    "info string could not allocate Hash {hash_mib} MiB"
                                ));
                                TranspositionTable::default()
                            })
                        });
                        let mut limits = go.limits;
                        let setup_time = start.elapsed();
                        limits.time = limits.time.map(|time| time.saturating_sub(setup_time));
                        limits.soft_time =
                            limits.soft_time.map(|time| time.saturating_sub(setup_time));
                        let action = search::search_with_threads(
                            board,
                            side,
                            rule,
                            limits,
                            &run.stop,
                            table,
                            threads,
                            |info| {
                                if !info.complete {
                                    run.emit(format_args!(
                                        "info string verified root move {} at depth {}@{} score cp {}",
                                        action_text(info.action),
                                        info.depth,
                                        info.selectivity,
                                        search::score_in_discs(info.score)
                                    ));
                                    return;
                                }
                                run.progress(
                                    (u32::from(info.depth), info.selectivity),
                                    info.score,
                                    info.nodes,
                                    start.elapsed(),
                                    info.hashfull,
                                    &info.pv,
                                );
                            },
                        );
                        if go.infinite {
                            while !run.stop.load(Ordering::Acquire) {
                                thread::park();
                            }
                        }
                        action
                    }
                };
                if let Some(action) = action {
                    run.emit(format_args!("bestmove {}", action_text(action)));
                }
                table
            })?;
        Ok(Self {
            control,
            thread,
            exact,
        })
    }

    pub fn is_exact(&self) -> bool {
        self.exact
    }

    pub fn finish(self, publish: bool) -> Option<TranspositionTable> {
        if !publish {
            self.control.discard.store(true, Ordering::Release);
        }
        self.control.stop.store(true, Ordering::Release);
        self.thread.thread().unpark();
        self.thread.join().ok().flatten()
    }
}

impl Control {
    fn exact(&self, board: Board) -> Option<Action> {
        let start = Instant::now();
        let solution = solver::solve(board)?;
        Some(self.report_exact(board, solution, start.elapsed()))
    }

    fn timed_exact(
        &self,
        board: Board,
        rule: Rule,
        limits: &Limits,
        start: Instant,
    ) -> Option<Action> {
        let deadline = start.checked_add(timed_solver_budget(board, rule, limits)?)?;
        let solution = if 64 - board.count() == solver::SELECTIVE_MAX_EMPTIES {
            self.emit(format_args!(
                "info string selective endgame, then exact proof"
            ));
            solver::solve_staged_until(board, deadline, &self.stop)?
        } else {
            solver::solve_until(board, deadline, &self.stop)?
        };
        Some(self.report_exact(board, solution, start.elapsed()))
    }

    fn report_exact(&self, board: Board, solution: solver::Solution, elapsed: Duration) -> Action {
        let nodes = solution.nodes;
        let margin = solution.margin;
        let seconds = elapsed.as_secs_f64();
        let pv = [solution.action];
        let depth = 64 - board.count();
        self.progress(
            (depth, search::Selectivity::Exact),
            i32::from(margin) * search::TERMINAL_UNIT,
            nodes,
            elapsed,
            0,
            if solution.action == Action::GameOver {
                &[]
            } else {
                &pv
            },
        );
        self.emit(format_args!(
            "info string exact margin {margin:+} nodes {nodes} time {seconds:.6} s"
        ));
        solution.action
    }

    fn progress(
        &self,
        (depth, selectivity): (u32, search::Selectivity),
        score: i32,
        nodes: u64,
        elapsed: Duration,
        hashfull: usize,
        pv: &[Action],
    ) {
        let time = elapsed.as_millis();
        let score = search::score_in_discs(score);
        let nps = (u128::from(nodes) * 1_000_000_000)
            .checked_div(elapsed.as_nanos())
            .unwrap_or(0);
        let mut line = String::new();
        if !pv.is_empty() {
            line.push_str(" pv");
            use std::fmt::Write as _;
            for &action in pv {
                let _ = write!(line, " {}", action_text(action));
            }
        }
        self.emit(format_args!(
            "info depth {depth} selectivity {depth}@{selectivity} score cp {score} nodes {nodes} nps {nps} hashfull {hashfull} time {time}{line}"
        ));
    }

    fn emit(&self, args: fmt::Arguments<'_>) {
        let mut out = io::stdout().lock();
        if !self.discard.load(Ordering::Acquire)
            && writeln!(out, "{args}").and_then(|()| out.flush()).is_err()
        {
            self.stop.store(true, Ordering::Release);
        }
    }
}

pub fn action_text(action: Action) -> impl fmt::Display {
    struct Text(Action);
    impl fmt::Display for Text {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self.0 {
                Action::Play(square) => write!(f, "{square}"),
                Action::Pass => f.write_str("pass"),
                Action::GameOver => f.write_str("0000"),
            }
        }
    }
    Text(action)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_side_clock_and_combined_go_limits() {
        let args = [
            "searchmoves",
            "d3",
            "E6",
            "depth",
            "4",
            "wtime",
            "1000",
            "btime",
            "3000",
            "winc",
            "10",
            "binc",
            "200",
            "movestogo",
            "5",
            "movetime",
            "700",
        ];
        let black = parse(&args, Board::start(), Color::Black).unwrap().limits;
        let white = parse(&args, Board::start(), Color::White).unwrap().limits;
        assert_eq!(black.depth, 4);
        assert_eq!(black.time, Some(Duration::from_millis(700)));
        assert_eq!(white.time, Some(Duration::from_millis(208)));
        assert_eq!((black.soft_time, white.soft_time), (None, None));
        assert_eq!(black.root_moves, Some((1 << 19) | (1 << 44)));
        for invalid in [
            &["moves", "a1"][..],
            &["depth", "0"],
            &["movestogo", "0"],
            &["infinite", "depth", "2"],
        ] {
            assert!(parse(invalid, Board::start(), Color::Black).is_err());
        }
    }

    #[test]
    fn fischer_clock_sets_soft_and_hard_limits() {
        let start = Board::start();
        for (clock, soft, hard) in [("8000", 326, 652), ("100", 63, 63), ("0", 0, 0)] {
            let go = parse(&["btime", clock, "binc", "80"], start, Color::Black).unwrap();
            assert_eq!(go.limits.soft_time, Some(Duration::from_millis(soft)));
            assert_eq!(go.limits.time, Some(Duration::from_millis(hard)));
        }
    }

    #[test]
    fn exact_job_takes_precedence_at_the_solver_threshold() {
        let at = format!(
            "{}{}",
            "X".repeat((64 - solver::MAX_EMPTIES) as usize),
            "-".repeat(solver::MAX_EMPTIES as usize)
        );
        let above = at.replacen('X', "-", 1);
        let at = Board::from_diagram(&at, Color::Black).unwrap();
        let above = Board::from_diagram(&above, Color::Black).unwrap();
        let args = ["depth", "1", "movetime", "0", "nodes", "0"];

        assert!(matches!(
            plan(&args, at, Color::Black, Rule::Othello),
            Ok(Job::Exact)
        ));
        for (board, rule) in [(above, Rule::Othello), (at, Rule::Reversi)] {
            let Job::Negamax(go) = plan(&args, board, Color::Black, rule).unwrap() else {
                panic!("expected negamax");
            };
            assert_eq!(go.limits.depth, 1);
            assert_eq!(go.limits.time, Some(Duration::ZERO));
            assert_eq!(go.limits.nodes, Some(0));
        }
    }

    #[test]
    fn earlier_solver_respects_search_limits() {
        let board = Board::from_diagram(
            "-O-X-O----XXOO-XOXOOOOXXOXXXOXXXOOXXOXXXOOOOXXXX---XOX----X-O---",
            Color::White,
        )
        .unwrap();
        let clock = ["wtime", "2000", "winc", "80"];
        let go = parse(&clock, board, Color::White).unwrap();
        assert_eq!(
            timed_solver_budget(board, Rule::Othello, &go.limits),
            Some(Duration::from_millis(130))
        );
        assert!(timed_solver_budget(board, Rule::Reversi, &go.limits).is_none());
        for limits in [
            &["depth", "18"][..],
            &["nodes", "500"],
            &["movetime", "100"],
            &["searchmoves", "g7"],
        ] {
            let args = [clock.as_slice(), limits].concat();
            let go = parse(&args, board, Color::White).unwrap();
            assert!(timed_solver_budget(board, Rule::Othello, &go.limits).is_none());
        }
    }

    #[test]
    fn selective_endgame_has_a_bounded_clock_share() {
        let diagram = format!("{}{}", "X".repeat(44), "-".repeat(20));
        let board = Board::from_diagram(&diagram, Color::Black).unwrap();
        for (args, expected) in [
            (&["btime", "2000", "binc", "80"][..], Some(65)),
            (&["movetime", "320"], Some(80)),
            (&["movetime", "79"], None),
            (&["movetime", "320", "depth", "19"], None),
            (&["movetime", "320", "nodes", "100"], None),
            (&["infinite"], None),
        ] {
            let go = parse(args, board, Color::Black).unwrap();
            assert_eq!(
                timed_solver_budget(board, Rule::Othello, &go.limits),
                expected.map(Duration::from_millis),
            );
        }
    }
}
