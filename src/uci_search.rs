use std::fmt;
use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use kiloman::board::{Action, Board, Color, Square};
use kiloman::perft::Rule;
use kiloman::search::{self, Limits};
use kiloman::solver;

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
        let reserve = (clock / 10).min(25);
        (clock / remaining)
            .saturating_add(increment - increment / 4)
            .min(clock - reserve)
    });
    let time = movetime
        .into_iter()
        .chain(clock_budget)
        .min()
        .map(Duration::from_millis);
    let limited = infinite || nodes.is_some() || time.is_some();
    Ok(Go {
        limits: Limits {
            depth: depth.unwrap_or(if limited { 64 } else { 6 }),
            nodes,
            time,
            root_moves,
        },
        infinite,
    })
}

pub struct Worker {
    control: Arc<Control>,
    thread: JoinHandle<()>,
    exact: bool,
}

#[derive(Default)]
struct Control {
    stop: AtomicBool,
    discard: AtomicBool,
}

impl Worker {
    pub fn start(board: Board, rule: Rule, job: Job) -> io::Result<Self> {
        let control = Arc::new(Control::default());
        let run = Arc::clone(&control);
        let exact = matches!(job, Job::Exact);
        let thread = thread::Builder::new()
            .name("search".into())
            .spawn(move || {
                let action = match job {
                    Job::Exact => run.exact(board),
                    Job::Negamax(go) => {
                        let action = search::search(board, rule, go.limits, &run.stop, |info| {
                            run.progress(
                                info.depth.into(),
                                info.score,
                                info.nodes,
                                info.time,
                                info.action,
                            );
                        });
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

    pub fn finish(self, publish: bool) {
        if !publish {
            self.control.discard.store(true, Ordering::Release);
        }
        self.control.stop.store(true, Ordering::Release);
        self.thread.thread().unpark();
        let _ = self.thread.join();
    }
}

impl Control {
    fn exact(&self, board: Board) -> Option<Action> {
        let start = Instant::now();
        let solution = solver::solve(board)?;
        let elapsed = start.elapsed();
        let nodes = solution.nodes;
        let margin = solution.margin;
        let seconds = elapsed.as_secs_f64();
        self.progress(
            64 - board.count(),
            i32::from(margin) * search::TERMINAL_UNIT,
            nodes,
            elapsed,
            solution.action,
        );
        self.emit(format_args!(
            "info string exact margin {margin:+} nodes {nodes} time {seconds:.6} s"
        ));
        Some(solution.action)
    }

    fn progress(&self, depth: u32, score: i32, nodes: u64, elapsed: Duration, action: Action) {
        let time = elapsed.as_millis();
        let action = action_text(action);
        self.emit(format_args!(
            "info depth {depth} score cp {score} nodes {nodes} time {time} pv {action}"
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
}
