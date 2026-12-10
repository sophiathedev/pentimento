use crate::board::{Board, Square, squares};

pub const MAX_EMPTIES: u32 = 18;
const INF: i8 = 65;
const CORNERS: u64 = 0x8100_0000_0000_0081;
const TABLE_BITS: u32 = 17;
const TABLE_SIZE: usize = 1 << TABLE_BITS;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Action {
    Play(Square),
    Pass,
    GameOver,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Solution {
    pub action: Action,
    pub margin: i8,
    pub nodes: u64,
}

/// Solve Othello from the side to move, using the actual final disc difference.
/// Returns `None` when more than 18 squares are empty.
pub fn solve(board: Board) -> Option<Solution> {
    let empties = empty_squares(board);
    if empties.count_ones() > MAX_EMPTIES {
        return None;
    }
    let mut search = Search {
        table: if empties.count_ones() >= 7 {
            vec![None; TABLE_SIZE]
        } else {
            Vec::new()
        },
        nodes: 0,
    };
    let (margin, action) = search.negamax(board, board.moves(), empties, -INF, INF);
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

struct Search {
    table: Vec<Option<Entry>>,
    nodes: u64,
}

#[derive(Clone, Copy)]
struct Child {
    board: Board,
    moves: u64,
    square: Square,
    order: i16,
}

impl Search {
    fn negamax(
        &mut self,
        board: Board,
        moves: u64,
        empties: u64,
        mut alpha: i8,
        beta: i8,
    ) -> (i8, Action) {
        self.nodes += 1;
        if moves == 0 {
            let passed = board.passed();
            if empties != 0 {
                let replies = passed.moves();
                if replies != 0 {
                    let (margin, _) = self.negamax(passed, replies, empties, -beta, -alpha);
                    return (-margin, Action::Pass);
                }
            }
            return (margin(board), Action::GameOver);
        }

        let first = squares(moves).next().unwrap();
        let remaining = empties.count_ones();
        if remaining == 1 {
            let score = margin(board) + 1 + 2 * board.flips(first).count_ones() as i8;
            return (score, Action::Play(first));
        }

        let slot = (remaining >= 7).then(|| table_slot(board));
        let entry = slot.and_then(|slot| self.table[slot].filter(|hit| hit.board == board));
        if let Some(hit) = entry
            && match hit.bound {
                Bound::Exact => true,
                Bound::Lower => hit.score >= beta,
                Bound::Upper => hit.score <= alpha,
            }
        {
            return (hit.score, Action::Play(hit.best));
        }

        let original_alpha = alpha;
        let mut best = first;
        let mut score = -INF;
        let mut visit = |square: Square, child: Board, replies| {
            let (reply, _) = self.negamax(child, replies, empties ^ square.bit(), -beta, -alpha);
            let value = -reply;
            if value > score {
                score = value;
                best = square;
            }
            alpha = alpha.max(value);
            alpha >= beta
        };

        if remaining >= 6 {
            let odd = odd_quadrants(empties);
            let mut children = [Child {
                board,
                moves,
                square: first,
                order: 0,
            }; MAX_EMPTIES as usize];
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
                if visit(child.square, child.board, child.moves) {
                    break;
                }
            }
        } else {
            for square in squares(moves) {
                let child = board.play(square);
                if visit(square, child, child.moves()) {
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
        (score, Action::Play(best))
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
    const QUADRANTS: [u64; 4] = [
        0x0000_0000_0f0f_0f0f,
        0x0000_0000_f0f0_f0f0,
        0x0f0f_0f0f_0000_0000,
        0xf0f0_f0f0_0000_0000,
    ];
    QUADRANTS.into_iter().fold(0, |odd, quadrant| {
        odd | if (empties & quadrant).count_ones() % 2 != 0 {
            quadrant
        } else {
            0
        }
    })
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
}
