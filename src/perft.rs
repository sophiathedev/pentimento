use std::collections::HashMap;

use crate::board::{Board, Square, squares};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    Othello,
    Reversi,
}

type Cache = HashMap<(Board, u32), u64>;
const CACHE_LIMIT: usize = 65_536;

/// Positive depths count paths reaching exactly that ply, including legal Othello passes.
pub fn divide(board: Board, depth: u32, rule: Rule, cached: bool) -> Vec<(Option<Square>, u64)> {
    assert!(depth > 0);
    let mut cache = cached.then(Cache::new);
    let mut count = |child: Board| {
        let remaining = depth - 1;
        if remaining > 2 * (64 - child.count()) {
            return 0;
        }
        match (&mut cache, rule) {
            (Some(cache), rule) => perft(child, remaining, rule, cache),
            (None, Rule::Othello) => uncached::<true>(child, remaining),
            (None, Rule::Reversi) => uncached::<false>(child, remaining),
        }
    };
    let moves = board.moves();
    if moves == 0 && rule == Rule::Othello && board.passed().has_moves() {
        return vec![(None, count(board.passed()))];
    }
    let mut stabilizers = 0u8;
    if depth > 1 && moves.count_ones() > 1 {
        for symmetry in 1..8 {
            if board.symmetry(symmetry) == board {
                stabilizers |= 1 << symmetry;
            }
        }
    }

    // Root moves in the same orbit have identical subtrees. Keep every divide line.
    let mut lines = Vec::with_capacity(moves.count_ones() as usize);
    for square in squares(moves) {
        let mut partner = None;
        let mut remaining = stabilizers;
        while remaining != 0 {
            let symmetry = remaining.trailing_zeros() as u8;
            let symmetric_square = square.symmetry(symmetry);
            if let Some(&(_, nodes)) = lines.iter().find(|&&(s, _)| s == Some(symmetric_square)) {
                partner = Some(nodes);
                break;
            }
            remaining &= remaining - 1;
        }
        let nodes = partner.unwrap_or_else(|| count(board.play(square)));
        lines.push((Some(square), nodes));
    }
    lines
}

#[inline(always)]
fn leaf<const OTHELLO: bool>(board: Board) -> u64 {
    let moves = board.moves();
    if OTHELLO && moves == 0 {
        return u64::from(board.passed().has_moves());
    }
    u64::from(moves.count_ones())
}

fn uncached<const OTHELLO: bool>(board: Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    if depth == 1 {
        return leaf::<OTHELLO>(board);
    }

    let moves = board.moves();
    if moves == 0 {
        let passed = board.passed();
        return if OTHELLO && passed.has_moves() {
            uncached::<OTHELLO>(passed, depth - 1)
        } else {
            0
        };
    }
    if depth == 2 {
        return squares(moves)
            .map(|square| leaf::<OTHELLO>(board.play(square)))
            .sum();
    }
    squares(moves)
        .map(|square| uncached::<OTHELLO>(board.play(square), depth - 1))
        .sum()
}

fn perft(board: Board, depth: u32, rule: Rule, cache: &mut Cache) -> u64 {
    if depth < 4 {
        return match rule {
            Rule::Othello => uncached::<true>(board, depth),
            Rule::Reversi => uncached::<false>(board, depth),
        };
    }

    let key = (board.canonical(), depth);
    if let Some(nodes) = cache.get(&key) {
        return *nodes;
    }

    let moves = board.moves();
    let nodes = if moves == 0 {
        let passed = board.passed();
        if rule == Rule::Othello && passed.has_moves() {
            perft(passed, depth - 1, rule, cache)
        } else {
            0
        }
    } else {
        squares(moves)
            .map(|square| perft(board.play(square), depth - 1, rule, cache))
            .sum()
    };

    if cache.len() < CACHE_LIMIT {
        cache.insert(key, nodes);
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Color;

    #[test]
    fn islay_perft_counts() {
        for (depth, expected) in [1, 4, 12, 56, 244, 1396, 8200, 55092, 390216]
            .into_iter()
            .enumerate()
        {
            assert_eq!(uncached::<true>(Board::start(), depth as u32), expected);
            assert_eq!(
                perft(
                    Board::start(),
                    depth as u32,
                    Rule::Othello,
                    &mut Cache::new()
                ),
                expected
            );
        }
    }

    #[test]
    fn passes_and_game_over() {
        let diagram = format!("XO-{}", "X".repeat(61));
        let board = Board::from_diagram(&diagram, Color::White).unwrap();
        assert_eq!(divide(board, 1, Rule::Othello, false), [(None, 1)]);
        assert_eq!(divide(board, 2, Rule::Othello, false), [(None, 1)]);
        assert_eq!(divide(board, 3, Rule::Othello, false), [(None, 0)]);
        assert!(divide(board, 1, Rule::Reversi, false).is_empty());
        let terminal = Board::from_diagram(&"X".repeat(64), Color::Black).unwrap();
        assert!(divide(terminal, 1, Rule::Othello, true).is_empty());
    }

    #[test]
    fn root_symmetry_preserves_each_divide_line() {
        let board = Board::start();
        for rule in [Rule::Othello, Rule::Reversi] {
            let result = divide(board, 8, rule, false);
            assert_eq!(result.len(), 4);
            for (square, count) in result {
                let child = board.play(square.unwrap());
                let expected = match rule {
                    Rule::Othello => uncached::<true>(child, 7),
                    Rule::Reversi => uncached::<false>(child, 7),
                };
                assert_eq!(count, expected);
            }
        }
    }
}
