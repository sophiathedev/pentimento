use std::collections::HashMap;

use crate::board::{Board, Square, squares};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    Othello,
    Reversi,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PerftMode {
    /// Count only paths that reach the requested ply.
    ExactPly,
    /// Egaroucid mode 1 counts early game overs and spends a ply on pass.
    Leaves,
    /// Egaroucid mode 2 counts early game overs and spends depth only on placements.
    Placements,
}

type Cache = HashMap<(Board, u32), u64>;
const CACHE_LIMIT: usize = 65_536;

/// Positive depths count paths reaching exactly that ply, including legal Othello passes.
pub fn divide(board: Board, depth: u32, rule: Rule, cached: bool) -> Vec<(Option<Square>, u64)> {
    divide_with_mode(board, depth, rule, cached, PerftMode::ExactPly)
}

/// A `None` move represents a pass or a terminal root counted as a leaf.
pub fn divide_with_mode(
    board: Board,
    depth: u32,
    rule: Rule,
    cached: bool,
    mode: PerftMode,
) -> Vec<(Option<Square>, u64)> {
    assert!(depth > 0);
    assert!(rule == Rule::Othello || mode == PerftMode::ExactPly);
    let mut cache = cached.then(Cache::new);
    let mut count = |child: Board, remaining| {
        if mode == PerftMode::ExactPly && remaining > 2 * (64 - child.count()) {
            return 0;
        }
        match (rule, mode) {
            (Rule::Reversi, _) => count_from::<false, false, true>(child, remaining, &mut cache),
            (Rule::Othello, PerftMode::ExactPly) => {
                count_from::<true, false, true>(child, remaining, &mut cache)
            }
            (Rule::Othello, PerftMode::Leaves) => {
                count_from::<true, true, true>(child, remaining, &mut cache)
            }
            (Rule::Othello, PerftMode::Placements) => {
                count_from::<true, true, false>(child, remaining, &mut cache)
            }
        }
    };
    let moves = board.moves();
    if moves == 0 {
        if rule == Rule::Othello && board.passed().has_moves() {
            let remaining = depth - u32::from(mode != PerftMode::Placements);
            return vec![(None, count(board.passed(), remaining))];
        }
        return if mode == PerftMode::ExactPly {
            Vec::new()
        } else {
            vec![(None, 1)]
        };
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
        let nodes = partner.unwrap_or_else(|| count(board.play(square), depth - 1));
        lines.push((Some(square), nodes));
    }
    lines
}

fn count_from<const OTHELLO: bool, const EARLY_LEAF: bool, const PASS_PLY: bool>(
    board: Board,
    depth: u32,
    cache: &mut Option<Cache>,
) -> u64 {
    match cache {
        Some(cache) => perft::<OTHELLO, EARLY_LEAF, PASS_PLY>(board, depth, cache),
        None => uncached::<OTHELLO, EARLY_LEAF, PASS_PLY>(board, depth),
    }
}

#[inline(always)]
fn leaf<const OTHELLO: bool, const EARLY_LEAF: bool, const PASS_PLY: bool>(board: Board) -> u64 {
    let moves = board.moves();
    if OTHELLO && moves == 0 {
        if PASS_PLY {
            return u64::from(EARLY_LEAF || board.passed().has_moves());
        }
        return u64::from(board.passed().moves().count_ones()).max(u64::from(EARLY_LEAF));
    }
    u64::from(moves.count_ones())
}

fn uncached<const OTHELLO: bool, const EARLY_LEAF: bool, const PASS_PLY: bool>(
    board: Board,
    depth: u32,
) -> u64 {
    if depth == 0 {
        return 1;
    }
    if depth == 1 {
        return leaf::<OTHELLO, EARLY_LEAF, PASS_PLY>(board);
    }

    let moves = board.moves();
    if moves == 0 {
        let passed = board.passed();
        return if OTHELLO && passed.has_moves() {
            uncached::<OTHELLO, EARLY_LEAF, PASS_PLY>(passed, depth - u32::from(PASS_PLY))
        } else {
            u64::from(EARLY_LEAF)
        };
    }
    if depth == 2 {
        return squares(moves)
            .map(|square| leaf::<OTHELLO, EARLY_LEAF, PASS_PLY>(board.play(square)))
            .sum();
    }
    squares(moves)
        .map(|square| uncached::<OTHELLO, EARLY_LEAF, PASS_PLY>(board.play(square), depth - 1))
        .sum()
}

fn perft<const OTHELLO: bool, const EARLY_LEAF: bool, const PASS_PLY: bool>(
    board: Board,
    depth: u32,
    cache: &mut Cache,
) -> u64 {
    if depth < 4 {
        return uncached::<OTHELLO, EARLY_LEAF, PASS_PLY>(board, depth);
    }

    let key = (board.canonical(), depth);
    if let Some(nodes) = cache.get(&key) {
        return *nodes;
    }

    let moves = board.moves();
    let nodes = if moves == 0 {
        let passed = board.passed();
        if OTHELLO && passed.has_moves() {
            perft::<OTHELLO, EARLY_LEAF, PASS_PLY>(passed, depth - u32::from(PASS_PLY), cache)
        } else {
            u64::from(EARLY_LEAF)
        }
    } else {
        squares(moves)
            .map(|square| {
                perft::<OTHELLO, EARLY_LEAF, PASS_PLY>(board.play(square), depth - 1, cache)
            })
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
            assert_eq!(
                uncached::<true, false, true>(Board::start(), depth as u32),
                expected
            );
            assert_eq!(
                perft::<true, false, true>(Board::start(), depth as u32, &mut Cache::new()),
                expected
            );
        }
    }

    #[test]
    fn egaroucid_counts_from_start() {
        let board = Board::start();
        for (mode, depth, expected) in [
            (PerftMode::ExactPly, 10, 24_571_056),
            (PerftMode::Leaves, 10, 24_571_284),
            (PerftMode::Placements, 10, 24_571_420),
        ] {
            for cached in [false, true] {
                let lines = divide_with_mode(board, depth, Rule::Othello, cached, mode);
                assert_eq!(lines.len(), 4);
                for (_, nodes) in lines {
                    assert_eq!(nodes, expected / 4);
                }
            }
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
        for mode in [PerftMode::Leaves, PerftMode::Placements] {
            for cached in [false, true] {
                assert_eq!(
                    divide_with_mode(board, 5, Rule::Othello, cached, mode),
                    [(None, 1)]
                );
                assert_eq!(
                    divide_with_mode(terminal, 5, Rule::Othello, cached, mode),
                    [(None, 1)]
                );
            }
        }

        let two_replies =
            Board::from_diagram(&format!("XO-XXXXX{}XO-XXXXX", "X".repeat(48)), Color::White)
                .unwrap();
        assert_eq!(
            divide_with_mode(two_replies, 1, Rule::Othello, false, PerftMode::Leaves),
            [(None, 1)]
        );
        assert_eq!(
            divide_with_mode(two_replies, 1, Rule::Othello, false, PerftMode::Placements),
            [(None, 2)]
        );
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
                    Rule::Othello => uncached::<true, false, true>(child, 7),
                    Rule::Reversi => uncached::<false, false, true>(child, 7),
                };
                assert_eq!(count, expected);
            }
        }
    }
}
