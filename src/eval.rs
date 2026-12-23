use crate::board::Board;
pub mod patterns;

pub const MODEL_UNITS_PER_DISC: i32 = 8;

/// Round the total model score to whole discs, with symmetric rounding for both sides.
pub fn model_score_in_discs(score: i32) -> i32 {
    let half = MODEL_UNITS_PER_DISC / 2;
    (score + if score < 0 { -half } else { half }) / MODEL_UNITS_PER_DISC
}

pub(crate) const CORNERS: u64 = 0x8100_0000_0000_0081;
const X_SQUARES: u64 = 0x0042_0000_0000_4200;
const A_FILE: u64 = 0x0101_0101_0101_0101;
const H_FILE: u64 = A_FILE << 7;
const FRONTIER_WEIGHT: i32 = 5;
const POTENTIAL_MOBILITY_WEIGHT: i32 = 4;
const X_SQUARE_WEIGHT: i32 = 22;
const CORNER_MOBILITY_WEIGHT: i32 = 28;

pub const BASE_WEIGHTS: [i32; 8] = [
    14,
    CORNER_MOBILITY_WEIGHT,
    POTENTIAL_MOBILITY_WEIGHT,
    90,
    -X_SQUARE_WEIGHT,
    -FRONTIER_WEIGHT,
    4,
    0,
];
mod phase_weights;
pub use phase_weights::PHASE_WEIGHTS;

pub(crate) fn difference(player: u64, opponent: u64) -> i32 {
    player.count_ones() as i32 - opponent.count_ones() as i32
}

pub(crate) fn neighbors(bits: u64) -> u64 {
    let horizontal = ((bits & !H_FILE) << 1) | ((bits & !A_FILE) >> 1);
    let row = bits | horizontal;
    horizontal | (row << 8) | (row >> 8)
}

fn exposed_x_squares(empty: u64) -> u64 {
    let corners = empty & CORNERS;
    ((corners << 9) | (corners << 7) | (corners >> 9) | (corners >> 7)) & X_SQUARES
}

/// Static score in model units from the side to move. `moves` is that side's legal move mask.
pub fn evaluate(board: Board, moves: u64) -> i32 {
    evaluate_with_moves(board, moves, board.passed().moves())
}

#[inline(always)]
pub(crate) fn evaluate_with_moves(board: Board, moves: u64, opponent_moves: u64) -> i32 {
    let empties = 64 - board.count();
    let weights = &PHASE_WEIGHTS[patterns::phase(empties)];
    handcrafted(board, moves, opponent_moves, empties, weights) + patterns::evaluate(board, empties)
}

/// The static score used as the baseline when fitting the pattern tables.
pub fn evaluate_handcrafted(board: Board, moves: u64) -> i32 {
    handcrafted(
        board,
        moves,
        board.passed().moves(),
        64 - board.count(),
        &BASE_WEIGHTS,
    )
}

/// Static feature differences and the fixed pattern term, from the side to move.
pub fn evaluation_terms(board: Board, moves: u64) -> ([i32; 8], i32) {
    let empties = 64 - board.count();
    let (ours, theirs) = feature_masks(board, moves, board.passed().moves(), empties);
    (
        std::array::from_fn(|i| difference(ours[i], theirs[i])),
        patterns::evaluate(board, empties),
    )
}

#[inline]
fn feature_masks(
    board: Board,
    moves: u64,
    opponent_moves: u64,
    empties: u32,
) -> ([u64; 8], [u64; 8]) {
    let (player, opponent) = board.bitboards();
    let empty = !(player | opponent);
    let exposed_x = exposed_x_squares(empty);
    let frontier = neighbors(empty);
    let discs = if empties <= 16 { u64::MAX } else { 0 };
    let ours = [
        moves,
        moves & CORNERS,
        empty & neighbors(opponent),
        player & CORNERS,
        player & exposed_x,
        player & frontier,
        player & discs,
        0,
    ];
    let theirs = [
        opponent_moves,
        opponent_moves & CORNERS,
        empty & neighbors(player),
        opponent & CORNERS,
        opponent & exposed_x,
        opponent & frontier,
        opponent & discs,
        0,
    ];
    (ours, theirs)
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
fn handcrafted(
    board: Board,
    moves: u64,
    opponent_moves: u64,
    empties: u32,
    weights: &[i32; 8],
) -> i32 {
    let (ours, theirs) = feature_masks(board, moves, opponent_moves, empties);
    (0..8)
        .map(|i| difference(ours[i], theirs[i]) * weights[i])
        .sum()
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn handcrafted(
    board: Board,
    moves: u64,
    opponent_moves: u64,
    empties: u32,
    weights: &[i32; 8],
) -> i32 {
    use std::arch::aarch64::*;

    #[inline]
    fn byte_differences(ours: &[u64; 2], theirs: &[u64; 2]) -> int8x16_t {
        // The slices contain both lanes. Each byte difference fits in -8..=8.
        unsafe {
            let ours = vcntq_u8(vreinterpretq_u8_u64(vld1q_u64(ours.as_ptr())));
            let theirs = vcntq_u8(vreinterpretq_u8_u64(vld1q_u64(theirs.as_ptr())));
            vreinterpretq_s8_u8(vsubq_u8(ours, theirs))
        }
    }

    let (ours, theirs) = feature_masks(board, moves, opponent_moves, empties);
    let (ours, _) = ours.as_chunks::<2>();
    let (theirs, _) = theirs.as_chunks::<2>();
    let bytes = |pair| byte_differences(&ours[pair], &theirs[pair]);
    // NEON is enabled and the weight array contains two full vectors.
    unsafe {
        #[cfg(all(target_feature = "dotprod", target_endian = "little"))]
        let (low, high) = {
            let ones = vdupq_n_s8(1);
            let zero = vdupq_n_s32(0);
            let a = vdotq_s32(zero, bytes(0), ones);
            let b = vdotq_s32(zero, bytes(1), ones);
            let c = vdotq_s32(zero, bytes(2), ones);
            let d = vdotq_s32(zero, bytes(3), ones);
            (vpaddq_s32(a, b), vpaddq_s32(c, d))
        };
        #[cfg(not(all(target_feature = "dotprod", target_endian = "little")))]
        let (low, high) = {
            let counts = |pair| vmovn_s64(vpaddlq_s32(vpaddlq_s16(vpaddlq_s8(bytes(pair)))));
            (
                vcombine_s32(counts(0), counts(1)),
                vcombine_s32(counts(2), counts(3)),
            )
        };
        let low = vmulq_s32(low, vld1q_s32(weights.as_ptr()));
        let high = vmulq_s32(high, vld1q_s32(weights[4..].as_ptr()));
        vaddvq_s32(vaddq_s32(low, high))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_model_totals_symmetrically() {
        for (raw, discs) in [(0, 0), (3, 0), (4, 1), (11, 1), (12, 2)] {
            assert_eq!(model_score_in_discs(raw), discs);
            assert_eq!(model_score_in_discs(-raw), -discs);
        }
    }

    #[test]
    fn phase_eval_matches_the_shared_terms() {
        let mut board = Board::start();
        for _ in 0..48 {
            let moves = board.moves();
            let empties = 64 - board.count();
            let weights = PHASE_WEIGHTS[patterns::phase(empties)];
            let (terms, pattern) = evaluation_terms(board, moves);
            let expected = terms
                .into_iter()
                .zip(weights)
                .map(|(a, b)| a * b)
                .sum::<i32>();
            assert_eq!(evaluate(board, moves), expected + pattern);
            assert_eq!(
                evaluate(board, moves),
                -evaluate(board.passed(), board.passed().moves())
            );
            if let Some(square) = crate::board::squares(moves).next() {
                board = board.play(square);
            } else if board.can_pass() {
                board = board.passed();
            } else {
                break;
            }
        }
    }

    #[test]
    fn frontier_adjacency_covers_all_directions_without_wrapping() {
        for source in 0u32..64 {
            let mut expected = 0;
            for target in 0u32..64 {
                let file_distance = (source % 8).abs_diff(target % 8);
                let rank_distance = (source / 8).abs_diff(target / 8);
                if file_distance.max(rank_distance) == 1 {
                    expected |= 1u64 << target;
                }
            }
            assert_eq!(neighbors(1u64 << source), expected);
        }
    }

    #[test]
    fn legal_corner_breaks_a_tie_in_mobility() {
        let diagram = format!("-OX{}", "-".repeat(61));
        let black = Board::from_diagram(&diagram, crate::board::Color::Black).unwrap();
        let white = black.passed();
        assert_eq!(black.moves().count_ones(), 1);
        assert_eq!(white.moves().count_ones(), 1);
        assert_eq!(black.moves() & CORNERS, black.moves());
        assert_eq!(white.moves() & CORNERS, 0);
        assert_eq!(
            evaluate_handcrafted(black, black.moves()),
            CORNER_MOBILITY_WEIGHT
        );
        assert_eq!(
            evaluate_handcrafted(white, white.moves()),
            -CORNER_MOBILITY_WEIGHT
        );
    }

    #[test]
    fn potential_mobility_favors_the_side_with_more_distinct_targets() {
        let board = Board::start().play(crate::board::Square::parse("d3").unwrap());
        // White has eight more potential targets and three fewer frontier discs.
        assert_eq!(evaluate_handcrafted(board, board.moves()), 8 * 4 + 3 * 5);
        let board = board.passed();
        assert_eq!(evaluate_handcrafted(board, board.moves()), -(8 * 4 + 3 * 5));
    }

    #[test]
    fn x_square_is_exposed_only_while_its_corner_is_empty() {
        for (corner, x_square) in [(0, 9), (7, 14), (56, 49), (63, 54)] {
            assert_eq!(exposed_x_squares(1 << corner), 1 << x_square);
            assert_eq!(
                exposed_x_squares(!(1 << corner)),
                X_SQUARES ^ (1 << x_square)
            );
        }
        assert_eq!(exposed_x_squares(!CORNERS), 0);
    }
}
