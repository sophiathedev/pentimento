use crate::board::Board;

pub(crate) const CORNERS: u64 = 0x8100_0000_0000_0081;
const A_FILE: u64 = 0x0101_0101_0101_0101;
const H_FILE: u64 = A_FILE << 7;
const FRONTIER_WEIGHT: i32 = 5;
const POTENTIAL_MOBILITY_WEIGHT: i32 = 4;

pub(crate) fn difference(player: u64, opponent: u64) -> i32 {
    player.count_ones() as i32 - opponent.count_ones() as i32
}

fn neighbors(bits: u64) -> u64 {
    let horizontal = ((bits & !H_FILE) << 1) | ((bits & !A_FILE) >> 1);
    let row = bits | horizontal;
    horizontal | (row << 8) | (row >> 8)
}

/// Static score from the side to move. `moves` is that side's legal move mask.
pub fn evaluate(board: Board, moves: u64) -> i32 {
    let (player, opponent) = board.bitboards();
    let occupied = player | opponent;
    let empty = !occupied;
    let mobility = difference(moves, board.passed().moves());
    let potential = difference(empty & neighbors(opponent), empty & neighbors(player));
    let corners = difference(player & CORNERS, opponent & CORNERS);
    let frontier = neighbors(empty);
    let exposed = difference(player & frontier, opponent & frontier);
    let discs = difference(player, opponent);
    let disc_weight = if occupied.count_ones() >= 48 { 4 } else { 0 };
    14 * mobility + POTENTIAL_MOBILITY_WEIGHT * potential + 90 * corners + disc_weight * discs
        - FRONTIER_WEIGHT * exposed
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn potential_mobility_favors_the_side_with_more_distinct_targets() {
        let board = Board::start().play(crate::board::Square::parse("d3").unwrap());
        // White has eight more potential targets and three fewer frontier discs.
        assert_eq!(evaluate(board, board.moves()), 8 * 4 + 3 * 5);
        let board = board.passed();
        assert_eq!(evaluate(board, board.moves()), -(8 * 4 + 3 * 5));
    }
}
