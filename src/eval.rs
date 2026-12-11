use crate::board::Board;

pub(crate) const CORNERS: u64 = 0x8100_0000_0000_0081;

pub(crate) fn difference(player: u64, opponent: u64) -> i32 {
    player.count_ones() as i32 - opponent.count_ones() as i32
}

/// Static score from the side to move. `moves` is that side's legal move mask.
pub fn evaluate(board: Board, moves: u64) -> i32 {
    let (player, opponent) = board.bitboards();
    let mobility = difference(moves, board.passed().moves());
    let corners = difference(player & CORNERS, opponent & CORNERS);
    let discs = difference(player, opponent);
    let disc_weight = if (player | opponent).count_ones() >= 48 {
        4
    } else {
        0
    };
    14 * mobility + 90 * corners + disc_weight * discs
}
