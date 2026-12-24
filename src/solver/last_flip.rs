use crate::board::Square;

const A_FILE: u64 = 0x0101_0101_0101_0101;

static COUNTS: [[i8; 256]; 8] = {
    let mut counts = [[0; 256]; 8];
    let mut origin = 0;
    while origin < 8 {
        let mut ours = 0usize;
        while ours < 256 {
            let left = ours & ((1 << origin) - 1);
            let right = ours >> (origin + 1);
            if left != 0 {
                counts[origin][ours] = (origin - left.ilog2() as usize - 1) as i8;
            }
            if right != 0 {
                counts[origin][ours] += right.trailing_zeros() as i8;
            }
            ours += 1;
        }
        origin += 1;
    }
    counts
};

static DIAGONALS: [[u64; 2]; 64] = {
    let mut masks = [[0; 2]; 64];
    let mut square = 0;
    while square < 64 {
        let row = square / 8;
        let file = square % 8;
        let mut other = 0;
        while other < 64 {
            let r = other / 8;
            let f = other % 8;
            if r + file == row + f {
                masks[square][0] |= 1 << other;
            }
            if r + f == row + file {
                masks[square][1] |= 1 << other;
            }
            other += 1;
        }
        square += 1;
    }
    masks
};

/// The target is the only empty square, so every intervening disc belongs to the opponent.
#[inline]
pub(super) fn count(player: u64, square: Square) -> i8 {
    let index = square.index();
    let file = index % 8;
    let rank = index / 8;
    let row = (player >> (rank * 8)) as u8;
    let col = ((player >> file & A_FILE).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8;
    let [diagonal, antidiagonal] = DIAGONALS[index];
    // Each diagonal has at most one square per file, so folding ranks yields its file bits.
    let diag = |mask: u64| ((player & mask).wrapping_mul(A_FILE) >> 56) as usize;
    COUNTS[file][usize::from(row)]
        + COUNTS[rank][usize::from(col)]
        + COUNTS[file][diag(diagonal)]
        + COUNTS[file][diag(antidiagonal)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Board, Color};

    #[test]
    fn last_flip_lookup_matches_the_general_generator() {
        let mut player = 0x0123_4567_89ab_cdefu64;
        for i in 0..64 {
            let square = Square::from_index(i);
            for _ in 0..128 {
                player ^= player << 13;
                player ^= player >> 7;
                player ^= player << 17;
                let own = player & !square.bit();
                let other = !(own | square.bit());
                let diagram: [u8; 64] = std::array::from_fn(|index| {
                    let bit = 1 << index;
                    if own & bit != 0 {
                        b'X'
                    } else if other & bit != 0 {
                        b'O'
                    } else {
                        b'-'
                    }
                });
                let board =
                    Board::from_diagram(std::str::from_utf8(&diagram).unwrap(), Color::Black)
                        .unwrap();
                assert_eq!(count(own, square), board.flips(square).count_ones() as i8);
                assert_eq!(
                    count(other, square),
                    board.passed().flips(square).count_ones() as i8
                );
            }
        }
    }
}
