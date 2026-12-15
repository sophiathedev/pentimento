use crate::board::Board;

pub const PHASES: usize = 4;
pub const STATES: usize = 3usize.pow(8);
pub const WEIGHTS_PER_PHASE: usize = 2 * STATES;
// Signed byte tables from fit_patterns 20000 15213 8, ordered by phase, family and ternary ID.
const WEIGHTS: &[u8; PHASES * WEIGHTS_PER_PHASE] = include_bytes!("patterns.bin");

const TRITS: [u16; 256] = {
    let mut codes = [0; 256];
    let mut mask = 1;
    while mask < codes.len() {
        codes[mask] = 3 * codes[mask >> 1] + (mask & 1) as u16;
        mask += 1;
    }
    codes
};

const NIBBLE_STATES: u64 = 3u64.pow(4);
const FIELD_BITS: u32 = 13;
const FIELD_MASK: u64 = (1 << FIELD_BITS) - 1;
const ROW_TRITS: [u64; 256] = {
    let mut codes = [0; 256];
    let mut bits = 0;
    while bits < codes.len() {
        let row = TRITS[bits] as u64;
        let left = TRITS[bits & 15] as u64;
        let right = TRITS[(bits as u8).reverse_bits() as usize & 15] as u64;
        codes[bits] = row | (left << FIELD_BITS) | (right << (2 * FIELD_BITS));
        bits += 1;
    }
    codes
};

pub const fn phase(empties: u32) -> usize {
    if empties >= 48 {
        PHASES - 1
    } else {
        (empties / 16) as usize
    }
}

fn bands(bits: u64, transposed: u64) -> [u16; 4] {
    [
        bits as u16,
        ((bits >> 48) as u16).swap_bytes(),
        transposed as u16,
        ((transposed >> 48) as u16).swap_bytes(),
    ]
}

fn left_corner(rows: u16) -> u8 {
    ((rows & 0x000f) | ((rows >> 4) & 0x00f0)) as u8
}

fn right_corner(rows: u16) -> u8 {
    left_corner(rows.reverse_bits().swap_bytes())
}

fn encode(player: u8, opponent: u8) -> u16 {
    TRITS[usize::from(player)] + 2 * TRITS[usize::from(opponent)]
}

/// Raw indices into two shared families, with four edges followed by eight oriented corners.
#[inline]
pub fn indices(board: Board) -> [u16; 12] {
    let (player, opponent) = board.bitboards();
    let (player_t, opponent_t) = board.symmetry(4).bitboards();
    let player = bands(player, player_t);
    let opponent = bands(opponent, opponent_t);
    let mut indices = [0; 12];
    for edge in 0..4 {
        let (p, o) = (player[edge], opponent[edge]);
        indices[edge] = encode(p as u8, o as u8);
        indices[4 + 2 * edge] = STATES as u16 + encode(left_corner(p), left_corner(o));
        indices[5 + 2 * edge] = STATES as u16 + encode(right_corner(p), right_corner(o));
    }
    indices
}

pub(super) fn evaluate(board: Board, empties: u32) -> i32 {
    let phase = phase(empties);
    let weights = &WEIGHTS[phase * WEIGHTS_PER_PHASE..(phase + 1) * WEIGHTS_PER_PHASE];
    let (player, opponent) = board.bitboards();
    band_score(weights, player as u16, opponent as u16)
        + band_score(
            weights,
            ((player >> 48) as u16).swap_bytes(),
            ((opponent >> 48) as u16).swap_bytes(),
        )
        + band_score(weights, files::<0, 1>(player), files::<0, 1>(opponent))
        + band_score(weights, files::<7, 6>(player), files::<7, 6>(opponent))
}

fn files<const OUTER: u32, const INNER: u32>(bits: u64) -> u16 {
    fn file<const SHIFT: u32>(bits: u64) -> u8 {
        const A_FILE: u64 = 0x0101_0101_0101_0101;
        // Move the eight rank bits into adjacent positions in the most significant byte.
        (((bits >> SHIFT) & A_FILE).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
    }
    u16::from_le_bytes([file::<OUTER>(bits), file::<INNER>(bits)])
}

fn row_trits(player: u8, opponent: u8) -> u64 {
    ROW_TRITS[usize::from(player)] + 2 * ROW_TRITS[usize::from(opponent)]
}

#[inline]
fn band_score(weights: &[u8], player: u16, opponent: u16) -> i32 {
    if player | opponent == 0 {
        return 0;
    }
    let near = row_trits(player as u8, opponent as u8);
    let far = row_trits((player >> 8) as u8, (opponent >> 8) as u8);
    // Each 13-bit field can hold an eight-cell ternary code without carrying.
    let corners = (near >> FIELD_BITS) + NIBBLE_STATES * (far >> FIELD_BITS);
    let edge = (near & FIELD_MASK) as usize;
    let left = (corners & FIELD_MASK) as usize;
    let right = (corners >> FIELD_BITS) as usize;
    i32::from(weights[edge] as i8)
        + i32::from(weights[STATES + left] as i8)
        + i32::from(weights[STATES + right] as i8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Color;

    #[test]
    fn packed_scores_match_the_training_indices() {
        let mut random = 15213u64;
        for _ in 0..16 {
            let mut board = Board::start();
            loop {
                let empties = 64 - board.count();
                let offset = phase(empties) * WEIGHTS_PER_PHASE;
                let reference: i32 = indices(board)
                    .into_iter()
                    .map(|index| i32::from(WEIGHTS[offset + usize::from(index)] as i8))
                    .sum();
                assert_eq!(evaluate(board, empties), reference);
                let moves = board.moves();
                if moves == 0 {
                    if !board.can_pass() {
                        break;
                    }
                    board = board.passed();
                    continue;
                }
                random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                let pick = (random >> 32) as usize % moves.count_ones() as usize;
                board = board.play(crate::board::squares(moves).nth(pick).unwrap());
            }
        }
    }

    #[test]
    fn encoded_patterns_match_board_coordinates_and_symmetries() {
        let diagram = "----------XXO---OOOOO---OOOXO---OOOXOOO-OOXXXO--O-OOXX---OOO-XX-";
        let board = Board::from_diagram(diagram, Color::Black).unwrap();
        let encode_squares = |squares: &[usize]| {
            squares
                .iter()
                .enumerate()
                .map(|(i, &square)| {
                    let symbol = diagram.as_bytes()[square];
                    3u16.pow(i as u32)
                        * match symbol {
                            b'X' => 1,
                            b'O' => 2,
                            _ => 0,
                        }
                })
                .sum::<u16>()
        };
        let ids = indices(board);
        assert_eq!(ids[1], encode_squares(&[56, 57, 58, 59, 60, 61, 62, 63]));
        assert_eq!(
            ids[7],
            STATES as u16 + encode_squares(&[63, 62, 61, 60, 55, 54, 53, 52])
        );
        assert_eq!(
            ids[10],
            STATES as u16 + encode_squares(&[7, 15, 23, 31, 6, 14, 22, 30])
        );
        let empties = 64 - board.count();
        for symmetry in 0..8 {
            assert_eq!(
                evaluate(board, empties),
                evaluate(board.symmetry(symmetry), empties)
            );
        }
        assert_eq!(evaluate(board, empties), -evaluate(board.passed(), empties));
    }
}
