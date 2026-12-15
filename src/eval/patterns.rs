use crate::board::Board;

pub const PHASES: usize = 4;
pub const MODEL_PHASES: usize = 8;
pub const STATES: usize = 3usize.pow(8);
pub const LEGACY_WEIGHTS_PER_PHASE: usize = 2 * STATES;
pub const CORNER_STATES: usize = 3usize.pow(9);
pub const WEIGHTS_PER_PHASE: usize = LEGACY_WEIGHTS_PER_PHASE + CORNER_STATES;
pub const FEATURES: usize = 16;
// Signed byte tables from fit_patterns 20000 15213 8, ordered by phase, family and ternary ID.
const LEGACY_WEIGHTS: &[u8; PHASES * LEGACY_WEIGHTS_PER_PHASE] = include_bytes!("patterns.bin");
// Eight buckets fitted from 8,500 XOT openings with seed 35190 and the depth-6 v2 teacher.
const WEIGHTS: &[u8; MODEL_PHASES * WEIGHTS_PER_PHASE] = include_bytes!("patterns-phase8.bin");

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
const CORNER_SHIFT: u32 = 3 * FIELD_BITS;
const CORNER_FIELD_BITS: u32 = 15;
const CORNER_FIELD_MASK: u64 = (1 << CORNER_FIELD_BITS) - 1;
const ROW_TRITS: [u64; 256] = {
    let mut codes = [0; 256];
    let mut bits = 0;
    while bits < codes.len() {
        let row = TRITS[bits] as u64;
        let left = TRITS[bits & 15] as u64;
        let right = TRITS[(bits as u8).reverse_bits() as usize & 15] as u64;
        let left3 = TRITS[bits & 7] as u64;
        let right3 = TRITS[(bits as u8).reverse_bits() as usize & 7] as u64;
        codes[bits] = row
            | (left << FIELD_BITS)
            | (right << (2 * FIELD_BITS))
            | (left3 << CORNER_SHIFT)
            | (right3 << (CORNER_SHIFT + CORNER_FIELD_BITS));
        bits += 1;
    }
    codes
};

const CORNER_TRITS: [[u16; 2]; 512] = {
    let mut codes = [[0; 2]; 512];
    let mut bits = 0;
    while bits < codes.len() {
        let mut row = 0;
        while row < 3 {
            let mask = (bits >> (3 * row)) & 7;
            let mirrored = (mask as u8).reverse_bits() >> 5;
            codes[bits][0] += TRITS[mask] * 27u16.pow(row as u32);
            codes[bits][1] += TRITS[mirrored as usize] * 27u16.pow(row as u32);
            row += 1;
        }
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

pub const fn model_phase(empties: u32) -> usize {
    if empties >= 56 {
        MODEL_PHASES - 1
    } else {
        (empties / 8) as usize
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

#[inline(always)]
fn corner3<const RIGHT: bool>(player: u64, opponent: u64) -> u16 {
    fn pack(bits: u64) -> usize {
        ((bits & 7) | ((bits >> 5) & 0x38) | ((bits >> 10) & 0x1c0)) as usize
    }
    let shift = if RIGHT { 5 } else { 0 };
    CORNER_TRITS[pack(player >> shift)][RIGHT as usize]
        + 2 * CORNER_TRITS[pack(opponent >> shift)][RIGHT as usize]
}

#[inline]
fn corner_indices(player: u64, opponent: u64) -> [u16; 4] {
    let top = (player.swap_bytes(), opponent.swap_bytes());
    [
        corner3::<false>(player, opponent),
        corner3::<true>(player, opponent),
        corner3::<false>(top.0, top.1),
        corner3::<true>(top.0, top.1),
    ]
}

/// Four edges, eight oriented 2×4 corners and four 3×3 corners.
#[inline]
pub fn indices(board: Board) -> [u16; FEATURES] {
    let (player, opponent) = board.bitboards();
    let corners = corner_indices(player, opponent);
    let (player_t, opponent_t) = board.symmetry(4).bitboards();
    let player = bands(player, player_t);
    let opponent = bands(opponent, opponent_t);
    let mut indices = [0; FEATURES];
    for edge in 0..4 {
        let (p, o) = (player[edge], opponent[edge]);
        indices[edge] = encode(p as u8, o as u8);
        indices[4 + 2 * edge] = STATES as u16 + encode(left_corner(p), left_corner(o));
        indices[5 + 2 * edge] = STATES as u16 + encode(right_corner(p), right_corner(o));
        indices[12 + edge] = LEGACY_WEIGHTS_PER_PHASE as u16 + corners[edge];
    }
    indices
}

pub(crate) fn evaluate(board: Board, empties: u32) -> i32 {
    let phase = model_phase(empties);
    let weights = &WEIGHTS[phase * WEIGHTS_PER_PHASE..(phase + 1) * WEIGHTS_PER_PHASE];
    let (player, opponent) = board.bitboards();
    edge_and_corner_scores::<true>(weights, player, opponent)
}

pub(crate) fn evaluate_ordering(board: Board, empties: u32) -> i32 {
    let offset = phase(empties) * LEGACY_WEIGHTS_PER_PHASE;
    let weights = &LEGACY_WEIGHTS[offset..offset + LEGACY_WEIGHTS_PER_PHASE];
    let (player, opponent) = board.bitboards();
    edge_and_corner_scores::<false>(weights, player, opponent)
}

#[inline]
fn edge_and_corner_scores<const CORNER3: bool>(weights: &[u8], player: u64, opponent: u64) -> i32 {
    band_score::<CORNER3>(weights, player as u32, opponent as u32)
        + band_score::<CORNER3>(
            weights,
            player.swap_bytes() as u32,
            opponent.swap_bytes() as u32,
        )
        + band_score::<false>(
            weights,
            files::<0, 1>(player).into(),
            files::<0, 1>(opponent).into(),
        )
        + band_score::<false>(
            weights,
            files::<7, 6>(player).into(),
            files::<7, 6>(opponent).into(),
        )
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
fn band_score<const CORNER3: bool>(weights: &[u8], player: u32, opponent: u32) -> i32 {
    let mask = if CORNER3 { 0xff_ffff } else { 0xffff };
    if (player | opponent) & mask == 0 {
        return 0;
    }
    let near = row_trits(player as u8, opponent as u8);
    let far = row_trits((player >> 8) as u8, (opponent >> 8) as u8);
    // Each 13-bit field can hold an eight-cell ternary code without carrying.
    let corners = (near >> FIELD_BITS) + NIBBLE_STATES * (far >> FIELD_BITS);
    let edge = (near & FIELD_MASK) as usize;
    let left = (corners & FIELD_MASK) as usize;
    let right = ((corners >> FIELD_BITS) & FIELD_MASK) as usize;
    let mut score = i32::from(weights[edge] as i8)
        + i32::from(weights[STATES + left] as i8)
        + i32::from(weights[STATES + right] as i8);
    if CORNER3 {
        let third = row_trits((player >> 16) as u8, (opponent >> 16) as u8);
        // Both 3×3 indices fit in separate 15-bit fields after combining the rows.
        let corners =
            (near >> CORNER_SHIFT) + 27 * (far >> CORNER_SHIFT) + 729 * (third >> CORNER_SHIFT);
        let left = (corners & CORNER_FIELD_MASK) as usize;
        let right = (corners >> CORNER_FIELD_BITS) as usize;
        score += i32::from(weights[LEGACY_WEIGHTS_PER_PHASE + left] as i8)
            + i32::from(weights[LEGACY_WEIGHTS_PER_PHASE + right] as i8);
    }
    score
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
                let offset = model_phase(empties) * WEIGHTS_PER_PHASE;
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
    fn model_phases_cover_all_empty_counts_without_changing_coarse_phases() {
        for empties in 0..=64 {
            assert_eq!(model_phase(empties), (empties as usize / 8).min(7));
            assert_eq!(model_phase(empties) / 2, phase(empties));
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
        for (i, cells) in [
            [0, 1, 2, 8, 9, 10, 16, 17, 18],
            [7, 6, 5, 15, 14, 13, 23, 22, 21],
            [56, 57, 58, 48, 49, 50, 40, 41, 42],
            [63, 62, 61, 55, 54, 53, 47, 46, 45],
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(
                ids[12 + i],
                LEGACY_WEIGHTS_PER_PHASE as u16 + encode_squares(cells)
            );
        }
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
