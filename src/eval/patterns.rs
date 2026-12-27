use crate::board::Board;

#[cfg(all(target_arch = "x86_64", feature = "fast-pext"))]
mod bmi2;

pub const PHASES: usize = 4;
pub const MODEL_PHASES: usize = 8;
pub const STATES: usize = 3usize.pow(8);
pub const LEGACY_WEIGHTS_PER_PHASE: usize = 2 * STATES;
pub const CORNER_STATES: usize = 3usize.pow(9);
pub const WEIGHTS_PER_PHASE: usize = LEGACY_WEIGHTS_PER_PHASE + CORNER_STATES;
pub const EDGE_X_STATES: usize = 9 * STATES;
pub const CORNER_2X5_STATES: usize = 9 * STATES;
pub const EDW10_STATES: usize = 9 * STATES;
pub const FEATURES: usize = 16;
// Signed byte tables from fit_patterns 20000 15213 8, ordered by phase, family and ternary ID.
const LEGACY_WEIGHTS: &[u8; PHASES * LEGACY_WEIGHTS_PER_PHASE] = include_bytes!("patterns.bin");
const _: () = {
    let mut phase = 0;
    while phase < PHASES {
        let offset = phase * LEGACY_WEIGHTS_PER_PHASE;
        assert!(LEGACY_WEIGHTS[offset] == 0 && LEGACY_WEIGHTS[offset + STATES] == 0);
        phase += 1;
    }
};
// Eight buckets fitted from 8,500 XOT openings with seed 35190 and the depth-6 v2 teacher.
const WEIGHTS: &[u8; MODEL_PHASES * WEIGHTS_PER_PHASE] = include_bytes!("patterns-phase8.bin");
// Edge + X-square tables fitted on 9,500 XOT openings, seed 43817, depth-7 teacher.
const EDGE_X_WEIGHTS: &[u8; MODEL_PHASES * EDGE_X_STATES] = include_bytes!("patterns-edge-x.bin");
// Fitted from 2×4 on 9,500 XOT openings, seed 43817, with the depth-7 7e68786 teacher.
const CORNER_2X5_WEIGHTS: &[u8; MODEL_PHASES * CORNER_2X5_STATES] =
    include_bytes!("patterns-corner-2x5.bin");
// Fitted on 9,500 XOT openings, seed 43817, with the depth-7 3574fbb teacher.
const INNER_LINE_WEIGHTS: &[u8; MODEL_PHASES * STATES] = include_bytes!("patterns-inner-line.bin");
// Fitted on 9,500 XOT openings, seed 43817, with the depth-7 7043c6e teacher.
const THIRD_LINE_WEIGHTS: &[u8; MODEL_PHASES * STATES] = include_bytes!("patterns-third-line.bin");

const CORNERS_OFFSET: usize = EDGE_X_STATES;
const CORNERS3_OFFSET: usize = CORNERS_OFFSET + CORNER_2X5_STATES;
const INNER_OFFSET: usize = CORNERS3_OFFSET + CORNER_STATES;
const THIRD_OFFSET: usize = INNER_OFFSET + STATES;
// Retain padding only after the last family so masked indices stay in bounds.
type ModelPhase = [u8; THIRD_OFFSET + (1 << FIELD_BITS)];

static MODEL_WEIGHTS: [ModelPhase; MODEL_PHASES] = {
    let mut tables = [[0; size_of::<ModelPhase>()]; MODEL_PHASES];
    let mut phase = 0;
    while phase < MODEL_PHASES {
        let (edges, tail) = tables[phase].split_at_mut(CORNERS_OFFSET);
        let (corners, tail) = tail.split_at_mut(CORNER_2X5_STATES);
        let (corners3, tail) = tail.split_at_mut(CORNER_STATES);
        let (inner, third) = tail.split_at_mut(STATES);
        edges.copy_from_slice(&EDGE_X_WEIGHTS.as_chunks::<EDGE_X_STATES>().0[phase]);
        corners.copy_from_slice(&CORNER_2X5_WEIGHTS.as_chunks::<CORNER_2X5_STATES>().0[phase]);
        corners3.copy_from_slice(
            WEIGHTS.as_chunks::<WEIGHTS_PER_PHASE>().0[phase]
                .split_at(LEGACY_WEIGHTS_PER_PHASE)
                .1,
        );
        inner.copy_from_slice(&INNER_LINE_WEIGHTS.as_chunks::<STATES>().0[phase]);
        third
            .split_at_mut(STATES)
            .0
            .copy_from_slice(&THIRD_LINE_WEIGHTS.as_chunks::<STATES>().0[phase]);
        phase += 1;
    }
    tables
};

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
const CORNER_ROW_MASK: u64 = (1 << (CORNER_FIELD_BITS + 5)) - 1;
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

const INNER_LINE_SHIFT: u32 = 36;
const MODEL_CORNER_SHIFT: u32 = INNER_LINE_SHIFT + FIELD_BITS;
const MODEL_CORNER_SPACING: u32 = 10;
const MODEL_CORNER_MASK: u64 = (1 << MODEL_CORNER_SPACING) - 1;
// Preweight the near and far rows so one add produces three ten-trit IDs in 16-bit fields.
const MODEL_ROWS: [[u64; 256]; 2] = {
    let mut codes = [[0; 256]; 2];
    let mut bits = 0;
    while bits < 256 {
        let right = (bits as u8).reverse_bits() as usize;
        let left4 = TRITS[bits & 15] as u64;
        let right4 = TRITS[right & 15] as u64;
        let left5 = ((bits >> 4) & 1) as u64 * STATES as u64;
        let right5 = ((right >> 4) & 1) as u64 * STATES as u64;
        let corners = ((TRITS[bits & 7] as u64) << MODEL_CORNER_SHIFT)
            | ((TRITS[right & 7] as u64) << (MODEL_CORNER_SHIFT + MODEL_CORNER_SPACING));
        codes[0][bits] = corners
            | ((9 * TRITS[bits] as u64) << 32)
            | ((right4 + right5) << 16)
            | (left4 + left5);
        codes[1][bits] = corners
            | ((TRITS[bits] as u64) << INNER_LINE_SHIFT)
            | ((x_trits(bits as u8) as u64) << 32)
            | ((NIBBLE_STATES * right4 + 3 * right5) << 16)
            | (NIBBLE_STATES * left4 + 3 * left5);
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

const fn x_trits(bits: u8) -> u8 {
    ((bits >> 1) & 1) + 3 * ((bits >> 6) & 1)
}

/// Four edges, each with the two X-squares in the adjoining row or file.
pub fn edge_x_indices(board: Board) -> [u16; 4] {
    let (player, opponent) = board.bitboards();
    let (player_t, opponent_t) = board.symmetry(4).bitboards();
    let player = bands(player, player_t);
    let opponent = bands(opponent, opponent_t);
    std::array::from_fn(|edge| {
        let (p, o) = (player[edge], opponent[edge]);
        9 * encode(p as u8, o as u8)
            + u16::from(x_trits((p >> 8) as u8) + 2 * x_trits((o >> 8) as u8))
    })
}

/// The second and seventh ranks and the B and G files.
pub fn inner_line_indices(board: Board) -> [u16; 4] {
    line_indices::<8>(board)
}

/// The third and sixth ranks and the C and F files.
pub fn third_line_indices(board: Board) -> [u16; 4] {
    line_indices::<16>(board)
}

fn line_indices<const SHIFT: u32>(board: Board) -> [u16; 4] {
    let rows = |bits: u64, transposed: u64| {
        [
            (bits >> SHIFT) as u8,
            (bits.swap_bytes() >> SHIFT) as u8,
            (transposed >> SHIFT) as u8,
            (transposed.swap_bytes() >> SHIFT) as u8,
        ]
    };
    let (player, opponent) = board.bitboards();
    let (player_t, opponent_t) = board.symmetry(4).bitboards();
    let player = rows(player, player_t);
    let opponent = rows(opponent, opponent_t);
    std::array::from_fn(|edge| encode(player[edge], opponent[edge]))
}

/// Eight oriented 2×5 corners, with the fifth column appended to the 2×4 ID.
pub fn corner_2x5_indices(board: Board) -> [u16; 8] {
    let (player, opponent) = board.bitboards();
    let (player_t, opponent_t) = board.symmetry(4).bitboards();
    let player = bands(player, player_t);
    let opponent = bands(opponent, opponent_t);
    let mut ids = [0; 8];
    for edge in 0..4 {
        let (p, o) = (player[edge], opponent[edge]);
        let extra = |shift| {
            let column = |bits: u16| (bits & 1) + 3 * ((bits >> 8) & 1);
            column(p >> shift) + 2 * column(o >> shift)
        };
        ids[2 * edge] = encode(left_corner(p), left_corner(o)) + STATES as u16 * extra(4);
        ids[2 * edge + 1] = encode(right_corner(p), right_corner(o)) + STATES as u16 * extra(3);
    }
    ids
}

#[inline(always)]
fn edw10_band(player: u32, opponent: u32) -> [u16; 2] {
    const TERNARY: [u16; 1024] = {
        let mut codes = [0; 1024];
        let mut bits = 1;
        while bits < codes.len() {
            codes[bits] = 3 * codes[bits >> 1] + (bits & 1) as u16;
            bits += 1;
        }
        codes
    };

    #[inline(always)]
    fn pack(bits: u32) -> usize {
        ((bits & 31) | ((bits >> 4) & 224) | ((bits >> 10) & 256) | ((bits >> 16) & 512)) as usize
    }
    let left = TERNARY[pack(player)] + 2 * TERNARY[pack(opponent)];
    let right = TERNARY[pack(player.reverse_bits().swap_bytes())]
        + 2 * TERNARY[pack(opponent.reverse_bits().swap_bytes())];
    [left, right]
}

/// Edge-to-interior wedge, in the eight orientations of A1:E1, B2:D2, C3, B4.
#[inline]
pub fn edw10_indices(board: Board) -> [u16; 8] {
    let (player, opponent) = board.bitboards();
    let (player_t, opponent_t) = board.symmetry(4).bitboards();
    let sides =
        |bits: u64, transposed: u64| [bits, bits.swap_bytes(), transposed, transposed.swap_bytes()];
    let [p0, p1, p2, p3] = sides(player, player_t).map(|bits| bits as u32);
    let [o0, o1, o2, o3] = sides(opponent, opponent_t).map(|bits| bits as u32);
    let [[a, b], [c, d], [e, f], [g, h]] = [
        edw10_band(p0, o0),
        edw10_band(p1, o1),
        edw10_band(p2, o2),
        edw10_band(p3, o3),
    ];
    [a, b, c, d, e, f, g, h]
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

#[inline(always)]
pub(crate) fn evaluate(board: Board, empties: u32) -> i32 {
    let weights = &MODEL_WEIGHTS[model_phase(empties)];
    let (player, opponent) = board.bitboards();
    let rows = model_band::<true>(weights, player as u32, opponent as u32)
        + model_band::<true>(
            weights,
            player.swap_bytes() as u32,
            opponent.swap_bytes() as u32,
        );
    let [(left, other_left), (right, other_right)] = file_bands::<true>(player, opponent);
    let columns = model_band::<false>(weights, left, other_left)
        + model_band::<false>(weights, right, other_right);
    rows + columns
}

pub(crate) fn evaluate_ordering(board: Board, empties: u32) -> i32 {
    let weights = &LEGACY_WEIGHTS.as_chunks::<LEGACY_WEIGHTS_PER_PHASE>().0[phase(empties)];
    let (player, opponent) = board.bitboards();
    let rows = legacy_band(weights, player as u16, opponent as u16)
        + legacy_band(
            weights,
            player.swap_bytes() as u16,
            opponent.swap_bytes() as u16,
        );
    let [(left, other_left), (right, other_right)] = file_bands::<false>(player, opponent);
    let columns = legacy_band(weights, left as u16, other_left as u16)
        + legacy_band(weights, right as u16, other_right as u16);
    rows + columns
}

#[inline]
fn file_bands<const MODEL: bool>(player: u64, opponent: u64) -> [(u32, u32); 2] {
    #[cfg(all(target_arch = "x86_64", feature = "fast-pext"))]
    if bmi2::available() {
        // SAFETY: The dispatch checks hardware BMI2 before selecting this backend.
        return unsafe { bmi2::file_bands::<MODEL>(player, opponent) };
    }
    [
        (
            files::<0, 1, 2, MODEL>(player),
            files::<0, 1, 2, MODEL>(opponent),
        ),
        (
            files::<7, 6, 5, MODEL>(player),
            files::<7, 6, 5, MODEL>(opponent),
        ),
    ]
}

fn files<const OUTER: u32, const INNER: u32, const THIRD: u32, const MODEL: bool>(
    bits: u64,
) -> u32 {
    fn file<const SHIFT: u32>(bits: u64) -> u8 {
        const A_FILE: u64 = 0x0101_0101_0101_0101;
        // Move the eight rank bits into adjacent positions in the most significant byte.
        (((bits >> SHIFT) & A_FILE).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
    }
    let third = if MODEL { file::<THIRD>(bits) } else { 0 };
    u32::from_le_bytes([file::<OUTER>(bits), file::<INNER>(bits), third, 0])
}

fn row_trits(player: u8, opponent: u8) -> u64 {
    ROW_TRITS[usize::from(player)] + 2 * ROW_TRITS[usize::from(opponent)]
}

#[inline(always)]
fn model_band<const CORNER3: bool>(weights: &ModelPhase, player: u32, opponent: u32) -> i32 {
    let near = MODEL_ROWS[0][player as u8 as usize] + 2 * MODEL_ROWS[0][opponent as u8 as usize];
    let far = MODEL_ROWS[1][(player >> 8) as u8 as usize]
        + 2 * MODEL_ROWS[1][(opponent >> 8) as u8 as usize];
    let ids = near + (far & ((1 << INNER_LINE_SHIFT) - 1));
    let line = ((far >> INNER_LINE_SHIFT) & FIELD_MASK) as usize;
    let corners = i32::from(weights[CORNERS_OFFSET + ids as u16 as usize] as i8)
        + i32::from(weights[CORNERS_OFFSET + (ids >> 16) as u16 as usize] as i8);
    let edge_and_inner = i32::from(weights[(ids >> 32) as u16 as usize] as i8)
        + i32::from(weights[INNER_OFFSET + line] as i8);
    let player_third = (player >> 16) as u8;
    let opponent_third = (opponent >> 16) as u8;
    let (corners3, third_line) = if CORNER3 {
        // Widen the two 3×3 fields after combining the first two rows.
        let first_two = (near >> MODEL_CORNER_SHIFT) + 27 * (far >> MODEL_CORNER_SHIFT);
        let first_two = (first_two & MODEL_CORNER_MASK)
            | ((first_two & !MODEL_CORNER_MASK) << (CORNER_FIELD_BITS - MODEL_CORNER_SPACING));
        let third = row_trits(player_third, opponent_third);
        let ids = first_two + 729 * ((third >> CORNER_SHIFT) & CORNER_ROW_MASK);
        let left = (ids & CORNER_FIELD_MASK) as usize;
        let right = ((ids >> CORNER_FIELD_BITS) & CORNER_FIELD_MASK) as usize;
        let score = i32::from(weights[CORNERS3_OFFSET + left] as i8)
            + i32::from(weights[CORNERS3_OFFSET + right] as i8);
        (score, (third & FIELD_MASK) as usize)
    } else {
        (0, usize::from(encode(player_third, opponent_third)))
    };
    let third = i32::from(weights[THIRD_OFFSET + (third_line & FIELD_MASK as usize)] as i8);
    (corners + edge_and_inner) + (corners3 + third)
}

#[inline]
fn legacy_band(weights: &[u8; LEGACY_WEIGHTS_PER_PHASE], player: u16, opponent: u16) -> i32 {
    let near = row_trits(player as u8, opponent as u8);
    let far = row_trits((player >> 8) as u8, (opponent >> 8) as u8);
    let ids = (near >> FIELD_BITS) + NIBBLE_STATES * (far >> FIELD_BITS);
    let edge = (near & FIELD_MASK) as usize;
    let left = (ids & FIELD_MASK) as usize;
    let right = ((ids >> FIELD_BITS) & FIELD_MASK) as usize;
    i32::from(weights[edge] as i8)
        + i32::from(weights[STATES + left] as i8)
        + i32::from(weights[STATES + right] as i8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Color;

    #[test]
    fn edw10_indices_match_coordinates_under_every_symmetry() {
        let diagram = "----------XXO---OOOOO---OOOXO---OOOXOOO-OOXXXO--O-OOXX---OOO-XX-";
        let board = Board::from_diagram(diagram, Color::Black).unwrap();
        let cells = [0, 1, 2, 3, 4, 9, 10, 11, 18, 25];
        let mut reference = [0; 8];
        for symmetry in 0..8 {
            let (player, opponent) = board.symmetry(symmetry).bitboards();
            reference[usize::from(symmetry)] = cells
                .iter()
                .enumerate()
                .map(|(i, &cell)| {
                    let digit = ((player >> cell) & 1) + 2 * ((opponent >> cell) & 1);
                    digit as u16 * 3u16.pow(i as u32)
                })
                .sum();
        }
        reference.sort_unstable();
        for symmetry in 0..8 {
            let mut actual = edw10_indices(board.symmetry(symmetry));
            actual.sort_unstable();
            assert_eq!(actual, reference);
        }
    }

    #[test]
    fn packed_scores_match_the_training_indices() {
        let mut random = 15213u64;
        for _ in 0..16 {
            let mut board = Board::start();
            loop {
                let empties = 64 - board.count();
                let model = model_phase(empties);
                let offset = model * WEIGHTS_PER_PHASE;
                let edges = &EDGE_X_WEIGHTS.as_chunks::<EDGE_X_STATES>().0[model];
                let corners = &CORNER_2X5_WEIGHTS.as_chunks::<CORNER_2X5_STATES>().0[model];
                let lines = &INNER_LINE_WEIGHTS.as_chunks::<STATES>().0[model];
                let third_lines = &THIRD_LINE_WEIGHTS.as_chunks::<STATES>().0[model];
                let ids = indices(board);
                let reference: i32 = ids[12..]
                    .iter()
                    .map(|&index| i32::from(WEIGHTS[offset + usize::from(index)] as i8))
                    .chain(edge_x_indices(board).map(|id| i32::from(edges[usize::from(id)] as i8)))
                    .chain(
                        corner_2x5_indices(board)
                            .map(|id| i32::from(corners[usize::from(id)] as i8)),
                    )
                    .chain(
                        inner_line_indices(board).map(|id| i32::from(lines[usize::from(id)] as i8)),
                    )
                    .chain(
                        third_line_indices(board)
                            .map(|id| i32::from(third_lines[usize::from(id)] as i8)),
                    )
                    .sum();
                assert_eq!(evaluate(board, empties), reference);
                let legacy =
                    &LEGACY_WEIGHTS.as_chunks::<LEGACY_WEIGHTS_PER_PHASE>().0[phase(empties)];
                let ordering: i32 = ids[..12]
                    .iter()
                    .map(|&id| i32::from(legacy[usize::from(id)] as i8))
                    .sum();
                assert_eq!(evaluate_ordering(board, empties), ordering);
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
        let edge_x = edge_x_indices(board);
        for (i, cells) in [[9, 14], [49, 54], [9, 49], [14, 54]].iter().enumerate() {
            assert_eq!(edge_x[i], 9 * ids[i] + encode_squares(cells));
        }
        let lines = inner_line_indices(board);
        for (i, cells) in [
            [8, 9, 10, 11, 12, 13, 14, 15],
            [48, 49, 50, 51, 52, 53, 54, 55],
            [1, 9, 17, 25, 33, 41, 49, 57],
            [6, 14, 22, 30, 38, 46, 54, 62],
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(lines[i], encode_squares(cells));
        }
        let third_lines = third_line_indices(board);
        for (i, cells) in [
            [16, 17, 18, 19, 20, 21, 22, 23],
            [40, 41, 42, 43, 44, 45, 46, 47],
            [2, 10, 18, 26, 34, 42, 50, 58],
            [5, 13, 21, 29, 37, 45, 53, 61],
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(third_lines[i], encode_squares(cells));
        }
        let corners = corner_2x5_indices(board);
        for (i, cells) in [
            [4, 12],
            [3, 11],
            [60, 52],
            [59, 51],
            [32, 33],
            [24, 25],
            [39, 38],
            [31, 30],
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(
                corners[i],
                ids[4 + i] - STATES as u16 + STATES as u16 * encode_squares(cells)
            );
        }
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
