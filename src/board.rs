use std::fmt;
use std::simd::{Simd, num::SimdUint, simd_swizzle};

type Lanes = Simd<u64, 4>;

const INNER_FILES: u64 = 0x7e7e_7e7e_7e7e_7e7e;
const RAY_DIRECTIONS: [(i32, i32); 4] = [(1, 0), (0, 1), (1, 1), (-1, 1)];
static RAYS: [[Lanes; 2]; 64] = rays();

#[cfg(target_arch = "x86_64")]
mod avx512;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Board {
    player: u64,
    opponent: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Color {
    Black,
    White,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Action {
    Play(Square),
    Pass,
    GameOver,
}

impl Color {
    pub fn parse(side: &str) -> Option<Self> {
        match side.as_bytes() {
            [b'X' | b'x' | b'B' | b'b'] => Some(Self::Black),
            [b'O' | b'o' | b'W' | b'w'] => Some(Self::White),
            _ => None,
        }
    }

    pub const fn other(self) -> Self {
        match self {
            Self::Black => Self::White,
            Self::White => Self::Black,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Square(u32);

impl Square {
    pub(crate) const fn index(self) -> usize {
        self.0 as usize
    }

    pub(crate) const fn from_index(index: u8) -> Self {
        Self(index as u32)
    }

    pub fn parse(text: &str) -> Option<Self> {
        let &[file, rank] = text.as_bytes() else {
            return None;
        };
        let file = file.to_ascii_lowercase();
        if (b'a'..=b'h').contains(&file) && (b'1'..=b'8').contains(&rank) {
            Some(Self(u32::from(rank - b'1') * 8 + u32::from(file - b'a')))
        } else {
            None
        }
    }

    pub const fn bit(self) -> u64 {
        1 << self.0
    }

    pub(crate) fn symmetry(self, symmetry: u8) -> Self {
        Self(transform(self.bit(), symmetry).trailing_zeros())
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let file = char::from(b'a' + (self.0 % 8) as u8);
        let rank = char::from(b'1' + (self.0 / 8) as u8);
        write!(f, "{file}{rank}")
    }
}

pub fn squares(mut bits: u64) -> impl Iterator<Item = Square> {
    std::iter::from_fn(move || {
        if bits == 0 {
            return None;
        }
        let square = Square(bits.trailing_zeros());
        bits &= bits - 1;
        Some(square)
    })
}

impl Board {
    pub const fn start() -> Self {
        Self {
            player: (1 << 28) | (1 << 35),
            opponent: (1 << 27) | (1 << 36),
        }
    }

    pub fn from_diagram(diagram: &str, side: Color) -> Option<Self> {
        let mut black = 0;
        let mut white = 0;
        let mut len = 0;
        for cell in diagram.bytes().filter(|cell| !cell.is_ascii_whitespace()) {
            if len == 64 {
                return None;
            }
            match cell {
                b'X' | b'x' | b'*' => black |= 1 << len,
                b'O' | b'o' | b'0' => white |= 1 << len,
                b'-' | b'.' | b'_' => {}
                _ => return None,
            }
            len += 1;
        }
        if len != 64 {
            return None;
        }
        let board = Self {
            player: black,
            opponent: white,
        };
        Some(match side {
            Color::Black => board,
            Color::White => board.passed(),
        })
    }

    pub fn diagram(self, side: Color) -> String {
        let black = match side {
            Color::Black => self.player,
            Color::White => self.opponent,
        };
        let occupied = self.player | self.opponent;
        (0..64)
            .map(|square| {
                let bit = 1 << square;
                if black & bit != 0 {
                    'X'
                } else if occupied & bit != 0 {
                    'O'
                } else {
                    '-'
                }
            })
            .collect()
    }

    pub const fn bitboards(self) -> (u64, u64) {
        (self.player, self.opponent)
    }

    pub const fn count(self) -> u32 {
        (self.player | self.opponent).count_ones()
    }

    #[inline]
    pub fn moves(self) -> u64 {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F is available on this CPU and enabled by the OS.
            return unsafe { avx512::moves(self) };
        }
        self.portable_moves()
    }

    #[inline]
    fn portable_moves(self) -> u64 {
        let player = self.player;
        let opponent = self.opponent;
        (horizontal_moves(player, opponent)
            | axis::<8>(player, opponent)
            | diagonal_moves(player, opponent))
            & !(player | opponent)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    pub(crate) fn moves_both(self) -> (u64, u64) {
        // Reversed lanes use the same forward shifts for the opposite directions.
        let player = Lanes::from_array([
            self.player,
            self.opponent,
            self.player.reverse_bits(),
            self.opponent.reverse_bits(),
        ]);
        let opponent = simd_swizzle!(player, [1, 0, 3, 2]);
        let inner = opponent & Lanes::splat(INNER_FILES);
        let [own, other, own_back, other_back] = (horizontal_pair(player, opponent)
            | forward_axis::<8>(player, opponent)
            | forward_axis::<7>(player, inner)
            | forward_axis::<9>(player, inner))
        .to_array();
        let empty = !(self.player | self.opponent);
        (
            (own | own_back.reverse_bits()) & empty,
            (other | other_back.reverse_bits()) & empty,
        )
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    #[inline]
    pub(crate) fn moves_both(self) -> (u64, u64) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F is available on this CPU and enabled by the OS.
            return unsafe { avx512::moves_both(self) };
        }
        (self.portable_moves(), self.passed().portable_moves())
    }

    #[inline]
    pub fn has_moves(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F is available on this CPU and enabled by the OS.
            return unsafe { avx512::moves(self) } != 0;
        }
        let empty = !(self.player | self.opponent);
        horizontal_moves(self.player, self.opponent) & empty != 0
            || axis::<8>(self.player, self.opponent) & empty != 0
            || diagonal_moves(self.player, self.opponent) & empty != 0
    }

    pub fn can_pass(self) -> bool {
        !self.has_moves() && self.passed().has_moves()
    }

    pub const fn passed(self) -> Self {
        Self {
            player: self.opponent,
            opponent: self.player,
        }
    }

    #[inline]
    pub fn flips(self, square: Square) -> u64 {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512cd") {
            // SAFETY: AVX-512F and AVX-512CD are available and enabled by the OS.
            return unsafe { avx512::flips(self, square) };
        }
        let reverse_player = self.player.reverse_bits();
        let reverse_opponent = self.opponent.reverse_bits();
        let player = Lanes::from_array([self.player, reverse_player, self.player, reverse_player]);
        let opponent = Lanes::from_array([
            self.opponent,
            reverse_opponent,
            self.opponent,
            reverse_opponent,
        ]);
        let [a, b] = RAYS[square.0 as usize];
        let first = ray_fill(player, opponent, a) & a;
        let second = ray_fill(player, opponent, b);
        // The rays in each lane are disjoint, so this lowers to a NEON bit select.
        let flips = first ^ ((first ^ second) & b);
        let [forward, backward] =
            (simd_swizzle!(flips, [0, 1]) | simd_swizzle!(flips, [2, 3])).to_array();
        forward | backward.reverse_bits()
    }

    /// Apply a legal move and return the board from the other player's perspective.
    #[inline]
    pub fn play(self, square: Square) -> Self {
        self.play_flipped(square, self.flips(square))
    }

    #[inline]
    pub(crate) fn play_flipped(self, square: Square, flipped: u64) -> Self {
        debug_assert!(flipped != 0 && ((self.player | self.opponent) & square.bit()) == 0);
        Self {
            player: self.opponent ^ flipped,
            opponent: self.player ^ (flipped | square.bit()),
        }
    }

    #[inline]
    pub fn symmetry(self, symmetry: u8) -> Self {
        Self {
            player: transform(self.player, symmetry),
            opponent: transform(self.opponent, symmetry),
        }
    }

    pub fn canonical_symmetry(self) -> (Self, u8) {
        let transposed = self.symmetry(4);
        // Transposing swaps the horizontal and vertical reflections.
        [
            (self, 0),
            (self.symmetry(1), 1),
            (self.symmetry(2), 2),
            (self.symmetry(3), 3),
            (transposed, 4),
            (transposed.symmetry(2), 5),
            (transposed.symmetry(1), 6),
            (transposed.symmetry(3), 7),
        ]
        .into_iter()
        .min()
        .unwrap()
    }

    pub fn canonical(self) -> Self {
        self.canonical_symmetry().0
    }
}

#[inline(always)]
fn horizontal_moves(player: u64, opponent: u64) -> u64 {
    horizontal_right(player, opponent)
        | horizontal_right(player.reverse_bits(), opponent.reverse_bits()).reverse_bits()
}

#[inline(always)]
fn horizontal_right(player: u64, opponent: u64) -> u64 {
    // There is at most one seed per opponent run. Carry stops at the first gap.
    let mask = opponent & 0x7f7f_7f7f_7f7f_7f7f;
    mask.wrapping_add((player << 1) & mask & INNER_FILES)
}

#[inline(always)]
fn axis<const SHIFT: u32>(player: u64, mask: u64) -> u64 {
    let mut left = (player << SHIFT) & mask;
    let mut right = (player >> SHIFT) & mask;
    left |= (left << SHIFT) & mask;
    right |= (right >> SHIFT) & mask;
    let left_pairs = mask & (mask << SHIFT);
    let right_pairs = mask & (mask >> SHIFT);
    left |= (left << (2 * SHIFT)) & left_pairs;
    right |= (right >> (2 * SHIFT)) & right_pairs;
    left |= (left << (2 * SHIFT)) & left_pairs;
    right |= (right >> (2 * SHIFT)) & right_pairs;
    (left << SHIFT) | (right >> SHIFT)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn horizontal_pair(player: Lanes, opponent: Lanes) -> Lanes {
    let mask = opponent & Lanes::splat(0x7f7f_7f7f_7f7f_7f7f);
    mask + ((player << 1) & mask & Lanes::splat(INNER_FILES))
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn forward_axis<const SHIFT: u64>(player: Lanes, mask: Lanes) -> Lanes {
    let mut run = (player << SHIFT) & mask;
    run |= (run << SHIFT) & mask;
    let pairs = mask & (mask << SHIFT);
    run |= (run << (2 * SHIFT)) & pairs;
    run |= (run << (2 * SHIFT)) & pairs;
    run << SHIFT
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline(always)]
fn diagonal_moves(player: u64, opponent: u64) -> u64 {
    let inner = opponent & INNER_FILES;
    axis::<7>(player, inner) | axis::<9>(player, inner)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn diagonal_moves(player: u64, opponent: u64) -> u64 {
    // Okuhara's vertical mirror pairs the two diagonals at the same shift.
    let inner = opponent & INNER_FILES;
    let player = Simd::<u64, 2>::from_array([player, player.swap_bytes()]);
    let mask = Simd::from_array([inner, inner.swap_bytes()]);
    let mut up = (player << 7) & mask;
    let mut down = (player >> 7) & mask;
    up |= (up << 7) & mask;
    down |= (down >> 7) & mask;
    let up_pairs = mask & (mask << 7);
    let down_pairs = up_pairs >> 7;
    up |= (up << 14) & up_pairs;
    down |= (down >> 14) & down_pairs;
    up |= (up << 14) & up_pairs;
    down |= (down >> 14) & down_pairs;
    let [direct, mirrored] = ((up << 7) | (down >> 7)).to_array();
    direct | mirrored.swap_bytes()
}

#[inline(always)]
fn ray_fill(player: Lanes, opponent: Lanes, ray: Lanes) -> Lanes {
    let one = Lanes::splat(1);
    // Carry through opponent discs to find the first blocker on each ray.
    let outflank = ((opponent | !ray) + one) & player & ray;
    outflank.saturating_sub(one)
}

const fn rays() -> [[Lanes; 2]; 64] {
    let mut table = [[Lanes::splat(0); 2]; 64];
    let mut square = 0;
    while square < 64 {
        let mut masks = [[0; 4]; 2];
        let mut lane = 0;
        while lane < 4 {
            let (df, dr) = RAY_DIRECTIONS[lane];
            masks[lane / 2][2 * (lane % 2)] = ray(square, df, dr);
            masks[lane / 2][2 * (lane % 2) + 1] = ray(square, -df, -dr).reverse_bits();
            lane += 1;
        }
        table[square as usize] = [Lanes::from_array(masks[0]), Lanes::from_array(masks[1])];
        square += 1;
    }
    table
}

const fn ray(square: i32, df: i32, dr: i32) -> u64 {
    let mut file = square % 8 + df;
    let mut rank = square / 8 + dr;
    let mut bits = 0;
    while file >= 0 && file < 8 && rank >= 0 && rank < 8 {
        bits |= 1 << (rank * 8 + file);
        file += df;
        rank += dr;
    }
    bits
}

fn transform(mut bits: u64, symmetry: u8) -> u64 {
    if symmetry & 1 != 0 {
        bits = bits.reverse_bits().swap_bytes();
    }
    if symmetry & 2 != 0 {
        bits = bits.swap_bytes();
    }
    if symmetry & 4 != 0 {
        let swap = 0x0f0f_0f0f_0000_0000 & (bits ^ (bits << 28));
        bits ^= swap ^ (swap >> 28);
        let swap = 0x3333_0000_3333_0000 & (bits ^ (bits << 14));
        bits ^= swap ^ (swap >> 14);
        let swap = 0x5500_5500_5500_5500 & (bits ^ (bits << 7));
        bits ^= swap ^ (swap >> 7);
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitboards_match_coordinate_reference() {
        fn reference(board: Board, square: Square) -> u64 {
            let file = (square.0 % 8) as i32;
            let rank = (square.0 / 8) as i32;
            let mut flipped = 0;
            for (df, dr) in [
                (-1, -1),
                (0, -1),
                (1, -1),
                (-1, 0),
                (1, 0),
                (-1, 1),
                (0, 1),
                (1, 1),
            ] {
                let (mut f, mut r) = (file + df, rank + dr);
                let mut run = 0;
                while (0..8).contains(&f) && (0..8).contains(&r) {
                    let bit = 1 << (8 * r + f);
                    if board.opponent & bit == 0 {
                        if board.player & bit != 0 {
                            flipped |= run;
                        }
                        break;
                    }
                    run |= bit;
                    f += df;
                    r += dr;
                }
            }
            flipped
        }

        let mut seed = 0x52ca_f315_42d3_7af1u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..512 {
            let player = random() & random();
            let board = Board {
                player,
                opponent: random() & !player,
            };
            let empty = !(board.player | board.opponent);
            let (own, other) = board.moves_both();
            for (board, moves) in [(board, own), (board.passed(), other)] {
                let mut expected_moves = 0;
                for square in squares(empty) {
                    let flipped = reference(board, square);
                    assert_eq!(board.flips(square), flipped, "{board:?} {square}");
                    if flipped != 0 {
                        expected_moves |= square.bit();
                    }
                }
                assert_eq!(moves, expected_moves);
                assert_eq!(board.moves(), expected_moves);
                assert_eq!(board.has_moves(), expected_moves != 0);
            }
        }
    }

    #[test]
    fn move_flips_and_symmetries_use_islay_square_order() {
        let d3 = Square::parse("d3").unwrap();
        let d4 = Square::parse("d4").unwrap();
        assert_eq!(Board::start().flips(d3), d4.bit());
        let board = Board::start().play(d3);
        assert_eq!(
            board.bitboards(),
            (1 << 36, d3.bit() | d4.bit() | (1 << 28) | (1 << 35))
        );
        assert_eq!(board.count(), 5);
        let diagram = board.diagram(Color::White);
        assert_eq!(Board::from_diagram(&diagram, Color::White), Some(board));
        for symmetry in 0..8 {
            let symmetric = board.symmetry(symmetry);
            assert_eq!(symmetric.moves(), transform(board.moves(), symmetry));
            assert_eq!(symmetric.canonical(), board.canonical());
            let direct = (0..8).map(|shape| (symmetric.symmetry(shape), shape)).min();
            assert_eq!(Some(symmetric.canonical_symmetry()), direct);
        }
        let start = Board::start();
        assert_eq!(
            Some(start.canonical_symmetry()),
            (0..8).map(|shape| (start.symmetry(shape), shape)).min()
        );

        let b3 = Square::parse("b3").unwrap();
        for (symmetry, expected) in ["b3", "g3", "b6", "g6", "c2", "c7", "f2", "f7"]
            .into_iter()
            .enumerate()
        {
            assert_eq!(
                transform(b3.bit(), symmetry as u8),
                Square::parse(expected).unwrap().bit()
            );
        }
    }
}
#[test]
fn paired_movegen_matches_both_independent_masks() {
    let mut seed = 15213u64;
    for _ in 0..24 {
        let mut board = Board::start();
        loop {
            let moves = board.moves();
            let replies = board.passed().moves();
            assert_eq!(board.moves_both(), (moves, replies));
            if moves == 0 {
                if replies == 0 {
                    break;
                }
                board = board.passed();
                continue;
            }
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let index = (seed >> 32) as usize % moves.count_ones() as usize;
            board = board.play(squares(moves).nth(index).unwrap());
        }
    }
}
