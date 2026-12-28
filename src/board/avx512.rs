use super::{Board, INNER_FILES, RAY_DIRECTIONS, Square, ray};
use std::arch::x86_64::*;
use std::simd::{Simd, num::SimdUint, simd_swizzle};

type Lanes = Simd<u64, 8>;

#[repr(align(64))]
struct RayTable([[u64; 8]; 64]);

static RAYS: RayTable = RayTable(rays());

#[target_feature(enable = "avx512f")]
pub(super) fn moves(board: Board) -> u64 {
    let lanes = directional_moves(Lanes::splat(board.player), Lanes::splat(board.opponent));
    simd_swizzle!(lanes, [0, 1, 2, 3]).reduce_or() & !(board.player | board.opponent)
}

#[target_feature(enable = "avx512f")]
pub(super) fn moves_both(board: Board) -> (u64, u64) {
    let own = Simd::<u64, 4>::splat(board.player);
    let other = Simd::<u64, 4>::splat(board.opponent);
    let player = simd_swizzle!(own, other, [0, 1, 2, 3, 4, 5, 6, 7]);
    let opponent = simd_swizzle!(player, [4, 5, 6, 7, 0, 1, 2, 3]);
    let lanes = directional_moves(player, opponent);
    let empty = !(board.player | board.opponent);
    (
        simd_swizzle!(lanes, [0, 1, 2, 3]).reduce_or() & empty,
        simd_swizzle!(lanes, [4, 5, 6, 7]).reduce_or() & empty,
    )
}

#[inline(always)]
fn directional_moves(player: Lanes, opponent: Lanes) -> Lanes {
    // Each half covers horizontal, diagonal and vertical shifts for one side.
    const SHIFT: Lanes = Lanes::from_array([1, 7, 8, 9, 1, 7, 8, 9]);
    const FILES: Lanes = Lanes::from_array([
        INNER_FILES,
        INNER_FILES,
        u64::MAX,
        INNER_FILES,
        INNER_FILES,
        INNER_FILES,
        u64::MAX,
        INNER_FILES,
    ]);
    let mask = opponent & FILES;
    let mut left = (player << SHIFT) & mask;
    let mut right = (player >> SHIFT) & mask;
    left |= (left << SHIFT) & mask;
    right |= (right >> SHIFT) & mask;
    let left_pairs = mask & (mask << SHIFT);
    let right_pairs = mask & (mask >> SHIFT);
    left |= (left << (SHIFT + SHIFT)) & left_pairs;
    right |= (right >> (SHIFT + SHIFT)) & right_pairs;
    left |= (left << (SHIFT + SHIFT)) & left_pairs;
    right |= (right >> (SHIFT + SHIFT)) & right_pairs;
    (left << SHIFT) | (right >> SHIFT)
}

#[target_feature(enable = "avx512f,avx512cd")]
pub(super) fn flips(board: Board, square: Square) -> u64 {
    // SAFETY: The 64-byte-aligned table contains a full vector at every row.
    let ray = unsafe { _mm512_load_si512(RAYS.0[square.index()].as_ptr().cast()) };
    let player = _mm512_set1_epi64(board.player as i64);
    let opponent = _mm512_set1_epi64(board.opponent as i64);
    let free = _mm512_andnot_si512(opponent, ray);

    // The first blocker is the lowest bit on increasing rays and the highest on decreasing rays.
    let low = _mm512_and_si512(free, _mm512_sub_epi64(_mm512_setzero_si512(), free));
    let high = _mm512_srlv_epi64(_mm512_set1_epi64(i64::MIN), _mm512_lzcnt_epi64(free));
    let blocker = _mm512_mask_blend_epi64(0xf0, low, high);
    let bracketed = _mm512_test_epi64_mask(blocker, player);
    let below = _mm512_sub_epi64(blocker, _mm512_set1_epi64(1));
    let above = _mm512_andnot_si512(_mm512_or_si512(below, blocker), ray);
    let between = _mm512_mask_blend_epi64(0xf0, _mm512_and_si512(below, ray), above);
    _mm512_reduce_or_epi64(_mm512_maskz_mov_epi64(bracketed, between)) as u64
}

const fn rays() -> [[u64; 8]; 64] {
    let mut table = [[0; 8]; 64];
    let mut square = 0;
    while square < 64 {
        let mut direction = 0;
        while direction < 4 {
            let (df, dr) = RAY_DIRECTIONS[direction];
            table[square][direction] = ray(square as i32, df, dr);
            table[square][4 + direction] = ray(square as i32, -df, -dr);
            direction += 1;
        }
        square += 1;
    }
    table
}
