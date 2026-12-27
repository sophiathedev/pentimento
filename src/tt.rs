use std::collections::TryReserveError;
use std::mem::size_of;
use std::ops::{Deref, DerefMut};
use std::sync::Mutex;

use crate::board::{Board, Color, Square, squares};
use crate::perft::Rule;

#[cfg(any(target_os = "linux", windows))]
mod pages;

pub const DEFAULT_HASH_MIB: usize = 64;
pub const MAX_HASH_MIB: usize = 1024;

const KEYS: [u64; 131] = zobrist_keys();
const FLIPS: [u64; 64] = flip_keys();
const TURN: u64 = KEYS[128];
const REVERSI: u64 = KEYS[129];
const STATIC_LEAVES: u64 = KEYS[130];
// Legal placements cannot cover the entire board.
const UNKNOWN_MOVES: u64 = u64::MAX;

/// Zobrist key used by search for a position under the selected rule.
pub fn zobrist_key(board: Board, side: Color, rule: Rule) -> u64 {
    Position::new(board, side, rule).key
}

#[derive(Clone, Copy)]
pub(crate) struct Position {
    pub board: Board,
    pub quiescence: bool,
    pub previous_square: Option<u8>,
    key: u64,
    moves: u64,
    pub side: Color,
}

impl Position {
    pub(crate) fn new(board: Board, side: Color, rule: Rule) -> Self {
        let (player, opponent) = board.bitboards();
        let own = color_offset(side);
        let mut key = if side == Color::White { TURN } else { 0 };
        if rule == Rule::Reversi {
            key ^= REVERSI;
        }
        for square in squares(player) {
            key ^= KEYS[own + square.index()];
        }
        for square in squares(opponent) {
            key ^= KEYS[(own ^ 64) + square.index()];
        }
        Self {
            board,
            key,
            moves: UNKNOWN_MOVES,
            side,
            quiescence: rule == Rule::Othello,
            previous_square: None,
        }
    }

    pub(crate) fn without_quiescence(self) -> Self {
        if self.quiescence {
            Self {
                quiescence: false,
                key: self.key ^ STATIC_LEAVES,
                ..self
            }
        } else {
            self
        }
    }

    #[inline]
    pub(crate) fn moves(self) -> u64 {
        if self.moves == UNKNOWN_MOVES {
            self.board.moves()
        } else {
            self.moves
        }
    }

    #[inline]
    pub(crate) fn play(self, square: Square, keyed: bool) -> Self {
        self.play_flipped(square, self.board.flips(square), UNKNOWN_MOVES, keyed)
    }

    #[inline]
    pub(crate) fn play_flipped(
        self,
        square: Square,
        flipped: u64,
        replies: u64,
        keyed: bool,
    ) -> Self {
        let mut key = 0;
        if keyed {
            key = self.key ^ TURN ^ KEYS[color_offset(self.side) + square.index()];
            for square in squares(flipped) {
                key ^= FLIPS[square.index()];
            }
        }
        Self {
            board: self.board.play_flipped(square, flipped),
            key,
            moves: replies,
            side: self.side.other(),
            quiescence: self.quiescence,
            previous_square: Some(square.index() as u8),
        }
    }

    pub(crate) fn passed(self) -> Self {
        Self {
            board: self.board.passed(),
            key: self.key ^ TURN,
            moves: UNKNOWN_MOVES,
            side: self.side.other(),
            quiescence: self.quiescence,
            previous_square: None,
        }
    }
}

const fn color_offset(side: Color) -> usize {
    match side {
        Color::Black => 0,
        Color::White => 64,
    }
}

const fn zobrist_keys() -> [u64; 131] {
    let mut keys = [0; 131];
    let mut seed = 0x25cf_d830_e521_9db9u64;
    let mut index = 0;
    while index < keys.len() {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mixed = (seed ^ (seed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        keys[index] = mixed ^ (mixed >> 31);
        index += 1;
    }
    keys
}

const fn flip_keys() -> [u64; 64] {
    let mut keys = [0; 64];
    let mut square = 0;
    while square < 64 {
        keys[square] = KEYS[square] ^ KEYS[64 + square];
        square += 1;
    }
    keys
}

#[repr(u8)]
#[derive(Clone, Copy)]
pub(crate) enum Bound {
    Exact,
    Upper,
    Lower,
}

const UPPER_WITH_CUTOFF_MOVE: u8 = 3;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Entry {
    pub score: i32,
    pub depth: u8,
    move_bound: u8,
    generation: u8,
    tag: u8,
}

impl Entry {
    const EMPTY: Self = Self {
        score: 0,
        depth: 0,
        move_bound: 0,
        generation: 0,
        tag: 0,
    };

    pub(crate) fn best(self) -> Square {
        Square::from_index(self.move_bound & 63)
    }

    pub(crate) fn bound(self) -> Bound {
        match self.move_bound >> 6 {
            1 | UPPER_WITH_CUTOFF_MOVE => Bound::Upper,
            2 => Bound::Lower,
            _ => Bound::Exact,
        }
    }

    #[cfg(test)]
    pub(crate) fn set_bound(&mut self, bound: Bound) {
        self.move_bound = (self.move_bound & 63) | ((bound as u8) << 6);
    }
}

const WAYS: usize = 4;

fn board_tag(board: Board) -> u8 {
    let (player, opponent) = board.bitboards();
    ((player.rotate_left(13) ^ opponent.rotate_left(31)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56)
        as u8
}

// One 64-byte bucket holds four full keys and their search data.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Bucket {
    keys: [u64; WAYS],
    entries: [Entry; WAYS],
}

impl Bucket {
    const EMPTY: Self = Self {
        keys: [0; WAYS],
        entries: [Entry::EMPTY; WAYS],
    };

    #[inline]
    fn find(&self, key: u64, tag: impl Fn() -> u8) -> Option<usize> {
        (0..WAYS).find(|&slot| {
            self.keys[slot] == key
                && self.entries[slot].depth != 0
                && self.entries[slot].tag == tag()
        })
    }

    #[inline]
    fn get(&self, position: Position) -> Option<Entry> {
        let slot = self.find(position.key, || board_tag(position.board))?;
        Some(self.entries[slot])
    }

    fn store(&mut self, position: Position, mut incoming: Entry) -> bool {
        let tag = board_tag(position.board);
        let (slot, inserted) = if let Some(slot) = self.find(position.key, || tag) {
            let entry = &mut self.entries[slot];
            let same_depth = entry.depth == incoming.depth;
            let old_bound = entry.bound();
            let new_bound = incoming.bound();
            let weaker_bound = same_depth
                && match (old_bound, new_bound) {
                    (Bound::Exact, Bound::Lower | Bound::Upper) => true,
                    (Bound::Lower, Bound::Lower) => incoming.score < entry.score,
                    (Bound::Upper, Bound::Upper) => incoming.score > entry.score,
                    _ => false,
                };
            if entry.depth > incoming.depth || weaker_bound {
                entry.generation = incoming.generation;
                return false;
            }
            if same_depth
                && matches!(new_bound, Bound::Upper)
                && (matches!(old_bound, Bound::Lower)
                    || entry.move_bound >> 6 == UPPER_WITH_CUTOFF_MOVE)
            {
                // Keep the cutoff move for ordering while storing the new upper bound.
                incoming.move_bound = (entry.move_bound & 63) | (UPPER_WITH_CUTOFF_MOVE << 6);
            }
            (slot, false)
        } else if let Some(slot) = self.entries.iter().position(|entry| entry.depth == 0) {
            (slot, true)
        } else {
            let (slot, _) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| {
                    i16::from(entry.depth)
                        - 4 * i16::from(incoming.generation.wrapping_sub(entry.generation))
                })
                .unwrap();
            (slot, false)
        };
        self.keys[slot] = position.key;
        incoming.tag = tag;
        self.entries[slot] = incoming;
        inserted
    }
}

pub(crate) trait SearchTable {
    const SHARED: bool = false;
    fn get(&self, position: Position) -> Option<Entry>;
    fn store(&mut self, position: Position, depth: u8, score: i32, best: Square, bound: Bound);
    fn known_endgame(&self) -> Option<(Board, crate::solver::Solution)> {
        None
    }
    fn prefetch(&self, _position: Position) {}
}

#[inline(always)]
fn bucket_index(key: u64, len: usize) -> usize {
    ((u128::from(key) * len as u128) >> 64) as usize
}

#[inline(always)]
fn prefetch_bucket(base: *const Bucket, len: usize, key: u64) {
    const MIN_BUCKETS: usize = 32 * 1024 * 1024 / size_of::<Bucket>();
    if len < MIN_BUCKETS {
        return;
    }
    let bucket = base.wrapping_add(bucket_index(key, len)).cast::<i8>();
    // SAFETY: The hint addresses a bucket in a live table. It does not read the bucket in Rust.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        _mm_prefetch::<_MM_HINT_T0>(bucket);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{_PREFETCH_LOCALITY3, _PREFETCH_READ, _prefetch};
        _prefetch::<_PREFETCH_READ, _PREFETCH_LOCALITY3>(bucket);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = bucket;
}

enum Buckets {
    Heap(Vec<Bucket>),
    #[cfg(any(target_os = "linux", windows))]
    Pages(pages::PageBuckets),
}

impl Default for Buckets {
    fn default() -> Self {
        Self::Heap(Vec::new())
    }
}

impl Deref for Buckets {
    type Target = [Bucket];

    fn deref(&self) -> &[Bucket] {
        match self {
            Self::Heap(buckets) => buckets,
            #[cfg(any(target_os = "linux", windows))]
            Self::Pages(buckets) => buckets.as_slice(),
        }
    }
}

impl DerefMut for Buckets {
    fn deref_mut(&mut self) -> &mut [Bucket] {
        match self {
            Self::Heap(buckets) => buckets,
            #[cfg(any(target_os = "linux", windows))]
            Self::Pages(buckets) => buckets.as_mut_slice(),
        }
    }
}

#[derive(Default)]
pub struct TranspositionTable {
    buckets: Buckets,
    occupied: usize,
    generation: u8,
    known_endgame: Option<(Board, crate::solver::Solution)>,
}

impl TranspositionTable {
    pub fn has_hash(&self) -> bool {
        !self.buckets.is_empty()
    }

    pub fn ensure_hash(&mut self, mib: usize) -> Result<(), TryReserveError> {
        if !self.has_hash() {
            self.buckets = Self::new(mib)?.buckets;
        }
        Ok(())
    }

    /// Remember a completed root proof for searches that revisit this board.
    pub fn remember_endgame(&mut self, board: Board, solution: crate::solver::Solution) {
        self.known_endgame = Some((board, solution));
    }

    pub fn known_endgame(&self) -> Option<(Board, crate::solver::Solution)> {
        self.known_endgame
    }

    pub fn new(mib: usize) -> Result<Self, TryReserveError> {
        let count = mib.saturating_mul(1024 * 1024) / size_of::<Bucket>();
        #[cfg(any(target_os = "linux", windows))]
        if let Some(buckets) = pages::PageBuckets::new(count) {
            return Ok(Self {
                buckets: Buckets::Pages(buckets),
                ..Self::default()
            });
        }
        let mut buckets = Vec::new();
        buckets.try_reserve_exact(count)?;
        buckets.resize(count, Bucket::EMPTY);
        Ok(Self {
            buckets: Buckets::Heap(buckets),
            ..Self::default()
        })
    }

    pub fn hashfull(&self) -> usize {
        (self.occupied as u64 * 1000)
            .checked_div(self.buckets.len() as u64 * WAYS as u64)
            .unwrap_or(0) as usize
    }

    pub(crate) fn new_search(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    pub(crate) fn share(&mut self) -> SharedTable<'_> {
        let shard_len = self.buckets.len().div_ceil(256).max(1).next_power_of_two();
        SharedTable {
            len: self.buckets.len(),
            shard_shift: shard_len.trailing_zeros(),
            shard_mask: shard_len - 1,
            generation: self.generation,
            known_endgame: self.known_endgame,
            occupied: &mut self.occupied,
            shards: self
                .buckets
                .chunks_mut(shard_len)
                .map(|buckets| {
                    Mutex::new(Shard {
                        buckets,
                        inserted: 0,
                    })
                })
                .collect(),
        }
    }

    #[inline]
    fn index(&self, key: u64) -> usize {
        bucket_index(key, self.buckets.len())
    }

    #[inline]
    pub(crate) fn get(&self, position: Position) -> Option<Entry> {
        let bucket = self.buckets.get(self.index(position.key))?;
        bucket.get(position)
    }

    pub(crate) fn store(
        &mut self,
        position: Position,
        depth: u8,
        score: i32,
        best: Square,
        bound: Bound,
    ) {
        let index = self.index(position.key);
        let generation = self.generation;
        let Some(bucket) = self.buckets.get_mut(index) else {
            return;
        };
        self.occupied += usize::from(bucket.store(
            position,
            Entry {
                score,
                depth,
                move_bound: best.index() as u8 | ((bound as u8) << 6),
                tag: 0,
                generation,
            },
        ));
    }
}

impl SearchTable for TranspositionTable {
    fn get(&self, position: Position) -> Option<Entry> {
        self.get(position)
    }

    fn store(&mut self, position: Position, depth: u8, score: i32, best: Square, bound: Bound) {
        self.store(position, depth, score, best, bound);
    }

    fn known_endgame(&self) -> Option<(Board, crate::solver::Solution)> {
        self.known_endgame()
    }

    #[inline(always)]
    fn prefetch(&self, position: Position) {
        prefetch_bucket(self.buckets.as_ptr(), self.buckets.len(), position.key);
    }
}

struct Shard<'a> {
    buckets: &'a mut [Bucket],
    inserted: usize,
}

pub(crate) struct SharedTable<'a> {
    shards: Vec<Mutex<Shard<'a>>>,
    len: usize,
    shard_shift: u32,
    shard_mask: usize,
    generation: u8,
    known_endgame: Option<(Board, crate::solver::Solution)>,
    occupied: &'a mut usize,
}

impl SharedTable<'_> {
    fn index(&self, position: Position) -> (usize, usize) {
        let index = bucket_index(position.key, self.len);
        (index >> self.shard_shift, index & self.shard_mask)
    }
}

impl SearchTable for &SharedTable<'_> {
    const SHARED: bool = true;

    fn known_endgame(&self) -> Option<(Board, crate::solver::Solution)> {
        self.known_endgame
    }

    fn get(&self, position: Position) -> Option<Entry> {
        let (shard, offset) = self.index(position);
        let shard = self.shards.get(shard)?.lock().unwrap();
        let bucket = &shard.buckets[offset];
        bucket.get(position)
    }

    fn store(&mut self, position: Position, depth: u8, score: i32, best: Square, bound: Bound) {
        let (shard, offset) = self.index(position);
        let Some(shard) = self.shards.get(shard) else {
            return;
        };
        let mut shard = shard.lock().unwrap();
        let inserted = shard.buckets[offset].store(
            position,
            Entry {
                score,
                depth,
                move_bound: best.index() as u8 | ((bound as u8) << 6),
                tag: 0,
                generation: self.generation,
            },
        );
        shard.inserted += usize::from(inserted);
    }
}

impl Drop for SharedTable<'_> {
    fn drop(&mut self) {
        *self.occupied += self
            .shards
            .iter_mut()
            .map(|shard| {
                shard
                    .get_mut()
                    .unwrap_or_else(|error| error.into_inner())
                    .inserted
            })
            .sum::<usize>();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_zobrist_matches_recomputed_keys_through_moves_and_passes() {
        let mut seed = 7u64;
        let mut passes = 0;
        for _ in 0..24 {
            let mut position = Position::new(Board::start(), Color::Black, Rule::Othello);
            loop {
                assert_eq!(
                    position.key,
                    Position::new(position.board, position.side, Rule::Othello).key
                );
                let moves = position.board.moves();
                if moves == 0 {
                    if !position.board.can_pass() {
                        break;
                    }
                    position = position.passed();
                    assert_eq!(position.previous_square, None);
                    passes += 1;
                } else {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let choice = ((seed >> 32) as usize) % moves.count_ones() as usize;
                    let square = squares(moves).nth(choice).unwrap();
                    position = position.play(square, true);
                    assert_eq!(position.previous_square, Some(square.index() as u8));
                }
            }
        }
        assert!(passes > 0);
    }

    #[test]
    fn table_uses_the_budget_and_replaces_entries_after_it_fills() {
        let large = TranspositionTable::new(3).unwrap();
        assert_eq!(size_of::<Bucket>(), 64);
        assert_eq!(std::mem::align_of::<Bucket>(), 64);
        assert_eq!(size_of::<Entry>(), 8);
        assert_eq!(large.buckets.len() * size_of::<Bucket>(), 3 * 1024 * 1024);
        let mut table = TranspositionTable {
            buckets: Buckets::Heap(vec![Bucket::EMPTY]),
            ..TranspositionTable::default()
        };
        let root = Position::new(Board::start(), Color::Black, Rule::Othello);
        let best = Square::parse("a1").unwrap();
        for (index, square) in squares(root.board.moves()).enumerate() {
            let child = root.play(square, true);
            table.store(child, 2, index as i32, best, Bound::Exact);
            assert_eq!(table.get(child).unwrap().score, index as i32);
            assert_eq!(table.hashfull(), 250 * (index + 1));
        }
        assert!(table.get(root).is_none());
        table.new_search();
        table.store(root, 3, 42, best, Bound::Lower);
        assert_eq!(table.get(root).unwrap().score, 42);
        assert_eq!(table.hashfull(), 1000);
    }

    #[test]
    fn table_checks_each_payload_when_keys_collide() {
        let mut table = TranspositionTable::new(1).unwrap();
        let root = Position {
            key: 0,
            ..Position::new(Board::start(), Color::Black, Rule::Othello)
        };
        let best = squares(root.board.moves()).next().unwrap();
        let child = Position {
            key: 0,
            ..root.play(best, true)
        };

        assert!(table.get(root).is_none());
        table.store(root, 2, 11, best, Bound::Exact);
        assert!(table.get(child).is_none());
        table.store(child, 2, 22, best, Bound::Exact);
        table.store(child, 3, 33, best, Bound::Lower);
        assert_eq!(table.get(root).unwrap().score, 11);
        assert_eq!(table.get(child).unwrap().score, 33);
        assert_eq!(table.occupied, 2);
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn large_table_starts_empty_and_keeps_shared_writes() {
        let position = Position::new(Board::start(), Color::Black, Rule::Othello);
        let best = squares(position.board.moves()).next().unwrap();
        let mut table = TranspositionTable::new(64).unwrap();
        assert_eq!(table.buckets.len() * size_of::<Bucket>(), 64 * 1024 * 1024);
        assert!(table.get(position).is_none());
        {
            let shared = table.share();
            let mut worker = &shared;
            worker.store(position, 9, -64000, best, Bound::Exact);
        }
        let hit = table.get(position).unwrap();
        assert_eq!((hit.depth, hit.score, hit.best()), (9, -64000, best));
        assert_eq!(table.occupied, 1);
    }

    #[test]
    fn table_keeps_exact_and_tighter_bounds_at_equal_depth() {
        use Bound::{Exact, Lower, Upper};
        let position = Position::new(Board::start(), Color::Black, Rule::Othello);
        let mut moves = squares(position.board.moves());
        let first = moves.next().unwrap();
        let second = moves.next().unwrap();

        for (old, incoming, keep) in [
            ((6, 20, Exact), (6, 16, Lower), true),
            ((6, 20, Exact), (6, 24, Upper), true),
            ((6, 20, Lower), (6, 16, Lower), true),
            ((6, 20, Upper), (6, 24, Upper), true),
            ((6, 20, Lower), (6, 24, Lower), false),
            ((6, 20, Upper), (6, 16, Upper), false),
            ((6, 20, Lower), (6, 20, Lower), false),
            ((6, 20, Lower), (6, 24, Exact), false),
            ((6, 20, Exact), (7, 16, Lower), false),
            ((6, 20, Lower), (5, 24, Exact), true),
        ] {
            let mut table = TranspositionTable {
                buckets: Buckets::Heap(vec![Bucket::EMPTY]),
                ..TranspositionTable::default()
            };
            table.store(position, old.0, old.1, first, old.2);
            table.new_search();
            table.store(position, incoming.0, incoming.1, second, incoming.2);

            let ((depth, score, bound), square) = if keep {
                (old, first)
            } else {
                (incoming, second)
            };
            let hit = table.get(position).unwrap();
            assert_eq!((hit.depth, hit.score, hit.best()), (depth, score, square));
            assert_eq!(
                std::mem::discriminant(&hit.bound()),
                std::mem::discriminant(&bound)
            );
            assert_eq!(hit.generation, table.generation);
            assert_eq!(table.occupied, 1);
        }
    }

    #[test]
    fn upper_bounds_keep_the_cutoff_move_at_the_same_depth() {
        use Bound::{Lower, Upper};
        let position = Position::new(Board::start(), Color::Black, Rule::Othello);
        let mut moves = squares(position.board.moves());
        let cutoff = moves.next().unwrap();
        let fail_low = moves.next().unwrap();
        let mut table = TranspositionTable::new(1).unwrap();

        table.store(position, 6, 10, cutoff, Lower);
        for score in [15, 12] {
            table.store(position, 6, score, fail_low, Upper);
            let hit = table.get(position).unwrap();
            assert_eq!((hit.depth, hit.score, hit.best()), (6, score, cutoff));
            assert!(matches!(hit.bound(), Upper));
        }

        table.store(position, 7, 13, fail_low, Upper);
        let hit = table.get(position).unwrap();
        assert_eq!((hit.depth, hit.score, hit.best()), (7, 13, fail_low));
        assert!(matches!(hit.bound(), Upper));
    }
}
