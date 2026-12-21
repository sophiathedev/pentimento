use std::collections::TryReserveError;
use std::mem::size_of;
use std::sync::Mutex;

use crate::board::{Board, Color, Square, squares};
use crate::perft::Rule;

pub const DEFAULT_HASH_MIB: usize = 64;
pub const MAX_HASH_MIB: usize = 1024;

const KEYS: [u64; 131] = zobrist_keys();
const FLIPS: [u64; 64] = flip_keys();
const TURN: u64 = KEYS[128];
const REVERSI: u64 = KEYS[129];
const STATIC_LEAVES: u64 = KEYS[130];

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
    pub(crate) fn play(self, square: Square, keyed: bool) -> Self {
        let flipped = self.board.flips(square);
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
            side: self.side.other(),
            quiescence: self.quiescence,
            previous_square: Some(square.index() as u8),
        }
    }

    pub(crate) fn passed(self) -> Self {
        Self {
            board: self.board.passed(),
            key: self.key ^ TURN,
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

#[derive(Clone, Copy)]
pub(crate) enum Bound {
    Exact,
    Upper,
    Lower,
}

#[derive(Clone, Copy)]
pub(crate) struct Entry {
    discs: (u64, u64),
    pub score: i32,
    pub depth: u8,
    square: u8,
    pub bound: Bound,
    generation: u8,
}

impl Entry {
    const EMPTY: Self = Self {
        discs: (0, 0),
        score: 0,
        depth: 0,
        square: 0,
        bound: Bound::Exact,
        generation: 0,
    };

    pub(crate) fn best(self) -> Square {
        Square::from_index(self.square)
    }
}

const WAYS: usize = 4;

// A bucket fits in one cache line on Apple Silicon.
#[repr(C, align(128))]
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
    fn find(&self, position: Position) -> Option<usize> {
        (0..WAYS).find(|&slot| {
            self.keys[slot] == position.key
                && self.entries[slot].depth != 0
                && self.entries[slot].discs == position.board.bitboards()
        })
    }

    fn store(&mut self, position: Position, mut incoming: Entry) -> bool {
        let (slot, inserted) = if let Some(slot) = self.find(position) {
            let entry = &mut self.entries[slot];
            let weaker_bound = entry.depth == incoming.depth
                && match (entry.bound, incoming.bound) {
                    (Bound::Exact, Bound::Lower | Bound::Upper) => true,
                    (Bound::Lower, Bound::Lower) => incoming.score < entry.score,
                    (Bound::Upper, Bound::Upper) => incoming.score > entry.score,
                    _ => false,
                };
            if entry.depth > incoming.depth || weaker_bound {
                entry.generation = incoming.generation;
                return false;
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
        incoming.discs = position.board.bitboards();
        self.keys[slot] = position.key;
        self.entries[slot] = incoming;
        inserted
    }
}

pub(crate) trait SearchTable {
    const SHARED: bool = false;
    fn get(&self, position: Position) -> Option<Entry>;
    fn store(&mut self, position: Position, depth: u8, score: i32, best: Square, bound: Bound);
}

#[derive(Default)]
pub struct TranspositionTable {
    buckets: Vec<Bucket>,
    occupied: usize,
    generation: u8,
}

impl TranspositionTable {
    pub fn new(mib: usize) -> Result<Self, TryReserveError> {
        let count = mib.saturating_mul(1024 * 1024) / size_of::<Bucket>();
        let mut buckets = Vec::new();
        buckets.try_reserve_exact(count)?;
        buckets.resize(count, Bucket::EMPTY);
        Ok(Self {
            buckets,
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
        ((u128::from(key) * self.buckets.len() as u128) >> 64) as usize
    }

    #[inline]
    pub(crate) fn get(&self, position: Position) -> Option<Entry> {
        let bucket = self.buckets.get(self.index(position.key))?;
        Some(bucket.entries[bucket.find(position)?])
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
                square: best.index() as u8,
                bound,
                generation,
                ..Entry::EMPTY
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
    occupied: &'a mut usize,
}

impl SharedTable<'_> {
    fn index(&self, position: Position) -> (usize, usize) {
        let index = ((u128::from(position.key) * self.len as u128) >> 64) as usize;
        (index >> self.shard_shift, index & self.shard_mask)
    }
}

impl SearchTable for &SharedTable<'_> {
    const SHARED: bool = true;

    fn get(&self, position: Position) -> Option<Entry> {
        let (shard, offset) = self.index(position);
        let shard = self.shards.get(shard)?.lock().unwrap();
        let bucket = &shard.buckets[offset];
        Some(bucket.entries[bucket.find(position)?])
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
                square: best.index() as u8,
                bound,
                generation: self.generation,
                ..Entry::EMPTY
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
        assert_eq!(size_of::<Bucket>(), 128);
        assert_eq!(large.buckets.len() * size_of::<Bucket>(), 3 * 1024 * 1024);
        let mut table = TranspositionTable {
            buckets: vec![Bucket::EMPTY],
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
            ((6, 20, Lower), (6, 24, Upper), false),
            ((6, 20, Lower), (6, 24, Exact), false),
            ((6, 20, Exact), (7, 16, Lower), false),
            ((6, 20, Lower), (5, 24, Exact), true),
        ] {
            let mut table = TranspositionTable {
                buckets: vec![Bucket::EMPTY],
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
                std::mem::discriminant(&hit.bound),
                std::mem::discriminant(&bound)
            );
            assert_eq!(hit.generation, table.generation);
            assert_eq!(table.occupied, 1);
        }
    }
}
