use crate::{DISC_UNIT, label_move};
use pentimento::board::Board;
use pentimento::{solver, tt::TranspositionTable};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub(super) const MAX_LABEL_DEPTH: u8 = 24;
const HASH_MIB: usize = 32;
const RECORD_BYTES: usize = 18;

pub(super) struct DeepLabels {
    prior: HashMap<(u64, u64), i16>,
    file: Mutex<File>,
    done: AtomicUsize,
    total: usize,
    depth: u8,
}

impl DeepLabels {
    pub(super) fn open(output: &Path, total: usize, depth: u8) -> io::Result<Self> {
        // A rebuild can change the teacher or its embedded eval.
        let mut fingerprint = DefaultHasher::new();
        std::fs::read(std::env::current_exe()?)?.hash(&mut fingerprint);
        let path = output.join(format!("depth{depth}-{:016x}.labels", fingerprint.finish()));
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
        file.try_lock().map_err(io::Error::from)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        let (records, partial) = bytes.as_chunks::<RECORD_BYTES>();
        if !partial.is_empty() {
            file.set_len((records.len() * RECORD_BYTES) as u64)?;
            file.seek(SeekFrom::End(0))?;
        }
        let prior = records
            .iter()
            .map(|record| {
                let player = u64::from_le_bytes(record[..8].try_into().unwrap());
                let opponent = u64::from_le_bytes(record[8..16].try_into().unwrap());
                let score = i16::from_le_bytes(record[16..].try_into().unwrap());
                ((player, opponent), score)
            })
            .collect::<HashMap<_, _>>();
        eprintln!(
            "depth{depth} labels total={total} cached={} hash_mib={HASH_MIB} checkpoint={}",
            prior.len(),
            path.display()
        );
        Ok(Self {
            prior,
            file: Mutex::new(file),
            done: AtomicUsize::new(0),
            total,
            depth,
        })
    }

    pub(super) fn label(&self, child: Board) -> io::Result<i16> {
        let start = Instant::now();
        let (player, opponent) = child.bitboards();
        let empties = 64 - child.count();
        let cached = self.prior.get(&(player, opponent)).copied();
        let score = match cached {
            Some(score) => score,
            None => {
                let score = if empties <= u32::from(self.depth).min(solver::MAX_EMPTIES) {
                    i16::from(solver::solve(child).unwrap().margin) * DISC_UNIT
                } else {
                    // Restarting the trainer must give the same search from a cold table.
                    let mut table = TranspositionTable::new(HASH_MIB).map_err(io::Error::other)?;
                    label_move(child, self.depth, &mut table)
                };
                let mut record = [0; RECORD_BYTES];
                record[..8].copy_from_slice(&player.to_le_bytes());
                record[8..16].copy_from_slice(&opponent.to_le_bytes());
                record[16..].copy_from_slice(&score.to_le_bytes());
                self.file.lock().unwrap().write_all(&record)?;
                score
            }
        };
        let done = self.done.fetch_add(1, Ordering::Relaxed) + 1;
        if done <= 12 || done.is_multiple_of(25) || done == self.total {
            eprintln!(
                "depth{} {done}/{} labels empties={empties} cached={} last_seconds={:.3}",
                self.depth,
                self.total,
                cached.is_some(),
                start.elapsed().as_secs_f64(),
            );
        }
        Ok(score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pentimento::board::Color;

    #[test]
    fn resumes_a_proven_label_after_an_incomplete_record() {
        let path = std::env::temp_dir().join(format!(
            "pentimento-depth24-checkpoint-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&path).unwrap();
        let board = Board::from_diagram(
            "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXO-",
            Color::Black,
        )
        .unwrap();
        let labels = DeepLabels::open(&path, 1, 18).unwrap();
        let score = labels.label(board).unwrap();
        assert_eq!(score, 64 * DISC_UNIT);
        labels.file.lock().unwrap().write_all(&[1, 2]).unwrap();
        drop(labels);

        let resumed = DeepLabels::open(&path, 1, 18).unwrap();
        assert_eq!(resumed.prior.get(&board.bitboards()), Some(&score));
        assert_eq!(resumed.label(board).unwrap(), score);
        assert_eq!(
            resumed.file.lock().unwrap().metadata().unwrap().len(),
            RECORD_BYTES as u64
        );
        drop(resumed);
        let other_depth = DeepLabels::open(&path, 1, 24).unwrap();
        assert!(other_depth.prior.is_empty());
        drop(other_depth);
        std::fs::remove_dir_all(path).unwrap();
    }
}
