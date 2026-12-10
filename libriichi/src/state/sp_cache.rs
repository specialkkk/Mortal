//! Process-wide cache for single-player EV tables (the v4 "sp" features).
//!
//! Computing these tables dominates the CPU cost of self-play with v4
//! observations, and the same decision point is encoded twice in a training
//! loop: once by the arena while playing and once more by `GameplayLoader`
//! when the logs are turned into training samples. With the cache enabled the
//! second encoding is a lookup. Disabled (capacity 0) by default; the key is
//! the exact calculator input, so cached results are identical to recomputed
//! ones.
use crate::algo::sp::Candidate;
use crate::py_helper::add_submodule;

use std::collections::VecDeque;
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use ahash::{AHashMap, RandomState};
use parking_lot::Mutex;
use pyo3::prelude::*;

const SHARDS: usize = 64;

#[derive(Default)]
struct Shard {
    map: AHashMap<Vec<u8>, Vec<Candidate>>,
    order: VecDeque<Vec<u8>>,
}

struct SpCache {
    shards: Vec<Mutex<Shard>>,
    capacity_per_shard: AtomicUsize,
    hits: AtomicU64,
    misses: AtomicU64,
    hasher: RandomState,
}

static CACHE: LazyLock<SpCache> = LazyLock::new(|| SpCache {
    shards: (0..SHARDS).map(|_| Mutex::new(Shard::default())).collect(),
    capacity_per_shard: AtomicUsize::new(0),
    hits: AtomicU64::new(0),
    misses: AtomicU64::new(0),
    hasher: RandomState::with_seeds(1, 2, 3, 4),
});

#[inline]
pub(crate) fn enabled() -> bool {
    CACHE.capacity_per_shard.load(Ordering::Relaxed) > 0
}

fn shard_of(key: &[u8]) -> usize {
    let mut h = CACHE.hasher.build_hasher();
    key.hash(&mut h);
    (h.finish() as usize) % SHARDS
}

pub(crate) fn get(key: &[u8]) -> Option<Vec<Candidate>> {
    let ret = CACHE.shards[shard_of(key)].lock().map.get(key).cloned();
    if ret.is_some() {
        CACHE.hits.fetch_add(1, Ordering::Relaxed);
    } else {
        CACHE.misses.fetch_add(1, Ordering::Relaxed);
    }
    ret
}

pub(crate) fn put(key: Vec<u8>, value: &[Candidate]) {
    let cap = CACHE.capacity_per_shard.load(Ordering::Relaxed);
    if cap == 0 {
        return;
    }
    let mut shard = CACHE.shards[shard_of(&key)].lock();
    if shard.map.contains_key(&key) {
        return;
    }
    while shard.map.len() >= cap {
        match shard.order.pop_front() {
            Some(old) => {
                shard.map.remove(&old);
            }
            None => break,
        }
    }
    shard.order.push_back(key.clone());
    shard.map.insert(key, value.to_vec());
}

/// Enable the cache with room for about `capacity` decision points (0
/// disables and clears it). One entry is a few KB.
#[pyfunction]
fn configure(capacity: usize) {
    CACHE
        .capacity_per_shard
        .store(capacity.div_ceil(SHARDS), Ordering::Relaxed);
    if capacity == 0 {
        clear();
    }
}

/// Drop all entries and reset the counters.
#[pyfunction]
fn clear() {
    for s in &CACHE.shards {
        let mut s = s.lock();
        s.map.clear();
        s.order.clear();
    }
    CACHE.hits.store(0, Ordering::Relaxed);
    CACHE.misses.store(0, Ordering::Relaxed);
}

/// Returns (entries, hits, misses).
#[pyfunction]
fn stats() -> (usize, u64, u64) {
    let entries = CACHE.shards.iter().map(|s| s.lock().map.len()).sum();
    (
        entries,
        CACHE.hits.load(Ordering::Relaxed),
        CACHE.misses.load(Ordering::Relaxed),
    )
}

pub(crate) fn register_module(
    py: Python<'_>,
    prefix: &str,
    super_mod: &Bound<'_, PyModule>,
) -> PyResult<()> {
    let m = PyModule::new(py, "sp_cache")?;
    m.add_function(wrap_pyfunction!(configure, &m)?)?;
    m.add_function(wrap_pyfunction!(clear, &m)?)?;
    m.add_function(wrap_pyfunction!(stats, &m)?)?;
    add_submodule(py, prefix, super_mod, &m)
}
