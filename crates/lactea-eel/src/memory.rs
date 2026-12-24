//! megabuf / gmegabuf / reg00..reg99 storage (MemoryBuffer.c, TreeVariables.c).

use crate::ns::Dialect;
use crate::rng::{Mt, PROJECTM_DEFAULT_SEED};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

pub(crate) const BLOCKS: usize = 128;
pub(crate) const BLOCK_LEN: usize = 65536;
pub(crate) const BLOCK_MASK: usize = BLOCK_LEN - 1;
/// Number of addressable megabuf / gmegabuf slots (`128 * 65536`).
pub const MEM_ITEMS: usize = BLOCKS * BLOCK_LEN;
/// Bytes of one megabuf / gmegabuf block, the unit [`GlobalMemory::set_memory_budget`] counts in.
pub const MEM_BLOCK_BYTES: usize = BLOCK_LEN * 8;

/// State shared by every [`Context`](crate::Context) of one engine: `gmegabuf`, the
/// `reg00..reg99` globals and the `rand()` generator, plus the [`Dialect`] they all run.
///
/// Registers, gmegabuf and the `rand()` generator are relaxed atomics (no `unsafe`; a plain
/// load/store on mainstream targets, no lock).  The generator is one stream shared by all
/// memories created with [`sharing_rng_with`](Self::sharing_rng_with); the contexts that share
/// it run one at a time (drawing from several threads at once is memory-safe but the values are
/// unspecified).  The type is `Send + Sync`.
pub struct GlobalMemory {
    dialect: Dialect,
    regs: Arc<[AtomicU64; 100]>,
    blocks: Arc<Vec<OnceLock<Box<[AtomicU64]>>>>,
    rng: Arc<Mt>,
    budget: Budget,
}

/// Work limits a host set for the contexts on one [`GlobalMemory`]. `u64::MAX` / `usize::MAX` mean none and are never
/// decremented.
struct Budget {
    /// `loop()` / `while()` iterations granted by every [`GlobalMemory::refill_loop_budget`].
    loops: AtomicU64,
    loops_left: AtomicU64,
    /// A loop stopped early since the last refill.
    loops_cut: AtomicBool,
    /// megabuf / gmegabuf blocks granted by [`GlobalMemory::set_memory_budget`], and those still free.
    blocks: AtomicUsize,
    blocks_left: AtomicUsize,
    /// An allocation was refused.
    blocks_cut: AtomicBool,
}

impl Budget {
    fn unlimited() -> Self {
        Budget {
            loops: AtomicU64::new(u64::MAX),
            loops_left: AtomicU64::new(u64::MAX),
            loops_cut: AtomicBool::new(false),
            blocks: AtomicUsize::new(usize::MAX),
            blocks_left: AtomicUsize::new(usize::MAX),
            blocks_cut: AtomicBool::new(false),
        }
    }
}

impl Default for GlobalMemory {
    fn default() -> Self {
        Self::new()
    }
}

fn new_regs() -> Arc<[AtomicU64; 100]> {
    Arc::new(std::array::from_fn(|_| AtomicU64::new(0)))
}

fn new_blocks() -> Arc<Vec<OnceLock<Box<[AtomicU64]>>>> {
    Arc::new((0..BLOCKS).map(|_| OnceLock::new()).collect())
}

impl GlobalMemory {
    /// Empty memory with its own `rand()` stream seeded with [`PROJECTM_DEFAULT_SEED`],
    /// for [`Dialect::ProjectMEval`].
    pub fn new() -> Self {
        Self::with_dialect(Dialect::ProjectMEval)
    }

    /// Like [`new`](Self::new) for the given dialect.  Every [`Context`](crate::Context) created
    /// on this memory compiles and runs that dialect.
    pub fn with_dialect(dialect: Dialect) -> Self {
        GlobalMemory {
            dialect,
            regs: new_regs(),
            blocks: new_blocks(),
            rng: Arc::new(Mt::new(PROJECTM_DEFAULT_SEED)),
            budget: Budget::unlimited(),
        }
    }

    /// The dialect of the contexts built on this memory.
    pub fn dialect(&self) -> Dialect {
        self.dialect
    }

    /// Memory that draws `rand()` from the **same** stream as `other` and runs its dialect.
    ///
    /// projectm-eval's generator is one process-wide static: every preset loaded in a process
    /// (also two presets blending during a transition) advances the same sequence.  There
    /// `reg00..reg99` and gmegabuf are per preset (fresh here).  ns-eel2 keeps them as
    /// process-wide statics too, never cleared by a preset change, so for
    /// [`Dialect::NsEel2`] they are shared with `other` as well.
    pub fn sharing_rng_with(other: &GlobalMemory) -> Self {
        let (regs, blocks) = match other.dialect {
            Dialect::ProjectMEval => (new_regs(), new_blocks()),
            Dialect::NsEel2 => (Arc::clone(&other.regs), Arc::clone(&other.blocks)),
        };
        GlobalMemory {
            dialect: other.dialect,
            regs,
            blocks,
            rng: Arc::clone(&other.rng),
            budget: Budget::unlimited(),
        }
    }

    /// Memory of `dialect` that draws `rand()` from the **same** stream as `other` (like
    /// [`sharing_rng_with`](Self::sharing_rng_with)) but starts with its own, empty `reg00..reg99` and gmegabuf: a
    /// host that switches the dialect mid-run keeps one random sequence and loses the state of the other dialect.
    pub fn sharing_rng_with_dialect(other: &GlobalMemory, dialect: Dialect) -> Self {
        GlobalMemory {
            dialect,
            regs: new_regs(),
            blocks: new_blocks(),
            rng: Arc::clone(&other.rng),
            budget: Budget::unlimited(),
        }
    }

    /// Value of `reg00 + i`; `i >= 100` reads 0 (like [`gmem`](Self::gmem) out of range).
    pub fn reg(&self, i: usize) -> f64 {
        self.regs
            .get(i)
            .map_or(0.0, |r| f64::from_bits(r.load(Relaxed)))
    }

    /// Sets `reg00 + i`; `i >= 100` is ignored.
    pub fn set_reg(&self, i: usize, v: f64) {
        if let Some(r) = self.regs.get(i) {
            r.store(v.to_bits(), Relaxed);
        }
    }

    /// Reads gmegabuf slot `index` (does not allocate; unallocated / out of range reads 0).
    pub fn gmem(&self, index: usize) -> f64 {
        match self.blocks.get(index >> 16).and_then(|b| b.get()) {
            Some(b) => f64::from_bits(b[index & BLOCK_MASK].load(Relaxed)),
            None => 0.0,
        }
    }

    /// Writes gmegabuf slot `index`; out of range writes are ignored.
    pub fn set_gmem(&self, index: usize, v: f64) {
        if let Some(cell) = self.blocks.get(index >> 16) {
            let b = cell.get_or_init(alloc_block);
            b[index & BLOCK_MASK].store(v.to_bits(), Relaxed);
        }
    }

    /// Zeroes gmegabuf and reg00..reg99.
    pub fn reset(&self) {
        for r in self.regs.iter() {
            r.store(0, Relaxed);
        }
        for b in self.blocks.iter() {
            if let Some(b) = b.get() {
                for c in b.iter() {
                    c.store(0, Relaxed);
                }
            }
        }
    }

    /// Reseeds the shared `rand()` stream (see [`Context::set_rng_seed`](crate::Context::set_rng_seed)).
    pub fn set_rng_seed(&self, seed: u64) {
        self.rng.reseed(fold_seed(seed));
    }

    #[inline]
    pub(crate) fn rand_u32(&self) -> u32 {
        self.rng.next_u32()
    }

    /// Block `b`, allocated (512 KiB) on first access; `None` when the [memory budget](Self::set_memory_budget) refuses
    /// the allocation. Precondition: `b < BLOCKS`; callers take indices from `mem_index`, which rejects every other
    /// value.
    #[inline]
    pub(crate) fn block(&self, b: usize) -> Option<&[AtomicU64]> {
        let cell = &self.blocks[b];
        if let Some(block) = cell.get() {
            return Some(block);
        }
        self.take_block().then(|| &**cell.get_or_init(alloc_block))
    }

    /// Bound the `loop()` / `while()` iterations of every context on this memory: at most `iterations` from now until
    /// the next [`refill_loop_budget`](Self::refill_loop_budget), shared by all of them. `None` (the default)
    /// leaves only the fixed cap of 4,194,304 per run. A loop that finds the budget spent ends as if its count were
    /// reached, so a program always terminates and the outcome stays deterministic. `memcpy` and `memset` count as one
    /// iteration per 64 cells and do nothing once the budget cannot cover them.
    pub fn set_loop_budget(&self, iterations: Option<u64>) {
        let n = iterations.unwrap_or(u64::MAX);
        self.budget.loops.store(n, Relaxed);
        self.budget.loops_left.store(n, Relaxed);
        self.budget.loops_cut.store(false, Relaxed);
    }

    /// Grant the iterations of [`set_loop_budget`](Self::set_loop_budget) again (the engine does this every frame).
    pub fn refill_loop_budget(&self) {
        self.budget
            .loops_left
            .store(self.budget.loops.load(Relaxed), Relaxed);
        self.budget.loops_cut.store(false, Relaxed);
    }

    /// Whether a loop was cut short since the last refill.
    pub fn loop_budget_exhausted(&self) -> bool {
        self.budget.loops_cut.load(Relaxed)
    }

    /// Loop iterations run since the last refill (0 without a loop budget, which is not counted).
    pub fn loop_iterations_used(&self) -> u64 {
        let granted = self.budget.loops.load(Relaxed);
        if granted == u64::MAX {
            return 0;
        }
        granted - self.budget.loops_left.load(Relaxed).min(granted)
    }

    /// Bytes allocated against the memory budget and still held (0 without a memory budget, which is not counted).
    pub fn memory_used(&self) -> usize {
        let granted = self.budget.blocks.load(Relaxed);
        if granted == usize::MAX {
            return 0;
        }
        (granted - self.budget.blocks_left.load(Relaxed).min(granted)) * MEM_BLOCK_BYTES
    }

    /// Bound the megabuf and gmegabuf memory the contexts on this memory may allocate from now on, in bytes, rounded
    /// down to [`MEM_BLOCK_BYTES`]. `None` (the default) is unlimited: each context may then hold up to
    /// [`MEM_ITEMS`] doubles (64 MiB), and one preset has dozens of contexts. Once the budget is spent, writes to
    /// unallocated blocks are dropped and those slots read 0, as out-of-range indices do.
    pub fn set_memory_budget(&self, bytes: Option<usize>) {
        let blocks = bytes.map_or(usize::MAX, |b| b / MEM_BLOCK_BYTES);
        self.budget.blocks.store(blocks, Relaxed);
        self.budget.blocks_left.store(blocks, Relaxed);
        self.budget.blocks_cut.store(false, Relaxed);
    }

    /// Whether the memory budget refused an allocation.
    pub fn memory_budget_exhausted(&self) -> bool {
        self.budget.blocks_cut.load(Relaxed)
    }

    /// `n` loop iterations at once, all or nothing: a budget that cannot cover them is spent by the attempt.
    pub(crate) fn take_loop_iterations(&self, n: u64) -> bool {
        let left = self.budget.loops_left.load(Relaxed);
        if left == u64::MAX {
            return true;
        }
        if left < n {
            self.budget.loops_cut.store(true, Relaxed);
        }
        self.budget
            .loops_left
            .store(left.saturating_sub(n), Relaxed);
        left >= n
    }

    /// One loop iteration from the budget; `false` = spent, stop the loop.
    #[inline]
    pub(crate) fn take_loop_iteration(&self) -> bool {
        let left = self.budget.loops_left.load(Relaxed);
        if left == u64::MAX {
            return true;
        }
        if left == 0 {
            self.budget.loops_cut.store(true, Relaxed);
            return false;
        }
        self.budget.loops_left.store(left - 1, Relaxed);
        true
    }

    /// One block from the memory budget; `false` = refused.
    pub(crate) fn take_block(&self) -> bool {
        let left = self.budget.blocks_left.load(Relaxed);
        if left == usize::MAX {
            return true;
        }
        if left == 0 {
            self.budget.blocks_cut.store(true, Relaxed);
            return false;
        }
        self.budget.blocks_left.store(left - 1, Relaxed);
        true
    }

    /// Return `n` freed blocks to the memory budget.
    pub(crate) fn release_blocks(&self, n: usize) {
        let left = self.budget.blocks_left.load(Relaxed);
        if left != usize::MAX {
            self.budget
                .blocks_left
                .store(left.saturating_add(n), Relaxed);
        }
    }

    /// [`gmem`](Self::gmem) for an index already validated by `mem_index`.
    #[inline]
    pub(crate) fn gmem_get(&self, idx: u32) -> f64 {
        self.gmem(idx as usize)
    }
}

pub(crate) fn fold_seed(seed: u64) -> u32 {
    (seed ^ (seed >> 32)) as u32
}

fn alloc_block() -> Box<[AtomicU64]> {
    (0..BLOCK_LEN).map(|_| AtomicU64::new(0)).collect()
}

/// Per-context megabuf: 128 lazily allocated blocks of 65536 doubles.
///
/// Index arguments of `get`/`set`/`ensure` must already be validated by `mem_index` (block
/// index `< BLOCKS`); anything else is a caller bug and panics.
pub(crate) struct LocalMem {
    blocks: Vec<Option<Box<[f64]>>>,
}

impl LocalMem {
    pub(crate) fn new() -> Self {
        LocalMem {
            blocks: (0..BLOCKS).map(|_| None).collect(),
        }
    }

    /// Frees every block and returns it to `global`'s memory budget.
    pub(crate) fn clear(&mut self, global: &GlobalMemory) {
        let n = self.blocks.iter().flatten().count();
        self.blocks.fill(None);
        global.release_blocks(n);
    }

    #[inline]
    pub(crate) fn get(&self, idx: u32) -> f64 {
        let idx = idx as usize;
        match &self.blocks[idx >> 16] {
            Some(b) => b[idx & BLOCK_MASK],
            None => 0.0,
        }
    }

    /// Writes slot `idx`; a write the memory budget of `global` cannot allocate for is dropped.
    #[inline]
    pub(crate) fn set(&mut self, idx: u32, v: f64, global: &GlobalMemory) {
        let idx = idx as usize;
        if let Some(b) = alloc_local(&mut self.blocks[idx >> 16], global) {
            b[idx & BLOCK_MASK] = v;
        }
    }

    /// Read helper for embedders / tests: out of range or unallocated reads 0.
    pub(crate) fn peek(&self, idx: usize) -> f64 {
        match self.blocks.get(idx >> 16) {
            Some(Some(b)) => b[idx & BLOCK_MASK],
            _ => 0.0,
        }
    }

    /// The `(dest, src, count)` that `memcpy` moves, clipped to the buffer as `prjm_eval_memory_copy` does; `None` if
    /// nothing is left. The arguments are already converted with `(int32_t)(x + 0.0001)`.
    pub(crate) fn copy_range(dest: i32, src: i32, count: i32) -> Option<(usize, usize, usize)> {
        // `i64`: the C code overflows `int32_t` here for offsets near its limits
        let (dest, src) = (i64::from(dest), i64::from(src));
        let skip = (-dest).max(-src).max(0);
        let (dest, src) = (dest + skip, src + skip);
        let count = (i64::from(count) - skip).min(MEM_ITEMS as i64 - dest.max(src));
        (count > 0).then_some((dest as usize, src as usize, count as usize))
    }

    /// The `(dest, count)` that `memset` fills, clipped like [`copy_range`](Self::copy_range).
    pub(crate) fn fill_range(dest: i32, count: i32) -> Option<(usize, usize)> {
        Self::copy_range(dest, dest, count).map(|(dest, _, count)| (dest, count))
    }

    /// `prjm_eval_memory_copy`; the range comes from [`copy_range`](Self::copy_range).
    pub(crate) fn copy(
        &mut self,
        mut dest: usize,
        mut src: usize,
        mut count: usize,
        global: &GlobalMemory,
    ) {
        while count > 0 {
            let (sb, so) = (src >> 16, src & BLOCK_MASK);
            let (db, d_o) = (dest >> 16, dest & BLOCK_MASK);
            let n = count.min(BLOCK_LEN - so).min(BLOCK_LEN - d_o);
            // An unallocated source reads as zeros: zero the destination if it exists, but
            // never allocate a block only to hold zeros.
            if sb == db {
                if let Some(b) = self.blocks[sb].as_mut() {
                    b.copy_within(so..so + n, d_o);
                }
            } else {
                // Distinct blocks never overlap: borrow both through one split.
                let (lo, hi) = self.blocks.split_at_mut(sb.max(db));
                let (s, d) = if sb < db {
                    (&lo[sb], &mut hi[0])
                } else {
                    (&hi[0], &mut lo[db])
                };
                match s {
                    Some(s) => {
                        if let Some(d) = alloc_local(d, global) {
                            d[d_o..d_o + n].copy_from_slice(&s[so..so + n]);
                        }
                    }
                    None => {
                        if let Some(d) = d {
                            d[d_o..d_o + n].fill(0.0);
                        }
                    }
                }
            }
            src += n;
            dest += n;
            count -= n;
        }
    }

    /// `prjm_eval_memory_set`; the range comes from [`fill_range`](Self::fill_range).
    pub(crate) fn fill(
        &mut self,
        mut dest: usize,
        mut count: usize,
        val: f64,
        global: &GlobalMemory,
    ) {
        // Zero fill of an unallocated block changes nothing: skip the 512 KiB allocation.
        let zero = val.to_bits() == 0;
        while count > 0 {
            let blk = dest >> 16;
            let off = dest & BLOCK_MASK;
            let n = count.min(BLOCK_LEN - off);
            let slot = &mut self.blocks[blk];
            if (!zero || slot.is_some())
                && let Some(b) = alloc_local(slot, global)
            {
                b[off..off + n].fill(val);
            }
            count -= n;
            dest += n;
        }
    }
}

/// The block in `slot`, allocated from `global`'s memory budget if it is not yet; `None` when the budget refuses.
fn alloc_local<'a>(
    slot: &'a mut Option<Box<[f64]>>,
    global: &GlobalMemory,
) -> Option<&'a mut Box<[f64]>> {
    if slot.is_none() {
        if !global.take_block() {
            return None;
        }
        *slot = Some(vec![0.0; BLOCK_LEN].into_boxed_slice());
    }
    slot.as_mut()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn allocated(m: &LocalMem) -> usize {
        m.blocks.iter().flatten().count()
    }

    #[test]
    fn zero_traffic_does_not_allocate() {
        let g = GlobalMemory::new();
        let mut m = LocalMem::new();
        assert_eq!(m.get(70_000), 0.0);
        m.fill(0, 200_000, 0.0, &g);
        m.copy(70_000, 0, 1000, &g);
        assert_eq!(allocated(&m), 0);
        m.set(5, 3.0, &g);
        m.copy(65_536, 70_000, 4, &g); // unallocated source, unallocated destination
        assert_eq!(allocated(&m), 1);
        m.copy(0, 70_000, 8, &g); // unallocated source zeroes an allocated destination
        assert_eq!(m.peek(5), 0.0);
        assert_eq!(allocated(&m), 1);
    }

    #[test]
    fn copy_and_fill_still_move_values() {
        let g = GlobalMemory::new();
        let mut m = LocalMem::new();
        m.fill(65_530, 12, 2.5, &g);
        m.copy(200_000, 65_530, 12, &g);
        assert_eq!(m.peek(200_000), 2.5);
        assert_eq!(m.peek(200_011), 2.5);
        assert_eq!(m.peek(200_012), 0.0);
    }
}
