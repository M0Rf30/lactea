//! The loop and memory budgets of a [`GlobalMemory`], shared by the contexts on it.

use lactea_eel::{Context, Dialect, GlobalMemory};
use std::sync::Arc;

#[test]
fn loop_budget_bounds_nested_loops() {
    let gm = Arc::new(GlobalMemory::new());
    let mut cx = Context::new(gm.clone());
    let n = cx.var("n");
    // 2^40 iterations unbounded; the budget ends it after 1000 body runs
    let p = cx
        .compile("loop(1048576, loop(1048576, n = n + 1));")
        .unwrap();
    gm.set_loop_budget(Some(1000));
    let t = std::time::Instant::now();
    cx.run(&p);
    assert!(t.elapsed() < std::time::Duration::from_secs(5));
    // the outer loop's runs count too: 1000 iterations in all, the inner body ran 999 times
    assert_eq!(cx.get(n), 999.0);
    assert!(gm.loop_budget_exhausted());

    gm.refill_loop_budget();
    assert!(!gm.loop_budget_exhausted());
    cx.set(n, 0.0);
    let small = cx.compile("loop(10, n = n + 1);").unwrap();
    cx.run(&small);
    assert_eq!(cx.get(n), 10.0);
    assert!(!gm.loop_budget_exhausted());
}

#[test]
fn loop_budget_bounds_while_and_is_shared_by_contexts() {
    for dialect in [Dialect::ProjectMEval, Dialect::NsEel2] {
        let gm = Arc::new(GlobalMemory::with_dialect(dialect));
        gm.set_loop_budget(Some(100));
        let (mut a, mut b) = (Context::new(gm.clone()), Context::new(gm.clone()));
        let (na, nb) = (a.var("n"), b.var("n"));
        let pa = a.compile("while(n = n + 1; 1);").unwrap();
        let pb = b.compile("while(n = n + 1; 1);").unwrap();
        a.run(&pa);
        b.run(&pb);
        // `while` runs its body once before it repeats; the repeats share the 100 iterations
        assert_eq!(a.get(na) + b.get(nb), 102.0, "{dialect:?}");
    }
}

#[test]
fn without_a_shared_budget_only_the_cap_per_run_applies() {
    let mut cx = Context::new(Arc::new(GlobalMemory::new()));
    let n = cx.var("n");
    let p = cx.compile("loop(2000, loop(2000, n = n + 1));").unwrap();
    // twice: the cap of 4,194,304 is per run
    cx.run(&p);
    cx.run(&p);
    assert_eq!(cx.get(n), 8_000_000.0);
}

#[test]
fn memory_budget_drops_writes_beyond_it() {
    let gm = Arc::new(GlobalMemory::new());
    gm.set_memory_budget(Some(2 * lactea_eel::MEM_BLOCK_BYTES));
    let (mut a, mut b) = (Context::new(gm.clone()), Context::new(gm.clone()));
    // one block in each context: the budget of two is spent
    let pa = a.compile("megabuf(0) = 1; x = megabuf(0);").unwrap();
    let pb = b
        .compile("megabuf(65536) = 2; x = megabuf(65536);")
        .unwrap();
    a.run(&pa);
    b.run(&pb);
    assert_eq!((a.megabuf(0), b.megabuf(65536)), (1.0, 2.0));
    assert!(!gm.memory_budget_exhausted());
    // a third block (local or global) is refused: the write is dropped, the slot reads 0
    let pc = a
        .compile("megabuf(200000) = 3; gmegabuf(0) = 4; y = megabuf(200000) + gmegabuf(0);")
        .unwrap();
    let y = a.var("y");
    a.run(&pc);
    assert_eq!(a.get(y), 0.0);
    assert!(gm.memory_budget_exhausted());
    // writes into blocks already held still land
    let pd = a.compile("megabuf(5) = 7;").unwrap();
    a.run(&pd);
    assert_eq!(a.megabuf(5), 7.0);
    // freeing a context's memory returns its blocks
    a.free_memory();
    let pe = b.compile("megabuf(300000) = 9;").unwrap();
    b.run(&pe);
    assert_eq!(b.megabuf(300000), 9.0);
}

#[test]
fn memory_budget_bounds_memset() {
    let gm = Arc::new(GlobalMemory::new());
    gm.set_memory_budget(Some(lactea_eel::MEM_BLOCK_BYTES));
    let mut cx = Context::new(gm.clone());
    // all 128 blocks (64 MiB) unbounded; one block with the budget
    let p = cx.compile("memset(0, 1, 8388608);").unwrap();
    cx.run(&p);
    assert_eq!(cx.megabuf(0), 1.0);
    assert_eq!(cx.megabuf(65536), 0.0);
    assert!(gm.memory_budget_exhausted());
}
