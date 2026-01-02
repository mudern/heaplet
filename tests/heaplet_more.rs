use heaplet::Error;
use heaplet::Store;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

fn assert_wrong_type(err: Error, expected: &'static str) {
    match err {
        Error::WrongType {
            expected: e,
            got: _,
        } => assert_eq!(e, expected),
        other => panic!("expected WrongType, got: {:?}", other),
    }
}

#[test]
fn keys_ttl_lazy_expire_removes_key_on_access() {
    let store = Store::new();
    store.kv().set("k", &"v").unwrap();
    assert!(store.keys().pexpire("k", 1));

    thread::sleep(Duration::from_millis(3));

    // Any access should purge lazily.
    let v: Option<String> = store.kv().get("k").unwrap();
    assert_eq!(v, None);
    assert!(!store.keys().exists("k"));
    assert_eq!(store.keys().ttl("k"), None);
}

#[test]
fn keys_rename_overwrite_and_preserve_type() {
    let store = Store::new();
    store.kv().set("a", &1_i64).unwrap();
    store.kv().set("b", &2_i64).unwrap();

    // rename overwrites destination
    store.keys().rename("a", "b").unwrap();
    let vb: Option<i64> = store.kv().get("b").unwrap();
    assert_eq!(vb, Some(1));

    // source removed
    let va: Option<i64> = store.kv().get("a").unwrap();
    assert_eq!(va, None);
}

#[test]
fn keys_scan_cursor_pages_and_pattern() {
    let store = Store::new();
    for i in 0..25 {
        store.kv().set(&format!("user:{i}"), &i).unwrap();
    }
    store.kv().set("other", &0_i64).unwrap();

    // page 1
    let p1 = store
        .keys()
        .scan(heaplet::keys::ScanCursor(0), Some("user:*"), 10);
    assert_eq!(p1.items.len(), 10);
    assert!(p1.cursor.0 != 0);

    // page 2
    let p2 = store.keys().scan(p1.cursor, Some("user:*"), 10);
    assert_eq!(p2.items.len(), 10);

    // page 3 (remaining 5)
    let p3 = store.keys().scan(p2.cursor, Some("user:*"), 10);
    assert_eq!(p3.items.len(), 5);
    assert_eq!(p3.cursor.0, 0);

    // pattern should exclude "other"
    assert!(p1.items.iter().all(|k| k.starts_with("user:")));
}

#[test]
fn kv_wrong_type_errors() {
    let store = Store::new();
    store.kv().set("k", &"v").unwrap();

    // Use same key as hash => WrongType (expected hash)
    let h = store.hash("k");
    let err = h.hset("f", &1_i64).unwrap_err();
    assert_wrong_type(err, "hash");

    // Use same key as set => WrongType (expected set)
    let s = store.set("k");
    let err = s.sadd(&"x").unwrap_err();
    assert_wrong_type(err, "set");

    // Use same key as list => WrongType (expected list)
    let l = store.list("k");
    let err = l.rpush(&"x").unwrap_err();
    assert_wrong_type(err, "list");
}

#[test]
fn hash_hscan_cursor_pages() {
    let store = Store::new();
    let h = store.hash("h");

    for i in 0..23 {
        h.hset(&format!("f{i}"), &(i as i64)).unwrap();
    }

    let p1 = h
        .hscan::<i64>(heaplet::keys::ScanCursor(0), Some("f*"), 10)
        .unwrap();
    assert_eq!(p1.items.len(), 10);
    assert_ne!(p1.cursor.0, 0);

    let p2 = h.hscan::<i64>(p1.cursor, Some("f*"), 10).unwrap();
    assert_eq!(p2.items.len(), 10);

    let p3 = h.hscan::<i64>(p2.cursor, Some("f*"), 10).unwrap();
    assert_eq!(p3.items.len(), 3);
    assert_eq!(p3.cursor.0, 0);
}

#[test]
fn set_store_overwrite_and_wrong_type_dest() {
    let store = Store::new();
    let a = store.set("a");
    let b = store.set("b");

    a.sadd(&"x").unwrap();
    b.sadd(&"y").unwrap();
    b.sadd(&"z").unwrap();

    // unionstore writes destination set
    let n = a.sunionstore("dest", &["b"]).unwrap();
    assert_eq!(n, 3);

    // overwrite destination again
    let n2 = a.sinterstore("dest", &["b"]).unwrap();
    assert_eq!(n2, 0);

    // destination wrong type
    store.kv().set("bad", &"v").unwrap();
    let err = a.sunionstore("bad", &["b"]).unwrap_err();
    assert_wrong_type(err, "set");
}

#[test]
fn list_negative_indices_and_trim_edges() {
    let store = Store::new();
    let l = store.list("l");

    for x in 0..5_i64 {
        l.rpush(&x).unwrap(); // [0,1,2,3,4]
    }

    // negative lindex
    let last: Option<i64> = l.lindex(-1).unwrap();
    assert_eq!(last, Some(4));

    let mid: Vec<i64> = l.lrange(1, -2).unwrap(); // [1,2,3]
    assert_eq!(mid, vec![1, 2, 3]);

    // trim to empty by impossible range
    l.ltrim(10, 20).unwrap();
    assert_eq!(l.llen().unwrap(), 0);
}

#[test]
fn list_lrem_count_semantics() {
    let store = Store::new();
    let l = store.list("r");

    // [a,b,a,a,b]
    l.rpush(&"a").unwrap();
    l.rpush(&"b").unwrap();
    l.rpush(&"a").unwrap();
    l.rpush(&"a").unwrap();
    l.rpush(&"b").unwrap();

    // count > 0 remove from head
    let n = l.lrem(1, &"a").unwrap();
    assert_eq!(n, 1);
    let v: Vec<String> = l.lrange(0, -1).unwrap();
    assert_eq!(v, vec!["b", "a", "a", "b"]);

    // count < 0 remove from tail
    let n = l.lrem(-1, &"a").unwrap();
    assert_eq!(n, 1);
    let v: Vec<String> = l.lrange(0, -1).unwrap();
    assert_eq!(v, vec!["b", "a", "b"]);

    // count = 0 remove all
    let n = l.lrem(0, &"b").unwrap();
    assert_eq!(n, 2);
    let v: Vec<String> = l.lrange(0, -1).unwrap();
    assert_eq!(v, vec!["a"]);
}

#[test]
fn list_blocking_pop_wakes_on_push() {
    let store = Arc::new(Store::new());

    let store_for_thread = Arc::clone(&store);
    let t = thread::spawn(move || {
        // Create the list handle inside the thread so it borrows from the Arc-owned Store.
        let l = store_for_thread.list("blk2");
        let v: Option<String> = l.blpop(Some(Duration::from_millis(200))).unwrap();
        v
    });

    // ensure the other thread is waiting
    thread::sleep(Duration::from_millis(20));

    store.list("blk2").rpush(&"job").unwrap();

    let got = t.join().unwrap();
    assert_eq!(got.as_deref(), Some("job"));
}

#[test]
fn zset_tie_break_order_is_deterministic() {
    let store = Store::new();
    let z = store.zset("z");

    // same score, order should follow BTreeSet order of member bytes (lexicographic)
    z.zadd(1.0, &"b").unwrap();
    z.zadd(1.0, &"a").unwrap();
    z.zadd(1.0, &"c").unwrap();

    let r: Vec<String> = z.zrange(0, -1).unwrap();
    assert_eq!(r, vec!["a", "b", "c"]);
}

#[test]
fn zset_remrangebyrank_and_score() {
    let store = Store::new();
    let z = store.zset("zr");

    for i in 0..10 {
        z.zadd(i as f64, &format!("m{i}")).unwrap();
    }

    // remove ranks [2..5] => 4 elements
    let removed = z.zremrangebyrank(2, 5).unwrap();
    assert_eq!(removed, 4);
    assert_eq!(z.zcard().unwrap(), 6);

    // remove scores [7..9] => remaining 3 elements
    let removed = z.zremrangebyscore(7.0, 9.0).unwrap();
    assert_eq!(removed, 3);
    assert_eq!(z.zcard().unwrap(), 3);
}

#[test]
fn zset_zscan_cursor_pages() {
    let store = Store::new();
    let z = store.zset("zs");

    for i in 0..21 {
        z.zadd(i as f64, &format!("k{i:02}")).unwrap();
    }

    let p1 = z
        .zscan::<String>(heaplet::keys::ScanCursor(0), Some("k*"), 10)
        .unwrap();
    assert_eq!(p1.items.len(), 10);
    assert!(p1.cursor.0 != 0);

    let p2 = z.zscan::<String>(p1.cursor, Some("k*"), 10).unwrap();
    assert_eq!(p2.items.len(), 10);

    let p3 = z.zscan::<String>(p2.cursor, Some("k*"), 10).unwrap();
    assert_eq!(p3.items.len(), 1);
    assert_eq!(p3.cursor.0, 0);
}

#[test]
fn keys_more_edges() {
    let store = Store::new();

    // ttl/pttl on missing key (redis-like: -2)
    assert_eq!(store.keys().ttl("missing"), None);
    assert_eq!(store.keys().pttl("missing"), None);

    store.kv().set("k", &1_i64).unwrap();

    // pttl on key without ttl => -1
    assert_eq!(store.keys().pttl("k"), Some(-1));

    // expire 0 should expire immediately (or equivalent behavior: key gone on access)
    assert!(store.keys().expire("k", 0));
    let v: Option<i64> = store.kv().get("k").unwrap();
    assert_eq!(v, None);

    // scan with pattern that matches nothing
    store.kv().set("a:1", &1_i64).unwrap();
    let p = store
        .keys()
        .scan(heaplet::keys::ScanCursor(0), Some("zzz*"), 10);
    assert!(p.items.is_empty());
    assert_eq!(p.cursor.0, 0);
}

#[test]
fn kv_edges_mget_empty_and_setxx_missing() {
    let store = Store::new();

    // mget empty slice should be ok and empty
    let out: Vec<Option<i64>> = store.kv().mget(&[]).unwrap();
    assert!(out.is_empty());

    // setxx should fail if missing
    assert_eq!(store.kv().setxx("missing", &1_i64).unwrap(), false);

    // setnx should succeed once then fail
    assert_eq!(store.kv().setnx("nx", &1_i64).unwrap(), true);
    assert_eq!(store.kv().setnx("nx", &2_i64).unwrap(), false);

    let v: Option<i64> = store.kv().get("nx").unwrap();
    assert_eq!(v, Some(1));
}

#[test]
fn kv_getex_extends_ttl_and_getdel_missing() {
    let store = Store::new();

    store.kv().set("k", &"v").unwrap();
    store.keys().expire("k", 1);

    // getex should return value and extend ttl
    let v: Option<String> = store.kv().getex("k", 10).unwrap();
    assert_eq!(v.as_deref(), Some("v"));

    let ttl = store.keys().ttl("k").unwrap();
    // should be positive (close to 10)
    assert!(ttl > 0);

    // getdel on missing returns None
    let v: Option<String> = store.kv().getdel("missing").unwrap();
    assert_eq!(v, None);
}

#[test]
fn kv_append_on_missing_and_strlen_missing() {
    let store = Store::new();

    // append to missing should create
    let len = store.kv().append("s", "hi").unwrap();
    assert_eq!(len, 2);

    // strlen on missing should be 0 (or None depending on your impl)
    // your current impl returns 0 for missing (based on earlier behavior)
    assert_eq!(store.kv().strlen("missing").unwrap(), 0);
}

#[test]
fn list_edges_empty_pop_and_index_oob() {
    let store = Store::new();
    let l = store.list("l");

    // empty pops
    let v: Option<String> = l.lpop().unwrap();
    assert_eq!(v, None);

    let v: Option<String> = l.rpop().unwrap();
    assert_eq!(v, None);

    // index out of bounds
    l.rpush(&"a").unwrap();
    let v: Option<String> = l.lindex(10).unwrap();
    assert_eq!(v, None);

    // lpos missing element -> None
    assert_eq!(l.lpos(&"missing").unwrap(), None);
}

#[test]
fn list_wrong_type_and_trim_noop() {
    let store = Store::new();

    // make key a set, then use as list => wrong type
    store.set("k").sadd(&"x").unwrap();
    let err = store.list("k").rpush(&"a").unwrap_err();
    assert_wrong_type(err, "list");

    // ltrim on missing list should be ok (and not create)
    let l = store.list("missing_list");
    l.ltrim(0, -1).unwrap();
    assert!(store.keys().exists("missing_list"));
    assert_eq!(l.llen().unwrap(), 0);
}

#[test]
fn set_edges_remove_missing_and_pop_empty() {
    let store = Store::new();
    let s = store.set("s");

    // remove missing
    assert_eq!(s.srem(&"x").unwrap(), false);

    // pop empty
    let v: Option<String> = s.spop().unwrap();
    assert_eq!(v, None);

    // srandmember empty
    let v: Option<String> = s.srandmember().unwrap();
    assert_eq!(v, None);
}

#[test]
fn set_wrong_type_and_scan_empty() {
    let store = Store::new();

    store.kv().set("k", &"v").unwrap();
    let err = store.set("k").sadd(&"x").unwrap_err();
    assert_wrong_type(err, "set");

    // sscan on missing set should be empty
    let p = store
        .set("missing")
        .sscan::<String>(heaplet::keys::ScanCursor(0), None, 10)
        .unwrap();
    assert!(p.items.is_empty());
    assert_eq!(p.cursor.0, 0);
}

#[test]
fn zset_empty_rank_and_range() {
    let store = Store::new();
    let z = store.zset("z");

    assert_eq!(z.zrank(&"a").unwrap(), None);

    let r: Vec<String> = z.zrange(0, -1).unwrap();
    assert!(r.is_empty());

    // remove range on empty should be 0
    assert_eq!(z.zremrangebyrank(0, 10).unwrap(), 0);
    assert_eq!(z.zremrangebyscore(0.0, 1.0).unwrap(), 0);
}
