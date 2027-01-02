//! The names in the generated LLVM IR end in the number of a step, so a name must not depend on where a step is.
use atto_assembly_llvm::lower_tenant_module;
use std::collections::HashSet;

const KEY: [u8; 32] = [7; 32];
const INT: [u8; 5] = [1, 1, 0, 0, 0];
const LONG: [u8; 9] = [0x60, 1, 0, 0, 0, 0, 0, 0, 0];

/// Values and labels that a function defines more than once. They share one set of names.
fn twice(ir: &str) -> Vec<String> {
    let (mut seen, mut twice) = (HashSet::new(), Vec::new());
    for line in ir.lines() {
        if line.starts_with("define ") { seen.clear(); }
        let name = match line.trim_start().strip_prefix('%').and_then(|rest| rest.split_once(" = ")) {
            Some((name, _)) => name,
            None => match line.strip_suffix(':') { Some(label) => label, None => continue },
        };
        if !seen.insert(name) { twice.push(name.to_string()); }
    }
    twice
}
/// Drops a result into the local of its type.
fn int(code: &[u8]) -> Vec<u8> { [code, &[0x21, 0]].concat() }
fn long(code: &[u8]) -> Vec<u8> { [code, &[0x21, 1]].concat() }
fn ints(n: usize, code: &[u8]) -> Vec<u8> { [&INT.repeat(n)[..], code].concat() }
fn longs(n: usize, code: &[u8]) -> Vec<u8> { [&LONG.repeat(n)[..], code].concat() }

/// Every instruction that v9 has.
fn v9() -> Vec<Vec<u8>> {
    let mut all: Vec<Vec<u8>> = (2..=26).map(|op| int(&ints(2, &[op]))).collect();
    all.extend((0x61..=0x6b).map(|op| long(&longs(2, &[op]))));
    all.extend((0x6c..=0x71).map(|op| int(&longs(2, &[op]))));
    all.extend([
        long(&ints(1, &[0x72])), int(&longs(1, &[0x73])),
        int(&longs(1, &[0x30])), [&LONG[..], &INT, &[0x31]].concat(), long(&longs(1, &[0x74])), longs(2, &[0x75]),
        long(&longs(1, &[0x76])), longs(2, &[0x77]), longs(3, &[0x78]), long(&longs(3, &[0x79])),
        long(&longs(1, &[0x48])), long(&[0x49]), longs(1, &[0x4a]), long(&[0x4b]), longs(2, &[0x4e]),
        long(&[0x54, 0, 0]), longs(1, &[0x55, 0, 0]), vec![0x56, 0x57], long(&[0x43, 0]), ints(1, &[0x46, 1]),
        int(&ints(1, &[0x42])), ints(1, &[0x44]),
        int(&[&INT[..], &LONG, &INT, &[0x41, 2, 2, 3]].concat()),
        int(&[&INT[..], &LONG, &INT, &[0x45, 0, 2, 2, 3]].concat()),
        int(&[&INT[..], &LONG, &INT, &LONG, &LONG, &[0x4c, 2, 2, 3]].concat()),
        int(&[&INT[..], &LONG, &INT, &LONG, &LONG, &[0x4d, 1, 8, 2, 2, 3]].concat()),
        ints(1, &[0x23, 0x24, 0x25]), [&[0x27][..], &INT, &[0x28, 0x25]].concat(),
    ]);
    all
}
/// What only v5 has, and how v7 and older versions do the rest.
fn v5() -> Vec<Vec<u8>> {
    let mut all = vec![
        int(&ints(1, &[0x30])), ints(2, &[0x31]), int(&[0x43]), int(&ints(1, &[0x50])), ints(2, &[0x51]), int(&ints(3, &[0x53])),
        int(&ints(1, &[0x40, 0])), int(&ints(2, &[0x41])), int(&ints(1, &[0x42])),
    ];
    all.extend((0..5).map(|update| int(&ints(2, &[0x52, update]))));
    all
}

/// The body comes after a number of steps that do nothing. Each instruction gets its turn at the front.
fn modules(shift: usize) -> [Vec<Vec<u8>>; 2] {
    let order = |mut all: Vec<Vec<u8>>| { let n = all.len(); all.rotate_left(shift % n); all.concat() };
    // A start step that takes an integer and an actor, and maybe a tail. Only the start step may ask for its first run, only
    // a start step with a tail may use it, and only the turn may give its reply one.
    let module = |tail: bool| {
        let mut b = b"ATAB\x09\x0c\x01\x08\x00\x08\x03\x02\x02\x03".to_vec();
        b.extend(if tail { &[2, 2, 2, 3, 8][..] } else { &[1, 2, 2, 3] });
        b.extend([2, 0, 2, 1, 2, 0, 1]);
        let (ask, reply) = (long(&[0x4b]), longs(2, &[0x4e]));
        b.extend(vec![0x7f; shift]);
        b.extend(order(v9().into_iter().filter(|code| *code != reply && (tail || *code != ask)).collect()));
        b.extend(int(&[0x47]));
        b.extend([255, 0, 2, 1, 2, 1, 2, 1]);
        b.extend(vec![0x7f; shift]);
        b.extend(order(v9()));
        b.extend(LONG);
        b.push(255);
        b
    };
    let nothing = int(&INT).repeat(shift);
    let old = [&b"ATAB\x05\x0c\x00\x01\0\x01\x01\x01\x01"[..], &nothing, &order(v5()), &INT, &[255]].concat();
    [vec![module(false), module(true)], vec![old]]
}

#[test]
fn no_name_is_used_twice() {
    for shift in 0..160 {
        for programs in modules(shift) {
            let programs: Vec<&[u8]> = programs.iter().map(|p| &p[..]).collect();
            let ir = lower_tenant_module(&programs, &KEY).unwrap();
            assert_eq!(twice(&ir), [""; 0], "{shift}");
        }
    }
}

/// Two different names may also end up the same, such as `b1` at step 5 and `b` at step 15.
#[test]
fn no_pair_of_instructions_shares_a_name() {
    // Kinds 0 and 1 are only there to be started. Each takes an integer and an actor, and the second one a tail too.
    let child = |tail: bool| {
        let start: &[u8] = if tail { &[2, 2, 2, 3, 8] } else { &[1, 2, 2, 3] };
        [&b"ATAB\x09\x0c\x01\0\0\0\0\0"[..], start, b"\x02\0\0\0\0\xff\0\0\0\0\xff"].concat()
    };
    let (plain, tail) = (child(false), child(true));
    let all = v9();
    for first in &all {
        for second in &all {
            let replies = [first, second].iter().any(|code| code.ends_with(&[0x4e]));
            let mut turn = b"ATAB\x09\x0c\x01\x08\x00\x08".to_vec();
            turn.extend([if replies { 3 } else { 1 }, 2, 2, 3, 0, 1, 0, 2, 1, 2, 0, 1]);
            // A body may have 16 steps with the kept tail.
            let kept = |code: &Vec<u8>| code[..] == [0x56, 0x57];
            let times = |code: &Vec<u8>, most: usize| if kept(code) { most.min(4) } else { most };
            turn.extend([first.repeat(times(first, 8)), second.repeat(times(second, 32)), vec![255]].concat());
            let ir = lower_tenant_module(&[&plain, &tail, &turn], &KEY).unwrap();
            assert_eq!(twice(&ir), [""; 0], "{first:x?} and {second:x?}");
        }
    }
}
