use atto_assembly_llvm::{lower_binary, lower_tenant_module, Clang, ARTIFACT_MARK};
use std::{io::Write, process::{Command, Stdio}};

const PEEK: &[u8] = b"ATAB\x03\x01\0\0\x01\0\x01\0\0\0\0\x30\x30\xff";
/// 4 KiB of memory. Spawns kind 0 into a slot read from memory until it succeeds, then follows a pointer.
const V4: &[u8] = b"ATAB\x04\x0c\x01\0\x01\x01\x01\x01\
\x27\x20\0\x30\x40\0\x28\x25\
\x20\0\x30\x30\xff";
/// 4 KiB of memory, overlapping turns. Every atomic form, at an offset taken from the input.
const V5: &[u8] = b"ATAB\x05\x0c\x00\x01\0\x01\x01\x01\0\
\x43\x43\x51\
\x43\x50\x43\x43\x52\x00\x02\x43\x43\x43\x53\x02\xff";
const KEY: [u8; 32] = [7; 32];

#[test]
fn admits_only_validated_programs() {
    let lower = |programs: &[&[u8]]| lower_tenant_module(programs, &KEY);
    assert!(lower(&[V5, V4, PEEK]).is_ok());
    assert!(lower(&[]).is_err());
    assert!(lower(&vec![PEEK; 65]).is_err());
    // v0 has no memory profile, and one bad program refuses the whole module
    assert!(lower(&[b"ATAB\0\x01\0\0\0\0\xff"]).is_err());
    for program in [PEEK, V4, V5] {
        for end in 0..program.len() { assert!(lower(&[PEEK, &program[..end]]).is_err()); }
    }
    let mut unknown = V4.to_vec();
    unknown[17] = 2;
    assert_eq!(lower(&[&unknown, PEEK]).unwrap_err(), "spawn of an unknown kind");
    // v4 and v5 need a tenant VM
    assert!(lower_binary(V4).is_err() && lower_binary(V5).is_err());
}

/// What `clang -O3` makes of the module for `target`.
fn optimized(ir: &str, target: &str) -> String {
    let mut clang = Command::new("clang").args(["-target", target, "-Wno-override-module", "-O3", "-S", "-emit-llvm", "-x", "ir", "-", "-o", "-"])
        .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    clang.stdin.take().unwrap().write_all(ir.as_bytes()).unwrap();
    let out = clang.wait_with_output().unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout).unwrap()
}
fn masks(ir: &str, mask: u32) -> usize {
    ir.lines().filter(|l| l.contains(" and i32 ") && l.trim_end().ends_with(&format!(", {mask}"))).count()
}

#[test]
#[ignore = "requires clang; run explicitly"]
fn optimizer_keeps_masks_races_and_endless_loops() {
    // Three addresses and one actor slot in v4, four atomics in v5.
    let ir = lower_tenant_module(&[V4, V5], &KEY).unwrap();
    // loop { break if 0 }
    let spin = b"ATAB\x04\x08\x01\0\0\x01\0\x27\x01\0\0\0\0\x28\x25\x01\0\0\0\0\xff";
    let spin = lower_tenant_module(&[spin], &KEY).unwrap();
    for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        let out = optimized(&ir, target);
        assert_eq!((masks(&out, 4095), masks(&out, 15), masks(&out, 4092)), (3, 1, 4), "{target}\n{out}");
        // Every plain access to the cage stays volatile, so each racing load is read once.
        assert_eq!(out.matches("volatile").count(), ir.matches("volatile").count(), "{target}");
        let out = optimized(&spin, target);
        assert!(out.contains("br label") && !out.contains("unreachable"), "{target}\n{out}");
    }
}

/// The one key in an object. More or fewer than one is an error.
fn key_in(object: &[u8]) -> [u8; 32] {
    let at: Vec<usize> = object.windows(16).enumerate().filter(|(_, w)| w == ARTIFACT_MARK).map(|(i, _)| i).collect();
    assert_eq!(at.len(), 1);
    object[at[0] + 16..at[0] + 48].try_into().unwrap()
}

#[test]
#[ignore = "requires clang; run explicitly"]
fn a_module_carries_the_key_of_its_programs() {
    let clang = Clang::new("clang").unwrap();
    let mut seen = Vec::new();
    for programs in [&[V4][..], &[V5], &[V4, V5], &[V5, V4]] {
        let key = clang.tenant_artifact_key(programs);
        assert_eq!(key_in(&clang.compile_tenant_module(programs).unwrap()), key);
        seen.push(key);
    }
    for i in 0..V5.len() {
        let mut changed = V5.to_vec();
        changed[i] ^= 1;
        seen.push(clang.tenant_artifact_key(&[&changed]));
    }
    let count = seen.len();
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), count);
}

#[test]
fn a_missing_clang_is_an_error() { assert!(Clang::new("/nonexistent/clang").is_err()); }

/// 1 + f(1), and an actor that keeps its own reference.
const V6: &[u8] = b"ATAB\x06\x08\x00\x02\
\x01\0\x01\x01\0\x20\0\xff\
\0\0\x01\x01\x01\x03\0\0\0\x44\x01\x01\0\0\0\x01\x01\0\0\0\x22\0\x02\xff";

#[test]
fn v6_stores_only_its_own_reference() {
    let ir = lower_tenant_module(&[V6], &KEY).unwrap();
    assert_eq!(ir.matches("store atomic i64 %me").count(), 1);
    assert!(ir.contains("i32 128,"), "an actor that names itself has slots");
    assert!(lower_binary(V6).is_err());
}

#[test]
#[ignore = "requires clang; run explicitly"]
fn clang_refuses_a_stack_frame_over_the_limit() {
    let clang = |ir: &str| {
        let mut clang = Command::new("clang").args(["-Wno-override-module", "-Werror=frame-larger-than", "-c", "-x", "ir", "-", "-o", "-"])
            .stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
        clang.stdin.take().unwrap().write_all(ir.as_bytes()).unwrap();
        clang.wait().unwrap().success()
    };
    let ir = lower_tenant_module(&[V6], &KEY).unwrap();
    assert!(clang(&ir));
    // Without optimization the frame holds all 256 locals, so a limit of 512 bytes is too small.
    let strict = ir.replace("\"warn-stack-size\"=\"65536\"", "\"warn-stack-size\"=\"512\"");
    assert_ne!(strict, ir);
    assert!(!clang(&strict));
}

/// 4 KiB of memory, of which 16 bytes are kept, and messages of eight bytes. Writes and reads eight bytes at
/// offsets taken from the message, and sends the sum to the actor in slot 3.
const V7: &[u8] = b"ATAB\x07\x0c\x01\x02\x10\0\x01\0\x01\x02\x02\x01\
\x43\x73\x43\x75\
\x43\x73\x74\x43\x61\x21\0\
\x01\x03\0\0\0\x20\0\x41\x72\xff";

#[test]
fn v7_commits_every_turn() {
    let ir = lower_tenant_module(&[V7], &KEY).unwrap();
    // 8 + 2 * (16 kept + 128 for the slots), and restartable, serial and committing.
    assert!(ir.contains("i32 128, i32 296, i32 5 }"), "{ir}");
    assert_eq!(ir.matches("call void %commit(i32 0, i32 %next)").count(), 1);
    assert!(lower_binary(V7).is_err());
    for end in 0..V7.len() { assert!(lower_tenant_module(&[&V7[..end]], &KEY).is_err()); }
}

#[test]
#[ignore = "requires clang; run explicitly"]
fn optimizer_keeps_masks_of_eight_bytes_and_the_order_of_a_commit() {
    let ir = lower_tenant_module(&[V7], &KEY).unwrap();
    for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        let out = optimized(&ir, target);
        assert_eq!((masks(&out, 4095), masks(&out, 15)), (2, 1), "{target}\n{out}");
        // The state is written before the switch, and the reply after it.
        let (before, after) = out.split_once("call void %commit(").unwrap();
        assert!(before.rfind("%new").is_some() && !after.contains("%new"), "{target}\n{out}");
        assert!(after.contains("ptr %reply"), "{target}\n{out}");
    }
}

/// Uses every instruction of v9, in a start step and in a turn. Memory of 4 KiB, 4,096 bytes of kept words, and every tail.
/// Accesses are at offsets taken from the message.
fn v9() -> Vec<u8> {
    let long = |n: i64| [&[0x60][..], &n.to_le_bytes()].concat();
    const INPUT: &[u8] = &[0x43, 0];
    const SLOT: &[u8] = &[1, 3, 0, 0, 0];
    let body = [
        &long(100)[..], &[0x48], INPUT, &[0x77], INPUT, &[0x76, 0x4a, 0x49, 0x4a], // take, store a byte, load one, release twice
        INPUT, INPUT, &[0x75], INPUT, INPUT, &[0x73, 0x31], INPUT, &[0x74, 0x4a], INPUT, &[0x30, 0x23, 0x24, 0x25],
        INPUT, INPUT, INPUT, &[0x78], INPUT, INPUT, INPUT, &[0x79, 0x4a, 0x4b, 0x4a],
        SLOT, INPUT, INPUT, INPUT, &[0x4c, 1, 2, 0x23, 0x24, 0x25],
        SLOT, INPUT, INPUT, INPUT, &[0x4d, 0, 6, 1, 2, 0x23, 0x24, 0x25],
        &[0x54, 7, 0, 0x55, 0, 0, 0x56, 0x57],
    ].concat();
    let turn = [&body[..], INPUT, INPUT, &[0x4e]].concat();
    [&b"ATAB\x09\x0c\x01\0\x10\x0c\x03\x01\x02\x02\x01\x02\x06\x02"[..], &[0, 0, 0, 1], &body, &[255], &[0, 0, 0, 1], &turn, &[255]].concat()
}

/// Everything that it defines, it uses, and it asks for nothing else than the two functions of clang itself.
#[test]
fn v9_needs_a_tenant_vm() {
    let v9 = v9();
    let ir = lower_tenant_module(&[&v9], &KEY).unwrap();
    for name in ["copy", "compare", "clear", "words"] { assert_eq!(ir.matches(&format!("define internal {} @atto_{name}(", if name == "compare" { "i64" } else { "void" })).count(), 1); }
    assert!(!lower_tenant_module(&[V7], &KEY).unwrap().contains("@atto_copy"));
    assert!(lower_binary(&v9).is_err());
    for end in 0..v9.len() { assert!(lower_tenant_module(&[&v9[..end]], &KEY).is_err()); }
}

/// A guest may not import anything, and clang makes a library call of a loop or of a large copy if it can.
#[test]
#[ignore = "requires clang; run explicitly"]
fn no_module_calls_a_library() {
    // 64 KiB of memory, of which 256 bytes are kept. It stores, so every turn clears the rest.
    let wide = b"ATAB\x07\x10\x01\x02\0\x01\x01\0\0\x02\x01\x43\x73\x43\x75\x43\xff";
    for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "arm64-apple-macosx11"] {
        for program in [&wide[..], V7, V5, V4, &v9()] {
            let out = optimized(&lower_tenant_module(&[program], &KEY).unwrap(), target);
            let calls: Vec<&str> = out.lines().filter(|l| l.contains("call ") && !l.contains(" asm ") && !l.contains("@atto_") && l.contains('@')).collect();
            assert!(calls.iter().all(|l| ["@llvm.smul", "@llvm.sadd", "@llvm.ssub", "@llvm.bswap"].iter().any(|name| l.contains(name))
                || l.contains("@llvm.memcpy") && (1..=64).any(|n| l.contains(&format!("i64 {n}, ")))), "{target}: {calls:#?}");
        }
    }
}

#[test]
#[ignore = "requires clang; run explicitly"]
fn optimizer_keeps_the_masks_of_every_loop() {
    let ir = lower_tenant_module(&[&v9()], &KEY).unwrap();
    for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        let out = optimized(&ir, target);
        for access in ["u.f", "u.t", "v.f", "v.t", "d.f", "d.t", "e.f", "e.t", "w.left", "w.right", "b.left", "b.right", "c.p"] {
            let masked = format!("%{access}.masked");
            assert!(out.contains(&format!("{masked} = and i64 ")) && out.contains(&format!(", i64 {masked}")), "{target}: {access}\n{out}");
        }
        // The place of the kept tail, where it is read and where it is written, in each of the two bodies.
        // Clang may make it a choice between two constants.
        let places = out.lines().filter(|l| l.contains(" and i64 %which.opaque") && l.trim_end().ends_with(", 1")
            || l.contains(" trunc i64 %which.opaque") && l.trim_end().ends_with(" to i1")).count();
        assert_eq!((places, out.matches("%which.opaque").count()), (4, 8), "{target}\n{out}");
        // Five plain accesses in each of the two bodies. Some may share a mask, because their offsets are the same.
        assert!(out.lines().filter(|l| l.contains(" and i64 ") && l.trim_end().ends_with(", 4095")).count() >= 2, "{target}\n{out}");
    }
}

/// The same in what clang makes of it for this machine. `objdump` comes with clang or binutils.
#[test]
#[ignore = "requires clang; run explicitly"]
fn machine_code_keeps_the_masks_of_every_loop() {
    let path = std::env::temp_dir().join(format!("atto-llvm-tenant9-{}.o", std::process::id()));
    std::fs::write(&path, Clang::new("clang").unwrap().compile_tenant_module(&[&v9()]).unwrap()).unwrap();
    let dump = Command::new("objdump").arg("-d").arg(&path).output();
    std::fs::remove_file(&path).unwrap();
    let text = String::from_utf8(dump.unwrap().stdout).unwrap();
    let (mut count, mut name) = ([0; 3], None);
    for line in text.lines() {
        if line.ends_with(">:") { name = ["atto_copy", "atto_compare", "atto_clear"].iter().position(|n| line.contains(n)); }
        let is_mask = line.split_whitespace().any(|word| matches!(word, "and" | "andq" | "andl"));
        if let (Some(name), true) = (name, is_mask) { count[name] += 1; }
    }
    // Two in each of four loops. Two in each of two loops. One in one loop.
    assert!(count[0] >= 8 && count[1] >= 4 && count[2] >= 1, "{count:?}\n{text}");
}
