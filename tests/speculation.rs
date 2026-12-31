use std::process::Command;

/// load(load(load(0))) then store(load(0), 7), then return load(0). The second address onward is
/// unknown to the optimizer, so every later bounds check and mask has to survive to code.
const MODULE: &[u8] = b"ATAB\x03\x01\0\0\x01\0\
\x01\0\0\0\0\x30\x30\x30\
\x01\0\0\0\0\x30\x01\x07\0\0\0\x31\
\x01\0\0\0\0\x30\x02\xff";

fn optimized(ir: &str, target: &str) -> String {
    let dir = std::env::temp_dir().join(format!("atto-spec-{}-{target}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("module.ll"), ir).unwrap();
    let ok = Command::new("clang").current_dir(&dir)
        .args(["-target", target, "-O3", "-S", "-emit-llvm", "module.ll", "-o", "out.ll"])
        .status().unwrap().success();
    let out = std::fs::read_to_string(dir.join("out.ll"));
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(ok);
    out.unwrap()
}

fn masks(ir: &str) -> usize {
    ir.lines().filter(|l| l.contains(" and i32 ") && l.trim_end().ends_with(", 255")).count()
}

#[test]
fn every_access_is_masked_before_optimization() {
    let ir = atto_assembly_llvm::lower_binary(MODULE).unwrap();
    assert_eq!(masks(&ir), 6);
    assert_eq!(ir.matches("getelementptr i8, ptr %mem, i32 %masked").count(), 6);
    assert_eq!(ir.matches("getelementptr i8, ptr %mem").count(), 6);
}

#[test]
#[ignore = "requires clang; run explicitly"]
fn optimizer_keeps_every_mask() {
    let ir = atto_assembly_llvm::lower_binary(MODULE).unwrap();
    // Control: with the range fact visible, the optimizer removes masks the branch makes redundant.
    let exposed: String = ir.lines().map(|l| {
        if l.contains("call i32 asm") {
            let (name, addr) = l.split_once(" = ").unwrap();
            let addr = addr.rsplit_once("(i32 ").unwrap().1.trim_end_matches(')');
            format!("{name} = add i32 {addr}, 0\n")
        } else { format!("{l}\n") }
    }).collect();
    for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        assert_eq!(masks(&optimized(&ir, target)), 6, "{target}");
        assert!(masks(&optimized(&exposed, target)) < 6, "{target}: control no longer distinguishes");
    }
}
