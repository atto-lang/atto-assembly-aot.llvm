use std::{fs,process::Command};
#[test]
#[ignore = "requires clang and native execution; run explicitly"]
fn native_add() {
    let dir = std::env::temp_dir().join(format!("atto-llvm-{}",std::process::id()));
    fs::create_dir(&dir).unwrap();
    let ir = atto_assembly_llvm::lower_binary(b"ATAB\0\x01\x28\0\0\0\x01\x02\0\0\0\x02\xff").unwrap();
    fs::write(dir.join("module.ll"),ir).unwrap();
    fs::write(dir.join("main.c"),"extern int atto_entry(void); int main(void) { return atto_entry() == 42 ? 0 : 1; }").unwrap();
    let status = Command::new("clang").current_dir(&dir).args(["module.ll","main.c","-o","native"]).status().unwrap();
    assert!(status.success());
    assert!(Command::new(dir.join("native")).status().unwrap().success());
    fs::remove_dir_all(dir).unwrap();
}
