#![forbid(unsafe_code)]
// Compile-time lowering only; never executes guest instructions.
pub fn lower(ops: &[Option<i32>]) -> Result<String, &'static str> {
    let mut ir = String::from("define i32 @atto_entry() {\nentry:\n");
    let mut stack = Vec::<String>::new();
    for (i, op) in ops.iter().enumerate() {
        if let Some(n) = op { stack.push(n.to_string()); }
        else { let b = stack.pop().ok_or("underflow")?; let a = stack.pop().ok_or("underflow")?; let v = format!("%v{i}"); ir.push_str(&format!("  {v} = add i32 {a}, {b}\n")); stack.push(v); }
        if stack.len() > 256 { return Err("depth"); }
    }
    if stack.len() != 1 { return Err("return"); }
    ir.push_str(&format!("  ret i32 {}\n}}\n", stack.pop().unwrap())); Ok(ir)
}
#[cfg(test)] mod tests { use super::*; #[test] fn add() { assert!(lower(&[Some(1),Some(2),None]).unwrap().contains("add i32 1, 2")); } }

/// Independently validate binary input before lowering. No guest execution.
pub fn lower_binary(bytes: &[u8]) -> Result<String, &'static str> {
    atto_assembly_validator::validate(bytes)?;
    let decoded = atto_assembly::decode(bytes)?;
    let mut ops = Vec::new();
    for op in decoded {
        match op {
            atto_assembly::Op::Const(n) => ops.push(Some(n)),
            atto_assembly::Op::Add => ops.push(None),
            atto_assembly::Op::Return => break,
        }
    }
    lower(&ops)
}
#[cfg(test)] mod binary_tests {
    use super::*;
    #[test] fn malformed() { assert!(lower_binary(b"ATAB\0\x02\xff").is_err()); }
    #[test] fn valid() { assert!(lower_binary(b"ATAB\0\x01\x2a\0\0\0\xff").unwrap().contains("ret i32 42")); }
}
