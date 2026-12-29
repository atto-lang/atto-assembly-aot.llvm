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
