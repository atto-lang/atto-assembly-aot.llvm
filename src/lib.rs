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

/// Validate and lower v0/v1 binary input.
pub fn lower_binary(bytes: &[u8]) -> Result<String, &'static str> {
    use atto_assembly::Op;
    atto_assembly_validator::validate(bytes)?;
    let mut ir = String::from("define i32 @atto_entry() {\nentry:\n");
    let mut stack = Vec::<String>::new();
    for (i, op) in atto_assembly::decode(bytes)?.into_iter().enumerate() {
        match op {
            Op::Const(n) => stack.push(n.to_string()),
            Op::Return => { let v = stack.pop().ok_or("return")?; ir.push_str(&format!("  ret i32 {v}\n}}\n")); }
            _ => {
                let rhs = stack.pop().ok_or("underflow")?;
                let lhs = stack.pop().ok_or("underflow")?;
                let opcode = match op { Op::Add=>"add", Op::Sub=>"sub", Op::Mul=>"mul", Op::And=>"and", Op::Or=>"or", Op::Xor=>"xor", _=>return Err("opcode") };
                let v = format!("%v{i}");
                ir.push_str(&format!("  {v} = {opcode} i32 {lhs}, {rhs}\n"));
                stack.push(v);
            }
        }
    }
    Ok(ir)
}
#[cfg(test)] mod binary_tests {
    use super::*;
    #[test] fn malformed() { assert!(lower_binary(b"ATAB\0\x02\xff").is_err()); }
    #[test] fn valid() { assert!(lower_binary(b"ATAB\0\x01\x2a\0\0\0\xff").unwrap().contains("ret i32 42")); }
}
