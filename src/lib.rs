#![forbid(unsafe_code)]
use atto_assembly_validator::structured::{self, Step};
fn plan(bytes: &[u8]) -> Result<Vec<Step>, &'static str> {
    if bytes.get(4) == Some(&3) { return structured::plan(bytes); }
    atto_assembly_validator::validate(bytes)?;
    use atto_assembly::Op::*;
    let mut steps = Vec::new();
    for op in atto_assembly::decode(bytes)? {
        steps.push(match op {
            Const(n) => Step::Const(n),
            Return => break,
            Add => Step::Binary(2),
            Sub => Step::Binary(3),
            Mul => Step::Binary(4),
            And => Step::Binary(5),
            Or => Step::Binary(6),
            Xor => Step::Binary(7),
            DivS => Step::Binary(8),
            DivU => Step::Binary(9),
            RemS => Step::Binary(10),
            RemU => Step::Binary(11),
            Shl => Step::Binary(12),
            ShrS => Step::Binary(13),
            ShrU => Step::Binary(14),
            Rotl => Step::Binary(15),
            Rotr => Step::Binary(16),
            Eq => Step::Binary(17),
            Ne => Step::Binary(18),
            LtS => Step::Binary(19),
            LtU => Step::Binary(20),
            LeS => Step::Binary(21),
            LeU => Step::Binary(22),
            GtS => Step::Binary(23),
            GtU => Step::Binary(24),
            GeS => Step::Binary(25),
            GeU => Step::Binary(26),
        });
    }
    Ok(steps)
}

/// Legacy addition API routed through the same validated pipeline.
pub fn lower(ops: &[Option<i32>]) -> Result<String, &'static str> {
    use atto_assembly::Op::*;
    if ops.len() > 65536 { return Err("size"); }
    let mut body: Vec<_> = ops.iter().map(|n| n.map(Const).unwrap_or(Add)).collect();
    body.push(Return);
    lower_binary(&atto_assembly::encode(&body)?)
}

pub fn lower_binary(bytes: &[u8]) -> Result<String, &'static str> {
    lower_binary_with_limit(bytes, 256)
}

/// Trusted deployment policy may restrict the accessible prefix of v3 memory.
/// The physical stack allocation is 260 bytes: 256 guest bytes plus padding that a masked
/// four-byte access may touch during misspeculation. Charge the full allocation.
/// Cache artifacts by both module identity and limit.
pub fn lower_binary_with_limit(bytes: &[u8], limit: u32) -> Result<String, &'static str> {
    if !(4..=256).contains(&limit) { return Err("invalid memory limit".into()); }
    let max_offset = limit - 4;
    use Step::*;
    let steps = plan(bytes)?;
    let checked = bytes[4] >= 2;
    let mut ir = String::from(if checked {
        "define i32 @atto_entry_checked(ptr %out) {\nentry:\n"
    } else { "define i32 @atto_entry() {\nentry:\n" });
    if bytes[4] == 3 {
        if cfg!(target_endian="big") { return Err("requires little endian"); }
        ir.push_str("  %mem = alloca [260 x i8], align 4
  store [260 x i8] zeroinitializer, ptr %mem
  %slots = alloca [256 x i32], align 4
");
    }
    let mut stack = Vec::<String>::new();
    let mut blocks = Vec::new();
    macro_rules! emit { ($($t:tt)*) => {{ ir.push_str(&format!($($t)*)); ir.push('\n'); }} }
    for (i, op) in steps.into_iter().enumerate() {
        let v = format!("%v{i}");
        match op {
            Const(n) => { stack.push(n.to_string()); continue; }
            If => {
                let c = stack.pop().ok_or("condition")?;
                blocks.push(i);
                emit!("  %test{i} = icmp ne i32 {c}, 0
  br i1 %test{i}, label %yes{i}, label %no{i}
yes{i}:");
                continue;
            }
            Else => {
                let id = blocks.last().ok_or("else")?;
                emit!("  br label %join{id}\nno{id}:");
                continue;
            }
            End => {
                let id = blocks.pop().ok_or("end")?;
                emit!("  br label %join{id}\njoin{id}:");
                continue;
            }
            Get(n) | Set(n) => {
                emit!("  %p{i} = getelementptr i32, ptr %slots, i32 {n}");
                if matches!(op, Set(_)) {
                    let val = stack.pop().ok_or("set")?;
                    emit!("  store i32 {val}, ptr %p{i}");
                    continue;
                }
                emit!("  {v} = load i32, ptr %p{i}");
            }
            Load | Store => {
                // The branch alone can be mispredicted. Masking keeps even a speculative access
                // inside the 260-byte frame region. The empty asm hides the branch's range fact,
                // otherwise the optimizer proves the mask redundant and deletes it.
                let val = if matches!(op, Store) { Some(stack.pop().ok_or("store")?) } else { None };
                let addr = stack.pop().ok_or("address")?;
                emit!("  %bad{i} = icmp ugt i32 {addr}, {max_offset}
  br i1 %bad{i}, label %bounds{i}, label %valid{i}
bounds{i}:
  ret i32 3
valid{i}:
  %opaque{i} = call i32 asm \"\", \"=r,0\"(i32 {addr})
  %masked{i} = and i32 %opaque{i}, 255
  %p{i} = getelementptr i8, ptr %mem, i32 %masked{i}");
                if let Some(val) = val {
                    emit!("  store i32 {val}, ptr %p{i}, align 1");
                    continue;
                }
                emit!("  {v} = load i32, ptr %p{i}, align 1");
            }
            Binary(n) => {
                let y = stack.pop().ok_or("rhs")?;
                let x = stack.pop().ok_or("lhs")?;
                match n {
                    2..=7 => {
                        let name = ["add","sub","mul","and","or","xor"][n as usize-2];
                        emit!("  {v} = {name} i32 {x}, {y}");
                    }
                    8..=11 => {
                        emit!("  %z{i} = icmp eq i32 {y}, 0
  br i1 %z{i}, label %zero{i}, label %nz{i}
zero{i}:
  ret i32 1
nz{i}:");
                        if n == 8 {
                            emit!("  %m{i} = icmp eq i32 {x}, -2147483648
  %n{i} = icmp eq i32 {y}, -1
  %o{i} = and i1 %m{i}, %n{i}
  br i1 %o{i}, label %overflow{i}, label %ok{i}
overflow{i}:
  ret i32 2
ok{i}:
  {v} = sdiv i32 {x}, {y}");
                        } else if n == 10 {
                            emit!("  %a{i} = sext i32 {x} to i64
  %b{i} = sext i32 {y} to i64
  %r{i} = srem i64 %a{i}, %b{i}
  {v} = trunc i64 %r{i} to i32");
                        } else {
                            let name = if n == 9 { "udiv" } else { "urem" };
                            emit!("  {v} = {name} i32 {x}, {y}");
                        }
                    }
                    12..=16 => {
                        emit!("  %k{i} = and i32 {y}, 31");
                        if n >= 15 {
                            let (a,b) = if n == 15 { ("shl","lshr") } else { ("lshr","shl") };
                            emit!("  %neg{i} = sub i32 0, %k{i}
  %inv{i} = and i32 %neg{i}, 31
  %l{i} = {a} i32 {x}, %k{i}
  %h{i} = {b} i32 {x}, %inv{i}
  {v} = or i32 %l{i}, %h{i}");
                        } else {
                            let name = ["shl","ashr","lshr"][n as usize-12];
                            emit!("  {v} = {name} i32 {x}, %k{i}");
                        }
                    }
                    17..=26 => {
                        let cc = ["eq","ne","slt","ult","sle","ule","sgt","ugt","sge","uge"][n as usize-17];
                        emit!("  %c{i} = icmp {cc} i32 {x}, {y}\n  {v} = zext i1 %c{i} to i32");
                    }
                    _ => return Err("opcode"),
                }
            }
        }
        stack.push(v);
    }
    let [result] = stack.as_slice() else { return Err("result"); };
    if checked { emit!("  store i32 {result}, ptr %out, align 4\n  ret i32 0"); }
    else { emit!("  ret i32 {result}"); }
    ir.push_str("}\n");
    Ok(ir)
}
#[cfg(test)] mod binary_tests {
    use super::*;
    #[test] fn malformed() { assert!(lower_binary(b"ATAB\0\x02\xff").is_err()); }
    #[test] fn valid() { assert!(lower_binary(b"ATAB\0\x01\x2a\0\0\0\xff").unwrap().contains("ret i32 42")); }
}

#[test]
fn deployment_limits() {
    let module = b"ATAB\x03\x01\0\0\x01\0\x01\0\0\0\0\x30\xff";
    for limit in [0, 3, 4, 128, 256, 257, u32::MAX] {
        assert_eq!(lower_binary_with_limit(module, limit).is_ok(), (4..=256).contains(&limit));
    }
}
