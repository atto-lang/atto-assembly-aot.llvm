#![forbid(unsafe_code)]
use atto_assembly_validator::structured::{self, ACTOR_SLOTS, Op64, Program, Rmw, Shape, Step, Tails, Type, Words, TAIL_BIT, WORDS};
use sha2::{Digest, Sha256};
use std::{io::Write, path::PathBuf, process::{Command, Stdio}};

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
    if !(4..=256).contains(&limit) { return Err("invalid memory limit"); }
    if matches!(bytes.get(4), Some(4..=9)) { return Err("v4 to v9 run only in a tenant VM"); }
    let steps = plan(bytes)?;
    let checked = bytes[4] >= 2;
    let mut ir = String::from(if checked {
        "define i32 @atto_entry_checked(ptr %out) {\nentry:\n"
    } else { "define i32 @atto_entry() {\nentry:\n" });
    if bytes[4] == 3 {
        if cfg!(target_endian="big") { return Err("requires little endian"); }
        ir.push_str("  %mem = alloca [260 x i8], align 4
  store [260 x i8] zeroinitializer, ptr %mem
  %slots = alloca [256 x i64], align 8
");
    }
    let result = one(body(&mut ir, 0, &steps, &Frame { tenant: false, restarts: false, size: limit, mask: 255, words: None, turn: None })?)?;
    ir.push_str(&if checked { format!("  store i32 {result}, ptr %out, align 4\n  ret i32 0\n}}\n") }
        else { format!("  ret i32 {result}\n}}\n") });
    Ok(ir)
}

/// The function around a body. `%mem` and `%slots` are its guest memory and locals, eight bytes each. A tenant turn
/// also has `%word`, its input, and `%api`, `%instance`, `%self`, `%output` and `%reply` for host calls.
struct Frame {
    tenant: bool,
    /// From v7 on a trap goes to the block `failed`, which has the host end the turn and restart the actor.
    restarts: bool,
    /// Bytes that the program may use.
    size: u32,
    /// Memory size minus one. Eight bytes past the memory must also belong to the region, or four without v7.
    mask: u32,
    /// The address of the words of this turn's message or of the start arguments, from v8 on. No guest access can reach them.
    /// In a start step `%first` says whether it runs for the first time.
    words: Option<&'static str>,
    /// From v9 on the memory belongs to this turn.
    turn: Option<TurnMemory>,
}

/// What a v9 turn needs for its memory and for tails. `%used` holds how much of the memory is in use, `%reply.at` and
/// `%reply.length` the tail of the reply, and `%committed` the word about the kept tail as the last commit left it.
#[derive(Clone, Copy)]
struct TurnMemory {
    /// The length of the tail of this turn's message, or of the start arguments.
    tail: &'static str,
    /// Bytes of the reply that are words.
    reply: u32,
    /// Where the instance has the kept words, and then the word about the kept tail.
    kept: u32, about: u32,
    /// The most bytes of the kept tail. `%places` is the address of its two places.
    most: u32,
}

/// A range that may be copied: its base, the offset in it, and its size minus one, a power of two minus one. Eight bytes more
/// than that have to belong to it.
struct Range<'a>(&'a str, &'a str, u32);

/// Makes `length` bytes at `to` the same as those at `from` are now.
fn copy_range(ir: &mut String, to: Range, from: Range, length: &str) {
    ir.push_str(&format!("  call void @atto_copy(ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {length})\n", to.0, to.1, to.2, from.0, from.1, from.2));
}

impl Frame {
    fn turn(&self) -> Result<TurnMemory, &'static str> { self.turn.ok_or("turn") }
    fn memory<'a>(&self, at: &'a str) -> Range<'a> { Range("%mem", at, self.mask) }

    /// Traps unless the range is all in use. An offset or a length below zero is a very large one here, and no sum can wrap.
    fn inside(&self, ir: &mut String, i: impl std::fmt::Display, at: &str, length: &str) {
        ir.push_str(&format!("  %now{i} = load i64, ptr %used, align 8
  %end{i} = add i64 {at}, {length}
  %far.at{i} = icmp ugt i64 {at}, %now{i}
  %far.length{i} = icmp ugt i64 {length}, %now{i}
  %far.end{i} = icmp ugt i64 %end{i}, %now{i}
  %far.part{i} = or i1 %far.at{i}, %far.length{i}
  %bad{i} = or i1 %far.part{i}, %far.end{i}
  br i1 %bad{i}, label %bounds{i}, label %valid{i}
bounds{i}:
  {}
valid{i}:
", self.trap(3)));
    }

    /// Takes zeroed memory. Defines `%old{i}`, its offset.
    fn take(&self, ir: &mut String, i: usize, size: &str) {
        ir.push_str(&format!("  %large{i} = icmp ugt i64 {size}, {most}
  br i1 %large{i}, label %full{i}, label %some{i}
full{i}:
  {}
some{i}:
  %up{i} = add i64 {size}, 7
  %whole{i} = and i64 %up{i}, -8
  %old{i} = load i64, ptr %used, align 8
  %new{i} = add i64 %old{i}, %whole{i}
  %over{i} = icmp ugt i64 %new{i}, {most}
  br i1 %over{i}, label %full{i}, label %room{i}
room{i}:
  call void @atto_clear(ptr %mem, i64 %old{i}, i64 {}, i64 %whole{i})
  store i64 %new{i}, ptr %used, align 8
", self.trap(9), self.mask, most = self.size));
    }

    /// Starts a turn, or its start step, with a tail at offset 0.
    fn begin(&self, ir: &mut String, tag: &str, from: Range) -> Result<(), &'static str> {
        let turn = self.turn()?;
        // The bytes after the tail, up to a whole word. Without a tail this is a word that is not in use.
        ir.push_str(&format!("  %b.up{tag} = add i64 {}, 7
  %b.used{tag} = and i64 %b.up{tag}, -8
  store i64 %b.used{tag}, ptr %used, align 8
  store i64 0, ptr %reply.at, align 8
  store i64 0, ptr %reply.length, align 8
  %b.less{tag} = add i64 %b.used{tag}, -8
  %b.last{tag} = and i64 %b.less{tag}, {}
  %b.at{tag} = getelementptr i8, ptr %mem, i64 %b.last{tag}
  store volatile i64 0, ptr %b.at{tag}, align 1
", turn.tail, self.mask));
        if turn.most > 0 {
            ir.push_str(&format!("  %b.about{tag} = getelementptr i8, ptr %instance, i32 {}
  %b.word{tag} = load i64, ptr %b.about{tag}, align 8
  store i64 %b.word{tag}, ptr %committed, align 8
", turn.about));
        }
        copy_range(ir, self.memory("0"), from, turn.tail);
        Ok(())
    }
}

impl Frame {
    /// How a trap leaves the program: a positive status, or its negation for the tenant VM.
    fn trap(&self, status: u8) -> String {
        if self.restarts { "br label %failed".into() }
        else if self.tenant { format!("ret i64 -{status}") } else { format!("ret i32 {status}") }
    }

    /// Turns that overlap share guest memory, so a plain access may race. LLVM leaves the value of an
    /// ordinary racing load undefined and may read it twice. A volatile one is read once.
    fn access(&self) -> &'static str { if self.tenant { "volatile " } else { "" } }

    /// Defines `%p{i}`, the host address of a guest access of `bytes` bytes.
    fn address(&self, ir: &mut String, i: usize, addr: &str, bytes: u32, atomic: bool) {
        if self.turn.is_some() {
            self.inside(ir, i, addr, &bytes.to_string());
            ir.push_str(&format!("  %opaque{i} = call i64 asm \"\", \"=r,0\"(i64 {addr})
  %masked{i} = and i64 %opaque{i}, {}
  %p{i} = getelementptr i8, ptr %mem, i64 %masked{i}
", self.mask));
            return;
        }
        let max = self.size - bytes;
        ir.push_str(&format!("  %bad{i} = icmp ugt i32 {addr}, {max}
  br i1 %bad{i}, label %bounds{i}, label %valid{i}
bounds{i}:
  {}
valid{i}:
", self.trap(3)));
        if atomic {
            ir.push_str(&format!("  %low{i} = and i32 {addr}, 3
  %odd{i} = icmp ne i32 %low{i}, 0
  br i1 %odd{i}, label %misaligned{i}, label %aligned{i}
misaligned{i}:
  {}
aligned{i}:
", self.trap(6)));
        }
        // The branch alone can be mispredicted. Masking keeps even a speculative access inside the
        // memory and its padding, and an atomic one aligned. The empty asm hides the branch's range
        // fact, otherwise the optimizer proves the mask redundant and deletes it.
        let mask = if atomic { self.mask & !3 } else { self.mask };
        ir.push_str(&format!("  %opaque{i} = call i32 asm \"\", \"=r,0\"(i32 {addr})
  %masked{i} = and i32 %opaque{i}, {mask}
  %p{i} = getelementptr i8, ptr %mem, i32 %masked{i}
"));
    }

    /// Defines `%at{i}`, the address of an actor slot. A slot number past the table traps, and the
    /// mask keeps a mispredicted check inside the table.
    fn actor_slot(&self, ir: &mut String, i: impl std::fmt::Display, slot: &str) {
        ir.push_str(&format!("  %far{i} = icmp uge i32 {slot}, {ACTOR_SLOTS}
  br i1 %far{i}, label %noslot{i}, label %slot{i}
noslot{i}:
  {}
slot{i}:
  %opaque{i} = call i32 asm \"\", \"=r,0\"(i32 {slot})
  %masked{i} = and i32 %opaque{i}, {}
  %at{i} = getelementptr i64, ptr %instance, i32 %masked{i}
", self.trap(7), ACTOR_SLOTS - 1));
    }
}

/// Byte offsets of the calls in `OresVmHostApi`.
const SEND: u32 = 24;
const SPAWN: u32 = 32;
const STOP: u32 = 40;
const TRAP: u32 = 48;
const COMMIT: u32 = 56;

/// The only result of a program up to v7.
fn one(results: Vec<String>) -> Result<String, &'static str> { <[String; 1]>::try_from(results).map(|[result]| result).map_err(|_| "result") }

/// Takes the words of a message from the stack. A reference is read from the slot that the program names, and is 0 if that is empty.
fn operands(ir: &mut String, i: usize, shape: Shape, stack: &mut Vec<String>, frame: &Frame) -> Result<Vec<String>, &'static str> {
    let first = stack.len().checked_sub(shape.words.into()).ok_or("words")?;
    let taken = stack.split_off(first);
    Ok(taken.into_iter().zip(0..).map(|(value, n)| {
        if !shape.is_actor(n) { return value; }
        frame.actor_slot(ir, format_args!("{i}.{n}"), &value);
        ir.push_str(&format!("  %ref{i}.{n} = load atomic i64, ptr %at{i}.{n} seq_cst, align 8\n"));
        format!("%ref{i}.{n}")
    }).collect())
}

/// Takes the length and the offset of a tail from the stack.
fn tail(ir: &mut String, i: usize, stack: &mut Vec<String>, frame: &Frame) -> Result<(String, String), &'static str> {
    let length = stack.pop().ok_or("length")?;
    let at = stack.pop().ok_or("offset")?;
    frame.inside(ir, format_args!("{i}.t"), &at, &length);
    Ok((at, length))
}

/// Write a message where a turn puts what it sends, and have the host take it to `target`. Defines `%took{i}`. The tail is an
/// offset and a length, already checked.
fn send_words(ir: &mut String, i: usize, shape: Shape, start: bool, words: &[String], target: &str, tail: Option<&(String, String)>, frame: &Frame) {
    let bit = if tail.is_some() { TAIL_BIT } else { 0 };
    ir.push_str(&format!("  store volatile i64 {}, ptr %reply, align 1\n", shape.header(start) | bit));
    for (n, word) in words.iter().enumerate() {
        ir.push_str(&format!("  %to{i}.{n} = getelementptr i8, ptr %reply, i32 {}\n  store volatile i64 {word}, ptr %to{i}.{n}, align 1\n", 8 + 8 * n));
    }
    let mut length = shape.bytes().to_string();
    if let Some((at, bytes)) = tail {
        // There is room for a tail as large as the memory.
        ir.push_str(&format!("  %tail.to{i} = getelementptr i8, ptr %reply, i32 {length}\n"));
        copy_range(ir, Range(&format!("%tail.to{i}"), "0", frame.mask), frame.memory(at), bytes);
        ir.push_str(&format!("  %tail.all{i} = add i64 {bytes}, {length}\n  %tail.bytes{i} = trunc i64 %tail.all{i} to i32\n"));
        length = format!("%tail.bytes{i}");
    }
    ir.push_str(&format!("  %send{i} = getelementptr i8, ptr %api, i32 {SEND}
  %sends{i} = load ptr, ptr %send{i}, align 8
  %took{i} = call i32 %sends{i}(i64 {target}, i32 %output, i32 {length})
"));
}

/// `base` is the number of the first step. Two bodies in one function need numbers that do not overlap.
fn body(ir: &mut String, base: usize, steps: &[Step], frame: &Frame) -> Result<Vec<String>, &'static str> {
    use Step::*;
    let mut stack = Vec::<String>::new();
    let mut blocks = Vec::new();
    let mut loops = Vec::new();
    macro_rules! emit { ($($t:tt)*) => {{ ir.push_str(&format!($($t)*)); ir.push('\n'); }} }
    for (&op, i) in steps.iter().zip(base..) {
        let v = format!("%v{i}");
        if !frame.tenant && (op.uses_slots() || matches!(op, Input | Input64)) { return Err("host"); }
        match op {
            Const(n) => { stack.push(n.to_string()); continue; }
            Const64(n) => { stack.push(n.to_string()); continue; }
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
            // A loop may run forever. LLVM allows that, because no function here is `mustprogress`.
            Loop => {
                loops.push(i);
                emit!("  br label %loop{i}\nloop{i}:");
                continue;
            }
            BreakIf => {
                let c = stack.pop().ok_or("condition")?;
                let id = loops.last().ok_or("loop")?;
                emit!("  %test{i} = icmp ne i32 {c}, 0
  br i1 %test{i}, label %exit{id}, label %next{i}
next{i}:");
                continue;
            }
            EndLoop => {
                let id = loops.pop().ok_or("loop")?;
                emit!("  br label %loop{id}\nexit{id}:");
                continue;
            }
            Get(n) | Set(n) | Get64(n) | Set64(n) => {
                let ty = if matches!(op, Get(_) | Set(_)) { "i32" } else { "i64" };
                emit!("  %p{i} = getelementptr i64, ptr %slots, i32 {n}");
                if matches!(op, Set(_) | Set64(_)) {
                    let val = stack.pop().ok_or("set")?;
                    emit!("  store {ty} {val}, ptr %p{i}");
                    continue;
                }
                emit!("  {v} = load {ty}, ptr %p{i}");
            }
            Load | Store | Load64 | Store64 => {
                let (ty, bytes) = if matches!(op, Load | Store) { ("i32", 4) } else { ("i64", 8) };
                let val = if matches!(op, Store | Store64) { Some(stack.pop().ok_or("store")?) } else { None };
                let addr = stack.pop().ok_or("address")?;
                frame.address(ir, i, &addr, bytes, false);
                let access = frame.access();
                if let Some(val) = val {
                    emit!("  store {access}{ty} {val}, ptr %p{i}, align 1");
                    continue;
                }
                emit!("  {v} = load {access}{ty}, ptr %p{i}, align 1");
            }
            Myself => {
                frame.actor_slot(ir, i, &stack.pop().ok_or("slot")?);
                // The host marks references it hands out with the top bit, but not the one it passes to a
                // turn. Without it a tenant's first actor is 0, which means an empty slot.
                emit!("  %me{i} = or i64 %self, -9223372036854775808
  store atomic i64 %me{i}, ptr %at{i} seq_cst, align 8");
                continue;
            }
            SendWords(shape) | SendTail(shape) => {
                let sent = if matches!(op, SendTail(_)) { Some(tail(ir, i, &mut stack, frame)?) } else { None };
                let words = operands(ir, i, shape, &mut stack, frame)?;
                frame.actor_slot(ir, i, &stack.pop().ok_or("slot")?);
                // An empty slot gives 0 without calling the host.
                emit!("  %target{i} = load atomic i64, ptr %at{i} seq_cst, align 8
  %some{i} = icmp ne i64 %target{i}, 0
  br i1 %some{i}, label %call{i}, label %done{i}
call{i}:");
                send_words(ir, i, shape, false, &words, &format!("%target{i}"), sent.as_ref(), frame);
                emit!("  %yes{i} = icmp ne i32 %took{i}, 0
  %one{i} = zext i1 %yes{i} to i32
  br label %done{i}
done{i}:
  {v} = phi i32 [ 0, %slot{i} ], [ %one{i}, %call{i} ]");
            }
            SpawnWords(kind, shape) | SpawnTail(kind, _, shape) => {
                let sent = if matches!(op, SpawnTail(..)) { Some(tail(ir, i, &mut stack, frame)?) } else { None };
                let words = operands(ir, i, shape, &mut stack, frame)?;
                frame.actor_slot(ir, i, &stack.pop().ok_or("slot")?);
                let mut before = String::new();
                if let (SpawnTail(_, most, _), Some((_, length))) = (op, &sent) {
                    emit!("  %long{i} = icmp ugt i64 {length}, {}
  br i1 %long{i}, label %done{i}, label %ask{i}
ask{i}:", 1u64 << most);
                    before = format!(", [ 0, %ask{i} ]");
                }
                // The actor is in its slot only once it has its arguments. One that cannot get them never runs.
                emit!("  %field{i} = getelementptr i8, ptr %api, i32 {SPAWN}
  %f{i} = load ptr, ptr %field{i}, align 8
  %actor{i} = call i64 %f{i}(i32 {kind})
  %some{i} = icmp ne i64 %actor{i}, 0
  br i1 %some{i}, label %made{i}, label %done{i}
made{i}:");
                send_words(ir, i, shape, true, &words, &format!("%actor{i}"), sent.as_ref(), frame);
                emit!("  %yes{i} = icmp ne i32 %took{i}, 0
  br i1 %yes{i}, label %filled{i}, label %refused{i}
filled{i}:
  store atomic i64 %actor{i}, ptr %at{i} seq_cst, align 8
  br label %done{i}
refused{i}:
  %stop{i} = getelementptr i8, ptr %api, i32 {STOP}
  %stops{i} = load ptr, ptr %stop{i}, align 8
  %stopped{i} = call i32 %stops{i}(i64 %actor{i})
  br label %done{i}
done{i}:
  {v} = phi i32 [ 0, %slot{i} ], [ 1, %filled{i} ], [ 0, %refused{i} ]{before}");
            }
            Word(n) => {
                let words = frame.words.ok_or("words")?;
                emit!("  %p{i} = getelementptr i8, ptr {words}, i32 {}
  {v} = load volatile i64, ptr %p{i}, align 1", 8 * u32::from(n));
            }
            Receive(n) => {
                let words = frame.words.ok_or("words")?;
                frame.actor_slot(ir, i, &stack.pop().ok_or("slot")?);
                emit!("  %p{i} = getelementptr i8, ptr {words}, i32 {}
  %actor{i} = load volatile i64, ptr %p{i}, align 1
  store atomic i64 %actor{i}, ptr %at{i} seq_cst, align 8", 8 * u32::from(n));
                continue;
            }
            Take => { frame.take(ir, i, &stack.pop().ok_or("size")?); stack.push(format!("%old{i}")); continue; }
            Used => emit!("  {v} = load i64, ptr %used, align 8"),
            Release => {
                let less = stack.pop().ok_or("mark")?;
                emit!("  %now{i} = load i64, ptr %used, align 8
  %more{i} = icmp ugt i64 {less}, %now{i}
  %low{i} = and i64 {less}, 7
  %odd{i} = icmp ne i64 %low{i}, 0
  %bad{i} = or i1 %more{i}, %odd{i}
  br i1 %bad{i}, label %bounds{i}, label %valid{i}
bounds{i}:
  {}
valid{i}:
  store i64 {less}, ptr %used, align 8", frame.trap(3));
                continue;
            }
            LoadByte => {
                frame.address(ir, i, &stack.pop().ok_or("address")?, 1, false);
                emit!("  %byte{i} = load volatile i8, ptr %p{i}, align 1\n  {v} = zext i8 %byte{i} to i64");
            }
            StoreByte => {
                let value = stack.pop().ok_or("store")?;
                frame.address(ir, i, &stack.pop().ok_or("address")?, 1, false);
                emit!("  %byte{i} = trunc i64 {value} to i8\n  store volatile i8 %byte{i}, ptr %p{i}, align 1");
                continue;
            }
            Copy => {
                let length = stack.pop().ok_or("length")?;
                let from = stack.pop().ok_or("source")?;
                let to = stack.pop().ok_or("destination")?;
                frame.inside(ir, format_args!("{i}.a"), &from, &length);
                frame.inside(ir, format_args!("{i}.b"), &to, &length);
                copy_range(ir, frame.memory(&to), frame.memory(&from), &length);
                continue;
            }
            Compare => {
                let length = stack.pop().ok_or("length")?;
                let right = stack.pop().ok_or("right")?;
                let left = stack.pop().ok_or("left")?;
                frame.inside(ir, format_args!("{i}.a"), &right, &length);
                frame.inside(ir, format_args!("{i}.b"), &left, &length);
                emit!("  {v} = call i64 @atto_compare(ptr %mem, i64 {left}, i64 {right}, i64 {}, i64 {length})", frame.mask);
            }
            Tail => { stack.push(frame.turn()?.tail.into()); continue; }
            ReplyTail => {
                let turn = frame.turn()?;
                let (at, length) = tail(ir, i, &mut stack, frame)?;
                emit!("  %all{i} = add i64 {length}, {}
  %most{i} = zext i32 %capacity to i64
  %over{i} = icmp ugt i64 %all{i}, %most{i}
  br i1 %over{i}, label %full{i}, label %fits{i}
full{i}:
  {}
fits{i}:
  store i64 {at}, ptr %reply.at, align 8
  store i64 {length}, ptr %reply.length, align 8", turn.reply, frame.trap(5));
                continue;
            }
            KeptGet(n) => emit!("  %p{i} = getelementptr i8, ptr %instance, i32 {}\n  {v} = load i64, ptr %p{i}, align 8", frame.turn()?.kept + 8 * u32::from(n)),
            KeptSet(n) => {
                let value = stack.pop().ok_or("kept")?;
                emit!("  %p{i} = getelementptr i8, ptr %instance, i32 {}\n  store i64 {value}, ptr %p{i}, align 8", frame.turn()?.kept + 8 * u32::from(n));
                continue;
            }
            KeptTail => {
                let turn = frame.turn()?;
                emit!("  %p{i} = getelementptr i8, ptr %instance, i32 {}
  %about{i} = load i64, ptr %p{i}, align 8
  %length{i} = and i64 %about{i}, {}
  %which{i} = lshr i64 %about{i}, 32
  %offset{i} = mul i64 %which{i}, {}
  %place{i} = getelementptr i8, ptr %places, i64 %offset{i}", turn.about, u32::MAX, turn.most + 8);
                frame.take(ir, i, &format!("%length{i}"));
                copy_range(ir, frame.memory(&format!("%old{i}")), Range(&format!("%place{i}"), "0", turn.most - 1), &format!("%length{i}"));
                stack.push(format!("%old{i}"));
                stack.push(format!("%length{i}"));
                continue;
            }
            KeepTail => {
                let turn = frame.turn()?;
                let (at, length) = tail(ir, i, &mut stack, frame)?;
                // The place that the last commit does not use. It counts only once this turn commits.
                emit!("  %long{i} = icmp ugt i64 {length}, {}
  br i1 %long{i}, label %full{i}, label %fits{i}
full{i}:
  {}
fits{i}:
  %before{i} = load i64, ptr %committed, align 8
  %used{i} = lshr i64 %before{i}, 32
  %which{i} = xor i64 %used{i}, 1
  %offset{i} = mul i64 %which{i}, {}
  %place{i} = getelementptr i8, ptr %places, i64 %offset{i}", turn.most, frame.trap(9), turn.most + 8);
                copy_range(ir, Range(&format!("%place{i}"), "0", turn.most - 1), frame.memory(&at), &length);
                emit!("  %high{i} = shl i64 %which{i}, 32
  %about{i} = or i64 %high{i}, {length}
  %p{i} = getelementptr i8, ptr %instance, i32 {}
  store i64 %about{i}, ptr %p{i}, align 8", turn.about);
                continue;
            }
            First => { stack.push("%first".into()); continue; }
            Input | Input64 => { stack.push("%word".into()); continue; }
            AtomicLoad => {
                frame.address(ir, i, &stack.pop().ok_or("address")?, 4, true);
                emit!("  {v} = load atomic i32, ptr %p{i} seq_cst, align 4");
            }
            AtomicStore => {
                let val = stack.pop().ok_or("store")?;
                frame.address(ir, i, &stack.pop().ok_or("address")?, 4, true);
                emit!("  store atomic i32 {val}, ptr %p{i} seq_cst, align 4");
                continue;
            }
            AtomicRmw(update) => {
                let val = stack.pop().ok_or("update")?;
                frame.address(ir, i, &stack.pop().ok_or("address")?, 4, true);
                let update = match update {
                    Rmw::Add => "add",
                    Rmw::And => "and",
                    Rmw::Or => "or",
                    Rmw::Xor => "xor",
                    Rmw::Swap => "xchg",
                };
                emit!("  {v} = atomicrmw {update} ptr %p{i}, i32 {val} seq_cst, align 4");
            }
            AtomicCas => {
                let new = stack.pop().ok_or("new value")?;
                let expected = stack.pop().ok_or("expected value")?;
                frame.address(ir, i, &stack.pop().ok_or("address")?, 4, true);
                emit!("  %pair{i} = cmpxchg ptr %p{i}, i32 {expected}, i32 {new} seq_cst seq_cst, align 4
  {v} = extractvalue {{ i32, i1 }} %pair{i}, 0");
            }
            Spawn(kind) => {
                frame.actor_slot(ir, i, &stack.pop().ok_or("slot")?);
                // A refused spawn leaves the slot as it was. Another turn may use the same slot at
                // this moment, so nothing is written back and the write is atomic.
                emit!("  %field{i} = getelementptr i8, ptr %api, i32 {SPAWN}
  %f{i} = load ptr, ptr %field{i}, align 8
  %actor{i} = call i64 %f{i}(i32 {kind})
  %some{i} = icmp ne i64 %actor{i}, 0
  br i1 %some{i}, label %filled{i}, label %done{i}
filled{i}:
  store atomic i64 %actor{i}, ptr %at{i} seq_cst, align 8
  br label %done{i}
done{i}:
  {v} = zext i1 %some{i} to i32");
            }
            Send | Send64 | Stop => {
                let (ty, bytes) = if matches!(op, Send64) { ("i64", 8) } else { ("i32", 4) };
                let val = if matches!(op, Send | Send64) { Some(stack.pop().ok_or("message")?) } else { None };
                frame.actor_slot(ir, i, &stack.pop().ok_or("slot")?);
                // An empty slot gives 0 without calling the host.
                emit!("  %target{i} = load atomic i64, ptr %at{i} seq_cst, align 8
  %some{i} = icmp ne i64 %target{i}, 0
  br i1 %some{i}, label %call{i}, label %done{i}
call{i}:");
                if let Some(val) = val {
                    // The turn writes its reply here only when it ends, so the space is free now.
                    emit!("  store volatile {ty} {val}, ptr %reply, align 1
  %field{i} = getelementptr i8, ptr %api, i32 {SEND}
  %f{i} = load ptr, ptr %field{i}, align 8
  %took{i} = call i32 %f{i}(i64 %target{i}, i32 %output, i32 {bytes})");
                } else {
                    emit!("  %field{i} = getelementptr i8, ptr %api, i32 {STOP}
  %f{i} = load ptr, ptr %field{i}, align 8
  %took{i} = call i32 %f{i}(i64 %target{i})");
                }
                emit!("  %yes{i} = icmp ne i32 %took{i}, 0
  %one{i} = zext i1 %yes{i} to i32
  br label %done{i}
done{i}:
  {v} = phi i32 [ 0, %slot{i} ], [ %one{i}, %call{i} ]");
            }
            Extend => {
                let x = stack.pop().ok_or("extend")?;
                emit!("  {v} = sext i32 {x} to i64");
            }
            Narrow => {
                let x = stack.pop().ok_or("narrow")?;
                emit!("  {v} = trunc i64 {x} to i32
  %back{i} = sext i32 {v} to i64
  %lost{i} = icmp ne i64 %back{i}, {x}
  br i1 %lost{i}, label %overflow{i}, label %ok{i}
overflow{i}:
  {}
ok{i}:", frame.trap(2));
            }
            Fail => {
                // What follows is never reached, but it still needs a block.
                emit!("  {}\nafter{i}:", frame.trap(8));
                continue;
            }
            Binary64(op) => {
                let y = stack.pop().ok_or("rhs")?;
                let x = stack.pop().ok_or("lhs")?;
                binary64(ir, i, op, &x, &y, frame);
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
  {}
nz{i}:", frame.trap(1));
                        if n == 8 {
                            emit!("  %m{i} = icmp eq i32 {x}, -2147483648
  %n{i} = icmp eq i32 {y}, -1
  %o{i} = and i1 %m{i}, %n{i}
  br i1 %o{i}, label %overflow{i}, label %ok{i}
overflow{i}:
  {}
ok{i}:
  {v} = sdiv i32 {x}, {y}", frame.trap(2));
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
    Ok(stack)
}

/// Defines `%v{i}`. Traps instead of wrapping: 1 zero divisor, 2 no room in an i64 and 8 shift count.
fn binary64(ir: &mut String, i: usize, op: Op64, x: &str, y: &str, frame: &Frame) {
    macro_rules! emit { ($($t:tt)*) => {{ ir.push_str(&format!($($t)*)); ir.push('\n'); }} }
    let plain = |name: &str| format!("  %v{i} = {name} i64 {x}, {y}");
    let compare = |cc: &str| format!("  %c{i} = icmp {cc} i64 {x}, {y}\n  %v{i} = zext i1 %c{i} to i32");
    match op {
        Op64::Add | Op64::Sub | Op64::Mul => {
            let name = match op { Op64::Add => "sadd", Op64::Sub => "ssub", _ => "smul" };
            emit!("  %pair{i} = call {{ i64, i1 }} @llvm.{name}.with.overflow.i64(i64 {x}, i64 {y})
  %o{i} = extractvalue {{ i64, i1 }} %pair{i}, 1
  br i1 %o{i}, label %overflow{i}, label %ok{i}
overflow{i}:
  {}
ok{i}:
  %v{i} = extractvalue {{ i64, i1 }} %pair{i}, 0", frame.trap(2));
        }
        Op64::Div | Op64::Rem => {
            emit!("  %z{i} = icmp eq i64 {y}, 0
  br i1 %z{i}, label %zero{i}, label %nz{i}
zero{i}:
  {}
nz{i}:
  %n{i} = icmp eq i64 {y}, -1", frame.trap(1));
            if op == Op64::Div {
                emit!("  %m{i} = icmp eq i64 {x}, {}
  %o{i} = and i1 %m{i}, %n{i}
  br i1 %o{i}, label %overflow{i}, label %ok{i}
overflow{i}:
  {}
ok{i}:
  %v{i} = sdiv i64 {x}, {y}", i64::MIN, frame.trap(2));
            } else {
                // The remainder by -1 is that by 1. For the smallest i64 LLVM leaves the first undefined.
                emit!("  %d{i} = select i1 %n{i}, i64 1, i64 {y}
  %v{i} = srem i64 {x}, %d{i}");
            }
        }
        Op64::And => emit!("{}", plain("and")),
        Op64::Or => emit!("{}", plain("or")),
        Op64::Xor => emit!("{}", plain("xor")),
        Op64::Shl | Op64::ShrS | Op64::ShrU => {
            emit!("  %far{i} = icmp ugt i64 {y}, 63
  br i1 %far{i}, label %count{i}, label %ok{i}
count{i}:
  {}
ok{i}:", frame.trap(8));
            emit!("{}", plain(match op { Op64::Shl => "shl", Op64::ShrS => "ashr", _ => "lshr" }));
        }
        Op64::Eq => emit!("{}", compare("eq")),
        Op64::Ne => emit!("{}", compare("ne")),
        Op64::Lt => emit!("{}", compare("slt")),
        Op64::Le => emit!("{}", compare("sle")),
        Op64::Gt => emit!("{}", compare("sgt")),
        Op64::Ge => emit!("{}", compare("sge")),
    }
}

/// What a v7 actor keeps, outside the cage and right after its actor slots: a version, padding, and two
/// copies of its state. The version picks the copy in use. A kill can land anywhere, so a turn writes the
/// other copy and then has the host switch to it. Copy 0 is not written before the first switch, so an actor
/// starts with zeros. Turns that overlap keep nothing, and use the version only to commit their messages.
struct Store { kept: u32, slots: u32, memory: u32, parallel: bool }

/// Bytes before the first copy.
const COPIES: u32 = 8;

/// The most bytes that clang copies or clears with single instructions everywhere. It would call a library for more, and a guest
/// may not import one.
const INLINE_BYTES: u32 = 64;

/// Copies whole words.
fn copy(ir: &mut String, to: &str, from: &str, bytes: u32) {
    if bytes > INLINE_BYTES { ir.push_str(&format!("  call void @atto_words(ptr {to}, ptr {from}, i64 {bytes})\n")); }
    else if bytes > 0 { ir.push_str(&format!("  call void @llvm.memcpy.p0.p0.i64(ptr {to}, ptr {from}, i64 {bytes}, i1 false)\n")); }
}

impl Store {
    fn bytes(&self) -> u32 { if self.parallel { COPIES } else { COPIES + 2 * (self.kept + self.slots) } }

    /// Defines `%{name}`, the address of the copy that `version` names, and `%{name}.slots`.
    fn copy_of(&self, ir: &mut String, name: &str, version: &str) {
        ir.push_str(&format!("  %{name}.which = and i32 {version}, 1
  %{name}.offset = mul i32 %{name}.which, {}
  %{name}.at = add i32 %{name}.offset, {COPIES}
  %{name} = getelementptr i8, ptr %stored, i32 %{name}.at
  %{name}.slots = getelementptr i8, ptr %{name}, i32 {}
", self.kept + self.slots, self.kept));
    }

    /// Loads what the last turn that finished kept. A turn that failed may have left anything in the memory
    /// and in the slots, so each turn starts from that. `%stored` is the address of the version, and `tag` ends every name.
    fn load(&self, ir: &mut String, tag: &str, stores: bool) {
        if self.parallel { return; }
        ir.push_str(&format!("  %version{tag} = load atomic i32, ptr %stored acquire, align 8\n"));
        let old = format!("old{tag}");
        self.copy_of(ir, &old, &format!("%version{tag}"));
        copy(ir, "%mem", &format!("%{old}"), self.kept);
        copy(ir, "%instance", &format!("%{old}.slots"), self.slots);
        if stores && self.kept < self.memory {
            ir.push_str(&format!("  %rest{tag} = getelementptr i8, ptr %mem, i32 {}
  call void @atto_clear(ptr %rest{tag}, i64 0, i64 -1, i64 {})
", self.kept, self.memory - self.kept));
        }
    }

    /// Writes the copy that is not in use and has the host switch to it. `word` is the type and name of the value that a test can
    /// make this fail on.
    fn commit(&self, ir: &mut String, tag: &str, word: Option<(&str, &str)>) {
        let _ = word;
        if self.parallel { ir.push_str(&format!("  %next{tag} = add i32 1, 0\n")); } else {
            // 0 would mean that nothing was ever kept.
            ir.push_str(&format!("  %after{tag} = add i32 %version{tag}, 1
  %wrapped{tag} = icmp eq i32 %after{tag}, 0
  %next.safe{tag} = select i1 %wrapped{tag}, i32 2, i32 %after{tag}
"));
            let next = format!("%next.safe{tag}");
            #[cfg(feature = "commit-test")]
            let next = if matches!(FAULT.get(), Some((_, true))) { "1".into() } else { next };
            ir.push_str(&format!("  %next{tag} = add i32 {next}, 0\n"));
            let new = format!("new{tag}");
            self.copy_of(ir, &new, &format!("%next{tag}"));
            let half = self.kept / 16 * 8;
            copy(ir, &format!("%{new}"), "%mem", half);
            #[cfg(feature = "commit-test")]
            commit_fault(ir, tag, word);
            ir.push_str(&format!("  %{new}.half = getelementptr i8, ptr %{new}, i32 {half}
  %mem.half{tag} = getelementptr i8, ptr %mem, i32 {half}
"));
            copy(ir, &format!("%{new}.half"), &format!("%mem.half{tag}"), self.kept - half);
            copy(ir, &format!("%{new}.slots"), "%instance", self.slots);
        }
        ir.push_str(&format!("  %commit.field{tag} = getelementptr i8, ptr %api, i32 {COMMIT}
  %commit{tag} = load ptr, ptr %commit.field{tag}, align 8
  call void %commit{tag}(i32 0, i32 %next{tag})
"));
    }
}

#[cfg(feature = "commit-test")]
thread_local! { static FAULT: std::cell::Cell<Option<(i64, bool)>> = const { std::cell::Cell::new(None) }; }

#[cfg(feature = "commit-test")]
fn commit_fault(ir: &mut String, tag: &str, word: Option<(&str, &str)>) {
    let (Some((value, _)), Some((ty, word))) = (FAULT.get(), word) else { return };
    ir.push_str(&format!("  %fault.hit{tag} = icmp eq {ty} {word}, {value}
  br i1 %fault.hit{tag}, label %failed, label %nofault{tag}
nofault{tag}:
"));
}

fn llvm(ty: Type) -> &'static str { match ty { Type::I32 => "i32", Type::I64 => "i64" } }

/// `ORES_VM_GUEST_ABI_VERSION` this module targets, from atto-source.llvm `TenantVmGuestAbi.h`.
pub const TENANT_GUEST_ABI: u32 = 4;
/// Follows guest memory. A masked access may touch eight of these; 16 keeps the runtime's alignment.
const TENANT_PADDING_BYTES: u32 = 16;
const TENANT_SCRATCH_BYTES: u32 = 64;
/// From v8 on. Two times the longest message, which has 16 words after its first eight bytes, in a multiple of 16.
const TENANT_WORDS_SCRATCH_BYTES: u32 = 2 * (8 + 8 * WORDS as u32).next_multiple_of(16);
/// v9. Room for the longest message with a tail as large as the memory. A turn has this much for what it gets, the same for what it
/// sends and for its reply, and then its memory. A masked access of eight bytes may end seven bytes behind a tail of full size.
fn tail_room(memory: u32) -> u32 { (8 + 8 * WORDS as u32).next_multiple_of(16) + memory }
/// Largest stack frame a turn may have. It must stay well below the host's 1 MiB stack guard, so that no
/// frame can reach past the guard. clang refuses a larger one.
const TENANT_FRAME_BYTES: u32 = 64 << 10;
const RESTARTABLE: u32 = 1;
/// Turns of one actor may overlap. A host that cannot do that refuses the module.
const CONCURRENT: u32 = 2;
/// What a turn sends, spawns and stops counts once it commits. All of v7 does that.
const COMMITS: u32 = 4;

/// Marks the artifact key in a compiled tenant module. The 32-byte key follows it.
pub const ARTIFACT_MARK: &[u8; 16] = b"ATTO-ARTIFACT-1\0";

/// The LLVM IR of a tenant VM guest module, carrying `key`. Program `i` becomes actor kind `i`.
///
/// It means the same as the module that `compile_tenant_module` of the Cranelift backend builds: the
/// same exports, memory, statuses and host calls. See atto-assembly `spec/v5-tenant.md`, `spec/v7-actors.md`, `spec/v8-words.md` and
/// `spec/v9-memory.md`.
///
/// Every program is validated here.
pub fn lower_tenant_module(programs: &[&[u8]], key: &[u8; 32]) -> Result<String, &'static str> {
    if !(1..=64).contains(&programs.len()) { return Err("program count"); }
    if cfg!(target_endian="big") { return Err("little endian required"); }
    let mut ir = String::from(INTRINSICS);
    let mut kinds = Vec::new();
    let planned = programs.iter().map(|bytes| Ok(match bytes.get(4) {
        Some(&3) => Program {
            memory: 256, parallel: false, message: Type::I32, reply: Type::I32, commits: false, kept: 0, steps: plan(bytes)?, words: None,
        },
        Some(4..=9) => structured::plan_tenant(bytes)?,
        _ => return Err("tenant programs must be v3 to v9"),
    })).collect::<Result<Vec<Program>, &'static str>>()?;
    let tails = |program: &Program| program.words.as_ref().and_then(|words| words.tails);
    for (i, (bytes, program)) in programs.iter().zip(&planned).enumerate() {
        let start = program.words.as_ref().and_then(|words| words.start.as_ref());
        let steps = || program.steps.iter().chain(start.map_or(&[][..],|start| &start.steps));
        // An actor with a start step has to get its arguments, and no other can take them.
        for step in steps() {
            let (kind, given) = match step {
                Step::Spawn(kind) => (kind, None),
                Step::SpawnWords(kind, shape) => (kind, Some((*shape, None))),
                Step::SpawnTail(kind, most, shape) => (kind, Some((*shape, Some(*most)))),
                _ => continue,
            };
            let kind = planned.get(usize::from(*kind)).ok_or("spawn of an unknown kind")?;
            let wanted = kind.words.as_ref().and_then(|words| words.start.as_ref()).map(|start| (start.arguments, tails(kind).and_then(|tails| tails.start)));
            if given != wanted { return Err("spawn with other arguments than the start step takes"); }
        }
        let calls = steps().any(Step::uses_slots);
        let instance = if calls { ACTOR_SLOTS * 8 } else { 0 };
        let flags = RESTARTABLE | if program.parallel { CONCURRENT } else { 0 } | if program.commits { COMMITS } else { 0 };
        if let Some(words) = &program.words {
            let started = Started::of(program, instance);
            let store = Store { kept: if words.tails.is_some() { 0 } else { program.kept }, slots: started.kept, memory: program.memory, parallel: program.parallel };
            words_turn(&mut ir, i, program, words, &started, &store)?;
            let (state, scratch, places) = match words.tails {
                Some(tails) => (0, 2 * tail_room(program.memory) + program.memory + TENANT_PADDING_BYTES, Places::of(tails).bytes),
                None => (program.memory + TENANT_PADDING_BYTES, TENANT_WORDS_SCRATCH_BYTES, 0),
            };
            kinds.push(format!("{KIND} {{ ptr @atto_turn_{i}, i32 {state}, i32 0, i32 {scratch}, i32 {}, i32 {}, i32 {flags} }}",
                started.instance, store.bytes() + places));
            continue;
        }
        let (input_bytes, reply_bytes) = (program.message.bytes(), program.reply.bytes());
        // Messages are sent from there too. Checked first, so that a turn that has committed can reply.
        let wide = program.reply == Type::I64 || program.steps.iter().any(|s| matches!(s, Step::Send64));
        let room = if wide { 8 } else { 4 };
        let (message, reply) = (llvm(program.message), llvm(program.reply));
        // The three offsets into the cage come from the host, not the guest.
        ir.push_str(&format!("define internal i64 @atto_turn_{i}(ptr %api, ptr %instance, ptr %cage, i64 %self, i32 %state, i32 %input, i32 %input_length, i32 %output, i32 %capacity) nounwind \"warn-stack-size\"=\"{TENANT_FRAME_BYTES}\" {{
entry:
  %slots = alloca [256 x i64], align 8
  %wrong = icmp ne i32 %input_length, {input_bytes}
  br i1 %wrong, label %badinput, label %sized
badinput:
  ret i64 -4
sized:
  %short = icmp ult i32 %capacity, {room}
  br i1 %short, label %noroom, label %room
noroom:
  ret i64 -5
room:
  %state.wide = zext i32 %state to i64
  %mem = getelementptr i8, ptr %cage, i64 %state.wide
  %input.wide = zext i32 %input to i64
  %source = getelementptr i8, ptr %cage, i64 %input.wide
  %output.wide = zext i32 %output to i64
  %reply = getelementptr i8, ptr %cage, i64 %output.wide
  %word = load volatile {message}, ptr %source, align 1
"));
        // From v5 on, programs ask for their input. Memory is shared by turns that overlap.
        if bytes[4] < 5 { ir.push_str("  store volatile i32 %word, ptr %mem, align 1\n"); }
        let store = program.commits.then_some(Store { kept: program.kept, slots: instance, memory: program.memory, parallel: program.parallel });
        if let Some(store) = &store {
            ir.push_str(&format!("  %stored = getelementptr i8, ptr %instance, i32 {instance}\n"));
            store.load(&mut ir, "", program.steps.iter().any(Step::writes_memory));
        }
        let frame = Frame { tenant: true, restarts: program.commits, size: program.memory, mask: program.memory - 1, words: None, turn: None };
        let result = one(body(&mut ir, 0, &program.steps, &frame)?)?;
        if let Some(store) = &store { store.commit(&mut ir, "", Some((message, "%word"))); }
        ir.push_str(&format!("  store volatile {reply} {result}, ptr %reply, align 1\n  ret i64 {reply_bytes}\n"));
        if program.commits { failed(&mut ir); }
        ir.push_str("}\n");
        let stored = store.map_or(0, |s| s.bytes());
        // OresVmGuestKind: turn, state, heap, scratch, instance, stored, flags
        kinds.push(format!("{KIND} {{ ptr @atto_turn_{i}, i32 {}, i32 0, i32 {TENANT_SCRATCH_BYTES}, i32 {instance}, i32 {stored}, i32 {flags} }}",
            program.memory + TENANT_PADDING_BYTES));
    }
    for (name, text) in bulk() { if ir.contains(name) { ir.push_str(&text); } }
    let count = programs.len();
    let receipt: String = ARTIFACT_MARK.iter().chain(key).map(|b| format!("\\{b:02X}")).collect();
    // OresVmGuestModule: abi_version, kind_count, kinds
    ir.push_str(&format!("@atto_kinds = internal constant [{count} x {KIND}] [{}], align 8
@ores_vm_guest_module = constant {{ i32, i32, ptr }} {{ i32 {TENANT_GUEST_ABI}, i32 {count}, ptr @atto_kinds }}, align 8
@atto_artifact_key = constant [48 x i8] c\"{receipt}\"
", kinds.join(", ")));
    Ok(ir)
}
/// The host does not come back. If it did, this would still be an error, and nothing was committed.
fn failed(ir: &mut String) {
    ir.push_str(&format!("failed:
  %trap.field = getelementptr i8, ptr %api, i32 {TRAP}
  %trap = load ptr, ptr %trap.field, align 8
  call void %trap()
  ret i64 -8
"));
}

/// Where v9 stores tails, after the two copies of the other state: two places for the kept one, and one for that of the start
/// arguments. Each has eight bytes more than it may use.
struct Places { start: u32, bytes: u32 }
impl Places {
    fn of(tails: Tails) -> Places {
        let place = |log2: Option<u8>| log2.map_or(0, |n| (1 << n) + 8);
        let start = 2 * place(tails.kept);
        Places { start, bytes: start + place(tails.start) }
    }
}

/// Where the instance of an actor has what it keeps, after the actor slots. `kept` bytes of the instance are part of the state: the
/// slots, the arguments of the start step, the length of their tail, a word that is 1 once the step has succeeded, and from v9 on the
/// kept words and one about the kept tail. That one has the length below and the place above. The word at `begun` is not part of
/// it: it is 1 once the step has run since the last restart.
struct Started { arguments: u32, tail: u32, done: u32, words: u32, about: u32, begun: u32, kept: u32, instance: u32 }

impl Started {
    fn of(program: &Program, slots: u32) -> Started {
        let tails = program.words.as_ref().and_then(|words| words.tails);
        let start = program.words.as_ref().and_then(|words| words.start.as_ref());
        let mut next = slots;
        let mut place = |bytes| { let at = next; next += bytes; at };
        let arguments = place(start.map_or(0, |start| 8 * u32::from(start.arguments.words)));
        let tail = place(if tails.is_some_and(|tails| tails.start.is_some()) { 8 } else { 0 });
        let done = place(if start.is_some() { 8 } else { 0 });
        let words = place(if tails.is_some() { program.kept } else { 0 });
        let about = place(if tails.is_some_and(|tails| tails.kept.is_some()) { 8 } else { 0 });
        let begun = place(if start.is_some() { 8 } else { 0 });
        Started { arguments, tail, done, words, about, begun, kept: begun, instance: next }
    }
}

/// A turn of a v8 or v9 program. An actor with a start step gets its arguments as its first message. They are kept before the step
/// runs, so that it can run again with them after a restart. That happens before the next message, in the same turn.
fn words_turn(ir: &mut String, i: usize, program: &Program, declared: &Words, started: &Started, store: &Store) -> Result<(), &'static str> {
    macro_rules! emit { ($($t:tt)*) => {{ ir.push_str(&format!($($t)*)); ir.push('\n'); }} }
    let start = declared.start.as_ref();
    let steps = || program.steps.iter().chain(start.map_or(&[][..],|start| &start.steps));
    // Checked first, so that a turn that has committed can reply. Messages are sent from here too.
    let room = steps().filter_map(|step| match step {
        Step::SendWords(shape) | Step::SpawnWords(_, shape) | Step::SendTail(shape) | Step::SpawnTail(_, _, shape) => Some(shape.bytes()),
        _ => None,
    }).chain([8 * u32::from(declared.reply)]).max().unwrap_or(0);
    let clears = declared.tails.is_none() && steps().any(Step::writes_memory);
    let locals = if declared.tails.is_some() { declared.locals } else { 1024 };
    // The three offsets into the cage come from the host, not the guest.
    emit!("define internal i64 @atto_turn_{i}(ptr %api, ptr %instance, ptr %cage, i64 %self, i32 %state, i32 %input, i32 %input_length, i32 %output, i32 %capacity) nounwind \"warn-stack-size\"=\"{TENANT_FRAME_BYTES}\" {{
entry:
  %slots = alloca [{locals} x i64], align 8
  %used = alloca i64, align 8
  %reply.at = alloca i64, align 8
  %reply.length = alloca i64, align 8
  %committed = alloca i64, align 8
  %short = icmp ult i32 %capacity, {room}
  br i1 %short, label %noroom, label %room
noroom:
  ret i64 -5
wrong:
  ret i64 -4
room:
  %input.wide = zext i32 %input to i64
  %source = getelementptr i8, ptr %cage, i64 %input.wide
  %length.given = zext i32 %input_length to i64
  %words = getelementptr i8, ptr %source, i32 8
  %output.wide = zext i32 %output to i64
  %reply = getelementptr i8, ptr %cage, i64 %output.wide
  %stored = getelementptr i8, ptr %instance, i32 {}", started.instance);
    if let Some(tails) = declared.tails {
        // Before anything else, because what this turn sends comes right after its input. Then comes its memory.
        emit!("  %long = icmp ugt i64 %length.given, {room}
  br i1 %long, label %wrong, label %own.memory
own.memory:
  %mem = getelementptr i8, ptr %source, i64 {}
  %given = add i64 %length.given, -{}
  %places = getelementptr i8, ptr %stored, i32 {}
  %start.place = getelementptr i8, ptr %places, i32 {}", 2 * tail_room(program.memory), declared.message.bytes(), store.bytes(), Places::of(tails).start,
            room = tail_room(program.memory));
    } else {
        emit!("  %state.wide = zext i32 %state to i64\n  %mem = getelementptr i8, ptr %cage, i64 %state.wide");
    }
    // The length first, because a shorter input has no such words. With a tail it may be longer, up to `most` bytes. A shorter
    // one wraps to a very large number then.
    let expect = |ir: &mut String, tag: &str, shape: Shape, start: bool, most: Option<u32>| ir.push_str(&format!("  %more{tag} = sub i64 %length.given, {}
  %sized{tag} = icmp ule i64 %more{tag}, {}
  br i1 %sized{tag}, label %header{tag}, label %wrong
header{tag}:
  %shape{tag} = load volatile i64, ptr %source, align 1
  %fits{tag} = icmp eq i64 %shape{tag}, {}
  br i1 %fits{tag}, label %taken{tag}, label %wrong
taken{tag}:
", shape.bytes(), most.unwrap_or(0), shape.header(start) | if most.is_some() { TAIL_BIT } else { 0 }));
    // What a test can make a commit fail on.
    let word = |ir: &mut String, tag: &str, shape: Shape, words: &str| -> Option<String> {
        if !cfg!(feature = "commit-test") || shape.words == 0 || shape.is_actor(0) { return None; }
        ir.push_str(&format!("  %word{tag} = load volatile i64, ptr {words}, align 1\n"));
        Some(format!("%word{tag}"))
    };
    let frame = |words, tail| Frame {
        tenant: true, restarts: true, size: program.memory, mask: program.memory - 1, words: Some(words),
        turn: declared.tails.map(|tails| TurnMemory {
            tail, reply: 8 * u32::from(declared.reply), kept: started.words, about: started.about, most: tails.kept.map_or(0, |n| 1 << n),
        }),
    };
    if let Some(start) = start {
        emit!("  %seen = load atomic i32, ptr %stored acquire, align 8
  %arguments = getelementptr i8, ptr %instance, i32 {}
  %done = getelementptr i8, ptr %instance, i32 {}
  %begun = getelementptr i8, ptr %instance, i32 {}
  %fresh = icmp eq i32 %seen, 0
  br i1 %fresh, label %arrive, label %again
arrive:", started.arguments, started.done, started.begun);
        let most = declared.tails.and_then(|tails| tails.start).map(|n| 1 << n);
        expect(ir, ".a", start.arguments, true, most);
        store.load(ir, ".a", clears);
        copy(ir, "%arguments", "%words", 8 * u32::from(start.arguments.words));
        if let Some(most) = most {
            emit!("  %arrived = getelementptr i8, ptr %source, i32 {}
  %tail.field.a = getelementptr i8, ptr %instance, i32 {}
  store i64 %more.a, ptr %tail.field.a, align 8", start.arguments.bytes(), started.tail);
            copy_range(ir, Range("%start.place", "0", most - 1), Range("%arrived", "0", program.memory - 1), "%more.a");
        }
        store.commit(ir, ".a", None);
        emit!("  br label %begin
again:
  %ran = load i32, ptr %begun, align 8
  %runs = icmp eq i32 %ran, 0
  br i1 %runs, label %begin, label %ordinary
begin:");
        // Whether this turn's message is the arguments.
        emit!("  %own = phi i1 [ true, %taken.a ], [ false, %again ]");
        store.load(ir, ".s", clears);
        emit!("  %was = load i32, ptr %done, align 8
  %never = icmp eq i32 %was, 0
  %first = zext i1 %never to i32");
        let frame = frame("%arguments", if most.is_some() { "%start.tail" } else { "0" });
        if declared.tails.is_some() {
            let from = match most {
                Some(most) => {
                    emit!("  %tail.field = getelementptr i8, ptr %instance, i32 {}\n  %start.tail = load i64, ptr %tail.field, align 8", started.tail);
                    Range("%start.place", "0", most - 1)
                }
                None => frame.memory("0"),
            };
            frame.begin(ir, ".s", from)?;
        }
        if !body(ir, program.steps.len(), &start.steps, &frame)?.is_empty() { return Err("result of the start step"); }
        emit!("  store i64 1, ptr %done, align 8");
        let fault = word(ir, ".s", start.arguments, "%arguments");
        store.commit(ir, ".s", fault.as_deref().map(|word| ("i64", word)));
        emit!("  store i64 1, ptr %begun, align 8
  br i1 %own, label %started, label %ordinary
started:
  ret i64 0
ordinary:");
    }
    let message_tail = declared.tails.is_some_and(|tails| tails.message);
    expect(ir, "", declared.message, false, message_tail.then_some(program.memory));
    store.load(ir, "", clears);
    let frame = frame("%words", if message_tail { "%given" } else { "0" });
    if declared.tails.is_some() {
        emit!("  %message.tail = getelementptr i8, ptr %source, i32 {}", declared.message.bytes());
        frame.begin(ir, ".m", Range("%message.tail", "0", program.memory - 1))?;
    }
    let reply = body(ir, 0, &program.steps, &frame)?;
    if reply.len() != usize::from(declared.reply) { return Err("reply"); }
    let fault = word(ir, "", declared.message, "%words");
    store.commit(ir, "", fault.as_deref().map(|word| ("i64", word)));
    for (n, word) in reply.iter().enumerate() {
        emit!("  %reply.{n} = getelementptr i8, ptr %reply, i32 {}
  store volatile i64 {word}, ptr %reply.{n}, align 1", 8 * n);
    }
    if declared.tails.is_some_and(|tails| tails.reply) {
        emit!("  %reply.from = load i64, ptr %reply.at, align 8
  %reply.bytes = load i64, ptr %reply.length, align 8
  %reply.to = getelementptr i8, ptr %reply, i32 {}", 8 * reply.len());
        copy_range(ir, Range("%reply.to", "0", program.memory - 1), frame.memory("%reply.from"), "%reply.bytes");
        emit!("  %reply.all = add i64 %reply.bytes, {}\n  ret i64 %reply.all", 8 * reply.len());
    } else {
        emit!("  ret i64 {}", 8 * reply.len());
    }
    failed(ir);
    ir.push_str("}\n");
    Ok(())
}

const INTRINSICS: &str = "declare { i64, i1 } @llvm.sadd.with.overflow.i64(i64, i64)
declare { i64, i1 } @llvm.ssub.with.overflow.i64(i64, i64)
declare { i64, i1 } @llvm.smul.with.overflow.i64(i64, i64)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
";

/// The functions that work on ranges, each with how a call names it. A module has those that it uses. They mask every single access, so that a mispredicted end of a loop cannot leave
/// the range either. The empty asm keeps the optimizer from proving the mask redundant, and the volatile accesses keep it from
/// making a library call of a loop.
fn bulk() -> [(&'static str, String); 4] {
    // The address `%{name}` of byte `%{n}` after `%{at}`, masked.
    let at = |name: &str, base: &str, at: &str, n: &str, mask: &str| format!("  %{name}.sum = add i64 %{at}, %{n}
  %{name}.opaque = call i64 asm \"\", \"=r,0\"(i64 %{name}.sum)
  %{name}.masked = and i64 %{name}.opaque, %{mask}
  %{name} = getelementptr i8, ptr %{base}, i64 %{name}.masked\n");
    // A loop `name` from `%{from}` up, in steps of `step`, as long as a whole step is left. `%{name}.n` ends as the first number left.
    let up = |name: &str, entry: &str, from: &str, step: u32, body: String, last: &str, next: &str| format!("  br label %{name}
{name}:
  %{name}.n = phi i64 [ {from}, %{entry} ], [ %{name}.end, %{last} ]
  %{name}.end = add i64 %{name}.n, {step}
  %{name}.fits = icmp ule i64 %{name}.end, %length
  br i1 %{name}.fits, label %{name}.round, label %{next}
{name}.round:
{body}  br label %{name}
{next}:\n");
    let moved = |name: &str, n: &str, ty: &str| at(&format!("{name}.f"), "from.base", "from", n, "from.mask")
        + &format!("  %{name}.v = load volatile {ty}, ptr %{name}.f, align 1\n") + &at(&format!("{name}.t"), "to.base", "to", n, "to.mask")
        + &format!("  store volatile {ty} %{name}.v, ptr %{name}.t, align 1\n");
    let down = |name: &str, entry: &str, from: &str, step: u32, ty: &str, next: &str| format!("  br label %{name}
{name}:
  %{name}.n = phi i64 [ {from}, %{entry} ], [ %{name}.less, %{name}.round ]
  %{name}.enough = icmp uge i64 %{name}.n, {step}
  br i1 %{name}.enough, label %{name}.round, label %{next}
{name}.round:
  %{name}.less = sub i64 %{name}.n, {step}
{}  br label %{name}
{next}:\n", moved(name, &format!("{name}.less"), ty));
    let differs = |name: &str, ty: &str| {
        let n = format!("{name}.n");
        // The first byte counts most.
        let wide = |side: &str| if ty == "i64" { format!("  %{name}.{side}.w = call i64 @llvm.bswap.i64(i64 %{name}.{side}.v)\n") }
            else { format!("  %{name}.{side}.w = zext i8 %{name}.{side}.v to i64\n") };
        ["left", "right"].map(|side| at(&format!("{name}.{side}"), "base", side, &n, "mask")
            + &format!("  %{name}.{side}.v = load volatile {ty}, ptr %{name}.{side}, align 1\n") + &wide(side)).concat()
            + &format!("  %{name}.same = icmp eq i64 %{name}.left.w, %{name}.right.w
  br i1 %{name}.same, label %{name}.on, label %differ
{name}.on:\n")
    };
    // A range that moves up is copied from its end, so that nothing is written before it is read.
    let copy = format!("define internal void @atto_copy(ptr %to.base, i64 %to, i64 %to.mask, ptr %from.base, i64 %from, i64 %from.mask, i64 %length) nounwind noinline {{
entry:
  %same = icmp eq ptr %to.base, %from.base
  %above = icmp ugt i64 %to, %from
  %down = and i1 %same, %above
  br i1 %down, label %downward, label %upward
upward:
{}{}  ret void
downward:
{}{}  ret void
}}
", up("u", "upward", "0", 8, moved("u", "u.n", "i64"), "u.round", "u.rest"),
        up("v", "u.rest", "%u.n", 1, moved("v", "v.n", "i8"), "v.round", "v.rest"),
        down("d", "downward", "%length", 8, "i64", "d.rest"),
        down("e", "d.rest", "%d.n", 1, "i8", "e.rest"));
    let compare = format!("declare i64 @llvm.bswap.i64(i64)
define internal i64 @atto_compare(ptr %base, i64 %left, i64 %right, i64 %mask, i64 %length) nounwind noinline {{
entry:
{}{}  ret i64 0
differ:
  %x = phi i64 [ %w.left.w, %w.round ], [ %b.left.w, %b.round ]
  %y = phi i64 [ %w.right.w, %w.round ], [ %b.right.w, %b.round ]
  %less = icmp ult i64 %x, %y
  %result = select i1 %less, i64 -1, i64 1
  ret i64 %result
}}
", up("w", "entry", "0", 8, differs("w", "i64"), "w.on", "w.rest"), up("b", "w.rest", "%w.n", 1, differs("b", "i8"), "b.on", "b.rest"));
    let clear = format!("define internal void @atto_clear(ptr %base, i64 %from, i64 %mask, i64 %length) nounwind noinline {{
entry:
{}  ret void
}}
", up("c", "entry", "0", 8, at("c.p", "base", "from", "c.n", "mask") + "  store volatile i64 0, ptr %c.p, align 1\n", "c.round", "c.rest"));
    let words = format!("define internal void @atto_words(ptr %to.base, ptr %from.base, i64 %length) nounwind noinline {{
entry:
{}  ret void
}}
", up("o", "entry", "0", 8, "  %o.f = getelementptr i8, ptr %from.base, i64 %o.n
  %o.v = load volatile i64, ptr %o.f, align 1
  %o.t = getelementptr i8, ptr %to.base, i64 %o.n
  store volatile i64 %o.v, ptr %o.t, align 1\n".into(), "o.round", "o.rest"));
    [("void @atto_copy(", copy), ("i64 @atto_compare(", compare), ("void @atto_clear(", clear), ("void @atto_words(", words)]
}
const KIND: &str = "{ ptr, i32, i32, i32, i32, i32, i32 }";

/// A clang that builds tenant modules for the machine it runs on. The host chooses it, never a tenant.
pub struct Clang { path: PathBuf, version: Vec<u8>, flags: Vec<&'static str> }

impl Clang {
    /// Asks the clang at `path` for its version, which becomes part of every artifact key.
    pub fn new(path: impl Into<PathBuf>) -> Result<Self, String> {
        let mut flags = vec!["--no-default-config", "-O2", "-fPIC", "-Wno-override-module", "-Werror=frame-larger-than"];
        // Otherwise Linux gets calls into the compiler's support library, which a guest may not import.
        if cfg!(target_arch="aarch64") { flags.push("-mno-outline-atomics"); }
        let mut clang = Self { path: path.into(), version: Vec::new(), flags };
        clang.version = clang.run(&["--version"], b"")?;
        if clang.version.is_empty() { return Err("clang gave no version".into()); }
        Ok(clang)
    }

    /// Runs with an empty environment, because variables can change what clang does.
    fn run(&self, args: &[&str], input: &[u8]) -> Result<Vec<u8>, String> {
        let mut child = Command::new(&self.path).env_clear().args(&self.flags).args(args)
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
            .spawn().map_err(|e| format!("clang: {e}"))?;
        // clang reads all of its input before it writes. If it stops early, its message says why.
        let written = child.stdin.take().ok_or("clang input")?.write_all(input);
        let out = child.wait_with_output().map_err(|e| format!("clang: {e}"))?;
        if !out.status.success() { return Err(format!("clang: {}", String::from_utf8_lossy(&out.stderr))); }
        written.map_err(|e| format!("clang: {e}"))?;
        Ok(out.stdout)
    }

    /// Key of the module that `compile_tenant_module` builds from these programs here.
    ///
    /// It covers every program byte and its position, this compiler and its dependencies, clang's
    /// version, target and flags, the guest ABI and the fixed sizes. A host works out the key from the
    /// tenant's programs and refuses a library that carries another one. The key is not a signature:
    /// see atto-assembly `spec/artifact-key.md`.
    pub fn tenant_artifact_key(&self, programs: &[&[u8]]) -> [u8; 32] {
        let mut hash = Sha256::new();
        // Each part is preceded by its length, so no two lists of parts run together.
        let mut part = |bytes: &[u8]| { hash.update((bytes.len() as u64).to_le_bytes()); hash.update(bytes); };
        part(ARTIFACT_MARK);
        part(include_bytes!("lib.rs"));
        part(include_bytes!("../Cargo.toml")); // pins the validator
        part(&self.version); // names the target too
        part(self.flags.join(" ").as_bytes());
        for n in [TENANT_GUEST_ABI, TENANT_PADDING_BYTES, TENANT_SCRATCH_BYTES, TENANT_WORDS_SCRATCH_BYTES, TENANT_FRAME_BYTES, ACTOR_SLOTS] { part(&n.to_le_bytes()); }
        part(&(programs.len() as u64).to_le_bytes());
        for program in programs { part(program); }
        #[cfg(feature = "commit-test")]
        part(format!("{:?}", FAULT.get()).as_bytes());
        hash.finalize().into()
    }

    /// Compile v3 to v9 programs into one object that exports `ores_vm_guest_module` and
    /// `atto_artifact_key`. See [`lower_tenant_module`].
    pub fn compile_tenant_module(&self, programs: &[&[u8]]) -> Result<Vec<u8>, String> {
        let ir = lower_tenant_module(programs, &self.tenant_artifact_key(programs))?;
        self.run(&["-c", "-x", "ir", "-", "-o", "-"], ir.as_bytes())
    }

    /// Only for tests. A turn that gets the message `message` fails in the middle of its commit. With
    /// `unsafe_commit` every turn also writes over the copy in use, which shows that a test can tell.
    #[cfg(feature = "commit-test")]
    pub fn compile_with_commit_fault(&self, programs: &[&[u8]], message: i64, unsafe_commit: bool) -> Result<Vec<u8>, String> {
        FAULT.set(Some((message, unsafe_commit)));
        let module = self.compile_tenant_module(programs);
        FAULT.set(None);
        module
    }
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
