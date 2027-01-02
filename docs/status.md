Two outputs, both checked by the validator first:

- **Host functions, v0–v3** (`lower_binary`). Checked calls need a valid, aligned i32 output. v3 needs a little-endian target.
- **Tenant VM modules, v3–v8** (`Clang::compile_tenant_module`). They mean the same as the Cranelift backend's: same exports, memory, statuses, host calls and artifact key format. The host supplies clang, whose version, target and flags are part of the key. Built for the machine it runs on, x86-64 or arm64.

Guest offsets and actor slots are masked after their checks, behind an optimizer barrier, so a mispredicted check stays inside the region. Plain tenant memory accesses are volatile, because overlapping turns may race and LLVM may otherwise read a racing value twice.

[atto-assembly-conformance](https://github.com/atto-lang/atto-assembly-conformance) runs both backends in the real TenantVm. AttoAssembly is not yet approved for untrusted tenants.
