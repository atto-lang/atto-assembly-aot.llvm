# AttoAssembly LLVM AOT Backend

An optimizing ahead-of-time native compiler for validated
AttoAssembly modules using LLVM.

## Objectives

- High-performance native code generation.
- Cross-platform compilation.
- Ownership-aware optimization.
- Security-preserving instruction lowering.
- Bounds-check elimination when proven safe.
- Alias analysis based on verified ownership contracts.
- SIMD and vectorization.
- Link-time optimization.
- Native object and library generation.
- OresVM and TenantVM integration.

## Proposed compilation pipeline

Validated AttoAssembly module
    -> LLVM IR
    -> Optimization and verification
    -> Native object artifact
    -> Artifact qualification
    -> OresVM loading and execution

## Verification requirements

- Preserve observable instruction semantics.
- Preserve memory and ownership invariants.
- Preserve capability restrictions.
- Preserve cancellation and effect contracts.
- Avoid introducing undefined behavior.
- Qualify security-sensitive optimization passes.
- Investigate Alive2-style translation validation.
- Differentially test against the Cranelift backend.

## Constraints

- AOT execution required.
- No interpreter.
- No mandatory JIT.
- No tracing garbage collection.
- No Python implementation code.
- Prefer Rust orchestration and audited LLVM bindings.

## References

- https://github.com/llvm/llvm-project
- https://github.com/AliveToolkit/alive2
- https://github.com/atto-lang/atto-assembly
- https://github.com/atto-lang/atto-assembly-aot.cranelift
- https://github.com/atto-lang/atto-assembly-verification

## Status

Host functions and tenant VM modules work. See [docs/status.md](docs/status.md).
