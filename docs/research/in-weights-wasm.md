# In-weights WASM CPU

Status: prototype, continued on `feat/in-weights-memory`, implemented in
`src/in_weights_wasm.rs`. The first prototype (`feat/in-weights-wasm`)
covered a straight-line numeric i32 subset; this iteration adds bitwise ALU
instructions, `local.tee`, `select` and linear memory.

## Motivation

[Qwenputer](https://github.com/divagr18/qwenputer) explores the idea of a
RISC-V CPU compiled into pretrained transformer weights: the instruction set
semantics live in the weights, and executing a program is running the
transformer. This prototype takes the same thesis to its smallest useful
form for this repository: compile a tiny straight-line WASM subset into a
sequence of f32 layer operations, where **the layers are computed by a
compiler, not learned**, and validate every step against a real `wasmi`
interpreter.

The exercise separates two questions that are easy to conflate:

1. *Can a program be represented exactly as a fixed sequence of tensor
   operations?* (this prototype: yes, for a straight-line i32 subset with
   bitwise ops and memory)
2. *Can those tensor operations be embedded in a transformer and learned or
   distilled?* (Qwenputer's territory; out of scope here - no training, no
   GPU code)

## The subset

| instruction   | opcode | immediate                     |
|---------------|--------|-------------------------------|
| `i32.const`   | `0x41` | 4-byte little-endian `i32`     |
| `i32.add`     | `0x6a` | -                             |
| `i32.sub`     | `0x6b` | -                             |
| `i32.mul`     | `0x6c` | -                             |
| `i32.and`     | `0x71` | -                             |
| `i32.or`      | `0x72` | -                             |
| `i32.xor`     | `0x73` | -                             |
| `i32.shl`     | `0x74` | -                             |
| `i32.shr_u`   | `0x76` | -                             |
| `i32.eqz`     | `0x45` | -                             |
| `local.get`   | `0x20` | 4-byte little-endian `u32`     |
| `local.set`   | `0x21` | 4-byte little-endian `u32`     |
| `local.tee`   | `0x22` | 4-byte little-endian `u32`     |
| `select`      | `0x1b` | -                             |
| `i32.load`    | `0x28` | -                             |
| `i32.store`   | `0x36` | -                             |
| `drop`        | `0x1a` | -                             |

`Program::parse(&[u8])` reads this flat stream. The opcode *values* are the
real WebAssembly opcodes, but the stream is deliberately not the WebAssembly
binary format: no sections, no LEB128, no types. The point of the prototype
is the compilation, not the parser.

## Why bit-sliced

A layer computes `y = A x + Q(x, x)`, a polynomial map of degree at most
two, and a finite composition of such layers is again a polynomial of
bounded degree. Bitwise instructions are not bounded-degree polynomials of a
numeric encoding: exact `i32.and` on `k`-bit inputs needs degree `2^k`,
because every output bit is a degree-`k` polynomial in the operand bits. A
numeric machine (the first prototype) therefore cannot host them exactly -
it can only be exact for operands that happen to be single bits.

This iteration switches the machine to a **bit-sliced** representation: an
i32 is 32 bit planes `b_0..b_31` with value `sum_i b_i 2^i`, stored in 32
consecutive state slots. Over bits every instruction is a low-degree
polynomial, so each one compiles to a few layer operations.

## Machine state

```text
[ 1.0 | stack bits | local bits | scratch bits | memory bits ]
  ^          ^           ^            ^              ^
  |          |           |            |              `- 64 i32 cells (only when used)
  |          |           |            `- instruction temporaries
  |          |           `- local variables
  |          `- operand stack
  `- constant slot, always 1.0
```

Every i32 value (stack slot, local, memory cell) occupies 32 slots, least
significant bit first. The constant slot keeps affine writes linear: writing
a constant `c` to a bit is `c * e_const`, because the constant slot already
holds `1.0`.

`MachineState { stack, locals, memory, top }` is the decoded view of that
vector. Because the subset is straight-line code, the stack pointer after
every instruction is known at compile time: it is never stored inside the
state, which keeps every layer a pure map on values.

## Layers

One `CompiledLayer` per elementary tensor operation; an instruction emits one
or more layers. A layer computes

```text
y_i = sum_j A[i, j] * x_j  +  sum_{j, k} Q[i, j, k] * x_j * x_k
```

`A` and `Q` are stored sparsely: most state slots are carried through
unchanged (the identity), and a layer only lists the rows it overwrites plus
their non-zero terms. This matters because the bit-sliced state has a few
thousand slots while a layer touches a few hundred.

Construction per instruction (identity everywhere unless stated):

| instruction      | layer construction                                                        |
|------------------|---------------------------------------------------------------------------|
| `i32.const c`    | bit row := `c_i * e_const`                                                 |
| `local.get k`    | bit row of pushed slot := `e_local[k][i]`                                  |
| `local.set k`    | `local[k][i] := stack top bit i`                                           |
| `local.tee k`    | as `local.set`, but the stack slot is kept                                 |
| `drop`           | popped bit rows := 0                                                      |
| `i32.and`        | `Q[dst_i, a_i, b_i] = 1`                                                   |
| `i32.or`         | `A[dst_i, a_i] = A[dst_i, b_i] = 1`, `Q[dst_i, a_i, b_i] = -1`              |
| `i32.xor`        | `A[dst_i, a_i] = A[dst_i, b_i] = 1`, `Q[dst_i, a_i, b_i] = -2`              |
| `i32.eqz`        | OR-reduce the 32 bits with a product tree, then `1 - or`                   |
| `select`         | OR-reduce the condition to `c01`, then `dst_i = b_i + c01*(a_i - b_i)`     |
| `i32.shl`/`shr_u` | one-hot over the low 5 count bits, then a bilinear bit permutation       |
| `i32.add`        | ripple carry: 1 layer for propagate bits + 32 layers for carry and sum    |
| `i32.sub`        | as `i32.add` with complemented `b` and carry-in 1                          |
| `i32.mul`        | 32 rounds of shift-and-add (32 x 33 layers)                                |
| `i32.load`       | address one-hot (6 layers), then `Q[dst_i, s_k, mem[k][i]] = 1` per cell   |
| `i32.store`      | address one-hot, then `mem[k][i] := mem[k][i] + s_k*(value_i - mem[k][i])` |

All of these are exact: over bits, `and`/`or`/`xor` are bilinear, addition is
a carry chain built from `maj`/`xor` expressed bilinearly, multiplication is
repeated addition, shifts move bits through a one-hot selector, and memory
access is a one-hot row selection.

## Memory

Linear memory is 64 i32 cells held in the machine state as 2048 bit slots
(only allocated when a program touches memory). It is byte-addressed like
WebAssembly: the cell index is the address shifted right by two. The one-hot
selector

```text
s_k = [ address >> 2 == k ]
```

is the product of six bit matches over address bits 2..8, built level by
level: initialise `s_k = 1`, then for each address bit multiply `s_k` by the
bit or its complement. A **store** is then a rank-1 update per cell
(`mem_k := mem_k + s_k * (value - mem_k)`), which leaves exactly the selected
cell changed; a **load** is a query (`dst_i := sum_k s_k * mem[k][i]`).

The construction is exact for any computed address that is 4-byte aligned
and below 256 bytes (64 cells): the selector is an exact 0/1 indicator
because all factors are 0/1 bits. Unaligned addresses are read as if
aligned, and addresses beyond the 64 cells wrap modulo 64 - WebAssembly
would trap on the latter; traps are not modelled. The wasmi oracle module
defines one 64 KiB page, so the first 64 cells agree exactly.

## The wasmi oracle

`Program::wasm_module(num_locals)` emits a genuine WebAssembly binary:

- type section (`0x60`, `i32` params for the locals, one `i32` result per
  live stack value),
- function section,
- memory section (one memory, minimum one page) when the program touches
  memory,
- export section (`run`),
- code section with the same instruction stream, LEB128 immediates, memory
  arguments (`align = 2`, `offset = 0`) and a trailing `end`.

`run_wasmi(bytes, params)` instantiates it with wasmi and returns the `i32`
results. Tests compare:

- **every instruction step by step**: for each prefix of a program, the
  prefix is emitted as a module that additionally returns all locals and all
  memory cells, and the decoded `MachineState` (stack, locals, memory) of
  the compiled layers is compared against wasmi;
- **50 random straight-line programs** drawn from the extended subset
  (including bitwise ops, shifts, `select`, `local.tee` and memory access
  with aligned constant addresses), generated by a deterministic LCG and
  compared exactly against wasmi's output - no value filter is needed,
  because the bit-sliced machine is exact for the full i32 range. The
  generator pushes a store's address *below* its value, as wasm requires:
  an earlier version pushed the address on top, which swapped the operands
  and surfaced as a memory mismatch once, at an address of 1;
- **the unaligned divergence, on purpose**: `unaligned_access_aliases_to_the_containing_cell`
  asserts that the machine stores into the containing cell while wasmi
  spreads the write across two (`7` versus `7 << 16`), so the scope limit
  above is checked rather than merely documented;
- **a hand-written stack/memory program** that stores values, loads them
  back in a different order, computes an address, and rewrites a cell;
- **determinism**: the same program compiled twice produces bit-identical
  layer terms.

## Exact vs approximate

- **Exact in real arithmetic**: every instruction of the subset. The layer
  algebra (sparse affine + bilinear) is closed under everything the subset
  does.
- **Exact in f32**: the whole machine. All state values are 0 or 1 and every
  layer output is a sum of at most a few terms `±x_j` or `±x_j x_k`, i.e. a
  small integer that f32 represents exactly. This covers the full 32-bit
  i32 semantics (two's complement, wrapping) - a stronger guarantee than
  the numeric prototype, which was exact only up to `2^24`.
- **Approximate**: only the *readout* of a 32-bit value as a single f32
  number (`sum_i b_i 2^i` evaluated in f32), which rounds above `2^24`. The
  machine itself keeps the exact bits; `MachineState` decodes them exactly.
- **Not modelled**: control flow, calls, traps, unaligned or out-of-range
  memory accesses, multi-page memory, non-i32 values.
- **Structural cost**: the bilinear tensor is sparse but the state is wide
  (32 slots per value, 2048 for memory); `i32.mul` is ~1000 layers because it
  is a ripple-carry shift-and-add. This is a correctness prototype, not a
  performance one.

## Mapping to real in-weights CPUs (Qwenputer)

The shared thesis is that a CPU can be *described* by weights and executed by
a tensor program. Differences of this prototype:

- weights are computed by a compiler, not pretrained or learned;
- the state is an explicit activation vector (bit planes of stack, locals and
  memory), not hidden states inside a transformer;
- the program is straight-line, so the program counter and stack pointer are
  static - no data-dependent routing is needed;
- the instruction set is a WASM subset, not RISC-V.

In Qwenputer the same ingredients appear as a fetch-decode-execute loop over
a register file: instruction fetch becomes attention over instruction memory,
decode becomes comparisons in MLPs, and execute becomes the arithmetic data
path. This prototype covers the data path exactly (including bitwise ops and
memory) and leaves the control plane for the next step.

## Next steps

1. **Control flow with a program counter**: `block`, `loop`, `if`, `br`,
   `br_if` need a program counter in the state and data-dependent routing.
   With the bit-sliced machine a predicated update is just masking (the
   condition is already a 0/1 bit), so a fixed-iteration-count interpreter
   (run every instruction, mask state updates by the active flag) is the
   natural next milestone. In transformer terms: attention over instruction
   memory for fetch, plus a predicated state update.
2. **Higher-level primitives** on top of the instruction set:
   - a **hash table**: open addressing needs address arithmetic, masks and
     probe loops - the memory ops here plus control flow suffice;
   - a **stack/queue**: a stack pointer local plus load/store, already
     expressible without control flow if the depth is static;
   - a **diff applier**: sequence-of-edits over memory, again memory ops
     plus control flow.
3. **Calls and frames**: multiple stack regions, or a stack of state
   vectors.
4. **Performance**: sparse bilinear terms are already stored sparsely;
   multiplier trees (Wallace/Dadda) would cut `i32.mul` from ~1000 layers to
   a few dozen.
5. **Real binaries**: parse actual `.wasm` with `wasmparser` into this IR
   instead of the toy encoding.

## Reproduce

```sh
nix develop --command cargo check --lib
nix develop --command cargo test --lib in_weights_wasm
```
