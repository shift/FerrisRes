//! In-weights WASM: a tiny WASM subset compiled into f32 layer operations.
//!
//! This module prototypes the "CPU in the weights" idea: instead of
//! interpreting a program, we *compile* it into a sequence of fixed f32
//! layers whose weights are computed (not learned) from the program. Running
//! the program is then a plain sequence of layer applications - exactly the
//! kind of operation a transformer layer stack performs.
//!
//! Every compiled layer is validated against a real [`wasmi`] interpreter:
//! the same [`Program`] is also emitted as an actual WebAssembly binary and
//! executed by wasmi, both end to end and step by step.
//!
//! # The subset
//!
//! | instruction   | opcode | immediate                  |
//! |---------------|--------|----------------------------|
//! | `i32.const`   | `0x41` | 4-byte little-endian `i32`  |
//! | `i32.add`     | `0x6a` | -                          |
//! | `i32.sub`     | `0x6b` | -                          |
//! | `i32.mul`     | `0x6c` | -                          |
//! | `i32.and`     | `0x71` | -                          |
//! | `i32.or`      | `0x72` | -                          |
//! | `i32.xor`     | `0x73` | -                          |
//! | `i32.shl`     | `0x74` | -                          |
//! | `i32.shr_u`   | `0x76` | -                          |
//! | `i32.eqz`     | `0x45` | -                          |
//! | `local.get`   | `0x20` | 4-byte little-endian `u32`  |
//! | `local.set`   | `0x21` | 4-byte little-endian `u32`  |
//! | `local.tee`   | `0x22` | 4-byte little-endian `u32`  |
//! | `select`      | `0x1b` | -                          |
//! | `i32.load`    | `0x28` | -                          |
//! | `i32.store`   | `0x36` | -                          |
//! | `drop`        | `0x1a` | -                          |
//!
//! The opcode *values* are the real WebAssembly opcodes, but the byte stream
//! is deliberately not the WebAssembly binary format: there are no sections,
//! no LEB128 immediates and no type information. [`Program::parse`] is a flat
//! opcode walk with fixed-width immediates; the point of this module is the
//! compilation into layers, not a binary parser. [`Program::wasm_module`]
//! emits a genuine WebAssembly binary for the oracle.
//!
//! # Why bit-sliced
//!
//! A layer computes `y = A x + Q(x, x)`, i.e. a polynomial map of degree at
//! most two, and any finite composition of such layers is again a polynomial
//! of bounded degree. Bitwise instructions are not bounded-degree polynomials
//! of a numeric encoding: exact `i32.and` on `k`-bit inputs needs degree
//! `2^k` (every bit of the result is a degree-`k` polynomial in the operand
//! bits). A numeric machine therefore cannot host them exactly.
//!
//! This module represents every i32 as 32 bit planes instead: a value is
//! `sum_i b_i 2^i` with `b_i` in `{0, 1}` stored in separate state slots.
//! Over bits every instruction of the subset is a low-degree polynomial, so
//! it compiles to a handful of layer operations:
//!
//! - `i32.and` / `i32.or` / `i32.xor` are one bilinear layer (per bit),
//! - `i32.add`/`i32.sub` are a ripple-carry chain: one layer for the
//!   propagate bits and 32 layers for carry/sum,
//! - `i32.mul` is 32 rounds of shift-and-add,
//! - shifts build a one-hot selector over the low 5 bits of the count and
//!   then move bits through a bilinear layer,
//! - `i32.eqz` OR-reduces the 32 bits with a product tree,
//! - `select` normalises its condition and then blends the two values,
//! - `i32.load`/`i32.store` resolve the address to a one-hot row selector and
//!   read/write the memory cell with a bilinear layer.
//!
//! Because every state value is `0` or `1`, every layer evaluation is exact
//! in f32: sums of a few 0/1 terms are small integers exactly representable
//! in 24 bits of mantissa. The bit-sliced machine is therefore exact for the
//! *full* 32-bit i32 semantics, including two's complement and wrapping.
//!
//! # Machine state
//!
//! A running machine is a flat f32 vector
//!
//! ```text
//! [ 1.0 | stack bits | local bits | scratch bits | memory bits ]
//! ```
//!
//! Each value occupies [`BITS`] consecutive slots (least significant bit
//! first), each memory cell likewise. The constant slot is always `1.0` and
//! lets affine writes stay linear (`row := c * e_const`). Scratch slots hold
//! temporaries of one instruction and are dead between instructions.
//!
//! [`MachineState`] is the decoded view of that vector (`stack`, `locals`,
//! `memory`, `top`). Because the subset is straight-line code, the stack
//! pointer after every instruction is known at compile time, so `top` is
//! static per instruction and never has to be represented inside the state.
//!
//! # Layers
//!
//! One [`CompiledLayer`] per elementary tensor operation. A layer computes
//!
//! ```text
//! y_i = sum_j A[i, j] * x_j  +  sum_{j, k} Q[i, j, k] * x_j * x_k
//! ```
//!
//! where `A` is a matrix and `Q` is the bilinear readout tensor. Both are
//! stored sparsely (rows that a layer does not touch are carried through
//! unchanged), because the bit-sliced state has a few thousand slots while a
//! layer only ever touches a few hundred of them. `i32.mul`, shifts and
//! memory addressing are the instructions that need more than one layer.
//!
//! # Exactness
//!
//! The compilation is exact in real arithmetic for every instruction of the
//! subset, and exact in f32 as well: all state values are `0` or `1` and every
//! layer output is a sum of at most a few terms `±x_j` or `±x_j x_k`, i.e. a
//! small integer. The only approximation is the *readout* of a 32-bit value as
//! an f32 number, which rounds above `2^24`; the machine itself keeps the
//! exact bits. See `docs/research/in-weights-wasm.md` for the discussion.

use crate::error::{FerrisResError, Result};

/// Opcodes of the tiny subset.
///
/// These are the real WebAssembly opcode values, which keeps the mapping to
/// the [`wasmi`] oracle obvious. The byte stream produced by
/// [`Program::encode`] is not a WebAssembly binary (see the module docs).
pub mod opcode {
    /// `drop`.
    pub const DROP: u8 = 0x1a;
    /// `select`.
    pub const SELECT: u8 = 0x1b;
    /// `local.get`, followed by a 4-byte little-endian `u32`.
    pub const LOCAL_GET: u8 = 0x20;
    /// `local.set`, followed by a 4-byte little-endian `u32`.
    pub const LOCAL_SET: u8 = 0x21;
    /// `local.tee`, followed by a 4-byte little-endian `u32`.
    pub const LOCAL_TEE: u8 = 0x22;
    /// `i32.load`.
    pub const I32_LOAD: u8 = 0x28;
    /// `i32.store`.
    pub const I32_STORE: u8 = 0x36;
    /// `i32.const`, followed by a 4-byte little-endian `i32`.
    pub const I32_CONST: u8 = 0x41;
    /// `i32.eqz`.
    pub const I32_EQZ: u8 = 0x45;
    /// `i32.add`.
    pub const I32_ADD: u8 = 0x6a;
    /// `i32.sub`.
    pub const I32_SUB: u8 = 0x6b;
    /// `i32.mul`.
    pub const I32_MUL: u8 = 0x6c;
    /// `i32.and`.
    pub const I32_AND: u8 = 0x71;
    /// `i32.or`.
    pub const I32_OR: u8 = 0x72;
    /// `i32.xor`.
    pub const I32_XOR: u8 = 0x73;
    /// `i32.shl`.
    pub const I32_SHL: u8 = 0x74;
    /// `i32.shr_u`.
    pub const I32_SHR_U: u8 = 0x76;
}

/// Bits per machine value (a full i32).
const BITS: usize = 32;

/// Number of i32 cells in the linear memory.
const MEMORY_CELLS: usize = 64;

/// Scratch groups: temporaries used inside one instruction's layers.
const SCRATCH_GROUPS: usize = 8;

/// Scratch slots in the state vector.
const SCRATCH_BITS: usize = SCRATCH_GROUPS * BITS;

/// Index of the constant slot in the state vector. It always holds `1.0`.
const CONST_SLOT: usize = 0;

// Scratch group assignments (each group is BITS slots).
/// Propagate bits / OR-tree temporaries.
const P: usize = 0;
/// Carry bits.
const C: usize = 1;
/// One-hot selector (uses two groups: `H` and `H + 1`).
const H: usize = 2;
/// Accumulator for multiplication.
const ACC: usize = 4;
/// Partial product for multiplication.
const PP: usize = 5;
/// Saved multiplicand for multiplication.
const ACOPY: usize = 6;

/// A single instruction of the supported WASM subset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Instruction {
    /// Push a signed 32-bit constant.
    I32Const(i32),
    /// Pop two values, push their wrapping 32-bit sum.
    I32Add,
    /// Pop two values, push their wrapping 32-bit difference.
    I32Sub,
    /// Pop two values, push their wrapping 32-bit product.
    I32Mul,
    /// Pop two values, push their bitwise and.
    I32And,
    /// Pop two values, push their bitwise or.
    I32Or,
    /// Pop two values, push their bitwise xor.
    I32Xor,
    /// Pop two values, push the first shifted left by the second (mod 32).
    I32Shl,
    /// Pop two values, push the first shifted right logically (mod 32).
    I32ShrU,
    /// Pop one value, push 1 if it is zero and 0 otherwise.
    I32Eqz,
    /// Push a local variable.
    LocalGet(u32),
    /// Pop a value into a local variable.
    LocalSet(u32),
    /// Pop a value into a local variable and push it back.
    LocalTee(u32),
    /// Pop a condition and two values, push the first if the condition is
    /// non-zero and the second otherwise.
    Select,
    /// Pop an address, push the i32 stored at that byte address.
    I32Load,
    /// Pop an address and a value, store the value at that byte address.
    I32Store,
    /// Pop and discard a value.
    Drop,
}

impl Instruction {
    /// Operands popped and results pushed by this instruction.
    fn operands(&self) -> (usize, usize) {
        match self {
            Instruction::I32Const(_) | Instruction::LocalGet(_) => (0, 1),
            Instruction::LocalSet(_) | Instruction::Drop => (1, 0),
            Instruction::LocalTee(_) | Instruction::I32Eqz | Instruction::I32Load => (1, 1),
            Instruction::I32Add
            | Instruction::I32Sub
            | Instruction::I32Mul
            | Instruction::I32And
            | Instruction::I32Or
            | Instruction::I32Xor
            | Instruction::I32Shl
            | Instruction::I32ShrU => (2, 1),
            Instruction::Select => (3, 1),
            Instruction::I32Store => (2, 0),
        }
    }

    /// Net change of the operand stack height caused by this instruction.
    ///
    /// This is not sufficient on its own to validate a program (binary
    /// operators need *two* operands), which is why
    /// [`Program::stack_analysis`] tracks the absolute height.
    pub fn stack_effect(&self) -> i32 {
        let (pops, pushes) = self.operands();
        pushes as i32 - pops as i32
    }

    /// Whether this instruction touches linear memory.
    pub fn uses_memory(&self) -> bool {
        matches!(self, Instruction::I32Load | Instruction::I32Store)
    }

    /// Append this instruction to a byte stream in this module's encoding.
    fn encode_into(&self, out: &mut Vec<u8>) {
        match self {
            Instruction::I32Const(value) => {
                out.push(opcode::I32_CONST);
                out.extend_from_slice(&value.to_le_bytes());
            }
            Instruction::LocalGet(index)
            | Instruction::LocalSet(index)
            | Instruction::LocalTee(index) => {
                out.push(match self {
                    Instruction::LocalGet(_) => opcode::LOCAL_GET,
                    Instruction::LocalSet(_) => opcode::LOCAL_SET,
                    _ => opcode::LOCAL_TEE,
                });
                out.extend_from_slice(&index.to_le_bytes());
            }
            Instruction::I32Add => out.push(opcode::I32_ADD),
            Instruction::I32Sub => out.push(opcode::I32_SUB),
            Instruction::I32Mul => out.push(opcode::I32_MUL),
            Instruction::I32And => out.push(opcode::I32_AND),
            Instruction::I32Or => out.push(opcode::I32_OR),
            Instruction::I32Xor => out.push(opcode::I32_XOR),
            Instruction::I32Shl => out.push(opcode::I32_SHL),
            Instruction::I32ShrU => out.push(opcode::I32_SHR_U),
            Instruction::I32Eqz => out.push(opcode::I32_EQZ),
            Instruction::Select => out.push(opcode::SELECT),
            Instruction::I32Load => out.push(opcode::I32_LOAD),
            Instruction::I32Store => out.push(opcode::I32_STORE),
            Instruction::Drop => out.push(opcode::DROP),
        }
    }

    /// Append this instruction as a real WebAssembly instruction.
    ///
    /// Unlike [`Instruction::encode_into`], immediates use LEB128, because
    /// this stream is consumed by the wasmi oracle. Memory instructions use
    /// the natural alignment and offset zero.
    fn emit_wasm(&self, out: &mut Vec<u8>) {
        match self {
            Instruction::I32Const(value) => {
                out.push(opcode::I32_CONST);
                push_i32_leb128(out, *value);
            }
            Instruction::LocalGet(index)
            | Instruction::LocalSet(index)
            | Instruction::LocalTee(index) => {
                out.push(match self {
                    Instruction::LocalGet(_) => opcode::LOCAL_GET,
                    Instruction::LocalSet(_) => opcode::LOCAL_SET,
                    _ => opcode::LOCAL_TEE,
                });
                push_u32_leb128(out, *index);
            }
            Instruction::I32Add => out.push(opcode::I32_ADD),
            Instruction::I32Sub => out.push(opcode::I32_SUB),
            Instruction::I32Mul => out.push(opcode::I32_MUL),
            Instruction::I32And => out.push(opcode::I32_AND),
            Instruction::I32Or => out.push(opcode::I32_OR),
            Instruction::I32Xor => out.push(opcode::I32_XOR),
            Instruction::I32Shl => out.push(opcode::I32_SHL),
            Instruction::I32ShrU => out.push(opcode::I32_SHR_U),
            Instruction::I32Eqz => out.push(opcode::I32_EQZ),
            Instruction::Select => out.push(opcode::SELECT),
            Instruction::I32Load => {
                out.push(opcode::I32_LOAD);
                // memarg: align = 2 (4 bytes), offset = 0.
                out.push(0x02);
                out.push(0x00);
            }
            Instruction::I32Store => {
                out.push(opcode::I32_STORE);
                out.push(0x02);
                out.push(0x00);
            }
            Instruction::Drop => out.push(opcode::DROP),
        }
    }
}

/// A straight-line program of the supported subset.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Program {
    instructions: Vec<Instruction>,
}

impl Program {
    /// Create a program from an instruction sequence.
    pub fn new(instructions: Vec<Instruction>) -> Self {
        Self { instructions }
    }

    /// The instruction sequence.
    pub fn instructions(&self) -> &[Instruction] {
        &self.instructions
    }

    /// Number of instructions.
    pub fn len(&self) -> usize {
        self.instructions.len()
    }

    /// Whether the program has no instructions.
    pub fn is_empty(&self) -> bool {
        self.instructions.is_empty()
    }

    /// Whether the program touches linear memory.
    pub fn uses_memory(&self) -> bool {
        self.instructions.iter().any(Instruction::uses_memory)
    }

    /// Parse the byte encoding documented in the module docs.
    ///
    /// Each opcode is one byte; `i32.const` and the `local.*` family are
    /// followed by a 4-byte little-endian immediate. Unknown opcodes and
    /// truncated immediates are rejected.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut instructions = Vec::new();
        let mut cursor = 0usize;
        while cursor < bytes.len() {
            let opcode = bytes[cursor];
            cursor += 1;
            let instruction = match opcode {
                opcode::I32_CONST => Instruction::I32Const(read_i32(bytes, &mut cursor)?),
                opcode::I32_ADD => Instruction::I32Add,
                opcode::I32_SUB => Instruction::I32Sub,
                opcode::I32_MUL => Instruction::I32Mul,
                opcode::I32_AND => Instruction::I32And,
                opcode::I32_OR => Instruction::I32Or,
                opcode::I32_XOR => Instruction::I32Xor,
                opcode::I32_SHL => Instruction::I32Shl,
                opcode::I32_SHR_U => Instruction::I32ShrU,
                opcode::I32_EQZ => Instruction::I32Eqz,
                opcode::LOCAL_GET => Instruction::LocalGet(read_u32(bytes, &mut cursor)?),
                opcode::LOCAL_SET => Instruction::LocalSet(read_u32(bytes, &mut cursor)?),
                opcode::LOCAL_TEE => Instruction::LocalTee(read_u32(bytes, &mut cursor)?),
                opcode::SELECT => Instruction::Select,
                opcode::I32_LOAD => Instruction::I32Load,
                opcode::I32_STORE => Instruction::I32Store,
                opcode::DROP => Instruction::Drop,
                other => {
                    return Err(FerrisResError::Shape(format!(
                        "in_weights_wasm: unknown opcode 0x{other:02x} at byte {}",
                        cursor - 1
                    )))
                }
            };
            instructions.push(instruction);
        }
        Ok(Self { instructions })
    }

    /// Encode the program in this module's byte encoding.
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        for instruction in &self.instructions {
            instruction.encode_into(&mut bytes);
        }
        bytes
    }

    /// Statically validate the operand stack and compute heights.
    ///
    /// Returns the stack height before every instruction plus the final
    /// height, and the maximum height the program needs.
    pub fn stack_analysis(&self) -> Result<StackAnalysis> {
        let mut heights = Vec::with_capacity(self.instructions.len() + 1);
        let mut height = 0usize;
        let mut max_depth = 0usize;
        heights.push(0);
        for (index, instruction) in self.instructions.iter().enumerate() {
            let (pops, pushes) = instruction.operands();
            height = height
                .checked_sub(pops)
                .ok_or_else(|| stack_underflow(index))?;
            height += pushes;
            max_depth = max_depth.max(height);
            heights.push(height);
        }
        Ok(StackAnalysis { heights, max_depth })
    }

    /// Emit this program as a real WebAssembly binary.
    ///
    /// The exported function `run` takes `num_locals` `i32` parameters (the
    /// local variables) and returns one `i32` per value left on the stack.
    pub fn wasm_module(&self, num_locals: usize) -> Result<Vec<u8>> {
        let analysis = self.stack_analysis()?;
        emit_wasm(&self.instructions, num_locals, analysis.final_depth())
    }
}

/// Static stack analysis of a [`Program`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackAnalysis {
    /// `heights[i]` is the stack height before instruction `i`.
    /// `heights[program.len()]` is the final height.
    heights: Vec<usize>,
    max_depth: usize,
}

impl StackAnalysis {
    /// Stack height before each instruction, plus the final height.
    pub fn heights(&self) -> &[usize] {
        &self.heights
    }

    /// Stack height before the instruction at `index`, if it exists.
    pub fn height_before(&self, index: usize) -> Option<usize> {
        self.heights.get(index).copied()
    }

    /// Stack height after the whole program.
    pub fn final_depth(&self) -> usize {
        self.heights.last().copied().unwrap_or(0)
    }

    /// Maximum stack height reached by the program.
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }
}

fn stack_underflow(index: usize) -> FerrisResError {
    FerrisResError::Shape(format!(
        "in_weights_wasm: operand stack underflow at instruction {index}"
    ))
}

fn read_i32(bytes: &[u8], cursor: &mut usize) -> Result<i32> {
    let start = *cursor;
    let end = start.checked_add(4).ok_or_else(|| {
        FerrisResError::Shape("in_weights_wasm: immediate offset overflow".to_string())
    })?;
    let chunk = bytes.get(start..end).ok_or_else(|| {
        FerrisResError::Shape(format!(
            "in_weights_wasm: truncated i32 immediate at byte {start}"
        ))
    })?;
    let array: [u8; 4] = chunk.try_into().map_err(|_| {
        FerrisResError::Shape(format!(
            "in_weights_wasm: truncated i32 immediate at byte {start}"
        ))
    })?;
    *cursor = end;
    Ok(i32::from_le_bytes(array))
}

fn read_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32> {
    let start = *cursor;
    let end = start.checked_add(4).ok_or_else(|| {
        FerrisResError::Shape("in_weights_wasm: immediate offset overflow".to_string())
    })?;
    let chunk = bytes.get(start..end).ok_or_else(|| {
        FerrisResError::Shape(format!(
            "in_weights_wasm: truncated u32 immediate at byte {start}"
        ))
    })?;
    let array: [u8; 4] = chunk.try_into().map_err(|_| {
        FerrisResError::Shape(format!(
            "in_weights_wasm: truncated u32 immediate at byte {start}"
        ))
    })?;
    *cursor = end;
    Ok(u32::from_le_bytes(array))
}

/// Slot layout of the flat machine state.
///
/// ```text
/// [ 1.0 | stack bits | local bits | scratch bits | memory bits ]
/// ```
///
/// Every group of 32 consecutive slots holds one i32 (or one memory cell),
/// least significant bit first. The memory region is only present when the
/// program touches memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    stack_depth: usize,
    num_locals: usize,
    memory_cells: usize,
}

impl Layout {
    /// Operand stack capacity in i32 values.
    pub fn stack_depth(&self) -> usize {
        self.stack_depth
    }

    /// Number of local variable slots.
    pub fn num_locals(&self) -> usize {
        self.num_locals
    }

    /// Number of i32 memory cells (0 or [`MEMORY_CELLS`]).
    pub fn memory_cells(&self) -> usize {
        self.memory_cells
    }

    /// Length of the flat state vector.
    pub fn state_len(&self) -> usize {
        1 + BITS * (self.stack_depth + self.num_locals) + SCRATCH_BITS + BITS * self.memory_cells
    }

    fn stack_bit(&self, slot: usize, bit: usize) -> usize {
        1 + BITS * slot + bit
    }

    fn local_bit(&self, slot: usize, bit: usize) -> usize {
        1 + BITS * self.stack_depth + BITS * slot + bit
    }

    fn scratch_bit(&self, group: usize, bit: usize) -> usize {
        1 + BITS * (self.stack_depth + self.num_locals) + BITS * group + bit
    }

    fn one_hot_bit(&self, index: usize) -> usize {
        self.scratch_bit(H + index / BITS, index % BITS)
    }

    fn memory_bit(&self, cell: usize, bit: usize) -> usize {
        1 + BITS * (self.stack_depth + self.num_locals) + SCRATCH_BITS + BITS * cell + bit
    }
}

fn read_i32_bits(state: &[f32], base: usize) -> i32 {
    let mut bits = 0u32;
    for bit in 0..BITS {
        if state[base + bit] != 0.0 {
            bits |= 1u32 << bit;
        }
    }
    bits as i32
}

fn write_i32_bits(state: &mut [f32], base: usize, value: i32) {
    for bit in 0..BITS {
        state[base + bit] = ((value as u32 >> bit) & 1) as f32;
    }
}

/// A decoded view of the flat machine state.
///
/// `stack` holds the `top` live operand values, `locals` holds all local
/// variables and `memory` the linear memory (empty when the program has no
/// memory). [`MachineState::decode`] and [`MachineState::encode`] convert
/// between this view and the flat bit-sliced vector the layers operate on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineState {
    /// Live operand stack, bottom first.
    pub stack: Vec<i32>,
    /// Local variables.
    pub locals: Vec<i32>,
    /// Linear memory cells.
    pub memory: Vec<i32>,
    /// Stack pointer: number of live operand values.
    pub top: usize,
}

impl MachineState {
    /// Decode a flat state vector produced by a [`CompiledProgram`].
    pub fn decode(state: &[f32], layout: &Layout, top: usize) -> Result<Self> {
        if state.len() != layout.state_len() {
            return Err(FerrisResError::Shape(format!(
                "in_weights_wasm: state has {} slots but {} were expected",
                state.len(),
                layout.state_len()
            )));
        }
        if top > layout.stack_depth {
            return Err(FerrisResError::Shape(format!(
                "in_weights_wasm: stack pointer {top} exceeds stack depth {}",
                layout.stack_depth
            )));
        }
        let mut stack = Vec::with_capacity(top);
        for slot in 0..top {
            stack.push(read_i32_bits(state, layout.stack_bit(slot, 0)));
        }
        let mut locals = Vec::with_capacity(layout.num_locals);
        for slot in 0..layout.num_locals {
            locals.push(read_i32_bits(state, layout.local_bit(slot, 0)));
        }
        let mut memory = Vec::with_capacity(layout.memory_cells);
        for cell in 0..layout.memory_cells {
            memory.push(read_i32_bits(state, layout.memory_bit(cell, 0)));
        }
        Ok(Self {
            stack,
            locals,
            memory,
            top,
        })
    }

    /// Encode this view back into a flat state vector.
    pub fn encode(&self, layout: &Layout) -> Result<Vec<f32>> {
        if self.top != self.stack.len() {
            return Err(FerrisResError::Shape(format!(
                "in_weights_wasm: stack pointer {} does not match stack length {}",
                self.top,
                self.stack.len()
            )));
        }
        if self.top > layout.stack_depth {
            return Err(FerrisResError::Shape(format!(
                "in_weights_wasm: stack pointer {} exceeds stack depth {}",
                self.top, layout.stack_depth
            )));
        }
        if self.locals.len() != layout.num_locals {
            return Err(FerrisResError::Shape(format!(
                "in_weights_wasm: {} locals provided but {} were expected",
                self.locals.len(),
                layout.num_locals
            )));
        }
        if self.memory.len() != layout.memory_cells {
            return Err(FerrisResError::Shape(format!(
                "in_weights_wasm: {} memory cells provided but {} were expected",
                self.memory.len(),
                layout.memory_cells
            )));
        }
        let mut state = vec![0.0f32; layout.state_len()];
        state[CONST_SLOT] = 1.0;
        for (slot, value) in self.stack.iter().enumerate() {
            write_i32_bits(&mut state, layout.stack_bit(slot, 0), *value);
        }
        for (slot, value) in self.locals.iter().enumerate() {
            write_i32_bits(&mut state, layout.local_bit(slot, 0), *value);
        }
        for (cell, value) in self.memory.iter().enumerate() {
            write_i32_bits(&mut state, layout.memory_bit(cell, 0), *value);
        }
        Ok(state)
    }

    /// The value on top of the operand stack.
    pub fn stack_top(&self) -> Option<i32> {
        self.stack.last().copied()
    }

    /// A local variable by index.
    pub fn local(&self, index: usize) -> Option<i32> {
        self.locals.get(index).copied()
    }

    /// A memory cell by index.
    pub fn memory_cell(&self, index: usize) -> Option<i32> {
        self.memory.get(index).copied()
    }
}

/// One compiled elementary operation: a sparse matrix plus a sparse bilinear
/// readout.
///
/// A layer computes
///
/// ```text
/// y_i = sum_j A[i, j] * x_j  +  sum_{j, k} Q[i, j, k] * x_j * x_k
/// ```
///
/// Rows listed in `writes` are cleared before their terms are accumulated;
/// every other row is carried through unchanged (the identity). This keeps a
/// layer sparse even though the state has thousands of slots.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledLayer {
    n: usize,
    writes: Vec<usize>,
    linear: Vec<(usize, usize, f32)>,
    bilinear: Vec<(usize, usize, usize, f32)>,
}

impl CompiledLayer {
    /// Apply the layer to a state vector.
    ///
    /// A layer whose state length does not match the input yields zeros;
    /// layers produced by [`compile`] always match.
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        if x.len() != self.n {
            return vec![0.0; x.len()];
        }
        let mut y = x.to_vec();
        for &row in &self.writes {
            y[row] = 0.0;
        }
        for &(row, column, weight) in &self.linear {
            y[row] += weight * x[column];
        }
        for &(row, a, b, weight) in &self.bilinear {
            y[row] += weight * x[a] * x[b];
        }
        y
    }

    /// Length of the state vector this layer operates on.
    pub fn state_len(&self) -> usize {
        self.n
    }

    /// Rows overwritten by this layer.
    pub fn written_rows(&self) -> &[usize] {
        &self.writes
    }

    /// Sparse linear terms `(row, column, weight)` of `A`.
    pub fn linear_terms(&self) -> &[(usize, usize, f32)] {
        &self.linear
    }

    /// Sparse bilinear terms `(row, a, b, weight)` of `Q`.
    pub fn bilinear_terms(&self) -> &[(usize, usize, usize, f32)] {
        &self.bilinear
    }
}

/// Builder for one [`CompiledLayer`].
struct LayerBuilder {
    n: usize,
    writes: Vec<usize>,
    linear: Vec<(usize, usize, f32)>,
    bilinear: Vec<(usize, usize, usize, f32)>,
}

impl LayerBuilder {
    fn new(n: usize) -> Self {
        Self {
            n,
            writes: Vec::new(),
            linear: Vec::new(),
            bilinear: Vec::new(),
        }
    }

    fn write(&mut self, row: usize) {
        self.writes.push(row);
    }

    fn lin(&mut self, row: usize, column: usize, weight: f32) {
        self.linear.push((row, column, weight));
    }

    fn bil(&mut self, row: usize, a: usize, b: usize, weight: f32) {
        self.bilinear.push((row, a, b, weight));
    }

    fn finish(self) -> CompiledLayer {
        CompiledLayer {
            n: self.n,
            writes: self.writes,
            linear: self.linear,
            bilinear: self.bilinear,
        }
    }
}

fn builder(layout: &Layout) -> LayerBuilder {
    LayerBuilder::new(layout.state_len())
}

/// A program compiled into a sequence of [`CompiledLayer`]s.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledProgram {
    layers: Vec<CompiledLayer>,
    layout: Layout,
    final_top: usize,
    /// Stack pointer after each layer (constant within one instruction).
    tops: Vec<usize>,
    /// Layer index where each instruction starts, plus one past the end.
    instruction_starts: Vec<usize>,
}

impl CompiledProgram {
    /// The compiled layers.
    pub fn layers(&self) -> &[CompiledLayer] {
        &self.layers
    }

    /// Slot layout of the machine state.
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Number of local variable slots.
    pub fn num_locals(&self) -> usize {
        self.layout.num_locals
    }

    /// Operand stack capacity.
    pub fn stack_depth(&self) -> usize {
        self.layout.stack_depth
    }

    /// Operand stack height after the whole program.
    pub fn final_top(&self) -> usize {
        self.final_top
    }

    /// Length of the flat state vector.
    pub fn state_len(&self) -> usize {
        self.layout.state_len()
    }

    /// Operand stack height after the first `layers` layers.
    pub fn stack_height_after(&self, layers: usize) -> usize {
        if layers == 0 {
            0
        } else {
            self.tops.get(layers - 1).copied().unwrap_or(self.final_top)
        }
    }

    /// Number of layers emitted for the first `instructions` instructions.
    pub fn layer_offset(&self, instructions: usize) -> usize {
        self.instruction_starts
            .get(instructions)
            .copied()
            .unwrap_or(self.layers.len())
    }

    /// Run the program on initial local values.
    ///
    /// `input` supplies the initial local variables (missing values are
    /// zero, extra values are ignored). Returns the final operand stack,
    /// bottom first - the values a WebAssembly function would return.
    pub fn run(&self, input: &[i32]) -> Vec<i32> {
        let state = self.run_state(input);
        (0..self.final_top)
            .map(|slot| read_i32_bits(&state, self.layout.stack_bit(slot, 0)))
            .collect()
    }

    /// Run the program and return the whole final state vector.
    pub fn run_state(&self, input: &[i32]) -> Vec<f32> {
        self.run_prefix(input, self.layers.len())
    }

    /// Run the first `layers` layers and return the whole state vector.
    pub fn run_prefix(&self, input: &[i32], layers: usize) -> Vec<f32> {
        let mut state = vec![0.0f32; self.layout.state_len()];
        state[CONST_SLOT] = 1.0;
        for slot in 0..self.layout.num_locals {
            write_i32_bits(
                &mut state,
                self.layout.local_bit(slot, 0),
                input.get(slot).copied().unwrap_or(0),
            );
        }
        for layer in self.layers.iter().take(layers) {
            state = layer.apply(&state);
        }
        state
    }

    /// Run the first `instructions` instructions and return the state.
    pub fn run_prefix_instructions(&self, input: &[i32], instructions: usize) -> Vec<f32> {
        self.run_prefix(input, self.layer_offset(instructions))
    }
}

/// Compile a program into f32 layers.
///
/// `stack_depth` is the operand stack capacity and `num_locals` the number
/// of local variable slots. Fails if the program underflows the stack, needs
/// more than `stack_depth` slots, or references a local outside
/// `0..num_locals`.
pub fn compile(
    program: &Program,
    num_locals: usize,
    stack_depth: usize,
) -> Result<CompiledProgram> {
    let analysis = program.stack_analysis()?;
    if analysis.max_depth() > stack_depth {
        return Err(FerrisResError::Shape(format!(
            "in_weights_wasm: program needs stack depth {} but only {} was provided",
            analysis.max_depth(),
            stack_depth
        )));
    }
    for (index, instruction) in program.instructions().iter().enumerate() {
        if let Instruction::LocalGet(k) | Instruction::LocalSet(k) | Instruction::LocalTee(k) =
            instruction
        {
            if *k as usize >= num_locals {
                return Err(FerrisResError::Shape(format!(
                    "in_weights_wasm: instruction {index} references local {k} but only {num_locals} locals exist"
                )));
            }
        }
    }

    let layout = Layout {
        stack_depth,
        num_locals,
        memory_cells: if program.uses_memory() {
            MEMORY_CELLS
        } else {
            0
        },
    };
    let mut layers = Vec::new();
    let mut tops = Vec::new();
    let mut instruction_starts = Vec::with_capacity(program.len() + 1);
    for (index, instruction) in program.instructions().iter().enumerate() {
        instruction_starts.push(layers.len());
        let before = layers.len();
        emit_instruction(&mut layers, &layout, instruction, analysis.heights()[index]);
        for _ in before..layers.len() {
            tops.push(analysis.heights()[index + 1]);
        }
    }
    instruction_starts.push(layers.len());

    Ok(CompiledProgram {
        layers,
        layout,
        final_top: analysis.final_depth(),
        tops,
        instruction_starts,
    })
}

fn emit_instruction(
    layers: &mut Vec<CompiledLayer>,
    layout: &Layout,
    instruction: &Instruction,
    top: usize,
) {
    match instruction {
        Instruction::I32Const(value) => emit_const(layers, layout, top, *value),
        Instruction::LocalGet(index) => emit_local_get(layers, layout, top, *index as usize),
        Instruction::LocalSet(index) => emit_local_set(layers, layout, top, *index as usize),
        Instruction::LocalTee(index) => emit_local_tee(layers, layout, top, *index as usize),
        Instruction::Drop => emit_drop(layers, layout, top),
        Instruction::I32Add => emit_add(
            layers,
            layout,
            layout.stack_bit(top - 2, 0),
            layout.stack_bit(top - 1, 0),
            false,
        ),
        Instruction::I32Sub => emit_add(
            layers,
            layout,
            layout.stack_bit(top - 2, 0),
            layout.stack_bit(top - 1, 0),
            true,
        ),
        Instruction::I32Mul => emit_mul(layers, layout, top),
        Instruction::I32And => emit_bitwise(layers, layout, top, Bitwise::And),
        Instruction::I32Or => emit_bitwise(layers, layout, top, Bitwise::Or),
        Instruction::I32Xor => emit_bitwise(layers, layout, top, Bitwise::Xor),
        Instruction::I32Shl => emit_shift(layers, layout, top, true),
        Instruction::I32ShrU => emit_shift(layers, layout, top, false),
        Instruction::I32Eqz => emit_eqz(layers, layout, top),
        Instruction::Select => emit_select(layers, layout, top),
        Instruction::I32Load => emit_load(layers, layout, top),
        Instruction::I32Store => emit_store(layers, layout, top),
    }
}

fn emit_const(layers: &mut Vec<CompiledLayer>, layout: &Layout, top: usize, value: i32) {
    let mut layer = builder(layout);
    for bit in 0..BITS {
        let row = layout.stack_bit(top, bit);
        layer.write(row);
        if (value as u32 >> bit) & 1 == 1 {
            layer.lin(row, CONST_SLOT, 1.0);
        }
    }
    layers.push(layer.finish());
}

fn emit_local_get(layers: &mut Vec<CompiledLayer>, layout: &Layout, top: usize, index: usize) {
    let mut layer = builder(layout);
    for bit in 0..BITS {
        let row = layout.stack_bit(top, bit);
        layer.write(row);
        layer.lin(row, layout.local_bit(index, bit), 1.0);
    }
    layers.push(layer.finish());
}

fn emit_local_set(layers: &mut Vec<CompiledLayer>, layout: &Layout, top: usize, index: usize) {
    let mut layer = builder(layout);
    for bit in 0..BITS {
        let row = layout.local_bit(index, bit);
        layer.write(row);
        layer.lin(row, layout.stack_bit(top - 1, bit), 1.0);
    }
    layers.push(layer.finish());
}

fn emit_local_tee(layers: &mut Vec<CompiledLayer>, layout: &Layout, top: usize, index: usize) {
    let mut layer = builder(layout);
    for bit in 0..BITS {
        let row = layout.local_bit(index, bit);
        layer.write(row);
        layer.lin(row, layout.stack_bit(top - 1, bit), 1.0);
    }
    layers.push(layer.finish());
}

fn emit_drop(layers: &mut Vec<CompiledLayer>, layout: &Layout, top: usize) {
    let mut layer = builder(layout);
    for bit in 0..BITS {
        layer.write(layout.stack_bit(top - 1, bit));
    }
    layers.push(layer.finish());
}

#[derive(Clone, Copy)]
enum Bitwise {
    And,
    Or,
    Xor,
}

fn emit_bitwise(layers: &mut Vec<CompiledLayer>, layout: &Layout, top: usize, kind: Bitwise) {
    let mut layer = builder(layout);
    for bit in 0..BITS {
        let row = layout.stack_bit(top - 2, bit);
        let a = layout.stack_bit(top - 2, bit);
        let b = layout.stack_bit(top - 1, bit);
        layer.write(row);
        match kind {
            Bitwise::And => layer.bil(row, a, b, 1.0),
            Bitwise::Or => {
                layer.lin(row, a, 1.0);
                layer.lin(row, b, 1.0);
                layer.bil(row, a, b, -1.0);
            }
            Bitwise::Xor => {
                layer.lin(row, a, 1.0);
                layer.lin(row, b, 1.0);
                layer.bil(row, a, b, -2.0);
            }
        }
    }
    layers.push(layer.finish());
}

/// OR-reduce [`BITS`] bits starting at `source` into scratch `P(0)`.
fn emit_or_reduce(layers: &mut Vec<CompiledLayer>, layout: &Layout, source: usize) {
    let mut width = BITS / 2;
    let mut from_scratch = false;
    while width >= 1 {
        let mut layer = builder(layout);
        for index in 0..width {
            let row = layout.scratch_bit(P, index);
            layer.write(row);
            let (a, b) = if from_scratch {
                (
                    layout.scratch_bit(P, 2 * index),
                    layout.scratch_bit(P, 2 * index + 1),
                )
            } else {
                (source + 2 * index, source + 2 * index + 1)
            };
            layer.lin(row, a, 1.0);
            layer.lin(row, b, 1.0);
            layer.bil(row, a, b, -1.0);
        }
        layers.push(layer.finish());
        from_scratch = true;
        width /= 2;
    }
}

fn emit_eqz(layers: &mut Vec<CompiledLayer>, layout: &Layout, top: usize) {
    emit_or_reduce(layers, layout, layout.stack_bit(top - 1, 0));
    let mut layer = builder(layout);
    let dst = layout.stack_bit(top - 1, 0);
    layer.write(dst);
    layer.lin(dst, CONST_SLOT, 1.0);
    layer.lin(dst, layout.scratch_bit(P, 0), -1.0);
    for bit in 1..BITS {
        layer.write(layout.stack_bit(top - 1, bit));
    }
    layers.push(layer.finish());
}

fn emit_select(layers: &mut Vec<CompiledLayer>, layout: &Layout, top: usize) {
    emit_or_reduce(layers, layout, layout.stack_bit(top - 1, 0));
    let condition = layout.scratch_bit(P, 0);
    let a = top - 3;
    let b = top - 2;
    let mut layer = builder(layout);
    for bit in 0..BITS {
        let row = layout.stack_bit(a, bit);
        layer.write(row);
        layer.lin(row, layout.stack_bit(b, bit), 1.0);
        layer.bil(row, condition, layout.stack_bit(a, bit), 1.0);
        layer.bil(row, condition, layout.stack_bit(b, bit), -1.0);
    }
    layers.push(layer.finish());
}

fn emit_shift(layers: &mut Vec<CompiledLayer>, layout: &Layout, top: usize, left: bool) {
    let value = top - 2;
    let shift = top - 1;

    // One-hot selector over the low five bits of the shift count.
    let mut layer = builder(layout);
    for index in 0..BITS {
        let row = layout.one_hot_bit(index);
        layer.write(row);
        layer.lin(row, CONST_SLOT, 1.0);
    }
    layers.push(layer.finish());

    for bit in 0..5 {
        let factor = layout.stack_bit(shift, bit);
        let mut layer = builder(layout);
        for index in 0..BITS {
            let row = layout.one_hot_bit(index);
            layer.write(row);
            if (index >> bit) & 1 == 1 {
                layer.bil(row, row, factor, 1.0);
            } else {
                layer.lin(row, row, 1.0);
                layer.bil(row, row, factor, -1.0);
            }
        }
        layers.push(layer.finish());
    }

    // Move the bits: result bit i = sum_t [shift == t] * value bit (i -/+ t).
    let mut layer = builder(layout);
    for bit in 0..BITS {
        let row = layout.stack_bit(value, bit);
        layer.write(row);
        for shift_amount in 0..BITS {
            let source = if left {
                bit.checked_sub(shift_amount)
            } else {
                let source = bit + shift_amount;
                if source < BITS {
                    Some(source)
                } else {
                    None
                }
            };
            if let Some(source) = source {
                layer.bil(
                    row,
                    layout.one_hot_bit(shift_amount),
                    layout.stack_bit(value, source),
                    1.0,
                );
            }
        }
    }
    layers.push(layer.finish());
}

/// Ripple-carry addition (or subtraction) of `rhs` into `dst`.
///
/// `dst` and `rhs` are flat indices of bit 0; both values are modified in
/// place conceptually, the result is written to `dst`'s bit planes.
fn emit_add(
    layers: &mut Vec<CompiledLayer>,
    layout: &Layout,
    dst: usize,
    rhs: usize,
    subtract: bool,
) {
    // Propagate bits p_i = a_i xor b_i (for subtraction b is complemented).
    let mut layer = builder(layout);
    for bit in 0..BITS {
        let row = layout.scratch_bit(P, bit);
        let a = dst + bit;
        let b = rhs + bit;
        layer.write(row);
        if subtract {
            layer.lin(row, CONST_SLOT, 1.0);
            layer.lin(row, a, -1.0);
            layer.lin(row, b, -1.0);
            layer.bil(row, a, b, 2.0);
        } else {
            layer.lin(row, a, 1.0);
            layer.lin(row, b, 1.0);
            layer.bil(row, a, b, -2.0);
        }
    }
    let carry_in = layout.scratch_bit(C, 0);
    layer.write(carry_in);
    if subtract {
        layer.lin(carry_in, CONST_SLOT, 1.0);
    }
    layers.push(layer.finish());

    // Carry chain and sum bits, one layer per bit.
    for bit in 0..BITS {
        let mut layer = builder(layout);
        let p = layout.scratch_bit(P, bit);
        let c = layout.scratch_bit(C, bit);
        let a = dst + bit;
        let b = rhs + bit;
        if bit + 1 < BITS {
            let next = layout.scratch_bit(C, bit + 1);
            layer.write(next);
            if subtract {
                layer.lin(next, a, 1.0);
                layer.bil(next, a, b, -1.0);
            } else {
                layer.bil(next, a, b, 1.0);
            }
            layer.bil(next, p, c, 1.0);
        }
        layer.write(a);
        layer.lin(a, p, 1.0);
        layer.lin(a, c, 1.0);
        layer.bil(a, p, c, -2.0);
        layers.push(layer.finish());
    }
}

fn emit_mul(layers: &mut Vec<CompiledLayer>, layout: &Layout, top: usize) {
    let a = top - 2;
    let b = top - 1;

    // Save the multiplicand and zero the accumulator.
    let mut layer = builder(layout);
    for bit in 0..BITS {
        let copy = layout.scratch_bit(ACOPY, bit);
        layer.write(copy);
        layer.lin(copy, layout.stack_bit(a, bit), 1.0);
        layer.write(layout.scratch_bit(ACC, bit));
    }
    layers.push(layer.finish());

    // 32 rounds of shift-and-add: acc += (multiplicand << j) * b_j.
    for multiplier_bit in 0..BITS {
        let mut layer = builder(layout);
        let factor = layout.stack_bit(b, multiplier_bit);
        for bit in 0..BITS {
            let row = layout.scratch_bit(PP, bit);
            layer.write(row);
            if bit >= multiplier_bit {
                layer.bil(
                    row,
                    layout.scratch_bit(ACOPY, bit - multiplier_bit),
                    factor,
                    1.0,
                );
            }
        }
        layers.push(layer.finish());
        emit_add(
            layers,
            layout,
            layout.scratch_bit(ACC, 0),
            layout.scratch_bit(PP, 0),
            false,
        );
    }

    // Read the accumulator back into the destination slot.
    let mut layer = builder(layout);
    for bit in 0..BITS {
        let row = layout.stack_bit(a, bit);
        layer.write(row);
        layer.lin(row, layout.scratch_bit(ACC, bit), 1.0);
        layer.write(layout.scratch_bit(ACC, bit));
        layer.write(layout.scratch_bit(ACOPY, bit));
        layer.write(layout.scratch_bit(PP, bit));
    }
    layers.push(layer.finish());
}

/// Build the one-hot cell selector of the address at `address` slot.
///
/// The machine's linear memory is byte-addressed i32 cells, so the cell
/// index is `address >> 2` and only address bits 2..8 matter. The selector
/// `s_k = [address >> 2 == k]` is the product of six bit matches, built
/// level by level in the scratch one-hot region.
fn emit_address_one_hot(layers: &mut Vec<CompiledLayer>, layout: &Layout, address: usize) {
    let mut layer = builder(layout);
    for cell in 0..MEMORY_CELLS {
        let row = layout.one_hot_bit(cell);
        layer.write(row);
        layer.lin(row, CONST_SLOT, 1.0);
    }
    layers.push(layer.finish());

    for bit in 0..6 {
        let factor = layout.stack_bit(address, bit + 2);
        let mut layer = builder(layout);
        for cell in 0..MEMORY_CELLS {
            let row = layout.one_hot_bit(cell);
            layer.write(row);
            if (cell >> bit) & 1 == 1 {
                layer.bil(row, row, factor, 1.0);
            } else {
                layer.lin(row, row, 1.0);
                layer.bil(row, row, factor, -1.0);
            }
        }
        layers.push(layer.finish());
    }
}

fn emit_store(layers: &mut Vec<CompiledLayer>, layout: &Layout, top: usize) {
    let address = top - 2;
    let value = top - 1;
    emit_address_one_hot(layers, layout, address);

    // cell_k' = cell_k + s_k * (value - cell_k): exactly one k has s_k = 1.
    let mut layer = builder(layout);
    for cell in 0..MEMORY_CELLS {
        let selector = layout.one_hot_bit(cell);
        for bit in 0..BITS {
            let row = layout.memory_bit(cell, bit);
            layer.write(row);
            layer.lin(row, row, 1.0);
            layer.bil(row, selector, layout.stack_bit(value, bit), 1.0);
            layer.bil(row, selector, row, -1.0);
        }
    }
    layers.push(layer.finish());
}

fn emit_load(layers: &mut Vec<CompiledLayer>, layout: &Layout, top: usize) {
    let address = top - 1;
    emit_address_one_hot(layers, layout, address);

    // The address slot is reused for the loaded value.
    let mut layer = builder(layout);
    for bit in 0..BITS {
        let row = layout.stack_bit(address, bit);
        layer.write(row);
        for cell in 0..MEMORY_CELLS {
            layer.bil(
                row,
                layout.one_hot_bit(cell),
                layout.memory_bit(cell, bit),
                1.0,
            );
        }
    }
    layers.push(layer.finish());
}

/// Execute a WebAssembly module with wasmi and return its `i32` results.
///
/// `params` must match the module's exported `run` function parameters.
pub fn run_wasmi(module_bytes: &[u8], params: &[i32]) -> Result<Vec<i32>> {
    let engine = wasmi::Engine::default();
    let module = wasmi::Module::new(&engine, module_bytes).map_err(wasmi_error)?;
    let mut store = wasmi::Store::new(&engine, ());
    let linker = wasmi::Linker::<()>::new(&engine);
    let instance = linker
        .instantiate(&mut store, &module)
        .map_err(wasmi_error)?
        .start(&mut store)
        .map_err(wasmi_error)?;
    let function = instance.get_func(&store, "run").ok_or_else(|| {
        FerrisResError::Shape("in_weights_wasm: wasm module does not export `run`".to_string())
    })?;
    let ty = function.ty(&store);
    let inputs: Vec<wasmi::Val> = params.iter().map(|value| wasmi::Val::I32(*value)).collect();
    let mut outputs: Vec<wasmi::Val> = ty
        .results()
        .iter()
        .map(|value_type| wasmi::Val::default(*value_type))
        .collect();
    function
        .call(&mut store, &inputs, &mut outputs)
        .map_err(wasmi_error)?;
    outputs
        .iter()
        .map(|value| {
            value.i32().ok_or_else(|| {
                FerrisResError::Shape(
                    "in_weights_wasm: wasm function returned a non-i32 value".to_string(),
                )
            })
        })
        .collect()
}

fn wasmi_error(error: wasmi::Error) -> FerrisResError {
    FerrisResError::Unsupported(format!("wasmi: {error}"))
}

/// Emit a real WebAssembly binary for `instructions`.
///
/// The exported function `run` takes `num_params` `i32` parameters and
/// returns `num_results` `i32` results. When the instructions touch memory a
/// one-page linear memory is defined. The caller is responsible for the
/// stack balance; wasmi validates the module.
fn emit_wasm(
    instructions: &[Instruction],
    num_params: usize,
    num_results: usize,
) -> Result<Vec<u8>> {
    let mut module = Vec::new();
    module.extend_from_slice(&[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);

    // Type section: one function type.
    let mut types = Vec::new();
    push_u32_leb128(&mut types, 1);
    types.push(0x60);
    push_u32_leb128(&mut types, num_params as u32);
    types.extend(std::iter::repeat(0x7f).take(num_params));
    push_u32_leb128(&mut types, num_results as u32);
    types.extend(std::iter::repeat(0x7f).take(num_results));
    push_section(&mut module, 1, &types);

    // Function section: one function using type 0.
    let mut functions = Vec::new();
    push_u32_leb128(&mut functions, 1);
    push_u32_leb128(&mut functions, 0);
    push_section(&mut module, 3, &functions);

    // Memory section: one memory with a minimum of one page, if needed.
    if instructions.iter().any(Instruction::uses_memory) {
        let mut memory = Vec::new();
        push_u32_leb128(&mut memory, 1);
        memory.push(0x00);
        push_u32_leb128(&mut memory, 1);
        push_section(&mut module, 5, &memory);
    }

    // Export section: `run` = function 0.
    let mut exports = Vec::new();
    push_u32_leb128(&mut exports, 1);
    push_u32_leb128(&mut exports, 3);
    exports.extend_from_slice(b"run");
    exports.push(0x00);
    push_u32_leb128(&mut exports, 0);
    push_section(&mut module, 7, &exports);

    // Code section: one body with no extra locals.
    let mut body = Vec::new();
    push_u32_leb128(&mut body, 0);
    for instruction in instructions {
        instruction.emit_wasm(&mut body);
    }
    body.push(0x0b);
    let mut code = Vec::new();
    push_u32_leb128(&mut code, 1);
    push_u32_leb128(&mut code, body.len() as u32);
    code.extend_from_slice(&body);
    push_section(&mut module, 10, &code);

    Ok(module)
}

fn push_section(out: &mut Vec<u8>, id: u8, content: &[u8]) {
    out.push(id);
    push_u32_leb128(out, content.len() as u32);
    out.extend_from_slice(content);
}

fn push_u32_leb128(out: &mut Vec<u8>, mut value: u32) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn push_i32_leb128(out: &mut Vec<u8>, mut value: i32) {
    loop {
        let byte = (value as u8) & 0x7f;
        value >>= 7;
        let sign_bit = byte & 0x40 != 0;
        if (value == 0 && !sign_bit) || (value == -1 && sign_bit) {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STACK_DEPTH: usize = 8;

    fn compile_ok(instructions: &[Instruction], num_locals: usize) -> CompiledProgram {
        compile(
            &Program::new(instructions.to_vec()),
            num_locals,
            STACK_DEPTH,
        )
        .expect("test program should compile")
    }

    /// Run `instructions` through both the compiled layers and wasmi,
    /// comparing the decoded machine state (stack, locals, memory) at the end.
    fn compare_final_with_wasmi(
        instructions: &[Instruction],
        initial_locals: &[i32],
        num_locals: usize,
    ) {
        let program = Program::new(instructions.to_vec());
        let compiled =
            compile(&program, num_locals, STACK_DEPTH).expect("test program should compile");
        let layout = compiled.layout();

        let mut oracle_instructions = instructions.to_vec();
        for k in 0..num_locals {
            oracle_instructions.push(Instruction::LocalGet(k as u32));
        }
        for cell in 0..layout.memory_cells() {
            oracle_instructions.push(Instruction::I32Const((cell as i32) * 4));
            oracle_instructions.push(Instruction::I32Load);
        }
        let oracle_program = Program::new(oracle_instructions);
        let module = oracle_program
            .wasm_module(num_locals)
            .expect("oracle module should emit");
        let oracle = run_wasmi(&module, initial_locals).expect("wasmi should execute the oracle");

        let state = compiled.run_state(initial_locals);
        let machine = MachineState::decode(&state, &layout, compiled.final_top())
            .expect("compiled state should decode");
        let height = compiled.final_top();
        assert_eq!(
            machine.stack,
            oracle[..height],
            "stack mismatch for {instructions:?}"
        );
        assert_eq!(
            machine.locals,
            oracle[height..height + num_locals],
            "locals mismatch for {instructions:?}"
        );
        assert_eq!(
            machine.memory,
            oracle[height + num_locals..],
            "memory mismatch for {instructions:?}"
        );
    }

    /// Compare every prefix of the program against wasmi.
    fn compare_every_prefix_with_wasmi(
        instructions: &[Instruction],
        initial_locals: &[i32],
        num_locals: usize,
    ) {
        for prefix in 0..=instructions.len() {
            compare_final_with_wasmi(&instructions[..prefix], initial_locals, num_locals);
        }
    }

    /// Small deterministic linear congruential generator for the random
    /// program test (no external dependency, reproducible across runs).
    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }

        fn range(&mut self, low: i32, high: i32) -> i32 {
            debug_assert!(low <= high);
            let span = (high - low + 1) as u32;
            low + (self.next_u32() % span) as i32
        }
    }

    fn random_program(rng: &mut Lcg, num_locals: usize, max_stack: usize) -> Program {
        let length = 6 + (rng.next_u32() % 11) as usize;
        let mut instructions = Vec::with_capacity(length);
        let mut height = 0usize;
        while instructions.len() < length {
            let mut choices: Vec<u8> = Vec::new();
            if height < max_stack {
                choices.push(0); // i32.const
            }
            if height >= 2 {
                choices.push(1); // i32.add
                choices.push(2); // i32.sub
                choices.push(3); // i32.mul
                choices.push(4); // i32.and
                choices.push(5); // i32.or
                choices.push(6); // i32.xor
                choices.push(7); // i32.shl
                choices.push(8); // i32.shr_u
            }
            if height >= 1 {
                choices.push(9); // i32.eqz
            }
            if height < max_stack && num_locals > 0 {
                choices.push(10); // local.get
            }
            if height >= 1 && num_locals > 0 {
                choices.push(11); // local.set
                choices.push(12); // local.tee
            }
            if height >= 3 {
                choices.push(13); // select
            }
            if height >= 1 {
                choices.push(14); // drop
            }
            if height >= 1 && height < max_stack {
                choices.push(15); // i32.const addr; i32.load
            }
            if height + 2 <= max_stack {
                choices.push(16); // i32.const addr; value; i32.store
            }
            debug_assert!(!choices.is_empty());
            let choice = choices[(rng.next_u32() as usize) % choices.len()];
            match choice {
                0 => {
                    instructions.push(Instruction::I32Const(rng.range(-4, 4)));
                    height += 1;
                }
                1 => {
                    instructions.push(Instruction::I32Add);
                    height -= 1;
                }
                2 => {
                    instructions.push(Instruction::I32Sub);
                    height -= 1;
                }
                3 => {
                    instructions.push(Instruction::I32Mul);
                    height -= 1;
                }
                4 => {
                    instructions.push(Instruction::I32And);
                    height -= 1;
                }
                5 => {
                    instructions.push(Instruction::I32Or);
                    height -= 1;
                }
                6 => {
                    instructions.push(Instruction::I32Xor);
                    height -= 1;
                }
                7 => {
                    instructions.push(Instruction::I32Shl);
                    height -= 1;
                }
                8 => {
                    instructions.push(Instruction::I32ShrU);
                    height -= 1;
                }
                9 => instructions.push(Instruction::I32Eqz),
                10 => {
                    instructions.push(Instruction::LocalGet(rng.next_u32() % num_locals as u32));
                    height += 1;
                }
                11 => {
                    instructions.push(Instruction::LocalSet(rng.next_u32() % num_locals as u32));
                    height -= 1;
                }
                12 => {
                    instructions.push(Instruction::LocalTee(rng.next_u32() % num_locals as u32));
                }
                13 => {
                    instructions.push(Instruction::Select);
                    height -= 2;
                }
                14 => {
                    instructions.push(Instruction::Drop);
                    height -= 1;
                }
                15 => {
                    let address = 4 * (rng.next_u32() % MEMORY_CELLS as u32) as i32;
                    instructions.push(Instruction::I32Const(address));
                    instructions.push(Instruction::I32Load);
                    height += 1;
                }
                16 => {
                    // `i32.store` pops the value first and the address second,
                    // so the address has to be pushed *below* the value. Emit
                    // the address and then a fresh value; reusing a value that
                    // is already on the stack would put the address on top and
                    // silently swap the two operands in wasm.
                    let address = 4 * (rng.next_u32() % MEMORY_CELLS as u32) as i32;
                    instructions.push(Instruction::I32Const(address));
                    if num_locals > 0 {
                        instructions
                            .push(Instruction::LocalGet(rng.next_u32() % num_locals as u32));
                    } else {
                        instructions.push(Instruction::I32Const(rng.range(-4, 4)));
                    }
                    instructions.push(Instruction::I32Store);
                }
                _ => unreachable!("choice is drawn from the list above"),
            }
        }
        Program::new(instructions)
    }

    #[test]
    fn parse_round_trips_the_encoding() {
        let instructions = vec![
            Instruction::I32Const(0),
            Instruction::I32Const(-1),
            Instruction::I32Const(i32::MIN),
            Instruction::I32Const(i32::MAX),
            Instruction::I32Add,
            Instruction::I32Sub,
            Instruction::I32Mul,
            Instruction::I32And,
            Instruction::I32Or,
            Instruction::I32Xor,
            Instruction::I32Shl,
            Instruction::I32ShrU,
            Instruction::I32Eqz,
            Instruction::LocalGet(0),
            Instruction::LocalGet(u32::MAX),
            Instruction::LocalSet(3),
            Instruction::LocalTee(7),
            Instruction::Select,
            Instruction::I32Load,
            Instruction::I32Store,
            Instruction::Drop,
        ];
        let bytes = Program::new(instructions.clone()).encode();
        let parsed = Program::parse(&bytes).expect("encoded program should parse");
        assert_eq!(parsed.instructions(), instructions.as_slice());
        assert_eq!(parsed.encode(), bytes);
    }

    #[test]
    fn parse_rejects_unknown_opcodes_and_truncated_immediates() {
        assert!(Program::parse(&[]).is_ok());
        assert!(Program::parse(&[0xff]).is_err());
        assert!(Program::parse(&[opcode::I32_CONST, 1, 2]).is_err());
        assert!(Program::parse(&[opcode::LOCAL_GET]).is_err());
        assert!(Program::parse(&[opcode::LOCAL_SET, 0, 0, 0]).is_err());
        assert!(Program::parse(&[opcode::LOCAL_TEE, 0, 0]).is_err());
        let mut bytes = vec![opcode::I32_CONST];
        bytes.extend_from_slice(&7i32.to_le_bytes());
        bytes.push(opcode::I32_ADD);
        let program = Program::parse(&bytes).expect("well-formed stream should parse");
        assert_eq!(
            program.instructions(),
            &[Instruction::I32Const(7), Instruction::I32Add]
        );
    }

    #[test]
    fn every_instruction_matches_wasmi_step_by_step() {
        let cases: Vec<Vec<Instruction>> = vec![
            // Original subset.
            vec![Instruction::I32Const(42)],
            vec![
                Instruction::I32Const(7),
                Instruction::I32Const(-3),
                Instruction::I32Add,
            ],
            vec![
                Instruction::I32Const(7),
                Instruction::I32Const(-3),
                Instruction::I32Sub,
            ],
            vec![
                Instruction::I32Const(-7),
                Instruction::I32Const(6),
                Instruction::I32Mul,
            ],
            vec![
                Instruction::I32Const(6),
                Instruction::LocalSet(1),
                Instruction::LocalGet(1),
            ],
            vec![Instruction::I32Const(9), Instruction::LocalSet(2)],
            vec![
                Instruction::I32Const(5),
                Instruction::I32Const(6),
                Instruction::Drop,
            ],
            // ALU extension.
            vec![
                Instruction::I32Const(0b1010_0110),
                Instruction::I32Const(0b1100_1100),
                Instruction::I32And,
            ],
            vec![
                Instruction::I32Const(0b1010_0110),
                Instruction::I32Const(0b1100_1100),
                Instruction::I32Or,
            ],
            vec![
                Instruction::I32Const(0b1010_0110),
                Instruction::I32Const(0b1100_1100),
                Instruction::I32Xor,
            ],
            vec![
                Instruction::I32Const(-1),
                Instruction::I32Const(0b1010),
                Instruction::I32Xor,
            ],
            vec![
                Instruction::I32Const(0b1011),
                Instruction::I32Const(3),
                Instruction::I32Shl,
            ],
            vec![
                Instruction::I32Const(-1),
                Instruction::I32Const(1),
                Instruction::I32ShrU,
            ],
            vec![
                Instruction::I32Const(-16),
                Instruction::I32Const(2),
                Instruction::I32ShrU,
            ],
            vec![Instruction::I32Const(0), Instruction::I32Eqz],
            vec![Instruction::I32Const(5), Instruction::I32Eqz],
            // Locals and select.
            vec![
                Instruction::I32Const(5),
                Instruction::LocalTee(1),
                Instruction::LocalGet(1),
                Instruction::I32Add,
            ],
            vec![
                Instruction::I32Const(3),
                Instruction::I32Const(9),
                Instruction::I32Const(0),
                Instruction::Select,
            ],
            vec![
                Instruction::I32Const(3),
                Instruction::I32Const(9),
                Instruction::I32Const(1),
                Instruction::Select,
            ],
            vec![
                Instruction::I32Const(3),
                Instruction::I32Const(9),
                Instruction::I32Const(7),
                Instruction::Select,
            ],
            // Memory.
            vec![
                Instruction::I32Const(0),
                Instruction::I32Const(42),
                Instruction::I32Store,
            ],
            vec![
                Instruction::I32Const(0),
                Instruction::I32Const(42),
                Instruction::I32Store,
                Instruction::I32Const(0),
                Instruction::I32Load,
            ],
            vec![
                Instruction::I32Const(4),
                Instruction::I32Const(-7),
                Instruction::I32Store,
                Instruction::I32Const(4),
                Instruction::I32Load,
                Instruction::I32Const(4),
                Instruction::I32Load,
                Instruction::I32Add,
            ],
        ];
        let initial_locals = [3, -4, 5];
        for case in cases {
            compare_every_prefix_with_wasmi(&case, &initial_locals, 3);
        }
    }

    #[test]
    fn fifty_random_programs_match_wasmi() {
        let mut rng = Lcg::new(0x5eed_1234_abcd_0001);
        let num_locals = 3;
        let initial_locals = [2, -3, 4];
        for _ in 0..50 {
            let program = random_program(&mut rng, num_locals, STACK_DEPTH);
            compare_final_with_wasmi(program.instructions(), &initial_locals, num_locals);
        }
    }

    /// Pins a deliberate divergence from WebAssembly, documented in
    /// `docs/research/in-weights-wasm.md`: the machine's linear memory is 64
    /// i32 cells indexed by `address >> 2`, so an unaligned address addresses
    /// the containing cell instead of spanning two. WebAssembly allows
    /// unaligned access, so the two disagree; the subset therefore admits
    /// aligned addresses only. This test makes the limit executable so it
    /// cannot be forgotten, and so removing it is a decision rather than an
    /// accident.
    #[test]
    fn unaligned_access_aliases_to_the_containing_cell() {
        let program = Program::new(vec![
            Instruction::I32Const(2), // address: deliberately not a multiple of 4
            Instruction::I32Const(7),
            Instruction::I32Store,
        ]);
        let compiled = compile(&program, 0, STACK_DEPTH).expect("program should compile");
        let layout = compiled.layout();
        let state = compiled.run_state(&[]);
        let machine = MachineState::decode(&state, &layout, compiled.final_top())
            .expect("compiled state should decode");
        assert_eq!(
            machine.memory[0], 7,
            "an unaligned store lands in the containing cell"
        );

        // The same program in wasm writes bytes 2..6, so cell 0 is 7 << 16.
        let mut oracle_instructions = program.instructions().to_vec();
        oracle_instructions.push(Instruction::I32Const(0));
        oracle_instructions.push(Instruction::I32Load);
        let oracle_program = Program::new(oracle_instructions);
        let module = oracle_program
            .wasm_module(0)
            .expect("oracle module should emit");
        let oracle = run_wasmi(&module, &[]).expect("wasmi should execute the oracle");
        assert_eq!(
            oracle[0],
            7 << 16,
            "wasm spreads an unaligned store across two cells"
        );
    }

    #[test]
    fn stack_and_memory_program_matches_wasmi() {
        let instructions = vec![
            // mem[0] = 11, mem[1] = 22, mem[2] = 33.
            Instruction::I32Const(0),
            Instruction::I32Const(11),
            Instruction::I32Store,
            Instruction::I32Const(4),
            Instruction::I32Const(22),
            Instruction::I32Store,
            Instruction::I32Const(8),
            Instruction::I32Const(33),
            Instruction::I32Store,
            // (mem[2] - mem[0]) * mem[1] = (33 - 11) * 22 = 484.
            Instruction::I32Const(8),
            Instruction::I32Load,
            Instruction::I32Const(0),
            Instruction::I32Load,
            Instruction::I32Sub,
            Instruction::I32Const(4),
            Instruction::I32Load,
            Instruction::I32Mul,
            // mem[1] = 484, reordering through a local.
            Instruction::LocalSet(0),
            Instruction::I32Const(4),
            Instruction::LocalGet(0),
            Instruction::I32Store,
            // Computed (aligned) address: 8 + 4 = 12 -> mem[3] = 77.
            Instruction::I32Const(8),
            Instruction::I32Const(4),
            Instruction::I32Add,
            Instruction::I32Const(77),
            Instruction::I32Store,
            // mem[1] + mem[3] = 484 + 77 = 561.
            Instruction::I32Const(4),
            Instruction::I32Load,
            Instruction::I32Const(12),
            Instruction::I32Load,
            Instruction::I32Add,
        ];
        let initial_locals = [0];
        compare_final_with_wasmi(&instructions, &initial_locals, 1);
        let compiled = compile_ok(&instructions, 1);
        assert_eq!(compiled.run(&initial_locals), vec![561]);
        let state = compiled.run_state(&initial_locals);
        let machine = MachineState::decode(&state, &compiled.layout(), compiled.final_top())
            .expect("compiled state should decode");
        assert_eq!(machine.memory[0], 11);
        assert_eq!(machine.memory[1], 484);
        assert_eq!(machine.memory[2], 33);
        assert_eq!(machine.memory[3], 77);
    }

    #[test]
    fn compiler_is_deterministic() {
        let program = Program::new(vec![
            Instruction::I32Const(3),
            Instruction::I32Const(-5),
            Instruction::I32Mul,
            Instruction::I32Const(0b1010),
            Instruction::I32Xor,
            Instruction::LocalTee(0),
            Instruction::LocalGet(0),
            Instruction::I32Const(2),
            Instruction::I32Shl,
            Instruction::I32Const(1),
            Instruction::Select,
            Instruction::I32Const(8),
            Instruction::I32Const(99),
            Instruction::I32Store,
        ]);
        let first = compile(&program, 2, 4).expect("program should compile");
        let second = compile(&program, 2, 4).expect("program should compile");
        assert_eq!(first.layers().len(), second.layers().len());
        for (a, b) in first.layers().iter().zip(second.layers()) {
            assert_eq!(a.written_rows(), b.written_rows());
            assert_eq!(a.linear_terms().len(), b.linear_terms().len());
            for ((row_a, col_a, w_a), (row_b, col_b, w_b)) in
                a.linear_terms().iter().zip(b.linear_terms())
            {
                assert_eq!((row_a, col_a), (row_b, col_b));
                assert_eq!(w_a.to_bits(), w_b.to_bits());
            }
            assert_eq!(a.bilinear_terms().len(), b.bilinear_terms().len());
            for ((row_a, x_a, y_a, w_a), (row_b, x_b, y_b, w_b)) in
                a.bilinear_terms().iter().zip(b.bilinear_terms())
            {
                assert_eq!((row_a, x_a, y_a), (row_b, x_b, y_b));
                assert_eq!(w_a.to_bits(), w_b.to_bits());
            }
        }
    }

    #[test]
    fn compile_rejects_invalid_programs() {
        // Underflowing stack.
        assert!(compile(&Program::new(vec![Instruction::I32Add]), 0, 4).is_err());
        // Needs more stack than provided.
        assert!(compile(
            &Program::new(vec![
                Instruction::I32Const(1),
                Instruction::I32Const(2),
                Instruction::I32Add,
            ]),
            0,
            1,
        )
        .is_err());
        // References a local that does not exist.
        assert!(compile(&Program::new(vec![Instruction::LocalGet(2)]), 2, 4).is_err());
        assert!(compile(&Program::new(vec![Instruction::LocalTee(2)]), 2, 4).is_err());
        // select needs three operands.
        assert!(compile(
            &Program::new(vec![
                Instruction::I32Const(1),
                Instruction::I32Const(2),
                Instruction::Select,
            ]),
            0,
            4,
        )
        .is_err());
        // i32.load needs an address.
        assert!(compile(&Program::new(vec![Instruction::I32Load]), 0, 4).is_err());
        // i32.store needs an address and a value.
        assert!(compile(
            &Program::new(vec![Instruction::I32Const(0), Instruction::I32Store]),
            0,
            4,
        )
        .is_err());
    }

    #[test]
    fn machine_state_encode_decode_round_trip() {
        let program = Program::new(vec![
            Instruction::I32Const(0),
            Instruction::I32Const(7),
            Instruction::I32Store,
        ]);
        let compiled = compile(&program, 2, 4).expect("program should compile");
        let layout = compiled.layout();
        let mut memory = vec![0i32; layout.memory_cells()];
        memory[0] = 7;
        let machine = MachineState {
            stack: vec![5, -6],
            locals: vec![1, -2],
            memory,
            top: 2,
        };
        let state = machine
            .encode(&layout)
            .expect("machine state should encode");
        assert_eq!(state.len(), layout.state_len());
        assert_eq!(state[CONST_SLOT], 1.0);
        let decoded = MachineState::decode(&state, &layout, 2).expect("state should decode");
        assert_eq!(decoded, machine);
        assert_eq!(decoded.stack_top(), Some(-6));
        assert_eq!(decoded.local(1), Some(-2));
        assert_eq!(decoded.memory_cell(0), Some(7));
    }

    #[test]
    fn run_returns_the_live_stack() {
        let compiled = compile_ok(
            &[
                Instruction::I32Const(1),
                Instruction::I32Const(2),
                Instruction::I32Add,
                Instruction::I32Const(4),
                Instruction::I32Mul,
            ],
            0,
        );
        assert_eq!(compiled.run(&[]), vec![12]);
        assert_eq!(compiled.final_top(), 1);
        assert_eq!(compiled.stack_height_after(0), 0);
        assert_eq!(compiled.stack_height_after(3), 1);
        assert_eq!(compiled.stack_height_after(compiled.layer_offset(5)), 1);
    }
}
