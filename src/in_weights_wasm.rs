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
//! | instruction | opcode | immediate |
//! |-------------|--------|-----------|
//! | `i32.const` | `0x41` | 4-byte little-endian `i32` |
//! | `i32.add`   | `0x6a` | - |
//! | `i32.sub`   | `0x6b` | - |
//! | `i32.mul`   | `0x6c` | - |
//! | `local.get` | `0x20` | 4-byte little-endian `u32` |
//! | `local.set` | `0x21` | 4-byte little-endian `u32` |
//! | `drop`      | `0x1a` | - |
//!
//! The opcode *values* are the real WebAssembly opcodes, but the byte stream
//! is deliberately not the WebAssembly binary format: there are no sections,
//! no LEB128 immediates and no type information. [`Program::parse`] is a flat
//! opcode walk with fixed-width immediates; the point of this module is the
//! compilation into layers, not a binary parser. [`Program::wasm_module`]
//! emits a genuine WebAssembly binary for the oracle.
//!
//! # Machine state
//!
//! A running machine is a flat f32 vector
//!
//! ```text
//! [ 1.0, stack[0..stack_depth], locals[0..num_locals] ]
//!   ^      ^                      ^
//!   |      |                      `- local variables
//!   |      `- operand stack slots
//!   `- constant slot: always 1.0, lets affine maps stay linear
//! ```
//!
//! [`MachineState`] is the decoded view of that vector (`stack`, `locals`,
//! `top`). Because the subset is straight-line code, the stack pointer after
//! every instruction is known at compile time, so `top` is static per layer
//! and never has to be represented inside the state itself.
//!
//! # Layers
//!
//! One [`CompiledLayer`] per instruction. A layer computes
//!
//! ```text
//! y_i = sum_j A[i, j] * x_j  +  sum_{j, k} Q[i, j, k] * x_j * x_k
//! ```
//!
//! where `A` is a matrix and `Q` is the bilinear readout tensor. `A` alone is
//! enough for every linear instruction (`i32.const`, `i32.add`, `i32.sub`,
//! `local.get`, `local.set`, `drop`). `i32.mul` is the one non-linear
//! instruction: a fixed linear map cannot multiply two dynamic values (a
//! composition of linear maps is linear), so the compiler emits the minimal
//! bilinear readout `Q[dest, a, b] = 1`, which evaluates `x_a * x_b` with a
//! single f32 multiply - the same operation wasmi performs on i32 operands.
//! The linear part of that layer is the identity, so the rest of the machine
//! state is carried through unchanged.
//!
//! # Exactness
//!
//! The compilation is exact in real arithmetic for all seven instructions.
//! The f32 execution is exact for integer values that f32 represents exactly
//! (|v| <= 2^24): additions, subtractions and products of such values either
//! stay in range (exact) or are rounded. i32 wrapping arithmetic is *not*
//! modelled; the wasmi comparison tests stay inside the exactly representable
//! range. See `docs/research/in-weights-wasm.md` for the full discussion.

use crate::error::{FerrisResError, Result};

/// Opcodes of the tiny subset.
///
/// These are the real WebAssembly opcode values, which keeps the mapping to
/// the [`wasmi`] oracle obvious. The byte stream produced by
/// [`Program::encode`] is not a WebAssembly binary (see the module docs).
pub mod opcode {
    /// `i32.const`, followed by a 4-byte little-endian `i32`.
    pub const I32_CONST: u8 = 0x41;
    /// `i32.add`.
    pub const I32_ADD: u8 = 0x6a;
    /// `i32.sub`.
    pub const I32_SUB: u8 = 0x6b;
    /// `i32.mul`.
    pub const I32_MUL: u8 = 0x6c;
    /// `local.get`, followed by a 4-byte little-endian `u32`.
    pub const LOCAL_GET: u8 = 0x20;
    /// `local.set`, followed by a 4-byte little-endian `u32`.
    pub const LOCAL_SET: u8 = 0x21;
    /// `drop`.
    pub const DROP: u8 = 0x1a;
}

/// Index of the constant slot in the state vector. It always holds `1.0`.
const CONST_SLOT: usize = 0;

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
    /// Push a local variable.
    LocalGet(u32),
    /// Pop a value into a local variable.
    LocalSet(u32),
    /// Pop and discard a value.
    Drop,
}

impl Instruction {
    /// Net change of the operand stack height caused by this instruction.
    ///
    /// Binary operators and consumers have a net effect of `-1`; producers
    /// have `+1`. This is not sufficient on its own to validate a program
    /// (binary operators need *two* operands), which is why
    /// [`Program::stack_analysis`] tracks the absolute height.
    pub fn stack_effect(&self) -> i32 {
        match self {
            Instruction::I32Const(_) | Instruction::LocalGet(_) => 1,
            Instruction::LocalSet(_) | Instruction::Drop => -1,
            Instruction::I32Add | Instruction::I32Sub | Instruction::I32Mul => -1,
        }
    }

    /// Append this instruction to a byte stream in this module's encoding.
    fn encode_into(&self, out: &mut Vec<u8>) {
        match self {
            Instruction::I32Const(value) => {
                out.push(opcode::I32_CONST);
                out.extend_from_slice(&value.to_le_bytes());
            }
            Instruction::LocalGet(index) => {
                out.push(opcode::LOCAL_GET);
                out.extend_from_slice(&index.to_le_bytes());
            }
            Instruction::LocalSet(index) => {
                out.push(opcode::LOCAL_SET);
                out.extend_from_slice(&index.to_le_bytes());
            }
            Instruction::I32Add => out.push(opcode::I32_ADD),
            Instruction::I32Sub => out.push(opcode::I32_SUB),
            Instruction::I32Mul => out.push(opcode::I32_MUL),
            Instruction::Drop => out.push(opcode::DROP),
        }
    }

    /// Append this instruction as a real WebAssembly instruction.
    ///
    /// Unlike [`Instruction::encode_into`], immediates use LEB128, because
    /// this stream is consumed by the wasmi oracle.
    fn emit_wasm(&self, out: &mut Vec<u8>) {
        match self {
            Instruction::I32Const(value) => {
                out.push(opcode::I32_CONST);
                push_i32_leb128(out, *value);
            }
            Instruction::LocalGet(index) => {
                out.push(opcode::LOCAL_GET);
                push_u32_leb128(out, *index);
            }
            Instruction::LocalSet(index) => {
                out.push(opcode::LOCAL_SET);
                push_u32_leb128(out, *index);
            }
            Instruction::I32Add => out.push(opcode::I32_ADD),
            Instruction::I32Sub => out.push(opcode::I32_SUB),
            Instruction::I32Mul => out.push(opcode::I32_MUL),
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

    /// Parse the byte encoding documented in the module docs.
    ///
    /// Each opcode is one byte; `i32.const`, `local.get` and `local.set` are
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
                opcode::LOCAL_GET => Instruction::LocalGet(read_u32(bytes, &mut cursor)?),
                opcode::LOCAL_SET => Instruction::LocalSet(read_u32(bytes, &mut cursor)?),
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
            match instruction {
                Instruction::I32Const(_) | Instruction::LocalGet(_) => height += 1,
                Instruction::LocalSet(_) | Instruction::Drop => {
                    height = height.checked_sub(1).ok_or_else(|| stack_underflow(index))?;
                }
                Instruction::I32Add | Instruction::I32Sub | Instruction::I32Mul => {
                    if height < 2 {
                        return Err(stack_underflow(index));
                    }
                    height -= 1;
                }
            }
            max_depth = max_depth.max(height);
            heights.push(height);
        }
        Ok(StackAnalysis {
            heights,
            max_depth,
        })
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
    let end = start
        .checked_add(4)
        .ok_or_else(|| FerrisResError::Shape("in_weights_wasm: immediate offset overflow".to_string()))?;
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
    let end = start
        .checked_add(4)
        .ok_or_else(|| FerrisResError::Shape("in_weights_wasm: immediate offset overflow".to_string()))?;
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

/// A decoded view of the flat machine state vector.
///
/// `stack` holds the `top` live operand values, `locals` holds all local
/// variables. [`MachineState::decode`] and [`MachineState::encode`] convert
/// between this view and the flat vector the layers operate on.
#[derive(Debug, Clone, PartialEq)]
pub struct MachineState {
    /// Live operand stack, bottom first.
    pub stack: Vec<f32>,
    /// Local variables.
    pub locals: Vec<f32>,
    /// Stack pointer: number of live operand values.
    pub top: usize,
}

impl MachineState {
    /// Decode a flat state vector produced by a [`CompiledProgram`].
    pub fn decode(
        state: &[f32],
        stack_depth: usize,
        num_locals: usize,
        top: usize,
    ) -> Result<Self> {
        let expected = state_len(stack_depth, num_locals);
        if state.len() != expected {
            return Err(FerrisResError::Shape(format!(
                "in_weights_wasm: state has {} slots but {expected} were expected",
                state.len()
            )));
        }
        if top > stack_depth {
            return Err(FerrisResError::Shape(format!(
                "in_weights_wasm: stack pointer {top} exceeds stack depth {stack_depth}"
            )));
        }
        Ok(Self {
            stack: state[1..1 + top].to_vec(),
            locals: state[1 + stack_depth..expected].to_vec(),
            top,
        })
    }

    /// Encode this view back into a flat state vector.
    pub fn encode(&self, stack_depth: usize, num_locals: usize) -> Result<Vec<f32>> {
        if self.top != self.stack.len() {
            return Err(FerrisResError::Shape(format!(
                "in_weights_wasm: stack pointer {} does not match stack length {}",
                self.top,
                self.stack.len()
            )));
        }
        if self.top > stack_depth {
            return Err(FerrisResError::Shape(format!(
                "in_weights_wasm: stack pointer {} exceeds stack depth {stack_depth}",
                self.top
            )));
        }
        if self.locals.len() != num_locals {
            return Err(FerrisResError::Shape(format!(
                "in_weights_wasm: {} locals provided but {num_locals} were expected",
                self.locals.len()
            )));
        }
        let mut state = vec![0.0f32; state_len(stack_depth, num_locals)];
        state[CONST_SLOT] = 1.0;
        state[1..1 + self.top].copy_from_slice(&self.stack);
        state[1 + stack_depth..].copy_from_slice(&self.locals);
        Ok(state)
    }

    /// The value on top of the operand stack.
    pub fn stack_top(&self) -> Option<f32> {
        self.stack.last().copied()
    }

    /// A local variable by index.
    pub fn local(&self, index: usize) -> Option<f32> {
        self.locals.get(index).copied()
    }
}

fn state_len(stack_depth: usize, num_locals: usize) -> usize {
    1 + stack_depth + num_locals
}

/// One compiled instruction: a matrix plus a bilinear readout.
///
/// `w` packs both operators:
///
/// ```text
/// w[0 .. n*n)            row-major A,         shape n x n
/// w[n*n .. n*n + n*n*n)   row-major Q,         shape n x n x n
/// ```
///
/// where `n` is the state length. [`CompiledLayer::apply`] evaluates
/// `y = A x + Q(x, x)`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledLayer {
    /// Packed weights: the linear matrix followed by the bilinear tensor.
    w: Vec<f32>,
}

impl CompiledLayer {
    /// Apply the layer to a state vector.
    ///
    /// If `w` holds only an `n x n` matrix, the layer is purely linear. If it
    /// holds `n*n + n*n*n` values, the bilinear readout is applied as well.
    /// A layer whose weights do not match the input length yields zeros;
    /// layers produced by [`compile`] always match.
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len();
        let linear_len = n * n;
        let quadratic_len = n * n * n;
        let has_quadratic = self.w.len() == linear_len + quadratic_len;
        if self.w.len() != linear_len && !has_quadratic {
            return vec![0.0; n];
        }
        let mut y = vec![0.0f32; n];
        for i in 0..n {
            let row = &self.w[i * n..(i + 1) * n];
            let mut acc = 0.0f32;
            for (j, weight) in row.iter().enumerate() {
                acc += weight * x[j];
            }
            y[i] = acc;
        }
        if has_quadratic {
            let q = &self.w[linear_len..];
            for i in 0..n {
                let mut acc = 0.0f32;
                for j in 0..n {
                    let xj = x[j];
                    if xj == 0.0 {
                        continue;
                    }
                    let base = (i * n + j) * n;
                    for k in 0..n {
                        let weight = q[base + k];
                        if weight != 0.0 {
                            acc += weight * xj * x[k];
                        }
                    }
                }
                y[i] += acc;
            }
        }
        y
    }

    /// The packed weights.
    pub fn weights(&self) -> &[f32] {
        &self.w
    }
}

/// A program compiled into a sequence of [`CompiledLayer`]s.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledProgram {
    layers: Vec<CompiledLayer>,
    num_locals: usize,
    stack_depth: usize,
    final_top: usize,
    /// Stack pointer after each layer.
    tops: Vec<usize>,
}

impl CompiledProgram {
    /// The compiled layers, one per instruction.
    pub fn layers(&self) -> &[CompiledLayer] {
        &self.layers
    }

    /// Number of local variable slots.
    pub fn num_locals(&self) -> usize {
        self.num_locals
    }

    /// Operand stack capacity.
    pub fn stack_depth(&self) -> usize {
        self.stack_depth
    }

    /// Operand stack height after the whole program.
    pub fn final_top(&self) -> usize {
        self.final_top
    }

    /// Length of the flat state vector.
    pub fn state_len(&self) -> usize {
        state_len(self.stack_depth, self.num_locals)
    }

    /// Operand stack height after the first `layers` layers.
    pub fn stack_height_after(&self, layers: usize) -> usize {
        if layers == 0 {
            0
        } else {
            self.tops
                .get(layers - 1)
                .copied()
                .unwrap_or(self.final_top)
        }
    }

    /// Run the program on initial local values.
    ///
    /// `input` supplies the initial local variables (missing values are
    /// zero, extra values are ignored). Returns the final operand stack,
    /// bottom first - the values a WebAssembly function would return.
    pub fn run(&self, input: &[f32]) -> Vec<f32> {
        let state = self.run_state(input);
        state[1..1 + self.final_top].to_vec()
    }

    /// Run the program and return the whole final state vector.
    pub fn run_state(&self, input: &[f32]) -> Vec<f32> {
        self.run_prefix(input, self.layers.len())
    }

    /// Run the first `layers` layers and return the whole state vector.
    pub fn run_prefix(&self, input: &[f32], layers: usize) -> Vec<f32> {
        let mut state = vec![0.0f32; self.state_len()];
        state[CONST_SLOT] = 1.0;
        let local_base = 1 + self.stack_depth;
        for k in 0..self.num_locals {
            state[local_base + k] = input.get(k).copied().unwrap_or(0.0);
        }
        for layer in self.layers.iter().take(layers) {
            state = layer.apply(&state);
        }
        state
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
            "in_weights_wasm: program needs stack depth {} but only {stack_depth} was provided",
            analysis.max_depth()
        )));
    }
    for (index, instruction) in program.instructions().iter().enumerate() {
        match instruction {
            Instruction::LocalGet(k) | Instruction::LocalSet(k) if *k as usize >= num_locals => {
                return Err(FerrisResError::Shape(format!(
                    "in_weights_wasm: instruction {index} references local {k} but only {num_locals} locals exist"
                )));
            }
            _ => {}
        }
    }

    let n = state_len(stack_depth, num_locals);
    let linear_len = n * n;
    let mut layers = Vec::with_capacity(program.len());
    let mut tops = Vec::with_capacity(program.len());
    for (index, instruction) in program.instructions().iter().enumerate() {
        let top = analysis.heights()[index];
        let mut w = vec![0.0f32; linear_len + n * n * n];
        // Start from the identity so untouched slots are carried through.
        for row in 0..n {
            w[row * n + row] = 1.0;
        }
        let stack = |slot: usize| 1 + slot;
        let local = |slot: usize| 1 + stack_depth + slot;
        match instruction {
            Instruction::I32Const(value) => {
                let target = stack(top);
                clear_linear_row(&mut w, n, target);
                set_linear(&mut w, n, target, CONST_SLOT, *value as f32);
            }
            Instruction::LocalGet(k) => {
                let target = stack(top);
                clear_linear_row(&mut w, n, target);
                set_linear(&mut w, n, target, local(*k as usize), 1.0);
            }
            Instruction::LocalSet(k) => {
                let source = stack(top - 1);
                clear_linear_row(&mut w, n, local(*k as usize));
                set_linear(&mut w, n, local(*k as usize), source, 1.0);
                clear_linear_row(&mut w, n, source);
            }
            Instruction::Drop => {
                clear_linear_row(&mut w, n, stack(top - 1));
            }
            Instruction::I32Add | Instruction::I32Sub => {
                let a = stack(top - 2);
                let b = stack(top - 1);
                clear_linear_row(&mut w, n, a);
                set_linear(&mut w, n, a, a, 1.0);
                set_linear(
                    &mut w,
                    n,
                    a,
                    b,
                    if matches!(instruction, Instruction::I32Add) {
                        1.0
                    } else {
                        -1.0
                    },
                );
                clear_linear_row(&mut w, n, b);
            }
            Instruction::I32Mul => {
                let a = stack(top - 2);
                let b = stack(top - 1);
                // y_a = x_a * x_b: the only bilinear term of the layer.
                clear_linear_row(&mut w, n, a);
                set_bilinear(&mut w, n, a, a, b, 1.0);
                clear_linear_row(&mut w, n, b);
            }
        }
        layers.push(CompiledLayer { w });
        tops.push(analysis.heights()[index + 1]);
    }

    Ok(CompiledProgram {
        layers,
        num_locals,
        stack_depth,
        final_top: analysis.final_depth(),
        tops,
    })
}

fn clear_linear_row(w: &mut [f32], n: usize, row: usize) {
    w[row * n..(row + 1) * n].fill(0.0);
}

fn set_linear(w: &mut [f32], n: usize, row: usize, column: usize, value: f32) {
    w[row * n + column] = value;
}

fn set_bilinear(w: &mut [f32], n: usize, row: usize, a: usize, b: usize, value: f32) {
    let base = n * n;
    w[base + (row * n + a) * n + b] = value;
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
/// returns `num_results` `i32` results. The caller is responsible for the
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

    fn as_f32(values: &[i32]) -> Vec<f32> {
        values.iter().map(|value| *value as f32).collect()
    }

    fn compile_ok(instructions: &[Instruction], num_locals: usize) -> CompiledProgram {
        compile(&Program::new(instructions.to_vec()), num_locals, STACK_DEPTH)
            .expect("test program should compile")
    }

    /// Run a program through both the compiled layers and wasmi, comparing
    /// the decoded machine state after every prefix of the program.
    fn compare_every_prefix_with_wasmi(
        instructions: &[Instruction],
        initial_locals: &[i32],
        num_locals: usize,
    ) {
        let program = Program::new(instructions.to_vec());
        let analysis = program
            .stack_analysis()
            .expect("test program should be stack-valid");
        let compiled = compile_ok(instructions, num_locals);
        let initial_locals_f32 = as_f32(initial_locals);
        for prefix in 0..=instructions.len() {
            let height = analysis.heights()[prefix];
            let mut oracle_instructions = instructions[..prefix].to_vec();
            for k in 0..num_locals {
                oracle_instructions.push(Instruction::LocalGet(k as u32));
            }
            let module = emit_wasm(
                &oracle_instructions,
                num_locals,
                height + num_locals,
            )
            .expect("oracle module should emit");
            let oracle = run_wasmi(&module, initial_locals).expect("wasmi should execute the oracle");
            let state = compiled.run_prefix(&initial_locals_f32, prefix);
            let machine =
                MachineState::decode(&state, STACK_DEPTH, num_locals, height)
                    .expect("compiled state should decode");
            assert_eq!(
                machine.stack,
                as_f32(&oracle[..height]),
                "stack mismatch after {prefix} instructions of {instructions:?}"
            );
            assert_eq!(
                machine.locals,
                as_f32(&oracle[height..]),
                "locals mismatch after {prefix} instructions of {instructions:?}"
            );
        }
    }

    /// Faithful `i32` execution of the subset, used only to decide whether a
    /// random program stays inside f32's exactly representable integer range.
    fn intermediate_values_are_f32_exact(
        instructions: &[Instruction],
        initial_locals: &[i32],
    ) -> bool {
        const LIMIT: i64 = 1 << 23;
        let mut stack: Vec<i32> = Vec::new();
        let mut locals = initial_locals.to_vec();
        for instruction in instructions {
            match instruction {
                Instruction::I32Const(value) => {
                    if (*value as i64).abs() > LIMIT {
                        return false;
                    }
                    stack.push(*value);
                }
                Instruction::LocalGet(index) => {
                    let Some(value) = locals.get(*index as usize).copied() else {
                        return false;
                    };
                    if (value as i64).abs() > LIMIT {
                        return false;
                    }
                    stack.push(value);
                }
                Instruction::LocalSet(index) => {
                    let Some(value) = stack.pop() else {
                        return false;
                    };
                    let Some(local) = locals.get_mut(*index as usize) else {
                        return false;
                    };
                    *local = value;
                }
                Instruction::Drop => {
                    if stack.pop().is_none() {
                        return false;
                    }
                }
                Instruction::I32Add | Instruction::I32Sub | Instruction::I32Mul => {
                    let (Some(b), Some(a)) = (stack.pop(), stack.pop()) else {
                        return false;
                    };
                    let wide = match instruction {
                        Instruction::I32Add => a as i64 + b as i64,
                        Instruction::I32Sub => a as i64 - b as i64,
                        _ => a as i64 * b as i64,
                    };
                    if wide.abs() > LIMIT {
                        return false;
                    }
                    stack.push(wide as i32);
                }
            }
        }
        true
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
            }
            if height < max_stack && num_locals > 0 {
                choices.push(4); // local.get
            }
            if height >= 1 && num_locals > 0 {
                choices.push(5); // local.set
            }
            if height >= 1 {
                choices.push(6); // drop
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
                    instructions
                        .push(Instruction::LocalGet(rng.next_u32() % num_locals as u32));
                    height += 1;
                }
                5 => {
                    instructions
                        .push(Instruction::LocalSet(rng.next_u32() % num_locals as u32));
                    height -= 1;
                }
                6 => {
                    instructions.push(Instruction::Drop);
                    height -= 1;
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
            Instruction::LocalGet(0),
            Instruction::LocalGet(u32::MAX),
            Instruction::LocalSet(3),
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
        let mut compared = 0usize;
        let mut attempts = 0usize;
        while compared < 50 {
            attempts += 1;
            assert!(
                attempts < 10_000,
                "generator failed to produce 50 exactly representable programs"
            );
            let program = random_program(&mut rng, num_locals, STACK_DEPTH);
            if !intermediate_values_are_f32_exact(program.instructions(), &initial_locals) {
                continue;
            }
            let compiled = compile(&program, num_locals, STACK_DEPTH)
                .expect("generated program should compile");
            let module = program
                .wasm_module(num_locals)
                .expect("oracle module should emit");
            let oracle =
                run_wasmi(&module, &initial_locals).expect("wasmi should execute the oracle");
            let actual = compiled.run(&as_f32(&initial_locals));
            assert_eq!(
                actual,
                as_f32(&oracle),
                "compiled result mismatch for {:?}",
                program.instructions()
            );
            compared += 1;
        }
        assert_eq!(compared, 50);
    }

    #[test]
    fn compiler_is_deterministic() {
        let program = Program::new(vec![
            Instruction::I32Const(3),
            Instruction::I32Const(-5),
            Instruction::I32Mul,
            Instruction::LocalSet(0),
            Instruction::LocalGet(0),
            Instruction::I32Const(2),
            Instruction::I32Add,
        ]);
        let first = compile(&program, 2, 4).expect("program should compile");
        let second = compile(&program, 2, 4).expect("program should compile");
        assert_eq!(first.layers().len(), second.layers().len());
        for (a, b) in first.layers().iter().zip(second.layers()) {
            assert_eq!(a.weights().len(), b.weights().len());
            for (x, y) in a.weights().iter().zip(b.weights()) {
                assert_eq!(x.to_bits(), y.to_bits());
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
    }

    #[test]
    fn machine_state_encode_decode_round_trip() {
        let machine = MachineState {
            stack: vec![1.0, -2.0, 3.5],
            locals: vec![0.5, 4.0],
            top: 3,
        };
        let state = machine
            .encode(4, 2)
            .expect("machine state should encode");
        assert_eq!(state.len(), 7);
        assert_eq!(state[CONST_SLOT], 1.0);
        let decoded = MachineState::decode(&state, 4, 2, 3).expect("state should decode");
        assert_eq!(decoded, machine);
        assert_eq!(decoded.stack_top(), Some(3.5));
        assert_eq!(decoded.local(1), Some(4.0));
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
        assert_eq!(compiled.run(&[]), vec![12.0]);
        assert_eq!(compiled.final_top(), 1);
        assert_eq!(compiled.stack_height_after(0), 0);
        assert_eq!(compiled.stack_height_after(3), 1);
        assert_eq!(compiled.stack_height_after(5), 1);
    }
}
