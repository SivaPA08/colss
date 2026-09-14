# `colss` - System Architecture & Execution Process

## Overview

`colss` is a high-performance expression evaluator designed to evaluate mathematical and logical expressions over NumPy arrays with near-native C++ performance. It combines a Python front-end, a C++20 bytecode compiler with constant folding, a PyBind11 interoperability layer, an OpenMP block-parallel dispatcher, and a SIMD-vectorized stack Virtual Machine (VM).

> **Note on External Modules:**
> `include/fast_float.h` is an external header-only library (by Daniel Lemire) utilized strictly for high-throughput string-to-float parsing. Per requirements, its internal parsing algorithms are treated as a black-box external dependency and not processed here.

---

## 1. Essential Tools & Modules Used

The codebase is engineered across two primary languages (Python and C++20) and leverages several specialized libraries, compiler features, and build tools:

### 1.1. Python Ecosystem
* **`numpy`**: Provides the multi-dimensional array memory model. `colss` validates C-contiguous `float64` pointers, handles shape validation, and reshapes results to match multi-dimensional tensors.
* **`re`**: The standard regular expression module. Used to perform regex-based word-boundary replacements for inlining scalar values directly into the expression string.
* **`setuptools`**: Used in `setup.py` to compile and package the C++ extension module `_colss` with platform-specific compiler flags.

### 1.2. C++20 Core & Standard Library
* **C++20 Standard (`-std=c++20`)**: Employs modern features such as `std::string_view` for zero-allocation tokenization and transparent lookup in hash tables (`is_transparent` for heterogenous lookups in `std::unordered_map`).
* **Standard Containers & Utilities**:
  * `<vector>`, `<array>`, `<unordered_map>`, `<string>`, `<string_view>`.
  * `<mutex>`: Thread safety for compilation caching.
  * `<cmath>`, `<algorithm>`, `<charconv>`: Standard mathematical functions and numeric operations.

### 1.3. C++ Extensions & Acceleration Tools
* **`pybind11`**:
  * Seamless binding between C++ and Python without boilerplate.
  * Zero-copy buffer protocol access (`py::array_t<double>`).
  * Python GIL management (`py::gil_scoped_release`) to release the Global Interpreter Lock during parallel array computation.
* **OpenMP (`omp.h`, `-fopenmp`)**:
  * **Multithreaded CPU Execution**: Divides large array buffers into parallel blocks (`#pragma omp parallel for schedule(static)`).
  * **SIMD Loop Vectorization**: Injects SIMD vectorization directives (`#pragma omp simd`) inside arithmetic and mathematical opcode loops.
* **Optional Vectorized Math Backends**:
  * Conditional hooks in `eval.hpp` for `xsimd`, `SLEEF`, or Intel `SVML` (`_mm256_sin_pd`, `_mm512_sin_pd`, etc.) for vectorized transcendentals (`sin`, `cos`, `log`, `pow`).

### 1.4. Build Systems
* **CMake (>= 3.16)** (`CMakeLists.txt`):
  * Builds the shared extension library `_colss`.
  * Configures native optimizations (`-O3 -march=native -mtune=native -ffast-math -funroll-loops` on GCC/Clang, `/O2 /openmp:experimental` on MSVC).
* **Setup.py** (`setup.py`):
  * Alternative pip-compatible build entrypoint linking OpenMP and PyBind11.

---

## 2. System Architecture

The architecture follows a layered pipeline design, bridging high-level Python code with low-level SIMD hardware execution:

```mermaid
flowchart TD
    subgraph PythonLayer["1. Python Front-End (colss/__init__.py)"]
        UserCall["cs.query(expr, **kwargs)"]
        ArgSplit["Split kwargs into Scalars and Arrays"]
        Inline["inline_scalars(): Regex-inline scalars into expr string"]
        ArrPrep["Ensure float64 & C-contiguous arrays; validate shapes"]
        UserCall --> ArgSplit
        ArgSplit --> Inline
        ArgSplit --> ArrPrep
    end

    subgraph PybindLayer["2. PyBind11 Bridge & Cache (binding.cpp / fun/query.hpp)"]
        CppQuery["query(expr, py::kwargs arrays)"]
        CacheCheck{"ProgramCache: get_or_compile()"}
        Inline --> CppQuery
        ArrPrep --> CppQuery
        CppQuery --> CacheCheck
    end

    subgraph CompilerLayer["3. Compiler Pipeline (include/eval.hpp)"]
        Lexer["Lexer: Tokenization"]
        Parser["Compiler: Recursive Descent AST Parser"]
        ConstFold["Compile-time Constant Folding"]
        Emitter["Bytecode Emitter: Generate linear Inst & Consts"]
        CacheCheck --"Cache Miss"--> Lexer
        Lexer --> Parser
        Parser --> ConstFold
        ConstFold --> Emitter
        Emitter --"Store Program"--> CacheCheck
    end

    subgraph ExecLayer["4. VM Execution Engine (include/eval.hpp)"]
        GIL["py::gil_scoped_release (Release GIL)"]
        OMP["OpenMP Parallel Chunking (4096-elem blocks)"]
        VMDispatch["Threaded VM Dispatcher: Computed Goto (GCC/Clang)"]
        SIMD["SIMD Execution: #pragma omp simd & Vector Math"]
        CacheCheck --"Cached / Compiled Program"--> GIL
        GIL --> OMP
        OMP --> VMDispatch
        VMDispatch --> SIMD
    end

    subgraph OutputLayer["5. Result Construction"]
        Reshape["Reshape C-contiguous 1D output back to original shape"]
        SIMD --> Reshape
        Reshape --> PythonReturn["Return np.ndarray to User"]
    end
```

### Component Breakdown

#### Layer 1: Python Front-End (`colss/__init__.py`)
1. **Parameter Segregation**: Inspects every argument passed into `cs.query()`.
   * Numerical types (`int`, `float`, `np.floating`, `np.integer`) are categorized as scalars.
   * `np.ndarray` objects are categorized as array inputs.
2. **Scalar Inlining (`inline_scalars`)**: Replaces scalar variable identifiers directly in the query string with their literal numeric representation using negative lookahead and lookbehind regexes (`(?<!\w)name(?!\w)`). This simplifies the compiled execution graph by turning scalar operations into compile-time constants.
3. **Memory Layout Normalization**: Enforces `dtype=np.float64` and C-contiguous memory layout (`np.asarray(val, dtype=np.float64, order="C")`).
4. **Shape Verification**: Verifies that all participating arrays share identical shapes, records the shape, and later reshapes the 1D output array back to the original multi-dimensional tensor shape.

#### Layer 2: PyBind11 Binding & Thread-Safe Program Cache (`binding.cpp`, `fun/query.hpp`)
1. **Binding Interface**: Exposes the C++ function `query()` as `colss._colss.query`.
2. **C-Contiguity & Type Guarding (`require_double_c_contiguous`)**: Verifies in C++ that the incoming PyObject is a valid C-style contiguous array of 64-bit IEEE-754 floats.
3. **Thread-Safe Compilation Cache (`ProgramCache`)**:
   * Evaluates expressions against an LRU/hash cache keyed by `{expression_string, vector<variable_names>}`.
   * Uses an `std::mutex` guard so multiple threads compiling identical queries do not trigger race conditions.
4. **GIL Release (`py::gil_scoped_release`)**: Releases Python's Global Interpreter Lock, allowing concurrent execution across multiple CPU threads.
5. **OpenMP Chunk Scheduling**:
   * If array element count `n >= 8192` (`OMP_THRESHOLD`), arrays are split into blocks of `4096` elements (`BLOCK_SIZE`).
   * Threads run in parallel using `#pragma omp parallel for schedule(static)` with thread-local vector pointer storage.

#### Layer 3: Lexer, Parser & Bytecode Compiler (`include/eval.hpp`)
1. **Lexical Analysis (`evalpp::Lexer`)**:
   * Tokenizes the mathematical expression into tokens: numbers, identifiers, operators (`+`, `-`, `*`, `/`, `%`, `^`, `~`, `<<`, `>>`), relational operators (`<`, `<=`, `>`, `>=`, `==`, `!=`), logical keywords/operators (`&&`, `||`, `!`, `and`, `or`, `not`), and control characters (`?`, `:`, `(`, `)`, `,`).
   * Uses `fast_float::from_chars` to parse numerical literals.
2. **Recursive Descent Parser (`evalpp::Compiler`)**:
   * Implements strict operator precedence hierarchy:
     $$\text{Ternary} \rightarrow \text{Or} \rightarrow \text{And} \rightarrow \text{BitOr} \rightarrow \text{BitXor} \rightarrow \text{BitAnd} \rightarrow \text{Equality} \rightarrow \text{Relational} \rightarrow \text{Shift} \rightarrow \text{Add/Sub} \rightarrow \text{Mul/Div/Mod} \rightarrow \text{Unary} \rightarrow \text{Primary}$$
3. **Compile-Time Constant Folding**:
   * In-line AST optimization: Whenever operand nodes evaluate to `ASTNode::Type::Const`, the compiler immediately calculates the result at compile-time and returns a folded `Const` node.
   * Built-in functions (`sin`, `cos`, `sqrt`, `min`, `max`, etc.) with constant parameters are pre-computed during compilation.
4. **Bytecode Generation (`Compiler::emit`)**:
   * Linearizes the AST into a stack-based instruction sequence (`std::vector<Inst>`).
   * Manages constant pool indexing (`PushC`) and variable slot indexing (`LoadVar`).
   * Encodes jumps (`JmpZ`, `Jmp`) for short-circuit logic and ternary operators.
   * Inserts the final `Op::EndProg` sentinel opcode.

#### Layer 4: Stack Virtual Machine & SIMD Engine (`evalpp::Program`)
1. **Instruction Set**:
   * Stack manipulation: `PushC` (constant), `LoadVar` (variable array pointer).
   * Binary arithmetic: `Add`, `Sub`, `Mul`, `Div`, `Mod`.
   * Bitwise & shift operations: `And`, `Or`, `Xor`, `Shl`, `Shr`, `Tilde`.
   * Comparisons & logic: `Eq`, `Neq`, `Lt`, `Le`, `Gt`, `Ge`, `Not`.
   * Control flow: `JmpZ`, `Jmp`.
   * Functions: `Call` (dispatches to built-ins like `Sin`, `Cos`, `Sqrt`, `Min`, `Max`, etc.).
   * Termination: `EndProg`.
2. **Computed Goto Dispatching**:
   * On GCC and Clang, the VM employs direct-threaded code using label pointers (`dispatch_table[]` with `goto *dispatch_table[op]`), avoiding indirect jump table overhead and pipeline stalls of typical switch-cases.
   * MSVC uses a fallback switch-case loop.
3. **Vectorized Scratch Stack**:
   * Rather than operating on single scalar values, each stack slot points to a contiguous buffer of `n` doubles in thread-local scratch storage (`sp_storage`).
   * Arithmetic opcodes execute unrolled vector loops tagged with `#pragma omp simd`.

---

## 3. Step-by-Step Execution Process with an Example

To see all components in action, consider the following Python script:

```python
import numpy as np
import colss as cs

# Input data
a = np.array([4.0, 9.0, 16.0, 25.0])
b = np.array([1.0, 2.0,  3.0,  4.0])
scale = 10.0

# Execution
result = cs.query("sqrt(a) + b * scale", a=a, b=b, scale=scale)
print(result)
# Output: [12. 23. 34. 45.]
```

Here is what happens behind the scenes, step-by-step:

### Step 1: Python Function Call & Parameter Categorization
* `cs.query("sqrt(a) + b * scale", a=a, b=b, scale=scale)` is called.
* `query()` iterates through `kwargs`:
  * `scale` is recognized as a Python `float` $\rightarrow$ stored in `scalars = {"scale": 10.0}`.
  * `a` and `b` are recognized as `np.ndarray` $\rightarrow$ passed through `np.asarray(..., dtype=np.float64, order="C")`.
  * `a.shape` and `b.shape` are both `(4,)`, matching verified.

### Step 2: Scalar Inlining
* `inline_scalars` uses regex word-boundary substitution:
  * Variable `scale` is matched in the string and replaced with `(10.0)`.
  * The transformed expression becomes:
    ```text
    "sqrt(a) + b * (10.0)"
    ```
* Only array parameters `{"a": a, "b": b}` are passed down to C++.

### Step 3: Transition Across the PyBind11 Boundary
* Python calls `colss._colss.query("sqrt(a) + b * (10.0)", a=a, b=b)`.
* In `fun/query.hpp`, `query(std::string expr, py::kwargs arrays)` receives the call:
  * Verifies `a` and `b` are 64-bit float, C-contiguous arrays.
  * Collects variable names `["a", "b"]` and their direct raw double pointers `vector_ptrs = [0x...a, 0x...b]`.
  * Verifies length $n = 4$.

### Step 4: Program Cache Lookup / Compilation
* Generates `CacheKey { expr: "sqrt(a) + b * (10.0)", var_names: ["a", "b"] }`.
* Checks `ProgramCache::get_or_compile`:
  * **On Cache Miss**: Compiles the expression through `evalpp::compile`.
  * **On Cache Hit**: Instantly reuses the precompiled `evalpp::Program`.

### Step 5: Lexical Analysis (Tokenization)
The `evalpp::Lexer` processes the characters and produces tokens:
1. `Identifier`: `"sqrt"`
2. `LParen`: `"("`
3. `Identifier`: `"a"`
4. `RParen`: `")"`
5. `Plus`: `"+"`
6. `Identifier`: `"b"`
7. `Star`: `"*"`
8. `LParen`: `"("`
9. `Number`: `10.0`
10. `RParen`: `")"`
11. `End`

### Step 6: AST Parsing & Constant Folding
The recursive-descent parser in `evalpp::Compiler` builds the Abstract Syntax Tree:
* Parses `sqrt(a)` $\rightarrow$ `ASTNode { Type::Call, Builtin::Sqrt, args=[Var(0)] }`.
* Parses `b * (10.0)` $\rightarrow$ `ASTNode { Type::Binary, Star, Var(1), Const(10.0) }`.
* Parses binary `+` combining both subtrees $\rightarrow$ Root Node: `ASTNode { Type::Binary, Plus, left, right }`.

*(If the expression had contained constant arithmetic like `2 * 5`, the compiler would have folded it into `10.0` here).*

### Step 7: Bytecode Generation
`Compiler::emit` walks the AST and emits linear instructions into `Program`:

| Instruction Index | Opcode | Argument | Description |
|---|---|---|---|
| `0` | `Op::LoadVar` | `0` | Push pointer to array `a` onto VM stack |
| `1` | `Op::Call` | `(Sqrt << 16) \| 1` | Compute `sqrt` on vector top-of-stack |
| `2` | `Op::LoadVar` | `1` | Push pointer to array `b` onto VM stack |
| `3` | `Op::PushC` | `0` | Push constant from `consts[0]` (`10.0`) |
| `4` | `Op::Mul` | `0` | Pop two items, multiply vector by `10.0`, push result |
| `5` | `Op::Add` | `0` | Pop two items, add vectors, push result |
| `6` | `Op::EndProg` | `0` | Termination sentinel |

Constant table: `consts = [10.0]`.

### Step 8: Multi-threading & GIL Release
* In `fun/query.hpp`:
  * Python GIL is released: `py::gil_scoped_release release`.
  * For $n = 4$ ($< 8192$), OpenMP executes on the calling thread directly without spawning worker thread pools.
  * Calls `prog->eval(4, result_ptr, pointers_to_a_and_b)`.

### Step 9: Vectorized VM Execution (Computed Goto Dispatch)
1. Thread-local scratch stack memory is allocated: `sp_storage` sized for $256 \times 4$ elements.
2. Direct dispatch jumps to `op_loadvar`:
   * Stack pointer `sp[0]` points to the raw input array `a`: `[4.0, 9.0, 16.0, 25.0]`.
3. Dispatches to `op_call` (`Builtin::Sqrt`):
   * Runs vectorized loop `#pragma omp simd` over $n=4$:
     $$\text{dest}[i] = \sqrt{\text{in}[i]} \implies [2.0, 3.0, 4.0, 5.0]$$
   * Replaces top of stack `sp[0]` with `dest`.
4. Dispatches to `op_loadvar`:
   * Stack pointer `sp[1]` points to array `b`: `[1.0, 2.0, 3.0, 4.0]`.
5. Dispatches to `op_pushc`:
   * Fills scratch buffer with constant `10.0`: `[10.0, 10.0, 10.0, 10.0]`.
   * Stack pointer `sp[2]` points to this constant block.
6. Dispatches to `op_mul`:
   * Pops `sp[2]` and `sp[1]`.
   * Computes elementwise: `[1.0*10, 2.0*10, 3.0*10, 4.0*10]` $\rightarrow [10.0, 20.0, 30.0, 40.0]$.
   * Pushes result into `sp[1]`.
7. Dispatches to `op_add`:
   * Pops `sp[1]` ($[10.0, 20.0, 30.0, 40.0]$) and `sp[0]` ($[2.0, 3.0, 4.0, 5.0]$).
   * Runs vector add loop `#pragma omp simd`:
     $$[2.0 + 10.0, 3.0 + 20.0, 4.0 + 30.0, 5.0 + 40.0] = [12.0, 23.0, 34.0, 45.0]$$
   * Stores result in `sp[0]`.
8. Dispatches to `op_end`:
   * Copies `sp[0]` to `result_ptr`: `std::copy_n(*(sp - 1), n, out)`.

### Step 10: Array Packaging & Return to Python
* Control returns to Python.
* `_colss.query` returns a `np.ndarray` wrapping `result_ptr`.
* Python checks if the original input had higher dimensions (e.g., $(2, 2)$). If so, it invokes `res.reshape(shape)`.
* Final NumPy array `array([12., 23., 34., 45.])` is returned to the user.
