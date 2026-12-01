# miniweval — deriving a compiler from an interpreter

A from-scratch Python implementation of the **weval** transform from
C. Fallin and M. Bernstein, *"Partial Evaluation, Whole-Program Compilation"*,
PLDI 2025 ([doi:10.1145/3729259](https://doi.org/10.1145/3729259),
[arXiv:2411.10559](https://arxiv.org/abs/2411.10559)).
This is the coding part of the Compiler Design (CS71) literature review and coding project.

A partial evaluator specialises an ordinary bytecode interpreter on a constant
bytecode program. This is the **first Futamura projection**:

```
residual        =  specialise(interpreter, bytecode)
residual(input) == interpreter(bytecode, input)      for every input
```

The compiler is never written by hand. It is *derived* from the interpreter.

Pure Python 3 (3.9+), standard library only, no dependencies.

## Quick start

```bash
python3 -m miniweval serve                      # interactive web demo at http://localhost:8000
python3 -m miniweval compare examples/sum.mc 100 # the four configurations side by side
python3 -m unittest discover -s tests -v        # the 24 tests (about 40 s)
```

## The web demo (for presenting)

`python3 -m miniweval serve` opens a local web app with three tabs:

* **Live demo.** Edit a guest program (or pick one of the six examples), choose
  RegVM or StackVM, and press *Compile & run*. You see:
  * the pipeline (source → bytecode → interpreter SSA → weval → residual code → Python);
  * the executed-instruction counts of `interp`, `weval`, `weval+regs` and `direct`, with a check that all four agree;
  * the specialiser statistics (contexts, specialised blocks, folded loads and branches, resolved register accesses);
  * interactive control-flow graphs of the interpreter, the raw specialised code and the cleaned residual code. You can pan and zoom them, and back edges (guest loops) are drawn in blue;
  * the residual IR, the compiled Python and the directly compiled reference;
  * a context ablation that shows the context is only a hint.
* **Benchmarks.** All result tables and a log-scale chart, loaded from `docs/results.json`.
* **How it works.** A short explanation of the algorithm and where each part lives in the code.

## Command line

```bash
python3 -m miniweval compare  examples/sum.mc 100             # four modes side by side
python3 -m miniweval bytecode examples/sum.mc --vm reg        # guest bytecode
python3 -m miniweval ir       examples/sum.mc --mode weval+regs   # residual code (report Listing 3)
python3 -m miniweval ir       examples/sum.mc --raw           # before clean-up
python3 -m miniweval ir       --interp --vm reg               # the interpreter itself
python3 -m miniweval py       examples/sum.mc                 # compiled code as Python (Listing 4)
python3 -m miniweval run      examples/gcd.mc 300 360 --mode weval --context none
python3 -m miniweval dot      examples/sum.mc | dot -Tsvg > sum.svg   # Graphviz CFG
python3 -m miniweval bench    --json docs/results.json        # every results table (~1 min)
python3 -m miniweval fuzz     -n 120 --seed 2026              # differential test
```

## Layout

| Module | Role |
|---|---|
| `miniweval/minc.py` | Lexer and recursive-descent parser for MinC (precedence climbing for expressions) |
| `miniweval/lower.py` | Syntax tree to SSA IR; every variable is a block parameter (block-local SSA), pruned later |
| `miniweval/ir.py` | Values, instructions, blocks with parameters, printer, dominance verifier, Graphviz/JSON export |
| `miniweval/irvm.py` | Reference executor for the IR with the instruction counter |
| `miniweval/opt.py` | Constant and branch folding, trivial-phi removal, DCE, jump threading, block merging, peephole |
| `miniweval/weval.py` | **The partial evaluator**: lattice, (context, block) worklist, analysis and emission passes, virtual registers |
| `miniweval/guest.py` | Bytecode compilers for the register and the stack machine, disassembler, reference evaluator |
| `miniweval/pybackend.py` | IR to Python source (block-dispatch loop; any control-flow graph) |
| `miniweval/driver.py`, `bench.py`, `fuzz.py`, `__main__.py` | Pipeline, measurements, random programs, command line |
| `miniweval/interps/regvm.mc`, `stackvm.mc` | The two interpreters, written in MinC, 20 opcodes each |
| `miniweval/web/` | The web demo (server and a single HTML page) |
| `examples/*.mc` | The six benchmark guest programs |
| `tests/` | 24 tests: front end, middle end, specialisation, back end, fuzzing |

## How the transform works

1. **The interpreter is ordinary code** (`interps/regvm.mc`): a `while (1) { op = code[pc]; ... switch (op) ... }` loop.
   The only annotations are three `update_context(pc)` calls and `read_reg` / `write_reg` for registers.
2. **Lowering** produces block-local SSA with block parameters instead of phi nodes.
3. **weval** runs context-sensitive constant propagation over *(context, block)* pairs.
   The abstract values are `Const(k) | Mem(j) | RT`, and the context is the program counter.
   Every bytecode position gets its own copy of the handler it needs: the opcode fetch folds (the
   bytecode is constant memory), the `switch` folds to a jump, and guest backward jumps reuse the
   existing pair, so guest loops become real loops.
4. **Virtualised registers**: `read_reg`/`write_reg` with a constant index are tracked as SSA values,
   so the registers (and the stack machine's operand stack, addressed as `STACK + sp`) vanish from memory.
5. **Clean-up passes** and the **Python back end** produce the final code.

For `sum.mc` the residual code is exactly a compiled loop:

```
$ python3 -m miniweval ir examples/sum.mc
func compiled(%code0, %regs1, %a02, %a13) {
b0(%code0, %regs1, %a02, %a13):
    %c68 = const 1
    %c71 = const 0
    br b17(%c71, %c68)
b17(%reg1_65, %reg2_66):
    %t116 = le %reg2_66, %a02
    br_if %t116, b45(), b42()
b42():
    print %reg1_65
    ret %reg1_65
b45():
    %t281 = add %reg1_65, %reg2_66
    %c448 = const 1
    %t449 = add %reg2_66, %c448
    br b17(%t281, %t449)
}

; 21 contexts, 82 specialised blocks, 40 loads folded, 40 branches folded,
; 15 register accesses resolved; size raw 87 -> 8
```

Registers 1 and 2 (the guest variables `s` and `i`) have become the parameters of the loop block.
No load, store or switch is left: the interpreter is gone.

## Results

Measured with `python3 -m miniweval bench` (full text: [`docs/results.txt`](docs/results.txt),
data: [`docs/results.json`](docs/results.json)). Instruction counts are deterministic; wall-clock
times depend on the machine.

| | RegVM | StackVM |
|---|---|---|
| Specialisation alone (geomean, fewer executed instructions) | **7.01x** | **7.36x** |
| + virtualised registers (geomean) | **21.80x** (17.8x – 31.9x) | **46.55x** (38.0x – 67.5x) |
| weval+regs vs direct compiler (geomean) | +3.4% (equal for 4 of 6) | +3.4% (equal for 4 of 6) |
| Wall-clock speed-up, Python back end (geomean) | 27.9x | 60.7x |

* For `sum` the specialiser visits **21 contexts**, folds **40 bytecode loads and 40 branches**,
  resolves **15 register accesses**, and reduces the residual code from 87 to **8** instructions.
* **Context ablation:** without `update_context` the residual code executes as many instructions as
  the interpreter (within 1%). With the conditional jump sharing the common back edge it is slightly
  *slower* than the interpreter. Every variant still gives correct results.
* **Random programs:** 120 programs, 240 inputs, **1,440 comparisons, 0 mismatches**.
* Once their state is virtualised, the stack machine and the register machine give **identical**
  residual code cost.
* The two remaining differences from `direct` (`primes`, `poly`) come from the bytecode, not from the
  specialiser. Partial evaluation removes the interpreter; it does not re-optimise the guest program.
  For example, `&&` is encoded with arithmetic opcodes.

## Differences from the paper

* Analysis and emission are two passes (fixpoint first, then one emission). The paper does them in one pass with re-emission.
* SSA repair (the minimal cut) is avoided: the input is block-local SSA, and the clean-up passes remove the extra parameters afterwards.
* The conditional jump uses its own back edge instead of `specialized_value`, which is not implemented.
* `read_reg`/`write_reg` polyfills are a front-end switch, so one interpreter source serves all configurations.
* The operand stack reuses the register mechanism (sp is constant in every context).
* Own IR and Python back end instead of WebAssembly. Integers are unbounded, and `/` and `%` round toward minus infinity (Python semantics).
