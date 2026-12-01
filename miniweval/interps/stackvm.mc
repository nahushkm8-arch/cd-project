// StackVM: a stack machine, 20 opcodes.  Guest variables live in registers
// 0..63 and the operand stack in registers STACK + sp.  Because sp is a
// constant in every context, the specialiser lifts the operand stack into SSA
// values with the same virtual-register mechanism.
const HALT = 0;   const PUSH = 1;   const LOAD = 2;   const STORE = 3;
const ADD = 4;    const SUB = 5;    const MUL = 6;    const DIV = 7;
const MOD = 8;    const LT = 9;     const LE = 10;    const GT = 11;
const GE = 12;    const EQ = 13;    const NE = 14;    const JMP = 15;
const JZ = 16;    const PRINT = 17; const NEG = 18;   const NOT = 19;
const STACK = 64;

func interp(code, regs, a0, a1) {
    var pc = 0;  var sp = 0;  var op = 0;  var arg = 0;  var a = 0;  var b = 0;
    write_reg(0, a0);  write_reg(1, a1);          // guest arguments
    update_context(pc);
    while (1) {
        op = code[pc];  arg = code[pc + 1];  pc = pc + 2;
        if (op >= ADD && op <= NE) {               // binary operators
            sp = sp - 1;
            b = read_reg(STACK + sp);
            a = read_reg(STACK + sp - 1);
            switch (op) {
                case ADD: { a = a + b; }
                case SUB: { a = a - b; }
                case MUL: { a = a * b; }
                case DIV: { a = a / b; }
                case MOD: { a = a % b; }
                case LT:  { a = a < b; }
                case LE:  { a = a <= b; }
                case GT:  { a = a > b; }
                case GE:  { a = a >= b; }
                case EQ:  { a = a == b; }
                case NE:  { a = a != b; }
            }
            write_reg(STACK + sp - 1, a);
        } else {
            switch (op) {
                case HALT:  { return read_reg(STACK + sp - 1); }
                case PUSH:  { write_reg(STACK + sp, arg);  sp = sp + 1; }
                case LOAD:  { write_reg(STACK + sp, read_reg(arg));  sp = sp + 1; }
                case STORE: { sp = sp - 1;  write_reg(arg, read_reg(STACK + sp)); }
                case JMP:   { pc = arg; }
                case JZ:    {
                    sp = sp - 1;
                    if (read_reg(STACK + sp) == 0) { pc = arg; update_context(pc); continue; }
                }
                case PRINT: { sp = sp - 1;  print(read_reg(STACK + sp)); }
                case NEG:   { write_reg(STACK + sp - 1, -read_reg(STACK + sp - 1)); }
                case NOT:   { write_reg(STACK + sp - 1, !read_reg(STACK + sp - 1)); }
                default:    { return -1; }
            }
        }
        update_context(pc);
    }
}
