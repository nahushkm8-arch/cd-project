// RegVM: an accumulator machine with registers, 20 opcodes.
// An ordinary switch-based interpreter loop.  The only additions for the
// specialiser are the three update_context(pc) calls and the use of
// read_reg/write_reg for the registers (lowered to loads and stores on `regs`
// when registers are not virtualised).
const HALT = 0;   const LOADI = 1;  const LOAD = 2;   const STORE = 3;
const ADD = 4;    const SUB = 5;    const MUL = 6;    const DIV = 7;
const MOD = 8;    const LT = 9;     const LE = 10;    const GT = 11;
const GE = 12;    const EQ = 13;    const NE = 14;    const JMP = 15;
const JZ = 16;    const PRINT = 17; const NEG = 18;   const NOT = 19;

func interp(code, regs, a0, a1) {
    var pc = 0;  var acc = 0;  var op = 0;  var arg = 0;
    write_reg(0, a0);  write_reg(1, a1);          // guest arguments
    update_context(pc);
    while (1) {
        op = code[pc];  arg = code[pc + 1];  pc = pc + 2;
        switch (op) {
            case HALT:  { return acc; }
            case LOADI: { acc = arg; }
            case LOAD:  { acc = read_reg(arg); }
            case STORE: { write_reg(arg, acc); }
            case ADD:   { acc = acc + read_reg(arg); }
            case SUB:   { acc = acc - read_reg(arg); }
            case MUL:   { acc = acc * read_reg(arg); }
            case DIV:   { acc = acc / read_reg(arg); }
            case MOD:   { acc = acc % read_reg(arg); }
            case LT:    { acc = acc < read_reg(arg); }
            case LE:    { acc = acc <= read_reg(arg); }
            case GT:    { acc = acc > read_reg(arg); }
            case GE:    { acc = acc >= read_reg(arg); }
            case EQ:    { acc = acc == read_reg(arg); }
            case NE:    { acc = acc != read_reg(arg); }
            case JMP:   { pc = arg; }
            case JZ:    { if (acc == 0) { pc = arg; update_context(pc); continue; } }
            case PRINT: { print(acc); }
            case NEG:   { acc = -acc; }
            case NOT:   { acc = !acc; }
            default:    { return -1; }
        }
        update_context(pc);
    }
}
