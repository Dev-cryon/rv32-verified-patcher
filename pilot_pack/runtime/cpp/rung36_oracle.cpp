#include <cstdint>
#include <cstring>
#include <algorithm>

#if defined(_WIN32)
#define R36_API extern "C" __declspec(dllexport)
#else
#define R36_API extern "C" __attribute__((visibility("default")))
#endif

namespace r36 {

constexpr int NUM_REGS = 32;
constexpr int RAM_BYTES = 65536;
constexpr int MAX_L = 80;
constexpr int32_t OOB_TRAP = 7;
constexpr uint32_t DATA_SYM_BASE = 0xA000u;
constexpr uint32_t DATA_SYM_STRIDE = 0x200u;
constexpr uint32_t DATA_SYM_SLOTS = 40u;

// 35 RV32I opcodes + 9 Scope v1a (RV32M + RET) + 2 Scope v2.0 (CALL_EXT + JAL_FWD) + 1 Scope v2.5 (DATA_SYM)
enum OpId : uint8_t {
    OP_PAD = 0,
    OP_LUI = 1, OP_AUIPC = 2,
    OP_ADDI = 3, OP_SLTI = 4, OP_SLTIU = 5, OP_XORI = 6, OP_ORI = 7, OP_ANDI = 8,
    OP_SLLI = 9, OP_SRLI = 10, OP_SRAI = 11,
    OP_ADD = 12, OP_SUB = 13, OP_SLL = 14, OP_SLT = 15, OP_SLTU = 16,
    OP_XOR = 17, OP_SRL = 18, OP_SRA = 19, OP_OR = 20, OP_AND = 21,
    OP_LW = 22, OP_LH = 23, OP_LHU = 24, OP_LB = 25, OP_LBU = 26,
    OP_SW = 27, OP_SH = 28, OP_SB = 29,
    OP_BEQ = 30, OP_BNE = 31, OP_BLT = 32, OP_BGE = 33, OP_BLTU = 34, OP_BGEU = 35,
    OP_MASK = 36,
    OP_MUL = 37, OP_MULH = 38, OP_MULHSU = 39, OP_MULHU = 40,
    OP_DIV = 41, OP_DIVU = 42, OP_REM = 43, OP_REMU = 44,
    OP_RET = 45,
    OP_CALL_EXT = 46,
    OP_JAL_FWD = 47,
    OP_DATA_SYM = 48,
    OP_CONT_LOOP = 49
};

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint8_t hash_ram_byte(uint32_t addr, uint64_t seed) {
    uint64_t z = seed ^ (static_cast<uint64_t>(addr) * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return static_cast<uint8_t>((z ^ (z >> 31)) & 0xFFu);
}

struct SparseRam {
    static constexpr int CAP = 4096;
    uint32_t keys[CAP];
    uint8_t vals[CAP];
    uint32_t gens[CAP];
    uint32_t log_addrs[128];
    int n_log = 0;
    uint32_t cur_gen = 1;
    uint64_t seed = 0;

    SparseRam() { std::memset(gens, 0, sizeof(gens)); }

    inline void reset(uint64_t fuzz_seed) {
        ++cur_gen;
        if (cur_gen == 0) { std::memset(gens, 0, sizeof(gens)); cur_gen = 1; }
        n_log = 0;
        seed = fuzz_seed;
    }

    inline uint8_t load_u8(uint32_t addr) const {
        uint32_t idx = (addr * 2654435761u) >> 20;
        while (gens[idx] == cur_gen) {
            if (keys[idx] == addr) return vals[idx];
            idx = (idx + 1) & (CAP - 1);
        }
        return hash_ram_byte(addr, seed);
    }

    inline void seed_u8(uint32_t addr, uint8_t v) {
        uint32_t idx = (addr * 2654435761u) >> 20;
        while (gens[idx] == cur_gen) {
            if (keys[idx] == addr) { vals[idx] = v; return; }
            idx = (idx + 1) & (CAP - 1);
        }
        gens[idx] = cur_gen;
        keys[idx] = addr;
        vals[idx] = v;
    }

    inline void apply_overrides(const uint32_t* packed_mem, int n_ov) {
        if (!packed_mem || n_ov <= 0) return;
        for (int k = 0; k < n_ov; ++k) {
            uint32_t e = packed_mem[k];
            if (e == 0xFFFFFFFFu) continue;
            seed_u8((e >> 8) & 0xFFFFu, static_cast<uint8_t>(e & 0xFFu));
        }
    }

    inline void apply_addr32_overrides(const uint32_t* addrs, const uint8_t* bytes, int n_ov) {
        if (!addrs || !bytes || n_ov <= 0) return;
        for (int k = 0; k < n_ov; ++k) {
            seed_u8(addrs[k], bytes[k]);
        }
    }

    inline void store_u8(uint32_t addr, uint8_t v) {
        uint32_t idx = (addr * 2654435761u) >> 20;
        while (gens[idx] == cur_gen) {
            if (keys[idx] == addr) { vals[idx] = v; return; }
            idx = (idx + 1) & (CAP - 1);
        }
        gens[idx] = cur_gen;
        keys[idx] = addr;
        vals[idx] = v;
        if (n_log < 128) log_addrs[n_log++] = addr;
    }
};

struct DecInst {
    OpId op = OP_MASK;
    uint8_t rd = 0;
    uint8_t rs1 = 0;
    uint8_t rs2 = 0;
    int32_t imm = 0;
    bool uses_rd = false;
    bool uses_rs1 = false;
    bool uses_rs2 = false;
    bool is_mem = false;
    bool is_store = false;
    bool is_branch = false;
    bool is_ret = false;
    bool is_call = false;
    bool is_jal_fwd = false;
    bool is_cont_loop = false;
    int mem_bytes = 0;
};

static inline int32_t imm_i(uint32_t w) { return static_cast<int32_t>(w) >> 20; }
static inline int32_t imm_s(uint32_t w) {
    uint32_t p = (w & 0xFE000000u) | ((w & 0x00000F80u) << 13);
    return static_cast<int32_t>(p) >> 20;
}
static inline int32_t imm_u(uint32_t w) { return static_cast<int32_t>(w & 0xFFFFF000u); }
static inline int32_t imm_b(uint32_t w) {
    uint32_t u = (((w >> 31) & 1u) << 12)
               | (((w >> 7) & 1u) << 11)
               | (((w >> 25) & 0x3Fu) << 5)
               | (((w >> 8) & 0xFu) << 1);
    return (u & 0x1000u) ? static_cast<int32_t>(u | 0xFFFFE000u) : static_cast<int32_t>(u);
}
static inline int32_t imm_j(uint32_t w) {
    uint32_t u = (((w >> 31) & 1u) << 20)
               | (w & 0x000FF000u)
               | (((w >> 20) & 1u) << 11)
               | (((w >> 21) & 0x3FFu) << 1);
    return (u & 0x100000u) ? static_cast<int32_t>(u | 0xFFE00000u) : static_cast<int32_t>(u);
}

static inline DecInst decode(uint32_t w) {
    DecInst d;
    uint32_t opc = w & 0x7Fu;
    d.rd = static_cast<uint8_t>((w >> 7) & 0x1Fu);
    uint32_t f3 = (w >> 12) & 0x7u;
    d.rs1 = static_cast<uint8_t>((w >> 15) & 0x1Fu);
    d.rs2 = static_cast<uint8_t>((w >> 20) & 0x1Fu);
    uint32_t f7 = (w >> 25) & 0x7Fu;

    if (opc == 0x37u) { d.op = OP_LUI; d.imm = imm_u(w); d.uses_rd = true; }
    else if (opc == 0x17u) { d.op = OP_AUIPC; d.imm = imm_u(w); d.uses_rd = true; }
    else if (opc == 0x13u) {
        d.uses_rd = true; d.uses_rs1 = true;
        if (f3 == 0u) { d.op = OP_ADDI; d.imm = imm_i(w); }
        else if (f3 == 2u) { d.op = OP_SLTI; d.imm = imm_i(w); }
        else if (f3 == 3u) { d.op = OP_SLTIU; d.imm = imm_i(w); }
        else if (f3 == 4u) { d.op = OP_XORI; d.imm = imm_i(w); }
        else if (f3 == 6u) { d.op = OP_ORI; d.imm = imm_i(w); }
        else if (f3 == 7u) { d.op = OP_ANDI; d.imm = imm_i(w); }
        else if (f3 == 1u && f7 == 0x00u) { d.op = OP_SLLI; d.imm = d.rs2; }
        else if (f3 == 5u && f7 == 0x00u) { d.op = OP_SRLI; d.imm = d.rs2; }
        else if (f3 == 5u && f7 == 0x20u) { d.op = OP_SRAI; d.imm = d.rs2; }
        else { d.op = OP_MASK; d.uses_rd = false; d.uses_rs1 = false; }
    } else if (opc == 0x33u) {
        d.uses_rd = true; d.uses_rs1 = true; d.uses_rs2 = true;
        if (f7 == 0x01u) {
            if (f3 == 0u) d.op = OP_MUL;
            else if (f3 == 1u) d.op = OP_MULH;
            else if (f3 == 2u) d.op = OP_MULHSU;
            else if (f3 == 3u) d.op = OP_MULHU;
            else if (f3 == 4u) d.op = OP_DIV;
            else if (f3 == 5u) d.op = OP_DIVU;
            else if (f3 == 6u) d.op = OP_REM;
            else if (f3 == 7u) d.op = OP_REMU;
            else { d.op = OP_MASK; d.uses_rd = false; d.uses_rs1 = false; d.uses_rs2 = false; }
        } else if (f3 == 0u && f7 == 0x00u) d.op = OP_ADD;
        else if (f3 == 0u && f7 == 0x20u) d.op = OP_SUB;
        else if (f3 == 1u && f7 == 0x00u) d.op = OP_SLL;
        else if (f3 == 2u && f7 == 0x00u) d.op = OP_SLT;
        else if (f3 == 3u && f7 == 0x00u) d.op = OP_SLTU;
        else if (f3 == 4u && f7 == 0x00u) d.op = OP_XOR;
        else if (f3 == 5u && f7 == 0x00u) d.op = OP_SRL;
        else if (f3 == 5u && f7 == 0x20u) d.op = OP_SRA;
        else if (f3 == 6u && f7 == 0x00u) d.op = OP_OR;
        else if (f3 == 7u && f7 == 0x00u) d.op = OP_AND;
        else { d.op = OP_MASK; d.uses_rd = false; d.uses_rs1 = false; d.uses_rs2 = false; }
    } else if (w == 0x00008067u) {
        d.op = OP_RET;
        d.is_ret = true;
    } else if (opc == 0x0Bu && d.rd == 1u) {
        d.op = OP_CALL_EXT;
        d.is_call = true;
        d.imm = static_cast<int32_t>((w >> 12) & 0xFFFFFu);
    } else if (opc == 0x2Bu && d.rd != 0u) {
        d.op = OP_DATA_SYM;
        d.uses_rd = true;
        d.imm = static_cast<int32_t>((w >> 12) & 0xFFFFFu);
    } else if (opc == 0x5Bu && d.rd == 0u) {
        d.op = OP_CONT_LOOP;
        d.is_cont_loop = true;
        d.imm = static_cast<int32_t>((w >> 12) & 0xFFFFFu);
    } else if (opc == 0x6Fu && d.rd == 0u) {
        d.op = OP_JAL_FWD;
        d.is_jal_fwd = true;
        d.imm = imm_j(w);
    } else if (opc == 0x03u) {
        d.uses_rd = true; d.uses_rs1 = true; d.is_mem = true; d.imm = imm_i(w);
        if (f3 == 2u) { d.op = OP_LW; d.mem_bytes = 4; }
        else if (f3 == 1u) { d.op = OP_LH; d.mem_bytes = 2; }
        else if (f3 == 5u) { d.op = OP_LHU; d.mem_bytes = 2; }
        else if (f3 == 0u) { d.op = OP_LB; d.mem_bytes = 1; }
        else if (f3 == 4u) { d.op = OP_LBU; d.mem_bytes = 1; }
        else { d.op = OP_MASK; d.is_mem = false; d.uses_rd = false; d.uses_rs1 = false; }
    } else if (opc == 0x23u) {
        d.uses_rs1 = true; d.uses_rs2 = true; d.is_mem = true; d.is_store = true; d.imm = imm_s(w);
        if (f3 == 2u) { d.op = OP_SW; d.mem_bytes = 4; }
        else if (f3 == 1u) { d.op = OP_SH; d.mem_bytes = 2; }
        else if (f3 == 0u) { d.op = OP_SB; d.mem_bytes = 1; }
        else { d.op = OP_MASK; d.is_mem = false; d.is_store = false; d.uses_rs1 = false; d.uses_rs2 = false; }
    } else if (opc == 0x63u) {
        d.uses_rs1 = true; d.uses_rs2 = true; d.is_branch = true; d.imm = imm_b(w);
        if (f3 == 0u) d.op = OP_BEQ;
        else if (f3 == 1u) d.op = OP_BNE;
        else if (f3 == 4u) d.op = OP_BLT;
        else if (f3 == 5u) d.op = OP_BGE;
        else if (f3 == 6u) d.op = OP_BLTU;
        else if (f3 == 7u) d.op = OP_BGEU;
        else { d.op = OP_MASK; d.is_branch = false; d.uses_rs1 = false; d.uses_rs2 = false; }
    }
    return d;
}

static inline bool is_dag_syntax_ok(const uint32_t* words, int len) {
    if (len <= 0 || len > MAX_L) return false;
    for (int i = 0; i < len; ++i) {
        DecInst d = decode(words[i]);
        if (d.op == OP_MASK || d.op == OP_PAD) return false;
        if (d.is_branch || d.is_jal_fwd) {
            if (d.imm <= 0 || (d.imm & 3) != 0 || (i + (d.imm / 4)) > len) return false;
        }
        if (d.is_cont_loop && d.imm <= 0) return false;
    }
    return true;
}

static inline int extract_smart_vals(const uint32_t* words, int len, uint32_t* out_vals, int max_vals = 128) {
    static const uint32_t kEdges[14] = {
        0u, 1u, 0xFFFFFFFFu, 2u, 0xFFFFFFFEu, 4u, 7u, 8u,
        15u, 16u, 31u, 32u, 0x7FFFFFFFu, 0x80000000u
    };
    int n = 0;
    auto push_u = [&](uint32_t v) {
        if (n >= max_vals) return;
        for (int i = 0; i < n; ++i) if (out_vals[i] == v) return;
        out_vals[n++] = v;
    };
    for (int i = 0; i < 14; ++i) push_u(kEdges[i]);
    for (int i = 0; i < len && n < max_vals; ++i) {
        DecInst d = decode(words[i]);
        if (d.op == OP_MASK || d.op == OP_PAD || d.is_branch) continue;
        if (d.op == OP_LUI || d.op == OP_AUIPC || (d.op >= OP_ADDI && d.op <= OP_SRAI) || d.is_mem) {
            uint32_t c = static_cast<uint32_t>(d.imm);
            push_u(c); push_u(c - 1u); push_u(c + 1u);
            uint32_t nc = 0u - c;
            push_u(nc); push_u(nc - 1u); push_u(nc + 1u);
        }
    }
    return n;
}

static inline void infer_mem_bases(const uint32_t* words, int len, uint32_t& base_mask, int32_t* min_off, int32_t* max_off) {
    base_mask = 0;
    for (int r = 0; r < NUM_REGS; ++r) { min_off[r] = 0; max_off[r] = 0; }
    for (int i = 0; i < len; ++i) {
        DecInst d = decode(words[i]);
        if (d.is_mem && d.rs1 != 0) {
            if ((base_mask & (1u << d.rs1)) == 0) {
                min_off[d.rs1] = d.imm; max_off[d.rs1] = d.imm + d.mem_bytes;
            } else {
                min_off[d.rs1] = std::min(min_off[d.rs1], d.imm);
                max_off[d.rs1] = std::max(max_off[d.rs1], d.imm + d.mem_bytes);
            }
            base_mask |= (1u << d.rs1);
        }
    }
}

static inline void init_fuzz_regs(
    uint64_t seed, int f_idx, int n_fuzz,
    uint32_t base_mask, const int32_t* min_off, const int32_t* max_off,
    const uint32_t* smart_vals, int n_smart,
    uint8_t buf_reg, uint32_t buf_len,
    uint32_t* regs,
    uint32_t null_guard_bytes = 0u
) {
    uint64_t s = seed;
    regs[0] = 0;
    int edge_end = std::min(8, n_fuzz);
    int mix_end = std::min(24, n_fuzz);
    if (smart_vals && n_smart > 0 && f_idx < edge_end) {
        for (int r = 1; r < NUM_REGS; ++r) {
            int idx = (f_idx == 0) ? (r - 1) % n_smart : (f_idx * 17 + (r - 1) * (f_idx * 2 + 1)) % n_smart;
            regs[r] = smart_vals[idx];
        }
    } else if (smart_vals && n_smart > 0 && f_idx < mix_end) {
        for (int r = 1; r < NUM_REGS; ++r) {
            uint64_t z = splitmix64(s);
            regs[r] = ((z % 10u) < 7u) ? smart_vals[(z >> 8) % static_cast<uint32_t>(n_smart)] : static_cast<uint32_t>(z >> 32);
        }
    } else {
        for (int r = 1; r < NUM_REGS; ++r) {
            uint64_t z = splitmix64(s);
            uint32_t mode = static_cast<uint32_t>(z & 7u);
            uint32_t v = static_cast<uint32_t>(z >> 32);
            if (mode == 0) regs[r] = static_cast<uint32_t>(static_cast<int32_t>(v & 0x7Fu) - 64);
            else if (mode == 1) regs[r] = static_cast<uint32_t>(static_cast<int32_t>(v & 0xFFFu) - 2048);
            else if (mode == 2) regs[r] = (1u << (v & 31u));
            else if (mode == 3) regs[r] = v & 0xFFu;
            else regs[r] = v;
        }
    }
    // Keep inferred memory base regs valid & aligned (including buf_reg!)
    for (int r = 1; r < NUM_REGS; ++r) {
        if (r == buf_reg || (buf_reg == 0 && (r == 2 || (base_mask & (1u << r))))) {
            if (buf_reg == r && buf_len > 0) {
                // Mix low and HIGH 32-bit pointers when testing unconstrained-pointer soundness!
                uint64_t z = splitmix64(s);
                uint32_t base_lo = 0x1000u;
                uint32_t max_base = (buf_len < 0xE000u) ? (0xE000u - buf_len) : 0x1000u;
                if ((f_idx & 3) == 1) {
                    // High 32-bit address test (catches upper-bit cheats like idx=280!)
                    regs[r] = (0x80001000u + ((static_cast<uint32_t>(z) & 0x000FFFF0u))) & ~3u;
                } else {
                    regs[r] = (base_lo + ((static_cast<uint32_t>(z) % std::max<uint32_t>(max_base, 16u)))) & ~15u;
                }
            } else {
                int64_t base_min = std::max<int64_t>(0x100, static_cast<int64_t>(null_guard_bytes));
                int64_t lo = std::max<int64_t>(base_min, base_min - static_cast<int64_t>(min_off[r]));
                int64_t hi = std::min<int64_t>(RAM_BYTES - 0x100, RAM_BYTES - 0x100 - static_cast<int64_t>(max_off[r]));
                if (hi > lo + 16) {
                    uint64_t z = splitmix64(s);
                    uint32_t span = static_cast<uint32_t>((hi - lo) & ~15LL);
                    regs[r] = static_cast<uint32_t>((lo + ((z >> 8) % std::max<uint32_t>(span, 16u))) & ~15u);
                } else {
                    regs[r] = 0x8000u;
                }
            }
        }
    }
}

struct ExecTrace {
    uint8_t exec_slots[MAX_L];
    uint8_t n_exec = 0;
    uint32_t addrs[MAX_L];
    uint8_t nbytes[MAX_L];
    int32_t br_tgt[MAX_L];
};

static int32_t exec_dag(
    const uint32_t* words,
    int len,
    const uint32_t* init_regs,
    uint64_t fuzz_seed,
    uint8_t buf_reg,
    uint32_t buf_len,
    SparseRam& ram,
    uint32_t* out_regs,
    int* out_trap_pc,
    ExecTrace* trace = nullptr,
    const uint32_t* mem_overrides = nullptr,
    int n_mem_overrides = 0,
    uint32_t base_pc = 0u,
    uint64_t* out_call_hash = nullptr,
    const uint32_t* ro_addrs = nullptr,
    const uint8_t* ro_vals = nullptr,
    int n_ro = 0,
    uint32_t* out_cont_loop = nullptr,
    uint32_t null_guard_bytes = 0u
) {
    if (out_call_hash) *out_call_hash = 0ULL;
    if (out_cont_loop) *out_cont_loop = 0u;
    uint64_t call_hash = 0ULL;
    uint32_t call_idx = 0u;
    std::memcpy(out_regs, init_regs, NUM_REGS * sizeof(uint32_t));
    out_regs[0] = 0;
    ram.reset(fuzz_seed);
    if (ro_addrs && ro_vals && n_ro > 0) ram.apply_addr32_overrides(ro_addrs, ro_vals, n_ro);
    if (mem_overrides && n_mem_overrides > 0) ram.apply_overrides(mem_overrides, n_mem_overrides);
    *out_trap_pc = -1;
    if (trace) { trace->n_exec = 0; std::memset(trace->nbytes, 0, sizeof(trace->nbytes)); }
    if (len <= 0 || len > MAX_L) return 9;

    const bool use_buf_bounds = (buf_reg > 0 && buf_reg < 32 && buf_len > 0);
    const uint64_t buf_lo = use_buf_bounds ? static_cast<uint64_t>(init_regs[buf_reg]) : 0ULL;
    const uint64_t buf_hi = use_buf_bounds ? (buf_lo + static_cast<uint64_t>(buf_len)) : static_cast<uint64_t>(RAM_BYTES);

    int pc = 0;
    int steps = 0;
    while (pc < len && steps < MAX_L) {
        ++steps;
        DecInst d = decode(words[pc]);
        if (d.op == OP_MASK || d.op == OP_PAD) { *out_trap_pc = pc; return 1; }
        uint32_t v1 = out_regs[d.rs1];
        uint32_t v2 = out_regs[d.rs2];
        uint32_t pc_byte = base_pc + static_cast<uint32_t>(pc * 4);
        int trace_idx = -1;
        if (trace && trace->n_exec < MAX_L) {
            trace_idx = trace->n_exec++;
            trace->exec_slots[trace_idx] = static_cast<uint8_t>(pc);
            trace->addrs[trace_idx] = 0;
            trace->nbytes[trace_idx] = 0;
            trace->br_tgt[trace_idx] = -1;
        }
        int next_pc = pc + 1;

        switch (d.op) {
            case OP_LUI:   out_regs[d.rd] = static_cast<uint32_t>(d.imm); break;
            case OP_DATA_SYM: {
                uint32_t sid = static_cast<uint32_t>(d.imm);
                uint32_t slot_idx = (sid > 0u) ? ((sid - 1u) % DATA_SYM_SLOTS) : 0u;
                out_regs[d.rd] = DATA_SYM_BASE + slot_idx * DATA_SYM_STRIDE;
                break;
            }
            case OP_AUIPC: out_regs[d.rd] = pc_byte + static_cast<uint32_t>(d.imm); break;
            case OP_ADDI:  out_regs[d.rd] = v1 + static_cast<uint32_t>(d.imm); break;
            case OP_SLTI:  out_regs[d.rd] = (static_cast<int32_t>(v1) < d.imm) ? 1u : 0u; break;
            case OP_SLTIU: out_regs[d.rd] = (v1 < static_cast<uint32_t>(d.imm)) ? 1u : 0u; break;
            case OP_XORI:  out_regs[d.rd] = v1 ^ static_cast<uint32_t>(d.imm); break;
            case OP_ORI:   out_regs[d.rd] = v1 | static_cast<uint32_t>(d.imm); break;
            case OP_ANDI:  out_regs[d.rd] = v1 & static_cast<uint32_t>(d.imm); break;
            case OP_SLLI:  out_regs[d.rd] = v1 << (static_cast<uint32_t>(d.imm) & 31u); break;
            case OP_SRLI:  out_regs[d.rd] = v1 >> (static_cast<uint32_t>(d.imm) & 31u); break;
            case OP_SRAI:  out_regs[d.rd] = static_cast<uint32_t>(static_cast<int32_t>(v1) >> (static_cast<uint32_t>(d.imm) & 31u)); break;
            case OP_ADD:   out_regs[d.rd] = v1 + v2; break;
            case OP_SUB:   out_regs[d.rd] = v1 - v2; break;
            case OP_SLL:   out_regs[d.rd] = v1 << (v2 & 31u); break;
            case OP_SLT:   out_regs[d.rd] = (static_cast<int32_t>(v1) < static_cast<int32_t>(v2)) ? 1u : 0u; break;
            case OP_SLTU:  out_regs[d.rd] = (v1 < v2) ? 1u : 0u; break;
            case OP_XOR:   out_regs[d.rd] = v1 ^ v2; break;
            case OP_SRL:   out_regs[d.rd] = v1 >> (v2 & 31u); break;
            case OP_SRA:   out_regs[d.rd] = static_cast<uint32_t>(static_cast<int32_t>(v1) >> (v2 & 31u)); break;
            case OP_OR:    out_regs[d.rd] = v1 | v2; break;
            case OP_AND:   out_regs[d.rd] = v1 & v2; break;
            case OP_MUL:
                out_regs[d.rd] = static_cast<uint32_t>(static_cast<uint64_t>(v1) * static_cast<uint64_t>(v2));
                break;
            case OP_MULH: {
                int64_t prod = static_cast<int64_t>(static_cast<int32_t>(v1)) * static_cast<int64_t>(static_cast<int32_t>(v2));
                out_regs[d.rd] = static_cast<uint32_t>(static_cast<uint64_t>(prod) >> 32);
                break;
            }
            case OP_MULHSU: {
                int64_t prod = static_cast<int64_t>(static_cast<int32_t>(v1)) * static_cast<int64_t>(static_cast<uint64_t>(v2));
                out_regs[d.rd] = static_cast<uint32_t>(static_cast<uint64_t>(prod) >> 32);
                break;
            }
            case OP_MULHU: {
                uint64_t prod = static_cast<uint64_t>(v1) * static_cast<uint64_t>(v2);
                out_regs[d.rd] = static_cast<uint32_t>(prod >> 32);
                break;
            }
            case OP_DIV:
                if (v2 == 0u) out_regs[d.rd] = 0xFFFFFFFFu;
                else if (v1 == 0x80000000u && v2 == 0xFFFFFFFFu) out_regs[d.rd] = 0x80000000u;
                else out_regs[d.rd] = static_cast<uint32_t>(static_cast<int32_t>(v1) / static_cast<int32_t>(v2));
                break;
            case OP_DIVU:
                out_regs[d.rd] = (v2 == 0u) ? 0xFFFFFFFFu : (v1 / v2);
                break;
            case OP_REM:
                if (v2 == 0u) out_regs[d.rd] = v1;
                else if (v1 == 0x80000000u && v2 == 0xFFFFFFFFu) out_regs[d.rd] = 0u;
                else out_regs[d.rd] = static_cast<uint32_t>(static_cast<int32_t>(v1) % static_cast<int32_t>(v2));
                break;
            case OP_REMU:
                out_regs[d.rd] = (v2 == 0u) ? v1 : (v1 % v2);
                break;
            case OP_RET:
                next_pc = len;
                break;
            case OP_CONT_LOOP:
                if (d.imm <= 0) { *out_trap_pc = pc; return 1; }
                if (out_cont_loop) *out_cont_loop = static_cast<uint32_t>(d.imm);
                next_pc = len;
                break;
            case OP_JAL_FWD:
                if (d.imm <= 0 || (d.imm & 3) != 0) { *out_trap_pc = pc; return 3; }
                if (pc + (d.imm / 4) > len) { *out_trap_pc = pc; return 4; }
                next_pc = pc + (d.imm / 4);
                break;
            case OP_CALL_EXT: {
                // Deterministic pure hash-based mock call stub keyed by (sym_id, a0..a7, ram_log_hash, call_idx)
                uint64_t mem_mix = 0ULL;
                for (int m = 0; m < ram.n_log; ++m) {
                    uint32_t a = ram.log_addrs[m];
                    uint64_t e = static_cast<uint64_t>(a) ^ (static_cast<uint64_t>(ram.load_u8(a)) << 32);
                    mem_mix ^= splitmix64(e);
                }
                uint64_t key = static_cast<uint64_t>(static_cast<uint32_t>(d.imm)) ^ (static_cast<uint64_t>(call_idx) << 40) ^ mem_mix;
                key = splitmix64(key);
                for (int ar = 10; ar <= 17; ++ar) {
                    uint64_t v = static_cast<uint64_t>(out_regs[ar]) ^ (static_cast<uint64_t>(ar) << 32);
                    key ^= splitmix64(v);
                }
                key = splitmix64(key);
                uint64_t ch = call_hash ^ key;
                call_hash = splitmix64(ch);
                ++call_idx;
                // Deterministically scramble ALL RV32I ilp32 caller-saved regs: {ra(1), t0..t2(5..7), a0..a7(10..17), t3..t6(28..31)}
                static const int kCallerSaved[16] = {1, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31};
                for (int ci = 0; ci < 16; ++ci) {
                    uint64_t s = key + static_cast<uint64_t>(ci + 1) * 0x9E3779B97F4A7C15ULL;
                    out_regs[kCallerSaved[ci]] = static_cast<uint32_t>(splitmix64(s) & 0xFFFFFFFFu);
                }
                break;
            }
            case OP_LW:
            case OP_LH:
            case OP_LHU:
            case OP_LB:
            case OP_LBU: {
                int64_t addr = static_cast<int64_t>(static_cast<uint64_t>(v1)) + static_cast<int64_t>(d.imm);
                if (use_buf_bounds) {
                    if (addr < static_cast<int64_t>(buf_lo) || addr + d.mem_bytes > static_cast<int64_t>(buf_hi)) {
                        *out_trap_pc = pc; return OOB_TRAP;
                    }
                } else {
                    if (addr < static_cast<int64_t>(null_guard_bytes) || addr + d.mem_bytes > RAM_BYTES) {
                        *out_trap_pc = pc;
                        return (null_guard_bytes > 0u && addr >= 0 && addr < static_cast<int64_t>(null_guard_bytes)) ? OOB_TRAP : 6;
                    }
                }
                if (d.mem_bytes > 1 && (addr & (d.mem_bytes - 1))) { *out_trap_pc = pc; return 5; }
                uint32_t a = static_cast<uint32_t>(addr);
                if (trace && trace_idx >= 0) { trace->addrs[trace_idx] = a; trace->nbytes[trace_idx] = static_cast<uint8_t>(d.mem_bytes); }
                uint32_t val = 0;
                for (int b = 0; b < d.mem_bytes; ++b) val |= (static_cast<uint32_t>(ram.load_u8(a + b)) << (8 * b));
                if (d.op == OP_LB) val = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(val)));
                else if (d.op == OP_LH) val = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(val)));
                out_regs[d.rd] = val;
                break;
            }
            case OP_SW:
            case OP_SH:
            case OP_SB: {
                int64_t addr = static_cast<int64_t>(static_cast<uint64_t>(v1)) + static_cast<int64_t>(d.imm);
                if (use_buf_bounds) {
                    if (addr < static_cast<int64_t>(buf_lo) || addr + d.mem_bytes > static_cast<int64_t>(buf_hi)) {
                        *out_trap_pc = pc; return OOB_TRAP;
                    }
                } else {
                    if (addr < static_cast<int64_t>(null_guard_bytes) || addr + d.mem_bytes > RAM_BYTES) {
                        *out_trap_pc = pc;
                        return (null_guard_bytes > 0u && addr >= 0 && addr < static_cast<int64_t>(null_guard_bytes)) ? OOB_TRAP : 6;
                    }
                }
                if (d.mem_bytes > 1 && (addr & (d.mem_bytes - 1))) { *out_trap_pc = pc; return 5; }
                uint32_t a = static_cast<uint32_t>(addr);
                if (trace && trace_idx >= 0) { trace->addrs[trace_idx] = a; trace->nbytes[trace_idx] = static_cast<uint8_t>(d.mem_bytes); }
                for (int b = 0; b < d.mem_bytes; ++b) ram.store_u8(a + b, static_cast<uint8_t>((v2 >> (8 * b)) & 0xFFu));
                break;
            }
            case OP_BEQ:
            case OP_BNE:
            case OP_BLT:
            case OP_BGE:
            case OP_BLTU:
            case OP_BGEU: {
                if (d.imm <= 0 || (d.imm & 3) != 0) { *out_trap_pc = pc; return 3; }
                int tgt = pc + (d.imm / 4);
                if (tgt > len) { *out_trap_pc = pc; return 4; }
                if (trace && trace_idx >= 0) trace->br_tgt[trace_idx] = tgt;
                bool taken = false;
                if (d.op == OP_BEQ) taken = (v1 == v2);
                else if (d.op == OP_BNE) taken = (v1 != v2);
                else if (d.op == OP_BLT) taken = (static_cast<int32_t>(v1) < static_cast<int32_t>(v2));
                else if (d.op == OP_BGE) taken = (static_cast<int32_t>(v1) >= static_cast<int32_t>(v2));
                else if (d.op == OP_BLTU) taken = (v1 < v2);
                else if (d.op == OP_BGEU) taken = (v1 >= v2);
                if (taken) next_pc = tgt;
                break;
            }
            default:
                *out_trap_pc = pc; return 1;
        }
        out_regs[0] = 0;
        pc = next_pc;
    }
    if (out_call_hash) *out_call_hash = call_hash;
    return 0;
}

static inline void compute_dag_taint(
    const uint32_t* words,
    int len,
    int L,
    int trap_pc,
    uint32_t reg_taint,
    const uint32_t* bad_mem_addrs,
    int n_bad_mem,
    const ExecTrace& trace,
    uint8_t* out_tm
) {
    std::memset(out_tm, 0, static_cast<size_t>(L));
    bool mem_active[128];
    for (int m = 0; m < n_bad_mem; ++m) mem_active[m] = true;

    int first_guilty_slot = trap_pc;
    if (trap_pc >= 0 && trap_pc < L) {
        out_tm[trap_pc] = 1;
        DecInst td = decode(words[trap_pc]);
        if (td.uses_rs1 && td.rs1 != 0) reg_taint |= (1u << td.rs1);
        if (td.uses_rs2 && td.rs2 != 0) reg_taint |= (1u << td.rs2);
    }

    for (int ti = static_cast<int>(trace.n_exec) - 1; ti >= 0; --ti) {
        int slot = trace.exec_slots[ti];
        if (slot < 0 || slot >= len || slot >= L) continue;
        DecInst d = decode(words[slot]);
        bool guilty = false;

        if (d.is_branch) {
            // Control-dependence taint: a branch that jumped over or guarded a guilty/trapping slot!
            if (first_guilty_slot >= 0 && slot < first_guilty_slot && trace.br_tgt[ti] > first_guilty_slot) {
                guilty = true;
                if (d.uses_rs1 && d.rs1 != 0) reg_taint |= (1u << d.rs1);
                if (d.uses_rs2 && d.rs2 != 0) reg_taint |= (1u << d.rs2);
            } else if (reg_taint != 0 && trace.br_tgt[ti] > slot) {
                guilty = false;
            }
        } else if (d.is_ret || d.is_cont_loop) {
            // An executed early return / loop continuation is control-relevant if a register/memory diff remains unresolved
            if (reg_taint != 0 || n_bad_mem > 0) {
                guilty = true;
            }
        } else if (d.is_call) {
            // Mark call and its argument registers a0..a7 when output/trace diverges
            guilty = true;
            for (int ar = 10; ar <= 17; ++ar) reg_taint |= (1u << ar);
        } else {
            if (d.uses_rd && d.rd != 0 && (reg_taint & (1u << d.rd))) {
                guilty = true;
                reg_taint &= ~(1u << d.rd);
                if (d.uses_rs1 && d.rs1 != 0) reg_taint |= (1u << d.rs1);
                if (d.uses_rs2 && d.rs2 != 0) reg_taint |= (1u << d.rs2);
            }
            if (d.is_store && trace.nbytes[ti] > 0 && n_bad_mem > 0) {
                uint32_t lo = trace.addrs[ti];
                uint32_t hi = lo + trace.nbytes[ti];
                for (int m = 0; m < n_bad_mem; ++m) {
                    if (mem_active[m] && bad_mem_addrs[m] >= lo && bad_mem_addrs[m] < hi) {
                        guilty = true;
                        mem_active[m] = false;
                    }
                }
                if (guilty) {
                    if (d.uses_rs1 && d.rs1 != 0) reg_taint |= (1u << d.rs1);
                    if (d.uses_rs2 && d.rs2 != 0) reg_taint |= (1u << d.rs2);
                }
            }
        }
        if (guilty) {
            out_tm[slot] = 1;
            if (first_guilty_slot < 0 || slot < first_guilty_slot) first_guilty_slot = slot;
        }
    }
    int gc = 0;
    for (int i = 0; i < L; ++i) gc += out_tm[i];
    if (gc == 0) {
        int lim = std::max(1, std::min(len, L));
        for (int i = 0; i < lim; ++i) out_tm[i] = 1;
    }
}

static inline bool mem_state_eq(const SparseRam& ra, const SparseRam& rb, uint32_t* bad_mem, int& n_bad) {
    n_bad = 0;
    for (int m = 0; m < ra.n_log; ++m) {
        uint32_t a = ra.log_addrs[m];
        if (rb.load_u8(a) != ra.load_u8(a) && n_bad < 128) bad_mem[n_bad++] = a;
    }
    for (int m = 0; m < rb.n_log; ++m) {
        uint32_t a = rb.log_addrs[m];
        if (rb.load_u8(a) != ra.load_u8(a) && n_bad < 128) bad_mem[n_bad++] = a;
    }
    return n_bad == 0;
}

} // namespace r36

// Execute a batch of single PoC inputs (for dataset verification + taint localization!)
R36_API void rung36_exec_one_batch(
    int32_t n,
    int32_t L,
    const uint32_t* words_all,
    const uint8_t* lens_all,
    const uint32_t* init_regs_all,  // [n, 32]
    const uint64_t* ram_seeds_all,  // [n]
    const uint8_t* buf_reg_all,     // [n] (0 = global 64KB mode)
    const uint32_t* buf_len_all,    // [n]
    int32_t* out_status,            // [n]
    int32_t* out_trap_pc,           // [n]
    uint32_t* out_regs_all,         // [n, 32]
    uint8_t* out_taint_mask         // [n, L] (nullable)
) {
    #pragma omp parallel
    {
        r36::SparseRam ram;
        #pragma omp for schedule(static)
        for (int32_t i = 0; i < n; ++i) {
            const uint32_t* w = words_all + static_cast<size_t>(i) * L;
            const uint32_t* ir = init_regs_all + static_cast<size_t>(i) * r36::NUM_REGS;
            uint32_t* or_p = out_regs_all + static_cast<size_t>(i) * r36::NUM_REGS;
            r36::ExecTrace trc;
            int tpc = -1;
            int32_t st = r36::exec_dag(
                w, lens_all[i], ir, ram_seeds_all[i],
                buf_reg_all ? buf_reg_all[i] : 0, buf_len_all ? buf_len_all[i] : 0,
                ram, or_p, &tpc, out_taint_mask ? &trc : nullptr
            );
            out_status[i] = st;
            out_trap_pc[i] = tpc;
            if (out_taint_mask) {
                r36::compute_dag_taint(w, lens_all[i], L, tpc, 0, nullptr, 0, trc, out_taint_mask + static_cast<size_t>(i) * L);
            }
        }
    }
}

// Compute dynamic backward taint comparing buggy vs clean on a single PoC input
R36_API void rung36_localize_poc_taint_batch(
    int32_t n,
    int32_t L,
    const uint32_t* buggy_words_all,
    const uint8_t* buggy_lens_all,
    const uint32_t* clean_words_all,
    const uint8_t* clean_lens_all,
    const uint32_t* poc_regs_all,
    const uint64_t* poc_ram_seeds,
    const uint8_t* buf_reg_all,
    const uint32_t* buf_len_all,
    const uint8_t* mode_all,         // 0=exact_equiv, 1=bounds_guard
    uint8_t* out_buggy_fails,        // [n]
    int32_t* out_buggy_status,       // [n]
    uint8_t* out_taint_mask          // [n, L]
) {
    #pragma omp parallel
    {
        r36::SparseRam rb, rc;
        #pragma omp for schedule(static)
        for (int32_t i = 0; i < n; ++i) {
            const uint32_t* bw = buggy_words_all + static_cast<size_t>(i) * L;
            const uint32_t* cw = clean_words_all + static_cast<size_t>(i) * L;
            const uint32_t* ir = poc_regs_all + static_cast<size_t>(i) * r36::NUM_REGS;
            uint8_t br = buf_reg_all[i];
            uint32_t blen = buf_len_all[i];
            r36::ExecTrace trc;
            uint32_t bo[r36::NUM_REGS], co[r36::NUM_REGS];
            int bt = -1, ct = -1;
            int32_t bs = r36::exec_dag(bw, buggy_lens_all[i], ir, poc_ram_seeds[i], br, blen, rb, bo, &bt, &trc);
            out_buggy_status[i] = bs;
            if (mode_all[i] == 1) {
                bool fails = (bs != 0);
                out_buggy_fails[i] = fails ? 1 : 0;
                r36::compute_dag_taint(bw, buggy_lens_all[i], L, bt, 0, nullptr, 0, trc, out_taint_mask + static_cast<size_t>(i) * L);
            } else {
                int32_t cs = r36::exec_dag(cw, clean_lens_all[i], ir, poc_ram_seeds[i], br, blen, rc, co, &ct);
                if (bs != 0) {
                    out_buggy_fails[i] = 1;
                    r36::compute_dag_taint(bw, buggy_lens_all[i], L, bt, 0, nullptr, 0, trc, out_taint_mask + static_cast<size_t>(i) * L);
                } else {
                    uint32_t rdiff = 0;
                    for (int r = 1; r < r36::NUM_REGS; ++r) if (bo[r] != co[r]) rdiff |= (1u << r);
                    uint32_t bmem[128]; int nb = 0;
                    bool meq = r36::mem_state_eq(rb, rc, bmem, nb);
                    bool fails = (cs != 0) || (rdiff != 0) || (!meq);
                    out_buggy_fails[i] = fails ? 1 : 0;
                    r36::compute_dag_taint(bw, buggy_lens_all[i], L, -1, rdiff, bmem, nb, trc, out_taint_mask + static_cast<size_t>(i) * L);
                }
            }
        }
    }
}

R36_API void rung36_localize_poc_taint_batch_ro(
    int32_t n,
    int32_t L,
    const uint32_t* buggy_words_all,
    const uint8_t* buggy_lens_all,
    const uint32_t* clean_words_all,
    const uint8_t* clean_lens_all,
    const uint32_t* poc_regs_all,
    const uint64_t* poc_ram_seeds,
    const uint8_t* buf_reg_all,
    const uint32_t* buf_len_all,
    const uint8_t* mode_all,
    int32_t n_ro,
    const uint32_t* ro_addrs,
    const uint8_t* ro_vals,
    uint8_t* out_buggy_fails,
    int32_t* out_buggy_status,
    uint8_t* out_taint_mask
) {
    #pragma omp parallel
    {
        r36::SparseRam rb, rc;
        #pragma omp for schedule(static)
        for (int32_t i = 0; i < n; ++i) {
            const uint32_t* bw = buggy_words_all + static_cast<size_t>(i) * L;
            const uint32_t* cw = clean_words_all + static_cast<size_t>(i) * L;
            const uint32_t* ir = poc_regs_all + static_cast<size_t>(i) * r36::NUM_REGS;
            uint8_t br = buf_reg_all[i];
            uint32_t blen = buf_len_all[i];
            r36::ExecTrace trc;
            uint32_t bo[r36::NUM_REGS], co[r36::NUM_REGS];
            int bt = -1, ct = -1;
            int32_t bs = r36::exec_dag(bw, buggy_lens_all[i], ir, poc_ram_seeds[i], br, blen, rb, bo, &bt, &trc, nullptr, 0, 0u, nullptr, ro_addrs, ro_vals, n_ro);
            out_buggy_status[i] = bs;
            if (mode_all[i] == 1) {
                bool fails = (bs != 0);
                out_buggy_fails[i] = fails ? 1 : 0;
                r36::compute_dag_taint(bw, buggy_lens_all[i], L, bt, 0, nullptr, 0, trc, out_taint_mask + static_cast<size_t>(i) * L);
            } else {
                int32_t cs = r36::exec_dag(cw, clean_lens_all[i], ir, poc_ram_seeds[i], br, blen, rc, co, &ct, nullptr, nullptr, 0, 0u, nullptr, ro_addrs, ro_vals, n_ro);
                if (bs != 0) {
                    out_buggy_fails[i] = 1;
                    r36::compute_dag_taint(bw, buggy_lens_all[i], L, bt, 0, nullptr, 0, trc, out_taint_mask + static_cast<size_t>(i) * L);
                } else {
                    uint32_t rdiff = 0;
                    for (int r = 1; r < r36::NUM_REGS; ++r) if (bo[r] != co[r]) rdiff |= (1u << r);
                    uint32_t bmem[128]; int nb = 0;
                    bool meq = r36::mem_state_eq(rb, rc, bmem, nb);
                    bool fails = (cs != 0) || (rdiff != 0) || (!meq);
                    out_buggy_fails[i] = fails ? 1 : 0;
                    r36::compute_dag_taint(bw, buggy_lens_all[i], L, -1, rdiff, bmem, nb, trc, out_taint_mask + static_cast<size_t>(i) * L);
                }
            }
        }
    }
}

// Fast patch verification oracle implementation (supports ABI reg_mask)
static void eval_patch_batch_impl(
    int32_t n,
    int32_t L,
    const uint32_t* cand_words_all,
    const uint8_t* cand_lens_all,
    const uint32_t* clean_words_all,
    const uint8_t* clean_lens_all,
    const uint32_t* buggy_words_all,
    const uint8_t* buggy_lens_all,
    const uint32_t* poc_regs_all,    // [n, 32]
    const uint64_t* poc_ram_seeds,   // [n]
    const uint8_t* buf_reg_all,      // [n]
    const uint32_t* buf_len_all,     // [n]
    const uint8_t* mode_all,         // [n] 0=exact_equiv, 1=bounds_guard
    int32_t n_fuzz,
    uint64_t base_seed,
    int32_t max_cex,
    const uint16_t* cex_counts,      // [n] (nullable)
    const uint32_t* cex_regs_all,    // [n, max_cex, 32] (nullable)
    const uint64_t* cex_ram_seeds,   // [n, max_cex] (nullable)
    int32_t max_cex_mem,
    const uint32_t* cex_mem_all,     // [n, max_cex, max_cex_mem] (nullable)
    uint32_t reg_mask,               // bitmask of preserved registers (bit r for x_r)
    uint32_t base_pc,                // PC base for AUIPC
    uint8_t* out_poc_fixed,          // [n]
    uint16_t* out_passed_fuzz,       // [n]
    uint16_t* out_valid_fuzz,        // [n]
    uint8_t* out_patch_ok,           // [n]
    uint16_t* out_cand_traps,        // [n]
    uint8_t* out_taint_mask,         // [n, L] (nullable)
    const uint32_t* ro_addrs = nullptr,
    const uint8_t* ro_vals = nullptr,
    int32_t n_ro = 0,
    int32_t has_err_ret = 0,
    uint32_t err_ret = 0u,
    uint32_t null_guard_bytes = 0u
) {
    constexpr uint32_t kCalleeSavedMask = 0x0FFC031Eu; // ra(1), sp(2), gp(3), tp(4), s0..s1(8..9), s2..s11(18..27)
    #pragma omp parallel
    {
        r36::SparseRam ram_ref, ram_cand, ram_bug;
        #pragma omp for schedule(static)
        for (int32_t i = 0; i < n; ++i) {
            const uint32_t* cw = cand_words_all + static_cast<size_t>(i) * L;
            int clen = cand_lens_all[i];
            const uint32_t* rw = clean_words_all + static_cast<size_t>(i) * L;
            int rlen = clean_lens_all[i];
            const uint32_t* bw = buggy_words_all + static_cast<size_t>(i) * L;
            int blen = buggy_lens_all[i];
            uint8_t br = buf_reg_all[i];
            uint32_t buf_len = buf_len_all[i];
            uint8_t mode = mode_all[i];

            if (out_taint_mask) std::memset(out_taint_mask + static_cast<size_t>(i) * L, 0, static_cast<size_t>(L));
            if (!r36::is_dag_syntax_ok(cw, clen)) {
                out_poc_fixed[i] = 0;
                out_passed_fuzz[i] = 0;
                out_valid_fuzz[i] = 0;
                out_cand_traps[i] = 1;
                out_patch_ok[i] = 0;
                continue;
            }

            uint32_t bmask = 0;
            int32_t min_o[r36::NUM_REGS], max_o[r36::NUM_REGS];
            r36::infer_mem_bases(rw, rlen, bmask, min_o, max_o);
            uint32_t smart_vals[128];
            int n_smart = r36::extract_smart_vals(rw, rlen, smart_vals, 128);

            uint16_t passed = 0, valid = 0, traps = 0;
            bool tainted = false;
            bool cex_failed = false;
            bool poc_ok = false;

            // 1. Check PoC exploit input (always run ref first so out-of-64KB Z3 CEX never rejects clean==clean!)
            {
                const uint32_t* pr = poc_regs_all + static_cast<size_t>(i) * r36::NUM_REGS;
                uint64_t ps = poc_ram_seeds[i];
                uint32_t co[r36::NUM_REGS], ro[r36::NUM_REGS], bo[r36::NUM_REGS];
                int ct = -1, rt = -1, bt = -1;
                r36::ExecTrace trc;
                uint64_t rch = 0ULL, cch = 0ULL;
                uint32_t rloop = 0u, cloop = 0u, bloop = 0u;
                if (mode == 2) {
                    int32_t bst = r36::exec_dag(bw, blen, pr, ps, br, buf_len, ram_bug, bo, &bt, nullptr, nullptr, 0, base_pc, &rch, ro_addrs, ro_vals, n_ro, &bloop, null_guard_bytes);
                    int32_t cst = r36::exec_dag(cw, clen, pr, ps, br, buf_len, ram_cand, co, &ct, out_taint_mask ? &trc : nullptr, nullptr, 0, base_pc, &cch, ro_addrs, ro_vals, n_ro, &cloop, null_guard_bytes);
                    if (cst != 0) {
                        ++traps;
                        if (out_taint_mask && !tainted) {
                            tainted = true;
                            r36::compute_dag_taint(cw, clen, L, ct, 0, nullptr, 0, trc, out_taint_mask + static_cast<size_t>(i) * L);
                        }
                    } else if (bst != 0) {
                        bool ret_ok = (!has_err_ret) || (co[10] == err_ret);
                        bool cs_ok = true;
                        for (int r = 1; r < r36::NUM_REGS; ++r) {
                            if ((kCalleeSavedMask & (1u << r)) && co[r] != pr[r]) { cs_ok = false; break; }
                        }
                        if (ram_cand.n_log == 0 && cch == 0ULL && cloop == 0u && ret_ok && cs_ok) {
                            poc_ok = true;
                        } else if (out_taint_mask && !tainted) {
                            tainted = true;
                            r36::compute_dag_taint(cw, clen, L, -1, 0, ram_cand.log_addrs, ram_cand.n_log, trc, out_taint_mask + static_cast<size_t>(i) * L);
                        }
                    } else {
                        uint32_t eff_mask = (bloop != 0u) ? 0xFFFFFFFEu : reg_mask;
                        uint32_t rdiff = 0;
                        for (int r = 1; r < r36::NUM_REGS; ++r) {
                            if ((eff_mask & (1u << r)) && co[r] != bo[r]) rdiff |= (1u << r);
                        }
                        uint32_t bmem[128]; int nb = 0;
                        if (rdiff == 0 && cch == rch && cloop == bloop && r36::mem_state_eq(ram_bug, ram_cand, bmem, nb)) {
                            poc_ok = true;
                        } else if (out_taint_mask && !tainted) {
                            tainted = true;
                            r36::compute_dag_taint(cw, clen, L, -1, rdiff, bmem, nb, trc, out_taint_mask + static_cast<size_t>(i) * L);
                        }
                    }
                } else {
                    int32_t rst = r36::exec_dag(rw, rlen, pr, ps, br, buf_len, ram_ref, ro, &rt, nullptr, nullptr, 0, base_pc, &rch, ro_addrs, ro_vals, n_ro, &rloop, null_guard_bytes);
                    if (rst != 0) {
                        // Reference itself traps on this PoC inside 64KB sandbox (e.g. high 32-bit Z3 pointer)
                        poc_ok = true;
                    } else {
                        int32_t bst = (mode == 1) ? r36::exec_dag(bw, blen, pr, ps, br, buf_len, ram_bug, bo, &bt, nullptr, nullptr, 0, base_pc, nullptr, ro_addrs, ro_vals, n_ro, &bloop, null_guard_bytes) : 0;
                        int32_t cst = r36::exec_dag(cw, clen, pr, ps, br, buf_len, ram_cand, co, &ct, out_taint_mask ? &trc : nullptr, nullptr, 0, base_pc, &cch, ro_addrs, ro_vals, n_ro, &cloop, null_guard_bytes);
                        if (cst != 0) {
                            ++traps;
                            if (out_taint_mask && !tainted) {
                                tainted = true;
                                r36::compute_dag_taint(cw, clen, L, ct, 0, nullptr, 0, trc, out_taint_mask + static_cast<size_t>(i) * L);
                            }
                        } else if (mode == 1 && bst != 0) {
                            // True bounds-guard PoC exploit: candidate must NOT trap AND must NOT write memory, make calls, or enter loop!
                            if (ram_cand.n_log == 0 && cch == 0ULL && cloop == 0u) {
                                poc_ok = true;
                            } else if (out_taint_mask && !tainted) {
                                tainted = true;
                                r36::compute_dag_taint(cw, clen, L, -1, 0, ram_cand.log_addrs, ram_cand.n_log, trc, out_taint_mask + static_cast<size_t>(i) * L);
                            }
                        } else {
                            uint32_t eff_mask = (rloop != 0u) ? 0xFFFFFFFEu : reg_mask;
                            uint32_t rdiff = 0;
                            for (int r = 1; r < r36::NUM_REGS; ++r) {
                                if ((eff_mask & (1u << r)) && co[r] != ro[r]) rdiff |= (1u << r);
                            }
                            uint32_t bmem[128]; int nb = 0;
                            if (rdiff == 0 && cch == rch && cloop == rloop && r36::mem_state_eq(ram_ref, ram_cand, bmem, nb)) {
                                poc_ok = true;
                            } else if (out_taint_mask && !tainted) {
                                tainted = true;
                                r36::compute_dag_taint(cw, clen, L, -1, rdiff, bmem, nb, trc, out_taint_mask + static_cast<size_t>(i) * L);
                            }
                        }
                    }
                }
            }

            // 2. Check concrete CEGIS counterexamples (run ref/buggy first to skip out-of-64KB Z3 CEX!)
            if (max_cex > 0 && cex_counts && cex_regs_all) {
                int nc = std::min<int>(cex_counts[i], max_cex);
                for (int c = 0; c < nc; ++c) {
                    size_t flat = static_cast<size_t>(i) * max_cex + static_cast<size_t>(c);
                    const uint32_t* cregs = cex_regs_all + flat * r36::NUM_REGS;
                    uint64_t rseed = cex_ram_seeds ? cex_ram_seeds[flat] : 0ULL;
                    const uint32_t* cmem = (cex_mem_all && max_cex_mem > 0) ? (cex_mem_all + flat * max_cex_mem) : nullptr;
                    uint32_t co[r36::NUM_REGS], ro[r36::NUM_REGS], bo[r36::NUM_REGS];
                    int ct = -1, rt = -1, bt = -1;
                    uint64_t rch = 0ULL, cch = 0ULL, bch = 0ULL;
                    uint32_t rloop = 0u, cloop = 0u, bloop = 0u;
                    if (mode == 2) {
                        int32_t bst = r36::exec_dag(bw, blen, cregs, rseed, br, buf_len, ram_bug, bo, &bt, nullptr, cmem, max_cex_mem, base_pc, &bch, ro_addrs, ro_vals, n_ro, &bloop, null_guard_bytes);
                        r36::ExecTrace trc;
                        int32_t cst = r36::exec_dag(cw, clen, cregs, rseed, br, buf_len, ram_cand, co, &ct, out_taint_mask ? &trc : nullptr, cmem, max_cex_mem, base_pc, &cch, ro_addrs, ro_vals, n_ro, &cloop, null_guard_bytes);
                        if (cst != 0) {
                            cex_failed = true; ++traps;
                            if (out_taint_mask && !tainted) {
                                tainted = true;
                                r36::compute_dag_taint(cw, clen, L, ct, 0, nullptr, 0, trc, out_taint_mask + static_cast<size_t>(i) * L);
                            }
                            continue;
                        }
                        if (bst != 0) {
                            bool ret_ok = (!has_err_ret) || (co[10] == err_ret);
                            bool cs_ok = true;
                            for (int r = 1; r < r36::NUM_REGS; ++r) {
                                if ((kCalleeSavedMask & (1u << r)) && co[r] != cregs[r]) { cs_ok = false; break; }
                            }
                            if (ram_cand.n_log != 0 || cch != 0ULL || cloop != 0u || !ret_ok || !cs_ok) {
                                cex_failed = true;
                                if (out_taint_mask && !tainted) {
                                    tainted = true;
                                    r36::compute_dag_taint(cw, clen, L, -1, 0, ram_cand.log_addrs, ram_cand.n_log, trc, out_taint_mask + static_cast<size_t>(i) * L);
                                }
                            }
                            continue;
                        }
                        uint32_t eff_mask = (bloop != 0u) ? 0xFFFFFFFEu : reg_mask;
                        uint32_t rdiff = 0;
                        for (int r = 1; r < r36::NUM_REGS; ++r) {
                            if ((eff_mask & (1u << r)) && co[r] != bo[r]) rdiff |= (1u << r);
                        }
                        uint32_t bmem[128]; int nb = 0;
                        if (rdiff != 0 || cch != bch || cloop != bloop || !r36::mem_state_eq(ram_bug, ram_cand, bmem, nb)) {
                            cex_failed = true;
                            if (out_taint_mask && !tainted) {
                                tainted = true;
                                r36::compute_dag_taint(cw, clen, L, -1, rdiff, bmem, nb, trc, out_taint_mask + static_cast<size_t>(i) * L);
                            }
                        }
                        continue;
                    }
                    int32_t rst = r36::exec_dag(rw, rlen, cregs, rseed, br, buf_len, ram_ref, ro, &rt, nullptr, cmem, max_cex_mem, base_pc, &rch, ro_addrs, ro_vals, n_ro, &rloop, null_guard_bytes);
                    int32_t bst = (mode == 1) ? r36::exec_dag(bw, blen, cregs, rseed, br, buf_len, ram_bug, bo, &bt, nullptr, cmem, max_cex_mem, base_pc, nullptr, ro_addrs, ro_vals, n_ro, &bloop, null_guard_bytes) : 0;
                    if (mode == 0) {
                        if (rst != 0) continue;
                    } else {
                        if (bst == 0 && rst != 0) continue;
                    }
                    r36::ExecTrace trc;
                    int32_t cst = r36::exec_dag(cw, clen, cregs, rseed, br, buf_len, ram_cand, co, &ct, out_taint_mask ? &trc : nullptr, cmem, max_cex_mem, base_pc, &cch, ro_addrs, ro_vals, n_ro, &cloop, null_guard_bytes);
                    if (cst != 0) {
                        cex_failed = true; ++traps;
                        if (out_taint_mask && !tainted) {
                            tainted = true;
                            r36::compute_dag_taint(cw, clen, L, ct, 0, nullptr, 0, trc, out_taint_mask + static_cast<size_t>(i) * L);
                        }
                        continue;
                    }
                    if (mode == 1 && bst != 0) {
                        // Exploit CEX: candidate must not write memory, call external functions, or enter loop
                        if (ram_cand.n_log != 0 || cch != 0ULL || cloop != 0u) {
                            cex_failed = true;
                            if (out_taint_mask && !tainted) {
                                tainted = true;
                                r36::compute_dag_taint(cw, clen, L, -1, 0, ram_cand.log_addrs, ram_cand.n_log, trc, out_taint_mask + static_cast<size_t>(i) * L);
                            }
                        }
                        continue;
                    }
                    if (rst != 0) continue;
                    uint32_t eff_mask = (rloop != 0u) ? 0xFFFFFFFEu : reg_mask;
                    uint32_t rdiff = 0;
                    for (int r = 1; r < r36::NUM_REGS; ++r) {
                        if ((eff_mask & (1u << r)) && co[r] != ro[r]) rdiff |= (1u << r);
                    }
                    uint32_t bmem[128]; int nb = 0;
                    if (rdiff != 0 || cch != rch || cloop != rloop || !r36::mem_state_eq(ram_ref, ram_cand, bmem, nb)) {
                        cex_failed = true;
                        if (out_taint_mask && !tainted) {
                            tainted = true;
                            r36::compute_dag_taint(cw, clen, L, -1, rdiff, bmem, nb, trc, out_taint_mask + static_cast<size_t>(i) * L);
                        }
                    }
                }
            }

            // 3. Smart adversarial fuzz (both safety + benign preservation!)
            for (int f = 0; f < n_fuzz; ++f) {
                uint64_t fs = base_seed ^ (static_cast<uint64_t>(i) * 1315423911ULL) ^ (static_cast<uint64_t>(f) * 2654435761ULL);
                uint32_t iregs[r36::NUM_REGS], ro[r36::NUM_REGS], co[r36::NUM_REGS], bo[r36::NUM_REGS];
                r36::init_fuzz_regs(fs, f, n_fuzz, bmask, min_o, max_o, smart_vals, n_smart, br, buf_len, iregs, null_guard_bytes);
                int rt = -1, ct = -1, bt = -1;
                uint32_t rloop = 0u, cloop = 0u, bloop = 0u;
                if (mode == 2) {
                    uint64_t bch = 0ULL, cch = 0ULL;
                    int32_t bst = r36::exec_dag(bw, blen, iregs, fs + 777ULL, br, buf_len, ram_bug, bo, &bt, nullptr, nullptr, 0, base_pc, &bch, ro_addrs, ro_vals, n_ro, &bloop, null_guard_bytes);
                    ++valid;
                    r36::ExecTrace trc;
                    int32_t cst = r36::exec_dag(cw, clen, iregs, fs + 777ULL, br, buf_len, ram_cand, co, &ct, out_taint_mask ? &trc : nullptr, nullptr, 0, base_pc, &cch, ro_addrs, ro_vals, n_ro, &cloop, null_guard_bytes);
                    if (cst != 0) { ++traps; continue; }
                    if (bst != 0) {
                        bool ret_ok = (!has_err_ret) || (co[10] == err_ret);
                        bool cs_ok = true;
                        for (int r = 1; r < r36::NUM_REGS; ++r) {
                            if ((kCalleeSavedMask & (1u << r)) && co[r] != iregs[r]) { cs_ok = false; break; }
                        }
                        if (ram_cand.n_log == 0 && cch == 0ULL && cloop == 0u && ret_ok && cs_ok) ++passed;
                        continue;
                    }
                    uint32_t eff_mask = (bloop != 0u) ? 0xFFFFFFFEu : reg_mask;
                    uint32_t rdiff = 0;
                    for (int r = 1; r < r36::NUM_REGS; ++r) {
                        if ((eff_mask & (1u << r)) && co[r] != bo[r]) rdiff |= (1u << r);
                    }
                    uint32_t bmem[128]; int nb = 0;
                    if (rdiff == 0 && cch == bch && cloop == bloop && r36::mem_state_eq(ram_bug, ram_cand, bmem, nb)) {
                        ++passed;
                    } else if (out_taint_mask && !tainted) {
                        tainted = true;
                        r36::compute_dag_taint(cw, clen, L, -1, rdiff, bmem, nb, trc, out_taint_mask + static_cast<size_t>(i) * L);
                    }
                    continue;
                }
                if (mode == 1) {
                    int32_t bst = r36::exec_dag(bw, blen, iregs, fs + 777ULL, br, buf_len, ram_bug, bo, &bt, nullptr, nullptr, 0, base_pc, nullptr, ro_addrs, ro_vals, n_ro, &bloop, null_guard_bytes);
                    if (bst != 0) {
                        // Exploit-triggering fuzz input: candidate MUST be safe, not write mem, not call, not enter loop
                        ++valid;
                        uint64_t cch = 0ULL;
                        r36::ExecTrace trc;
                        int32_t cst = r36::exec_dag(cw, clen, iregs, fs + 777ULL, br, buf_len, ram_cand, co, &ct, out_taint_mask ? &trc : nullptr, nullptr, 0, base_pc, &cch, ro_addrs, ro_vals, n_ro, &cloop, null_guard_bytes);
                        if (cst != 0) { ++traps; continue; }
                        if (ram_cand.n_log == 0 && cch == 0ULL && cloop == 0u) ++passed;
                        continue;
                    }
                }
                uint64_t rch = 0ULL, cch = 0ULL;
                if (r36::exec_dag(rw, rlen, iregs, fs + 777ULL, br, buf_len, ram_ref, ro, &rt, nullptr, nullptr, 0, base_pc, &rch, ro_addrs, ro_vals, n_ro, &rloop, null_guard_bytes) != 0) continue;
                ++valid;
                r36::ExecTrace trc;
                int32_t cst = r36::exec_dag(cw, clen, iregs, fs + 777ULL, br, buf_len, ram_cand, co, &ct, out_taint_mask ? &trc : nullptr, nullptr, 0, base_pc, &cch, ro_addrs, ro_vals, n_ro, &cloop, null_guard_bytes);
                if (cst != 0) {
                    ++traps;
                    if (out_taint_mask && !tainted) {
                        tainted = true;
                        r36::compute_dag_taint(cw, clen, L, ct, 0, nullptr, 0, trc, out_taint_mask + static_cast<size_t>(i) * L);
                    }
                    continue;
                }
                uint32_t eff_mask = (rloop != 0u) ? 0xFFFFFFFEu : reg_mask;
                uint32_t rdiff = 0;
                for (int r = 1; r < r36::NUM_REGS; ++r) {
                    if ((eff_mask & (1u << r)) && co[r] != ro[r]) rdiff |= (1u << r);
                }
                uint32_t bmem[128]; int nb = 0;
                if (rdiff == 0 && cch == rch && cloop == rloop && r36::mem_state_eq(ram_ref, ram_cand, bmem, nb)) {
                    ++passed;
                } else if (out_taint_mask && !tainted) {
                    tainted = true;
                    r36::compute_dag_taint(cw, clen, L, -1, rdiff, bmem, nb, trc, out_taint_mask + static_cast<size_t>(i) * L);
                }
            }

            out_poc_fixed[i] = poc_ok ? 1 : 0;
            out_passed_fuzz[i] = passed;
            out_valid_fuzz[i] = valid;
            out_cand_traps[i] = traps;
            out_patch_ok[i] = (poc_ok && !cex_failed && passed == valid && traps == 0) ? 1 : 0;
        }
    }
}

R36_API void rung36_eval_patch_batch_cex(
    int32_t n,
    int32_t L,
    const uint32_t* cand_words_all,
    const uint8_t* cand_lens_all,
    const uint32_t* clean_words_all,
    const uint8_t* clean_lens_all,
    const uint32_t* buggy_words_all,
    const uint8_t* buggy_lens_all,
    const uint32_t* poc_regs_all,
    const uint64_t* poc_ram_seeds,
    const uint8_t* buf_reg_all,
    const uint32_t* buf_len_all,
    const uint8_t* mode_all,
    int32_t n_fuzz,
    uint64_t base_seed,
    int32_t max_cex,
    const uint16_t* cex_counts,
    const uint32_t* cex_regs_all,
    const uint64_t* cex_ram_seeds,
    int32_t max_cex_mem,
    const uint32_t* cex_mem_all,
    uint8_t* out_poc_fixed,
    uint16_t* out_passed_fuzz,
    uint16_t* out_valid_fuzz,
    uint8_t* out_patch_ok,
    uint16_t* out_cand_traps,
    uint8_t* out_taint_mask
) {
    eval_patch_batch_impl(
        n, L, cand_words_all, cand_lens_all, clean_words_all, clean_lens_all,
        buggy_words_all, buggy_lens_all, poc_regs_all, poc_ram_seeds,
        buf_reg_all, buf_len_all, mode_all, n_fuzz, base_seed,
        max_cex, cex_counts, cex_regs_all, cex_ram_seeds, max_cex_mem, cex_mem_all,
        0xFFFFFFFEu, 0u,
        out_poc_fixed, out_passed_fuzz, out_valid_fuzz, out_patch_ok, out_cand_traps, out_taint_mask
    );
}

R36_API void rung36_eval_patch_batch_cex_abi(
    int32_t n,
    int32_t L,
    const uint32_t* cand_words_all,
    const uint8_t* cand_lens_all,
    const uint32_t* clean_words_all,
    const uint8_t* clean_lens_all,
    const uint32_t* buggy_words_all,
    const uint8_t* buggy_lens_all,
    const uint32_t* poc_regs_all,
    const uint64_t* poc_ram_seeds,
    const uint8_t* buf_reg_all,
    const uint32_t* buf_len_all,
    const uint8_t* mode_all,
    int32_t n_fuzz,
    uint64_t base_seed,
    int32_t max_cex,
    const uint16_t* cex_counts,
    const uint32_t* cex_regs_all,
    const uint64_t* cex_ram_seeds,
    int32_t max_cex_mem,
    const uint32_t* cex_mem_all,
    uint32_t reg_mask,
    uint8_t* out_poc_fixed,
    uint16_t* out_passed_fuzz,
    uint16_t* out_valid_fuzz,
    uint8_t* out_patch_ok,
    uint16_t* out_cand_traps,
    uint8_t* out_taint_mask
) {
    eval_patch_batch_impl(
        n, L, cand_words_all, cand_lens_all, clean_words_all, clean_lens_all,
        buggy_words_all, buggy_lens_all, poc_regs_all, poc_ram_seeds,
        buf_reg_all, buf_len_all, mode_all, n_fuzz, base_seed,
        max_cex, cex_counts, cex_regs_all, cex_ram_seeds, max_cex_mem, cex_mem_all,
        reg_mask, 0u,
        out_poc_fixed, out_passed_fuzz, out_valid_fuzz, out_patch_ok, out_cand_traps, out_taint_mask
    );
}

R36_API void rung36_exec_one_batch_pc(
    int32_t n,
    int32_t L,
    const uint32_t* words_all,
    const uint8_t* lens_all,
    const uint32_t* init_regs_all,
    const uint64_t* ram_seeds_all,
    const uint8_t* buf_reg_all,
    const uint32_t* buf_len_all,
    uint32_t base_pc,
    int32_t* out_status,
    int32_t* out_trap_pc,
    uint32_t* out_regs_all,
    uint8_t* out_taint_mask
) {
    #pragma omp parallel
    {
        r36::SparseRam ram;
        #pragma omp for schedule(static)
        for (int32_t i = 0; i < n; ++i) {
            const uint32_t* w = words_all + static_cast<size_t>(i) * L;
            const uint32_t* ir = init_regs_all + static_cast<size_t>(i) * r36::NUM_REGS;
            uint32_t* or_p = out_regs_all + static_cast<size_t>(i) * r36::NUM_REGS;
            r36::ExecTrace trc;
            int tpc = -1;
            int32_t st = r36::exec_dag(
                w, lens_all[i], ir, ram_seeds_all[i],
                buf_reg_all ? buf_reg_all[i] : 0, buf_len_all ? buf_len_all[i] : 0,
                ram, or_p, &tpc, out_taint_mask ? &trc : nullptr,
                nullptr, 0, base_pc
            );
            out_status[i] = st;
            out_trap_pc[i] = tpc;
            if (out_taint_mask) {
                r36::compute_dag_taint(w, lens_all[i], L, tpc, 0, nullptr, 0, trc, out_taint_mask + static_cast<size_t>(i) * L);
            }
        }
    }
}

R36_API void rung36_eval_patch_batch_cex_abi_pc(
    int32_t n,
    int32_t L,
    const uint32_t* cand_words_all,
    const uint8_t* cand_lens_all,
    const uint32_t* clean_words_all,
    const uint8_t* clean_lens_all,
    const uint32_t* buggy_words_all,
    const uint8_t* buggy_lens_all,
    const uint32_t* poc_regs_all,
    const uint64_t* poc_ram_seeds,
    const uint8_t* buf_reg_all,
    const uint32_t* buf_len_all,
    const uint8_t* mode_all,
    int32_t n_fuzz,
    uint64_t base_seed,
    int32_t max_cex,
    const uint16_t* cex_counts,
    const uint32_t* cex_regs_all,
    const uint64_t* cex_ram_seeds,
    int32_t max_cex_mem,
    const uint32_t* cex_mem_all,
    uint32_t reg_mask,
    uint32_t base_pc,
    uint8_t* out_poc_fixed,
    uint16_t* out_passed_fuzz,
    uint16_t* out_valid_fuzz,
    uint8_t* out_patch_ok,
    uint16_t* out_cand_traps,
    uint8_t* out_taint_mask
) {
    eval_patch_batch_impl(
        n, L, cand_words_all, cand_lens_all, clean_words_all, clean_lens_all,
        buggy_words_all, buggy_lens_all, poc_regs_all, poc_ram_seeds,
        buf_reg_all, buf_len_all, mode_all, n_fuzz, base_seed,
        max_cex, cex_counts, cex_regs_all, cex_ram_seeds, max_cex_mem, cex_mem_all,
        reg_mask, base_pc,
        out_poc_fixed, out_passed_fuzz, out_valid_fuzz, out_patch_ok, out_cand_traps, out_taint_mask
    );
}

R36_API void rung36_exec_one_batch_pc_ro(
    int32_t n,
    int32_t L,
    const uint32_t* words_all,
    const uint8_t* lens_all,
    const uint32_t* init_regs_all,
    const uint64_t* ram_seeds_all,
    const uint8_t* buf_reg_all,
    const uint32_t* buf_len_all,
    uint32_t base_pc,
    int32_t n_ro,
    const uint32_t* ro_addrs,
    const uint8_t* ro_vals,
    int32_t* out_status,
    int32_t* out_trap_pc,
    uint32_t* out_regs_all,
    uint8_t* out_taint_mask
) {
    #pragma omp parallel
    {
        r36::SparseRam ram;
        #pragma omp for schedule(static)
        for (int32_t i = 0; i < n; ++i) {
            const uint32_t* w = words_all + static_cast<size_t>(i) * L;
            const uint32_t* ir = init_regs_all + static_cast<size_t>(i) * r36::NUM_REGS;
            uint32_t* or_p = out_regs_all + static_cast<size_t>(i) * r36::NUM_REGS;
            r36::ExecTrace trc;
            int tpc = -1;
            int32_t st = r36::exec_dag(
                w, lens_all[i], ir, ram_seeds_all[i],
                buf_reg_all ? buf_reg_all[i] : 0, buf_len_all ? buf_len_all[i] : 0,
                ram, or_p, &tpc, out_taint_mask ? &trc : nullptr,
                nullptr, 0, base_pc, nullptr, ro_addrs, ro_vals, n_ro
            );
            out_status[i] = st;
            out_trap_pc[i] = tpc;
            if (out_taint_mask) {
                r36::compute_dag_taint(w, lens_all[i], L, tpc, 0, nullptr, 0, trc, out_taint_mask + static_cast<size_t>(i) * L);
            }
        }
    }
}

R36_API void rung36_eval_patch_batch_cex_abi_pc_ro(
    int32_t n,
    int32_t L,
    const uint32_t* cand_words_all,
    const uint8_t* cand_lens_all,
    const uint32_t* clean_words_all,
    const uint8_t* clean_lens_all,
    const uint32_t* buggy_words_all,
    const uint8_t* buggy_lens_all,
    const uint32_t* poc_regs_all,
    const uint64_t* poc_ram_seeds,
    const uint8_t* buf_reg_all,
    const uint32_t* buf_len_all,
    const uint8_t* mode_all,
    int32_t n_fuzz,
    uint64_t base_seed,
    int32_t max_cex,
    const uint16_t* cex_counts,
    const uint32_t* cex_regs_all,
    const uint64_t* cex_ram_seeds,
    int32_t max_cex_mem,
    const uint32_t* cex_mem_all,
    uint32_t reg_mask,
    uint32_t base_pc,
    int32_t n_ro,
    const uint32_t* ro_addrs,
    const uint8_t* ro_vals,
    uint8_t* out_poc_fixed,
    uint16_t* out_passed_fuzz,
    uint16_t* out_valid_fuzz,
    uint8_t* out_patch_ok,
    uint16_t* out_cand_traps,
    uint8_t* out_taint_mask
) {
    eval_patch_batch_impl(
        n, L, cand_words_all, cand_lens_all, clean_words_all, clean_lens_all,
        buggy_words_all, buggy_lens_all, poc_regs_all, poc_ram_seeds,
        buf_reg_all, buf_len_all, mode_all, n_fuzz, base_seed,
        max_cex, cex_counts, cex_regs_all, cex_ram_seeds, max_cex_mem, cex_mem_all,
        reg_mask, base_pc,
        out_poc_fixed, out_passed_fuzz, out_valid_fuzz, out_patch_ok, out_cand_traps, out_taint_mask,
        ro_addrs, ro_vals, n_ro
    );
}

R36_API void rung36_exec_one_batch_v26(
    int32_t n,
    int32_t L,
    const uint32_t* words_all,
    const uint8_t* lens_all,
    const uint32_t* init_regs_all,
    const uint64_t* ram_seeds_all,
    const uint8_t* buf_reg_all,
    const uint32_t* buf_len_all,
    uint32_t base_pc,
    int32_t n_ro,
    const uint32_t* ro_addrs,
    const uint8_t* ro_vals,
    uint32_t null_guard_bytes,
    int32_t* out_status,
    int32_t* out_trap_pc,
    uint32_t* out_regs_all,
    uint32_t* out_cont_loop,
    uint8_t* out_taint_mask
) {
    #pragma omp parallel
    {
        r36::SparseRam ram;
        #pragma omp for schedule(static)
        for (int32_t i = 0; i < n; ++i) {
            const uint32_t* w = words_all + static_cast<size_t>(i) * L;
            const uint32_t* ir = init_regs_all + static_cast<size_t>(i) * r36::NUM_REGS;
            uint32_t* or_p = out_regs_all + static_cast<size_t>(i) * r36::NUM_REGS;
            r36::ExecTrace trc;
            int tpc = -1;
            uint32_t cloop = 0u;
            int32_t st = r36::exec_dag(
                w, lens_all[i], ir, ram_seeds_all[i],
                buf_reg_all ? buf_reg_all[i] : 0, buf_len_all ? buf_len_all[i] : 0,
                ram, or_p, &tpc, out_taint_mask ? &trc : nullptr,
                nullptr, 0, base_pc, nullptr, ro_addrs, ro_vals, n_ro, &cloop, null_guard_bytes
            );
            out_status[i] = st;
            out_trap_pc[i] = tpc;
            if (out_cont_loop) out_cont_loop[i] = cloop;
            if (out_taint_mask) {
                r36::compute_dag_taint(w, lens_all[i], L, tpc, 0, nullptr, 0, trc, out_taint_mask + static_cast<size_t>(i) * L);
            }
        }
    }
}

R36_API void rung36_eval_patch_batch_v26(
    int32_t n,
    int32_t L,
    const uint32_t* cand_words_all,
    const uint8_t* cand_lens_all,
    const uint32_t* clean_words_all,
    const uint8_t* clean_lens_all,
    const uint32_t* buggy_words_all,
    const uint8_t* buggy_lens_all,
    const uint32_t* poc_regs_all,
    const uint64_t* poc_ram_seeds,
    const uint8_t* buf_reg_all,
    const uint32_t* buf_len_all,
    const uint8_t* mode_all,
    int32_t n_fuzz,
    uint64_t base_seed,
    int32_t max_cex,
    const uint16_t* cex_counts,
    const uint32_t* cex_regs_all,
    const uint64_t* cex_ram_seeds,
    int32_t max_cex_mem,
    const uint32_t* cex_mem_all,
    uint32_t reg_mask,
    uint32_t base_pc,
    int32_t n_ro,
    const uint32_t* ro_addrs,
    const uint8_t* ro_vals,
    int32_t has_err_ret,
    uint32_t err_ret,
    uint32_t null_guard_bytes,
    uint8_t* out_poc_fixed,
    uint16_t* out_passed_fuzz,
    uint16_t* out_valid_fuzz,
    uint8_t* out_patch_ok,
    uint16_t* out_cand_traps,
    uint8_t* out_taint_mask
) {
    eval_patch_batch_impl(
        n, L, cand_words_all, cand_lens_all, clean_words_all, clean_lens_all,
        buggy_words_all, buggy_lens_all, poc_regs_all, poc_ram_seeds,
        buf_reg_all, buf_len_all, mode_all, n_fuzz, base_seed,
        max_cex, cex_counts, cex_regs_all, cex_ram_seeds, max_cex_mem, cex_mem_all,
        reg_mask, base_pc,
        out_poc_fixed, out_passed_fuzz, out_valid_fuzz, out_patch_ok, out_cand_traps, out_taint_mask,
        ro_addrs, ro_vals, n_ro, has_err_ret, err_ret, null_guard_bytes
    );
}
