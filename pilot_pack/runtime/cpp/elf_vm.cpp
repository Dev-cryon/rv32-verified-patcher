#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#define EVM_API extern "C" __declspec(dllexport)
#else
#define EVM_API extern "C" __attribute__((visibility("default")))
#endif

namespace evm {

constexpr uint32_t RET_SENTINEL = 0xFFFFFFFCu;
constexpr uint32_t STACK_BASE   = 0x00040000u;
constexpr uint32_t STACK_SIZE   = 0x00040000u; // 256 KB stack (DEFAULT_SP=0x4F000 still valid)
constexpr uint32_t HEAP_BASE    = 0x00400000u;
constexpr uint32_t HEAP_SIZE    = 0x00040000u; // 256 KB per-run scratch heap window
constexpr uint32_t MAX_RW_SEG   = 0x00400000u; // 4 MB safety cap per mutable PF_W segment

constexpr int32_t ST_OK           = 0;
constexpr int32_t ST_TIMEOUT      = 1;
constexpr int32_t ST_BAD_INSN     = 2;
constexpr int32_t ST_UNALIGNED_PC = 3;
constexpr int32_t ST_EXEC_FAULT   = 4;
constexpr int32_t ST_OOB_TRAP     = 7;

constexpr uint32_t PF_X = 1u;
constexpr uint32_t PF_W = 2u;
constexpr uint32_t PF_R = 4u;

struct SegDesc {
    uint32_t vaddr;
    uint32_t memsz;
    uint32_t filesz;
    uint32_t flags;
    const uint8_t* data;
    uint8_t* rw_data; // per-run mutable buffer copy for PF_W segments (.data / .bss)
};

static inline int32_t sext(uint32_t v, int bits) {
    uint32_t s = 1u << (bits - 1);
    return static_cast<int32_t>((v ^ s) - s);
}

static inline bool in_range(uint64_t addr, uint64_t sz, uint64_t base, uint64_t len) {
    if (len == 0) return false;
    return addr >= base && (addr + sz) <= (base + len);
}

struct VM {
    const SegDesc* segs;
    int n_segs;
    uint8_t* stack;
    uint8_t* heap;
    uint32_t buf_base;
    uint32_t buf_len;
    uint8_t* buf_data;
    uint32_t buf_written;

    inline bool fetch_u16(uint32_t pc, uint16_t& out) const {
        if ((pc & 1u) != 0) return false;
        uint64_t a = pc;
        for (int i = 0; i < n_segs; ++i) {
            const SegDesc& s = segs[i];
            if ((s.flags & PF_X) && in_range(a, 2, s.vaddr, s.memsz)) {
                uint32_t off = pc - s.vaddr;
                if (off + 2 <= s.filesz) {
                    std::memcpy(&out, s.data + off, 2);
                } else {
                    out = 0;
                }
                return true;
            }
        }
        return false;
    }

    inline bool fetch_u32(uint32_t pc, uint32_t& out) const {
        if ((pc & 1u) != 0) return false;
        uint64_t a = pc;
        for (int i = 0; i < n_segs; ++i) {
            const SegDesc& s = segs[i];
            if ((s.flags & PF_X) && in_range(a, 4, s.vaddr, s.memsz)) {
                uint32_t off = pc - s.vaddr;
                if (off + 4 <= s.filesz) {
                    std::memcpy(&out, s.data + off, 4);
                } else {
                    out = 0;
                }
                return true;
            }
        }
        return false;
    }

    inline bool read_u8(uint32_t addr, uint8_t& out) const {
        uint64_t a = addr;
        if (buf_len > 0 && in_range(a, 1, buf_base, buf_len)) {
            out = buf_data[addr - buf_base];
            return true;
        }
        if (in_range(a, 1, STACK_BASE, STACK_SIZE)) {
            out = stack[addr - STACK_BASE];
            return true;
        }
        if (heap && in_range(a, 1, HEAP_BASE, HEAP_SIZE)) {
            out = heap[addr - HEAP_BASE];
            return true;
        }
        for (int i = 0; i < n_segs; ++i) {
            const SegDesc& s = segs[i];
            if ((s.flags & PF_R) && in_range(a, 1, s.vaddr, s.memsz)) {
                uint32_t off = addr - s.vaddr;
                if (s.rw_data) {
                    out = s.rw_data[off];
                } else {
                    out = (off < s.filesz) ? s.data[off] : 0u;
                }
                return true;
            }
        }
        return false;
    }

    inline bool write_u8(uint32_t addr, uint8_t val) {
        uint64_t a = addr;
        if (buf_len > 0 && in_range(a, 1, buf_base, buf_len)) {
            buf_data[addr - buf_base] = val;
            buf_written = 1u;
            return true;
        }
        if (in_range(a, 1, STACK_BASE, STACK_SIZE)) {
            stack[addr - STACK_BASE] = val;
            return true;
        }
        if (heap && in_range(a, 1, HEAP_BASE, HEAP_SIZE)) {
            heap[addr - HEAP_BASE] = val;
            return true;
        }
        for (int i = 0; i < n_segs; ++i) {
            const SegDesc& s = segs[i];
            if ((s.flags & PF_W) && in_range(a, 1, s.vaddr, s.memsz)) {
                if (s.rw_data) {
                    s.rw_data[addr - s.vaddr] = val;
                    return true;
                }
                return false;
            }
        }
        return false;
    }

    inline bool read_bytes(uint32_t addr, int nb, uint32_t& out) {
        out = 0;
        for (int i = 0; i < nb; ++i) {
            uint8_t b = 0;
            if (!read_u8(addr + static_cast<uint32_t>(i), b)) return false;
            out |= (static_cast<uint32_t>(b) << (8 * i));
        }
        return true;
    }

    inline bool write_bytes(uint32_t addr, int nb, uint32_t val) {
        for (int i = 0; i < nb; ++i) {
            uint8_t b = static_cast<uint8_t>((val >> (8 * i)) & 0xFFu);
            if (!write_u8(addr + static_cast<uint32_t>(i), b)) return false;
        }
        return true;
    }
};

static inline uint32_t enc_r(uint32_t f7, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t rd, uint32_t opc = 0x33u) {
    return ((f7 & 0x7Fu) << 25) | ((rs2 & 0x1Fu) << 20) | ((rs1 & 0x1Fu) << 15) | ((f3 & 7u) << 12) | ((rd & 0x1Fu) << 7) | (opc & 0x7Fu);
}
static inline uint32_t enc_i(uint32_t imm, uint32_t rs1, uint32_t f3, uint32_t rd, uint32_t opc = 0x13u) {
    return ((imm & 0xFFFu) << 20) | ((rs1 & 0x1Fu) << 15) | ((f3 & 7u) << 12) | ((rd & 0x1Fu) << 7) | (opc & 0x7Fu);
}
static inline uint32_t enc_s(uint32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t opc = 0x23u) {
    return (((imm >> 5) & 0x7Fu) << 25) | ((rs2 & 0x1Fu) << 20) | ((rs1 & 0x1Fu) << 15) | ((f3 & 7u) << 12) | ((imm & 0x1Fu) << 7) | (opc & 0x7Fu);
}
static inline uint32_t enc_u(uint32_t imm20, uint32_t rd, uint32_t opc = 0x37u) {
    return ((imm20 & 0xFFFFFu) << 12) | ((rd & 0x1Fu) << 7) | (opc & 0x7Fu);
}
static inline uint32_t enc_b(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3) {
    uint32_t im = static_cast<uint32_t>(imm) & 0x1FFEu;
    return (((im >> 12) & 1u) << 31) | (((im >> 5) & 0x3Fu) << 25) | ((rs2 & 0x1Fu) << 20) | ((rs1 & 0x1Fu) << 15) |
           ((f3 & 7u) << 12) | (((im >> 1) & 0xFu) << 8) | (((im >> 11) & 1u) << 7) | 0x63u;
}
static inline uint32_t enc_j(int32_t imm, uint32_t rd) {
    uint32_t im = static_cast<uint32_t>(imm) & 0x1FFFFFu;
    return (((im >> 20) & 1u) << 31) | (((im >> 1) & 0x3FFu) << 21) | (((im >> 11) & 1u) << 20) |
           (((im >> 12) & 0xFFu) << 12) | ((rd & 0x1Fu) << 7) | 0x6Fu;
}

static inline bool expand_rvc_16(uint16_t h, uint32_t& out) {
    uint32_t q = h & 3u;
    uint32_t f3 = (h >> 13) & 7u;
    if (q == 0u) {
        if (f3 == 0u) { // C.ADDI4SPN
            uint32_t nzu = (((h >> 11) & 3u) << 4) | (((h >> 7) & 0xFu) << 6) | (((h >> 6) & 1u) << 2) | (((h >> 5) & 1u) << 3);
            if (nzu == 0u) return false;
            out = enc_i(nzu, 2u, 0u, ((h >> 2) & 7u) + 8u, 0x13u);
            return true;
        }
        if (f3 == 2u) { // C.LW
            uint32_t u = (((h >> 10) & 7u) << 3) | (((h >> 6) & 1u) << 2) | (((h >> 5) & 1u) << 6);
            out = enc_i(u, ((h >> 7) & 7u) + 8u, 2u, ((h >> 2) & 7u) + 8u, 0x03u);
            return true;
        }
        if (f3 == 6u) { // C.SW
            uint32_t u = (((h >> 10) & 7u) << 3) | (((h >> 6) & 1u) << 2) | (((h >> 5) & 1u) << 6);
            out = enc_s(u, ((h >> 2) & 7u) + 8u, ((h >> 7) & 7u) + 8u, 2u, 0x23u);
            return true;
        }
        return false;
    }
    if (q == 1u) {
        uint32_t rd = (h >> 7) & 0x1Fu;
        uint32_t b12 = (h >> 12) & 1u;
        if (f3 == 0u) { // C.NOP / C.ADDI
            int32_t imm = sext((b12 << 5) | ((h >> 2) & 0x1Fu), 6);
            out = enc_i(static_cast<uint32_t>(imm), rd, 0u, rd, 0x13u);
            return true;
        }
        if (f3 == 1u || f3 == 5u) { // C.JAL / C.J
            uint32_t u = (((h >> 12) & 1u) << 11) | (((h >> 11) & 1u) << 4) | (((h >> 9) & 3u) << 8) |
                         (((h >> 8) & 1u) << 10) | (((h >> 7) & 1u) << 6) | (((h >> 6) & 1u) << 7) |
                         (((h >> 3) & 7u) << 1) | (((h >> 2) & 1u) << 5);
            out = enc_j(sext(u, 12), (f3 == 1u) ? 1u : 0u);
            return true;
        }
        if (f3 == 2u) { // C.LI
            int32_t imm = sext((b12 << 5) | ((h >> 2) & 0x1Fu), 6);
            out = enc_i(static_cast<uint32_t>(imm), 0u, 0u, rd, 0x13u);
            return true;
        }
        if (f3 == 3u) {
            if (rd == 2u) { // C.ADDI16SP
                uint32_t u = (b12 << 9) | (((h >> 6) & 1u) << 4) | (((h >> 5) & 1u) << 6) | (((h >> 3) & 3u) << 7) | (((h >> 2) & 1u) << 5);
                int32_t nz = sext(u, 10);
                if (nz == 0) return false;
                out = enc_i(static_cast<uint32_t>(nz), 2u, 0u, 2u, 0x13u);
                return true;
            }
            int32_t nz = sext((b12 << 5) | ((h >> 2) & 0x1Fu), 6);
            if (nz == 0) return false;
            out = enc_u(static_cast<uint32_t>(nz), rd, 0x37u);
            return true;
        }
        if (f3 == 4u) {
            uint32_t op2 = (h >> 10) & 3u;
            uint32_t rdp = ((h >> 7) & 7u) + 8u;
            if (op2 == 0u) { if (b12) return false; out = enc_i((h >> 2) & 0x1Fu, rdp, 5u, rdp, 0x13u); return true; }
            if (op2 == 1u) { if (b12) return false; out = enc_i(0x400u | ((h >> 2) & 0x1Fu), rdp, 5u, rdp, 0x13u); return true; }
            if (op2 == 2u) { int32_t imm = sext((b12 << 5) | ((h >> 2) & 0x1Fu), 6); out = enc_i(static_cast<uint32_t>(imm), rdp, 7u, rdp, 0x13u); return true; }
            if (b12) return false;
            uint32_t rs2p = ((h >> 2) & 7u) + 8u;
            uint32_t fn2 = (h >> 5) & 3u;
            if (fn2 == 0u) out = enc_r(0x20u, rs2p, rdp, 0u, rdp);
            else if (fn2 == 1u) out = enc_r(0x00u, rs2p, rdp, 4u, rdp);
            else if (fn2 == 2u) out = enc_r(0x00u, rs2p, rdp, 6u, rdp);
            else out = enc_r(0x00u, rs2p, rdp, 7u, rdp);
            return true;
        }
        // f3 == 6 (C.BEQZ) or 7 (C.BNEZ)
        uint32_t u = (((h >> 12) & 1u) << 8) | (((h >> 10) & 3u) << 3) | (((h >> 5) & 3u) << 6) | (((h >> 3) & 3u) << 1) | (((h >> 2) & 1u) << 5);
        out = enc_b(sext(u, 9), 0u, ((h >> 7) & 7u) + 8u, (f3 == 6u) ? 0u : 1u);
        return true;
    }
    if (q == 2u) {
        uint32_t rd = (h >> 7) & 0x1Fu;
        uint32_t rs2 = (h >> 2) & 0x1Fu;
        uint32_t b12 = (h >> 12) & 1u;
        if (f3 == 0u) { if (b12) return false; out = enc_i(rs2, rd, 1u, rd, 0x13u); return true; }
        if (f3 == 2u) {
            if (rd == 0u) return false;
            uint32_t u = (b12 << 5) | (((h >> 4) & 7u) << 2) | (((h >> 2) & 3u) << 6);
            out = enc_i(u, 2u, 2u, rd, 0x03u);
            return true;
        }
        if (f3 == 4u) {
            if (b12 == 0u) {
                if (rs2 == 0u) { if (rd == 0u) return false; out = enc_i(0u, rd, 0u, 0u, 0x67u); return true; }
                out = enc_r(0x00u, rs2, 0u, 0u, rd);
                return true;
            }
            if (rs2 == 0u) {
                out = (rd == 0u) ? 0x00100073u : enc_i(0u, rd, 0u, 1u, 0x67u);
                return true;
            }
            out = enc_r(0x00u, rs2, rd, 0u, rd);
            return true;
        }
        if (f3 == 6u) {
            uint32_t u = (((h >> 9) & 0xFu) << 2) | (((h >> 7) & 3u) << 6);
            out = enc_s(u, rs2, 2u, 2u, 0x23u);
            return true;
        }
        return false;
    }
    return false;
}

} // namespace evm

EVM_API int32_t evm_run_one(
    int32_t n_segs,
    const uint32_t* seg_vaddr,
    const uint32_t* seg_memsz,
    const uint32_t* seg_filesz,
    const uint32_t* seg_flags,
    const uint8_t* seg_blob,
    const uint32_t* seg_blob_off,
    uint32_t entry_pc,
    const uint32_t* init_regs,   // [32]
    uint32_t buf_base,
    uint32_t buf_len,
    uint8_t* buf_data,           // [buf_len], read/write
    int32_t max_cycles,
    uint32_t* out_regs,          // [32]
    int32_t* out_cycles,
    uint32_t* out_trap_pc,
    uint32_t* out_trap_addr,
    uint32_t* out_buf_written
) {
    using namespace evm;
    std::vector<SegDesc> segs;
    std::vector<std::vector<uint8_t>> rw_bufs;
    segs.reserve(n_segs);
    rw_bufs.reserve(n_segs);
    for (int i = 0; i < n_segs; ++i) {
        uint8_t* rw_ptr = nullptr;
        if ((seg_flags[i] & PF_W) && seg_memsz[i] > 0 && seg_memsz[i] <= MAX_RW_SEG) {
            rw_bufs.emplace_back(seg_memsz[i], 0u);
            auto& b = rw_bufs.back();
            uint32_t copy_sz = (seg_filesz[i] < seg_memsz[i]) ? seg_filesz[i] : seg_memsz[i];
            if (copy_sz > 0) {
                std::memcpy(b.data(), seg_blob + seg_blob_off[i], copy_sz);
            }
            rw_ptr = b.data();
        }
        segs.push_back(SegDesc{
            seg_vaddr[i], seg_memsz[i], seg_filesz[i], seg_flags[i], seg_blob + seg_blob_off[i], rw_ptr
        });
    }
    std::vector<uint8_t> stack(STACK_SIZE, 0);
    std::vector<uint8_t> heap(HEAP_SIZE, 0);
    VM vm{segs.data(), n_segs, stack.data(), heap.data(), buf_base, buf_len, buf_data, 0u};

    uint32_t r[32];
    std::memcpy(r, init_regs, sizeof(r));
    r[0] = 0;
    r[1] = RET_SENTINEL; // ra sentinel
    if (r[2] == 0) r[2] = 0x0004F000u;

    uint32_t pc = entry_pc;
    int32_t status = ST_TIMEOUT;
    uint32_t trap_pc = 0, trap_addr = 0;
    int32_t cyc = 0;

    for (cyc = 0; cyc < max_cycles; ++cyc) {
        if (pc == RET_SENTINEL) {
            status = ST_OK;
            break;
        }
        if ((pc & 1u) != 0) {
            status = ST_UNALIGNED_PC;
            trap_pc = pc; trap_addr = pc;
            break;
        }
        uint16_t h16 = 0;
        if (!vm.fetch_u16(pc, h16)) {
            status = ST_EXEC_FAULT;
            trap_pc = pc; trap_addr = pc;
            break;
        }
        uint32_t insn = 0;
        uint32_t ilen = 4u;
        if ((h16 & 3u) != 3u) {
            ilen = 2u;
            if (!expand_rvc_16(h16, insn)) {
                status = ST_BAD_INSN;
                trap_pc = pc; trap_addr = h16;
                break;
            }
        } else if (!vm.fetch_u32(pc, insn)) {
            status = ST_EXEC_FAULT;
            trap_pc = pc; trap_addr = pc;
            break;
        }
        uint32_t opc = insn & 0x7Fu;
        uint32_t rd  = (insn >> 7) & 0x1Fu;
        uint32_t f3  = (insn >> 12) & 0x7u;
        uint32_t rs1 = (insn >> 15) & 0x1Fu;
        uint32_t rs2 = (insn >> 20) & 0x1Fu;
        uint32_t f7  = (insn >> 25) & 0x7Fu;
        uint32_t next_pc = pc + ilen;

        switch (opc) {
            case 0x37: { // LUI
                if (rd) r[rd] = insn & 0xFFFFF000u;
                break;
            }
            case 0x17: { // AUIPC
                if (rd) r[rd] = pc + (insn & 0xFFFFF000u);
                break;
            }
            case 0x6F: { // JAL
                int32_t imm = sext(
                    (((insn >> 31) & 1u) << 20) |
                    (((insn >> 12) & 0xFFu) << 12) |
                    (((insn >> 20) & 1u) << 11) |
                    (((insn >> 21) & 0x3FFu) << 1),
                    21
                );
                if (rd) r[rd] = pc + ilen;
                next_pc = pc + static_cast<uint32_t>(imm);
                break;
            }
            case 0x67: { // JALR
                int32_t imm = sext((insn >> 20) & 0xFFFu, 12);
                uint32_t target = (r[rs1] + static_cast<uint32_t>(imm)) & ~1u;
                if (rd) r[rd] = pc + ilen;
                next_pc = target;
                break;
            }
            case 0x63: { // BRANCH
                int32_t imm = sext(
                    (((insn >> 31) & 1u) << 12) |
                    (((insn >> 7) & 1u) << 11) |
                    (((insn >> 25) & 0x3Fu) << 5) |
                    (((insn >> 8) & 0xFu) << 1),
                    13
                );
                uint32_t a = r[rs1], b = r[rs2];
                bool take = false;
                if (f3 == 0) take = (a == b);
                else if (f3 == 1) take = (a != b);
                else if (f3 == 4) take = (static_cast<int32_t>(a) < static_cast<int32_t>(b));
                else if (f3 == 5) take = (static_cast<int32_t>(a) >= static_cast<int32_t>(b));
                else if (f3 == 6) take = (a < b);
                else if (f3 == 7) take = (a >= b);
                else { status = ST_BAD_INSN; trap_pc = pc; break; }
                if (take) next_pc = pc + static_cast<uint32_t>(imm);
                break;
            }
            case 0x03: { // LOAD
                int32_t imm = sext((insn >> 20) & 0xFFFu, 12);
                uint32_t addr = r[rs1] + static_cast<uint32_t>(imm);
                int nb = (f3 == 0 || f3 == 4) ? 1 : ((f3 == 1 || f3 == 5) ? 2 : ((f3 == 2) ? 4 : 0));
                if (nb == 0) { status = ST_BAD_INSN; trap_pc = pc; break; }
                uint32_t val = 0;
                if (!vm.read_bytes(addr, nb, val)) {
                    status = ST_OOB_TRAP; trap_pc = pc; trap_addr = addr; break;
                }
                if (f3 == 0) val = static_cast<uint32_t>(sext(val, 8));
                else if (f3 == 1) val = static_cast<uint32_t>(sext(val, 16));
                if (rd) r[rd] = val;
                break;
            }
            case 0x23: { // STORE
                int32_t imm = sext((((insn >> 25) & 0x7Fu) << 5) | ((insn >> 7) & 0x1Fu), 12);
                uint32_t addr = r[rs1] + static_cast<uint32_t>(imm);
                int nb = (f3 == 0) ? 1 : ((f3 == 1) ? 2 : ((f3 == 2) ? 4 : 0));
                if (nb == 0) { status = ST_BAD_INSN; trap_pc = pc; break; }
                if (!vm.write_bytes(addr, nb, r[rs2])) {
                    status = ST_OOB_TRAP; trap_pc = pc; trap_addr = addr; break;
                }
                break;
            }
            case 0x13: { // OP-IMM
                int32_t imm = sext((insn >> 20) & 0xFFFu, 12);
                uint32_t a = r[rs1], uimm = static_cast<uint32_t>(imm), res = 0;
                uint32_t sh = (insn >> 20) & 0x1Fu;
                if (f3 == 0) res = a + uimm;
                else if (f3 == 2) res = (static_cast<int32_t>(a) < imm) ? 1u : 0u;
                else if (f3 == 3) res = (a < uimm) ? 1u : 0u;
                else if (f3 == 4) res = a ^ uimm;
                else if (f3 == 6) res = a | uimm;
                else if (f3 == 7) res = a & uimm;
                else if (f3 == 1) res = a << sh;
                else if (f3 == 5) res = (f7 == 0x20) ? static_cast<uint32_t>(static_cast<int32_t>(a) >> sh) : (a >> sh);
                if (rd) r[rd] = res;
                break;
            }
            case 0x33: { // OP (RV32I + RV32M)
                uint32_t a = r[rs1], b = r[rs2], sh = b & 0x1Fu, res = 0;
                if (f7 == 0x01) { // RV32M
                    if (f3 == 0) { // MUL
                        res = static_cast<uint32_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
                    } else if (f3 == 1) { // MULH (signed x signed >> 32)
                        int64_t prod = static_cast<int64_t>(static_cast<int32_t>(a)) * static_cast<int64_t>(static_cast<int32_t>(b));
                        res = static_cast<uint32_t>(static_cast<uint64_t>(prod) >> 32);
                    } else if (f3 == 2) { // MULHSU (signed x unsigned >> 32)
                        int64_t prod = static_cast<int64_t>(static_cast<int32_t>(a)) * static_cast<int64_t>(static_cast<uint64_t>(b));
                        res = static_cast<uint32_t>(static_cast<uint64_t>(prod) >> 32);
                    } else if (f3 == 3) { // MULHU (unsigned x unsigned >> 32)
                        uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
                        res = static_cast<uint32_t>(prod >> 32);
                    } else if (f3 == 4) { // DIV
                        if (b == 0u) res = 0xFFFFFFFFu;
                        else if (a == 0x80000000u && b == 0xFFFFFFFFu) res = 0x80000000u;
                        else res = static_cast<uint32_t>(static_cast<int32_t>(a) / static_cast<int32_t>(b));
                    } else if (f3 == 5) { // DIVU
                        res = (b == 0u) ? 0xFFFFFFFFu : (a / b);
                    } else if (f3 == 6) { // REM
                        if (b == 0u) res = a;
                        else if (a == 0x80000000u && b == 0xFFFFFFFFu) res = 0u;
                        else res = static_cast<uint32_t>(static_cast<int32_t>(a) % static_cast<int32_t>(b));
                    } else if (f3 == 7) { // REMU
                        res = (b == 0u) ? a : (a % b);
                    } else {
                        status = ST_BAD_INSN; trap_pc = pc; trap_addr = insn; break;
                    }
                } else if (f7 == 0x00) {
                    if (f3 == 0) res = a + b;
                    else if (f3 == 1) res = a << sh;
                    else if (f3 == 2) res = (static_cast<int32_t>(a) < static_cast<int32_t>(b)) ? 1u : 0u;
                    else if (f3 == 3) res = (a < b) ? 1u : 0u;
                    else if (f3 == 4) res = a ^ b;
                    else if (f3 == 5) res = a >> sh;
                    else if (f3 == 6) res = a | b;
                    else if (f3 == 7) res = a & b;
                    else { status = ST_BAD_INSN; trap_pc = pc; trap_addr = insn; break; }
                } else if (f7 == 0x20) {
                    if (f3 == 0) res = a - b;
                    else if (f3 == 5) res = static_cast<uint32_t>(static_cast<int32_t>(a) >> sh);
                    else { status = ST_BAD_INSN; trap_pc = pc; trap_addr = insn; break; }
                } else {
                    status = ST_BAD_INSN; trap_pc = pc; trap_addr = insn; break;
                }
                if (rd) r[rd] = res;
                break;
            }
            case 0x0F: // FENCE (nop)
                break;
            case 0x73: // SYSTEM (support ecall SYS_exit=93 for C unit harnesses)
                if (insn == 0x00000073u && r[17] == 93u) {
                    status = ST_OK;
                    break;
                }
                status = ST_BAD_INSN;
                trap_pc = pc; trap_addr = insn;
                break;
            default:
                status = ST_BAD_INSN;
                trap_pc = pc; trap_addr = insn;
                break;
        }
        r[0] = 0;
        if (status != ST_TIMEOUT) break;
        pc = next_pc;
    }

    std::memcpy(out_regs, r, sizeof(r));
    if (out_cycles) *out_cycles = cyc;
    if (out_trap_pc) *out_trap_pc = trap_pc;
    if (out_trap_addr) *out_trap_addr = trap_addr;
    if (out_buf_written) *out_buf_written = vm.buf_written;
    return status;
}
