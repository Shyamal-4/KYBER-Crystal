#!/usr/bin/env python3
"""Static check of the compiled GPU code for secret-dependent control flow.

  nvcc ... -lineinfo -cubin src/kyber_kernels.cu -o k.cubin
  nvdisasm -g -c k.cubin > k.dis            (nvdisasm ships with the CUDA toolkit)
  python3 tools/check_sass.py k.dis

Method: for every kernel, build the control-flow graph of the SASS and run a flow-sensitive forward taint
analysis. Taint sources are all memory loads (LDG/LDL/LDS/LD), shuffles and atomics -- i.e. anything that
might hold secret data. Kernel parameters, thread/block indices and immediates are untainted, so loop
counters and the `i < n` guard stay clean. Every conditional BRA/EXIT/RET/CALL (and BRX/JMX) whose
predicate is tainted is a data-dependent branch. The script reports those whose source line lies inside a
function that handles secrets (SECRET_FUNCS: compare/select, CBD, compression, message encode/decode,
modular arithmetic, NTT, ...). Expected: none. Public, data-dependent code (rejection sampling of the public
matrix A, the key checks, `status` handling) is listed separately for review.

Limits: static, over-approximate (a clean result is meaningful, a flagged line needs a human) and blind to
data-dependent memory addresses, variable instruction latency and hardware behaviour. It cannot prove
constant time on a GPU. See SECURITY.md.
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# functions whose bodies handle secret values (name -> header); line ranges are derived from the sources
SECRET_FUNCS = {
    "include/kyber_common.h": ["ct_barrier", "ct_verify", "ct_cmov", "secure_zero", "mod_q", "csubq", "fq_mul", "fq_add",
                               "fq_sub", "div_q", "compress_d", "decompress_d"],
    "include/kyber_poly.h": ["poly_compress", "poly_decompress", "poly_frommsg", "poly_tomsg", "poly_cbd", "poly_getnoise",
                             "poly_add", "poly_sub", "poly_basemul_acc", "poly_tobytes", "bytes_encode", "bytes_decode"],
    "include/kyber_ntt.h": ["ntt_alu", "invntt_alu", "ntt_gemm_fwd", "ntt_gemm_inv", "gemm_combine", "gemm_put_limbs"],
}
COND = re.compile(r"^\s*/\*[0-9a-f]+\*/\s+@!?U?P\w+\s+(BRA|EXIT|RET|CALL|JMP|JMX|BRX|BREAK|BSYNC|SYNC)\b|^\s*/\*[0-9a-f]+\*/\s+(BRX|JMX)\b")
FILE = re.compile(r'//## File "([^"]+)", line (\d+)')
FUNC = re.compile(r"Function : |\.text\.(\S+)")


def func_ranges(rel, names):
    """name -> (first_line, last_line) of its definition in the header."""
    lines = (ROOT / rel).read_text().splitlines()
    out = {}
    for n in names:
        for i, l in enumerate(lines):
            if re.search(r"\b" + re.escape(n) + r"\s*\(", l) and ("KY_HD" in l or "static" in l or "KY_INLINE" in l) and "{" in "".join(lines[i:i + 3]):
                depth, j, started = 0, i, False
                while j < len(lines):
                    depth += lines[j].count("{") - lines[j].count("}")
                    started = started or "{" in lines[j]
                    if started and depth <= 0:
                        break
                    j += 1
                out[n] = (i + 1, j + 1)
                break
    return out


INS = re.compile(r"^\s*/\*([0-9a-f]+)\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)((?:\.[A-Za-z0-9_]+)*)\s*(.*?)\s*;")
LABEL = re.compile(r"^\s*([.$A-Za-z_][\w.$]*):\s*$")
TARGET = re.compile(r"`\(([^)\s]+)\)")
REG = re.compile(r"\b(UR\d+|R\d+|UP\d+|P\d+)\b")
CONDOPS = ("BRA", "EXIT", "RET", "CALL", "JMP", "BREAK", "BSYNC", "SYNC")
NO_DEST = ("BRA", "EXIT", "RET", "CALL", "BAR", "BSSY", "BSYNC", "WARPSYNC", "MEMBAR", "NOP", "DEPBAR", "BRX", "JMX",
           "SYNC", "YIELD", "ERRBAR", "CCTL", "BREAK", "BMOV")


def is_source(op):
    return op.startswith(("LDG", "LDL", "LDS", "LD.", "SHFL", "ATOM", "RED")) or op == "LD"


def parse(lines):
    """-> (instructions, label->index). Each instruction: dict(op, pred, dst, src, line, text, targets)."""
    ins, labels, cur = [], {}, ("?", 0)
    for l in lines:
        m = LABEL.match(l)
        if m:
            labels[m.group(1)] = len(ins)
            continue
        m = FILE.search(l)
        if m:
            cur = (m.group(1), int(m.group(2)))
            continue
        m = INS.match(l)
        if not m:
            continue
        _, pred, op, mods, rest = m.groups()
        ops = [o.strip() for o in re.split(r",(?![^\[]*\])", rest)] if rest else []
        isp = lambda o: bool(re.fullmatch(r"!?U?P(\d+|T)", o))
        if op in NO_DEST or op.startswith(("ST", "BAR")):
            dst, src = [], REG.findall(rest)
        else:
            nd = 0
            if ops and (re.fullmatch(r"U?R(\d+|Z)", ops[0]) or isp(ops[0])):
                nd = 1
                if op.endswith("SETP") or op.startswith("PSETP"):
                    while nd < len(ops) and nd < 2 and isp(ops[nd]):
                        nd += 1
                elif len(ops) > 1 and isp(ops[1]) and re.fullmatch(r"U?R\d+", ops[0]):
                    nd = 2                      # carry-out predicate
                elif len(ops) > 1 and isp(ops[0]) and re.fullmatch(r"U?R\d+", ops[1]):
                    nd = 2                      # e.g. LOP3.LUT P2, R13, ... writes a predicate and a register
            dst = REG.findall(" ".join(ops[:nd]))
            src = [r for o in ops[nd:] for r in REG.findall(o)]
        dst = set(dst)
        if op == "CS2R" and ".32" not in mods:
            mods += ".64"                      # CS2R writes a register pair unless .32
        if any(x in mods for x in (".WIDE", ".64", ".128")):
            for d in list(dst):
                if re.fullmatch(r"R\d+", d):
                    n = int(d[1:])
                    dst |= {f"R{n + 1}"} | ({f"R{n + 2}", f"R{n + 3}"} if ".128" in mods else set())
        pr = REG.findall(pred) if pred else []
        ins.append(dict(op=op, mods=mods, pred=pr, dst=dst, src=set(src) | set(pr), line=cur, text=l.strip(),
                        targets=TARGET.findall(rest), idx=len(ins)))
    return ins, labels


def analyse(ins, labels):
    """Flow-sensitive taint over the CFG. Returns (instructions that branch on a tainted predicate, coverage)."""
    n = len(ins)
    succ = [[] for _ in range(n)]
    ret_sites = [i + 1 for i, x in enumerate(ins) if x["op"] == "CALL" and i + 1 < n]
    for i, x in enumerate(ins):
        nxt = [i + 1] if i + 1 < n else []
        tg = [labels[t] for t in x["targets"] if t in labels]
        if x["op"] == "BRA":
            succ[i] = tg + (nxt if x["pred"] else [])
        elif x["op"] == "EXIT":
            succ[i] = nxt if x["pred"] else []
        elif x["op"] == "RET":
            succ[i] = ret_sites + (nxt if x["pred"] else [])      # return to any call site (conservative)
        elif x["op"] == "CALL":
            succ[i] = tg + nxt                                    # enter the routine; also fall through
        elif x["op"] == "BSSY":
            succ[i] = nxt + tg                                    # reconvergence point is reachable
        elif x["op"] in ("BRX", "JMX"):
            succ[i] = list(range(n))                              # unknown targets: give up precision
        else:
            succ[i] = nxt
    state = [None] * n                                            # taint set at entry of instruction i
    state[0] = frozenset()
    work = [0]

    def run():
        while work:
            i = work.pop()
            t = set(state[i])
            x = ins[i]
            if is_source(x["op"]) or (x["src"] & t):
                t |= x["dst"]
            elif x["dst"] and not x["pred"]:
                t -= x["dst"]
            out = frozenset(t)
            for j in succ[i]:
                new = out if state[j] is None else state[j] | out
                if state[j] != new:
                    state[j] = new
                    work.append(j)

    run()
    reached = sum(1 for v in state if v is not None)
    # Anything the CFG could not reach (unrecognised control flow) is analysed too, starting from the
    # pessimistic assumption that every register holds loaded data, so it can only cause extra reports.
    allregs = frozenset([f"R{k}" for k in range(256)] + [f"P{k}" for k in range(8)] + [f"UR{k}" for k in range(64)])
    for i in range(n):
        if state[i] is None:
            state[i] = allregs
            work.append(i)
            run()
    res = []
    for i, x in enumerate(ins):
        cond = (x["pred"] and x["op"] in CONDOPS) or x["op"] in ("BRX", "JMX")
        if cond and (set(x["pred"]) & state[i] or (x["op"] in ("BRX", "JMX") and x["src"] & state[i])):
            res.append(x)
    return res, (reached, n)


def main(path):
    ranges = {rel: func_ranges(rel, names) for rel, names in SECRET_FUNCS.items()}

    def secret_func(f, ln):
        for rel, rr in ranges.items():
            if f.endswith(rel):
                for n, (a, b) in rr.items():
                    if a <= ln <= b:
                        return n
        return None

    kernels, name, buf = {}, None, []
    for line in open(path, errors="replace"):
        m = re.match(r"\s*\.global\s+(\S+)", line)
        if m:
            if name:
                kernels[name] = buf
            name, buf = m.group(1), []
        elif name:
            buf.append(line)
    if name:
        kernels[name] = buf

    bad = 0
    cov = []
    print(f"{'kernel':<46}{'cond. branches':>15}{'on loaded data':>16}{'in secret code':>16}")
    for k, lines in sorted(kernels.items()):
        ins, labels = parse(lines)
        ncond = sum(1 for i in ins if (i["pred"] and i["op"] in CONDOPS) or i["op"] in ("BRX", "JMX"))
        fl, (reached, total) = analyse(ins, labels)
        cov.append((reached, total))
        by = {}
        for i in fl:
            sf = secret_func(*i["line"])
            by.setdefault((i["line"][0].split("/")[-1], i["line"][1], sf), []).append(i)
        nsec = sum(len(v) for (fn, ln, sf), v in by.items() if sf)
        print(f"{k[:44]:<46}{ncond:>15}{len(fl):>16}{nsec:>16}")
        for (fn, ln, sf), v in sorted(by.items(), key=lambda kv: (kv[0][2] is None, kv[0][0], kv[0][1])):
            if sf:
                bad += len(v)
                print(f"     !! {fn}:{ln} in secret function {sf}() x{len(v)}: {v[0]['text']}")
            else:
                print(f"        {fn}:{ln} x{len(v)} (public code)")
    r, t = sum(a for a, _ in cov), sum(b for _, b in cov)
    print(f"\ncontrol-flow coverage: {r}/{t} instructions reached from the kernel entry ({100.0 * r / max(t, 1):.2f}%); "
          f"the rest was analysed pessimistically (all registers assumed to hold loaded data)")
    print("RESULT:", "PASS: no branch on loaded data inside secret-handling functions" if not bad else
          f"FAIL: {bad} branch(es) on loaded data inside secret-handling functions -- review")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
