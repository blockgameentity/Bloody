#!/usr/bin/env python3
"""Patched copies of CS_GenerateShadowMasks_HairOnly (0c9f3d9ebbfdbfb6) for VICTORY_SPIRV_OVERRIDE.

The kernel leaves its shadow filter when the one probe tap of all 64 lanes gives the same value, and then keeps the
average of three taps. Modes: `probe` = lanes that leave take the probe's value instead of the average;
`stay` = nobody leaves, the ring filter always runs. See docs/status/hair-squares-2026-12-26.md.

    scripts/shell python3 -I scripts/hair_exit_probe.py <module.spv> <mode> <out dir>
"""
import re
import subprocess
import sys
from pathlib import Path

NAME = "compute-0c9f3d9ebbfdbfb6.spv"
EXITS = 2
ID = r"(%\w+)"


def one(pattern, lines, what):
    """The last line that matches, searched upwards."""
    for i in range(len(lines) - 1, -1, -1):
        m = re.fullmatch(pattern, lines[i])
        if m:
            return i, m
    sys.exit(f"no {what}: not the module this script knows")


def patch(lines, mode):
    text = [l.strip() for l in lines]
    true = next((l.split()[0] for l in text if re.search(r"= OpConstantTrue ", l)), None)
    thirds = [l.split()[0] for l in text if re.search(r"= OpConstant %\w+ 0\.33333334", l)]
    if len(thirds) != 1 or true is None:
        sys.exit("constants not found")
    out, done = list(lines), []
    for i in range(3, len(text) - 1):
        if not text[i].startswith("OpSelectionMerge"):
            continue
        br = re.fullmatch(rf"OpBranchConditional {ID} {ID} {ID}", text[i + 1])
        ne = re.fullmatch(rf"{ID} = OpINotEqual {ID} {ID} {ID}", text[i - 1])
        add = re.fullmatch(rf"{ID} = OpIAdd {ID} {ID} {ID}", text[i - 2])
        if not (br and ne and add and br[1] == ne[1] and ne[3] == add[1] and "OpBitCount" in text[i - 3]):
            continue
        if br[3] != text[i].split()[1]:
            continue
        # The compare with the first lane's probe is right above; elsewhere there is none this close.
        near = text[max(0, i - 60):i]
        eq = [re.fullmatch(rf"{ID} = OpFOrdEqual {ID} {ID} {ID}", l) for l in near]
        eq = [m for m in eq if m]
        if len(eq) != 1:
            continue
        both = next((m for l in near if (m := re.fullmatch(rf"{ID} = OpLogicalAnd {ID} {ID} {re.escape(eq[0][1])}", l))), None)
        if not both:
            continue
        probe, active = eq[0][4], both[3]
        at, _ = one(rf"{ID} = OpExtInst %\w+ %\w+ Fma {thirds[0]} {ID} %\w+", text[:i], "average of three taps")
        avg = text[at].split()[0]
        store = next((l for l in text[at:at + 6] if re.fullmatch(rf"OpStore %\w+ {re.escape(avg)}", l)), None)
        if store is None or i - at > 900:
            sys.exit(f"the average above line {i} is not stored where expected")
        done.append((i, br, probe, active, store.split()[1], text[at].split()[3]))
    if len(done) != EXITS:
        sys.exit(f"{len(done)} exits found, {EXITS} expected: not the module this script knows")
    for n, (i, br, probe, active, var, flt) in reversed(list(enumerate(done))):
        boolean = re.fullmatch(rf"{ID} = OpINotEqual {ID} .*", text[i - 1])[2]
        print(f"exit {n}: line {i + 1}, probe {probe}, lane {active}, average in {var}")
        if mode == "stay":
            out[i + 1] = f"OpBranchConditional {true} {br[2]} {br[3]}"
        else:
            p = f"%hx{n}_"
            out[i:i] = [
                f"{p}old = OpLoad {flt} {var}",
                f"{p}leave = OpLogicalNot {boolean} {br[1]}",
                f"{p}take = OpLogicalAnd {boolean} {p}leave {active}",
                f"{p}new = OpSelect {flt} {p}take {probe} {p}old",
                f"OpStore {var} {p}new",
            ]
    return out


def main():
    if len(sys.argv) != 4 or sys.argv[2] not in ("probe", "stay"):
        sys.exit(__doc__)
    src, mode, dst = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    dis = subprocess.run(["spirv-dis", "--raw-id", "--no-header", src], check=True, capture_output=True, text=True).stdout
    asm = "\n".join(patch(dis.splitlines(), mode)) + "\n"
    dst.mkdir(parents=True, exist_ok=True)
    out = dst / NAME
    env = ["--target-env", "vulkan1.4"]
    subprocess.run(["spirv-as", *env, "-", "-o", out], input=asm, check=True, text=True)
    subprocess.run(["spirv-val", *env, "--scalar-block-layout", out], check=True)
    print(f"{out}: valid")


if __name__ == "__main__":
    main()
