"""scripts/spirv_dups.py <module.dis>: pure instructions of main that repeat an identical (opcode, type, operands)
expression, split by whether an earlier copy dominates (here: appears earlier in the same or an enclosing region, an
upper bound) -- how much a SPIR-V level value numbering could still remove. Memory, calls, phis, variables left out."""
import re
import sys
from collections import Counter

PURE_SKIP = {'OpLoad', 'OpStore', 'OpPhi', 'OpFunctionCall', 'OpVariable', 'OpLabel', 'OpBranch', 'OpBranchConditional',
             'OpSelectionMerge', 'OpLoopMerge', 'OpAccessChain', 'OpFunction', 'OpFunctionEnd', 'OpReturn', 'OpUnreachable'}
lines = open(sys.argv[1]).read().split('\n')
start = next(i for i, l in enumerate(lines) if '%main = OpFunction' in l)
rep = {}
seen = {}
dups = Counter()
total = 0
for l in lines[start:]:
    m = re.match(r'\s*(%\S+) = (Op\w+) (\S+)\s*(.*)$', l)
    if not m:
        continue
    rid, op, ty, rest = m.groups()
    if op in PURE_SKIP or op.startswith('OpImage') or op.startswith('OpGroup') or op.startswith('OpAtomic'):
        continue
    args = tuple(rep.get(a, a) for a in rest.split())
    key = (op, ty, args)
    total += 1
    if key in seen:
        rep[rid] = seen[key]
        dups[op] += 1
    else:
        seen[key] = rid
print(f"pure instructions {total}, exact repeats of an earlier identical expression {sum(dups.values())} ({100*sum(dups.values())//max(total,1)}%)")
print(', '.join(f"{k} {v}" for k, v in dups.most_common(12)))
