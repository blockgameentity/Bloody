"""scripts/spirv_mix.py <module.dis> [label]: the final SPIR-V of one kernel by cost class, whole function and the
hottest (innermost, largest) structured loop. `eff` leaves out what costs nothing on a GPU compiler (bitcasts,
composite extract/construct, labels, branches, merges, phis, pointer conversion, variables). Idiom rows count the
emulation patterns the emitter leaves (legacy multiply guard, typed-descriptor decode, PCF, waterfall broadcast)."""
import re
import sys
from collections import Counter

FREE = {'OpBitcast', 'OpCompositeExtract', 'OpCompositeConstruct', 'OpLabel', 'OpBranch', 'OpSelectionMerge',
        'OpLoopMerge', 'OpPhi', 'OpConvertUToPtr', 'OpAccessChain', 'OpImage', 'OpReturn', 'OpUnreachable',
        'OpVariable', 'OpNop', 'OpFunction', 'OpFunctionEnd', 'OpFunctionParameter', 'OpVectorShuffle',
        'OpUConvert', 'OpBitFieldUExtract'}
CLASS = [
    ('mem_global', lambda o, l: o == 'OpLoad' and 'Aligned' in l),
    ('mem_global_st', lambda o, l: o == 'OpStore' and 'Aligned' in l),
    ('var_ld_st', lambda o, l: o in ('OpLoad', 'OpStore')),
    ('tex', lambda o, l: o.startswith('OpImage') and o != 'OpImage'),
    ('subgroup', lambda o, l: o.startswith('OpGroupNonUniform')),
    ('call', lambda o, l: o == 'OpFunctionCall'),
    ('ctrl', lambda o, l: o in ('OpBranchConditional', 'OpSwitch', 'OpKill')),
    ('select', lambda o, l: o == 'OpSelect'),
    ('compare', lambda o, l: re.match(r'Op(F|I|U|S)?(Ord|Unord)?(Less|Greater|Equal|NotEqual)', o[2:] and o) is not None),
    ('float_alu', lambda o, l: o in ('OpFMul', 'OpFAdd', 'OpFSub', 'OpFDiv', 'OpFNegate', 'OpConvertSToF', 'OpConvertUToF',
                                     'OpConvertFToU', 'OpConvertFToS', 'OpFMod', 'OpFRem') or (o == 'OpExtInst' and ' %float ' in l)),
    ('bool_alu', lambda o, l: o.startswith('OpLogical')),
]


def cls(op, line):
    for name, f in CLASS:
        if f(op, line):
            return name
    return 'int_alu'


def parse(path):
    body, inmain = [], False
    for l in open(path):
        if re.search(r'= OpFunction |^\s+OpFunction ', l):
            inmain = '%main = OpFunction' in l
        if inmain:
            body.append(l.rstrip('\n'))
    return body


def op_of(l):
    m = re.match(r'\s*(?:%\S+ = )?(Op\w+)', l)
    return m.group(1) if m else None


def loops(body):
    lab = {}
    for i, l in enumerate(body):
        m = re.match(r'\s*(%\w+) = OpLabel', l)
        if m:
            lab[m.group(1)] = i
    out = []
    for i, l in enumerate(body):
        m = re.search(r'OpLoopMerge (%\w+) ', l)
        if m:
            j = i
            while not re.match(r'\s*%\w+ = OpLabel', body[j]):
                j -= 1
            out.append((j, lab.get(m.group(1), i)))
    return out


def mix(seg):
    c, idi = Counter(), Counter()
    for l in seg:
        op = op_of(l)
        if not op:
            continue
        c['all'] += 1
        if op in FREE:
            c['free'] += 1
            continue
        c['eff'] += 1
        c[cls(op, l)] += 1
        if 'float_1_17549435en38' in l and op == 'OpFOrdLessThan':
            idi['legacy_mul_zero_test'] += 1
        if op == 'OpIEqual' and 'int_1162434166' in l:
            idi['view_magic_test'] += 1
        if op == 'OpGroupNonUniformBallot':
            idi['ballot(readfirstlane/waterfall)'] += 1
        if op == 'OpGroupNonUniformShuffle':
            idi['shuffle'] += 1
        if op in ('OpImageQuerySizeLod', 'OpImageQueryLevels'):
            idi['image_query'] += 1
        if op in ('OpImageGather', 'OpImageDrefGather'):
            idi['gather(pcf)'] += 1
        if op == 'OpExtInst' and re.search(r'\bFract\b', l):
            idi['fract(pcf)'] += 1
        if op == 'OpFunctionCall':
            idi['call'] += 1
        if op == 'OpUGreaterThan' and 'int_65535' in l:
            idi['loop_limit_test'] += 1
        if op == 'OpBitwiseAnd' and 'int_262143' in l:
            idi['view_index_mask'] += 1
        if op == 'OpExtInst' and re.search(r'\b(FAbs)\b', l):
            idi['fabs'] += 1
    return c, idi


def show(name, seg):
    c, idi = mix(seg)
    print(f"{name}: {c['all']} lines/insts, {c['eff']} effective ({100 * c['eff'] // max(c['all'], 1)}%)")
    print('   ' + ', '.join(f"{k} {v}" for k, v in c.most_common() if k not in ('all', 'eff', 'free')))
    print('   idioms: ' + ', '.join(f"{k} {v}" for k, v in idi.most_common()))


if __name__ == '__main__':
    path = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else path
    body = parse(path)
    print(f"== {label}")
    show('main', body)
    ls = loops(body)
    # the innermost loop that holds most of the code
    best = max(ls, key=lambda r: r[1] - r[0]) if ls else None
    inner = [r for r in ls if best and best[0] < r[0] < best[1] and r[1] - r[0] > 2000]
    if inner:
        best = max(inner, key=lambda r: r[1] - r[0])
    if best:
        show(f'hot loop (lines {best[0]}..{best[1]})', body[best[0]:best[1]])
        show('outside the hot loop', body[:best[0]] + body[best[1]:])
