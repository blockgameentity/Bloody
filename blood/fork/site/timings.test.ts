import {expect, test} from "bun:test"
import {benchmarks, passPatterns, versus, type Run} from "./timings"

const report = await benchmarks(process.env.HOME_TIMING_CACHE ?? "./dist/home-src")
test("the results keep every loss and tie", () => {
  const suites = [report.grep, report.tools, report.compression, report.json, report.numbers, report.images]
  const losses = [...suites, report.size].map(({rows}) => rows.filter(r => !r.tie && r.blood > r.rival).map(r => r.label))
  expect(suites.map(({rows}) => rows.filter(r => r.tie).map(r => r.label))).toEqual([["code","name","rare name"],[],[],["twitter"],["3D mesh"],["WebP photo","write a JPEG"]])
  expect(losses).toEqual([[],[],[],[],[],[],[]])
  expect(report.compression.rows.map(r => r.label)).toEqual(
    ["level 1, +4.3%","level 6, −1.1%","level 9, −2.3%","decompress"])
  expect(report.compression.l6Size).toBe("1.1% smaller")
  for (const {rows} of [...suites, report.size]) for (const {label} of rows) expect(label.length).toBeLessThanOrEqual(22)
})

const arm = {name:"blood", is_baseline:true, disqualified:false, stats:{median_s:1}, hw:{cycles_median:1}, parity:{matches_baseline:true}, speedup:null}
const rival = {...arm, name:"c", is_baseline:false, stats:{median_s:2}, hw:{cycles_median:2}, speedup:{Slower:{ratio:.5,ci_lo:.4,ci_hi:.6}}}
const run: Run = {host:{os:"Linux",arch:"x86_64"}, parity_checked:true, parity_ok:true, config:{runs:10,locked:true,hw:true,order:"ABBA",max_load:0.25}, results:[arm,rival]}
test("refuse unchecked, unlocked or disqualified results, and call a tie a tie", () => {
  expect(versus("x",run,"blood","c")).toEqual({label:"x",blood:1000,rival:2000,tie:false})
  for (const cfg of [{runs:12}, {order:"random"}, {max_load:0.5}])
    expect(versus("x",{...run, config:{...run.config,...cfg}},"blood","c")).toEqual({label:"x",blood:1000,rival:2000,tie:false})
  const inconclusive = {...rival, speedup:{Inconclusive:{ratio:.5,ci_lo:.4,ci_hi:1.1}}}
  const bad: Run[] = [
    {...run, parity_checked:false}, {...run, parity_ok:false}, {...run, config:{...run.config,locked:false}},
    {...run, config:{...run.config,runs:3}}, {...run, config:{...run.config,runs:9}}, {...run, config:{...run.config,runs:10.5}},
    {...run, config:{...run.config,order:"sequential"}},
    {...run, config:{...run.config,max_load:null}}, {...run, config:{...run.config,max_load:0.51}},
    {...run, config:{...run.config,max_load:0}}, {...run, config:{...run.config,max_load:NaN}},
    {...run, results:[arm,{...rival,disqualified:true}]}, {...run, results:[arm,{...rival,stats:{median_s:.5}}]},
  ]
  for (const close of [inconclusive, {...rival, hw:{cycles_median:.9}}])
    expect(versus("x",{...run, results:[arm,close]},"blood","c").tie).toBe(true)
  for (const each of bad) expect(() => versus("x",each,"blood","c")).toThrow()
})

test("divides multi-pass receipt medians by the command pass count and rejects mismatches", () => {
  const a10 = {...arm, command: "./out/img-blood dec 10 - photo.webp", stats: {median_s: 0.2}}
  const r10 = {...rival, command: "./out/img-c dec 10 - photo.webp", stats: {median_s: 0.4}}
  const r5 = {...rival, command: "./out/img-c dec 5 - photo.webp", stats: {median_s: 0.4}}
  expect(versus("img", {...run, results: [a10, r10]}, "blood", "c", passPatterns.image)).toEqual({label: "img", blood: 20, rival: 40, tie: false})
  expect(() => versus("img", {...run, results: [a10, r5]}, "blood", "c", passPatterns.image)).toThrow()
  expect(() => versus("img", {...run, results: [arm, rival]}, "blood", "c", passPatterns.image)).toThrow()
  expect(report.compression.rows[3]!.blood).toBeCloseTo(315.26, 1)
  expect(report.json.rows[0]!.blood).toBeCloseTo(0.884, 2)
  expect(report.numbers.rows[0]!.blood).toBeCloseTo(1.458, 2)
  expect(report.images.rows[0]!.blood).toBeCloseTo(25.76, 1)
  expect(report.images.rows[1]!.label).toBe("lossless WebP, libwebp")
})
