// blood-lang.org website: Cloudflare Worker + Workers Static Assets.
//
//   bun run build
//   thermite plan --stage dev
//   thermite apply --stage dev --yes
//
// Pass THERMITE_BACKEND=r2://<account-id>/thermite-state for shared remote state.

const STAGES = {
  dev: {
    accountId: "d8e944f537ceef3f06a5bd3aec1d7a53",
    worker: "blood-dev-site",
    host: "dev.blood-lang.org",
    zone: "dev.blood-lang.org",
    extraHosts: [],
  },
  production: {
    accountId: "15d29c8639fd3733b1b5486a2acfd968",
    worker: "blood-production-site",
    host: "blood-lang.org",
    zone: "blood-lang.org",
    extraHosts: ["www.blood-lang.org"],
  },
}

const target = STAGES[thermite.stage]
if (!target) throw new Error(`unsupported stage ${thermite.stage}; use dev or production`)

const cf = thermite.plugin("github.com/anomalyco/thermite/plugins/cloudflare@d4fdb23da1bc37dbb0fb740f762094994614773e", {
  accountId: target.accountId,
})

const worker = cf.workers.Script("site", {
  name: target.worker,
  code: thermite.asset("./dist/worker"),
  main: "index.js",
  assets: thermite.asset("./dist/assets"),
  assetsConfig: { runWorkerFirst: true },
  compatibilityDate: "2026-10-13",
  bindings: {
    ASSETS: { type: "assets" },
    CANONICAL_HOST: { type: "plain_text", text: target.host },
  },
})

cf.workers.Subdomain("site", { script: worker.name, enabled: false, previewsEnabled: false })

const zone = cf.zones.getZone({ name: target.zone })
cf.workers.Domain("site", { zoneId: zone.id, hostname: target.host, script: worker.name })
for (const host of target.extraHosts) {
  cf.workers.Domain(`site-${host}`, { zoneId: zone.id, hostname: host, script: worker.name })
}

export const url = `https://${target.host}`
export const workerName = worker.name