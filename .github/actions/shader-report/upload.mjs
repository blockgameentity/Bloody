import { DefaultArtifactClient } from '@actions/artifact'
import { resolve } from 'node:path'
const file = resolve('shaders-report.json')
new DefaultArtifactClient().uploadArtifact('shaders-report', [file], process.cwd())
  .catch(error => { console.error(error); process.exitCode = 1 })
