// node test/wgsl/bench.mjs [backend.js ...]: how long the backends take to link the test programs, by default
// src/glerse-wgsl.js and dst/glerse-wgsl.min.js. Does nothing when `npm test` runs it.
import { resolve } from 'node:path'
import { parse, builtins } from '../../src/glerse.js'
import { cases } from './cases.mjs'
import { fuzz } from './fuzz.mjs'

if (!process.env.NODE_TEST_CONTEXT) {
  const irs = []
  for (const c of [...cases, ...fuzz(40000, 60)]) {
    try { irs.push([parse(c.vs, builtins.es300Vertex), parse(c.fs, builtins.es300Fragment)]) }
    catch {}
  }
  const files = process.argv.length > 2 ? process.argv.slice(2).map(f => resolve(f))
    : ['src/glerse-wgsl.js', 'dst/glerse-wgsl.min.js'].map(f => new URL(`../../${f}`, import.meta.url).href)
  const backends = await Promise.all(files.map(async f => [f, await import(f)]))
  const times = new Map(files.map(f => [f, []]))
  // Alternates between the backends, so that both run under the same conditions.
  for (let round = 0; round < 60; round++) for (const [f, { linkWGSL }] of backends) {
    const start = performance.now()
    for (const [vs, fs] of irs) {
      try { linkWGSL(vs, fs) }
      catch {}
    }
    times.get(f).push(performance.now() - start)
  }
  for (const [f, t] of times) {
    const sorted = t.slice(20).sort((a, b) => a - b)   // after warming up
    console.log(`${f.split('/').pop()}: median ${sorted[20].toFixed(1)} ms, fastest ${sorted[0].toFixed(1)} ms, for ${irs.length} programs`)
  }
}
