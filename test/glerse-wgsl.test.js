// Tests of src/glerse-wgsl.js. Always run:
//   - the interface: options, define(), linking and errors
//   - a snapshot of all output for test/wgsl/cases.mjs and random programs. UPDATE_SNAPSHOT=1 writes a new one, after a
//     change that is meant to change the output
//   - naga, if `deno` is installed, validates the WGSL
// With WGSL_GPU=1, also runs each program in WebGL2 and its WGSL in WebGPU, in headless Chrome, and compares the pixels.
// WGSL_FUZZ sets how many random programs that uses besides the cases (100), CHROME the browser.
import test from 'node:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { spawnSync } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { parse, builtins, define } from '../src/glerse.js'
import { toWGSL, linkWGSL } from '../src/glerse-wgsl.js'
import { build } from '../build.js'
import { cases } from './wgsl/cases.mjs'
import { fuzz } from './wgsl/fuzz.mjs'

const TO = toWGSL, LINK = linkWGSL

const { es300, es300Vertex: V, es300Fragment: F } = builtins
const fragment = { stage: 'fragment' }
const programs = [...cases, ...fuzz(20000, 300), ...fuzz(30000, 300, true)]
// The WGSL of each module that a test made, for naga.
const modules = []
const keep = (name, ...codes) => codes.forEach(code => modules.push([name, code]))

// ---- Interface ----

const effect = define(`#define PI 3.14159265
struct Surface { vec3 albedo; float roughness; }; const int LAYERS = 3; const float LIMIT;
uniform float uTime; uniform Camera { mat4 view; bool flag; }; inout Surface surface; out vec4 color; in vec3 normal;
float noise(vec2 p); genType wobble(genType x, float amount); genType sin(genType x, int octaves);
void light(const in Surface s, out vec3 result); vec4 sampleIt(sampler2D s, vec2 v); float helper(float x) { float y = x; y *= uTime; return y + noise(vec2(y)); }`, es300)
const effectSource = `uniform float a; uniform sampler2D tex; const float K = noise(vec2(1.)); float L = noise(vec2(1., 2.)) + K;
void main() { surface.albedo *= wobble(vec3(uTime), PI) * sin(normal, 2) + sin(normal); light(surface, surface.albedo); float w[LAYERS]; w[1] = helper(LIMIT);
 noise(vec2(1)); if (flag) color = view[1] * w[1] * K * L * a + sampleIt(tex, normal.xy); }`
const effectOptions = {
  functions: { noise: 'my_noise', wobble: (x, a) => `${x} * ${a}`, 'sin(vec3, int)': 'sin_octaves', sampleIt: (t, s, v) => `textureSampleLevel(${t}, ${s}, ${v}, 0.0)` },
  variables: { LIMIT: '4.5' },
  prelude: 'fn my_noise(p: vec2f) -> f32 { return p.x; }\nfn sin_octaves(x: vec3f, n: i32) -> vec3f { return x * f32(n); }\nfn light(s: Surface, r: ptr<function, vec3f>) { *r = s.albedo; }\nstruct w { x: f32 }'
}

test('wgsl: built-ins from define()', () => {
  const ir = parse(effectSource, effect)
  const library = toWGSL(ir, effectOptions), stage = toWGSL(ir, { ...effectOptions, stage: 'fragment' })
  keep('define', library.code, stage.code)
  assert.match(library.code, RegExp(`fn ${library.initFunction}\\(\\) \\{`))
  assert.equal(stage.initFunction, null)
  assert.match(library.code, /my_noise\(vec2f\(1\.0\)\);/)
  assert.match(library.code, /\* 3\.1415927\) \* sin_octaves\(\w+, 2\)/)
  assert.match(library.code, RegExp(`${library.names['helper(float)']}\\(4\\.5\\)`))
  // The prelude uses the struct from define() and its member by their names.
  assert.match(library.code, /struct Surface \{\n  albedo: vec3f,/)
  assert.throws(() => toWGSL(ir), /has no (body|value)/)
  assert.throws(() => toWGSL(ir, { ...effectOptions, variables: {} }), /Constant 'LIMIT' has no value/)
})

test('wgsl: options', () => {
  const vs = parse('out vec2 b; out vec3 a; void main() { a = vec3(1); b = a.xy; gl_Position = vec4(a, 1); }', V)
  const fs = parse('in vec3 a; out vec4 c; void main() { c = a.xyzz; }', F)
  const v = toWGSL(vs, { stage: 'vertex' }), f = toWGSL(fs, { ...fragment, varyings: v.varyings })
  keep('varyings', v.code, f.code)
  assert.deepEqual(v.varyings, { b: 0, a: 1 })
  assert.match(f.code, /@location\(1\) \w+: vec3f/)
  const named = toWGSL(fs, { ...fragment, group: 2, entryPoint: 'fs' })
  assert.match(named.code, /fn fs\(/)
  const flipped = linkWGSL(vs, fs, { flipY: true, convertDepth: false })
  assert.match(flipped.vertex, /vec4f\((\w+)\.x, -\1\.y, \1\.z, \1\.w\)/)
  const toy = toWGSL(parse('uniform vec3 iResolution; void mainImage(out vec4 o, in vec2 p) { o = vec4(p / iResolution.xy, dFdx(p.x), 1); }', F))
  keep('no stage', toy.code)
  assert.match(toy.code, RegExp(`fn ${toy.names['mainImage(vec4, vec2)']}\\(\\w+: ptr<function, vec4f>, \\w+: vec2f\\)`))
  keep('empty', toWGSL(parse('void main() {}', F), fragment).code, toWGSL(parse('void main() {}', V), { stage: 'vertex' }).code)
})

test('wgsl: resources', () => {
  const r = linkWGSL(parse('uniform mat4 m; uniform B { vec4 x; float y[2]; } b[2]; void main() { gl_Position = m[0] + b[1].x; }', V),
    parse('uniform float t; uniform sampler2D s; uniform sampler2DShadow d; out vec4 c; void main() { c = texture(s, vec2(t)) * texture(d, vec3(t)) + gl_FragCoord; }', F))
  keep('resources', r.vertex, r.fragment)
  assert.deepEqual(r.buffers.map(b => [b.name, b.binding, b.size, b.members.map(m => `${m.name}@${m.offset}`).join()]),
    [['uniforms', 0, 80, 'm@0,t@64,gl_ViewportHeight@68'], ['B[1]', 1, 48, 'x@0,y@16']])
  assert.deepEqual(r.textures.map(t => [t.name, t.binding, t.samplerBinding, t.sampleType, t.viewDimension]),
    [['s', 2, 3, 'float', '2d'], ['d', 4, 5, 'depth', '2d']])
})

test('wgsl: uniforms are matched between the stages', () => {
  const vs = u => parse(`${u} void main() { gl_Position = s.a; }`, V), fs = u => parse(`${u} out vec4 c; void main() { c = t.a; }`, F)
  const buffers = (a, b) => {
    const r = linkWGSL(vs(a), fs(b))
    keep('matching', r.vertex, r.fragment)
    return r.buffers.map(x => x.name + ':' + x.members.map(m => m.name))
  }
  assert.deepEqual(buffers('uniform B { vec4 a; } s;', 'uniform B { vec4 a; } t;'), ['B:a'])
  assert.deepEqual(buffers('struct S { vec4 a; }; uniform S s;', 'struct S { vec4 a; }; uniform S t;'), ['uniforms:s,t'])
  assert.deepEqual(buffers('uniform X { vec4 a; } s;', 'uniform Y { vec4 a; } t;'), ['X:a', 'Y:a'])
  assert.throws(() => buffers('uniform B { vec4 a; } s;', 'uniform B { float z; vec4 a; } t;'), /different types/)
  assert.throws(() => linkWGSL(parse('uniform vec4 t; void main() { gl_Position = t; }', V),
    parse('uniform vec3 t; out vec4 c; void main() { c = t.xyzz; }', F)), /different types/)
  const old = vs('uniform B { vec4 a; } s;')
  delete old.structs[0].block
  assert.throws(() => toWGSL(old, { stage: 'vertex' }), /older version/)
})

test('wgsl: errors', () => {
  const vs = parse('out vec3 a; void main() { a = vec3(1); }', V)
  assert.throws(() => toWGSL(parse('float f(); void main() { f(); }', F), fragment), /no definition/)
  assert.throws(() => toWGSL(parse('void f() {}', F), fragment), /no main/)
  assert.throws(() => toWGSL(parse('void main() {}', F), { stage: 'compute' }), /Unknown stage/)
  assert.throws(() => linkWGSL(vs, parse('in vec4 z; out vec4 c; void main() { c = z; }', F)), /does not declare 'z'/)
  assert.throws(() => linkWGSL(vs, parse('in vec4 a; out vec4 c; void main() { c = a; }', F)), /different types/)
  assert.throws(() => toWGSL(parse('in vec4 a, b; out vec4 o; void main() { o = a + b; }', F), { ...fragment, varyings: { a: 3 } }), /No location for 'b'/)
  assert.throws(() => toWGSL(parse('uniform sampler2D s[3]; out vec4 o; void main() { for (int i = 0; i < 3; i++) o += texture(s[i], vec2(0)); }', F), fragment), /constant indices/)
  assert.throws(() => toWGSL(parse('uniform sampler2D s; uniform ivec2 o; out vec4 c; void main() { c = textureOffset(s, vec2(0), o); }', F), fragment), /not a constant expression/)
})

test('wgsl: names', () => {
  // GLSL names that WGSL reserves are not used, nor those of the caller.
  const { code, names } = toWGSL(parse(`struct fn { float let; float f32; vec2 __x; float texture_2d; }; uniform fn loop;
    float __a, _, input, i16, textureLoad; float vec3f(float min, float var) { float t = min++; return t + var; }
    void main() { input = vec3f(i16, loop.let + loop.f32 + loop.__x.x + loop.texture_2d) + __a + _ + textureLoad; }`, F),
    { prelude: 'fn a() {}\nstruct b { x: f32 }\nconst c = 1.0;\nvar<private> d: f32;' })
  keep('names', code)
  assert.deepEqual(names, { 'vec3f(float, float)': 'e', 'main()': 'f' })
  assert.equal(code.match(/^(fn|struct|const|var<private>) \w+/gm).join(), 'fn a,struct b,const c,var<private> d,struct s,struct r,'
    + 'var<private> g,var<private> h,var<private> i,var<private> j,var<private> k,fn e,fn f')
  assert.match(code, /struct s \{\n  @align\(16\) a: f32,\n  b: f32,\n  c: vec2f,\n  d: f32,\n\}/)
})

// ---- Snapshot ----

// Everything that the functions return for a program, with and without options.
const translate = (program, { toWGSL, linkWGSL } = { toWGSL: TO, linkWGSL: LINK }) => {
  let vs, fs
  try {
    vs = parse(program.vs, V)
    fs = parse(program.fs, F)
  }
  catch { return }
  const result = {}
  for (const [tag, options] of [['', {}], ['options ', { flipY: true, convertDepth: false, group: 1, entryPoint: 'go' }]]) {
    const run = (name, f) => {
      try { result[tag + name] = f() }
      catch (e) { result[tag + name] = 'throws ' + e.message }
    }
    run('link', () => linkWGSL(vs, fs, options))
    run('library', () => toWGSL(fs, options))
    run('vertex', () => toWGSL(vs, { ...options, stage: 'vertex' }))
    run('fragment', () => toWGSL(fs, { ...options, stage: 'fragment' }))
  }
  return result
}

const SNAPSHOT = new URL('wgsl/snapshot.json', import.meta.url)
test('wgsl: output is as in the snapshot', () => {
  const hashes = {}
  for (const program of programs) {
    const result = translate(program)
    if (!result) continue
    hashes[program.name] = createHash('sha256').update(JSON.stringify(result)).digest('hex').slice(0, 16)
    const { link } = result
    if (typeof link == 'object') keep(program.name, link.vertex, link.fragment)
  }
  if (process.env.UPDATE_SNAPSHOT || !existsSync(SNAPSHOT)) return writeFileSync(SNAPSHOT, JSON.stringify(hashes, null, 1) + '\n')
  const want = JSON.parse(readFileSync(SNAPSHOT, 'utf8'))
  const changed = Object.keys({ ...want, ...hashes }).filter(name => want[name] != hashes[name])
  assert.deepEqual(changed, [], 'Programs whose output changed. Run with UPDATE_SNAPSHOT=1 if that is intended')
})

// ---- Lax build ----

test('wgsl: the lax build has no checks, and translates correct input in the same way', async () => {
  const code = await build({ STRICT: false }, 'src/glerse-wgsl.js')
  assert.doesNotMatch(code, /throw|Error/)
  assert.ok(code.length < (await build({}, 'src/glerse-wgsl.js')).length - 1000)
  const lax = await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64'))
  for (const program of programs) {
    const strict = translate(program), loose = translate(program, lax)
    if (strict) for (const k in strict) if (typeof strict[k] != 'string') assert.deepEqual(loose[k], strict[k], `${program.name}: ${k}`)
  }
  // Incorrect input only has to end, with a result or anything thrown.
  const vs = parse('out vec3 a; void main() { a = vec3(1); }', V)
  for (const run of [
    () => lax.toWGSL(parse('float f(); void main() { f(); }', F), fragment), () => lax.toWGSL(parse('void f() {}', F), fragment),
    () => lax.toWGSL(parse('void main() {}', F), { stage: 'compute' }), () => lax.linkWGSL(vs, parse('in vec4 z; out vec4 c; void main() { c = z; }', F)),
    () => lax.linkWGSL(vs, parse('in vec4 a; out vec4 c; void main() { c = a; }', F)),
    () => lax.toWGSL(parse('uniform sampler2D s[3]; out vec4 o; void main() { for (int i = 0; i < 3; i++) o += texture(s[i], vec2(0)); }', F), fragment),
    () => lax.toWGSL(parse('uniform sampler2D s; uniform ivec2 o; out vec4 c; void main() { c = textureOffset(s, vec2(0), o); }', F), fragment),
    () => lax.toWGSL(parse(effectSource, effect)), () => lax.toWGSL(parse('void main() { switch (1.5) { case 1: break; } }', F), fragment)
  ]) try { run() } catch {}
})

// ---- naga ----

const deno = spawnSync('deno', ['--version']).status == 0
test('wgsl: naga accepts the output', { skip: !deno && 'deno is not installed', timeout: 120000 }, () => {
  const dir = mkdtempSync(join(tmpdir(), 'glerse-wgsl-'))
  try {
    const file = join(dir, 'modules.json')
    writeFileSync(file, JSON.stringify(modules))
    const naga = new URL('wgsl/naga.ts', import.meta.url).pathname
    const r = spawnSync('deno', ['run', '-A', '--unstable-webgpu', naga, file], { encoding: 'utf8', timeout: 110000, killSignal: 'SIGKILL' })
    assert.match(r.stdout, new RegExp(`naga \\{ ok: ${modules.length}, bad: 0 \\}`), r.stdout + r.stderr)
  }
  finally { rmSync(dir, { recursive: true, force: true }) }
})

// ---- WebGL2 against WebGPU ----

test('wgsl: WebGPU draws what WebGL2 draws', { skip: !process.env.WGSL_GPU && 'set WGSL_GPU=1 to run', timeout: 1800000 }, async () => {
  const { launch } = await import('./wgsl/chrome.mjs')
  const browser = await launch(), failures = []
  try {
    for (const program of [...cases, ...fuzz(50000, +(process.env.WGSL_FUZZ ?? 100))]) for (const flipY of [false, true]) {
      let result
      try {
        const x = linkWGSL(parse(program.vs, V), parse(program.fs, F), { flipY })
        result = await browser.both({ ...program, x, flipY })
      }
      catch (e) { result = 'throws ' + e.message }
      if (!/^ok/.test(result)) failures.push(`${program.name}${flipY ? ' (flipY)' : ''}: ${result.slice(0, 300)}`)
    }
  }
  finally { await browser.close() }
  assert.deepEqual(failures, [])
})
