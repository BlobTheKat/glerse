import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { minify } from 'terser'

// Pipelines, called from JS the way Gamma's rasteriser calls them: the structs of gm_raster.h are written to the
// memory, then pipeline(tile, mask, frag) runs. Expected pixels are computed in JS.
const read = name => readFileSync(new URL(`../${name}`, import.meta.url), 'utf8')
const load = async (name, strict) => {
  const code = read(name).replace(/^const STRICT = .*$/m, `const STRICT = ${strict}`)
  return import('data:text/javascript;base64,' + Buffer.from(strict ? (await minify(code, JSON.parse(read('terser.json')))).code : code).toString('base64'))
}
const variants = await Promise.all([['strict', true], ['lax', false]].map(async ([label, strict]) =>
  ({ label, ...await load('src/glerse.js', strict), ...await load('src/glerse-tileshader.js', strict) })))

const W = 64, H = 64             // size of every target
const TX = 32, TY = 0            // the tile
const SCRATCH = 1024, TILE = 0x10000, MASK = 0x10100, FRAG = 0x10200, PLANES = 0x10300, BINDINGS = 0x10800, SPRITE = 0x10900
const TARGET = k => 0x20000 + k * 0x10000

const sawtooth = (x, y) => (y & ~1) * W + (x << 1 | (y & 1))
const f32 = Math.fround
// As the pipeline computes them: in f32, rounding halves to even.
const ST = { IF_SET: 1, IF_UNSET: 2, NEVER: 3, UNSET: 4, SET: 8, FLIP: 12 }
const roundEven = x => x - Math.floor(x) == .5 ? 2 * Math.round(x / 2) : Math.round(x)
const unorm8 = x => roundEven(f32(f32(Math.min(Math.max(x, 0), 1)) * 255))
const at = ([v, dx, dy], x, y) => f32(f32(f32(v) + f32(f32(dx) * x)) + f32(f32(dy) * y))

// Sets up the memory for one call on the tile, runs it, and returns the memory. `covered(x, y)` gives the coverage of tile
// pixels. `planes` are [v, dx, dy]: planes[0] is inv_w, and planes[i] is plane i (plane 0, pos.x, is not used). `targets` are [bpp, fill(view, offset, x, y)] or null.
const draw = async (link, config, { covered = () => true, planes, targets, bindings = [], sprite = [], stencil = 0, shared = true, setup }) => {
  const memory = new WebAssembly.Memory({ initial: 32, maximum: 64, shared })
  const view = new DataView(memory.buffer), u32 = (at, x) => view.setUint32(at, x, true), f = (at, x) => view.setFloat32(at, x, true)
  assert.ok(link.scratchSize <= TILE - SCRATCH)
  u32(TILE, TX); u32(TILE + 4, TY); u32(TILE + 8, targets.length)
  targets.forEach((t, k) => {
    u32(TILE + 12 + 4 * k, t ? TARGET(k) : 0); u32(TILE + 44 + 4 * k, TY * W + 2 * TX); u32(TILE + 76 + 4 * k, 2 * W)
    if (t) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) t[1](view, TARGET(k) + sawtooth(x, y) * t[0], x, y)
  })
  for (let qy = 0; qy < 16; qy++) {
    let bits = 0n
    for (let y = 2 * qy; y < 2 * qy + 2; y++) for (let x = 0; x < 32; x++) if (covered(x, y)) bits |= 1n << BigInt(2 * x + (y & 1))
    view.setBigUint64(MASK + 8 * qy, bits, true)
  }
  u32(FRAG, SPRITE); u32(FRAG + 4, BINDINGS)
  ;[0, 4, 8].map((o, i) => f(FRAG + 8 + o, planes[0][i]))
  u32(FRAG + 20, +!!config.perspective); u32(FRAG + 24, 2); u32(FRAG + 28, PLANES); u32(FRAG + 32, planes.length - 1); u32(FRAG + 36, stencil)
  planes.forEach((p, i) => i && p.map((x, j) => typeof x == 'object' ? u32(PLANES + 12 * i + 4 * j, x.bits) : f(PLANES + 12 * i + 4 * j, x)))
  bindings.map((x, i) => f(BINDINGS + 4 * i, x)); sprite.map((x, i) => f(SPRITE + 4 * i, x))
  setup?.(view)
  const { pipeline } = await link({ ...config, memory, scratch: SCRATCH })
  pipeline(TILE, MASK, FRAG)
  return view
}
// Compares each pixel of a target with want(x, y) for those in the tile and covered, and with its fill for the others.
const check = (view, k, bpp, decode, want, fill, covered = () => true) => {
  const bad = []
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const inside = x >= TX && x < TX + 32 && y >= TY && y < TY + 32 && covered(x - TX, y - TY)
    const got = decode(view, TARGET(k) + sawtooth(x, y) * bpp), expected = inside ? want(x - TX, y - TY) : fill(x, y)
    if (got.some((g, i) => Math.abs(g - expected[i]) > 1e-6 * Math.max(1, Math.abs(expected[i])))) bad.push(`(${x}, ${y}): got ${got} want ${expected}`)
  }
  assert.deepEqual(bad.slice(0, 5), [])
}
const rgba8 = (view, at) => [0, 1, 2, 3].map(i => view.getUint8(at + i))
const fillRgba8 = (r, g, b, a) => [4, (view, at) => [r, g, b, a].map((x, i) => view.setUint8(at + i, x))]

const SHADER = `#version 300 es
precision highp float;
in vec2 uv; flat in int id; uniform vec4 tint; uniform float scale; out vec4 color;
void main() { color = vec4(uv * scale, tint.z + float(id) / 8., fract(gl_FragCoord.x / 8.)); }`
// uv = (.01 + .02x, .5 - .01y), in tile pixels
const UV = [[1, 0, 0], [.01, .02, 0], [.5, 0, -.01], [{ bits: 2 }, 0, 0]]
const shade = (x, y) => [f32(at(UV[1], x, y) * .5), f32(at(UV[2], x, y) * .5), .25 + 2 / 8, ((TX + x + .5) / 8) % 1]
const INPUTS = { uv: 1, id: { plane: 3, flat: true } }, UNIFORMS = { tint: { bindings: 0 }, scale: { sprite: 4 } }
const BINDINGS_DATA = [.1, .2, .25, .4], SPRITE_DATA = [9, .5]

for (const { label, parse, builtins: { es300Fragment }, pipeline } of variants) {
  const prepare = (src = SHADER) => pipeline(parse(src, es300Fragment))

  test(`${label}: inputs, uniforms and coverage`, async () => {
    const link = prepare(), covered = (x, y) => (x * 7 + y * 3) % 5 != 0 && y != 9
    for (const shared of [true, false]) {
      const view = await draw(link, { inputs: INPUTS, uniforms: UNIFORMS, targets: [{ format: 'rgba8unorm' }] },
        { covered, planes: UV, targets: [fillRgba8(1, 2, 3, 4)], bindings: BINDINGS_DATA, sprite: SPRITE_DATA, shared })
      check(view, 0, 4, rgba8, (x, y) => shade(x, y).map(unorm8), () => [1, 2, 3, 4], covered)
    }
  })

  test(`${label}: compile() returns the module of the link, and gl_FrontFacing from gm_frag`, async () => {
    const link = prepare(`out vec4 color; void main() { color = gl_FrontFacing ? vec4(1, 0, 0, 1) : vec4(0, 0, 1, 1); }`), black = fillRgba8(0, 0, 0, 0)
    for (const [frontFacing, front, want] of [['frag', 0, 0], ['frag', 1, 1], ['frag', 7, 1], [false, 1, 0], [true, 0, 1], [undefined, 0, 1]]) {
      const config = { frontFacing, targets: [{ format: 'rgba8unorm' }] }
      const view = await draw(link, config, { planes: [[1, 0, 0]], targets: [black], setup: view => view.setUint32(FRAG + 40, front, true) })
      check(view, 0, 4, rgba8, () => want ? [255, 0, 0, 255] : [0, 0, 255, 255], () => [0, 0, 0, 0])
      for (const shared of [true, false]) {
        const { bytes } = await link({ ...config, memory: new WebAssembly.Memory({ initial: 1, maximum: 2, shared }), scratch: 0 }), alone = link.compile({ ...config, shared })
        assert.ok(alone instanceof Uint8Array); assert.ok(WebAssembly.validate(alone)); assert.deepEqual(alone, bytes)
      }
    }
  })

  test(`${label}: perspective and derivatives`, async () => {
    const link = prepare(`in vec2 uv; out vec4 color; void main() { color = vec4(uv, dFdx(uv.x) * 10., dFdy(uv.y) * 10.); }`)
    // inv_w = 1 + x / 32, and the planes give uv / w.
    const invW = (x, y) => 1 + x / 32, u = (x, y) => .01 * x, v = (x, y) => .3 + .02 * y
    const planes = [[1, 1 / 32, 0], [0, .01 / 1, 0], [.3, .3 / 32, .02]]
    // So uv = (.01x / (1 + x / 32), (.3 + .3x / 32 + .02y) / (1 + x / 32)): only v is linear along x.
    const view = await draw(link, { perspective: true, inputs: { uv: 1 }, targets: [{ format: 'rgba32float' }] },
      { planes, targets: [[16, () => {}]] })
    const value = (x, y) => [u(x, y) / invW(x, y), (.3 + .3 * x / 32 + .02 * y) / invW(x, y)]
    const decode = (view, at) => [0, 1, 2, 3].map(i => view.getFloat32(at + 4 * i, true))
    const bad = []
    for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) {
      const got = decode(view, TARGET(0) + sawtooth(TX + x, y) * 16), [a, b] = value(x, y), qx = x & ~1, qy = y & ~1
      const want = [a, b, (value(qx + 1, y)[0] - value(qx, y)[0]) * 10, (value(x, qy + 1)[1] - value(x, qy)[1]) * 10]
      if (got.some((g, i) => Math.abs(g - want[i]) > 1e-5)) bad.push(`(${x}, ${y}): got ${got} want ${want}`)
    }
    assert.deepEqual(bad.slice(0, 5), [])
  })

  test(`${label}: blending and write masks`, async () => {
    const link = prepare()
    const blend = { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } }
    const view = await draw(link, { inputs: INPUTS, uniforms: UNIFORMS, targets: [{ format: 'rgba8unorm', blend, writeMask: 0b0111 }] },
      { planes: UV, targets: [fillRgba8(100, 150, 200, 50)], bindings: BINDINGS_DATA, sprite: SPRITE_DATA })
    check(view, 0, 4, rgba8, (x, y) => {
      const s = shade(x, y), a = s[3], d = [100, 150, 200].map(c => c / 255)
      return [...d.map((c, i) => unorm8(s[i] * a + c * (1 - a))), 50]
    }, () => [100, 150, 200, 50])
  })

  test(`${label}: formats`, async () => {
    const link = prepare()
    const formats = {
      bgra8unorm: [4, (v, at) => [2, 1, 0, 3].map(i => v.getUint8(at + i) / 255), 1 / 255],
      r8unorm: [1, (v, at) => [v.getUint8(at) / 255], 1 / 255],
      rg8snorm: [2, (v, at) => [0, 1].map(i => v.getInt8(at + i) / 127), 1 / 127],
      rgba16float: [8, (v, at) => [0, 1, 2, 3].map(i => v.getFloat16 ? v.getFloat16(at + 2 * i, true) : half(v.getUint16(at + 2 * i, true))), 1e-3],
      rg32float: [8, (v, at) => [0, 1].map(i => v.getFloat32(at + 4 * i, true)), 1e-7],
      rgba16unorm: [8, (v, at) => [0, 1, 2, 3].map(i => v.getUint16(at + 2 * i, true) / 65535), 1 / 65535]
    }
    const half = h => (h >> 15 ? -1 : 1) * ((h >> 10 & 31) ? 2 ** ((h >> 10 & 31) - 15) * (1 + (h & 1023) / 1024) : (h & 1023) * 2 ** -24)
    for (const [format, [bpp, decode, tolerance]] of Object.entries(formats)) {
      const view = await draw(link, { inputs: INPUTS, uniforms: UNIFORMS, targets: [{ format }] },
        { planes: UV, targets: [[bpp, (v, at) => { for (let i = 0; i < bpp; i++) v.setUint8(at + i, 0x5a) }]], bindings: BINDINGS_DATA, sprite: SPRITE_DATA })
      const bad = [], untouched = [...decode(new DataView(new Uint8Array(16).fill(0x5a).buffer), 0)]
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const got = decode(view, TARGET(0) + sawtooth(x, y) * bpp), inside = x >= TX && y < 32
        const want = inside ? shade(x - TX, y).slice(0, got.length) : untouched.slice(0, got.length)
        if (got.some((g, i) => !(Math.abs(g - want[i]) <= tolerance) && !(g != g && want[i] != want[i]))) bad.push(`${format} (${x}, ${y}): got ${got} want ${want}`)
      }
      assert.deepEqual(bad.slice(0, 5), [])
    }
  })

  test(`${label}: integer targets`, async () => {
    const link = prepare(`flat in int id; layout(location = 0) out uvec4 a; layout(location = 1) out ivec2 b;
      void main() { a = uvec4(gl_FragCoord.xy, id, 300); b = ivec2(-int(gl_FragCoord.x), 70000); }`)
    const view = await draw(link, { inputs: { id: 3 }, targets: [{ format: 'rgba8uint' }, { format: 'rg16sint' }] },
      { planes: UV, targets: [[4, () => {}], [4, () => {}]] })
    check(view, 0, 4, rgba8, (x, y) => [TX + x, TY + y, 2, 300 & 255], () => [0, 0, 0, 0])
    check(view, 1, 4, (v, at) => [v.getInt16(at, true), v.getInt16(at + 2, true)], (x, y) => [-(TX + x), 70000 << 16 >> 16], () => [0, 0])
  })

  test(`${label}: depth test and write`, async () => {
    const link = prepare()
    // depth = 1e-19 * inv_w = 1e-19 * (1 + x / 64), against 1e-19 * 1.15 in the buffer.
    const planes = [[1, 1 / 64, 0], ...UV.slice(1)], stored = f32(1.15e-19), depthAt = x => f32(f32(1 + x / 64) * f32(1e-19))
    for (const [depthCompare, passes] of [['greater', x => depthAt(x) > stored], ['less-equal', x => depthAt(x) <= stored]]) {
      const view = await draw(link, {
        inputs: INPUTS, uniforms: UNIFORMS, targets: [{ format: 'rgba8unorm' }, { format: 'depth32float', depthCompare, depthWriteEnabled: true }]
      }, { planes, targets: [fillRgba8(0, 0, 0, 0), [4, (v, at) => v.setFloat32(at, stored, true)]], bindings: BINDINGS_DATA, sprite: SPRITE_DATA })
      const covered = x => passes(x)
      check(view, 0, 4, rgba8, (x, y) => shade(x, y).map(unorm8), () => [0, 0, 0, 0], covered)
      check(view, 1, 4, (v, at) => [v.getFloat32(at, true)], x => [depthAt(x)], () => [stored], covered)
    }
  })

  test(`${label}: gl_FragDepth, discard and stencil`, async () => {
    const link = prepare(`in vec2 uv; out vec4 color; void main() { if (uv.x < .185) discard; color = vec4(1); gl_FragDepth = uv.y; }`)
    // d24s8: depth .45 everywhere, stencil 5 with bit 3 set in the left half. The state is IF_SET | FLIP on bit 3;
    // depth must be greater than .45. The bit flips on every lane that does not discard, even where a test fails.
    const config = { inputs: { uv: 1 }, targets: [{ format: 'r8unorm' }, { format: 'depth24plus-stencil8', depthCompare: 'greater', depthWriteEnabled: true }] }
    // uv = (.01 + .02x, .9 - .02y): lanes with x < 9 discard, so the quads at x = 8 are split.
    const planes = [[1, 0, 0], [.01, .02, 0], [.9, 0, -.02]], d45 = Math.round(.45 * 0xffffff), old = x => 5 | (x < 16 ? 8 : 0)
    const view = await draw(link, config, {
      planes, stencil: ST.IF_SET | ST.FLIP | 3 << 4, targets: [[1, (v, at) => v.setUint8(at, 0)], [4, (v, at, x) => v.setUint32(at, d45 << 8 | old(x - TX), true)]]
    })
    const runs = x => x >= 9, depth = y => f32(.9 - .02 * y), passes = (x, y) => runs(x) && x < 16 && depth(y) > .45
    check(view, 0, 1, (v, at) => [v.getUint8(at)], () => [255], () => [0], passes)
    check(view, 1, 4, (v, at) => [v.getUint32(at, true) >>> 8, v.getUint8(at)],
      (x, y) => [passes(x, y) ? Math.round(depth(y) * 0xffffff) : d45, runs(x) ? old(x) ^ 8 : old(x)], x => [d45, old(x - TX)])
  })

  test(`${label}: every stencil state`, async () => {
    // As gm_stencil_test and gm_stencil_write, on one lane.
    const passes = (s, state) => { const set = s >> (state >> 4 & 7) & 1; return !(state & 1 && !set) && !(state & 2 && set) }
    const written = (s, state) => { const m = 1 << (state >> 4 & 7); return s ^ (m & ((state & 8 ? ~s : 0) | (state & 4 ? s : 0))) }
    const link = prepare(`out vec4 color; void main() { color = vec4(1, .5, 0, 1); }`)
    const covered = (x, y) => (x + 2 * y) % 7 != 3, old = (x, y) => (x * 13 + y * 7) & 255
    const states = [0, ST.IF_SET, ST.IF_UNSET, ST.NEVER, ST.SET, ST.UNSET, ST.FLIP, ST.IF_SET | ST.SET, ST.IF_UNSET | ST.FLIP, ST.NEVER | ST.UNSET]
    await Promise.all(states.flatMap(op => [0, 5, 7].map(async bit => {
      const state = op | bit << 4
      const view = await draw(link, { targets: [{ format: 'rgba8unorm' }, { format: 'stencil8' }] },
        { covered, planes: UV, stencil: state, targets: [fillRgba8(0, 0, 0, 0), [1, (v, at, x, y) => v.setUint8(at, old(x, y))]] })
      check(view, 0, 4, rgba8, () => [255, 128, 0, 255], () => [0, 0, 0, 0], (x, y) => covered(x, y) && passes(old(TX + x, TY + y), state))
      check(view, 1, 1, (v, at) => [v.getUint8(at)], (x, y) => [written(old(TX + x, TY + y), state) & 255], (x, y) => [old(x, y)], covered)
    })))
  })

  test(`${label}: several targets, an empty slot and the output's location`, async () => {
    const link = prepare(`in vec2 uv; layout(location = 1) out vec4 second; layout(location = 0) out vec4 first;
      void main() { first = vec4(uv, 0, 1); second = vec4(1, uv.yx, 0); }`)
    const view = await draw(link, { inputs: { uv: 1 }, targets: [{ format: 'rgba8unorm' }, { format: 'rgba8unorm' }, { format: 'rgba8unorm', output: 'first' }] },
      { planes: UV, targets: [fillRgba8(9, 9, 9, 9), null, fillRgba8(9, 9, 9, 9)] })
    const uv = (x, y) => [at(UV[1], x, y), at(UV[2], x, y)]
    check(view, 0, 4, rgba8, (x, y) => [...uv(x, y), 0, 1].map(unorm8), () => [9, 9, 9, 9])
    check(view, 2, 4, rgba8, (x, y) => [...uv(x, y), 0, 1].map(unorm8), () => [9, 9, 9, 9])
  })

  test(`${label}: globals, textures and the static memory of each instance`, async () => {
    const link = prepare(`in vec2 uv; uniform sampler2D tex; uniform sampler2DArray layers; uniform float layer; out vec4 color; float table[20] = float[](${Array.from({ length: 20 }, (_, i) => i + '.').join()});
      float count; void main() { count += 1.; color = texture(tex, uv) * table[int(uv.x * 40.)] / 20. + texture(layers, vec3(uv, layer)) * .5 + count / 255.; }`)
    // One texture comes from the sprite's record, the other from the bindings of the draw.
    const A = 0x40000, B = 0x41000, pointer = at => new Float32Array(new Uint32Array([at]).buffer)[0]
    const descriptor = (v, at, width, height, layers, bpp, texel) => {
      const S = width + 1 & ~1, R = height + 1 & ~1
      ;[0, width, height, layers, 1].map((x, i) => v.setUint32(at + 4 * i, x, true)); v.setFloat32(at + 24, 65535, true); v.setUint32(at + 28, at + 64, true)
      for (let l = 0; l < layers; l++) for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) texel(at + 64 + (l * S * R + (y & ~1) * S + (x << 1 | y & 1)) * bpp, x, y, l)
    }
    const setup = v => {
      descriptor(v, A, 5, 3, 1, 4, (at, x, y) => [x * 50, y * 100, 7, 255].map((c, i) => v.setUint8(at + i, c)))
      descriptor(v, B, 3, 4, 2, 1, (at, x, y, l) => v.setUint8(at, l * 100 + x * 10 + y))
    }
    const view = await draw(link, {
      inputs: { uv: 1 }, uniforms: { tex: { sprite: 0 }, layers: { bindings: 4 }, layer: { bindings: 8 } }, textures: { tex: 'rgba8unorm', layers: 'r8unorm' }, targets: [{ format: 'rgba8unorm' }]
    }, { covered: x => x < 8, planes: UV, targets: [fillRgba8(0, 0, 0, 0)], sprite: [pointer(A)], bindings: [0, pointer(B), 1], setup })
    check(view, 0, 4, rgba8, (x, y) => {
      const [u, v] = [at(UV[1], x, y), at(UV[2], x, y)], k = Math.trunc(f32(u * 40)) / 20, i = Math.floor(v * 3), j = Math.floor(v * 4)
      const a = [Math.floor(u * 5) * 50 / 255, i * 100 / 255, 7 / 255, 1], b = [(100 + Math.floor(u * 3) * 10 + j) / 255, 0, 0, 1]
      return a.map((c, i) => unorm8(c * k + b[i] * .5 + 1 / 255))
    }, () => [0, 0, 0, 0], x => x < 8)
  })

  test(`${label}: invariant expressions are hoisted out of the quads`, async () => {
    // tint.x * scale + 1., tint.y + scale (in a function), sqrt(tint.z) * float(id) (in a branch) and k[id % 3] * scale
    // only read uniforms and the flat id. The loop's index makes k[(id + i) % 3] vary.
    const link = prepare(`in vec2 uv; flat in int id; uniform vec4 tint; uniform float scale; uniform float k[3]; out vec4 color;
      float f(float x) { return x * (tint.y + scale); }
      void main() {
        float g = tint.x * scale + 1., a = 0.;
        for (int i = 0; i < 3; i++) a += k[(id + i) % 3] * .1;
        if (uv.x > .3) a += sqrt(tint.z) * float(id);
        color = vec4(f(uv.x), g * .1, a, k[id % 3] * scale);
      }`)
    const k = [2, 3, 5], id = 2, [tx, ty] = BINDINGS_DATA, scale = SPRITE_DATA[1]
    const view = await draw(link, { inputs: INPUTS, uniforms: { ...UNIFORMS, k: { bindings: 16 } }, targets: [{ format: 'rgba32float' }] },
      { planes: UV, targets: [[16, () => {}]], bindings: [...BINDINGS_DATA, ...k], sprite: SPRITE_DATA })
    const loop = [0, 1, 2].reduce((a, i) => f32(a + f32(k[(id + i) % 3] * f32(.1))), 0), g = f32(f32(f32(tx) * scale) + 1)
    check(view, 0, 16, (v, at) => [0, 1, 2, 3].map(i => v.getFloat32(at + 4 * i, true)), (x, y) => {
      const u = at(UV[1], x, y)
      return [f32(u * f32(f32(ty) + scale)), f32(g * f32(.1)), u > .3 ? f32(loop + id * .5) : loop, f32(k[id % 3] * scale)]
    }, () => [0, 0, 0, 0])

    assert.equal(link.invariants, 4)
    const invariants = src => prepare(`in float x; uniform float s; out vec4 color; void main() { color = ${src}; }`).invariants
    assert.deepEqual(['vec4(s)', 'vec4(x * 2.)', 'vec4(s * 2.)', 'vec4(s * x, s + 1., 2. * 3., 0)'].map(invariants), [0, 0, 1, 1])
  })

  test(`${label}: the entry inline: return, discard in a function, and globals in locals or memory`, async () => {
    // total only main uses, so it's a local, reset for each quad. color and calls are also used by paint(), so they stay
    // in memory.
    const link = prepare(`in vec2 uv; out vec4 color; float total = 1.; int calls;
      void paint(float v) { calls++; color.g = v; if (v > .6) discard; }
      void main() {
        total += uv.y;
        color = vec4(.1, 0, 0, 1);
        if (uv.x > .5) { color.b = total * .5; return; }
        paint(uv.x + .3);
        color.r = float(calls) * .25;
        return;
        color = vec4(0);
      }`)
    const view = await draw(link, { inputs: { uv: 1 }, targets: [{ format: 'rgba32float' }] }, { planes: UV, targets: [[16, () => {}]] })
    const uv = (x, y) => [at(UV[1], x, y), at(UV[2], x, y)], kept = (x, y) => uv(x, y)[0] > .5 || f32(uv(x, y)[0] + f32(.3)) <= f32(.6)
    check(view, 0, 16, (v, at) => [0, 1, 2, 3].map(i => v.getFloat32(at + 4 * i, true)), (x, y) => {
      const [u, v] = uv(x, y)
      return u > .5 ? [f32(.1), 0, f32(f32(1 + v) * .5), 1] : [.25, f32(u + f32(.3)), 0, 1]
    }, () => [0, 0, 0, 0], kept)
  })

  test(`${label}: 8-bit unorm targets saturate, with NaN as 0`, async () => {
    const link = prepare(`in vec2 uv; out vec4 color; void main() { color = vec4(uv.x * 4. - 1., -uv.y, intBitsToFloat(-1), 1e30); }`)
    const covered = (x, y) => (x + 3 * y) % 4 != 1
    for (const [format, order] of [['rgba8unorm', [0, 1, 2, 3]], ['bgra8unorm', [2, 1, 0, 3]]]) {
      const view = await draw(link, { inputs: { uv: 1 }, targets: [{ format }] }, { covered, planes: UV, targets: [fillRgba8(7, 7, 7, 7)] })
      check(view, 0, 4, (v, at) => order.map(i => v.getUint8(at + i)), (x, y) => [unorm8(f32(f32(at(UV[1], x, y) * 4) - 1)), 0, 0, 255], () => [7, 7, 7, 7], covered)
    }
  })

  test(`${label}: rgb and packed targets`, async () => {
    const link = prepare(`in vec2 uv; out vec4 color; void main() { color = vec4(uv * 1.5, uv.x * uv.y, .6); }`), B = 0x5a5a5a5a
    const shade = (x, y) => { const u = at(UV[1], x, y), v = at(UV[2], x, y); return [f32(u * 1.5), f32(v * 1.5), f32(u * v), f32(.6)] }
    const half = h => (h >> 10 & 31 ? 2 ** ((h >> 10 & 31) - 15) * (1 + (h & 1023) / 1024) : (h & 1023) * 2 ** -24)
    // Bytes per pixel, then [bits, position] for each channel, and whether they are floats.
    const formats = { rgb565unorm: [2, [[5, 11], [6, 5], [5, 0]]], rgba4unorm: [2, [[4, 12], [4, 8], [4, 4], [4, 0]]], rgb5a1unorm: [2, [[5, 11], [5, 6], [5, 1], [1, 0]]],
      rgb10a2unorm: [4, [[10, 0], [10, 10], [10, 20], [2, 30]]], rg11b10ufloat: [4, [[11, 0], [11, 11], [10, 22]], true], rgb8unorm: [4, [[8, 0], [8, 8], [8, 16]]] }
    const blend = { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'zero' } }
    for (const [format, [bpp, fields, isFloat]] of Object.entries(formats)) for (const [state, writeMask] of [[null, 15], [blend, 0b1101]]) {
      const view = await draw(link, { inputs: { uv: 1 }, targets: [{ format, blend: state, writeMask }] }, { planes: UV, targets: [[bpp, (v, at) => bpp == 2 ? v.setUint16(at, B & 0xffff, true) : v.setUint32(at, B, true)]] })
      const bad = [], value = (word, [bits, at]) => { const x = word >>> at & 2 ** bits - 1; return isFloat ? half(x << 15 - bits) : x / (2 ** bits - 1) }
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const at = TARGET(0) + sawtooth(x, y) * bpp, word = bpp == 2 ? view.getUint16(at, true) : view.getUint32(at, true), old = bpp == 2 ? B & 0xffff : B, src = shade(x - TX, y)
        const inside = x >= TX && y < 32
        if (format == 'rgb8unorm' && word >>> 24 != 0x5a) bad.push('padding')
        fields.forEach((f, c) => {
          const d = value(old, f), want = !inside || !(writeMask >> c & 1) ? d : Math.max(state && c < 3 ? src[c] * src[3] + d * (1 - src[3]) : src[c], 0)
          // Small floats are rounded twice.
          const step = isFloat ? 2 ** (Math.floor(Math.log2(want || 1e-9)) - f[0] + 5) : 1 / (2 ** f[0] - 1), clamped = isFloat ? want : Math.min(want, 1)
          if (!(Math.abs(value(word, f) - clamped) <= (inside && writeMask >> c & 1 ? step * (isFloat ? .535 : .502) : 1e-9))) bad.push(`${format} (${x}, ${y}) channel ${c}: got ${value(word, f)} want ${clamped}`)
        })
      }
      assert.deepEqual(bad.slice(0, 5), [])
    }
    if (label == 'strict') await assert.rejects(draw(link, { targets: [{ format: 'rgb9e5ufloat' }] }, { planes: UV, targets: [null] }), /cannot be drawn to/)
  })
}
