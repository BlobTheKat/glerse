import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { minify } from 'terser'

// Texture functions on gm_texture descriptors, compared with a scalar implementation of the rules of GLES 3.0 in JS.
const read = name => readFileSync(new URL(`../${name}`, import.meta.url), 'utf8')
const load = async (name, strict) => {
  const code = read(name).replace(/^const STRICT = .*$/m, `const STRICT = ${strict}`)
  return import('data:text/javascript;base64,' + Buffer.from(strict ? (await minify(code, JSON.parse(read('terser.json')))).code : code).toString('base64'))
}
const variants = await Promise.all([['strict', true], ['lax', false]].map(async ([label, strict]) =>
  ({ label, strict, ...await load('src/glerse.js', strict), ...await load('src/glerse-tileshader.js', strict) })))
const LANES = [0, 1, 2, 3]
let seed = 1
const rnd = () => (seed = Math.imul(seed, 1103515245) + 12345 & 0x7fffffff) / 0x7fffffff
const int = n => Math.floor(rnd() * n)

// Gamma's options
const UP = 1, DOWN = 2, MIP = 4, SMOOTH = 7, REPEAT_X = 8, MIRROR_X = 16, REPEAT_Y = 32, MIRROR_Y = 64, REPEAT = 40, ANISO = 128

// ---- Formats: bytes per pixel, and write(view, at) of random contents, which returns the texel as the shader sees it ----
const half = h => (h >> 15 ? -1 : 1) * ((h >> 10 & 31) ? 2 ** ((h >> 10 & 31) - 15) * (1 + (h & 1023) / 1024) : (h & 1023) * 2 ** -24)
const KINDS = {
  unorm8: [1, (v, at) => { const x = int(256); v.setUint8(at, x); return x / 255 }],
  snorm8: [1, (v, at) => { const x = int(256) - 128; v.setInt8(at, x); return Math.max(x / 127, -1) }],
  uint8: [1, (v, at) => { const x = int(256); v.setUint8(at, x); return x }], sint8: [1, (v, at) => { const x = int(256) - 128; v.setInt8(at, x); return x }],
  unorm16: [2, (v, at) => { const x = int(65536); v.setUint16(at, x, true); return x / 65535 }],
  uint16: [2, (v, at) => { const x = int(65536); v.setUint16(at, x, true); return x }], sint16: [2, (v, at) => { const x = int(65536) - 32768; v.setInt16(at, x, true); return x }],
  float16: [2, (v, at) => { const x = int(0x4800) | int(2) << 15; v.setUint16(at, x, true); return half(x) }],
  uint32: [4, (v, at) => { const x = int(2 ** 31) * 2 + 1; v.setUint32(at, x, true); return x }], sint32: [4, (v, at) => { const x = int(2 ** 31) * 2 - 2 ** 31; v.setInt32(at, x, true); return x }],
  float32: [4, (v, at) => { const x = Math.fround(rnd() * 20 - 10); v.setFloat32(at, x, true); return x }]
}
const bitsOf = (word, n, at) => Math.floor(word / 2 ** at) % 2 ** n
const PACKED = {
  rgb565unorm: [2, w => [bitsOf(w, 5, 11) / 31, bitsOf(w, 6, 5) / 63, bitsOf(w, 5, 0) / 31, 1]],
  rgba4unorm: [2, w => [12, 8, 4, 0].map(at => bitsOf(w, 4, at) / 15)],
  rgb5a1unorm: [2, w => [bitsOf(w, 5, 11) / 31, bitsOf(w, 5, 6) / 31, bitsOf(w, 5, 1) / 31, w & 1]],
  rgb10a2unorm: [4, w => [...[0, 10, 20].map(at => bitsOf(w, 10, at) / 1023), bitsOf(w, 2, 30) / 3]],
  // Exponents of at most 0, so that the values are not too different for the tolerance.
  rg11b10ufloat: [4, w => [half(bitsOf(w, 11, 0) << 4), half(bitsOf(w, 11, 11) << 4), half(bitsOf(w, 10, 22) << 5), 1], 0x7fffffff & ~(1 << 10 | 1 << 21)],
  rgb9e5ufloat: [4, w => [...[0, 9, 18].map(at => bitsOf(w, 9, at) * 2 ** (bitsOf(w, 5, 27) - 24)), 1], 0x7fffffff]
}
const format = name => {
  if (PACKED[name]) {
    const [bpp, decode, keep = 0xffffffff] = PACKED[name]
    return [bpp, (v, at) => {
      const w = bpp == 2 ? int(65536) : (int(65536) * 65536 + int(65536) & keep) >>> 0
      bpp == 2 ? v.setUint16(at, w, true) : v.setUint32(at, w, true)
      return decode(w)
    }]
  }
  if (name == 'depth32float') return [4, (v, at) => [KINDS.float32[1](v, at), 0, 0, 1]]
  if (name == 'depth32float-stencil8') return [8, (v, at) => (v.setUint32(at + 4, 0xffffffff, true), [KINDS.float32[1](v, at), 0, 0, 1])]
  if (name == 'depth24plus-stencil8') return [4, (v, at) => { const x = int(2 ** 24); v.setUint32(at, x * 256 + 77, true); return [x / (2 ** 24 - 1), 0, 0, 1] }]
  const [, channels, kind] = /^([rgba]+)(.*)$/.exec(name), [size, write] = KINDS[kind.replace(/^(\d+)(.*)/, '$2$1')]
  return [size * (channels.length == 3 ? 4 : channels.length), (v, at) => {
    const texel = [0, 0, 0, 1]
    if (channels.length == 3) for (let i = 0; i < size; i++) v.setUint8(at + 3 * size + i, 0x5a)
    ;[...channels].forEach((c, i) => texel['rgba'.indexOf(c)] = write(v, at + i * size))
    return texel
  }]
}
const isNearest = name => /int|depth/.test(name)

// A texture with random contents, in the memory from `at`. Returns the descriptor's address, in `ptr`, and what it has.
const stride = w => w + 1 & ~1
const texture = (memory, at, name, { width, height, layers = 1, mips = 1, options = 0, minLod = 0, maxLod = 65535 }) => {
  const view = new DataView(memory.buffer), [bpp, write] = format(name), ptr = at
  ;[options, width, height, layers, mips].map((x, i) => view.setUint32(at + 4 * i, x, true))
  view.setFloat32(at + 20, minLod, true); view.setFloat32(at + 24, maxLod, true)
  at += 28 + 4 * mips + 15 & ~15
  const levels = Array.from({ length: mips }, (_, i) => {
    const w = Math.max(1, width >> i), h = Math.max(1, height >> i), texels = []
    view.setUint32(ptr + 28 + 4 * i, at, true)
    new Uint8Array(memory.buffer, at, stride(w) * stride(h) * layers * bpp).fill(0xab)
    for (let l = 0; l < layers; l++) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
      texels[(l * h + y) * w + x] = write(view, at + (l * stride(w) * stride(h) + (y & ~1) * stride(w) + (x << 1 | y & 1)) * bpp)
    at += stride(w) * stride(h) * layers * bpp
    return { w, h, texel: (x, y, l) => texels[(l * h + y) * w + x] }
  })
  return { ptr, end: at + 15 & ~15, levels, options, layers, minLod, maxLod, nearest: isNearest(name), width, height }
}

// ---- Reference ----
const clampTo = (x, a, b) => Math.min(Math.max(x, a), b), mod = (a, b) => ((a % b) + b) % b
const wrap = (i, n, o) => o & 1 ? mod(i, n) : o & 2 ? (i = mod(i, 2 * n), i < n ? i : 2 * n - 1 - i) : clampTo(i, 0, n - 1)
const sampleLevel = (t, i, linear, u, v, layer, [ox, oy]) => {
  const { w, h, texel } = t.levels[i], at = (x, y) => texel(wrap(x + ox, w, t.options >> 3), wrap(y + oy, h, t.options >> 5), layer)
  if (!linear) return at(Math.floor(u * w), Math.floor(v * h))
  const x = u * w - .5, y = v * h - .5, x0 = Math.floor(x), y0 = Math.floor(y), a = x - x0, b = y - y0
  const [p, q, r, s] = [at(x0, y0), at(x0 + 1, y0), at(x0, y0 + 1), at(x0 + 1, y0 + 1)]
  return p.map((_, c) => (p[c] * (1 - a) + q[c] * a) * (1 - b) + (r[c] * (1 - a) + s[c] * a) * b)
}
const sampleLod = (t, lod, u, v, layer, offset) => {
  layer = clampTo(Math.round(layer), 0, t.layers - 1)
  const o = t.options, last = t.levels.length - 1
  if (t.nearest) return sampleLevel(t, 0, false, u, v, layer, offset)
  lod = clampTo(lod, t.minLod, t.maxLod)
  if (!(lod > 0)) return sampleLevel(t, 0, o & UP, u, v, layer, offset)
  if (!last) return sampleLevel(t, 0, o & DOWN, u, v, layer, offset)
  if (!(o & MIP)) return sampleLevel(t, Math.min(Math.ceil(lod + .5) - 1, last), o & DOWN, u, v, layer, offset)
  lod = Math.min(lod, last)
  const i = Math.floor(lod), w = lod - i, a = sampleLevel(t, i, o & DOWN, u, v, layer, offset)
  if (!w) return a
  const b = sampleLevel(t, i + 1, o & DOWN, u, v, layer, offset)
  return a.map((x, c) => x * (1 - w) + b[c] * w)
}
// dx and dy are in texture coordinates.
const sampleGrad = (t, dx, dy, u, v, layer, offset, bias = 0) => {
  const length = d => Math.hypot(d[0] * t.width, d[1] * t.height), a = length(dx), b = length(dy)
  let n = 1
  if (t.options & ANISO) n = clampTo(Math.ceil(Math.max(a, b) / Math.max(Math.min(a, b), 1) - .05), 1, 16)
  const lod = Math.log2(Math.max(a, b) / n) + bias, along = a > b ? dx : dy, sum = [0, 0, 0, 0]
  for (let i = 0; i < n; i++) {
    const k = (i + .5) / n - .5
    sampleLod(t, lod, u + along[0] * k, v + along[1] * k, layer, offset).map((x, c) => sum[c] += x / n)
  }
  return sum
}

const near = (got, want, tolerance, message) => got.forEach((x, k) => x.forEach((c, i) =>
  assert.ok(Math.abs(c - want[k][i]) <= tolerance * Math.max(1, Math.abs(want[k][i])), `${message}, lane ${k}: got ${got[k]} want ${want[k]}`)))
// Coordinates on a multiple of 1 / 64 of a texel, but not close to where nearest filtering changes texels.
const coordinate = n => (int(n * 3 * 16) * 4 + 2 - 64 * n) / (64 * n)

const FLOATS = ['r8unorm', 'rg8unorm', 'rgb8unorm', 'rgba8unorm', 'bgra8unorm', 'rg8snorm', 'rgba16unorm', 'r16float', 'rg16float', 'rgb16float', 'rgba16float',
  'r32float', 'rg32float', 'rgb32float', 'rgba32float', ...Object.keys(PACKED), 'depth32float', 'depth32float-stencil8', 'depth24plus-stencil8']
const INTS = ['r', 'rg', 'rgb', 'rgba'].flatMap(c => [8, 16, 32].flatMap(n => [`${c}${n}uint`, `${c}${n}sint`]))

for (const { label, strict, parse, builtins: { es300Fragment }, compile, instantiate, pipeline } of variants) {
  // A shader with its textures: [[uniform, format, description]].
  const build = async (src, textures) => {
    const c = compile(parse(src, es300Fragment), { textures: Object.fromEntries(textures.map(([n, f]) => [n, f])) })
    assert.deepEqual(c.imports, [])
    const s = await instantiate(c)
    let at = s.memory.buffer.byteLength
    s.memory.grow(16)
    s.textures = textures.map(([n, f, d]) => { const t = texture(s.memory, at, f, d); at = t.end; s.set(n, t.ptr); return t })
    s.run = values => { for (const n in values) s.set(n, values[n]); s.exports.main(); return s.get('o') }
    return s
  }
  const layered = (f, prefix = '') => `uniform ${prefix}sampler2DArray t; in vec3 p; in float l; out ${prefix}vec4 o; void main(){ o = ${f}; }`

  test(`${label}: formats`, () => Promise.all([...FLOATS, ...INTS].map(async name => {
    const s = await build(layered('texture(t, p)', /uint/.test(name) ? 'u' : /sint/.test(name) ? 'i' : ''), [['t', name, { width: 7, height: 5, layers: 3, options: SMOOTH | REPEAT }]])
    for (const options of [0, SMOOTH, SMOOTH | REPEAT]) {
      new DataView(s.memory.buffer).setUint32(s.textures[0].ptr, options, true)
      const t = { ...s.textures[0], options }
      for (let i = 0; i < 40; i++) {
        const p = LANES.map(() => [coordinate(7), coordinate(5), int(5) - 1])
        near(s.run({ p }), p.map(([u, v, l]) => sampleLod(t, 0, u, v, l, [0, 0])), 1e-5, `${name} ${options} ${JSON.stringify(p)}`)
      }
    }
  })))

  test(`${label}: options, sizes, levels and textureLod`, async () => {
    const wraps = [0, REPEAT_X, MIRROR_X, REPEAT_Y, MIRROR_Y, REPEAT_X | MIRROR_Y, REPEAT_X | MIRROR_X, REPEAT]
    await Promise.all([[1, 1], [2, 1], [8, 8], [13, 6], [5, 31]].map(async ([width, height]) => {
      const mips = Math.floor(Math.log2(Math.max(width, height))) + 1
      const s = await build(layered('textureLod(t, p, l)'), [['t', 'rgba8unorm', { width, height, layers: 2, mips }]])
      const o = await build(layered('textureLodOffset(t, p, l, ivec2(-3, 2))'), [['t', 'rgba8unorm', { width, height, layers: 2, mips }]])
      for (const [shader, offset] of [[s, [0, 0]], [o, [-3, 2]]]) for (let filter = 0; filter < 8; filter++) for (const w of wraps) for (const [minLod, maxLod] of [[0, 65535], [1, 2], [0, 0]]) {
        const view = new DataView(shader.memory.buffer), { ptr } = shader.textures[0], t = { ...shader.textures[0], options: filter | w, minLod, maxLod }
        view.setUint32(ptr, filter | w, true); view.setFloat32(ptr + 20, minLod, true); view.setFloat32(ptr + 24, maxLod, true)
        // The lanes have different levels, or the same.
        const p = LANES.map(() => [coordinate(width), coordinate(height), int(2)]), same = int(9) / 2 - .8, l = LANES.map(() => int(2) ? same : int(20) / 3 - 1)
        near(shader.run({ p, l }), p.map(([u, v, layer], k) => sampleLod(t, l[k], u, v, layer, offset)), 2e-5, `${width}x${height} ${filter | w} ${minLod} ${p} ${l}`)
      }
    }))
  })

  test(`${label}: implicit level, bias, gradients and anisotropy`, async () => {
    const texture = { width: 32, height: 16, layers: 2, mips: 6 }, src = (f, more = '') => `uniform sampler2DArray t; in vec3 p; in vec4 g; in float l; out vec4 o; void main(){ o = ${f}; }`
    const shaders = await Promise.all(['texture(t, p)', 'texture(t, p, l)', 'textureGrad(t, p, g.xy, g.zw)', 'textureOffset(t, p, ivec2(1, -2), l)', 'textureGradOffset(t, p, g.xy, g.zw, ivec2(1, -2))']
      .map(f => build(src(f), [['t', 'rgba32float', texture]])))
    for (let i = 0; i < 600; i++) {
      const options = int(256), size = 2 ** (rnd() * 7 - 3), d = () => (rnd() - .5) * size, dx = [d() / 32, d() / 16], dy = [d() / 32, d() / 16]
      if (i % 3 == 0) { dy[0] = -dx[1] / 2; dy[1] = dx[0] * 2 }  // a rotation
      const u = rnd() * 3 - 1, v = rnd() * 3 - 1, p = LANES.map(k => [u + (k >> 1) * dx[0] + (k & 1) * dy[0], v + (k >> 1) * dx[1] + (k & 1) * dy[1], i & 1].map(Math.fround))
      const l = LANES.map(() => rnd() * 3 - 1), g = LANES.map(k => k == 2 ? [0, dx[0], .1, dy[1]] : [...dx, ...dy])
      shaders.forEach((s, n) => {
        new DataView(s.memory.buffer).setUint32(s.textures[0].ptr, options, true)
        const t = { ...s.textures[0], options }, got = s.run({ p, l, g }), offset = n > 2 ? [1, -2] : [0, 0]
        const sub = (a, b) => [a[0] - b[0], a[1] - b[1]], x = sub(p[2], p[0]), y = sub(p[1], p[0])
        const want = moved => p.map(([a, b, layer], k) => {
          const [dx, dy] = n == 2 || n == 4 ? [g[k].slice(0, 2), g[k].slice(2)] : [x, y]
          return sampleGrad(t, dx, dy, a + moved[0], b + moved[1], layer, offset, (n == 1 || n == 3 ? l[k] : 0) + moved[2])
        })
        // Next to where nearest filtering changes texels or levels, either is right.
        const e = 2e-6, all = [want([0, 0, 0])]
        if ((options & SMOOTH) != SMOOTH) for (const a of [-e, e]) for (const b of [-e, e]) for (const c of [-2e-5, 2e-5]) all.push(want([a, b, c]))
        got.forEach((texel, k) => {
          if ((options & SMOOTH) != SMOOTH && options & ANISO) return  // many samples: checked with smooth filters
          assert.ok(all.some(w => texel.every((c, i) => Math.abs(c - w[k][i]) < 2e-3)), `#${i} shader ${n} options ${options} lane ${k}: got ${texel} want ${all[0][k]}`)
        })
      })
    }
  })

  test(`${label}: texelFetch, textureSize, textureProj and sampler2D`, async () => {
    const t = { width: 9, height: 6, mips: 4, options: SMOOTH }
    const s = await build(`uniform sampler2D t; uniform highp usampler2DArray a; in ivec2 x; in int l; in vec4 p; out vec4 o; out vec4 q; out uvec4 b; out ivec4 size; out vec4 z;
      void main(){ o = texelFetch(t, x, l); q = textureProj(t, p) - textureProjLod(t, p.xyw, 1.); b = texelFetchOffset(a, ivec3(x, l), 0, ivec2(1, -1));
        size = ivec4(textureSize(t, l), textureSize(a, 0).zx); z = texture(t, p.xy) - textureLod(t, p.xy, 0.); }`, [['t', 'rgba16float', t], ['a', 'rg16uint', { width: 10, height: 7, layers: 4 }]])
    const [a, b] = s.textures, x = [[0, 0], [2, 1], [1, 0], [0, 2]], l = [0, 1, 2, 0], p = [[1, 2, 9, 4], [1, 2, 9, 4], [1, 2, 9, 4], [1, 2, 9, 4]]
    near(s.run({ x, l, p }), x.map(([x, y], k) => a.levels[l[k]].texel(x, y, 0)), 1e-6, 'texelFetch')
    near(s.get('q'), LANES.map(() => { const y = sampleLod(a, 1, .25, .5, 0, [0, 0]); return sampleLod(a, 0, .25, .5, 0, [0, 0]).map((x, c) => x - y[c]) }), 1e-5, 'textureProj')
    s.set('x', [[0, 1], [2, 3], [8, 6], [4, 1]]); s.exports.main()
    assert.deepEqual(s.get('b'), [[0, 1], [2, 3], [8, 6], [4, 1]].map(([x, y], k) => b.levels[0].texel(x + 1, y - 1, l[k])))
    assert.deepEqual(s.get('size'), [[9, 6, 4, 10], [4, 3, 4, 10], [2, 1, 4, 10], [9, 6, 4, 10]])
    assert.deepEqual(s.get('z').flat(), Array(16).fill(0))
    // Nothing is read outside of the texture.
    s.set('x', [[-5, 1e9], [1e9, -5], [-2147483648, 0], [2147483647, 3]]); s.set('l', [-1, 99, -2147483648, 2147483647])
    s.set('p', [[NaN, 1, 0, 0], [Infinity, -Infinity, 0, 1], [1e38, -1e38, 1, 1e-38], [0, 0, 0, 0]]); s.exports.main()
  })

  test(`${label}: samplers in arrays, structs and parameters, with different formats`, async () => {
    const d = { width: 4, height: 4 }, src = `struct S { float k; sampler2D t; }; uniform sampler2D a[3]; uniform S s; uniform sampler2D b, unused; in vec2 p; in float x; out vec4 o; out vec4 q; out vec4 r;
      vec4 get(sampler2D t, vec2 p) { return x > 0. ? texture(t, p) : vec4(7); }
      vec4 twice(sampler2D t) { return get(t, p) * 2.; }
      void main(){ o = texture(a[1], p) + texture(s.t, p); q = twice(a[2]) + get(b, p); r = twice(s.t) + get(a[0], p); }`
    const c = compile(parse(src, es300Fragment), { textures: { a: ['rgba8unorm', 'r32float', 'rg16float'], s: 'rgb565unorm', b: 'rgba8unorm' } })
    const s = await instantiate(c), m = s.memory
    m.grow(1)
    let at = 65536
    const [a0, a1, a2, st, b] = ['rgba8unorm', 'r32float', 'rg16float', 'rgb565unorm', 'rgba8unorm'].map(f => { const t = texture(m, at, f, d); at = t.end; return t })
    s.set('a', [a0.ptr, a1.ptr, a2.ptr]); s.set('s', [0, st.ptr]); s.set('b', b.ptr)
    const p = [[.1, .2], [.4, .9], [.6, .3], [.9, .6]], x = [1, -1, 1, 1]
    s.set('p', p); s.set('x', x); s.exports.main()
    const at0 = (t, k) => sampleLod(t, 0, ...p[k], 0, [0, 0]), run = (t, k) => x[k] > 0 ? at0(t, k) : [7, 7, 7, 7], sum = (f, g, n) => LANES.map(k => f(k).map((v, i) => v * n + g(k)[i]))
    near(s.get('o'), sum(k => at0(a1, k), k => at0(st, k), 1), 1e-6, 'direct')
    near(s.get('q'), sum(k => run(a2, k), k => run(b, k), 2), 1e-6, 'q')
    near(s.get('r'), sum(k => run(st, k), k => run(a0, k), 2), 1e-6, 'r')
  })

  test(`${label}: format errors, and no texture`, async () => {
    const ir = parse('uniform sampler2D t; uniform int k; out vec4 o; void main(){ o = k > 0 ? texture(t, vec2(.5)) : vec4(textureSize(t, 0), 5, 5); }', es300Fragment)
    const s = await instantiate(compile(ir, { textures: { t: null } }))
    s.set('k', 1); s.exports.main(); assert.deepEqual(s.get('o', 0), [0, 0, 0, 1])
    if (!strict) return
    for (const [textures, message] of [[{}, /No format for the sampler 't'/], [{ t: 'rgba8uint' }, /cannot read/], [{ t: 'stencil8' }, /cannot read/], [{ t: 'rgba9' }, /Unknown format/]])
      assert.throws(() => compile(ir, { textures }), message)
    const u = parse('uniform usampler2D t; out uvec4 o; void main(){ o = texture(t, vec2(0)); }', es300Fragment)
    assert.throws(() => compile(u, { textures: { t: 'rgba8unorm' } }), /cannot read/); assert.throws(() => compile(u, { textures: { t: 'r8sint' } }), /cannot read/)
    assert.throws(() => compile(parse('uniform sampler2D t[2]; in float x; out vec4 o; void main(){ o = texture(t[int(x)], vec2(0)); }', es300Fragment), { textures: { t: 'r8unorm' } }), /constant index/)
  })

  test(`${label}: one pipeline linked with several formats`, async () => {
    const link = pipeline(parse('uniform sampler2D t; out vec4 o; void main(){ o = texture(t, vec2(.5)); }', es300Fragment))
    const sizes = await Promise.all(['r8unorm', 'rgba32float', null, 'r8unorm'].map(async t => {
      const memory = new WebAssembly.Memory({ initial: 4 })
      return (await link({ memory, textures: { t }, targets: [{ format: 'rgba8unorm' }] })).bytes
    }))
    assert.deepEqual(sizes[0], sizes[3]); assert.notDeepEqual(sizes[0], sizes[1]); assert.ok(sizes[2].length < sizes[0].length)
  })
}
