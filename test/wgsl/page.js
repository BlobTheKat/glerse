// Browser side of chrome.mjs: runs a shader pair in WebGL2 and its WGSL in WebGPU, and compares the pixels.
const N = 8
const hash = s => { let h = 2166136261; for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619); h ^= h >>> 13; h = Math.imul(h, 1540483477); return (h ^ h >>> 15) >>> 0 }
const valueFor = (key, base) => { const h = hash(key); return base == 'float' ? (h % 4001) / 1000 - 2 : base == 'int' ? h % 7 - 3 : base == 'uint' ? h % 9 : h & 1 }
// 'lights[1].dir' -> last identifier plus the array indices before it
const keyOf = path => { const p = path.replace(/\[0\]$/, ''); const last = p.split('.').at(-1); return last + '|' + [...p.slice(0, p.length - last.length).matchAll(/\[(\d+)\]/g)].map(m => m[1]).join() }
const info = name => {
  let m
  if (m = /^mat(\d)(?:x(\d))?$/.exec(name)) return { base: 'float', cols: +m[1], rows: +(m[2] || m[1]) }
  if (m = /^([iub]?)vec(\d)$/.exec(name)) return { base: { '': 'float', i: 'int', u: 'uint', b: 'bool' }[m[1]], cols: 1, rows: +m[2] }
  return { base: name, cols: 1, rows: 1 }
}
const put = (dv, at, base, v) => base == 'float' ? dv.setFloat32(at, v, true) : base == 'int' ? dv.setInt32(at, v, true) : dv.setUint32(at, v, true)
const fill = (dv, at, key, i, stride, cstride, rm) => {
  for (let c = 0; c < i.cols; c++) for (let r = 0; r < i.rows; r++)
    put(dv, at + (i.cols > 1 ? rm ? r * cstride + c * 4 : c * cstride + r * 4 : r * 4), i.base, valueFor(`${key}/${c}/${r}`, i.base))
}
let gl, device
const texData = (n, seed) => Uint8Array.from({ length: n }, (_, i) => hash(seed + i) & 255)
const depthData = n => Float32Array.from({ length: n }, (_, i) => (hash('d' + i) % 100) / 100)

async function init() {
  gl = document.createElement('canvas').getContext('webgl2')
  if (!gl.getExtension('EXT_color_buffer_float')) throw Error('no float targets')
  gl.getExtension('OES_texture_float_linear')
  const a = await navigator.gpu.requestAdapter()
  device = await a.requestDevice()
  return gl.getParameter(gl.VERSION) + ' / ' + (a.info.vendor + ' ' + a.info.architecture)
}

function runGL(vs, fs) {
  const p = gl.createProgram()
  for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const sh = gl.createShader(t); gl.shaderSource(sh, s.trim()); gl.compileShader(sh)
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) return { error: 'GL: ' + gl.getShaderInfoLog(sh) }
    gl.attachShader(p, sh)
  }
  gl.linkProgram(p)
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) return { error: 'GL link: ' + gl.getProgramInfoLog(p) }
  gl.useProgram(p)
  const T = {}; for (const [n, g] of Object.entries({ float: 'FLOAT', int: 'INT', uint: 'UNSIGNED_INT', bool: 'BOOL' })) {
    T[gl[g]] = n; for (const k of [2, 3, 4]) T[gl[`${g}_VEC${k}`]] = (n == 'float' ? '' : n[0]) + 'vec' + k }
  for (const c of [2, 3, 4]) for (const r of [2, 3, 4]) T[gl[`FLOAT_MAT${c}${c == r ? '' : 'x' + r}`]] = `mat${c}x${r}`
  const S = { [gl.SAMPLER_2D]: ['2D', 'float'], [gl.SAMPLER_3D]: ['3D', 'float'], [gl.SAMPLER_CUBE]: ['Cube', 'float'], [gl.SAMPLER_2D_ARRAY]: ['2DArray', 'float'],
    [gl.INT_SAMPLER_2D]: ['2D', 'int'], [gl.INT_SAMPLER_3D]: ['3D', 'int'], [gl.INT_SAMPLER_CUBE]: ['Cube', 'int'], [gl.INT_SAMPLER_2D_ARRAY]: ['2DArray', 'int'],
    [gl.UNSIGNED_INT_SAMPLER_2D]: ['2D', 'uint'], [gl.UNSIGNED_INT_SAMPLER_3D]: ['3D', 'uint'],
    [gl.SAMPLER_2D_SHADOW]: ['2D', 'shadow'], [gl.SAMPLER_CUBE_SHADOW]: ['Cube', 'shadow'], [gl.SAMPLER_2D_ARRAY_SHADOW]: ['2DArray', 'shadow'] }
  const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS), ids = [...Array(n).keys()]
  const get = k => n ? gl.getActiveUniforms(p, ids, k) : []
  const block = get(gl.UNIFORM_BLOCK_INDEX), off = get(gl.UNIFORM_OFFSET), ast = get(gl.UNIFORM_ARRAY_STRIDE), mst = get(gl.UNIFORM_MATRIX_STRIDE), rm = get(gl.UNIFORM_IS_ROW_MAJOR)
  const nb = gl.getProgramParameter(p, gl.ACTIVE_UNIFORM_BLOCKS)
  const bufs = [...Array(nb).keys()].map(b => new DataView(new ArrayBuffer(gl.getActiveUniformBlockParameter(p, b, gl.UNIFORM_BLOCK_DATA_SIZE))))
  let unit = 0
  const layout = {}
  for (const i of ids) {
    const u = gl.getActiveUniform(p, i), key = keyOf(u.name)
    if (S[u.type]) { for (let k = 0; k < u.size; k++) { gl.activeTexture(gl.TEXTURE0 + unit); glTexture(...S[u.type]); gl.uniform1i(gl.getUniformLocation(p, u.name.replace(/\[0\]$/, `[${k}]`)), unit++) } continue }
    const t = info(T[u.type])
    if (block[i] >= 0) { if (gl.getActiveUniformBlockParameter) layout[key] = off[i]
      const bn = gl.getActiveUniformBlockName(p, block[i]), el = bn.endsWith('[0]') ? [...bufs.keys()].filter(j => gl.getActiveUniformBlockName(p, j).startsWith(bn.slice(0, -2))) : [block[i]]
      el.forEach((j, n) => { const key2 = el.length > 1 ? key.replace('|', '|' + n + (key.endsWith('|') ? '' : ',')) : key
        for (let k = 0; k < u.size; k++) fill(bufs[j], off[i] + k * ast[i], key2 + '#' + k, t, 0, mst[i], rm[i]) }); continue }
    for (let k = 0; k < u.size; k++) {
      const loc = gl.getUniformLocation(p, u.name.replace(/\[0\]$/, `[${k}]`)), v = []
      for (let c = 0; c < t.cols; c++) for (let r = 0; r < t.rows; r++) v.push(valueFor(`${key}#${k}/${c}/${r}`, t.base))
      if (t.cols > 1) gl[`uniformMatrix${t.cols}${t.cols == t.rows ? '' : 'x' + t.rows}fv`](loc, false, v)
      else gl[`uniform${t.rows}${t.base == 'float' ? 'f' : t.base == 'uint' ? 'ui' : 'i'}v`](loc, v)
    }
  }
  bufs.forEach((b, i) => { const x = gl.createBuffer(); gl.bindBufferBase(gl.UNIFORM_BUFFER, i, x); gl.bufferData(gl.UNIFORM_BUFFER, b.buffer, gl.STATIC_DRAW); gl.uniformBlockBinding(p, i, i) })
  // attributes: one value per vertex and component, as floats or ints
  const vao = gl.createVertexArray(); gl.bindVertexArray(vao)
  for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_ATTRIBUTES); i++) {
    const a = gl.getActiveAttrib(p, i); if (a.name.startsWith('gl_')) continue
    const t = info(T[a.type]), loc = gl.getAttribLocation(p, a.name)
    for (let c = 0; c < t.cols; c++) {
      const b = gl.createBuffer(), d = new DataView(new ArrayBuffer(48))
      for (let v = 0; v < 3; v++) for (let r = 0; r < t.rows; r++) put(d, v * 16 + r * 4, t.base, valueFor(`${a.name}@${v}/${c}/${r}`, t.base))
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, d.buffer, gl.STATIC_DRAW); gl.enableVertexAttribArray(loc + c)
      t.base == 'float' ? gl.vertexAttribPointer(loc + c, t.rows, gl.FLOAT, false, 16, 0) : gl.vertexAttribIPointer(loc + c, t.rows, t.base == 'int' ? gl.INT : gl.UNSIGNED_INT, 16, 0)
    }
  }
  const fb = gl.createFramebuffer(), tex = gl.createTexture()
  gl.activeTexture(gl.TEXTURE0 + 31); gl.bindTexture(gl.TEXTURE_2D, tex); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, N, N)
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0)
  const ds = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, ds); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT32F, N, N); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, ds)
  gl.viewport(0, 0, N, N); gl.clearColor(9, 9, 9, 9); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL)
  gl.drawArrays(gl.TRIANGLES, 0, 3)
  const out = new Float32Array(N * N * 4); gl.readPixels(0, 0, N, N, gl.RGBA, gl.FLOAT, out)
  const e = gl.getError(); if (e) return { error: 'GL error ' + e }
  return { out: [...out], layout }
}
const SIZE = 4, LAYERS = { '2D': 1, '3D': 4, Cube: 6, '2DArray': 3 }
function glTexture(dim, base) {
  const target = { '2D': gl.TEXTURE_2D, '3D': gl.TEXTURE_3D, Cube: gl.TEXTURE_CUBE_MAP, '2DArray': gl.TEXTURE_2D_ARRAY }[dim]
  gl.bindTexture(target, gl.createTexture())
  const shadow = base == 'shadow', f = { float: gl.RGBA8, int: gl.RGBA8I, uint: gl.RGBA8UI, shadow: gl.DEPTH_COMPONENT32F }[base]
  const levels = shadow ? 1 : 3
  const deep = dim == '3D' || dim == '2DArray'
  deep ? gl.texStorage3D(target, levels, f, SIZE, SIZE, LAYERS[dim]) : gl.texStorage2D(target, levels, f, SIZE, SIZE)
  const fmt = { float: gl.RGBA, int: gl.RGBA_INTEGER, uint: gl.RGBA_INTEGER, shadow: gl.DEPTH_COMPONENT }[base], ty = { float: gl.UNSIGNED_BYTE, int: gl.BYTE, uint: gl.UNSIGNED_BYTE, shadow: gl.FLOAT }[base]
  for (let l = 0; l < levels; l++) {
    const s = SIZE >> l, d = dim == '3D' ? LAYERS[dim] >> l : LAYERS[dim]
    for (let z = 0; z < d; z++) {
      let data = shadow ? depthData(s * s) : texData(s * s * 4, `${dim}${l}${z}`); if (base == 'int') data = new Int8Array(data.buffer)
      deep ? gl.texSubImage3D(target, l, 0, 0, z, s, s, 1, fmt, ty, data) : gl.texSubImage2D(dim == 'Cube' ? gl.TEXTURE_CUBE_MAP_POSITIVE_X + z : target, l, 0, 0, s, s, fmt, ty, data)
    }
  }
  const lin = base == 'float'
  gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, lin ? gl.LINEAR_MIPMAP_NEAREST : base == 'shadow' ? gl.NEAREST : gl.NEAREST_MIPMAP_NEAREST); gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, lin ? gl.LINEAR : gl.NEAREST)
  const wrap = lin ? gl.REPEAT : gl.CLAMP_TO_EDGE
  for (const w of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(target, w, wrap)
  if (shadow) { gl.texParameteri(target, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE); gl.texParameteri(target, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL) }
}
function gpuTexture(t) {
  const [, p, dim, shadow] = /^([iu]?)sampler(2DArray|2D|3D|Cube)(Shadow)?$/.exec(t.type), base = shadow ? 'shadow' : { '': 'float', i: 'int', u: 'uint' }[p]
  const levels = shadow ? 1 : 3
  const tex = device.createTexture({ size: [SIZE, SIZE, LAYERS[dim]], dimension: dim == '3D' ? '3d' : '2d', mipLevelCount: levels, format: { float: 'rgba8unorm', int: 'rgba8sint', uint: 'rgba8uint', shadow: 'r32float' }[base] == 'r32float' ? 'depth32float' : { float: 'rgba8unorm', int: 'rgba8sint', uint: 'rgba8uint' }[base],
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT * !!shadow })
  for (let l = 0; l < levels; l++) { const s = SIZE >> l, d = dim == '3D' ? LAYERS[dim] >> l : LAYERS[dim]
    for (let z = 0; z < d; z++) if (!shadow) device.queue.writeTexture({ texture: tex, mipLevel: l, origin: [0, 0, z] }, texData(s * s * 4, `${dim}${l}${z}`), { bytesPerRow: s * 4, rowsPerImage: s }, [s, s, 1]) 
    else depthLayer(tex, z, depthData(s * s)) }
  const address = base == 'float' ? 'repeat' : 'clamp-to-edge'
  return [{ binding: t.binding, resource: tex.createView({ dimension: t.viewDimension }) }, ...(t.samplerBinding == null ? [] : [{ binding: t.samplerBinding, resource: device.createSampler(
    shadow ? { compare: 'less-equal', addressModeU: address, addressModeV: address } : { magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'nearest', addressModeU: address, addressModeV: address, addressModeW: address }) }])]
}
function depthLayer(tex, z, data) { // depth32float cannot be written directly
  const m = device.createShaderModule({ code: `const D = array<f32, 16>(${[...data].map(x => x.toFixed(4)).join()});
    @vertex fn v(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32(i & 1) * 4 - 1, f32(i >> 1) * 4 - 1, 0, 1); }
    @fragment fn f(@builtin(position) p: vec4f) -> @builtin(frag_depth) f32 { return D[i32(p.x) + 4 * i32(p.y)]; }` })
  const pl = device.createRenderPipeline({ layout: 'auto', vertex: { module: m }, fragment: { module: m, targets: [] }, depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' } })
  const e = device.createCommandEncoder(), r = e.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: tex.createView({ dimension: '2d', baseArrayLayer: z, arrayLayerCount: 1 }), depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 0 } })
  r.setPipeline(pl); r.draw(3); r.end(); device.queue.submit([e.finish()])
}

async function runGPU(x, flipY) {
  device.pushErrorScope('validation')
  const mods = [x.vertex, x.fragment].map(code => device.createShaderModule({ code }))
  for (const [i, m] of mods.entries()) {
    const msg = (await m.getCompilationInfo()).messages.filter(m => m.type == 'error')
    if (msg.length) { await device.popErrorScope(); const src = [x.vertex, x.fragment][i].split('\n'); return { error: 'WGSL: ' + msg.map(m => `${m.lineNum}: ${m.message}\n     ${src[m.lineNum - 1]}`).join('\n') } }
  }
  const layout = {}, entries = []
  const write = (dv, at, path, m) => {
    const [, t, size] = /^(.*?)(?:\[(\d+)\])?$/.exec(m.type), n = size ? +size : 1
    for (let k = 0; k < n; k++) {
      const o = at + k * (m.stride || 0)
      if (m.members) { for (const f of m.members) write(dv, o + f.offset, `${path}${size ? `[${k}]` : ''}.${f.name}`, f) }
      else { if (!k) layout[keyOf(path)] = o; fill(dv, o, keyOf(path) + '#' + k, info(t), 0, m.columnStride, m.rowMajor) }
    }
  }
  for (const b of x.buffers) {
    const dv = new DataView(new ArrayBuffer(b.size)), prefix = b.name
    write(dv, 0, prefix, b)
    const h = b.members.find(m => m.name == 'gl_ViewportHeight'); if (h) dv.setFloat32(h.offset, N, true)
    const buffer = device.createBuffer({ size: b.size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(buffer, 0, dv)
    entries.push({ binding: b.binding, resource: { buffer } })
  }
  for (const t of x.textures) entries.push(...gpuTexture(t))
  const buffers = [], vb = []
  for (const a of x.attributes) { const t = info(a.type)
    for (let c = 0; c < t.cols; c++) {
      const d = new DataView(new ArrayBuffer(48)); for (let v = 0; v < 3; v++) for (let r = 0; r < t.rows; r++) put(d, v * 16 + r * 4, t.base, valueFor(`${a.name}@${v}/${c}/${r}`, t.base))
      const b = device.createBuffer({ size: 48, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(b, 0, d); vb.push(b)
      buffers.push({ arrayStride: 16, attributes: [{ shaderLocation: a.location + c, offset: 0, format: { float: 'float32', int: 'sint32', uint: 'uint32' }[t.base] + (t.rows > 1 ? 'x' + t.rows : '') }] })
    } }
  let pl, out
  try {
    // Entries have to match the automatic layout exactly, which checks that reflection has only what is used
    pl = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: mods[0], buffers }, fragment: { module: mods[1], targets: [{ format: 'rgba32float' }] }, depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less-equal' }, primitive: { topology: 'triangle-list', frontFace: flipY ? 'cw' : 'ccw' } })
    const tex = device.createTexture({ size: [N, N], format: 'rgba32float', usage: 17 }), dt = device.createTexture({ size: [N, N], format: 'depth32float', usage: 16 })
    const rb = device.createBuffer({ size: 256 * N, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
    const e = device.createCommandEncoder(), r = e.beginRenderPass({ colorAttachments: [{ view: tex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [9, 9, 9, 9] }], depthStencilAttachment: { view: dt.createView(), depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 1 } })
    r.setPipeline(pl); vb.forEach((b, i) => r.setVertexBuffer(i, b))
    if (entries.length) r.setBindGroup(0, device.createBindGroup({ layout: pl.getBindGroupLayout(0), entries }))
    r.draw(3); r.end(); e.copyTextureToBuffer({ texture: tex }, { buffer: rb, bytesPerRow: 256 }, [N, N]); device.queue.submit([e.finish()])
    const err = await device.popErrorScope(); if (err) return { error: 'GPU: ' + err.message }
    await rb.mapAsync(1); const all = new Float32Array(rb.getMappedRange()); out = []
    for (let y = 0; y < N; y++) out.push(...all.slice((flipY ? y : N - 1 - y) * 64, (flipY ? y : N - 1 - y) * 64 + N * 4))
  } catch (e) { await device.popErrorScope().catch(() => 0); return { error: 'GPU: ' + e.message } }
  return { out, layout }
}
async function runBoth(c) {
  const a = runGL(c.vs, c.fs); if (a.error) return a.error
  const b = await runGPU(c.x, c.flipY); if (b.error) return b.error
  for (const k in a.layout) if (k in b.layout && a.layout[k] != b.layout[k]) return `offset of ${k}: GL ${a.layout[k]}, here ${b.layout[k]}`
  const bad = []
  let distinct = new Set
  a.out.forEach((x, i) => { const y = b.out[i]; distinct.add(x); if (!(Object.is(x, y) || x != x && y != y || Math.abs(x - y) <= (c.eps || 2e-3) * Math.max(1, Math.abs(x)))) bad.push(`(${(i >> 2) % N},${(i >> 2) / N | 0}).${'xyzw'[i & 3]} GL ${x} GPU ${y}`) })
  return bad.length ? `${bad.length} differ: ${bad.slice(0, 5).join('; ')}` : a.out.every(x => x == 9) ? 'nothing drawn' : `ok ${distinct.size}`
}
