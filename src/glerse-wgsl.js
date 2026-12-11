// glerse-wgsl: the IR of glerse.js -> WGSL. Needs only the IR, so it works with any build of the parser.
//
//   import { parse, builtins } from './glerse.js'
//   import { toWGSL, linkWGSL } from './glerse-wgsl.js'
//
//   const { vertex, fragment, buffers, textures, attributes, targets, warnings } =
//     linkWGSL(parse(vs, builtins.es300Vertex), parse(fs, builtins.es300Fragment))
//   const { code } = toWGSL(parse(fs, builtins.es300Fragment), { stage: 'fragment' })
//
// linkWGSL matches varyings by name and shares uniforms between the stages. toWGSL translates one module. Without
// `stage` it makes no entry point: all functions are translated, and `in`/`out` globals become private variables.
// `initFunction`, if not null, then names a function to call before any other, and `names` gives the WGSL name of each
// function by its GLSL signature, as in { 'mainImage(vec4, vec2)': 'a' }.
//
// Names in the WGSL are short and made up, except for the entry point, what `prelude` declares, and structs from define()
// with their members, which keep the names they have in GLSL and so must be valid in WGSL.
//
// Options:
//   stage         'vertex' or 'fragment' (toWGSL only)
//   entryPoint    name of the entry point, 'main' by default
//   group         bind group of all resources, 0 by default
//   flipY         false: the image is upright on a canvas. True: framebuffers have the memory layout of OpenGL (first row
//                 at the bottom), for textures that are rendered to and then sampled. It reverses the winding order, so
//                 use frontFace: 'cw' where OpenGL has CCW
//   convertDepth  true by default: maps clip space depth from -w..w to 0..w
//   varyings      { name: location } for toWGSL, such as the `varyings` of the other stage's result
//   prelude       WGSL to put before the code. It can use structs from define(), but no other names from GLSL
//   functions     WGSL for functions from define() that have no body, by name or by signature, as in 'f(vec2, float)':
//                 the name of a function, or (...args) => expression. Otherwise `prelude` has to define them by name.
//                 `out` and `inout` parameters are ptr<function, T>, samplers are a texture and a sampler
//   variables     WGSL expressions for variables from define(), by name
//
// Resources. The result lists what the code uses:
//   buffers   { name, type, group, binding, size, members: [{ name, type, offset, size, stride?, columnStride?, rowMajor?,
//             members? }] }. All have the std140 layout. `stride` is that of arrays, where `members` are those of an element.
//             Matrices have `columnStride` between columns, or between rows if `rowMajor`.
//             There is one for each uniform block, named after the block, and one for each element of an array of blocks,
//             named like 'B[0]'. All other uniforms, structs included, are members of the buffer 'uniforms'
//   textures  { name, type, group, binding, samplerBinding, sampleType, viewDimension }. `samplerBinding` is null if the code
//             needs no sampler. Samplers in arrays and structs are separate textures, named like 'a[0]' and 's.a'
//
// Differences from OpenGL that need something from the caller:
//   - gl_FragCoord counts from the bottom, so unless flipY is set, using it adds a float uniform 'gl_ViewportHeight' to the
//     buffer 'uniforms', to be set to the height of the render target in pixels.
//   - WebGPU cannot sample integer textures. They are read at the nearest texel with clamp-to-edge wrapping, at level 0
//     unless the shader gives one. Integer cube maps are bound as '2d-array'.
//   - Flat varyings come from the first vertex of a triangle rather than the last.
//   - Points are always one pixel: gl_PointSize is ignored and gl_PointCoord is the center.
//   - Comparison samplers read level 0 in vertex shaders and whenever there is a level or gradient.
// Those about integer textures, points and comparison samplers are reported in `warnings` when a shader depends on them.

// ---- Build switch: a plain constant, so that the minifier removes the checks it disables ----

// true: incorrect input throws an Error saying what is wrong. false: no checks, for a smaller file. Incorrect input, such
// as a shader that does not link or a prelude without a function it needs, is then undefined behaviour: the WGSL may be
// invalid, or anything may be thrown, but translation still ends. Correct input gives the same WGSL either way.
// Checks are written as `STRICT && ...` directly, never through a variable.
const STRICT = true

const words = s => s.split(/\s+/)
const { floor } = Math
const range = n => {
  const a = []
  for (let i = 0; i < n; i++) a.push(i)
  return a
}
const memo = (map, key, make) => {
  if (!map.has(key)) map.set(key, make(key))
  return map.get(key)
}

// ---- Names ----

// The functions of GLSL itself, by the base types of their parameters. Anything else called `sin` is from define().
const SIGNATURES = { __proto__: null }
Object.entries({
  f: 'radians degrees sin cos tan asin acos sinh cosh tanh asinh acosh atanh exp log exp2 log2 sqrt inversesqrt floor trunc round roundEven ceil fract normalize isnan isinf floatBitsToInt floatBitsToUint packSnorm2x16 packUnorm2x16 packHalf2x16 length transpose determinant inverse dFdx dFdy fwidth',
  'f i': 'abs sign', i: 'intBitsToFloat', u: 'uintBitsToFloat unpackSnorm2x16 unpackUnorm2x16 unpackHalf2x16', b: 'any all not', 'f f,f': 'atan',
  'f,f': 'pow mod modf step distance dot cross reflect matrixCompMult outerProduct',
  'f,f i,i u,u': 'min max lessThan lessThanEqual greaterThan greaterThanEqual', 'f,f i,i u,u b,b': 'equal notEqual',
  'f,f,f': 'smoothstep faceforward refract', 'f,f,f i,i,i u,u,u': 'clamp', 'f,f,f f,f,b': 'mix'
}).map(([signatures, names]) => words(names).map(name => SIGNATURES[name] = words(signatures)))
const TEXTURE = /^(?:texture(Size)?(Proj)?(Lod|Grad)?(Offset)?|texelFetch(Offset)?)$/
const isLanguage = ({ builtin, body, params, name }) => builtin && !body && (params[0]?.type.dim ? TEXTURE.test(name)
  : SIGNATURES[name]?.includes(params.map(p => p.type.cols && p.type.base[0]).join()))
const signature = fn => `${fn.name}(${fn.params.map(p => p.type.name).join(', ')})`

// WGSL names are made up: a to z and A to Z, then names that start with a capital letter that no word of WGSL starts with,
// so that no name can be a keyword, a reserved word or a built-in.
const LETTERS = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ', FIRST = LETTERS.slice(26).replace(/[NS]/g, ''), REST = LETTERS + '0123456789_'
const shortName = n => {
  if (n < 52) return LETTERS[n]
  let name = FIRST[(n -= 52) % 24]
  for (n = floor(n / 24); n >= 0; n = floor(n / 63) - 1) name += REST[n % 63]
  return name
}

// ---- Types ----
// Only numbers have `cols`, samplers `dim`, arrays `of` and structs `fields`.

const num = (base, rows, cols = 1) => ({ base, rows, cols })
const FLOAT = { ...num('float', 1), name: 'float' }, BOOL = num('bool', 1)
const SCALARS = { float: 'f32', int: 'i32', uint: 'u32', bool: 'bool' }

// The sum of f() over all numbers in a type.
const total = (t, f) => t.of ? t.size * total(t.of, f) : t.fields ? t.fields.reduce((n, g) => n + total(g.type, f), 0) : f(t)
const components = t => total(t, t => t.cols * t.rows)
const locations = t => total(t, t => t.cols)   // that a varying, attribute or output takes

// The samplers in a type, and whether there is anything else in it.
const samplersIn = (type, path = '') => type.dim ? [{ path, type }]
  : type.of && !type.of.cols ? range(type.size).flatMap(i => samplersIn(type.of, `${path}[${i}]`))
  : type.fields ? type.fields.flatMap(f => samplersIn(f.type, `${path}.${f.name}`)) : []
const hasData = t => t.of ? hasData(t.of) : t.fields ? t.fields.some(f => hasData(f.type)) : !t.dim

const rowMajor = (quals, inherited) => !!quals.row_major || !quals.column_major && inherited

const roundUp = (n, to) => Math.ceil(n / to) * to
const std140 = (t, rm) => {
  if (t.of) {
    const e = std140(t.of, rm), stride = roundUp(e.size, 16)
    return { ...e, align: 16, size: stride * t.size, stride }
  }
  if (t.fields) {
    let end = 0
    const members = t.fields.filter(f => hasData(f.type)).map(f => {
      const { align, size, ...rest } = std140(f.type, rowMajor(f.quals, rm)), offset = roundUp(end, align)
      end = offset + size
      return { name: f.name, type: f.type.name, offset, size, ...rest }
    })
    return { align: 16, size: roundUp(end, 16), members }
  }
  return t.cols > 1 ? { align: 16, size: 16 * (rm ? t.rows : t.cols), columnStride: 16, rowMajor: rm }
    : { align: t.rows > 2 ? 16 : 4 * t.rows, size: 4 * t.rows }
}

// Whether a uniform is a block, or an array of them.
const isBlock = v => {
  const t = v.type.of || v.type
  if (STRICT && t.fields && t.block == null) throw Error('The IR is from an older version of glerse, without `block` in struct types')
  return t.block
}
// Identifies a uniform in both stages: blocks match by the name of the block, others by that of the variable.
const resourceKey = v => (v.builtin ? 'define ' : '') + (isBlock(v) ? `block ${(v.type.of || v.type).name}` : v.name)

const textureShape = ({ base, dim }) => dim[1] == 'D' ? dim.toLowerCase().replace(/a/, '-a') : base == 'float' ? 'cube' : '2d-array'
const textureType = t => {
  const shape = textureShape(t).replace('-', '_')
  return t.shadow ? 'texture_depth_' + shape : `texture_${shape}<${SCALARS[t.base]}>`
}
const samplerType = t => t.shadow ? 'sampler_comparison' : 'sampler'

// ---- Walking the IR ----

const isNode = x => x && typeof x == 'object'
// Nodes of one kind have the same keys, so the children of each kind are looked up once. Cases have no kind.
const KIDS = {}
const children = n => {
  const result = []
  for (const key of n.kind ? KIDS[n.kind] ||= CHILDREN.filter(k => k in n) : CHILDREN) {
    const c = n[key]
    if (Array.isArray(c)) { for (const x of c) if (isNode(x)) result.push(x) }
    else if (isNode(c)) result.push(c)
  }
  return result
}
const CHILDREN = words('target object left arg value right test then else index init args cases body update')
const some = (n, f) => f(n) || children(n).some(c => some(c, f))

const isOut = p => p.quals.out || p.quals.inout

// Whether execution can continue after a list of statements. May be true when it cannot.
const isJump = n => /^(return|discard|break|continue)$/.test(n.kind)
const completes = list => {
  const last = list.at(-1)
  return !last || !isJump(last) && (last.kind != 'block' || completes(last.body))
    && (last.kind != 'if' || completes(last.then) || completes(last.else))
}

// ---- Expressions as text ----
// A value is { s, p, op, lt, k, st, fx, call, raw }:
//   s     WGSL text
//   p     precedence of its outermost operator: 9 is a primary expression, 8 unary, 7 to 2 as in PRECEDENCE
//   lt    ends in a comparison with <, which a > further on could turn into a template, as in f(a < b, c > (d))
//   k     value if it is a constant expression in WGSL: a flat array of numbers, as in the IR
//   st    stable: gives the same result when evaluated later
//   fx    calls a function that may have side effects
//   call  is just a function call, so it can be a statement
//   raw   [left operand, operator, right operand]: for making compound assignments

const PRECEDENCE = {}
;['&& ||', '& | ^', '== != < > <= >=', '<< >>', '+ -', '* / %'].map((ops, i) => words(ops).map(op => PRECEDENCE[op] = i + 2))

const atom = (s, k) => ({ s, p: 9, st: true, k })
const primary = v => v.p > 8 ? v.s : `(${v.s})`
const join = vs => vs.map(v => vs.length > 1 && v.lt ? `(${v.s})` : v.s).join(', ')
const merge = (vs, s, more) => {
  let fx = false, st = true
  for (const v of vs) {
    if (v.fx) fx = true
    if (!v.st) st = false
  }
  return { s, p: 9, fx, st, ...more }
}
const callOf = (name, ...vs) => merge(vs, `${name}(${join(vs)})`)
const prefix = (op, v) => merge([v], op + (v.p < 8 || op + v.s[0] == '--' ? `(${v.s})` : v.s), { p: 8 })
const infix = (l, op, r) => {
  const p = PRECEDENCE[op]
  // WGSL has no precedence between many of the operators. The digits are what an operand has to exceed, by `p`.
  const left = l.p > '  375756'[p] || p < 4 && l.op == op ? l.s : `(${l.s})`, bare = r.p > '  375767'[p]
  return merge([l, r], `${left} ${op} ${bare ? r.s : `(${r.s})`}`, { p, op, lt: op == '<' || p < 3 && bare && r.lt, raw: [l.s, op, r.s] })
}
const swizzle = (v, indices) => merge([v], `${primary(v)}.${indices.map(i => 'xyzw'[i]).join('')}`)
// The first of `rows` components.
const trim = (v, rows, n) => n < rows ? swizzle(v, range(n)) : v
const element = (v, i) => merge([v], `${primary(v)}[${i}]`)

// WGSL evaluates constant expressions when it compiles, and rejects those that overflow or have no finite result, where
// GLSL gives infinity, NaN or wraps around. The parser has already replaced every constant expression with its value, so
// constants only appear here as operands. `k` is the value of those, and where an operation that this file adds could
// fail with constant operands, they are put in `let` declarations, which are not constant expressions.
const { fround } = Math
const finite = k => k?.every(Number.isFinite)
const convert = (x, base) => base == 'float' ? fround(x) : base == 'bool' ? +!!x : base == 'uint' ? x >>> 0 : x | 0

const scalarText = (base, x) => {
  if (base == 'bool') return `${!!x}`
  if (base != 'float') return base == 'uint' ? x + 'u' : `${x}`
  if (Object.is(x, -0)) return '-0.0'
  let digits = 1, s
  if (Number.isInteger(x) && x < 1e6 && x > -1e6) return x + '.0'
  while (fround(s = +x.toPrecision(digits)) != x) digits++
  return /[.e]/.test(s) ? `${s}` : s + '.0'
}

// Inverse matrices. That of 4x4 is from Lengyel, "Foundations of Game Engine Development", volume 1.
const INVERSE = [, , ['return mat2x2f(_a[1][1], -_a[0][1], -_a[1][0], _a[0][0]) * (1.0 / determinant(_a));'],
  ['let _b = cross(_a[1], _a[2]);', 'return transpose(mat3x3f(_b, cross(_a[2], _a[0]), cross(_a[0], _a[1]))) * (1.0 / dot(_a[0], _b));'],
  ['let _b = _a[0].xyz;', 'let _c = _a[1].xyz;', 'let _d = _a[2].xyz;', 'let _e = _a[3].xyz;',
    'let _s = cross(_b, _c);', 'let _t = cross(_d, _e);', 'let _u = _b * _a[1].w - _c * _a[0].w;', 'let _v = _d * _a[3].w - _e * _a[2].w;',
    'return transpose(mat4x4f(vec4f(cross(_c, _v) + _t * _a[1].w, -dot(_c, _t)), vec4f(cross(_v, _b) - _t * _a[0].w, dot(_b, _t)), '
      + 'vec4f(cross(_e, _u) + _s * _a[3].w, -dot(_e, _s)), vec4f(cross(_u, _d) - _s * _a[2].w, dot(_d, _s)))) * (1.0 / (dot(_s, _v) + dot(_t, _u)));']]

const COMPARISONS = { lessThan: '<', lessThanEqual: '<=', greaterThan: '>', greaterThanEqual: '>=', equal: '==', notEqual: '!=' }
const RENAMED = { inversesqrt: 'inverseSqrt', roundEven: 'round', dFdx: 'dpdx', faceforward: 'faceForward' }

// Puts the lines of WGSL code together. Blocks are indented here, so nothing before this has to.
const print = lines => {
  let depth = 0, text = ''
  for (const line of lines) {
    if (line[0] == '}') depth--
    text += '  '.repeat(depth) + line + '\n'
    if (line.at(-1) == '{') depth++
  }
  return text
}
const section = lines => lines.length ? [...lines, ''] : []

// Gives `vars` the locations they ask for, and the first free ones to the others: name -> location
const assignLocations = vars => {
  const taken = new Set, result = {}
  for (const given of [true, false]) for (const { name, type, quals: { location } } of vars) if (given == (location != null)) {
    const slots = range(locations(type))
    let at = location || 0
    while (!given && slots.some(i => taken.has(at + i))) at++
    for (const i of slots) taken.add(at + i)
    result[name] = at
  }
  return result
}

// ---- Translation ----

// `sources`: [IR, stage] of each module
const compile = (sources, { entryPoint = 'main', group = 0, flipY, convertDepth = true, varyings: given, prelude = '', functions = {}, variables = {} }) => {
  const inPrelude = name => RegExp(`\\b${name}\\b`).test(prelude)

  // ---- Resources and locations, shared by the stages ----
  const warnings = new Set, varyings = new Map
  // Uniforms outside of blocks are members of one buffer, which has the key ''.
  const uniforms = new Map, textures = new Map, defaults = { name: 'uniforms', type: { name: 'Uniforms' }, rm: false }, blocks = new Map([['', defaults]])
  const layout = ({ type, quals, rm }) => type.name + JSON.stringify(std140(type, quals ? rowMajor(quals, false) : rm))
  const put = (map, key, entry) => {
    const first = memo(map, key, () => entry)
    if (STRICT && layout(first) != layout(entry)) throw Error(`Uniform '${entry.name}' has different types in the two stages`)
  }
  let attributes, targets, height

  // Finds what a module uses, starting from main() if there is a stage. Returns what is needed of it before write(), which
  // translates the module once all modules are known. That in turn returns a function that gives the final code.
  const load = ([ir, stage]) => {
    const used = new Set, assigned = new Set, locals = new Set, reachable = new Set, impure = new Set, shared = new Map
    let invariant = ''
    // Built-in variables can have several objects (see "Sets are shared" in README.md), so one of them stands for all.
    const canon = v => {
      if (!v.builtin || locals.has(v)) return v
      if (v.quals.invariant && v.name == 'gl_Position') invariant = '@invariant '
      return memo(shared, v.name || v.type.name, () => v)
    }
    // The variable that an expression is a part of, if any.
    const root = e => {
      while (e.object) e = e.object
      return e.kind == 'ref' && canon(e.ref)
    }
    const visit = fn => {
      if (reachable.has(fn) || isLanguage(fn)) return
      if (STRICT && !fn.body && !fn.builtin) throw Error(`Function '${signature(fn)}' has no definition`)
      reachable.add(fn)
      if (!fn.body) return
      for (const p of fn.params) locals.add(p)
      fn.body.forEach(walk)
    }
    // Returns whether a node has side effects, and adds those to `impure`.
    const walk = n => {
      let fx = n.kind == 'assign'
      if (fx) assigned.add(root(n.target))
      if (n.kind == 'var') locals.add(n)
      if (n.kind == 'call') {
        visit(n.fn)
        fx = !isLanguage(n.fn)
        n.fn.params.forEach((p, i) => {
          if (isOut(p)) fx = assigned.add(root(n.args[i]))
        })
      }
      if (n.kind == 'ref') {
        const v = canon(n.ref)
        if (!locals.has(v) && !used.has(v)) {
          used.add(v)
          if (v.init && !v.value) walk(v.init)
        }
      }
      for (const c of children(n)) if (walk(c)) fx = true
      if (fx) impure.add(n)
      return fx
    }
    const main = ir.functions.find(f => f.name == 'main' && !f.params.length)
    if (STRICT && stage && !main) throw Error(`The ${stage} shader has no main()`)
    stage ? visit(main) : ir.functions.forEach(visit)

    const own = v => v.builtin && (/^gl_/.test(v.name) || v.name in variables)
    const globals = [...[...used].filter(v => v.builtin), ...ir.globals]
    const io = kind => stage ? globals.filter(v => v.quals[kind] && !own(v)) : []
    const gl = name => !(name in variables) && [...used].find(v => v.builtin && v.name == name)
    if (stage == 'fragment' && !flipY && gl('gl_FragCoord')) height = { name: 'gl_ViewportHeight', type: FLOAT, quals: {} }

    const types = new Map, buffered = new Set   // each stage has its own objects for the same struct
    for (const v of globals) if (v.quals.uniform && used.has(v) && !own(v)) {
      const key = resourceKey(v), { name, quals } = v, type = v.type.of || v.type
      buffered.add(v)
      // Each element of an array of blocks is a buffer of its own.
      if (isBlock(v)) for (const i of v.type.of ? range(v.type.size).map(i => `[${i}]`) : ['']) {
        types.set(key + i, type)
        put(blocks, key + i, { name: type.name + i, type, rm: rowMajor(quals, false) })
      }
      else {
        types.set(key, v.type)
        for (const { path, type } of samplersIn(v.type)) put(textures, key + path, { name: name + path, type, sampler: {} })
        if (hasData(v.type)) put(uniforms, key, { name, type: v.type, quals, index: uniforms.size })
      }
    }

    const write = () => {
      // ---- Names ----
      // Every name is used once in the module, so that no scope can hide another. Those of the caller are kept: the
      // entry point, what the prelude declares, and structs from define(), which the prelude may use.
      const kept = new Set([entryPoint])
      for (const [, name] of prelude.matchAll(/\b(?:fn|struct|alias|const|override|var(?:\s*<[^>]*>)?)\s+(\w+)/g)) kept.add(name)
      const keep = t => {
        for (; t; t = t.of) if (t.fields && t.builtin && !kept.has(t.name)) {
          kept.add(t.name)
          t.fields.map(f => keep(f.type))
        }
      }
      for (const v of [...used, ...locals]) keep(v.type)
      for (const fn of reachable) keep(fn.type)
      let count = 0
      const fresh = () => {
        let name
        while (kept.has(name = shortName(count++)));
        return name
      }

      // ---- Statements written so far ----
      let out = []
      const push = (...lines) => { out.push(...lines) }
      // Returns the result of f() and the statements it wrote.
      const capture = f => {
        const saved = out, lines = out = [], result = f()
        out = saved
        return [result, lines]
      }

      // ---- Types and helper functions ----
      const declarations = [], helpers = [], helperNames = new Map
      const struct = (name, fields) => declarations.push(`struct ${name} {`, ...fields, '}', '')
      // A function that is written when first used. Its parameters are _a, _b and so on. Returns the name.
      const helper = (key, params, type, body) => memo(helperNames, key, () => {
        const name = fresh()
        helpers.push(`fn ${name}(${params.map((t, i) => `_${'abcde'[i]}: ${t}`).join(', ')}) -> ${type} {`, ...body(), '}', '')
        return name
      })

      // Members of structs from define() keep their names, as the prelude may use them.
      const fieldName = (t, i) => t.builtin ? t.fields[i].name : shortName(i)
      // Calls f(type, name, quals) for the members of a struct that are not samplers.
      const members = (t, f) => t.fields.flatMap(({ type, quals }, i) => hasData(type) ? f(type, fieldName(t, i), quals) : [])

      const structNames = new Map
      const typeText = t => t.of ? `array<${typeText(t.of)}, ${t.size}>`
        : t.cols > 1 ? `mat${t.cols}x${t.rows}f`
        : t.cols ? t.rows < 2 ? SCALARS[t.base] : `vec${t.rows}${t.base == 'bool' ? '<bool>' : t.base[0]}`
        : memo(structNames, t, () => {
          const name = t.builtin ? t.name : fresh()
          struct(name, members(t, (type, name) => `${name}: ${typeText(type)},`))
          return name
        })

      // Types in uniform buffers, where std140 differs from the layout of WGSL types. `rm`: matrices are row-major.
      const hostNames = [new Map, new Map]
      const hostText = (t, rm, inArray) => {
        if (t.of) return `array<${hostText(t.of, rm, true)}, ${t.size}>`
        if (t.fields) return memo(hostNames[+rm], t, () => {
          const name = fresh()
          // The alignment of the first member makes that of the struct and its size multiples of 16.
          let align = '@align(16) '
          struct(name, members(t, (type, name, quals) => {
            const line = `${align}${name}: ${hostText(type, rowMajor(quals, rm))},`
            align = ''
            return line
          }))
          return name
        })
        if (t.cols > 1) {
          const [cols, rows] = rm ? [t.rows, t.cols] : [t.cols, t.rows]
          return rows < 3 ? `array<vec4f, ${cols}>` : `mat${cols}x${rows}f`
        }
        return typeText(num(t.base == 'bool' ? 'uint' : t.base, inArray && t.rows < 3 ? 4 : t.rows))
      }
      const isNative = (t, rm, inArray) => t.of ? isNative(t.of, rm, true)
        : t.cols > 1 ? !rm && t.rows > 2 : t.cols && t.base != 'bool' && (!inArray || t.rows > 2)
      // Converts the text `s` of a value in a uniform buffer.
      const fromHost = (s, t, rm, inArray) => {
        if (isNative(t, rm, inArray)) return atom(s)
        if (t.cols == 1) {
          const v = atom(inArray && t.rows < 3 ? s + ['.x', '.xy'][t.rows - 1] : s)
          return t.base == 'bool' ? infix(v, '!=', empty(num('uint', t.rows))) : v
        }
        const to = typeText(t)
        return atom(`${helper(`load ${to} ${rm}`, [hostText(t, rm)], to, () =>
          t.of ? [`var _r: ${to};`, `for (var _i = 0; _i < ${t.size}; _i++) {`, `_r[_i] = ${fromHost('_a[_i]', t.of, rm, true).s};`, '}', 'return _r;']
            : [`return ${t.fields ? `${to}(${join(members(t, (type, name, quals) => fromHost('_a.' + name, type, rowMajor(quals, rm))))})`
              : rm ? `transpose(${fromHost('_a', num('float', t.cols, t.rows), false).s})`
              : `${to}(${range(t.cols).map(i => `_a[${i}].xy`).join(', ')})`};`])}(${s})`)
      }

      // ---- Values ----
      const literal = (t, k) => {
        // Constants of another type, as when converting to this one.
        if (t.cols) k = k.map(x => convert(x, t.base))
        let at = 0
        const one = (base, x) => Number.isFinite(x) ? scalarText(base, x)
          : `${helper('float', ['u32'], 'f32', () => ['return bitcast<f32>(_a);'])}(${new Uint32Array(new Float32Array([x]).buffer)[0]}u)`
        const text = t => {
          if (t.rows * t.cols == 1) return one(t.base, k[at++])
          let parts
          if (t.cols) {
            parts = k.slice(at, at += t.cols * t.rows)
            if (t.cols < 2 && parts.every(x => Object.is(x, parts[0]))) parts.length = 1
            parts = parts.map(x => one(t.base, x))
          }
          else parts = t.of ? range(t.size).map(() => text(t.of)) : t.fields.map(f => text(f.type))
          return `${typeText(t)}(${parts.join(', ')})`
        }
        const s = text(t)
        return { s, p: s[0] == '-' ? 8 : 9, st: true, k: finite(k) ? k : undefined }
      }
      const zero = t => literal(t, range(t.rows).map(() => 0))
      const empty = t => atom(t.rows < 2 ? scalarText(t.base, 0) : typeText(t) + '()')

      const temp = v => {
        const name = fresh()
        push(`let ${name} = ${v.s};`)
        return atom(name)
      }
      // For values that are written more than once.
      const once = v => v.st && /^-?[\w.]+$/.test(v.s) ? v : temp(v)
      // For operands of what WGSL might not be able to evaluate as a constant expression.
      const runtime = vs => vs.every(v => v.k) ? vs.map(temp) : vs

      // Evaluates operands in order. If a later one needs statements, those before it are kept in variables.
      const sequence = fs => {
        const parts = fs.map(capture), last = parts.findLastIndex(([, lines]) => lines.length)
        return parts.map(([v, lines], i) => {
          push(...lines)
          return i < last && !v.lv && !v.st ? temp(v) : v
        })
      }
      const exprs = es => sequence(es.map(e => () => expr(e)))

      const splat = (v, from, to) => from.rows == to.rows ? v : v.k ? literal(to, range(to.rows).map(() => v.k[0])) : callOf(typeText(to), v)
      const convertTo = (base, from, v) => {
        const to = num(base, from.rows)
        return from.base == base ? v : v.k ? literal(to, v.k) : base == 'bool' ? infix(v, '!=', zero(from)) : callOf(typeText(to), v)
      }

      // Whether evaluating `e` can change the variable `v`.
      const writes = (e, v) => assigned.has(v) && some(e, n => n.kind == 'assign' ? root(n.target) == v
        : n.kind == 'call' && (!locals.has(v) && !isLanguage(n.fn) || n.fn.params.some((p, i) => isOut(p) && root(n.args[i]) == v)))

      // ---- Operators ----
      const equal = (op, type, ...vs) => {
        const [l, r] = vs, not = op == '!='
        if (type.cols == 1) return type.rows < 2 ? infix(l, op, r) : callOf(not ? 'any' : 'all', infix(l, op, r))
        const text = typeText(type), part = (type, path) => equal('==', type, atom('_a' + path), atom('_b' + path))
        const v = callOf(helper('equal_' + text, [text, text], 'bool', () => type.of
          ? [`for (var _i = 0; _i < ${type.size}; _i++) {`, `if (${prefix('!', part(type.of, '[_i]')).s}) {`, 'return false;', '}', '}', 'return true;']
          : [`return ${(type.fields ? members(type, (t, name) => part(t, '.' + name))
            : range(type.cols).map(i => part(num('float', type.rows), `[${i}]`))).reduce((a, b) => infix(a, '&&', b)).s};`]), l, r)
        return not ? prefix('!', v) : v
      }

      const matrixOperator = (op, type, lt, l, rt, r) => {
        const part = (t, name, i) => t.cols > 1 ? `${name}[${i}]` : name, text = typeText(type)
        return callOf(helper(`${{ '+': 'add', '-': 'subtract', '*': 'multiply', '/': 'divide' }[op]}_${typeText(lt)}_${typeText(rt)}`, [lt, rt].map(typeText), text, () =>
          [`return ${text}(${range(type.cols).map(i => `${part(lt, '_a', i)} ${op} ${part(rt, '_b', i)}`).join(', ')});`]), l, r)
      }

      const binary = (op, type, lt, l, rt, r) => {
        if (op == '==' || op == '!=') return equal(op, lt, l, r)
        const both = lt.cols > 1 && rt.cols > 1, int = /int/.test(lt.base)
        if (lt.cols > 1 || rt.cols > 1) return op == '*' || both && op != '/' ? infix(l, op, r) : matrixOperator(op, type, lt, l, rt, r)
        const p = PRECEDENCE[op]
        // Constant shifts by too much and divisions by zero are errors in WGSL, even if the left operand is not constant.
        if (p == 5 ? r.k?.some(x => x < 0 || x > 31) : int && p == 7 && op != '*' && r.k?.includes(0)) r = temp(r)
        if (p == 5) r = splat(convertTo('uint', rt, r), rt, num('uint', lt.rows))
        if (p == 3) {
          l = splat(l, lt, type)
          r = splat(r, rt, type)
        }
        return infix(l, op == '^^' ? '!=' : op, r)
      }

      const unary = ({ op, arg, type }) => {
        const v = expr(arg)
        return op == '+' ? v : op != '-' ? prefix(op, v)
          : type.cols > 1 ? infix(literal(FLOAT, [-1]), '*', v) : type.base == 'uint' ? infix(empty(type), '-', v) : prefix('-', v)
      }

      // Runs one of two branches, which are from capture(), and keeps its result.
      const branch = (type, test, a, b) => {
        const name = fresh()
        push(`var ${name}: ${typeText(type)};`, `if (${test.s}) {`, ...a[1], `${name} = ${a[0].s};`, '} else {', ...b[1], `${name} = ${b[0].s};`, '}')
        return atom(name)
      }
      const logic = e => {
        const l = expr(e.left), and = e.op == '&&', r = capture(() => expr(e.right)), skip = [atom(`${!and}`), []]
        return !r[1].length ? infix(l, e.op, r[0]) : and ? branch(BOOL, l, r, skip) : branch(BOOL, l, skip, r)
      }
      const conditional = e => {
        const test = expr(e.test), a = capture(() => expr(e.then)), b = capture(() => expr(e.else))
        // select() evaluates both, which must not be noticeable, and should not be slow.
        return a[1].length || b[1].length || a[0].fx || b[0].fx || e.type.cols != 1 ? branch(e.type, test, a, b)
          : callOf('select', b[0], a[0], test.fx ? temp(test) : test)
      }

      // ---- Variables ----
      const places = new Map   // var -> value for reading it; `pointer` is the name of a ptr parameter
      const globalLines = []
      const read = v => memo(places, v, () => {
        const { name, type, quals, value, builtin } = v, text = typeText(type)
        if (builtin && name in variables) return { ...atom(/^[\w.]+$/.test(variables[name]) ? variables[name] : `(${variables[name]})`), st: false }
        const range = builtin && name == 'gl_DepthRange', k = range ? [0, 1, 1] : quals.const && value
        if (k && !finite(k)) return literal(type, k)
        if (quals.const && !v.init) {
          if (STRICT && !inPrelude(name)) throw Error(`Constant '${name}' has no value: define it in options.variables or options.prelude`)
          return atom(name)
        }
        const here = fresh()
        globalLines.push(`${k ? 'const' : 'var<private>'} ${here}${range ? '' : ': ' + text}${finite(k || value) ? ` = ${literal(type, k || value).s}` : ''};`)
        return { ...atom(here, k || undefined), st: k || !assigned.has(v) }
      })

      // Expressions within uniform buffers are followed down to what is needed, and converted at the end.
      const isRowMajor = e => e.kind == 'ref' ? rowMajor(canon(e.ref).quals, false)
        : e.kind == 'field' ? rowMajor(e.object.type.fields[e.index].quals, isRowMajor(e.object)) : isRowMajor(e.object)
      const isHost = e => e.kind == 'ref' ? buffered.has(canon(e.ref))
        : e.kind == 'field' ? isHost(e.object)
        : e.kind == 'index' && isHost(e.object) && (e.object.type.of || e.object.type.cols > 1 && !isRowMajor(e.object))
      const bufferNames = new Map
      const buffer = key => {
        current.resources.add(blocks.get(key))
        return memo(bufferNames, key, fresh)
      }
      const uniform = i => `${buffer('')}.${fieldName(defaultType, i)}`
      const host = e => {
        const { kind, object } = e, inArray = kind == 'index' && object.kind == 'ref' && isBlock(canon(object.ref))   // an array of blocks
        if (kind == 'ref' || inArray) {
          const v = canon((inArray ? object : e).ref), i = inArray && constantIndex(e), key = resourceKey(v)
          return isBlock(v) ? buffer(key + (inArray ? `[${i}]` : '')) : uniform(uniforms.get(key).index)
        }
        return kind == 'field' ? `${host(object)}.${fieldName(object.type, e.index)}`
          : `${pin(impure.has(e.index), () => host(object))}[${indexOf(e.index).s}]`
      }
      const constantIndex = e => {
        const { k } = expr(e.index)
        if (STRICT && !k) throw Error('Arrays of samplers and uniform blocks need constant indices')
        return k[0]
      }

      // While `pinned`, indices are kept in variables, because something evaluated later could change them.
      let pinned = false
      const pin = (on, f) => {
        const saved = pinned
        pinned ||= on
        const result = f()
        pinned = saved
        return result
      }
      const indexOf = e => {
        const v = expr(e)
        return pinned && !v.st ? temp(v) : v
      }

      // Where to assign: { lv: true, s, v }, with `sw` for several components: those of `s` in order.
      const lvalue = e => {
        const { kind, object } = e, to = (s, sw) => ({ lv: true, s, sw })
        if (kind == 'ref') {
          const v = canon(e.ref)
          return { ...to(read(v).s), v }
        }
        if (STRICT && !object) throw Error('Cannot assign to this expression')
        const { s, sw } = pin(kind == 'index' && impure.has(e.index), () => lvalue(object))
        if (kind == 'field') return to(`${s}.${fieldName(object.type, e.index)}`)
        if (kind == 'index') {
          const { s: i, k } = indexOf(e.index)
          return to(!sw ? `${s}[${i}]` : k ? `${s}.${'xyzw'[sw[k[0]]]}` : `${s}[vec${sw.length}i(${sw.join(', ')})[${i}]]`)
        }
        const indices = e.indices.map(i => sw ? sw[i] : i)
        return indices[1] == null ? to(swizzle(atom(s), indices).s) : to(s, indices)
      }
      const fetch = ({ s, sw }) => ({ s: sw ? swizzle(atom(s), sw).s : s, p: 9 })
      const store = ({ s, sw }, v) => {
        const { raw } = v
        if (sw) {
          v = once(v)
          sw.map((c, i) => push(`${s}.${'xyzw'[c]} = ${v.s}.${'xyzw'[i]};`))
        }
        else push(raw?.[0] != s || /[24]/.test(PRECEDENCE[raw[1]]) ? `${s} = ${v.s};` : v.counter && /^1u?$/.test(raw[2]) && /[+-]/.test(raw[1]) ? s + raw[1] + raw[1] + ';' : `${s} ${raw[1]}= ${raw[2]};`)
      }
      const assign = ({ target, op, value, post }, wanted) => {
        const t = target.type
        // Whether the target is written more than once, or read again.
        const twice = wanted || target.indices?.[1] != null || impure.has(target) || impure.has(value)
        const [lv, v] = sequence([() => pin(twice, () => lvalue(target)), () => expr(value)])
        const old = post && wanted && temp(fetch(lv))
        store(lv, op ? { ...binary(op, t, t, fetch(lv), value.type, v), counter: t.cols * t.rows == 1 && t.base != 'float' } : v)
        return wanted && (old || fetch(lv))
      }

      // ---- Constructors ----
      const construct = e => {
        const t = e.type, from = e.args.map(a => a.type), args = exprs(e.args), [a] = args, [at] = from, { base, rows, cols } = t
        const make = vs => callOf(typeText(t), ...vs)
        if (!cols) return make(args)
        if (cols * rows == 1) return convertTo(base, num(at.base, 1), trim(at.cols > 1 ? element(a, 0) : a, at.rows, 1))
        if (!args[1]) {
          if (at.cols == cols && at.rows == rows) return convertTo(base, at, a)
          const scalar = at.cols * at.rows == 1
          if (scalar && cols < 2) return splat(convertTo(base, at, a), at, t)
          if (cols > 1 && (scalar || at.cols > 1)) {
            const v = once(scalar ? convertTo(base, at, a) : a), unit = (c, r) => literal(FLOAT, [+(c == r)])
            return make(scalar ? range(cols * rows).map(i => i % (rows + 1) ? unit(0, 1) : v) : range(cols).map(c => {
              const rest = range(rows).map(r => unit(c, r)), column = num(base, rows)
              return c >= at.cols ? literal(column, rest.map(v => v.k[0]))
                : rows > at.rows ? callOf(typeText(column), element(v, c), ...rest.slice(at.rows)) : trim(element(v, c), at.rows, rows)
            }))
          }
        }
        // Components in order, where the last argument may have too many. Matrices are made of either columns or scalars.
        const byScalar = cols > 1 && !from.every(f => f.cols < 2 && f.rows == rows), parts = []
        let left = cols * rows
        const add = (v, f, n) => {
          const take = Math.min(n, left)
          left -= take
          if (take) parts.push(convertTo(base, num(f.base, take), trim(v, n, take)))
        }
        args.forEach((v, i) => {
          const f = from[i]
          if (f.rows > 1 && (byScalar || f.cols > 1)) v = once(v)
          for (const c of range(f.cols)) {
            const column = f.cols > 1 ? element(v, c) : v
            if (byScalar && f.rows > 1) for (const r of range(f.rows)) add(swizzle(column, [r]), f, 1)
            else add(column, f, f.rows)
          }
        })
        return make(parts)
      }

      // ---- Built-in functions ----
      let derivatives = false
      const builtin = e => {
        const { name } = e.fn, t = e.type, types = e.args.map(a => a.type), [at, bt] = types, text = typeText(t)
        if (name == 'modf') {
          const [x, lv] = sequence([() => expr(e.args[0]), () => pin(true, () => lvalue(e.args[1]))]), { s } = temp(callOf(name, x))
          store(lv, atom(s + '.whole'))
          return atom(s + '.fract')
        }
        const args = exprs(e.args), [a, b, c] = args, op = COMPARISONS[name]
        if (op) return infix(a, op, b)
        const helped = (...body) => callOf(helper(`${name}_${typeText(at)}`, types.map(typeText), text, () => body), ...args)
        if (/BitsTo/.test(name)) return callOf(`bitcast<${text}>`, a)
        if (/^(dF|fw)/.test(name)) derivatives = true

        switch (name) {
          case 'atan': return callOf(b ? 'atan2' : name, ...args)
          case 'not': return prefix('!', a)
          case 'dFdy': return flipY ? callOf('dpdy', a) : prefix('-', callOf('dpdy', a))
          case 'mix': return types[2].base == 'bool' ? callOf('select', ...args) : callOf(name, ...args)
          case 'clamp': case 'smoothstep': {
            // Constant bounds in the wrong order are an error in WGSL, though reversed smoothstep() works everywhere.
            const at = +(name == 'clamp'), { k } = args[at + 1]
            if (k && args[at].k?.some((x, i) => x > k[i] || !at && x == k[i])) args[at] = temp(args[at])
          }
          case 'min': case 'max': case 'step': return callOf(name, ...args.map((v, i) => splat(v, types[i], t)))
          case 'mod': return callOf(helper('mod_' + text, [text, text], text, () => ['return _a - _b * floor(_a / _b);']), a, splat(b, bt, t))
          // Comparisons with NaN may be optimized away, so these look at the bits.
          case 'isnan': case 'isinf': {
            const u = num('uint', at.rows), n = x => literal(u, [x, x, x, x].slice(4 - at.rows)).s
            return helped(`return (bitcast<${typeText(u)}>(_a) & ${n(0x7fffffff)}) ${name == 'isnan' ? '>' : '=='} ${n(0x7f800000)};`)
          }
          case 'matrixCompMult': return matrixOperator('*', t, at, a, bt, b)
          case 'outerProduct': return callOf(helper(name + '_' + text, [at, bt].map(typeText), text, () => [`return ${text}(${range(t.cols).map(i => `_a * _b[${i}]`).join(', ')});`]), a, b)
          case 'inverse': return helped(...INVERSE[t.cols])
        }
        // WGSL has these for vectors only.
        if (at.rows < 2) switch (name) {
          case 'dot': return infix(a, '*', b)
          case 'normalize': return callOf('sign', a)
          case 'reflect': return helped('return _a - 2.0 * _b * _a * _b;')
          case 'faceforward': return helped('return select(-_a, _a, _c * _b < 0.0);')
          case 'refract': return helped('let _d = _b * _a;', 'let _r = 1.0 - _c * _c * (1.0 - _d * _d);',
            'return select(_c * _a - (_c * _d + sqrt(max(_r, 0.0))) * _b, 0.0, _r < 0.0);')
        }
        // packSnorm2x16 is pack2x16snorm
        return callOf(RENAMED[name] || name.replace(/(Half|.norm)2x16/, (_, f) => '2x16' + (f == 'Half' ? 'float' : f.toLowerCase())), ...args)
      }

      // ---- Textures ----
      const samplerPairs = new Map   // parameter -> path -> { t, s }: names of a texture and its sampler
      const textureNames = new Map   // key -> the same
      // The names for the sampler expression `e` followed by `path`, that of a member.
      const resolveSampler = (e, path) => {
        for (; e.object; e = e.object) path = (e.kind == 'index' ? `[${constantIndex(e)}]` : '.' + e.name) + path
        const v = canon(e.ref), { resources } = current, key = resourceKey(v) + path, entry = textures.get(key)
        if (samplerPairs.has(v)) return samplerPairs.get(v)[path]
        const names = memo(textureNames, key, () => ({ t: fresh() }))
        resources.add(entry)
        return {
          t: names.t,
          get s() {
            resources.add(entry.sampler)
            return names.s ||= fresh()
          }
        }
      }

      const texture = e => {
        const { name } = e.fn, { type } = e.args[0], { dim, base, shadow } = type, isArray = dim == '2DArray'
        const names = resolveSampler(e.args[0], ''), t = atom(names.t), [p0, ...rest] = exprs(e.args.slice(1))
        const size = dim == '3D' || dim == 'Cube' ? 3 : 2, vector = `vec${size}`
        const offsetText = v => {
          if (STRICT && !v.k) throw Error(`The offset of ${name}() is not a constant expression`)
          return literal(num('int', size), v.k)
        }
        if (name == 'textureSize') {
          const v = callOf(dim == '3D' ? 'vec3i' : 'vec2i', callOf('textureDimensions', t, p0))
          return isArray ? callOf('vec3i', v, callOf('i32', callOf('textureNumLayers', t))) : v
        }
        let p = p0, uv
        const part = (...indices) => swizzle(p, indices), xy = () => size > 2 ? part(0, 1, 2) : part(0, 1)
        if (/^texel/.test(name)) {
          if (isArray) p = once(p)
          uv = isArray ? xy() : p
          if (rest[1]) uv = infix(...runtime([uv]), '+', offsetText(rest[1]))
          return callOf('textureLoad', t, uv, ...isArray ? [part(2)] : [], rest[0])
        }

        const [, , proj, how, hasOffset] = TEXTURE.exec(name), vertex = stage == 'vertex'
        const detail = rest.splice(0, how == 'Grad' ? 2 : how ? 1 : 0), offset = hasOffset ? [offsetText(rest.shift())] : [], [bias] = rest
        if (proj) [p] = runtime([p])
        if (proj || shadow || isArray) {
          p = once(p)
          uv = xy()
          if (proj) uv = infix(uv, '/', part(e.args[1].type.rows - 1))
        }
        else uv = p
        const layer = isArray ? [atom(`i32(floor(${p.s}.z + 0.5))`)] : []

        if (base != 'float') {
          warnings.add(`Integer texture sampled with ${name}(): uses the nearest texel and clamp-to-edge, whatever the sampler says`)
          // Parameters: texture, coordinates, layer if any, level, offset if not a cube
          const cube = dim == 'Cube', i = cube ? 'vec2i' : vector + 'i', [l, o] = isArray ? ['_d', '_e'] : ['_c', '_d']
          return callOf(helper(`nearest_${base}_${dim}`, [textureType(type), vector + 'f', ...isArray ? ['i32'] : [], 'f32', ...cube ? [] : [i]], `vec4${base[0]}`, () => [
            ...cube ? ['let _m = abs(_b);', 'var _p = vec4f(_b.x * sign(_b.z), -_b.y, _m.z, 4.5 - 0.5 * sign(_b.z));', 'if (_m.x >= _m.y && _m.x >= _m.z) {',
              '_p = vec4f(-_b.z * sign(_b.x), -_b.y, _m.x, 0.5 - 0.5 * sign(_b.x));', '} else if (_m.y >= _m.z) {',
              '_p = vec4f(_b.x, _b.z * sign(_b.y), _m.y, 2.5 - 0.5 * sign(_b.y));', '}'] : [],
            `let _l = clamp(i32(round(${l})), 0, i32(textureNumLevels(_a)) - 1);`, `let _s = ${i}(textureDimensions(_a, _l));`,
            `return textureLoad(_a, clamp(${i}(floor(${cube ? '(_p.xy / _p.z * 0.5 + 0.5) * vec2f' : `_b * ${vector}f`}(_s)))${cube ? '' : ' + ' + o}, ${i}(), _s - 1), ${
              cube ? 'i32(_p.w), ' : isArray ? 'clamp(_c, 0, i32(textureNumLayers(_a)) - 1), ' : ''}_l);`
          ]), t, uv, ...layer, how == 'Lod' ? detail[0] : literal(FLOAT, [0]), ...cube ? [] : [offset[0] || atom(i + '()')])
        }

        let kind = how == 'Lod' || !how && vertex ? 'Level' : how || (bias ? 'Bias' : ''), extra = how ? detail : bias ? [bias] : vertex ? [literal(FLOAT, [0])] : []
        if (shadow) {
          if (how == 'Grad' || how && detail[0].k?.[0] !== 0) warnings.add(`${name}() with a ${type.name} reads level 0`)
          if (bias) warnings.add(`${name}() with a ${type.name} ignores the bias`)
          kind = how || vertex ? 'CompareLevel' : 'Compare'
          extra = [proj ? infix(part(2), '/', part(3)) : part(dim == '2D' ? 2 : 3)]
        }
        if (!how && !vertex) derivatives = true
        return callOf('textureSample' + kind, t, atom(names.s), uv, ...layer, ...extra, ...offset)
      }

      // ---- Calls of other functions ----
      // What each function uses. Code that can never run is not always written, so this can be less than what was found above.
      const uses = new Map, track = fn => uses.set(fn, current = { calls: new Set, resources: new Set })
      let current
      track()   // of undefined: the entry point and initialization
      const general = current, functionNames = new Map
      const call = ({ fn, args }) => {
        const { params, type } = fn, target = functionNames.get(fn), isVoid = type.kind == 'void'
        current.calls.add(fn)
        const values = sequence(args.map((a, i) => () => isOut(params[i]) ? pin(true, () => lvalue(a)) : hasData(a.type) ? expr(a) : atom('')))
        const after = [], passed = [], direct = new Set
        const pointers = values.map(({ lv, v }) => {
          // Variables of this function can be passed as they are, if only once. Everything else is copied in and out.
          if (!lv || !locals.has(v) || direct.has(v)) return
          direct.add(v)
          const place = read(v)
          return place.pointer || '&' + place.s
        })
        const copies = values.some((v, i) => v.lv && !pointers[i])
        values.forEach((v, i) => {
          const { type, quals } = params[i]
          for (const { path, type: { base } } of samplersIn(type)) {
            const pair = resolveSampler(args[i], path)
            passed.push(atom(pair.t))
            if (base == 'float') passed.push(atom(pair.s))
          }
          if (!hasData(type)) return
          if (v.lv && !pointers[i]) {
            const name = fresh()
            push(`var ${name}: ${typeText(type)}${quals.inout ? ` = ${fetch(v).s}` : ''};`)
            after.push([v, atom(name)])
            passed.push(atom('&' + name))
          }
          else passed.push(v.lv ? atom(pointers[i]) : copies && !v.st ? temp(v) : v)
        })
        let result = target.call ? { s: `(${target(...passed.map(v => v.s))})`, p: 9, fx: true } : { s: `${target}(${join(passed)})`, p: 9, fx: true, call: true }
        if (after.length) {
          if (isVoid) push(result.s + ';')
          result = isVoid ? null : temp(result)
          for (const [lv, v] of after) store(lv, v)
        }
        return result
      }

      // ---- Expressions ----
      const expr = e => {
        const { kind, op, type, object } = e
        if (isHost(e)) return fromHost(host(e), type, isRowMajor(e), kind == 'index')
        switch (kind) {
          case 'const': return literal(type, [].concat(e.value).map(Number))
          case 'ref': return read(canon(e.ref))
          case 'unary': return unary(e)
          case 'binary': {
            if (op == ',') return effect(e.left), expr(e.right)
            if (op == '&&' || op == '||') return logic(e)
            const [l, r] = exprs([e.left, e.right])
            return binary(op, type, e.left.type, l, e.right.type, r)
          }
          case 'assign': return assign(e, true)
          case 'cond': return conditional(e)
          case 'swizzle': return swizzle(expr(object), e.indices)
          case 'field': {
            const o = expr(object)
            return merge([o], `${primary(o)}.${fieldName(object.type, e.index)}`)
          }
          case 'index': {
            // Reads the element after evaluating the index, which avoids copying the array, if the index cannot change it.
            const v = root(object)
            const [o, i] = impure.has(e.index) && v && !writes(e.index, v) ? [pin(true, () => expr(object)), expr(e.index)] : exprs([object, e.index])
            return merge([o, i], `${primary(o)}[${i.s}]`)
          }
          case 'construct': return construct(e)
        }
        return isLanguage(e.fn) ? e.args[0].type.dim ? texture(e) : builtin(e) : call(e)
      }
      // Evaluates an expression for its side effects.
      const effect = e => {
        if (e.kind == 'assign') assign(e)
        else if (e.op == ',') effect(e.left), effect(e.right)
        else {
          const v = impure.has(e) && expr(e)
          if (v?.fx) push(`${v.call ? '' : '_ = '}${v.s};`)
        }
      }

      // ---- Statements ----
      let returnType
      const hoisted = new Set
      const statements = list => {
        for (const n of list) {
          statement(n)
          if (isJump(n)) return   // the rest is never reached
        }
      }
      // The lines of a list of statements in a scope of its own.
      const block = list => capture(() => statements(list))[1]
      const variable = v => {
        const { type, name } = v, constant = v.quals.const && finite(v.value), k = constant ? v.value : undefined
        if (constant && hoisted.has(v)) return
        const value = k ? literal(type, k) : v.init && expr(v.init), set = value ? ` = ${value.s};` : ';'
        if (hoisted.has(v)) return value && push(places.get(v).s + set)
        const here = fresh(), fixed = !assigned.has(v)
        places.set(v, { ...atom(here, k), st: fixed })
        push(`${k ? 'const' : fixed && value && type.cols == 1 ? 'let' : 'var'} ${here}: ${typeText(type)}${set}`)
      }

      const loop = n => {
        const [, init] = capture(() => n.init.forEach(statement)), [test, before] = capture(() => n.test && expr(n.test))
        const [body, update] = [capture(() => statements(n.body))[1], capture(() => n.update && effect(n.update))[1]]
        if (!init[1] && !before[0] && !update[1] && !/^const/.test(init[0]) && !/^(let|var)/.test(update[0]))
          return push(!init[0] && !update[0] && test ? `while (${test.s}) {`
            : `for (${init[0] || ';'}${test ? ' ' + test.s : ''};${update[0] ? ' ' + update[0].slice(0, -1) : ''}) {`, ...body, '}')
        const lines = ['loop {', ...before, ...test ? [`if (${prefix('!', test).s}) {`, 'break;', '}'] : [], ...body,
          ...update[0] ? ['continuing {', ...update, '}'] : [], '}']
        push(...init[0] ? ['{', ...init, ...lines, '}'] : lines)
      }

      const switchCases = ({ value, cases }) => {
        const v = expr(value), labels = [], lines = []
        // The whole switch is one scope in GLSL, so a variable can be declared in one case and used in the next.
        for (const c of cases) for (const v of c.body) if (v.kind == 'var' && cases.some(d => d != c && some(d, r => r.ref == v))) {
          hoisted.delete(v)
          if (v.quals.const && finite(v.value)) variable(v)
          else {
            const name = fresh()
            places.set(v, { s: name, p: 9 })
            push(`var ${name}: ${typeText(v.type)};`)
          }
          hoisted.add(v)
        }
        cases.forEach(({ test, body }, i) => {
          labels.push(test == null ? 'default' : scalarText(value.type.base, test))
          if (!body.length && cases[i + 1]) return
          // WGSL cases do not fall through, so the statements that follow are repeated.
          for (let j = i + 1; cases[j] && completes(body); j++) body = [...body, ...cases[j].body]
          const end = body.findIndex(s => s.kind == 'break')
          lines.push(`${labels[1] || labels[0] != 'default' ? 'case ' : ''}${labels.splice(0).join(', ')}: {`, ...block(end < 0 ? body : body.slice(0, end)), '}')
        })
        if (cases.every(c => c.test != null)) lines.push('default: {', '}')
        push(`switch (${v.s}) {`, ...lines, '}')
      }

      const giveUp = () => push(returnType.kind == 'void' ? 'return;' : `return ${typeText(returnType)}();`)
      const statement = n => {
        switch (n.kind) {
          case 'var': return variable(n)
          case 'block': return push('{', ...block(n.body), '}')
          case 'if': {
            push(`if (${expr(n.test).s}) {`, ...block(n.then))
            const [first, ...rest] = block(n.else)
            if (n.else.length == 1 && n.else[0].kind == 'if' && /^if/.test(first)) return push('} else ' + first, ...rest)
            return push(...first ? ['} else {', first, ...rest] : [], '}')
          }
          case 'for': return loop(n)
          case 'do': {
            const body = block(n.body), [test, before] = capture(() => expr(n.test))
            return push('loop {', ...body, 'continuing {', ...before, `break if ${prefix('!', test).s};`, '}', '}')
          }
          case 'switch': return switchCases(n)
          case 'return': return push(n.value ? `return ${expr(n.value).s};` : 'return;')
          case 'break': case 'continue': return push(n.kind + ';')
          // WGSL continues as a helper invocation, which could keep a loop from ending.
          case 'discard': return push('discard;'), giveUp()
        }
        effect(n)
      }

      const functionLines = new Map
      const writeFunction = fn => {
        const params = []
        track(fn)
        returnType = fn.type
        const [, lines] = capture(() => {
          for (const p of fn.params) {
            const pairs = {}, t = p.type
            for (const { path, type } of samplersIn(t)) {
              const pair = pairs[path] = { t: fresh() }
              params.push(`${pair.t}: ${textureType(type)}`)
              if (type.base == 'float') params.push(`${pair.s = fresh()}: ${samplerType(type)}`)
              samplerPairs.set(p, pairs)
            }
            if (!hasData(t)) continue
            const name = fresh(), text = typeText(t), changed = assigned.has(p)
            places.set(p, isOut(p) ? { s: `(*${name})`, p: 9, pointer: name } : { ...atom(name), st: !changed })
            if (isOut(p)) params.push(`${name}: ptr<function, ${text}>`)
            else if (changed) {   // parameters are immutable in WGSL
              const from = fresh()
              params.push(`${from}: ${text}`)
              push(`var ${name}: ${text} = ${from};`)
            }
            else params.push(`${name}: ${text}`)
          }
          statements(fn.body)
          if (fn.type.kind != 'void' && completes(fn.body)) giveUp()
        })
        functionLines.set(fn, [`fn ${functionNames.get(fn)}(${params.join(', ')}) ${fn.type.kind == 'void' ? '' : `-> ${typeText(fn.type)} `}{`, ...lines, '}', ''])
        current = general
      }

      // ---- The module ----
      const defaultType = { ...defaults.type, fields: defaults.type.fields.map((f, i) => ({ ...f, type: types.get([...uniforms.keys()][i]) || f.type })) }
      types.set('', defaultType)
      for (const t of ir.structs) if (globals.every(v => !v.quals.uniform || v.type != t && v.type.of != t) && !samplersIn(t)[0]) typeText(t)
      for (const fn of reachable) {
        let target = fn.body && fresh()
        if (!target) {
          target = functions[signature(fn)] ?? functions[fn.name] ?? ((!STRICT || inPrelude(fn.name)) && fn.name)
          if (STRICT && !target) throw Error(`Function '${signature(fn)}' has no body: define it in options.functions or options.prelude`)
        }
        functionNames.set(fn, target)
      }
      for (const v of globals) if (used.has(v) && !v.quals.uniform) read(v)
      for (const fn of reachable) if (fn.body) writeFunction(fn)

      // Globals whose initial value is not a constant expression in WGSL.
      let initFunction = null
      const [, initial] = capture(() => {
        for (const v of globals) if (used.has(v) && v.init && !finite(v.value) && !(v.quals.const && v.value))
          push(`${read(v).s} = ${(v.value ? literal(v.type, v.value) : expr(v.init)).s};`)
      })
      if (initial[0]) initial.unshift(`fn ${initFunction = fresh()}() {`), initial.push('}', '')

      // ---- Entry point ----
      const entry = []
      // The parts of a variable that each take a location: [path, type]
      const leaves = (t, path = '') => t.of ? range(t.size).flatMap(i => leaves(t.of, `${path}[${i}]`))
        : t.fields ? t.fields.flatMap((f, i) => leaves(f.type, `${path}.${fieldName(t, i)}`))
        : t.cols > 1 ? range(t.cols).map(i => [`${path}[${i}]`, num('float', t.rows)]) : [[path, t]]
      if (stage) {
        const inputs = [], outputs = [], before = [], after = [], input = fresh(), output = fresh()
        // Adds a member to one of the two structs and returns how to write it.
        const field = (fields, attribute, type) => {
          const name = shortName(fields.length)
          fields.push(`@${attribute} ${name}: ${type},`)
          return `${fields == inputs ? input : output}.${name}`
        }
        const each = (v, location, quals, f) => leaves(v.type).forEach(([path, type], i) =>
          f(`location(${location + i})${!quals ? '' : quals.flat || type.base != 'float' ? ' @interpolate(flat)' : quals.centroid ? ' @interpolate(perspective, centroid)' : ''}`,
            type, read(v).s + path))
        const receive = (v, location, quals) => used.has(v) && each(v, location, quals, (attribute, type, to) =>
          before.push(`${to} = ${field(inputs, attribute, typeText(type))};`))
        const system = (name, attribute, type, value) => {
          const v = gl(name)
          if (v) before.push(`${read(v).s} = ${value(field(inputs, `builtin(${attribute})`, type))};`)
        }

        if (stage == 'vertex') {
          for (const v of io('in')) receive(v, attributes[v.name])
          system('gl_VertexID', 'vertex_index', 'u32', s => `i32(${s})`)
          system('gl_InstanceID', 'instance_index', 'u32', s => `i32(${s})`)
          const to = field(outputs, 'builtin(position)', 'vec4f'), position = gl('gl_Position')
          outputs[0] = invariant + outputs[0]
          if (position) {
            const { s } = read(position)
            after.push(`${to} = vec4f(${s}.x, ${flipY ? '-' : ''}${s}.y, ${convertDepth ? `(${s}.z + ${s}.w) * 0.5` : s + '.z'}, ${s}.w);`)
          }
          if (gl('gl_PointSize')) warnings.add('gl_PointSize is ignored: points are one pixel in WebGPU')
          for (const v of io('out')) {
            const varying = varyings.get(v.name)
            if (varying) each(v, varying.location, varying.quals, (attribute, type, from) =>
              after.push(`${field(outputs, attribute, typeText(type))} = ${from};`))
          }
        }
        else {
          for (const v of io('in')) receive(v, varyings.get(v.name)?.location, varyings.get(v.name)?.quals)
          system('gl_FragCoord', 'position', 'vec4f', s => height ? `vec4f(${s}.x, ${uniform(uniforms.size - 1)} - ${s}.y, ${s}.zw)` : s)
          system('gl_FrontFacing', 'front_facing', 'bool', s => s)
          const point = gl('gl_PointCoord'), depth = gl('gl_FragDepth')
          if (point) {
            before.push(`${read(point).s} = vec2f(0.5);`)
            warnings.add('gl_PointCoord is always 0.5: points are one pixel in WebGPU')
          }
          for (const v of io('out')) each(v, targets[v.name], null, (attribute, { base, rows }, from) => {
            // Targets need at least as many components as their format has.
            const vector = 'vec4' + base[0], rest = ['0', '0', '1'].slice(rows - 1)
            after.push(`${field(outputs, attribute, vector)} = ${rest[0] ? `${vector}(${[from, ...rest].join(', ')})` : from};`)
          })
          if (depth) after.push(`${field(outputs, 'builtin(frag_depth)', 'f32')} = ${read(depth).s};`)
        }

        const [In, Out] = [inputs, outputs].map(fields => {
          if (!fields[0]) return
          const name = fresh()
          entry.push(`struct ${name} {`, ...fields, '}', '')
          return name
        })
        entry.push('@' + stage, `fn ${entryPoint}(${In ? `${input}: ${In}` : ''}) ${Out ? `-> ${Out} ` : ''}{`, ...before,
          ...initFunction ? [initFunction + '();'] : [], functionNames.get(main) + '();', ...Out ? [`var ${output}: ${Out};`, ...after, `return ${output};`] : [], '}')
        general.calls.add(main)
      }

      const reached = new Set(stage ? [undefined] : uses.keys()), here = new Set
      for (const fn of reached) {   // grows on the way
        const { calls, resources } = uses.get(fn) || { calls: [], resources: [] }
        for (const called of calls) reached.add(called)
        for (const resource of resources) {
          here.add(resource)
          resource.used = true
        }
      }

      // Gives the code, once the resources have binding numbers.
      return [() => {
        const resources = [], declare = ({ binding }, kind, name, type) => resources.push(`@group(${group}) @binding(${binding}) var${kind} ${name}: ${type};`)
        for (const [key, b] of blocks) if (here.has(b)) declare(b, '<uniform>', bufferNames.get(key), hostText(types.get(key), b.rm))
        for (const [key, t] of textures) if (here.has(t)) {
          const names = textureNames.get(key)
          declare(t, '', names.t, textureType(t.type))
          if (here.has(t.sampler)) declare(t.sampler, '', names.s, samplerType(t.type))
        }
        return (derivatives ? 'diagnostic(off, derivative_uniformity);\n\n' : '') + (prelude && prelude.trim() + '\n\n')
          + print([...declarations, ...section(resources), ...section(globalLines), ...helpers, ...initial,
            ...[...functionLines].flatMap(([fn, lines]) => reached.has(fn) ? lines : []), ...entry]).trimEnd() + '\n'
      }, initFunction, Object.fromEntries([...reachable].filter(fn => fn.body).map(fn => [signature(fn), functionNames.get(fn)]))]
    }
    return { stage, used, io, write }
  }

  const modules = sources.map(load), linked = modules.length > 1
  const variablesOf = (stage, kind) => modules.flatMap(m => m.stage == stage ? m.io(kind) : [])
  const readOf = stage => variablesOf(stage, 'in').filter(v => modules.at(stage == 'vertex' ? 0 : -1).used.has(v))
  if (height) uniforms.set(height.name, height)
  defaults.type.fields = [...uniforms.values()]

  const outs = variablesOf('vertex', 'out'), ins = readOf('fragment')
  attributes = assignLocations(variablesOf('vertex', 'in'))
  targets = assignLocations(variablesOf('fragment', 'out'))
  if (STRICT && linked) for (const v of ins) {
    const from = outs.find(o => o.name == v.name)
    if (!from) throw Error(`The vertex shader does not declare '${v.name}'`)
    if (from.type.name != v.type.name) throw Error(`'${v.name}' has different types in the two stages`)
  }
  // With both stages, only what the fragment shader reads, with its qualifiers, as they have to match.
  const at = linked ? assignLocations(outs.filter(o => ins.some(v => v.name == o.name))) : given || assignLocations([...outs, ...variablesOf('fragment', 'in')])
  for (const { name, quals } of linked ? outs.flatMap(o => ins.filter(v => v.name == o.name)) : outs[0] ? outs : ins) {
    if (at[name] != null) varyings.set(name, { location: at[name], quals })
    else if (STRICT && !outs[0]) throw Error(`No location for '${name}' in options.varyings`)
  }

  const written = modules.map(m => m.write())
  let binding = 0
  const list = (vars, at) => vars.map(({ name, type }) => ({ name, type: type.name, location: at[name] }))
  const info = {
    buffers: [...blocks.values()].filter(b => b.used).map(b => {
      const { align, ...layout } = std140(b.type, b.rm)
      return { name: b.name, type: b.type.name, group, binding: b.binding = binding++, ...layout }
    }),
    textures: [...textures.values()].filter(t => t.used).map(t => ({
      name: t.name, type: t.type.name, group, binding: t.binding = binding++, samplerBinding: t.sampler.used ? t.sampler.binding = binding++ : null,
      sampleType: t.type.shadow ? 'depth' : { float: 'float', int: 'sint', uint: 'uint' }[t.type.base], viewDimension: textureShape(t.type)
    })),
    attributes: list(readOf('vertex'), attributes), targets: list(variablesOf('fragment', 'out'), targets),
    varyings: Object.fromEntries([...varyings].map(([name, v]) => [name, v.location])), warnings: [...warnings]
  }
  return { codes: written.map(([finish]) => finish()), initFunction: written[0][1], names: written[0][2], info }
}

// -> { code, initFunction, names, buffers, textures, attributes, targets, varyings, warnings }
export const toWGSL = (ir, options = {}) => {
  const { stage } = options
  if (STRICT && stage && !/^(vertex|fragment)$/.test(stage)) throw Error(`Unknown stage '${stage}'`)
  const { codes: [code], initFunction, names, info } = compile([[ir, stage]], options)
  return stage ? { code, initFunction: null, ...info } : { code, initFunction, names, ...info }
}

// -> { vertex, fragment, buffers, textures, attributes, targets, varyings, warnings }
export const linkWGSL = (vertexIR, fragmentIR, options = {}) => {
  const { codes: [vertex, fragment], info } = compile([[vertexIR, 'vertex'], [fragmentIR, 'fragment']], options)
  return { vertex, fragment, ...info }
}
