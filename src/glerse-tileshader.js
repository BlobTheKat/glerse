// glerse-tileshader: glerse IR -> WebAssembly module with simd128 that runs four invocations at once.
//
//   import { parse, builtins } from 'glerse'
//   import { compile, instantiate } from 'glerse/tileshader'
//   const shader = await instantiate(compile(parse(source, builtins.es300Fragment), { textures: { uTex: 'rgba8unorm' } }))
//   shader.set('uTime', 1.5)
//   shader.set('gl_FragCoord', [[x, y, z, w], [x, y + 1, z, w], [x + 1, y, z, w], [x + 1, y + 1, z, w]])
//   shader.exports.main()
//   shader.get('color')  // [[r, g, b, a], [r, g, b, a], [r, g, b, a], [r, g, b, a]], one per lane
//
// Lanes: every scalar is a v128 with one 32-bit lane for each of the four invocations. They are a 2x2 quad, lane 2 * dx + dy:
// down first, then right. So dFdy is lane 1 - lane 0 or 3 - 2, and dFdx is lane 2 - lane 0 or 3 - 1.
//
// Values are flattened to scalars in the same order as `value` in the IR, as in glerse-wasm. Each scalar is an f32 or an
// i32 (int, uint, bool as 0 or 1, sampler as the address of a gm_texture).
//
// Memory: globals are at fixed byte offsets in the exported `memory`. Scalars of uniforms (and of built-in constants without
// a value) take 4 bytes and are shared by all lanes. Those of other variables take 16 bytes, one i32 or f32 per lane: scalar
// i of lane k is at offset + 16 * i + 4 * k.
//
// Exports take nothing and return nothing: parameters and results are in memory at `paramsAt` and `resultsAt`, with 16
// bytes per scalar as above. Each call is one invocation of all four lanes: it first resets globals that are neither inputs,
// outputs nor uniforms. Outputs keep their value until written. Bit k of the exported global `discarded` is 1 if lane k of
// the last call of a function that can `discard` did so.
//
// Control flow: lanes that take different paths run under a mask, and a path that no lane takes is skipped. Writes from
// lanes that are not running are blended away.
//
// Imports: `env` has the built-ins that only the host can provide, as in glerse-wasm, with the same signatures: they are called once for each lane that runs the call.
// Derivatives are built in, and so are the texture functions for sampler2D and sampler2DArray (also i and u), which read the
// gm_texture descriptors from the memory.
//
// pipeline() compiles a fragment shader into a gm_pipeline instead, in two steps: see the end of this file.
//
// The gm_* structs are those of gm_raster.h. Their offsets are compiled in, so both must be changed together. The rasteriser
// that calls the pipelines is in Gamma (https://github.com/project-locus/gamma), which includes the header from here.
//
// Build switches, as in glerse.js: plain constants, so that the minifier removes whatever they disable.

// true: type errors that the parser does not check throw a TypeError.
// false: no checks, for a smaller library. Incorrect programs are undefined behaviour, but usually give an invalid module.
const STRICT = true

// true: variables without an initializer start at 0.
// false: they start with leftover values, also from earlier invocations. Nothing traps in either: integer division is
// done in f64, x / 0 is x and x % 0 is 0, and indices into memory are always clamped, as lanes that are not running may
// hold any index.
const SAFE = true

const MAX_SIGNATURE = 1000  // limit of parameters and results in engines
const MAX_LOCALS = 64       // variables with more scalars than this are kept in memory
const MAX_DYNAMIC = 8       // the same for variables indexed by a non-constant
const BULK = 16             // copy more scalars than this with memory.copy

const { floor, ceil, max, min, PI } = Math
const fill = (n, f) => {
  const a = []
  for (let i = 0; i < n; i++) a.push(f(i))
  return a
}
const LANES = [0, 1, 2, 3]
const error = message => { throw TypeError(message) }

// ---- WebAssembly encoding: plain constants, so that the minifier inlines them ----

const I32 = 0x7f, F32 = 0x7d, F64 = 0x7c, V128 = 0x7b
// Types of v128 nodes, by what their lanes hold. Locals of these types are v128.
const FX4 = 1, IX4 = 2
const BLOCK = 0x02, LOOP = 0x03, IF = 0x04, ELSE = 0x05, END = 0x0b, BR = 0x0c, BR_IF = 0x0d, RETURN = 0x0f, CALL = 0x10
const LOCAL_GET = 0x20, LOCAL_SET = 0x21, GLOBAL_GET = 0x23, GLOBAL_SET = 0x24, I32_CONST = 0x41
const I32_EQZ = 0x45, I32_NE = 0x47, I32_LT_U = 0x49, I32_ADD = 0x6a, I32_SUB = 0x6b, I32_MUL = 0x6c, I32_AND = 0x71
const I32_SHL = 0x74, I32_SHR_U = 0x76, F32_DEMOTE = 0xb6, F64_PROMOTE = 0xbb
// Globals: the address of the static memory of the module in the WebAssembly memory, `discarded`, and the mask of lanes that
// discarded.
const SCRATCH = 0, DISCARDED = 1, DISCARDS = 2
// simd128: 0xfd, then the number in the low byte.
const V128_CONST = 0x0c, SHUFFLE = 0x0d, I_EXTRACT = 0x1b, I_REPLACE = 0x1c, F_EXTRACT = 0x1f, F_REPLACE = 0x20
const I_EQ = 0xfd37, I_NE = 0xfd38, I_LT_S = 0xfd39, I_LT_U = 0xfd3a, I_GT_S = 0xfd3b, I_GT_U = 0xfd3c, I_LE_S = 0xfd3d
const I_GE_S = 0xfd3f, I_GE_U = 0xfd40
const F_EQ = 0xfd41, F_NE = 0xfd42, F_LT = 0xfd43, F_GT = 0xfd44, F_LE = 0xfd45, F_GE = 0xfd46
const NOT = 0xfd4d, AND = 0xfd4e, ANDNOT = 0xfd4f, OR = 0xfd50, XOR = 0xfd51, BITSELECT = 0xfd52, ANY_TRUE = 0xfd53
const F_CEIL = 0xfd67, F_FLOOR = 0xfd68, F_TRUNC = 0xfd69, F_NEAREST = 0xfd6a
const I_ABS = 0xfda0, I_NEG = 0xfda1, I_BITMASK = 0xfda4, I_SHL = 0xfdab, I_SHR_S = 0xfdac, I_SHR_U = 0xfdad
const I_ADD = 0xfdae, I_SUB = 0xfdb1, I_MUL = 0xfdb5, I_MIN_S = 0xfdb6, I_MIN_U = 0xfdb7, I_MAX_S = 0xfdb8, I_MAX_U = 0xfdb9
const F_ABS = 0xfde0, F_NEG = 0xfde1, F_SQRT = 0xfde3, F_ADD = 0xfde4, F_SUB = 0xfde5, F_MUL = 0xfde6, F_DIV = 0xfde7
const F_MIN = 0xfde8, F_MAX = 0xfde9
const D_DIV = 0xfdf3, I8_NARROW_U = 0xfd66, I16_NARROW_S = 0xfd85
const TRUNC_S = 0xfdf8, TRUNC_U = 0xfdf9, CONVERT_S = 0xfdfa, CONVERT_U = 0xfdfb
const D_TRUNC_S = 0xfdfc, D_TRUNC_U = 0xfdfd, D_CONVERT_S = 0xfdfe, D_CONVERT_U = 0xfdff

const uleb = n => n > 127 ? [n & 127 | 128, ...uleb(n >>> 7)] : [n]
const sleb = n => n >= -64 && n < 64 ? [n & 127] : [n & 127 | 128, ...sleb(n >> 7)]
const sized = bytes => uleb(bytes.length).concat(bytes)
const list = items => uleb(items.length).concat(...items)
const opcode = op => op > 255 ? [0xfd, ...uleb(op & 255)] : [op]
const FLOAT = new Float32Array(1), INT = new Int32Array(FLOAT.buffer)
const scalarBytes = (type, value) => {
  if (type == F32) FLOAT[0] = value
  else INT[0] = value
  const x = INT[0]
  return [x & 255, x >> 8 & 255, x >> 16 & 255, x >>> 24]
}
const valueType = t => t < 3 ? V128 : t

// ---- Types ----

// Base types of the scalars in a type. Samplers are ints.
const flatCache = new WeakMap
const flat = type => {
  if (!flatCache.has(type)) flatCache.set(type, type.of ? fill(type.size, () => flat(type.of)).flat()
    : type.fields ? type.fields.flatMap(f => flat(f.type))
    : type.cols ? fill(type.cols * type.rows, () => type.base)
    : type.dim ? ['int'] : [])
  return flatCache.get(type)
}
const count = type => flat(type).length
const wasmType = base => base == 'float' ? FX4 : IX4
const same = (a, b, what) => a.name != b.name && error(`Type mismatch in ${what}: ${a.name} and ${b.name}`)

const signature = fn => `${fn.name}(${fn.params.map(p => p.type.name)})`
const isOut = p => p.quals.out || p.quals.inout
const isIn = p => !p.quals.out
// Base types of the parameters and of the results of a function.
const interfaceOf = fn => {
  const bases = vars => vars.flatMap(p => flat(p.type))
  return [bases(fn.params.filter(isIn)), bases([fn, ...fn.params.filter(isOut)])]
}

// ---- Nodes ----
// Expressions are compiled to one tree of these per scalar, as in glerse-wasm: the code of `args`, then `bytes`. Trees are
// pure and never trap; anything with an effect is emitted right away. A tree used twice has to go through share(), and
// one used after a later effect through save(). `fixed` is 1 for variables, and 2 for constants and temporaries, which
// never change. The type of most nodes is FX4 or IX4; addresses and lanes are I32, F32 or F64.
// Bools are 0 or -1 in each lane, so that they are masks. They are 0 or 1 in memory and for the host.

const tree = (type, args, bytes, cost = 1) => ({ type, args, bytes, cost: args.reduce((n, a) => n + a.cost, cost) })
// `value` is the same in every lane.
const constant = (type, value) => {
  const x = scalarBytes(type == FX4 ? F32 : I32, value)
  return {
    ...tree(type, [], type == I32 ? [I32_CONST, ...sleb(value | 0)] : [0xfd, V128_CONST, ...x, ...x, ...x, ...x]),
    value: type == FX4 ? value : value | 0, fixed: 2
  }
}
const int = value => constant(IX4, value)
const float = value => constant(FX4, value)
const address = value => constant(I32, value)
const ofBase = (base, value) => base == 'bool' ? int(value ? -1 : 0) : constant(wasmType(base), value)
const isConst = n => n.value != null

// Only what keeps indices constant and literals short. Engines do the rest.
const FOLD = {
  [I_ADD]: (a, b) => a + b, [I_SUB]: (a, b) => a - b, [I_MUL]: Math.imul, [I_NEG]: a => -a,
  [F_NEG]: a => -a, [CONVERT_S]: a => a, [CONVERT_U]: a => a >>> 0
}
const node = (op, ...args) => {
  const low = op & 255
  const type = op < 256 ? I32 : low >= 0x67 && low <= 0x6a || low >= 0xe0 && low <= 0xe9 || low == 0xfa || low == 0xfb ? FX4
    : low >= 0x4d && low <= 0x52 ? args[0].type : IX4
  return FOLD[op] && args.every(isConst) ? constant(type, FOLD[op](...args.map(a => a.value))) : tree(type, args, opcode(op))
}
const select = (test, a, b) => tree(a.type, [a, b, test], opcode(BITSELECT))
const lane = (n, k) => tree(n.type == FX4 ? F32 : I32, [n], [0xfd, n.type == FX4 ? F_EXTRACT : I_EXTRACT, k])
// Static memory is at offsets from `scratch`, which the host chooses.
const scratch = () => ({ ...tree(I32, [], [GLOBAL_GET, SCRATCH]), fixed: 2 })
const inScratch = offset => node(I32_ADD, scratch(), address(offset))
const load = (type, offset) => tree(type, [scratch()], [0xfd, 0, 4, ...uleb(offset)])
// Byte offsets of the lanes in memory.
const laneOffsets = () => ({ ...tree(IX4, [], [0xfd, V128_CONST, ...LANES.flatMap(k => scalarBytes(I32, k * 4))]), fixed: 2 })
// Lanes of the four bytes at each of `lanes`, with the same operand twice.
const shuffle = (n, lanes) => tree(n.type, [n, n], [0xfd, SHUFFLE, ...lanes.flatMap(k => [0, 1, 2, 3].map(b => k * 4 + b))])

const unary = op => x => node(op, x), both = op => (a, b) => node(op, a, b)
const add = both(F_ADD), sub = both(F_SUB), mul = both(F_MUL), div = both(F_DIV)
const least = both(F_MIN), most = both(F_MAX), and = both(AND), or = both(OR), not = unary(NOT)
const clamp = (x, a, b) => least(most(x, a), b)
const sqrt = unary(F_SQRT), neg = unary(F_NEG), abs = unary(F_ABS)
const toBits = x => isConst(x) ? int((FLOAT[0] = x.value, INT[0])) : { ...x, type: IX4 }
const fromBits = x => isConst(x) ? float((INT[0] = x.value, FLOAT[0])) : { ...x, type: FX4 }
const mask = (x, bits) => and(x, int(bits))
// Shifts all lanes by the same constant.
const shift = (op, x, n) => tree(IX4, [x, address(n)], opcode(op))
const shl = (x, n) => shift(I_SHL, x, n), shr = (x, n) => shift(I_SHR_U, x, n)

const fromMemory = (base, n) => base == 'bool' ? node(I_NE, n, int(0)) : n
const toMemory = (base, n) => base == 'bool' ? and(n, int(1)) : n

// ---- Helpers: functions of the module that do what simd128 cannot do for all lanes at once ----

let helpers   // Map from names to { wasmParams, wasmResults, locals, code }

const parameter = (type, i) => ({ ...tree(type, [], [LOCAL_GET, ...uleb(i)]), fixed: 2 })
const helper = (key, params, results, body) => {
  if (!helpers.has(key)) {
    // It's generated in the middle of another function, but has its own locals.
    const saved = [locals, live, free]
    locals = [...params]
    live = []
    free = {}
    const code = [...capture(() => emit(body())), END]
    helpers.set(key, { wasmParams: params, wasmResults: results, locals: locals.slice(params.length), code })
    ;[locals, live, free] = saved
  }
  return helpers.get(key)
}
// Applies `f` to the lanes of each parameter, one lane at a time.
const perLane = (type, n, f) => LANES.reduce((v, k) =>
  tree(type, [v, f(fill(n, i => lane(parameter(type, i), k)))], [0xfd, type == FX4 ? F_REPLACE : I_REPLACE, k]), parameter(type, 0))

// Exponentials, trigonometry and the like, in f32x4. GLSL ES 3.00 (4.5.1) allows errors of 3 + 2 * |x| ULP for exp and exp2, and of
// 3 ULP for log and log2, or 2 ** -21 from .5 to 2. pow is as exact as exp2(y * log2(x)), and trigonometry has no limits.
// Denormal numbers count as 0.
const polynomial = (x, coefficients) => coefficients.map(float).reduce((p, c) => add(mul(p, x), c))
const signOf = x => and(x, float(-0))

// The sine and cosine of x - n * PI / 2, which is about PI / 4 at most, and n as integers.
const quadrant = x => {
  const n = toTemp(node(F_NEAREST, mul(x, float(2 / PI))))
  // PI / 2 in parts with few bits, so that products with n are exact. n can be off by one if |x| is large. The limits only matter
  // if it's so large that nothing is left.
  const r = toTemp(clamp([1.5, .0703125, 4.8351287841796875e-4, 3.1385570764541626e-7, 6.07710062827671e-11].reduce((r, part) =>
    sub(r, mul(n, float(part))), x), float(-1), float(1))), u = toTemp(mul(r, r))
  return [
    toTemp(add(r, mul(mul(r, u), polynomial(u, [-1.9515295891e-4, 8.3321608736e-3, -.16666654611])))),
    toTemp(add(sub(float(1), mul(u, float(.5))), mul(mul(u, u), polynomial(u, [2.443315711809948e-5, -1.388731625493765e-3, .04166664568298827])))),
    node(TRUNC_S, n)
  ]
}
const isOdd = n => node(I_NE, mask(n, 1), int(0))
const sine = (x, quarters) => {
  let [s, c, n] = quadrant(x)
  n = toTemp(node(I_ADD, n, int(quarters)))
  return node(XOR, select(isOdd(n), c, s), shl(mask(n, 2), 30))
}
// 2 ** (n + f), or infinity if x > high, or 0 if x < low. f is at most .5.
const scaled = (x, n, f, low, high) => {
  f = share(f)
  const p = add(float(1), mul(f, polynomial(f, [1.5403495e-4, 1.33907354e-3, 9.61823755e-3, .0555035743, .240226498, .693147188])))
  const bits = node(I_ADD, toBits(p), shl(node(TRUNC_S, n), 23))
  return select(node(F_GT, x, float(high)), float(Infinity), fromBits(node(ANDNOT, bits, node(F_LT, x, float(low)))))
}
const exp2 = x => {
  const n = toTemp(node(F_NEAREST, x = share(x)))
  return scaled(x, n, sub(x, n), -126, 127.99999)
}
const exp = x => {
  const n = toTemp(node(F_NEAREST, mul(x = share(x), float(Math.LOG2E))))
  // LN2 in two parts, the first with few bits
  return scaled(x, n, mul(sub(sub(x, mul(n, float(.693359375))), mul(n, float(-2.12194440e-4))), float(Math.LOG2E)), -87.33654, 88.72283)
}
// log(x), or log2(x). Exact for powers of 2 with log2.
const logarithm = (x, binary) => {
  x = share(x)
  // x = 2 ** e * m, with m from sqrt(.5) to sqrt(2).
  const bits = toBits(x), e = toTemp(shift(I_SHR_S, node(I_SUB, bits, toBits(float(Math.SQRT1_2))), 23))
  const m = toTemp(fromBits(node(I_SUB, bits, shl(e, 23)))), n = toTemp(node(CONVERT_S, e))
  const t = toTemp(div(sub(m, float(1)), add(m, float(1)))), u = toTemp(mul(t, t))
  const log = mul(t, polynomial(u, [.29926254153, .39974772736, .66666816147, 1.9999999986].map(c => binary ? c * Math.LOG2E : c)))
  const sum = binary ? add(n, log) : add(mul(n, float(.693359375)), add(log, mul(n, float(-2.12194440e-4))))
  const result = select(node(F_LT, x, float(2 ** -126)), float(-Infinity), select(node(F_LT, x, float(Infinity)), sum, x))
  // All bits are set for negative numbers and NaN, which is a NaN.
  return or(result, not(node(F_GE, x, float(0))))
}
const log = x => logarithm(x)
const arctangent = (y, x) => {
  const LARGE = float(3.4e38), a = toTemp(least(abs(y = share(y)), LARGE)), b = toTemp(least(abs(x = share(x)), LARGE))
  const t = toTemp(div(least(a, b), most(most(a, b), float(2 ** -126))))
  const r = toTemp(mul(t, polynomial(toTemp(mul(t, t)),
    [-.00469321545, .0242521916, -.0594861031, .0991427312, -.14019474, .199697228, -.333319907, .999999901])))
  const q = toTemp(select(node(F_GT, a, b), sub(float(PI / 2), r), r))
  return or(select(shift(I_SHR_S, toBits(x), 31), sub(float(PI), q), q), signOf(y))
}
// sqrt(1 - x * x)
const cathetus = x => sqrt(mul(sub(float(1), x), add(float(1), x)))
const reciprocal = x => div(float(1), x)
const MATH = {
  sin: x => sine(x, 0), cos: x => sine(x, 1),
  tan: x => {
    const [s, c, n] = quadrant(x), odd = toTemp(isOdd(n))
    return div(select(odd, neg(c), s), select(odd, s, c))
  },
  asin: x => arctangent(x, cathetus(x)), acos: x => arctangent(cathetus(x), x), atan: x => arctangent(x, float(1)), atan2: arctangent,
  // Near 0, the error of these is relative to 1.
  sinh: x => {
    const e = toTemp(exp(abs(x)))
    return node(XOR, mul(sub(e, reciprocal(e)), float(.5)), signOf(x))
  },
  cosh: x => {
    const e = toTemp(exp(abs(x)))
    return mul(add(e, reciprocal(e)), float(.5))
  },
  // Not infinity / infinity
  tanh: x => {
    const e = toTemp(exp(clamp(mul(x, float(2)), float(-40), float(40))))
    return div(sub(e, float(1)), add(e, float(1)))
  },
  asinh: x => {
    const a = toTemp(abs(x))
    return or(log(add(a, sqrt(add(mul(a, a), float(1))))), signOf(x))
  },
  acosh: x => log(add(x, mul(sqrt(sub(x, float(1))), sqrt(add(x, float(1)))))),
  atanh: x => mul(log(div(add(float(1), x), sub(float(1), x))), float(.5)),
  exp, exp2, log, log2: x => logarithm(x, true),
  // 0 ** 0 is 1, as it's not 0 * infinity.
  pow: (x, y) => exp2(mul(most(logarithm(x, true), float(-1e30)), y))
}
const math = (name, ...args) => tree(FX4, args, [CALL, helper(name, args.map(() => FX4), [FX4], () => MATH[name](...args.map((_, i) => parameter(FX4, i))))], 20)
// x ** n for a small integer, also if x is negative.
const power = (x, n) => n < 2 ? x : n % 2 ? mul(x = share(x), power(x, n - 1)) : mul(x = share(power(x, n / 2)), x)

// Shifts each lane by its own amount.
const shifter = op => helper('shift' + op, [IX4, IX4], [IX4], () => perLane(IX4, 2, ([a, b]) => tree(I32, [a, b], [op])))

// Integer division in f64, which is exact for 32-bit integers and never traps.
const divider = unsigned => helper('div' + unsigned, [IX4, IX4], [IX4], () => {
  const a = parameter(IX4, 0), b = parameter(IX4, 1)
  const high = x => tree(IX4, [x, x], [0xfd, SHUFFLE, ...fill(16, i => 8 + i % 8)])
  const convert = x => node(unsigned ? D_CONVERT_U : D_CONVERT_S, x)
  const half = (x, y) => node(unsigned ? D_TRUNC_U : D_TRUNC_S, node(D_DIV, convert(x), convert(y)))
  const q = tree(IX4, [half(a, b), half(high(a), high(b))], [0xfd, SHUFFLE, ...fill(16, i => i < 8 ? i : i + 8)])
  // The smallest int / -1 saturates to the largest, which becomes the smallest again, as in two's complement.
  return unsigned ? q : node(XOR, q, and(node(I_EQ, a, int(1 << 31)), node(I_EQ, b, int(-1))))
})

// Calls an import of `env` with the lanes in the mask, its first parameter.
const host = fn => {
  const name = signature(fn), key = 'env ' + name
  if (!helpers.has(key)) {
    const [params, results] = interfaceOf(fn), scalar = b => b == 'float' ? F32 : I32
    if (STRICT && max(params.length + 1, results.length) > MAX_SIGNATURE) error(`Parameters of '${fn.name}' are too large for an import`)
    const imported = importFunction('env', name, params.map(scalar), results.map(scalar), fn)
    // Locals: the mask, the parameters, then results as v128, then the results of one lane.
    const n = params.length + 1, r = results.length, code = []
    for (const k of LANES) {
      code.push(LOCAL_GET, 0, 0xfd, I_EXTRACT, k, IF, 0x40)
      params.map((b, i) => code.push(LOCAL_GET, ...uleb(i + 1), 0xfd, b == 'float' ? F_EXTRACT : I_EXTRACT, k, ...b == 'bool' ? [I32_CONST, 0, I32_NE] : []))
      code.push(CALL, imported)
      results.map((_, j) => code.push(LOCAL_SET, ...uleb(n + 2 * r - 1 - j)))
      results.map((b, j) => code.push(LOCAL_GET, ...uleb(n + j),
        ...b == 'bool' ? [I32_CONST, 0, LOCAL_GET, ...uleb(n + r + j), I32_CONST, 0, I32_NE, I32_SUB] : [LOCAL_GET, ...uleb(n + r + j)],
        0xfd, b == 'float' ? F_REPLACE : I_REPLACE, k, LOCAL_SET, ...uleb(n + j)))
      code.push(END)
    }
    results.map((_, j) => code.push(LOCAL_GET, ...uleb(n + j)))
    code.push(END)
    const types = results.map(wasmType)
    helpers.set(key, { wasmParams: [IX4, ...params.map(wasmType)], wasmResults: types, locals: [...types, ...results.map(scalar)], code })
  }
  return helpers.get(key)
}

// ---- Function being compiled ----

// An entry of `code` is a byte, or an object with the `index` of a function, which is known only at the end.
let code, depth
let locals, live, free    // types of all locals; indices of those in use, and by type of those that can be reused
let current               // see describe()
let breaks, continues     // locals with the lanes that left the loop or switch, or wait for the next iteration
let regions               // label depths of the code that lanes run under a mask
// Whether the mask holds every lane that entered the function, and how many statements could remove lanes from it:
// all of them, and those that leave the function.
let entire, kills, exits

// The local with the mask: the lanes that run, -1 in each. It's the first parameter of a function, or a local of a pipeline.
let MASK
// Label of the block that `return` leaves in the entry of a pipeline, which is generated inline, or null.
let inlineExit

const emit = n => {
  n.args.map(emit)
  code.push(...n.bytes)
}
// Returns the code emitted by `f`, without adding it to the function.
const capture = f => {
  const saved = code
  code = []
  f()
  const captured = code
  code = saved
  return captured
}

const open = op => (code.push(op, 0x40), ++depth)
const close = () => (code.push(END), depth--)
const branch = (op, label) => code.push(op, ...uleb(depth - label))

const allocate = type => {
  const index = (free[type] ||= []).pop() ?? locals.push(type) - 1
  live.push(index)
  return index
}
// Runs `f`, then makes the locals that it allocated available again.
const releasing = f => {
  const mark = live.length
  f()
  for (const index of live.splice(mark)) free[locals[index]].push(index)
}
const local = (index, fixed = 2) => ({ ...tree(locals[index], [], [LOCAL_GET, ...uleb(index)]), fixed, index })
const setLocal = (index, n) => { emit(n); code.push(LOCAL_SET, ...uleb(index)) }
const store = (n, offset) => {
  emit(scratch())
  emit(n)
  code.push(0xfd, 11, 4, ...uleb(offset))
}
const lanes = () => local(MASK, 1)
const anyTrue = () => tree(I32, [lanes()], opcode(ANY_TRUE))

// Temporaries are set once, and live until the end of the statement.
const toTemp = n => {
  const index = allocate(n.type)
  setLocal(index, n)
  return local(index)
}
// The same for one that changes.
const variable = n => local(toTemp(n).index, 1)
const share = n => n.fixed ? n : toTemp(n)
const save = n => n.fixed > 1 ? n : toTemp(n)

// ---- Masks ----

// Runs `f` if any lane is in the mask, as a region that stop() can leave. Returns what `f` does.
const region = f => {
  emit(anyTrue())
  open(IF)
  regions.push(depth)
  const result = f()
  regions.pop()
  close()
  return result
}
// Runs `f` and returns whether it may have removed lanes from the mask.
const killing = f => {
  const before = kills
  f()
  return kills != before
}
// Removes the lanes that run from the mask, and skips to the end of the region.
const stop = () => {
  setLocal(MASK, int(0))
  branch(BR, regions.at(-1))
  kills++
}
// Runs `a` with the lanes for which `test` is set, then `b` with the others. Both return whether they removed lanes.
// If they did and `skip`, the rest of the region is skipped when no lane is left. Only statements can do that: the code
// of an expression may have to run after it, as for loop tests.
const branches = (test, a, b, skip) => {
  const saved = entire
  entire = false
  test = save(test)
  const before = toTemp(lanes())
  setLocal(MASK, and(before, test))
  const thenKilled = region(a), after = thenKilled && toTemp(lanes())
  if (b || thenKilled) setLocal(MASK, node(ANDNOT, before, test))
  const killed = (b && region(b)) || thenKilled
  setLocal(MASK, killed ? or(lanes(), after || and(before, test)) : before)
  entire = saved && !killed
  if (killed && skip) {
    emit(node(I32_EQZ, anyTrue()))
    branch(BR_IF, regions.at(-1))
  }
}

// ---- Places ----
// Where a value is: { type, owned, cell }. cell(i) is the i-th scalar: { get() }, or { get(), set(node) } if it can be
// written. `owned` is true for parameters and local variables. If the scalars are in memory, they are at `offset`, plus
// the lanes of `base` if not null, 4 bytes apart if `uniform` and 16 otherwise.

const inMemory = (type, offset, uniform, owned, base) => ({
  type, offset, uniform, owned, base, memory: true,
  cell: i => {
    const b = flat(type)[i], t = wasmType(b), at = offset + i * (uniform ? 4 : 16)
    return {
      get: () => fromMemory(b, base ? LANES.reduce((v, k) => tree(t, [node(I32_ADD, scratch(), lane(base, k)), v], [0xfd, 0x56, 2, ...uleb(at), k]), constant(t, 0))
        : uniform ? tree(t, [scratch()], [0xfd, 9, 2, ...uleb(at)]) : load(t, at)),
      set: !uniform && (n => {
        n = toMemory(b, n)
        if (!base) return store(n, at)
        n = share(n)
        for (const k of LANES) {
          emit(node(I32_ADD, scratch(), lane(base, k)))
          emit(n)
          code.push(0xfd, 0x5a, 2, ...uleb(at), k)
        }
      })
    }
  }
})
const inLocals = (type, indices) => ({ type, owned: true, cell: i => ({ get: () => local(indices[i], 1), set: n => setLocal(indices[i], n) }) })
const inNodes = (type, nodes) => ({ type, cell: i => ({ get: () => nodes[i] }) })

// Part of a place, starting at a scalar.
const part = (p, type, from) => p.memory ? inMemory(type, p.offset + from * (p.uniform ? 4 : 16), p.uniform, p.owned, p.base)
  : { type, owned: p.owned, cell: i => p.cell(from + i) }

// Whether writing to a place has to keep the lanes that are not running. Those of a local variable do not matter
// while the mask holds every lane that entered the function.
const masked = p => p.owned ? !entire : !(entire && current.full)

const read = p => fill(count(p.type), i => p.cell(i).get())
// Writes all lanes if `fresh`, i.e. to a variable that was just declared.
const write = (p, nodes, fresh) => {
  const blend = !fresh && masked(p)
  nodes.map((n, i) => {
    const cell = p.cell(i)
    STRICT && !cell.set ? error('Assignment to a constant or temporary value') : cell.set(blend ? select(lanes(), n, cell.get()) : n)
  })
}

// memory.copy if `from` is a place, otherwise memory.fill with 0.
const bulk = (to, from) => {
  ;[inScratch(to.offset), from ? inScratch(from.offset) : address(0), address(count(to.type) * (to.uniform ? 4 : 16))].map(emit)
  code.push(0xfc, ...from ? [10, 0, 0] : [11, 0])
}
// Gives a variable without an initializer its value.
const clear = p => !SAFE || (p.memory ? bulk(p) : write(p, flat(p.type).map(base => ofBase(base, 0)), true))

const indexed = e => {
  const object = place(e.object), t = object.type, stride = count(e.type)
  const last = (t.size || (t.cols > 1 ? t.cols : t.rows)) - 1
  let i = value(e.index)[0]
  if (STRICT && i.type != IX4) error('Index is not an integer')
  if (isConst(i)) return part(object, e.type, min(i.value >>> 0, last) * stride)
  i = save(i)
  if (object.memory) {
    // Each lane has its own address. Lanes that are not running may hold any index, so it is always clamped.
    let offsets = node(I_MUL, node(I_MIN_U, i, int(last)), int(stride * (object.uniform ? 4 : 16)))
    if (object.base) offsets = node(I_ADD, object.base, offsets)
    else if (!object.uniform) offsets = node(I_ADD, offsets, laneOffsets())
    return inMemory(e.type, object.offset, object.uniform, object.owned, save(offsets))
  }
  // Not in memory: choose among all elements. The last one is used if the index is out of range.
  const is = k => node(SAFE && k == last ? I_GE_U : I_EQ, i, int(k))
  return {
    type: e.type, owned: object.owned,
    cell: c => {
      const cells = fill(last + 1, k => object.cell(k * stride + c))
      return {
        get: () => cells.map(x => x.get()).reduceRight((rest, x, k) => select(is(k), x, rest)),
        set: cells[0].set && (n => {
          n = share(n)
          cells.map((x, k) => x.set(select(is(k), n, x.get())))
        })
      }
    }
  }
}

const place = e => {
  const { kind, type, object, index } = e
  // Read-only: hoisted expressions are never assigned to.
  if (hoisted?.has(e)) {
    const p = hoisted.get(e)
    return { ...p, cell: i => ({ get: p.cell(i).get }) }
  }
  if (kind == 'ref') return storage(e.ref)
  if (kind == 'field') return part(place(object), type, object.type.fields.slice(0, index).flatMap(f => flat(f.type)).length)
  if (kind == 'index') return indexed(e)
  if (kind == 'swizzle') {
    const p = place(object)
    return { type, owned: p.owned, cell: i => p.cell(e.indices[i]) }
  }
  return inNodes(type, value(e).map(save))
}

// ---- Module being compiled ----

let memoryEnd, segments   // end of the static memory, and the initial data in it: [{ offset, bytes }]
let functions, imports    // Maps from functions and import names to { index, params, results, ... }
let globals               // Map from globalKey() to the variable
let written, dynamic      // variables that are assigned to, and that are indexed by a non-constant
let owned                 // parameters and local variables
let effects               // expressions that can change a variable
let called                // functions that are called by others
let used                  // globals that functions refer to
let samplings             // Map from keys to calls of texture functions, see sampling()
let places                // Map from variables to places. Those of local variables are only valid in their function
let invariants            // Map from IR expressions to whether they are invariant, see hoist()
let hoisted               // Map from hoisted IR expressions to their places, or null while they are computed

// Space for n scalars. Those that are not uniform are aligned to 16 bytes.
const reserve = (n, uniform) => {
  if (!uniform) memoryEnd = ceil(memoryEnd / 16) * 16
  return (memoryEnd += n * (uniform ? 4 : 16)) - n * (uniform ? 4 : 16)
}
const data = (type, values, uniform, offset = reserve(values.length, uniform)) => {
  segments.push({ offset, bytes: values.flatMap((v, i) => {
    const bytes = scalarBytes(flat(type)[i] == 'float' ? F32 : I32, v)
    return uniform ? bytes : [...bytes, ...bytes, ...bytes, ...bytes]
  }) })
  return inMemory(type, offset, uniform)
}

// Built-in variables are identified by name, as `invariant` replaces them by a copy.
const globalKey = v => owned.has(v) || !v.builtin ? v : v.name || `block ${v.type.name}`
// Set or read by the host.
const isInterface = ({ quals, builtin, init }) => quals.in || quals.out || quals.inout || quals.uniform || builtin && !init
// The same in all lanes.
const isUniform = ({ quals, init }) => quals.uniform || quals.const && !init
const isConstant = v => v.value && (v.quals.const || !owned.has(v) && !isInterface(v) && !written.has(globalKey(v)))
const constants = v => v.value.map((x, i) => ofBase(flat(v.type)[i], x))

const storage = v => {
  const key = globalKey(v)
  // Everything else has a place already.
  if (!places.has(key)) places.set(key, v.value.length > MAX_DYNAMIC && dynamic.has(key) ? data(v.type, v.value, true) : inNodes(v.type, constants(v)))
  return places.get(key)
}
const needsMemory = v => count(v.type) > (dynamic.has(v) ? MAX_DYNAMIC : MAX_LOCALS)
const newVariable = v => {
  const { type } = v
  const p = needsMemory(v) ? inMemory(type, reserve(count(type)), false, true) : inLocals(type, flat(type).map(base => allocate(wasmType(base))))
  places.set(v, p)
  return p
}

const importFunction = (module, name, params, results, fn) => {
  const key = module + name
  if (!imports.has(key)) imports.set(key, { module, name, params, results, fn })
  return imports.get(key)
}

// ---- Operators ----

const cast = (n, from, to) => from == to ? n
  : to == 'bool' ? node(from == 'float' ? F_NE : I_NE, n, ofBase(from, 0))
  : from == 'bool' ? to == 'float' ? and(float(1), n) : node(I_NEG, n)
  : to == 'float' ? node(from == 'uint' ? CONVERT_U : CONVERT_S, n)
  : from == 'float' ? node(to == 'uint' ? TRUNC_U : TRUNC_S, n)
  : n

const OPERATORS = '== != < > <= >= + - * / % & | ^ << >> ^^'.split` `
const FLOATS = [F_EQ, F_NE, F_LT, F_GT, F_LE, F_GE, F_ADD, F_SUB, F_MUL, F_DIV]
// Opcodes of the same operators for int. Those for uint follow directly if they differ, which UNSIGNED has a bit for.
const INTEGERS = [I_EQ, I_NE, I_LT_S, I_GT_S, I_LE_S, I_GE_S, I_ADD, I_SUB, I_MUL, 0, 0, AND, OR, XOR, I_SHL, I_SHR_S, I_NE]
const UNSIGNED = 0b1000000000111100

const operate = (op, base, a, b) => {
  const i = OPERATORS.indexOf(op)
  if (base == 'float') return node(FLOATS[i], a, b)
  const unsigned = base == 'uint'
  if (i == 9 || i == 10) {
    // x / 0 is x, and x % 0 is 0.
    if (!b.value) b = select(node(I_EQ, b = share(b), int(0)), int(1), b)
    if (i == 10) {
      a = share(a)
      b = share(b)
    }
    const quotient = tree(IX4, [a, b], [CALL, divider(unsigned)], 20)
    return i == 9 ? quotient : node(I_SUB, a, node(I_MUL, quotient, b))
  }
  const op4 = INTEGERS[i] + (unsigned && UNSIGNED >> i & 1)
  if (i == 14 || i == 15) return isConst(b) ? shift(op4, a, b.value) : tree(IX4, [a, b], [CALL, shifter(op4 - I_SHL + I32_SHL)], 20)
  return node(op4, a, b)
}

// Applies `f` to each component, repeating scalars.
const each = (f, ...args) => {
  const n = max(...args.map(a => a.length))
  if (n > 1) args = args.map(a => a.length > 1 ? a : a.map(share))
  return fill(n, i => f(...args.map(a => a[a.length > 1 ? i : 0])))
}
const dot = (a, b) => a.map((x, i) => mul(x, b[i])).reduce(add)

const binary = (op, lt, rt, l, r) => {
  if (op == '==' || op == '!=') {
    STRICT && same(lt, rt, `'${op}'`)
    const equal = l.map((x, i) => operate('==', flat(lt)[i], x, r[i])).reduce(and)
    return [op == '==' ? equal : not(equal)]
  }
  const { base } = lt
  if (STRICT) {
    const i = OPERATORS.indexOf(op), isShift = i == 14 || i == 15
    const isLinear = op == '*' && lt.cols * rt.cols > 1 && lt.rows > 1 && rt.rows > 1
    if (!base || (isShift ? !/int/.test(rt.base) : base != rt.base) || (base == 'float' ? i > 9 : (i > 15) != (base == 'bool'))
      || l.length > 1 && r.length > 1 && (isLinear ? (lt.cols > 1 ? lt.cols : lt.rows) != rt.rows : l.length != r.length))
      error(`Invalid operands of '${op}': ${lt.name} and ${rt.name}`)
  }
  if (op == '*' && lt.cols * rt.cols > 1 && lt.rows > 1 && rt.rows > 1) {
    l = l.map(share)
    r = r.map(share)
    const inner = rt.rows, rows = l.length / inner
    return fill(rows * rt.cols, i => dot(fill(inner, k => l[k * rows + i % rows]), r.slice(floor(i / rows) * inner)))
  }
  return each((a, b) => operate(op, base, a, b), l, r)
}

// ---- Language built-ins ----

// Map from signatures to functions that take the nodes of each argument, the result type and the argument types.
const INTRINSICS = new Map
const SIZES = [2, 3, 4]
// Letters for types in signatures. Members at the same position go together, as in glerse's type groups.
const TYPES = {
  f: ['float'], i: ['int'], u: ['uint'], 2: ['vec2'], 3: ['vec3'], 4: ['vec4'], Q: SIZES.map(n => 'mat' + n),
  M: SIZES.flatMap(c => SIZES.map(r => 'mat' + (c == r ? c : c + 'x' + r)))
}
for (const [all, vectors, scalar, prefix] of [['G', 'V', 'float', ''], ['I', 'J', 'int', 'i'], ['U', 'W', 'uint', 'u'], ['B', 'C', 'bool', 'b']])
  TYPES[all] = [scalar, ...TYPES[vectors] = SIZES.map(n => prefix + 'vec' + n)]
// whole('min max', 'GG Gf', f) defines min(vec2,vec2), min(vec2,float) and so on.
const whole = (names, signatures, f) => names.split` `.map(name => signatures.split` `.map(s =>
  TYPES.M.map((_, i) => INTRINSICS.set(`${name}(${[...s].map(c => TYPES[c][i] || TYPES[c][0])})`, f))))
const componentwise = (names, signatures, f) => whole(names, signatures, args => each(f, ...args))

'sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh exp exp2 log log2'.split` `.map(name => componentwise(name, 'G', x => math(name, x)))
componentwise('atan', 'GG', (y, x) => math('atan2', y, x))
// x ** y is undefined for x < 0, but constants such as 2 are common and work everywhere.
componentwise('pow', 'GG', (x, y) => [1, 2, 3, 4, 5, 6, 7, 8].includes(y.value) ? power(x, y.value) : math('pow', x, y))
componentwise('radians', 'G', x => mul(x, float(PI / 180)))
componentwise('degrees', 'G', x => mul(x, float(180 / PI)))
componentwise('sqrt', 'G', sqrt)
componentwise('abs', 'G', abs)
componentwise('ceil', 'G', unary(F_CEIL))
componentwise('floor', 'G', unary(F_FLOOR))
componentwise('trunc', 'G', unary(F_TRUNC))
// GLSL lets round() choose the direction of halves.
componentwise('round roundEven', 'G', unary(F_NEAREST))
componentwise('inversesqrt', 'G', x => div(float(1), sqrt(x)))
componentwise('fract', 'G', x => sub(x = share(x), node(F_FLOOR, x)))
// -1 - 0 if x < 0, 0 - -1 if x > 0.
const sign = base => x => node(I_SUB, operate('<', base, x = share(x), ofBase(base, 0)), operate('>', base, x, ofBase(base, 0)))
componentwise('sign', 'G', x => node(CONVERT_S, sign('float')(x)))
componentwise('sign', 'I', sign('int'))
componentwise('abs', 'I', unary(I_ABS))
componentwise('mod', 'GG Gf', (x, y) => sub(x = share(x), mul(y = share(y), node(F_FLOOR, div(x, y)))))

const bounds = (group, scalar, low, high) => {
  componentwise('min', group + group + ' ' + group + scalar, low)
  componentwise('max', group + group + ' ' + group + scalar, high)
  componentwise('clamp', group + group + group + ' ' + group + scalar + scalar, (x, a, b) => low(high(x, a), b))
}
bounds('G', 'f', least, most)
bounds('I', 'i', both(I_MIN_S), both(I_MAX_S))
bounds('U', 'u', both(I_MIN_U), both(I_MAX_U))

componentwise('mix', 'GGG GGf', (x, y, a) => add(mul(x, sub(float(1), a = share(a))), mul(y, a)))
componentwise('mix', 'GGB', (x, y, a) => select(a, y, x))
componentwise('step', 'GG fG', (edge, x) => and(float(1), node(F_GE, x, edge)))
componentwise('smoothstep', 'GGG ffG', (a, b, x) => {
  a = share(a)
  const t = share(clamp(div(sub(x, a), sub(b, a)), float(0), float(1)))
  return mul(mul(t, t), sub(float(3), mul(float(2), t)))
})
componentwise('isnan', 'G', x => node(F_NE, x = share(x), x))
componentwise('isinf', 'G', x => node(F_EQ, abs(x), float(Infinity)))
componentwise('floatBitsToInt floatBitsToUint', 'G', toBits)
componentwise('intBitsToFloat', 'I', fromBits)
componentwise('uintBitsToFloat', 'U', fromBits)
componentwise('matrixCompMult', 'MM', mul)

'equal notEqual lessThan greaterThan lessThanEqual greaterThanEqual'.split` `.map((name, i) => {
  const compare = base => (a, b) => operate(OPERATORS[i], base, a, b)
  componentwise(name, 'VV', compare('float'))
  componentwise(name, 'JJ', compare('int'))
  componentwise(name, 'WW', compare('uint'))
  if (i < 2) componentwise(name, 'CC', compare('bool'))
})
whole('any', 'C', ([a]) => [a.reduce(or)])
whole('all', 'C', ([a]) => [a.reduce(and)])
componentwise('not', 'C', not)

// Derivatives: the difference between the lanes `high` and `low` of the quad.
const derivative = (high, low) => x => sub(shuffle(x = share(x), high), shuffle(x, low))
const dFdx = derivative([2, 3, 2, 3], [0, 1, 0, 1]), dFdy = derivative([1, 1, 3, 3], [0, 0, 2, 2])
componentwise('dFdx', 'G', dFdx)
componentwise('dFdy', 'G', dFdy)
componentwise('fwidth', 'G', x => add(abs(dFdx(x = share(x))), abs(dFdy(x))))

const length = a => a.length > 1 ? sqrt(dot(a = a.map(share), a)) : abs(a[0])
const subtract = (a, b) => a.map((x, i) => sub(x, b[i]))
whole('length', 'G', ([a]) => [length(a)])
whole('distance', 'GG', ([a, b]) => [length(subtract(a, b))])
whole('dot', 'GG', ([a, b]) => [dot(a, b)])
whole('normalize', 'G', ([a]) => {
  a = a.map(share)
  const l = share(length(a))
  return a.map(x => div(x, l))
})
whole('cross', '33', ([a, b]) => {
  a = a.map(share)
  b = b.map(share)
  return [1, 2, 0].map((j, i) => sub(mul(a[j], b[3 - i - j]), mul(b[j], a[3 - i - j])))
})
whole('faceforward', 'GGG', ([n, i, reference]) => {
  const front = share(node(F_LT, dot(reference, i), float(0)))
  return n.map(x => select(front, x = share(x), neg(x)))
})
whole('reflect', 'GG', ([i, n]) => {
  i = i.map(share)
  n = n.map(share)
  const d = share(mul(float(2), dot(n, i)))
  return i.map((x, k) => sub(x, mul(d, n[k])))
})
whole('refract', 'GGf', ([i, n, [eta]]) => {
  i = i.map(share)
  n = n.map(share)
  eta = share(eta)
  const d = share(dot(n, i)), k = share(sub(float(1), mul(mul(eta, eta), sub(float(1), mul(d, d)))))
  const total = share(node(F_LT, k, float(0))), s = share(add(mul(eta, d), sqrt(k)))
  return i.map((x, j) => select(total, float(0), sub(mul(eta, x), mul(s, n[j]))))
})

// The cofactor of one entry of a square matrix of size n.
const cofactor = (m, n, column, row) => {
  const d = determinant(m.filter((_, i) => floor(i / n) != column && i % n != row), n - 1)
  return (column + row) % 2 ? neg(d) : d
}
const determinant = (m, n) => n > 1 ? dot(m.slice(0, n), fill(n, row => cofactor(m, n, 0, row))) : m[0]
SIZES.map(c => SIZES.map(r => whole('outerProduct', `${r}${c}`, ([a, b]) => {
  a = a.map(share)
  return b.map(share).flatMap(y => a.map(x => mul(x, y)))
})))
whole('transpose', 'M', ([m], { cols, rows }) => fill(cols * rows, i => m[i % rows * cols + floor(i / rows)]))
whole('determinant', 'Q', ([m], _, [{ cols }]) => [determinant(m.map(share), cols)])
whole('inverse', 'Q', ([m], { cols: n }) => {
  m = m.map(share)
  const adjugate = fill(n * n, i => share(cofactor(m, n, i % n, floor(i / n))))
  const d = share(dot(m.slice(0, n), fill(n, row => adjugate[row * n])))
  return adjugate.map(x => div(x, d))
})

const pack = f => ([[x, y]]) => [or(mask(f(x), 0xffff), shl(f(y), 16))]
const unpack = f => ([[u]]) => [f(mask(u = share(u), 0xffff)), f(shr(u, 16))]
const fixed = (low, size) => x => node(TRUNC_S, node(F_NEAREST, mul(clamp(x, float(low), float(1)), float(size))))
whole('packSnorm2x16', '2', pack(fixed(-1, 32767)))
whole('packUnorm2x16', '2', pack(fixed(0, 65535)))
whole('unpackUnorm2x16', 'u', unpack(x => div(node(CONVERT_S, x), float(65535))))
whole('unpackSnorm2x16', 'u', unpack(x => most(div(node(CONVERT_S, shift(I_SHR_S, shl(x, 16), 16)), float(32767)), float(-1))))
// Half floats: adding a float of the right magnitude makes the hardware round the mantissa to 10 bits.
const toHalf = x => {
  x = share(x)
  const bits = share(toBits(x)), doubled = share(shl(bits, 1)), exponent = share(mask(doubled, 0xff000000))
  const bias = select(node(I_LT_U, exponent, int(0x71000000)), int(0x71000000), exponent)
  const scaled = mul(mul(abs(x), float(2 ** 112)), float(2 ** -110))
  const rounded = share(toBits(add(fromBits(node(I_ADD, shr(bias, 1), int(0x07800000))), scaled)))
  const half = node(I_ADD, mask(shr(rounded, 13), 0x7c00), mask(rounded, 0xfff))
  return or(mask(shr(bits, 16), 0x8000), select(node(I_GT_U, doubled, int(0xff000000)), int(0x7e00), half))
}
// From the low 16 bits.
const fromHalf = h => {
  h = share(h)
  const magnitude = share(mask(h, 0x7fff))
  const normal = mul(fromBits(node(I_ADD, shl(magnitude, 13), int(0x70000000))), float(2 ** -112))
  const subnormal = mul(node(CONVERT_S, magnitude), float(2 ** -24))
  return fromBits(or(toBits(select(node(I_LT_U, magnitude, int(0x400)), subnormal, normal)), shl(mask(h, 0x8000), 16)))
}
whole('packHalf2x16', '2', pack(toHalf))
whole('unpackHalf2x16', 'u', unpack(fromHalf))
// The only one with an `out` parameter: its second argument is a place.
whole('modf', 'GG', ([x, to]) => {
  x = x.map(save)
  const integers = x.map(a => save(node(F_TRUNC, a)))
  write(to, integers)
  return subtract(x, integers)
})

const intrinsic = fn => fn.builtin && !fn.body && (sampling(fn) || INTRINSICS.get(signature(fn)))

// ---- Expressions ----

// Evaluates arguments from left to right. Those for which isPlace(i) is true give a place instead of nodes.
const operands = (args, isPlace) => {
  const last = args.findLastIndex(e => effects.has(e))
  return args.map((e, i) => isPlace?.(i) ? place(e) : i < last ? value(e).map(save) : value(e))
}

const isLocation = e => e.kind == 'ref' || /^(field|index)$/.test(e.kind) && isLocation(e.object)

// Stores an expression in a place, `fresh` if it is a variable that was just declared. Returns the nodes if they are known.
const assignTo = (p, e, fresh) => {
  STRICT && same(p.type, e.type, 'assignment')
  const from = p.memory && !p.base && count(p.type) > BULK && isLocation(e) && place(e)
  if (from?.memory && !from.base && !from.uniform && (fresh || !masked(p))) return bulk(p, from)
  let nodes = from ? read(from) : value(e)
  if (!fresh && nodes.length > 1) nodes = nodes.map(save)
  write(p, nodes, fresh)
  if (nodes.length > 1) return nodes
}

const assign = ({ target, op, value: operand, post }, used) => {
  const p = place(target)
  if (!op) {
    const nodes = assignTo(p, operand)
    return used ? nodes || read(p) : []
  }
  const right = value(operand), old = read(p).map(share)
  const result = binary(op, p.type, operand.type, old, right).map(save)
  if (STRICT && result.length != old.length) error(`Invalid operands of '${op}=': ${p.type.name} and ${operand.type.name}`)
  const before = used && post ? old.map(save) : result
  write(p, result)
  return before
}

// `test ? a : b` where `a` and `b` are functions that return nodes.
const choose = (test, a, b) => {
  const saved = entire
  entire = false
  let x, y, thenKilled, elseKilled
  const first = capture(() => thenKilled = killing(() => x = a())), second = capture(() => elseKilled = killing(() => y = b()))
  entire = saved
  if (!first.length && !second.length && [...x, ...y].reduce((n, t) => n + t.cost, 0) <= 12) {
    if (x.length > 1) test = share(test)
    return x.map((n, i) => select(test, n, y[i]))
  }
  // The other lanes of a result are set by the other side, if any lane runs it.
  const results = x.map(n => allocate(n.type))
  branches(test, () => {
    code = code.concat(first)
    x.map((n, i) => setLocal(results[i], n))
    return thenKilled
  }, () => {
    code = code.concat(second)
    y.map((n, i) => setLocal(results[i], select(lanes(), n, local(results[i], 1))))
    return elseKilled
  })
  return results.map(i => local(i))
}

const construct = ({ type, args }) => {
  const { base, cols, rows } = type, n = count(type), from = args[0]?.type
  // Arguments of arrays and structs have the right types already.
  const all = operands(args).flatMap((nodes, k) => base ? nodes.map((x, i) => cast(x, flat(args[k].type)[i], base)) : nodes)
  if (STRICT && (base ? all.length < n && all.length != 1 && !(cols > 1 && from?.cols > 1) : all.length != n))
    error(`Wrong number of arguments for '${type.name}'`)
  if (!base) return all
  if (all.length < 2) {
    const x = n > 1 ? share(all[0]) : all[0]
    return fill(n, i => cols < 2 || floor(i / rows) == i % rows ? x : float(0))
  }
  return fill(n, i => {
    if (cols < 2 || from.cols < 2) return all[i]
    const c = floor(i / rows), r = i % rows
    return c < from.cols && r < from.rows ? all[c * from.rows + r] : float(c == r)
  })
}

// The results of a call, in temporaries.
const popResults = callee => callee.wasmResults.map(allocate).reverse().map(i => (code.push(LOCAL_SET, ...uleb(i)), local(i))).reverse()

const call = ({ fn, args, type }) => {
  const compute = intrinsic(fn), { params } = fn
  const values = operands(args, i => isOut(params[i]))
  if (compute) return compute(values, type, args.map(a => a.type), args)

  if (STRICT && !fn.body && !fn.builtin) error(`Function '${signature(fn)}' has no body`)
  const callee = functions.get(fn) || host(fn)
  const { paramsAt, resultsAt } = callee, nodes = values.flatMap((v, i) => !isIn(params[i]) ? [] : v.cell ? read(v) : v)
  if (paramsAt != null) nodes.map((n, i) => store(toMemory(callee.paramBases[i], n), paramsAt + i * 16))
  emit(lanes())
  if (paramsAt == null) nodes.map(emit)
  code.push(CALL, callee)

  const results = resultsAt != null ? callee.resultBases.map((b, i) => fromMemory(b, load(wasmType(b), resultsAt + i * 16)))
    : popResults(callee)
  if (callee.discards) {
    setLocal(MASK, node(ANDNOT, lanes(), tree(IX4, [], [GLOBAL_GET, DISCARDS])))
    entire = false
    exits++
    kills++
  }
  let from = count(type)
  values.map((v, i) => isOut(params[i]) && write(v, results.slice(from, from += count(v.type))))
  return results.slice(0, count(type))
}

const EXPRESSIONS = {
  // Vectors and matrices have a flat array of values.
  const: ({ type, value }) => [].concat(value).map(x => ofBase(type.base, x)),
  assign: e => assign(e, true),
  construct, call,
  cond: e => {
    STRICT && same(e.then.type, e.else.type, `'?:'`)
    return choose(condition(e.test), () => value(e.then), () => value(e.else))
  },
  unary: ({ op, arg }) => value(arg).map(n => op == '+' ? n : op == '!' || op == '~' ? not(n) : n.type == FX4 ? neg(n) : node(I_NEG, n)),
  binary: ({ op, left, right }) => op == ',' ? (evaluate(left), value(right))
    : op == '&&' ? choose(condition(left), () => [condition(right)], () => [int(0)])
    : op == '||' ? choose(condition(left), () => [int(-1)], () => [condition(right)])
    : binary(op, left.type, right.type, ...operands([left, right]))
}
// Returns the nodes of an expression, after emitting its effects.
const value = e => hoisted?.has(e) ? read(hoisted.get(e)) : EXPRESSIONS[e.kind] ? EXPRESSIONS[e.kind](e) : read(place(e))

const condition = e => STRICT && e.type.name != 'bool' ? error(`Expected a bool, not ${e.type.name}`) : value(e)[0]

// Evaluates an expression for its effects only.
const evaluate = e => {
  if (e.kind == 'assign') assign(e)
  else if (e.op == ',') evaluate(e.left), evaluate(e.right)
  else if (effects.has(e)) value(e)
}

// ---- Statements ----

// Returns from the current function with the given nodes, or zeros.
const leave = (nodes = current.wasmResults.map(t => constant(t, 0))) => {
  if (inlineExit != null) return branch(BR, inlineExit)  // void main(): no results
  const { resultsAt, resultBases } = current
  nodes.map((n, i) => resultsAt != null ? store(toMemory(resultBases[i], n), resultsAt + i * 16) : emit(n))
  code.push(RETURN)
}
const outs = () => current.fn.params.filter(isOut).flatMap(p => read(places.get(p)))
const returnValue = e => {
  const { fn } = current
  STRICT && e && same(fn.type, e.type, `'return'`)
  const nodes = e ? value(e) : []
  if (entire) return leave([...nodes, ...outs()])
  // Only some lanes return: keep their result, and their out parameters, which no longer change for them.
  if (e) {
    const sums = current.sums ||= nodes.map(n => locals.push(n.type) - 1)
    nodes.map((n, i) => setLocal(sums[i], select(lanes(), n, local(sums[i], 1))))
  }
  exits++
  stop()
}

const block = body => releasing(() => body.map(statement))

const loop = ({ kind, init, test, update, body }) => {
  const isDo = kind == 'do', saved = entire, exited = exits
  init?.map(statement)
  entire = false
  const left = variable(int(0)), skipped = variable(int(0))
  // Lanes for which the test fails leave the loop.
  const exit = () => {
    const n = condition(test)
    if (n.value) return
    const c = share(n)
    setLocal(left.index, or(left, node(ANDNOT, lanes(), c)))
    setLocal(MASK, and(lanes(), c))
  }
  breaks.push(left)
  continues.push(skipped)
  const out = open(BLOCK), top = open(LOOP)
  if (!isDo) {
    if (test) releasing(exit)
    emit(node(I32_EQZ, anyTrue()))
    branch(BR_IF, out)
  }
  regions.push(open(BLOCK))
  block(body)
  close()
  regions.pop()
  breaks.pop()
  continues.pop()
  if (skipped.used) {
    setLocal(MASK, or(lanes(), skipped))
    setLocal(skipped.index, int(0))
  }
  if (isDo) {
    exit()
    emit(anyTrue())
    branch(BR_IF, top)
  }
  else {
    if (update) evaluate(update)
    branch(BR, top)
  }
  close()
  close()
  setLocal(MASK, left)
  entire = saved && exits == exited
}

const STATEMENTS = {
  block: s => block(s.body),
  if: s => branches(condition(s.test), () => killing(() => block(s.then)), s.else.length && (() => killing(() => block(s.else))), true),
  for: loop,
  do: loop,
  switch: s => {
    const { cases } = s, n = save(value(s.value)[0]), saved = entire, exited = exits
    entire = false
    const before = toTemp(lanes()), left = variable(int(0))
    // Lanes enter at their case and fall through to the next ones, until they break.
    const others = () => cases.reduce((rest, c) => c.test == null ? rest : node(ANDNOT, rest, node(I_EQ, n, int(c.test))), before)
    breaks.push(left)
    setLocal(MASK, int(0))
    for (const c of cases) {
      setLocal(MASK, or(lanes(), c.test == null ? others() : and(before, node(I_EQ, n, int(c.test)))))
      region(() => c.body.map(statement))
    }
    breaks.pop()
    // Without a default, lanes that match no case skip the switch.
    setLocal(MASK, or(or(lanes(), left), cases.some(c => c.test == null) ? int(0) : others()))
    entire = saved && exits == exited
  },
  return: s => returnValue(s.value),
  break: () => {
    const left = STRICT && !breaks.length ? error(`'break' outside of a loop or switch`) : breaks.at(-1)
    setLocal(left.index, or(left, lanes()))
    stop()
  },
  continue: () => {
    const skipped = STRICT && !continues.length ? error(`'continue' outside of a loop`) : continues.at(-1)
    skipped.used = true
    setLocal(skipped.index, or(skipped, lanes()))
    stop()
  },
  discard: () => {
    code.push(GLOBAL_GET, DISCARDS)
    emit(lanes())
    code.push(...opcode(OR), GLOBAL_SET, DISCARDS)
    exits++
    entire ? leave() : stop()
  }
}
const statement = s => {
  if (s.kind != 'var') releasing(() => (STATEMENTS[s.kind] || evaluate)(s))
  else if (!isConstant(s)) {
    const p = newVariable(s)  // lives until the end of the block
    releasing(() => s.init ? assignTo(p, s.init, true) : clear(p))
  }
}

// ---- Functions ----

// paramsAt and resultsAt are the offsets of parameters and results in memory, or null if they are passed directly.
// `full` is set later if all lanes run the function.
const describe = (fn, discards) => {
  const [paramBases, resultBases] = interfaceOf(fn), params = paramBases.map(wasmType), results = resultBases.map(wasmType)
  const paramsAt = params.length >= MAX_SIGNATURE ? reserve(params.length) : null
  const resultsAt = results.length > MAX_SIGNATURE ? reserve(results.length) : null
  return {
    fn, params, results, paramBases, resultBases, paramsAt, resultsAt, discards,
    wasmParams: [IX4, ...paramsAt == null ? params : []], wasmResults: resultsAt == null ? results : []
  }
}

// Sets f.code and f.locals to what `body` emits.
const generate = (f, body) => {
  current = f
  code = []
  depth = 0
  locals = [...f.wasmParams]
  live = []
  free = {}
  breaks = []
  continues = []
  regions = []
  entire = true
  kills = exits = 0
  MASK = 0
  inlineExit = null
  body()
  code.push(END)
  f.code = code
  f.locals = locals.slice(f.wasmParams.length)
  return f
}
const generateFunction = f => generate(f, () => {
  const { fn, paramsAt } = f
  let from = 0
  for (const p of fn.params) {
    const { type } = p, n = count(type)
    if (!isIn(p)) clear(newVariable(p))
    else {
      const passed = paramsAt != null ? inMemory(type, paramsAt + from * 16, false, true) : inLocals(type, fill(n, i => 1 + from + i))
      if (!passed.memory && needsMemory(p)) write(newVariable(p), read(passed), true)
      else places.set(p, passed)
      from += n
    }
  }
  regions.push(open(BLOCK))
  block(fn.body)
  close()
  leave([...f.sums ? f.sums.map(i => local(i)) : flat(fn.type).map(base => ofBase(base, 0)), ...outs()])
})

// ---- Analysis ----

// Child nodes in evaluation order.
const CHILDREN = ['init', 'test', 'target', 'object', 'left', 'right', 'arg', 'index', 'value', 'args', 'then', 'else', 'body', 'cases', 'update']
const children = n => {
  if (n.kind == 'var') return n.init ? [n.init] : []
  const found = []
  for (const k of CHILDREN) {
    const c = n[k]
    if (c && typeof c == 'object') c.length == null ? found.push(c) : found.push(...c)
  }
  return found
}

const scanGlobal = v => {
  const key = globalKey(v)
  if (globals.has(key)) return
  if (v.init && !v.value) scan(v.init)
  globals.set(key, v)
}
// Finds everything that an IR node uses. Returns whether it can discard.
const scan = n => {
  const { kind, fn } = n
  const mark = (set, e) => {
    while (e.object) e = e.object
    if (e.ref) set.add(globalKey(e.ref))
  }
  if (kind == 'var') owned.add(n)
  if (kind == 'ref' && !owned.has(n.ref)) {
    scanGlobal(n.ref)
    used.add(globalKey(n.ref))
  }
  if (kind == 'assign') mark(written, n.target)
  if (kind == 'index' && n.index.kind != 'const') mark(dynamic, n)
  let found = kind == 'discard', hasEffects = kind == 'assign' || fn && !intrinsic(fn)
  fn?.params.map((p, i) => isOut(p) && (mark(written, n.args[i]), hasEffects = true))
  if (fn?.body) {
    called.add(fn)
    found = scanFunction(fn)
  }
  for (const c of children(n)) {
    found = scan(c) || found
    hasEffects ||= effects.has(c)
  }
  if (hasEffects) effects.add(n)
  return found
}
const scanFunction = fn => {
  if (!functions.has(fn)) {
    functions.set(fn, 0)
    fn.params.map(p => owned.add(p))
    functions.set(fn, describe(fn, fn.body.map(scan).includes(true)))
  }
  if (STRICT && !functions.get(fn)) error(`Function '${signature(fn)}' is recursive`)
  return functions.get(fn).discards
}

// ---- Module ----

// ---- Invariants ----
// A pipeline sets uniforms and flat inputs once per call, so they are the same for every quad of the call, in every lane.
// So is any expression without effects that reads only those and constants. hoist() computes the largest such
// expressions once, into the static memory, and every function then reads them from there. Trees never trap, so
// computing them where the shader would not, as in a branch that no lane takes, changes nothing. Derivatives of them
// are 0 either way, as all lanes are the same.

const EXPRESSION_KINDS = new Set([...Object.keys(EXPRESSIONS), 'ref', 'field', 'index', 'swizzle'])
const isInvariantVar = v => {
  const key = globalKey(v), { quals } = v
  return isConstant(v) || !owned.has(v) && !written.has(key) && !!(quals.uniform || quals.const && !v.init
    || quals.in && (quals.flat || !flat(v.type).includes('float')))
}
const isInvariant = e => {
  if (!invariants.has(e)) invariants.set(e, e.kind == 'const' || !effects.has(e)
    && (e.kind == 'ref' ? isInvariantVar(e.ref) : EXPRESSION_KINDS.has(e.kind) && children(e).every(isInvariant)))
  return invariants.get(e)
}
// Whether it reads a variable that is not a constant: if not, it's constant already, or an index that must stay one.
const varies = e => e.kind == 'ref' ? !isConstant(e.ref) : e.kind != 'const' && children(e).some(varies)
// Whether it computes anything, rather than only reading from places.
const computes = e => e.kind == 'unary' ? e.op != '+' || computes(e.arg)
  : /^(binary|cond|call)$/.test(e.kind) || e.kind == 'index' && e.index.kind != 'const'
  || e.kind == 'construct' && e.args.some(a => flat(a.type).some(b => b != e.type.base))
  || e.kind != 'const' && children(e).some(computes)
// The largest invariant expressions in an IR node that are worth hoisting.
const findInvariant = (n, found) => {
  // Samplers are places, not values: only their index may be hoisted.
  if (EXPRESSION_KINDS.has(n.kind) && isInvariant(n) && !n.type.dim) {
    if (count(n.type) && varies(n) && computes(n)) found.push(n)
    return
  }
  for (const c of children(n)) if (c && typeof c == 'object') findInvariant(c, found)
}
// The invariant expressions of the functions that a pipeline calls get places in the static memory, as these functions
// are compiled before the pipeline. Those of the entry, which is generated inline, are listed in `inline` and get locals.
// Initializers of globals are constant already.
const hoist = (entry, inline) => {
  const found = []
  for (const fn of functions.keys()) fn.body.map(s => findInvariant(s, fn == entry ? inline : found))
  return new Map(found.map(e => [e, inMemory(e.type, reserve(count(e.type)), false)]))
}
// Globals that functions other than the entry use.
const usedBy = fns => {
  const keys = new Set, visit = n => {
    if (n.kind == 'ref' && !owned.has(n.ref)) keys.add(globalKey(n.ref))
    for (const c of children(n)) if (c && typeof c == 'object') visit(c)
  }
  fns.map(fn => fn.body.map(visit))
  return keys
}

// Resets the globals that do not belong to the host.
const initialize = () => {
  for (const [key, v] of globals) if (!isInterface(v) && !isConstant(v)) releasing(() => {
    const p = places.get(key), { value, init } = v
    if (value) value.length > BULK && p.memory ? bulk(p, data(v.type, value)) : write(p, constants(v), true)
    else if (init) assignTo(p, init, true)
    else if (SAFE && written.has(key)) clear(p)
  })
}

// `exported`: [[name, kind, function or index]]. `linked`: null for a module with its own memory and its static memory at
// 0, or { shared } for one that imports `memory` and `scratch` from `env`.
const assemble = (exported, linked) => {
  const text = s => sized([...new TextEncoder().encode(s)])
  const section = (id, items) => [id].concat(sized(list(items)))

  const types = []
  const typeOf = (params, results) => {
    const type = [0x60, ...list(params.map(valueType)), ...list(results.map(valueType))]
    const i = types.findIndex(t => `${t}` == type)
    return uleb(i < 0 ? types.push(type) - 1 : i)
  }
  const imported = [...imports.values()], defined = [...functions.values(), ...helpers.values()]
  // Copies the initial data to the static memory, when the module is instantiated.
  const init = segments.length && {
    wasmParams: [], wasmResults: [], locals: [],
    code: [...segments.flatMap(({ offset, bytes }, i) =>
      [...capture(() => [inScratch(offset), address(0), address(bytes.length)].map(emit)), 0xfc, 8, ...uleb(i), 0]), END]
  }
  if (init) defined.push(init)
  ;[...imported, ...defined].map((f, i) => f.index = i)
  for (const site of samplings.values()) site.index = site.target.index

  const importEntries = imported.map(f => [...text(f.module), ...text(f.name), 0, ...typeOf(f.params, f.results)])
  if (linked) importEntries.push([...text('env'), ...text('memory'), 2, ...linked.shared ? [3, 0, ...uleb(65536)] : [0, 0]],
    [...text('env'), ...text('scratch'), 3, I32, 0])
  const functionTypes = defined.map(f => typeOf(f.wasmParams, f.wasmResults))
  // `scratch` if not imported, `discarded`, and the mask of lanes that did.
  const globalEntries = [...linked ? [] : [[I32, 0, I32_CONST, 0, END]], [I32, 1, I32_CONST, 0, END], [V128, 1, ...int(0).bytes, END]]
  return new Uint8Array([
    0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...section(1, types),
    ...section(2, importEntries),
    ...section(3, functionTypes),
    ...linked ? [] : section(5, [[0, ...uleb(ceil(memoryEnd / 65536) || 1)]]),
    ...section(6, globalEntries),
    ...section(7, exported.map(([name, kind, x]) => [...text(name), kind, ...uleb(x.index ?? x)])),
    ...init ? [8, ...sized(uleb(init.index))] : [],
    12, ...sized(uleb(segments.length)),
    ...section(10, defined.map(f => {
      const bytes = list(f.locals.map(t => [1, valueType(t)]))
      for (const b of f.code) b.index == null ? bytes.push(b) : bytes.push(...uleb(b.index))
      return sized(bytes)
    })),
    ...section(11, segments.map(({ bytes }) => [1, ...sized(bytes)]))
  ])
}

// Compiles the functions in `exports`, as in compile(), and what they use. Returns what compiling the rest needs.
// For a pipeline (`pipeline` is true, and `exports` is its entry), the entry and the reset of globals are not compiled,
// as generatePipeline() generates them inline, and invariant expressions are found (see hoist()).
const prepare = (ir, exports, pipeline) => {
  memoryEnd = 0
  segments = []
  functions = new Map
  helpers = new Map
  imports = new Map
  globals = new Map
  written = new Set
  dynamic = new Set
  owned = new Set
  effects = new Set
  called = new Set
  used = new Set
  samplings = new Map
  places = new Map
  invariants = new Map
  hoisted = null

  const available = STRICT ? [...new Set(ir.functions)] : ir.functions, isMain = f => f.name == 'main'
  const matches = (f, name) => f.name == name || signature(f) == name
  if (STRICT) exports?.map(name => available.some(f => matches(f, name)) || error(`No function '${name}' to export`))
  const entries = available.filter(exports ? f => exports.some(name => matches(f, name)) : available.some(isMain) ? isMain : () => true)

  ir.globals.map(scanGlobal)
  entries.map(scanFunction)
  for (const f of functions.values()) f.full = !called.has(f.fn)

  const layout = []
  for (const [key, v] of globals) if (!isConstant(v)) {
    const { name, type, quals, builtin } = v, uniform = !!isUniform(v), n = uniform ? 1 : 4
    let offset = reserve(count(type), uniform)
    places.set(key, inMemory(type, offset, uniform))
    if (STRICT && v.value && isInterface(v)) data(type, v.value, uniform, offset)
    if (name) layout.push({ name, type, quals, builtin, block: null, offset, lanes: n })
    else for (const f of type.fields) {
      layout.push({ name: f.name, type: f.type, quals: { ...quals, ...f.quals }, builtin, block: type.name, offset, lanes: n })
      offset += count(f.type) * n * 4
    }
  }

  if (pipeline) {
    const [entry] = entries, main = functions.get(entry), inline = []
    if (STRICT && (entry.params.length || count(entry.type))) error(`The entry of a pipeline must be void ${entry.name}()`)
    const hoists = hoist(entry, inline)
    functions.delete(entry)
    hoisted = hoists
    functions.forEach(generateFunction)
    hoisted = null
    return {
      available, entries, layout, main, hoists, inline, shared: usedBy([...functions.keys()]),
      state: { memoryEnd, segments, functions, helpers, imports, globals, written, dynamic, owned, effects, called, used, samplings, places }
    }
  }
  const reset = generate({ wasmParams: [IX4], wasmResults: [], full: true }, initialize)
  functions.forEach(generateFunction)
  const resets = reset.code.length > 1
  if (resets) functions.set(reset, reset)
  return { available, entries, layout, reset, resets }
}
// Makes the module compiled by prepare() the current one again, without what was added to it since.
const restore = ({ state }) => {
  ({ memoryEnd, globals, written, dynamic, owned, effects, called, used } = state)
  segments = [...state.segments]
  functions = new Map(state.functions)
  helpers = new Map(state.helpers)
  imports = new Map(state.imports)
  samplings = new Map(state.samplings)
  places = new Map(state.places)
}

// Compiles the result of parse(). `exports` lists the functions to export, by name or by signature such as 'f(vec2,int)'.
// By default, that is `main`, or every function if there is no `main`. Only what they use is compiled. `textures` has the
// format of each sampler, see linkTextures().
// Returns:
// - bytes: the module, as a Uint8Array.
// - globals: [{ name, type, quals, builtin, block, offset, lanes }], with the byte offset of each variable in memory, and 1
//   if its scalars take 4 bytes for all lanes or 4 if they take 16. Built-in variables are listed if used. Members of
//   unnamed blocks are listed one by one, with the name of their `block`.
// - imports: [{ name, fn }], the functions needed in `env`.
// - exports: [{ name, fn, paramsAt, resultsAt }]. The name is a signature if the function has overloads. The last two are
//   the byte offsets of parameters and results.
export const compile = (ir, { exports, textures } = {}) => {
  const { available, entries, layout, reset, resets } = prepare(ir, exports)
  const exported = entries.map(fn => {
    const inner = functions.get(fn), { paramBases, resultBases, discards } = inner
    const paramsAt = inner.paramsAt ?? reserve(paramBases.length), resultsAt = inner.resultsAt ?? reserve(resultBases.length)
    // Runs all lanes, with parameters and results in memory.
    const callee = generate({ wasmParams: [], wasmResults: [] }, () => {
      const all = int(-1)
      if (discards) {
        emit(int(0))
        code.push(GLOBAL_SET, DISCARDS)
      }
      if (resets) {
        emit(all)
        code.push(CALL, reset)
      }
      emit(all)
      if (inner.paramsAt == null) paramBases.map((b, i) => emit(fromMemory(b, load(wasmType(b), paramsAt + i * 16))))
      code.push(CALL, inner)
      if (inner.resultsAt == null) {
        const results = inner.results.map(allocate)
        results.slice().reverse().map(i => code.push(LOCAL_SET, ...uleb(i)))
        results.map((index, i) => store(toMemory(resultBases[i], local(index)), resultsAt + i * 16))
      }
      if (discards) code.push(GLOBAL_GET, DISCARDS, ...opcode(I_BITMASK), GLOBAL_SET, DISCARDED)
    })
    functions.set(callee, callee)
    const name = available.some(f => f != fn && f.name == fn.name) || /^(memory|discarded)$/.test(fn.name) ? signature(fn) : fn.name
    return { name, fn, callee, paramsAt, resultsAt }
  })

  linkTextures(layout, textures)
  return {
    bytes: assemble([['memory', 2, 0], ['discarded', 3, DISCARDED], ...exported.map(({ name, callee }) => [name, 0, callee])]),
    globals: layout,
    imports: [...imports.values()].filter(f => f.fn).map(({ name, fn }) => ({ name, fn })),
    exports: exported.map(({ callee, ...rest }) => rest)
  }
}

// ---- Pipelines ----
// A pipeline is the function gm_pipeline: (const gm_tile *, const gm_mask *, const gm_frag *) -> void. It runs the shader
// on each quad of the tile that the mask covers, tests and writes depth and stencil, then blends and writes each colour
// target. The structs are those of wasm32.

const I64 = 0x7e, SELECT = 0x1b, F32_CONVERT_U = 0xb3
const I64_EQZ = 0x50, I64_CTZ = 0x7a, I64_XOR = 0x85, I64_SHL = 0x86, I64_SHR_U = 0x88, I32_WRAP = 0xa7, I64_EXTEND_U = 0xad

const scalar = (type, op, ...args) => tree(type, args, [op])
const fetch = (type, at, offset) => tree(type, [at], [type == I64 ? 0x29 : type == F32 ? 0x2a : 0x28, type == I64 ? 3 : 2, ...uleb(offset)])
const splat = n => tree(n.type == F32 ? FX4 : IX4, [n], [0xfd, n.type == F32 ? 0x13 : 0x11])
const vector = (type, values) => ({ ...tree(type, [], [0xfd, V128_CONST, ...values.flatMap(v => scalarBytes(type == FX4 ? F32 : I32, v))]), fixed: 2 })
const shuffle2 = (a, b, indices) => tree(IX4, [a, b], [0xfd, SHUFFLE, ...indices])

// Pixel formats, by their WebGPU names. Each part of a pixel has a channel (0 to 3 for r, g, b, a, or 'd' or 's'), a byte
// offset, a size in bytes and a kind. In packed formats, each part is the whole pixel, with the `bits` from bit `at`.
// WebGPU has no names for rgb, 565, 5551 and 4444. rgb pixels have an unused fourth channel.
const DEPTH = {
  depth16unorm: [2, ['d', 0, 2, 'unorm']], depth32float: [4, ['d', 0, 4, 'float']], depth24plus: [4, ['d', 1, 3, 'unorm']],
  'depth24plus-stencil8': [4, ['d', 1, 3, 'unorm'], ['s', 0, 1, 'uint']],
  'depth32float-stencil8': [8, ['d', 0, 4, 'float'], ['s', 4, 1, 'uint']], stencil8: [1, ['s', 0, 1, 'uint']]
}
// Bytes and kind, then [bits, at] for each of r, g, b, a: the layouts of the packed types of GL.
const PACKED = {
  rgb565unorm: [2, 'unorm', [5, 11], [6, 5], [5, 0]], rgba4unorm: [2, 'unorm', [4, 12], [4, 8], [4, 4], [4, 0]],
  rgb5a1unorm: [2, 'unorm', [5, 11], [5, 6], [5, 1], [1, 0]], rgb10a2unorm: [4, 'unorm', [10, 0], [10, 10], [10, 20], [2, 30]],
  rg11b10ufloat: [4, 'ufloat', [11, 0], [11, 11], [10, 22]], rgb9e5ufloat: [4, 'shared', [9, 0], [9, 9], [9, 18]]
}
const pixelFormat = name => {
  if (PACKED[name]) {
    const [bpp, kind, ...fields] = PACKED[name]
    return { bpp, packed: true, parts: fields.map(([bits, at], channel) => ({ channel, offset: 0, size: bpp, kind, bits, at })) }
  }
  const known = DEPTH[name], m = /^(r|rg|rgb|rgba|bgra)(8|16|32)(unorm|snorm|uint|sint|float)$/.exec(name)
  if (known) return { bpp: known[0], parts: known.slice(1).map(([channel, offset, size, kind]) => ({ channel, offset, size, kind })) }
  if (STRICT && (!m || m[2] == 32 && m[3][1] == 'n' || m[2] == 8 && m[3] == 'float' || m[1] == 'bgra' && name != 'bgra8unorm'))
    error(`Unknown format '${name}'`)
  const size = m[2] / 8, kind = m[3] == 'float' && size < 4 ? 'half' : m[3]
  return { bpp: size * (m[1] == 'rgb' ? 4 : m[1].length), parts: [...m[1]].map((c, i) => ({ channel: 'rgba'.indexOf(c), offset: i * size, size, kind })) }
}
const isInteger = part => /int/.test(part.kind)
// The bits of a part, from a value in each lane, and back from its bytes in the low bytes of each lane.
const encode = ({ size, kind, bits = size * 8, at }, x) => {
  if (at != null) return shl(kind == 'unorm' ? encode({ kind, bits }, x)
    // Floats without a sign are the top bits of a half, here rounded to nearest. Too large ones become the largest.
    : shr(node(I_ADD, toHalf(clamp(x, float(0), float(65536 - 2 ** (20 - bits)))), int(1 << 14 - bits)), 15 - bits), at)
  const top = 2 ** bits - 1, half = 2 ** (bits - 1) - 1
  return kind == 'float' ? toBits(x) : kind == 'half' ? toHalf(x)
    : kind == 'unorm' ? node(TRUNC_U, node(F_NEAREST, mul(clamp(x, float(0), float(1)), float(top))))
    : kind == 'snorm' ? node(TRUNC_S, node(F_NEAREST, mul(clamp(x, float(-1), float(1)), float(half))))
    : x
}
const decode = ({ size, kind, bits = size * 8, at }, v) => {
  if (at != null) {
    const field = mask(shr(v, at), 2 ** bits - 1)
    return kind == 'unorm' ? decode({ kind, bits }, field) : kind == 'ufloat' ? fromHalf(shl(field, 15 - bits))
      : mul(node(CONVERT_U, field), fromBits(shl(node(I_ADD, shr(v, 27), int(127 - 24)), 23)))
  }
  const signed = () => bits < 32 ? shift(I_SHR_S, shl(v, 32 - bits), 32 - bits) : v
  return kind == 'float' ? fromBits(v) : kind == 'half' ? fromHalf(v)
    : kind == 'unorm' ? mul(node(CONVERT_U, v), float(1 / (2 ** bits - 1)))
    : kind == 'snorm' ? most(div(node(CONVERT_S, signed()), float(2 ** (bits - 1) - 1)), float(-1))
    : kind == 'sint' ? signed() : v
}

// A quad is 4 consecutive pixels in memory, so 4 * bpp bytes, handled in chunks of up to 16.
const chunkSize = (bpp, j) => min(16, 4 * bpp - 16 * j)
const chunks = bpp => ceil(bpp / 4)
const loadChunk = (at, size, offset) => size == 16 ? tree(IX4, [at], [0xfd, 0, 0, ...uleb(offset)])
  : size == 12 ? tree(IX4, [at, loadChunk(at, 8, offset)], [0xfd, 0x56, 0, ...uleb(offset + 8), 2])
  : tree(IX4, [at], [0xfd, size == 8 ? 0x5d : 0x5c, 0, ...uleb(offset)])
const storeChunk = (at, size, offset, n) => {
  if (size == 16) {
    emit(at)
    emit(n)
    return code.push(0xfd, 11, 0, ...uleb(offset))
  }
  n = share(n)
  if (size != 4) {
    emit(at)
    emit(n)
    code.push(0xfd, 0x5b, 0, ...uleb(offset), 0)
  }
  if (size != 8) {
    emit(at)
    emit(n)
    code.push(0xfd, 0x5a, 0, ...uleb(offset + (size == 12 ? 8 : 0)), size == 12 ? 2 : 0)
  }
}
// Bytes [from, from + 16) of a quad, from `sources`: [{ part, value }], with byte b of the part of pixel p in byte b of
// lane p of its value. Other bytes are 0.
const toBytes = (bpp, sources, from) => sources.reduce((bytes, { part, value }) => {
  const indices = fill(16, i => {
    const at = from + i, p = floor(at / bpp), b = at % bpp - part.offset
    return p < 4 && b >= 0 && b < part.size ? 16 + 4 * p + b : i
  })
  return indices.some(i => i > 15) ? shuffle2(bytes, value, indices) : bytes
}, int(0))
// The bytes of a part in the low bytes of each lane, from the chunks of a quad.
const fromBytes = (bpp, loaded, part) => bpp == 4 && part.size == 1 ? mask(shr(loaded[0], part.offset * 8), 255) : loaded.flatMap((chunk, j) => {
  const indices = fill(16, i => {
    const at = (i >> 2) * bpp + part.offset + (i & 3) - 16 * j
    return (i & 3) < part.size && at >= 0 && at < 16 ? at : 16
  })
  return indices.some(i => i < 16) ? [shuffle2(chunk, int(0), indices)] : []
}).reduce(or)
// Whether a format is 4 unorm bytes, as rgba8unorm and bgra8unorm: packUnorm8() encodes all of a quad at once.
const isUnorm8 = ({ bpp, parts }) => bpp == 4 && parts.length == 4 && parts.every(p => p.size == 1 && p.kind == 'unorm')
// The bytes of such a quad, from its 4 channels as floats, which need no clamping: the narrows saturate, to 0 for NaN as
// well. Each channel is rounded to nearest, then narrowed to the bytes [c0 of lanes 0-3, c1 of lanes 0-3, ...] in the
// order of their offsets, and one shuffle makes them pixels.
const packUnorm8 = ({ parts }, channels) => {
  const [a, b, c, d] = [...parts].sort((p, q) => p.offset - q.offset).map(p => node(TRUNC_S, node(F_NEAREST, mul(channels[p.channel], float(255)))))
  const bytes = tree(IX4, [tree(IX4, [a, b], opcode(I16_NARROW_S)), tree(IX4, [c, d], opcode(I16_NARROW_S))], opcode(I8_NARROW_U))
  return tree(IX4, [bytes, bytes], [0xfd, SHUFFLE, ...fill(16, i => (i & 3) * 4 + (i >> 2))])
}
// Writes the parts in `writes` ([{ part, value, lanes }]) to the lanes of a quad at `at`, which held `loaded`. Values and
// lanes must be shared.
const writeQuad = (at, bpp, loaded, writes) => loaded.map((chunk, j) => {
  // All bytes of 8-bit RGBA: without shuffles
  const all = bpp == 4 && writes.length == 4 && writes.every(w => w.part.size == 1 && w.lanes == writes[0].lanes)
  const keep = all ? writes[0].lanes : toBytes(bpp, writes.map(({ part, lanes }) => ({ part, value: lanes })), 16 * j)
  const value = all ? writes.map(w => shl(w.value, w.part.offset * 8)).reduce(or) : toBytes(bpp, writes, 16 * j)
  if (keep.value != 0) storeChunk(at, chunkSize(bpp, j), 16 * j, select(keep, value, chunk))
})

// ---- Textures ----
// A sampler is the address of a gm_texture. Its options, size and levels are read at run time, but pixel
// formats are compiled in. So calls of texture functions are compiled in two steps: sampling() makes the call to a function
// that does not exist yet, and linkTextures() generates it when the formats are known.
// Filters and wrapping are those that Gamma sets up in WebGL: integer and depth formats always use the nearest texel of
// level 0, and others follow the options.

const I32_EQ = 0x46, I32_GT_S = 0x4a, I32_OR = 0x72, I32_XOR = 0x73, I32_CTZ = 0x68, I32_TRUNC = [0xfc, 0], I32_BITS = 0xbc
const FS_GT = 0x5e, FS_CEIL = 0x8d, FS_SQRT = 0x91, FS_ADD = 0x92, FS_SUB = 0x93, FS_MUL = 0x94, FS_DIV = 0x95, FS_MIN = 0x96
const FS_MAX = 0x97, FS_CONVERT = 0xb2, FS_BITS = 0xbe
const SWIZZLE = 0x0e
// Offsets in gm_texture.
const OPTIONS = 0, WIDTH = 4, LAYERS = 12, MIPS = 16, MIN_LOD = 20, MAX_LOD = 24, MIP = 28
// Bits of the options. Those for y are 4 times those for x.
const UPSCALE_SMOOTH = 1, DOWNSCALE_SMOOTH = 2, MIPMAP_SMOOTH = 4, REPEAT = 8, MIRRORED = 16, ANISOTROPY = 128
const MAX_ANISOTROPY = 16

// Nodes for a single f32.
const single = value => ({ ...tree(F32, [], [0x43, ...scalarBytes(F32, value)]), fixed: 2 })
const fs = op => (a, b) => tree(F32, b ? [a, b] : [a], [op])
const addS = fs(FS_ADD), subS = fs(FS_SUB), mulS = fs(FS_MUL), divS = fs(FS_DIV), minS = fs(FS_MIN), maxS = fs(FS_MAX)
const truncate = x => tree(I32, [x], I32_TRUNC)
const and32 = (a, b) => node(I32_AND, a, b), bit = (x, b) => and32(x, address(b))
const add4 = both(I_ADD), least4 = both(I_MIN_S), most4 = both(I_MAX_S)
const toFloat = unary(CONVERT_S), floored = unary(F_FLOOR)
const all = (n, k) => shuffle(n, [k, k, k, k])
const fract = x => sub(x = share(x), floored(x))
const lerp = (a, b, t) => isConst(a) ? a : add(a = share(a), mul(sub(b, a), t))
// log2 of a positive f32. The error is below 1e-5, and 0 for powers of 2.
const log2 = x => {
  const bits = toTemp(scalar(I32, I32_BITS, x))
  const t = toTemp(subS(scalar(F32, FS_BITS, node(I32_OR, bit(bits, 0x7fffff), address(0x3f800000))), single(1)))
  const p = [-.033822046, .1444711, -.30163801, .46865888, -.72035877, 1.4426815].map(single).reduce((p, c) => addS(mulS(p, t), c))
  return addS(scalar(F32, FS_CONVERT, node(I32_SUB, node(I32_SHR_U, bits, address(23)), address(127))), mulS(p, t))
}

const when = (test, f) => {
  emit(test)
  open(IF)
  f()
  close()
}
// Runs `a` or `b`, which return nodes, depending on an i32. Returns the values in temporaries.
const either = (test, a, b) => {
  emit(test)
  open(IF)
  const results = a().map(toTemp)
  code.push(ELSE)
  b().map((n, i) => setLocal(results[i].index, n))
  close()
  return results
}
const invoke = (f, args) => {
  args.map(emit)
  code.push(CALL, f)
  return popResults(f)
}
// A function of the module with a key, generated if it does not exist.
const shared = (key, wasmParams, wasmResults, body) => {
  if (!functions.has(key)) functions.set(key, generate({ wasmParams, wasmResults, full: true }, body))
  return functions.get(key)
}

// Whether the options apply to a format.
const isFilterable = ({ parts }) => !isInteger(parts[0]) && parts[0].channel != 'd'
const texelTypes = format => fill(4, () => isInteger(format.parts[0]) ? IX4 : FX4)

// The 4 bytes at each of the lanes of `at`, or less, then the next ones up to the size of a pixel.
const gather = (at, bpp) => {
  if (bpp < 8) return [toTemp(LANES.reduce((v, k) => tree(IX4, [lane(at, k), v], [0xfd, bpp > 2 ? 0x56 : 0x53 + bpp, 0, 0, k * 4 / bpp]), int(0)))]
  const pick = (a, b, words) => toTemp(shuffle2(a, b, words.flatMap(w => [0, 1, 2, 3].map(i => w * 4 + i))))
  if (bpp == 8) {
    const [a, b] = [0, 2].map(k => toTemp(tree(IX4, [lane(at, k + 1), tree(IX4, [lane(at, k)], [0xfd, 0x5d, 0, 0])], [0xfd, 0x57, 0, 0, 1])))
    return [pick(a, b, [0, 2, 4, 6]), pick(a, b, [1, 3, 5, 7])]
  }
  const pixels = LANES.map(k => toTemp(loadChunk(lane(at, k), 16, 0)))
  const [a, b, c, d] = [[0, 4, 1, 5], [2, 6, 3, 7]].flatMap(w => [0, 2].map(k => pick(pixels[k], pixels[k + 1], w)))
  return [pick(a, b, [0, 1, 4, 5]), pick(a, b, [2, 3, 6, 7]), pick(c, d, [0, 1, 4, 5]), pick(c, d, [2, 3, 6, 7])]
}
// The channels of pixels from gather(). Those that a format does not have are 0, or 1 for alpha.
const unpackTexel = ({ parts }, words, raw) => fill(4, c => {
  const part = parts.find(p => p.channel == c || p.channel == 'd' && !c), { offset, size, at } = part || {}
  if (!part) return isInteger(parts[0]) ? int(c == 3) : float(c == 3)
  const word = words[offset >> 2], bytes = at != null || size > 3 ? word : mask(shr(word, offset % 4 * 8), 2 ** (size * 8) - 1)
  return raw && part.kind == 'unorm' ? node(CONVERT_U, at != null ? mask(shr(word, at), 2 ** part.bits - 1) : bytes) : decode(part, bytes)
})

// A level of a texture, at one layer per lane or 0: the last column and row, the size as floats, and read(x, y), which
// returns the 4 channels.
const levelOf = (format, tex, level, layer) => {
  const extent = toTemp(most4(tree(IX4, [tree(IX4, [tex], [0xfd, 0x0a, 0, WIDTH]), level], opcode(I_SHR_U)), int(1)))
  const size = [0, 1].map(k => toTemp(all(extent, k)))
  const [stride, rows] = size.map(n => mask(add4(n, int(1)), -2)).map((n, k) => k ? n : toTemp(n))
  const base = toTemp(splat(fetch(I32, node(I32_ADD, tex, node(I32_SHL, level, address(2))), MIP)))
  const first = layer && toTemp(node(I_MUL, layer, node(I_MUL, stride, rows)))
  return {
    last: size.map(n => toTemp(add4(n, int(-1)))), size: size.map(n => toTemp(toFloat(n))),
    read: (x, y, raw) => {
      y = share(y)
      let pixel = add4(add4(node(I_MUL, mask(y, -2), stride), mask(y, 1)), shl(x, 1))
      if (first) pixel = add4(pixel, first)
      return unpackTexel(format, gather(toTemp(add4(base, shl(pixel, Math.log2(format.bpp)))), format.bpp), raw)
    }
  }
}

// Function that samples one level, with or without linear filtering:
// (texture, level, linear, u, v, layer if `array`, texel offsets if `offset`) -> 4 channels
const levelSampler = (name, format, array, offset) =>
  shared(`level ${name} ${array} ${offset}`, [I32, I32, I32, FX4, FX4, ...array ? [IX4] : [], ...offset ? [IX4, IX4] : []], texelTypes(format), () => {
    const tex = local(0), layer = array && local(5), options = toTemp(fetch(I32, tex, OPTIONS))
    const { last, size, read } = levelOf(format, tex, local(1), layer)
    // Coordinates in texels, after wrapping: from 0 to the size.
    const coords = [3, 4].map((p, k) => {
      const u = offset ? toTemp(add(local(p), div(toFloat(local(5 + !!array + k)), size[k]))) : local(p), o = k * 2
      const [wrapped] = either(bit(options, (REPEAT | MIRRORED) << o),
        () => either(bit(options, REPEAT << o), () => [fract(u)], () => [sub(float(1), abs(sub(mul(fract(mul(u, float(.5))), float(2)), float(1))))]),
        () => [clamp(u, float(0), float(1))])
      return toTemp(mul(wrapped, size[k]))
    })
    if (isFilterable(format)) when(local(2), () => {
      const weights = [], [x, y] = coords.map((c, k) => {
        const from = toTemp(sub(c, float(.5))), whole = toTemp(floored(from)), i = toTemp(node(TRUNC_S, whole)), next = toTemp(add4(i, int(1)))
        weights.push(toTemp(sub(from, whole)))
        // Texels beyond an edge are the ones on the other side if repeating, otherwise those on the edge.
        const repeat = toTemp(splat(node(I32_SUB, address(0), and32(node(I32_SHR_U, options, address(3 + 2 * k)), address(1)))))
        return [toTemp(select(node(I_LT_S, i, int(0)), and(last[k], repeat), i)), toTemp(select(node(I_GT_S, next, last[k]), node(ANDNOT, last[k], repeat), next))]
      })
      const [top, bottom] = y.map(y => {
        const [left, right] = x.map(x => read(x, y, true))
        return left.map((n, c) => isConst(n) ? n : toTemp(lerp(n, right[c], weights[0])))
      })
      // Unorm channels are still integers: scaled once, not for each texel
      leave(top.map((n, c) => {
        const part = format.parts.find(p => p.channel == c), mixed = lerp(n, bottom[c], weights[1])
        return part?.kind == 'unorm' ? mul(mixed, float(1 / (2 ** (part.bits ?? part.size * 8) - 1))) : mixed
      }))
    })
    leave(read(...coords.map((c, k) => toTemp(least4(node(TRUNC_S, c), last[k])))))
  })

// Runs f(scalars) for the lanes in the mask that have the same `keys`, until all have run. `f` gets the keys of those lanes
// and returns nodes for all lanes. Usually all keys are the same, so it runs once.
const perKey = (keys, types, f) => {
  if (!keys.length) return f([])
  const results = types.map(t => variable(constant(t, 0))), remaining = variable(lanes())
  const out = open(BLOCK), top = open(LOOP)
  emit(node(I32_EQZ, tree(I32, [remaining], opcode(ANY_TRUE))))
  branch(BR_IF, out)
  const first = toTemp(node(I32_MUL, node(I32_CTZ, tree(I32, [remaining], opcode(I_BITMASK))), address(0x04040404)))
  const bytes = toTemp(add4(splat(first), int(0x03020100)))
  const chosen = keys.map(k => toTemp(tree(k.type, [k, bytes], [0xfd, SWIZZLE])))
  const same = toTemp(keys.reduce((n, k, i) => and(n, node(I_EQ, toBits(k), toBits(chosen[i]))), remaining))
  f(chosen.map(k => toTemp(lane(k, 0)))).map((n, i) => setLocal(results[i].index, select(same, n, results[i])))
  setLocal(remaining.index, node(ANDNOT, remaining, same))
  branch(BR, top)
  close()
  close()
  return results
}

// Function for a texture function: (mask, texture, then the parameters of sampling()) -> 4 channels, or the size.
// `name` is the format, or null if there is no texture, which gives (0, 0, 0, 1).
const sampler = ({ kind, array, offset, bias, key, wasmParams, wasmResults }, name) => {
  const format = name && pixelFormat(name), filterable = format && isFilterable(format), isFetch = kind == 'Fetch'
  const sampleLevel = format && !isFetch && kind != 'Size' && levelSampler(name, format, array, offset)
  return shared(`${key} ${name}`, wasmParams, wasmResults, () => {
    if (!format) return leave(wasmResults.map((t, c) => constant(t, +(c == 3 && kind != 'Size'))))
    const tex = local(1)
    let next = 2
    const take = n => fill(n, () => local(next++))
    if (kind == 'Size') {
      const [lod] = take(1), size = k => splat(fetch(I32, tex, WIDTH + 4 * k))
      const shrink = k => most4(tree(IX4, [size(k), lod], [CALL, shifter(I32_SHR_U)], 20), int(1))
      return leave([shrink(0), shrink(1), ...array ? [size(2)] : []])
    }
    const coords = take(2), [given] = take(+array), lastLayer = () => splat(node(I32_SUB, fetch(I32, tex, LAYERS), address(1)))
    const layer = array && toTemp(least4(most4(isFetch ? given : node(TRUNC_S, node(F_NEAREST, given)), int(0)), lastLayer()))
    const keys = take(kind == 'Grad' ? 4 : kind || bias ? 1 : 0), offsets = take(offset && !isFetch ? 2 : 0)
    const mips = toTemp(fetch(I32, tex, MIPS)), lastLevel = () => node(I32_SUB, mips, address(1))
    if (isFetch) {
      const level = toTemp(node(I_MIN_U, keys[0], splat(lastLevel())))
      return leave(perKey([level], wasmResults, ([level]) => {
        const { last, read } = levelOf(format, tex, level, layer)
        return read(...coords.map((x, k) => toTemp(least4(most4(x, int(0)), last[k]))))
      }))
    }
    const sample = (level, linear, [u, v]) => invoke(sampleLevel, [tex, level, linear, u, v, ...array ? [layer] : [], ...offsets])
    if (!filterable) return leave(sample(address(0), address(0), coords))

    const options = toTemp(fetch(I32, tex, OPTIONS))
    leave(perKey(keys, wasmResults, keys => {
      // Filter, level and weight of the next level, and samples along the axis `major`, in texture coordinates.
      const linear = variable(bit(options, UPSCALE_SMOOTH)), level = variable(address(0)), weight = variable(single(0))
      const samples = variable(address(1)), major = variable(float(0))
      const isLod = kind == 'Lod'
      // The level of detail does not matter without mipmaps if both filters are the same.
      const differ = bit(node(I32_XOR, options, node(I32_SHR_U, options, address(1))), 1)
      when([node(I32_GT_S, mips, address(1)), ...isLod ? [] : [bit(options, ANISOTROPY)]].reduce((a, b) => node(I32_OR, a, b), differ), () => {
        let lod = keys[0]
        if (!isLod) {
          // du/dx, dv/dx, du/dy, dv/dy for the quad.
          const corner = lanes => fromBits(shuffle2(...coords, lanes.flatMap(k => [0, 1, 2, 3].map(b => k * 4 + b))))
          const slopes = toTemp(kind ? keys.reduce((v, k, i) => i ? tree(FX4, [v, k], [0xfd, F_REPLACE, i]) : v, splat(keys[0])) : sub(corner([2, 6, 1, 5]), corner([0, 4, 0, 4])))
          const texels = toTemp(mul(slopes, toFloat(tree(IX4, [tex], [0xfd, 0x0a, 0, WIDTH])))), squares = toTemp(mul(texels, texels))
          const sums = toTemp(add(squares, shuffle(squares, [1, 0, 3, 2])))
          const x = toTemp(lane(sums, 0)), y = toTemp(lane(sums, 2)), large = variable(maxS(x, y))
          when(bit(options, ANISOTROPY), () => {
            // As many samples as the footprint is longer than wide, unless it is just by a rounding error.
            const n = toTemp(minS(scalar(F32, FS_CEIL, subS(scalar(F32, FS_SQRT, divS(large, maxS(minS(x, y), single(1)))), single(.05))), single(MAX_ANISOTROPY)))
            when(scalar(I32, FS_GT, n, single(1)), () => {
              setLocal(samples.index, truncate(n))
              setLocal(large.index, divS(large, mulS(n, n)))
              setLocal(major.index, tree(FX4, [shuffle(slopes, [0, 1, 0, 1]), shuffle(slopes, [2, 3, 2, 3]), splat(node(I32_SUB, address(0), scalar(I32, FS_GT, x, y)))], opcode(BITSELECT)))
            })
          })
          lod = mulS(log2(large), single(.5))
          if (bias) lod = addS(lod, keys[0])
        }
        lod = toTemp(minS(maxS(lod, fetch(F32, tex, MIN_LOD)), fetch(F32, tex, MAX_LOD)))
        when(scalar(I32, FS_GT, lod, single(0)), () => {
          setLocal(linear.index, bit(options, DOWNSCALE_SMOOTH))
          when(node(I32_GT_S, mips, address(1)), () => {
            const last = toTemp(scalar(F32, FS_CONVERT, lastLevel()))
            const [l, w] = either(bit(options, MIPMAP_SMOOTH), () => {
              const l = toTemp(minS(lod, last)), whole = toTemp(truncate(l))
              return [whole, subS(l, scalar(F32, FS_CONVERT, whole))]
            }, () => [truncate(minS(subS(scalar(F32, FS_CEIL, addS(lod, single(.5))), single(1)), last)), single(0)])
            setLocal(level.index, l)
            setLocal(weight.index, w)
          })
        })
      })

      const sampleAt = at => {
        const results = sample(level, linear, at).map(variable)
        when(scalar(I32, FS_GT, weight, single(0)), () => {
          const w = toTemp(splat(weight))
          sample(node(I32_ADD, level, address(1)), linear, at).map((n, c) => setLocal(results[c].index, lerp(results[c], n, w)))
        })
        return results
      }
      return either(node(I32_GT_S, samples, address(1)), () => {
        const sums = wasmResults.map(() => variable(float(0))), i = variable(address(0))
        const scale = toTemp(divS(single(1), scalar(F32, FS_CONVERT, samples))), top = open(LOOP)
        const along = toTemp(mul(major, splat(subS(mulS(addS(scalar(F32, FS_CONVERT, i), single(.5)), scale), single(.5)))))
        sampleAt(coords.map((c, k) => toTemp(add(c, all(along, k))))).map((n, c) => setLocal(sums[c].index, add(sums[c], n)))
        setLocal(i.index, node(I32_ADD, i, address(1)))
        emit(node(I32_LT_U, i, samples))
        branch(BR_IF, top)
        close()
        return sums.map(n => mul(n, splat(scale)))
      }, () => sampleAt(coords))
    }))
  })
}

// The intrinsic for a texture function that is built in. Others, for 3D, cube and shadow samplers, are imports.
// Calls have the parameters u, v, the layer of an array, then those that decide on the level (the level of detail, 4
// derivatives or a bias), then the offset in texels.
const sampling = fn => {
  const type = fn.params[0]?.type
  if (!/^2D(Array)?$/.test(type?.dim) || type.shadow) return
  const match = /^(?:texture(Size)?(Proj)?(Lod|Grad)?|texel(Fetch))(Offset)?$/.exec(fn.name)
  return match && (([[tex], at, ...rest], { base }, types, args) => {
    const kind = match[1] || match[3] || match[4] || '', array = type.dim != '2D', offset = !!match[5]
    if (match[2]) {
      const w = share(at.at(-1))
      at = at.slice(0, 2).map(x => div(x, w))
    }
    const keys = kind == 'Grad' ? [...rest.shift(), ...rest.shift()] : kind && kind != 'Size' ? rest.shift() : []
    let offsets = offset ? rest.shift() : []
    const bias = !!rest.length
    if (kind == 'Fetch' && offset) {
      at = at.map((x, i) => offsets[i] ? add4(x, offsets[i]) : x)
      offsets = []
    }
    const nodes = [...at, ...keys, ...rest.flat(), ...offsets]
    // Where the sampler is, if it is known: at an offset of the static memory, or else in a parameter.
    const p = isLocation(args[0]) && place(args[0]), key = [kind, array, offset, bias, base, type.name].join()
    if (STRICT && p.base) error('Samplers in arrays need a constant index')
    const from = p.uniform ? p.offset : null, site = `${key} ${from}`
    if (!samplings.has(site)) samplings.set(site, {
      kind, array, offset, bias, key, type, from,
      wasmParams: [IX4, I32, ...nodes.map(n => n.type)], wasmResults: fill(kind == 'Size' ? 2 + array : 4, () => kind != 'Size' && base == 'float' ? FX4 : IX4)
    })
    return invoke(samplings.get(site), [lanes(), lane(tex, 0), ...nodes])
  })
}

// Generates the functions that texture functions call. `textures` has the pixel format of each sampler by the name of its
// uniform, or an array of them if it has several (in the order of their scalars). null is for a sampler without a texture.
const linkTextures = (layout, textures = {}) => {
  if (!samplings.size) return
  const samplersIn = (type, at) => type.of ? fill(type.size, i => samplersIn(type.of, at + i * count(type.of) * 4)).flat()
    : type.fields ? type.fields.flatMap(f => [samplersIn(f.type, at), at += count(f.type) * 4][0])
    : type.dim ? [{ type, at }] : []
  const bound = layout.filter(g => [...used].some(v => v.name == g.name)).flatMap(g => samplersIn(g.type, g.offset).map((s, i) => {
    const given = textures[g.name], name = Array.isArray(given) ? given[i] : given
    return { ...s, uniform: g.name, name }
  }))
  for (const site of samplings.values()) {
    const { type, from, wasmParams, wasmResults } = site, formats = new Map
    for (const { uniform, name, at, type: t } of bound) if (from != null ? at == from : t.name == type.name) {
      if (STRICT) {
        if (name === undefined) error(`No format for the sampler '${uniform}'`)
        const { kind, channel } = name ? pixelFormat(name).parts[0] : {}
        if (name && (channel == 's' || (type.base == 'float' ? /int/.test(kind) : kind != type.base.replace(/^int/, 'sint')))) error(`A ${type.name} cannot read the format '${name}' of '${uniform}'`)
      }
      formats.set(name, [...formats.get(name) || [], at])
    }
    const names = formats.size ? [...formats.keys()] : [null], targets = names.map(name => sampler(site, name))
    // A sampler that is a parameter may have any of the formats. They are told apart by the address of their texture.
    site.target = targets.length < 2 ? targets[0] : shared(`any ${site.key}`, wasmParams, wasmResults, () => {
      const go = target => {
        wasmParams.map((_, i) => emit(local(i)))
        code.push(CALL, target, RETURN)
      }
      targets.map((target, i) => i == targets.length - 1 ? go(target)
        : when(formats.get(names[i]).map(at => node(I32_EQ, local(1), fetch(I32, scratch(), at))).reduce((a, b) => node(I32_OR, a, b)), () => go(target)))
    })
  }
}

// ---- Pipelines, continued ----

// Parts of a packed pixel are written together, with the old bits of the other channels.
const packedWrite = ({ bpp, parts }, loaded, writes) => {
  const kept = parts.filter(p => !writes.some(w => w.part == p)).reduce((n, p) => n | 2 ** p.bits - 1 << p.at, 0)
  return { ...writes[0], value: share(or(writes.map(w => w.value).reduce(or), mask(fromBytes(bpp, loaded, parts[0]), kept))) }
}

// Comparisons, for floats and for ints.
const COMPARE = {
  less: [F_LT, I_LT_S], equal: [F_EQ, I_EQ], 'less-equal': [F_LE, I_LE_S], greater: [F_GT, I_GT_S],
  'not-equal': [F_NE, I_NE], 'greater-equal': [F_GE, I_GE_S]
}
const compare = (name = 'always', a, b, integer) => name == 'always' ? int(-1) : name == 'never' ? int(0)
  : STRICT && !COMPARE[name] ? error(`Unknown compare function '${name}'`) : node(COMPARE[name][+!!integer], a, b)
// GPUBlendState, with shared src. dst(c) returns channel c of the destination, shared, and is only called for channels
// that are used. Factors that are 0 or 1 cost nothing: a term times 0 is dropped, as GPUs do, even if it is NaN.
const blendValues = (state, src, dst, constant) => fill(4, c => {
  const { operation = 'add', srcFactor = 'one', dstFactor = 'zero' } = (c < 3 ? state.color : state.alpha) || {}
  const is = (n, v) => isConst(n) && n.value == v
  const factor = name => {
    const [, inverse, what] = /^(one-minus-)?(.*)$/.exec(name)
    const x = what == 'zero' ? float(0) : what == 'one' ? float(1) : what == 'src' ? src[c] : what == 'src-alpha' ? src[3]
      : what == 'dst' ? dst(c) : what == 'dst-alpha' ? dst(3) : what == 'constant' ? float(constant[c])
      : what == 'src-alpha-saturated' ? c < 3 ? least(src[3], sub(float(1), dst(3))) : float(1)
      : error(`Unknown blend factor '${name}'`)
    return !inverse ? x : isConst(x) ? float(1 - x.value) : sub(float(1), x)
  }
  if (operation == 'min' || operation == 'max') return (operation == 'min' ? least : most)(src[c], dst(c))
  // null for a term that is 0.
  const term = (name, value) => {
    const f = factor(name)
    return is(f, 0) ? null : is(f, 1) ? value() : mul(value(), f)
  }
  const s = term(srcFactor, () => src[c]), d = term(dstFactor, () => dst(c))
  const zero = float(0)
  return operation == 'add' ? s && d ? add(s, d) : s || d || zero
    : operation == 'subtract' ? d ? s ? sub(s, d) : neg(d) : s || zero
    : operation == 'reverse-subtract' ? s ? d ? sub(d, s) : neg(s) : d || zero
    : error(`Unknown blend operation '${operation}'`)
})

// Generates the function gm_pipeline, with the entry of the shader and the reset of globals inline: globals that only
// these use become locals, if they are not set by the host, and so do invariant expressions of the entry.
const generatePipeline = ({ layout, main, hoists, inline, shared }, config) => {
  const {
    perspective = false, inputs = {}, uniforms = {}, targets = [], blendConstant = [0, 0, 0, 0],
    depthScale = 1e-19, frontFacing = true
  } = config
  const { fn: entry, discards } = main
  const find = name => [...globals].find(([, v]) => v.name == name)
  const placeOf = name => places.get(find(name)?.[0])
  const late = places.has('gl_FragDepth') && written.has('gl_FragDepth')
  const newLocals = type => inLocals(type, flat(type).map(b => allocate(wasmType(b))))

  const f = generate({ wasmParams: [I32, I32, I32], wasmResults: [], full: true, fn: entry }, () => {
    const tile = local(0), mask = local(1), frag = local(2)
    MASK = allocate(IX4)
    setLocal(MASK, int(-1))
    // Inputs that the pipeline sets: the listed ones, and the built-ins below. Others keep what is in the static memory.
    for (const [key, v] of globals) if (places.get(key)?.memory && !isUniform(v) && !v.quals.inout && !shared.has(key)
      && count(v.type) <= (dynamic.has(key) ? MAX_DYNAMIC : MAX_LOCALS)
      && (!v.quals.in || (v.builtin ? /^gl_(FragCoord|FrontFacing|PointCoord)$/.test(v.name) : v.name in inputs)))
      places.set(key, newLocals(v.type))
    // Uniforms are copied to the static memory, from the sprite's record or the draw's bindings.
    const sprite = toTemp(fetch(I32, frag, 0)), bindings = toTemp(fetch(I32, frag, 4))
    for (const name in uniforms) {
      const { sprite: s, bindings: b } = uniforms[name], g = layout.find(g => g.name == name && g.lanes < 4)
      if (!g) continue  // not used
      // Small ones, which are nearly all of them, without memory.copy: it's a call
      const bytes = count(g.type) * 4, from = node(I32_ADD, s != null ? sprite : bindings, address(s ?? b))
      if (bytes > 256) {
        ;[inScratch(g.offset), from, address(bytes)].map(emit)
        code.push(0xfc, 10, 0, 0)
      } else {
        const source = toTemp(from)
        for (let at = 0; at < bytes; at += 16) storeChunk(inScratch(g.offset), min(16, bytes - at), at, loadChunk(source, min(16, bytes - at), at))
      }
    }

    // Planes: [v, dx, dy], each in all lanes.
    const planes = toTemp(fetch(I32, frag, 28))
    const plane = (at, offset) => [0, 4, 8].map(o => toTemp(splat(fetch(F32, at, offset + o))))
    const invW = plane(frag, 8), varying = []
    for (const name in inputs) {
      const g = find(name), given = inputs[name], { plane: first, flat: isFlat } = typeof given == 'number' ? { plane: given } : given
      if (!g?.[1].quals.in) continue
      const [key, v] = g, p = places.get(key)
      flat(v.type).map((base, i) => {
        const offset = (first + i) * 12
        // The raw bits of the provoking vertex.
        if (isFlat || v.quals.flat || base != 'float') p.cell(i).set(splat(fetch(I32, planes, offset)))
        else varying.push({ cell: p.cell(i), plane: plane(planes, offset), divide: perspective })
      })
    }
    const coord = placeOf('gl_FragCoord'), fragDepth = placeOf('gl_FragDepth')
    if (coord) {
      const origin = offset => toTemp(add(splat(scalar(F32, F32_CONVERT_U, fetch(I32, tile, offset))), float(.5)))
      varying.push({ cell: coord.cell(0), plane: [origin(0), float(1), float(0)] }, { cell: coord.cell(1), plane: [origin(4), float(0), float(1)] })
    }
    placeOf('gl_FrontFacing')?.cell(0).set(frontFacing == 'frag' ? node(I_NE, splat(fetch(I32, frag, 40)), int(0)) : int(frontFacing ? -1 : 0))
    const pointCoord = placeOf('gl_PointCoord')
    if (pointCoord) write(pointCoord, [float(.5), float(.5)], true)
    // What depends only on the uniforms and flat inputs, now that they are set.
    const invariant = [...hoists, ...inline.map(e => [e, newLocals(e.type)])]
    for (const [e, p] of invariant) releasing(() => write(p, value(e), true))
    hoisted = new Map(invariant)

    // Targets, with the address of their first pixel, and what they write.
    let ordinal = 0
    const outputs = [...globals].filter(([, v]) => v.quals.out && !v.builtin)
    const slots = targets.map((target, k) => {
      const format = pixelFormat(target.format), isColour = typeof format.parts[0].channel == 'number'
      if (STRICT && format.parts[0].kind == 'shared') error(`Format '${target.format}' cannot be drawn to`)
      const location = isColour && (target.output ?? ordinal++), out = isColour && outputs.find(([, v]) => v.name == location || (v.quals.location ?? 0) == location)
      return {
        ...target, format, isColour, out: out && places.get(out[0]),
        base: toTemp(fetch(I32, tile, 12 + 4 * k)), pix: toTemp(fetch(I32, tile, 44 + 4 * k)), row: toTemp(fetch(I32, tile, 76 + 4 * k))
      }
    })
    const ds = slots.find(s => !s.isColour), parts = ds?.format.parts || []
    const depthPart = parts.find(p => p.channel == 'd'), stencilPart = parts.find(p => p.channel == 's')
    const { depthCompare, depthWriteEnabled } = ds || {}
    const testsDepth = depthPart && (depthCompare != 'always' || depthWriteEnabled)
    // The one-bit stencil state of a draw, read from frag->stencil at run time:
    // bits 0-3 IF_SET, IF_UNSET, UNSET, SET; bits 4-6 the bit. 0 tests and writes nothing.
    let stencilState, stencilBit, stencilFlag
    if (stencilPart) {
      stencilState = toTemp(fetch(I32, frag, 36))
      stencilBit = toTemp(splat(node(I32_SHL, address(1), node(I32_AND, node(I32_SHR_U, stencilState, address(4)), address(7)))))
      const all = toTemp(splat(stencilState))
      stencilFlag = fill(4, i => toTemp(node(I_NE, and(all, int(1 << i)), int(0))))
      stencilFlag.push(toTemp(node(I_NE, and(all, int(12)), int(0))))
    }
    const [ifSet, ifUnset, doUnset, doSet, writesStencil] = stencilFlag || []

    // Each quad row that has coverage, then each quad in it.
    const qy = allocate(I32), row = allocate(I64), qx = allocate(I32), nibble = allocate(I32)
    setLocal(qy, address(0))
    const rows = open(LOOP)
    setLocal(row, fetch(I64, node(I32_ADD, mask, node(I32_SHL, local(qy, 1), address(3))), 0))
    const next = open(BLOCK), quads = open(LOOP)
    emit(scalar(I32, I64_EQZ, local(row, 1)))
    branch(BR_IF, next)
    setLocal(qx, node(I32_SHR_U, scalar(I32, I32_WRAP, scalar(I64, I64_CTZ, local(row, 1))), address(2)))
    const shift4 = () => scalar(I64, I64_EXTEND_U, node(I32_SHL, local(qx, 1), address(2)))
    setLocal(nibble, node(I32_AND, scalar(I32, I32_WRAP, tree(I64, [local(row, 1), shift4()], [I64_SHR_U])), address(15)))
    setLocal(row, tree(I64, [local(row, 1), tree(I64, [scalar(I64, I64_EXTEND_U, local(nibble, 1)), shift4()], [I64_SHL])], [I64_XOR]))

    releasing(() => {
      const covered = toTemp(node(I_NE, and(splat(local(nibble, 1)), vector(IX4, [1, 2, 4, 8])), int(0)))
      const offsets = (q, lanes) => toTemp(add(splat(scalar(F32, F32_CONVERT_U, node(I32_SHL, local(q, 1), address(1)))), vector(FX4, lanes)))
      const px = offsets(qx, [0, 0, 1, 1]), py = offsets(qy, [0, 1, 0, 1])
      const at = ([v, dx, dy]) => add(add(v, mul(dx, px)), mul(dy, py))
      const w = toTemp(at(invW)), depth = toTemp(mul(w, float(depthScale)))
      const rw = varying.some(v => v.divide) && toTemp(div(float(1), w))
      varying.map(({ cell, plane, divide }) => cell.set(divide ? mul(at(plane), rw) : at(plane)))
      coord?.cell(2).set(depth)
      coord?.cell(3).set(w)
      if (late) fragDepth.cell(0).set(depth)
      const addressOf = ({ base, pix, row, format }) => toTemp(tree(I32, [node(I32_ADD, base, node(I32_MUL, node(I32_ADD,
        node(I32_ADD, pix, node(I32_MUL, local(qy, 1), row)), node(I32_SHL, local(qx, 1), address(2))), address(format.bpp))), address(0), base], [SELECT]))
      const load = ({ format: { bpp } }, at) => fill(chunks(bpp), j => toTemp(loadChunk(at, chunkSize(bpp, j), 16 * j)))

      // Depth and stencil tests. They pass if there is no buffer.
      let passed = int(-1), stencilPassed = int(-1), depthPassed = int(-1), dsAt, dsLoaded, oldDepth, oldStencil
      const test = fragment => {
        const absent = toTemp(node(I_EQ, splat(ds.base), int(0)))
        if (stencilPart) {
          // IF_SET fails where the bit is 0, IF_UNSET where it is 1.
          const isSet = toTemp(node(I_NE, and(oldStencil, stencilBit), int(0)))
          stencilPassed = toTemp(or(absent, not(or(node(ANDNOT, ifSet, isSet), and(ifUnset, isSet)))))
        }
        // Converted to the format first, as GL does.
        if (testsDepth) depthPassed = toTemp(or(absent, compare(depthCompare, depthPart.kind == 'unorm' ? decode(depthPart, encode(depthPart, fragment)) : fragment, oldDepth)))
        passed = toTemp(and(stencilPassed, depthPassed))
      }
      if (testsDepth || stencilPart) {
        dsAt = addressOf(ds)
        dsLoaded = load(ds, dsAt)
        oldDepth = depthPart && toTemp(decode(depthPart, fromBytes(ds.format.bpp, dsLoaded, depthPart)))
        oldStencil = stencilPart && toTemp(fromBytes(ds.format.bpp, dsLoaded, stencilPart))
        if (!late) test(depth)
      }

      // The shader, with all lanes for derivatives, if a lane may be written.
      if (discards) {
        emit(int(0))
        code.push(GLOBAL_SET, DISCARDS)
      }
      // The stencil is written on covered lanes that fail the tests too, unless they discard.
      emit(tree(I32, [late ? covered : discards && stencilPart ? and(covered, or(passed, writesStencil)) : and(covered, passed)], opcode(ANY_TRUE)))
      open(IF)
      setLocal(MASK, int(-1))
      initialize()
      entire = true
      kills = exits = 0
      regions.push(inlineExit = open(BLOCK))
      block(entry.body)
      close()
      regions.pop()
      inlineExit = null
      close()
      const alive = discards ? toTemp(node(ANDNOT, covered, tree(IX4, [], [GLOBAL_GET, DISCARDS]))) : covered
      const final = late ? toTemp(read(fragDepth)[0]) : depth
      if (late && dsAt) test(final)
      const lanes = toTemp(and(alive, passed))

      if (dsAt) {
        const writes = []
        if (depthWriteEnabled) writes.push({ part: depthPart, value: share(encode(depthPart, final)), lanes })
        // SET: old | bit, UNSET: old & ~bit, FLIP: old ^ bit.
        if (stencilPart) writes.push({
          part: stencilPart, lanes: toTemp(and(alive, writesStencil)),
          value: share(node(XOR, oldStencil, and(stencilBit, or(node(ANDNOT, doSet, oldStencil), and(doUnset, oldStencil)))))
        })
        if (writes.length) {
          // Only when there is a buffer and something to write.
          emit(depthWriteEnabled || !stencilPart ? ds.base
            : node(I32_AND, node(I32_NE, ds.base, address(0)), node(I32_NE, node(I32_AND, stencilState, address(12)), address(0))))
          open(IF)
          writeQuad(dsAt, ds.format.bpp, dsLoaded, writes)
          close()
        }
      }

      emit(tree(I32, [lanes], opcode(ANY_TRUE)))
      open(IF)
      for (const slot of slots) if (slot.out) releasing(() => {
        const { format, blend, writeMask = 15 } = slot, enabled = format.parts.filter(p => writeMask >> p.channel & 1)
        if (!enabled.length) return
        emit(slot.base)
        open(IF)
        const at = addressOf(slot), loaded = load(slot, at), integer = isInteger(format.parts[0])
        const out = read(slot.out), kind = format.parts[0].kind, packs = isUnorm8(format) && enabled.length == 4
        // Blending needs clamped values. Otherwise packUnorm8() saturates.
        let src = fill(4, c => out[c] ? share(kind == 'unorm' && (blend || !packs) ? clamp(out[c], float(0), float(1)) : kind == 'snorm' ? clamp(out[c], float(-1), float(1)) : out[c])
          : integer ? int(c == 3) : float(c == 3))
        if (blend && !integer) {
          const dst = [], dstOf = c => dst[c] ??= (part => part ? share(decode(part, fromBytes(format.bpp, loaded, part)))
            : float(c == 3))(format.parts.find(p => p.channel == c))
          src = blendValues(blend, src, dstOf, blendConstant)
        }
        if (packs) storeChunk(at, 16, 0, select(lanes, packUnorm8(format, src), loaded[0]))
        else {
          const writes = enabled.map(part => ({ part, value: share(encode(part, src[part.channel])), lanes }))
          writeQuad(at, format.bpp, loaded, format.packed ? [packedWrite(format, loaded, writes)] : writes)
        }
        close()
      })
      close()
    })

    branch(BR, quads)
    close()
    close()
    setLocal(qy, node(I32_ADD, local(qy, 1), address(1)))
    emit(node(I32_LT_U, local(qy, 1), address(16)))
    branch(BR_IF, rows)
    close()
  })
  hoisted = null
  return f
}

// Compiles a fragment shader to a gm_pipeline, as far as it can without the state of a draw. Returns
// link(config), which compiles the rest, then assembles and instantiates the module. `entry` is the function that runs
// for each fragment. link has two properties:
// - scratchSize: the bytes of static memory that each instance needs.
// - globals: as from compile(), with offsets from the static memory.
export const pipeline = (ir, { entry = 'main' } = {}) => {
  const prepared = prepare(ir, [entry], true)
  // The entry is generated with each link, and may need static memory too: as much for any config, as only places
  // that are already reserved change. So a link without config measures it.
  restore(prepared)
  generatePipeline(prepared, {})
  const scratchSize = ceil(memoryEnd / 16) * 16
  // config: see the README. Resolves to { bytes, module, instance, pipeline }, with the function in `pipeline`.
  // link.compile(config) returns only the bytes, at once. It needs no memory or scratch, only `shared`: whether the memory is.
  const compile = config => {
    restore(prepared)
    const run = generatePipeline(prepared, config)
    if (memoryEnd > scratchSize) throw Error('Static memory of a link exceeds scratchSize')
    functions.set(run, run)
    linkTextures(prepared.layout, config.textures)
    return assemble([['pipeline', 0, run]], { shared: !!config.shared })
  }
  const link = async config => {
    const { memory, scratch = 0, env = {} } = config
    const bytes = compile({ ...config, shared: typeof SharedArrayBuffer != 'undefined' && memory.buffer instanceof SharedArrayBuffer })
    const { module, instance } = await WebAssembly.instantiate(bytes,
      { env: { ...env, memory, scratch: new WebAssembly.Global({ value: 'i32' }, scratch) } })
    return { bytes, module, instance, pipeline: instance.exports.pipeline }
  }
  link.compile = compile
  link.scratchSize = scratchSize
  link.invariants = prepared.hoists.size + prepared.inline.length
  link.globals = prepared.layout
  return link
}

// Instantiates the result of compile(). `env` has the functions listed in its `imports`.
// - get(name, lane) returns the scalars of a global as a flat array: those of one lane, or of every lane as four arrays if
//   `lane` is not given and the global has one value per lane.
// - set(name, values, lane) writes them: a number or a flat array for all lanes or the given one, or four arrays, one per
//   lane. For a scalar, four numbers are one per lane too.
// - call(name, ...args) runs an export with the scalars of its parameters, each a number or four numbers, one per lane,
//   and returns the scalars of its results, as four arrays.
export const instantiate = async ({ bytes, globals, exports: entries }, env = {}) => {
  const { instance } = await WebAssembly.instantiate(bytes, { env }), { exports } = instance, { memory } = exports
  // Calls view.get* or view.set* for each scalar of a lane, `step` bytes apart.
  const access = (bases, at, step, values) => {
    const view = new DataView(memory.buffer), result = []
    bases.map((base, i) => {
      const where = at + i * step
      // setInt32 stores the same bits as setUint32.
      if (values) base == 'float' ? view.setFloat32(where, values[i], true) : view.setInt32(where, values[i], true)
      else result.push(base == 'float' ? view.getFloat32(where, true) : base == 'uint' ? view.getUint32(where, true) : view.getInt32(where, true))
    })
    return result
  }
  const each = (lane, f) => lane == null ? LANES.map(f) : f(lane)
  const find = name => {
    const g = globals.find(g => g.name == name)
    if (STRICT && !g) error(`No global '${name}'`)
    return g
  }
  const set = (name, values, lane) => {
    const g = find(name), bases = flat(g.type), perLane = Array.isArray(values?.[0]) || bases.length == 1 && values?.length == 4
    const put = (at, step, v) => {
      v = [v].flat()
      if (STRICT && v.length != bases.length) error(`'${name}' needs ${bases.length} numbers, not ${v.length}`)
      access(bases, at, step, v)
    }
    if (g.lanes < 4) put(g.offset, 4, values)
    else each(lane, k => put(g.offset + k * 4, 16, perLane && lane == null ? values[k] : values))
  }
  const get = (name, lane) => {
    const g = find(name), bases = flat(g.type)
    return g.lanes < 4 ? access(bases, g.offset, 4) : each(lane, k => access(bases, g.offset + k * 4, 16))
  }
  const call = (name, ...args) => {
    const entry = entries.find(e => e.name == name)
    if (STRICT && !entry) error(`No function '${name}'`)
    const { fn, paramsAt, resultsAt } = entry, [params, results] = interfaceOf(fn)
    if (STRICT && args.length != params.length) error(`'${name}' needs ${params.length} numbers, not ${args.length}`)
    for (const k of LANES) access(params, paramsAt + k * 4, 16, args.map(a => Array.isArray(a) ? a[k] : a))
    exports[name]()
    return LANES.map(k => access(results, resultsAt + k * 4, 16))
  }
  return { instance, memory, exports, get, set, call }
}
