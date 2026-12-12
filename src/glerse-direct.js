// glerse-direct: GLSL ES 3.00 -> WebAssembly in one pass, without an IR. The parser calls the gen* functions of
// glerse-direct-wasm.js as it reads the source. It evaluates constant expressions itself, so that those get only
// expressions that are not constant. There are no checks: incorrect programs are undefined behaviour, as in the lax
// build of glerse.js. See README.md.
//
//   import { compile, instantiate, builtins } from 'glerse/direct'
//   const shader = await instantiate(compile(source, builtins.es300Fragment, { exports }), env)
//
// compile() returns the same as compile() in glerse-wasm.js. define() and builtins are as in glerse.js; a function in
// define() with a body is compiled for each shader that uses it.
import {
  PI, abs, floor, hypot, max, min, round, sqrt, fill, FLOAT, INT, count, isOut, capture, releasing, holding, mark, settle,
  genBegin, genEnd, genVar, genRef, genField, genSwizzle, genIndex, genUnary, genBinary, genAssign, genCond, genLogic,
  genConstruct, genCall, genCode, genReturn, genBreak, genContinue, genDiscard, genIf, genLoop, genSwitch, genCase, genSwitchEnd,
  genFunction, genFunctionEnd
} from './glerse-direct-wasm.js'
export { instantiate } from './glerse-direct-wasm.js'

// ---- Build switches: plain constants, so that the minifier removes whatever they disable ----
// SAFE is at the top of glerse-direct-wasm.js.

// Which sets of default built-ins to include in the exported `builtins`.
const BUILTINS = { es300: true, es300Vertex: true, es300Fragment: true }

// As in glerse.js, except that what main() does not use is always left out, and:
// locals: local variables that are never written to after a constant initializer are constants in the module, although
//   expressions that use them are not evaluated here.
// branches: also leaves out the side of a `?:` with a constant condition.
const OPTIMIZATIONS = { locals: false, math: false, branches: false }

// Word/operator table. -1: qualifier, 0: '' (see test()), 1 and up: infix operator precedence.
const P = { __proto__: null }
;`precision const in out inout uniform layout lowp mediump highp flat smooth centroid invariant

,
= += -= *= /= %= &= |= ^= <<= >>=
?
||
^^
&&
|
^
&
== !=
< > <= >=
<< >>
+ -
* / %`.split`\n`.map((line, i) => line.split` `.map(w => P[w] = i - 1))

// Whitespace and comments, then one token. Both always match; at the end of input the token is ''.
const SPACE = /(?:\s+|\\\r?\n|\/\/(?:.*\\\r?\n)*.*|\/\*[^]*?\*\/)*/y
const TOKEN = /[a-z_]\w*|0x[\da-f]+u?|(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?[uf]?|#(?:\\\r?\n|\/\/.*|\/\*[^]*?\*\/|.)*|([+&|^-])\1|(?:<<|>>|[-+*/%&|^<>=!])=?|[^]?/giy

// ---- Types ----

const T = { __proto__: null, void: { kind: 'void', name: 'void' } }
const VECTORS = {}  // by base, then size
const num = (name, base, cols, rows) => {
  const type = T[name] = { kind: 'num', name, base, cols, rows }
  if (cols < 2) (VECTORS[base] ||= [])[rows] = type
  return type
}
const vec = (base, n) => VECTORS[base]?.[n]
const mat = (cols, rows) => T[`mat${cols}x${rows}`]
// Type groups for prototypes in define(), e.g. genType. Members at the same position go together.
const GROUPS = {}
const group = (name, type) => (GROUPS[name] ||= { kind: 'group', types: [] }).types.push(type)
const array = (of, size) => ({ kind: 'array', name: `${of.name}[${size}]`, of, size })

for (const base of ['float', 'int', 'uint', 'bool']) {
  const prefix = base == 'float' ? '' : base[0]
  const gen = `gen${prefix.toUpperCase()}Type`
  group(gen, num(base, base, 1, 1))
  for (const n of [2, 3, 4]) {
    const type = num(prefix + 'vec' + n, base, 1, n)
    group(gen, type)
    group(prefix + 'vec', type)
    if (!prefix) for (const rows of [2, 3, 4])
      group('mat', T[`mat${n}x${rows}`] = num('mat' + (n == rows ? n : n + 'x' + rows), base, n, rows))
  }
  if (base != 'bool') {
    group('gvec4', vec(base, 4))
    for (const dim of ['2D', '3D', 'Cube', '2DArray'])
      for (const shadow of prefix || dim == '3D' ? [''] : ['', 'Shadow']) {
        const name = prefix + 'sampler' + dim + shadow
        T[name] = { kind: 'sampler', name, base, dim, shadow: !!shadow }
        if (!shadow) group('gsampler' + dim, T[name])
      }
  }
}

// Linear algebra rather than component-wise: at least one matrix and no scalar.
const isLinear = (op, l, r) => op == '*' && l.cols * r.cols > 1 && l.rows > 1 && r.rows > 1

const binaryType = (op, l, r, p = P[op]) =>
  p > 9 && p < 12 || p > 3 && p < 7 ? T.bool
  : op == ',' ? r
  : isLinear(op, l, r)
    ? l.cols < 2 ? vec(l.base, r.cols) : r.cols < 2 ? vec(l.base, l.rows) : mat(r.cols, l.rows)
  : l.rows < r.rows ? r : l

// ---- Constant expressions ----
// Values are flat arrays of numbers: vectors, then matrices by column, arrays and structs concatenated; bools are 0 or 1.

const OPERATORS = {
  '+': (a, b) => a + b, '-': (a, b) => a - b, '*': (a, b) => a * b, '/': (a, b) => a / b, '%': (a, b) => a % b,
  // The right shift is arithmetic for int and logical for uint.
  '<<': (a, b) => a << b, '>>': (a, b) => floor(a / 2 ** b), '&': (a, b) => a & b, '|': (a, b) => a | b, '^': (a, b) => a ^ b,
  '<': (a, b) => a < b, '>': (a, b) => a > b, '<=': (a, b) => a <= b, '>=': (a, b) => a >= b,
  '==': (a, b) => a == b, '!=': (a, b) => a != b,
  '&&': (a, b) => a && b, '||': (a, b) => a || b, '^^': (a, b) => !a != !b,
  // Unary operators are called with a = 0, which also covers + and -.
  '!': (a, b) => !b, '~': (a, b) => ~b
}

const clamp = (x, a, b) => min(max(x, a), b)
const even = x => abs(x % 1) == .5 ? 2 * round(x / 2) : round(x)
const dot = (a, b) => {
  let sum = 0
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i]
  return sum
}

// Reinterprets the bits of a float as an int and back.
const toBits = x => (FLOAT[0] = x, INT[0])
const fromBits = x => (INT[0] = x, FLOAT[0])

const toHalf = x => {
  const sign = toBits(x) >>> 16 & 0x8000, exponent = (INT[0] >> 23 & 255) - 127, a = abs(x)
  return sign | (a != a ? 0x7e00 : a >= 65520 ? 0x7c00
    : exponent < -14 ? even(a * 2 ** 24)
    : (exponent + 14 << 10) + even(a * 2 ** (10 - exponent)))
}
const fromHalf = h => {
  const exponent = h >> 10 & 31, m = h & 1023
  return (h >> 15 ? -1 : 1) * (exponent == 31 ? m ? NaN : Infinity : exponent ? 2 ** (exponent - 25) * (1024 + m) : m * 2 ** -24)
}
const pack = f => ([x, y]) => [f(x) & 65535 | f(y) << 16]
const unpack = f => ([u]) => [f(u & 65535), f(u >>> 16)]

// Matrix without one column and row, its determinant, for square matrices.
const minor = (m, column, row) => {
  const n = sqrt(m.length)
  return m.filter((_, i) => floor(i / n) != column && i % n != row)
}
const determinant = m => m.length ? fill(sqrt(m.length), i => (i % 2 ? -1 : 1) * m[i] * determinant(minor(m, 0, i))).reduce((a, b) => a + b) : 1

// Built-in functions applied to each component.
const COMPONENTWISE = {
  radians: x => x * PI / 180, degrees: x => x * 180 / PI,
  atan: (y, x = 1) => Math.atan2(y, x),
  exp2: x => 2 ** x, inversesqrt: x => 1 / sqrt(x),
  fract: x => x - floor(x), roundEven: even, mod: (x, y) => x - y * floor(x / y),
  clamp,
  mix: (x, y, a) => a == 1 ? y : a ? x * (1 - a) + y * a : x,
  step: (edge, x) => x >= edge,
  smoothstep: (a, b, x) => (x = clamp((x - a) / (b - a), 0, 1)) * x * (3 - 2 * x),
  isnan: x => x != x, isinf: x => abs(x) == Infinity,
  floatBitsToInt: toBits, floatBitsToUint: toBits, intBitsToFloat: fromBits, uintBitsToFloat: fromBits,
  matrixCompMult: OPERATORS['*'],
  lessThan: OPERATORS['<'], lessThanEqual: OPERATORS['<='], greaterThan: OPERATORS['>'], greaterThanEqual: OPERATORS['>='],
  equal: OPERATORS['=='], notEqual: OPERATORS['!='], not: x => !x
}
for (const name of 'sin cos tan asin acos sinh cosh tanh asinh acosh atanh pow exp log log2 sqrt abs sign floor trunc round ceil min max'.split` `)
  COMPONENTWISE[name] = Math[name]
// The specification requires derivatives of constants to be 0.
for (const name of ['dFdx', 'dFdy', 'fwidth']) COMPONENTWISE[name] = () => 0

// Built-in functions applied to whole values. The result type is passed after the arguments.
const WHOLE = {
  length: a => [hypot(...a)],
  distance: (a, b) => [hypot(...a.map((x, i) => x - b[i]))],
  dot: (a, b) => [dot(a, b)],
  cross: ([a, b, c], [x, y, z]) => [b * z - y * c, c * x - z * a, a * y - x * b],
  normalize: a => {
    const length = hypot(...a)
    return a.map(x => x / length)
  },
  faceforward: (n, i, reference) => {
    const d = dot(reference, i)
    return n.map(x => d < 0 ? x : -x)
  },
  reflect: (i, n) => {
    const d = 2 * dot(n, i)
    return i.map((x, k) => x - d * n[k])
  },
  refract: (i, n, [eta]) => {
    const d = dot(n, i), k = 1 - eta * eta * (1 - d * d)
    return i.map((x, j) => k < 0 ? 0 : eta * x - (eta * d + sqrt(k)) * n[j])
  },
  outerProduct: (c, r) => r.flatMap(y => c.map(x => x * y)),
  transpose: (m, { cols, rows }) => fill(cols * rows, i => m[i % rows * cols + floor(i / rows)]),
  determinant: m => [determinant(m)],
  inverse: (m, { cols }) => {
    const d = determinant(m)
    return m.map((_, i) => {
      const c = floor(i / cols), r = i % cols
      return ((c + r) % 2 ? -1 : 1) * determinant(minor(m, r, c)) / d
    })
  },
  any: a => [a.some(x => x)], all: a => [a.every(x => x)],
  packSnorm2x16: pack(x => round(clamp(x, -1, 1) * 32767)), unpackSnorm2x16: unpack(x => clamp((x << 16 >> 16) / 32767, -1, 1)),
  packUnorm2x16: pack(x => round(clamp(x, 0, 1) * 65535)), unpackUnorm2x16: unpack(x => x / 65535),
  packHalf2x16: pack(toHalf), unpackHalf2x16: unpack(fromHalf)
}

// The value of an operation on the values `args`. `x` is the operator, the indices, the offset of a field, the type of
// the first argument of a constructor, or the function.
const fold = (kind, type, args, x) => {
  const [a, b, c] = args, n = count(type), { base, cols, rows } = type
  // min() and max() would give NaN for a third argument that is undefined.
  const each = (f, a, b, c) => fill(n, i => {
    const at = a => a && a[a.length > 1 ? i : 0]
    return c ? f(at(a), at(b), at(c)) : f(at(a), at(b))
  })
  let v
  if (kind == 'unary') v = each(OPERATORS[x], [0], a)
  else if (kind == 'binary') {
    const [op, l, r] = x
    if (P[op] == 10) v = [a.every((x, i) => x == b[i]) == (op == '==')]
    else if (isLinear(op, l, r)) {
      const inner = r.rows, rows = a.length / inner
      v = fill(n, i => {
        let sum = -0  // keeps the sign of a zero
        for (let k = 0; k < inner; k++) sum += a[k * rows + i % rows] * b[floor(i / rows) * inner + k]
        return sum
      })
    }
    else v = each(op == '*' && base != 'float' ? Math.imul : OPERATORS[op], a, b)
  }
  else if (kind == 'construct') {
    const all = [].concat(...args), first = x
    v = all.length > 1 && !(cols > 1 && first.cols > 1) ? base ? all.slice(0, cols * rows) : all
      : !base ? all
      : fill(cols * rows, i => {
        const c = floor(i / rows), r = i % rows
        return all.length < 2 ? cols < 2 || c == r ? all[0] : 0
          : c < first.cols && r < first.rows ? all[c * first.rows + r] : c == r
      })
  }
  else v = WHOLE[x.name] ? WHOLE[x.name](...args, type) : each(COMPONENTWISE[x.name], a, b, c)
  return base ? v.map(x => base == 'float' ? Math.fround(x) : base == 'bool' ? +!!x : base == 'uint' ? x >>> 0 : x | 0) : v
}

// ---- Preprocessor and token stream ----

let src, pos, start, tok
let queue   // pending macro-expanded tokens, last one first; functions are run when reached
let macros, scope, undo
let expanding   // macros currently being expanded
let defining    // true inside define()
let defined     // functions with a body, in source order

const raw = () => {
  // Every loop reads tokens, so failing on the second read past the end is enough for the parser to terminate.
  if (pos > src.length) throw Error()
  let c
  while ((c = src.charCodeAt(pos)) == 32 || c == 10) pos++
  // Only a slash, a backslash, or anything that is not printable ASCII can start more of it.
  if (!(c > 32 && c < 127 && c != 47 && c != 92)) {
    SPACE.lastIndex = pos
    SPACE.test(src)
    pos = SPACE.lastIndex
  }
  TOKEN.lastIndex = start = pos
  TOKEN.test(src)
  const t = src.slice(start, pos = TOKEN.lastIndex)
  if (!t) pos++
  return t
}
const pull = () => queue.length ? queue.pop() : raw()
const tokens = s => s.match(TOKEN).filter(t => t.trim())

// Splits '#name rest', dropping comments and line continuations.
const directive = t => /^#\s*(\w*)\s*(.*)/.exec(t.replace(/\\\r?\n|\/\/.*|\/\*[^]*?\*\//g, ' '))

const test = (name, rest) => {
  if (/def$/.test(name)) return !macros[rest.trim()] == (name == 'ifndef')
  // The '' stops the expression parser; a null scope makes unknown names 0.
  queue = ['', ...tokens(rest.replace(/\bdefined\s*(?:\(\s*(\w+)\s*\)|(\w+))/g, (_, a, b) => macros[a || b] ? 1 : 0)).reverse()]
  const saved = scope
  scope = null
  next()
  const value = expr(0).v
  scope = saved
  queue = []
  return value[0]
}

// Skips to the branch of the current #if to use next, or past its #endif.
const skipGroup = done => {
  for (let depth = 0; ;) {
    const t = tok = raw()
    if (t[0] == '#') {
      const [, name, rest] = directive(t)
      if (/^if/.test(name)) depth++
      else if (name == 'endif') { if (!depth--) return }
      else if (!depth && !done && (name == 'else' || name == 'elif' && test(name, rest))) return
    }
  }
}

const preprocess = () => {
  const [, name, rest] = directive(tok)
  if (name == 'define') {
    const [, id, , params, body] = /^(\w+)(\((.*?)\))?(.*)/.exec(rest)
    macros[id] = { params: params?.split(',').map(s => s.trim()), body: tokens(body) }
  }
  else if (name == 'undef') macros[rest.trim()] = undefined
  else if (/^if/.test(name)) test(name, rest) || skipGroup()
  else if (/^el(se|if)$/.test(name)) skipGroup(1)
}

// Returns false if `tok` is a function-like macro that is not being called.
const expand = m => {
  const args = [[]]
  let t, depth = 0
  if (m.params) {
    while ((t = pull()).call) t()
    if (t != '(') return queue.push(t), false
    while ((t = pull()) !== ')' || depth--) {
      if (t === '(') depth++
      if (t === ',' && !depth) args.push([])
      else args.at(-1).push(t)
    }
  }
  // A macro is off within its own expansion, but not within its arguments.
  const on = () => expanding.delete(m), off = () => expanding.add(m)
  queue.push(on)
  for (let j = m.body.length; j--;) {
    const w = m.body[j], i = m.params ? m.params.indexOf(w) : -1
    if (i < 0) queue.push(w)
    else {
      const a = args[i]
      queue.push(off)
      for (let k = a.length; k--;) queue.push(a[k])
      queue.push(on)
    }
  }
  return off()
}

// Advances `tok` to the next preprocessed token and returns the previous one.
const next = () => {
  const previous = tok
  for (let m; ;) {
    tok = pull()
    if (typeof tok != 'string') tok()
    else if (tok[0] == '#') preprocess()
    else if (tok < '0' || !(m = macros[tok]) || expanding.has(m) || !expand(m)) return previous
  }
}

// ---- Parser ----
// Expressions are { type, v } if constant, otherwise what the gen* functions return.

const skip = t => tok == t && (next(), true)
const eat = () => next()
const word = () => next()

const declare = (name, value) => {
  undo.push(name, scope[name])
  scope[name] = value
}
// Also releases the variables of the block when it ends.
const scoped = f => {
  const mark = undo.length
  holding(f)
  while (undo.length > mark) {
    const old = undo.pop()
    scope[undo.pop()] = old
  }
}

const isType = s => s && s.kind && !s.type
const peek = () => {
  const t = next(), following = tok
  queue.push(tok)
  tok = t
  return following
}

const list = item => {
  const a = []
  eat('(')
  if (!skip(')')) {
    do a.push(item()); while (skip(','))
    eat(')')
  }
  return a
}
// Arguments, with a mark after each for settle().
const args = () => {
  const a = [], marks = []
  eat('(')
  if (!skip(')')) {
    do {
      const e = expr(1)
      a.push(e)
      marks.push(mark(e))
    } while (skip(','))
    eat(')')
  }
  return [a, marks]
}
const paren = () => {
  eat('(')
  const e = expr(0)
  eat(')')
  return e
}

const K = (type, v) => ({ type, v })
const variable = (name, type, quals) => ({ kind: 'var', name, type, quals, init: null, value: null, builtin: defining })
const ref = v => v.quals.const && v.value ? K(v.type, v.value) : genRef(v)
const field = (object, f) => {
  const { fields } = object.type, from = fields.slice(0, fields.indexOf(f)).reduce((n, g) => n + count(g.type), 0)
  return object.v ? K(f.type, object.v.slice(from, from + count(f.type))) : genField(object, f.type, from)
}
const step = (target, op, post) => genAssign(target, op[0], K(T[target.type.base], [1]), post)

const member = object => {
  const { base, size, fields } = object.type
  const name = word()
  if (fields) return field(object, fields.find(f => f.name == name))
  if (size && name == 'length') return eat('('), eat(')'), K(T.int, [size])
  const indices = [...name].map(c => 'xyzwrgbastpq'.indexOf(c) % 4), type = vec(base, name.length)
  return object.v ? K(type, indices.map(i => object.v[i])) : genSwizzle(object, indices, type)
}

// Built-in functions are not declared. Their result type follows from the name and arguments, and their parameters
// are taken from the arguments.
const resultType = (name, args) => {
  const t = args[0].type, is = re => re.test(name)
  return is(/^tex/)
    ? is(/Size$/) ? vec('int', /3D|Array/.test(t.name) ? 3 : 2) : t.shadow ? T.float : vec(t.base, 4)
    : is(/^(length|distance|dot|determinant)$/) ? T.float
    : is(/^a(ny|ll)$/) ? T.bool
    : is(/^(isnan|isinf|less|greater|equal|notE)/) ? vec('bool', t.rows)
    : is(/step$/) ? args.at(-1).type
    : is(/BitsTo/) ? vec(name.split`To`[1].toLowerCase(), t.rows)
    : is(/^pack/) ? T.uint
    : is(/^unpack/) ? T.vec2
    : is(/^transpose$/) ? mat(t.rows, t.cols)
    : is(/^outerP/) ? mat(args[1].type.rows, t.rows)
    : t
}
const inferred = {}
const inferBuiltin = (name, args) => inferred[name + args.map(a => a.type.name)] ||= {
  kind: 'function', name, type: resultType(name, args),
  params: args.map((a, i) => ({ ...variable('', a.type, name == 'modf' && i ? { out: true } : {}), builtin: true })),
  body: null, builtin: true, inferred: true
}

// The value shared by all components of a constant, otherwise NaN.
const uniform = e => e.v && e.v.every(x => x == e.v[0]) ? e.v[0] : NaN

const binary = (op, l, r) => {
  const lt = l.type, rt = r.type, type = binaryType(op, lt, rt)
  if (l.v && r.v) return K(type, fold('binary', type, [l.v, r.v], [op, lt, rt]))
  // Cheaper forms, which can differ in the last bit.
  if (OPTIMIZATIONS.math && type.kind == 'num' && !isLinear(op, lt, rt)) {
    const a = uniform(l), b = uniform(r), neutral = /[*/]/.test(op) ? 1 : /^[+-]$/.test(op) ? 0 : NaN
    if (b == neutral && lt == type) return l
    if (a == neutral && rt == type && /[*+]/.test(op)) return r
    // Only where the reciprocal is well within the range of a float.
    if (op == '/' && type.base == 'float' && rt.rows == 1 && abs(Math.log10(abs(b))) < 30)
      return genBinary('*', type, l, K(T.float, [Math.fround(1 / b)]))
  }
  return genBinary(op, type, l, r)
}

const call = (fn, a) => {
  const { name, type } = fn
  if (fn.inferred) {
    if (a.every(e => e.v) && (WHOLE[name] || COMPONENTWISE[name])) return K(type, fold('call', type, a.map(e => e.v), fn))
    // pow(x, 2.) to pow(x, 5.) become multiplications if x is a variable, field or swizzle.
    const x = a[0], n = OPTIMIZATIONS.math && name == 'pow' && x.p && !x.f && uniform(a[1])
    if (/^[2-5]$/.test(n)) return Array(n - 1).fill(x).reduce((l, r) => genBinary('*', type, l, r), x)
  }
  return genCall(fn, a, type)
}

const primary = () => {
  if (tok == '(') return paren()
  const c = tok.charCodeAt(0)
  if (c > 47 && c < 58 || c == 46 && tok[1]) {  // a digit, or a dot and a digit
    const t = next()
    if (!/^(0x.*|\d+)u?$/i.test(t)) return K(T.float, [Math.fround(parseFloat(t))])
    const int = parseInt(t, /^0\d/.test(t) ? 8 : 0)  // radix 0 detects hex
    return /u$/i.test(t) ? K(T.uint, [int >>> 0]) : K(T.int, [int | 0])
  }
  if (tok == 'true' || tok == 'false') return K(T.bool, [+(next() == 'true')])
  const name = word()
  if (!scope) return K(T.int, [0])
  const s = scope[name]
  if (isType(s)) {
    let type = dims(s)
    const [a, marks] = args()
    if (type.size === 0) type = array(type.of, a.length)
    settle(marks, a)
    return a.every(e => e.v) ? K(type, fold('construct', type, a.map(e => e.v), a[0].type)) : genConstruct(type, a)
  }
  if (tok == '(') {
    const [a, marks] = args(), fn = s && s.find && s.find(f => matches(f.params, a)) || inferBuiltin(name, a)
    settle(marks, a, i => isOut(fn.params[i]))
    return call(fn, a)
  }
  return s.kind == 'var' ? ref(s) : field(ref(s.block), s.f)
}

const unary = () => {
  if (tok == '-' || tok == '+' || tok == '!' || tok == '~' || tok == '++' || tok == '--') {
    const op = next(), arg = unary()
    return op[1] ? step(arg, op, false) : arg.v ? K(arg.type, fold('unary', arg.type, [arg.v], op)) : genUnary(op, arg)
  }
  let e = primary()
  for (;;) {
    if (skip('.')) e = member(e)
    else if (skip('[')) {
      const t = e.type, m = e.p ? null : mark(e), i = expr(0), type = t.of || vec(t.base, t.cols > 1 ? t.rows : 1), n = count(type)
      settle([m], [e])
      e = e.v && i.v ? K(type, e.v.slice(i.v[0] * n, (i.v[0] + 1) * n)) : genIndex(e, i, type)
      eat(']')
    }
    else if (tok == '++' || tok == '--') e = step(e, next(), true)
    else return e
  }
}

// Parses operators binding tighter than `min`: 0 is a full expression, 1 excludes the comma.
const expr = min => {
  let left = unary(), p
  while ((p = P[tok]) > min) {
    const op = next()
    if (p == 1) left = expr(p)
    else if (p == 2) left = genAssign(left, op.slice(0, -1), expr(1))
    else if (p == 3) {
      const then = capture(() => expr(0))
      eat(':')
      const other = capture(() => expr(1)), taken = left.v?.[0] ? then : other
      if (OPTIMIZATIONS.branches && left.v) genCode(taken[0]), left = taken[1]
      else left = genCond(left, then, other)
    }
    else if (p == 4 || p == 6) left = genLogic(op, left, capture(() => expr(p)))
    else {
      const m = mark(left), right = expr(p)
      settle([m], [left])
      left = binary(op, left, right)
    }
  }
  return left
}

const matches = (a, b) => {
  let i = a.length
  if (i != b.length) return false
  while (i--) if (a[i].type.name != b[i].type.name) return false
  return true
}

const dims = type => {
  if (!skip('[')) return type
  const size = tok == ']' ? 0 : expr(0).v[0]
  eat(']')
  return array(type, size)
}

const qualifiers = () => {
  const q = {}
  while (P[tok] < 0) {
    const w = next()
    if (w == 'layout') list(() => {
      const key = next()
      q[key] = skip('=') ? expr(1).v[0] : true
    })
    else q[w] = true
  }
  return q
}

// `block`: this is a uniform block, as opposed to a struct type.
const struct = (name, block = false) => {
  const fields = [], type = { kind: 'struct', name, fields, block, builtin: defining }
  eat('{')
  while (!skip('}')) {
    const quals = qualifiers(), t = typeSpec()
    do fields.push({ name: word(), type: dims(t), quals }); while (skip(','))
    eat(';')
  }
  return type
}

const typeSpec = () => {
  if (skip('struct')) {
    const name = tok == '{' ? '' : word(), type = struct(name)
    declare(name, type)
    return type
  }
  return dims(scope[next()])
}

const param = () => {
  const quals = qualifiers(), type = typeSpec()
  return variable(tok == ',' || tok == ')' ? '' : word(), dims(type), quals)
}

// Compiles the body of a function, at `{`.
const body = fn => scoped(() => {
  for (const p of fn.params) declare(p.name, p)
  genFunction(fn)
  block()
  genFunctionEnd()
})

const func = (name, type) => {
  const params = list(param).filter(p => p.type != T.void)
  const overload = (type, params) => {
    let fn = scope[name] && scope[name].find(f => matches(f.params, params))
    if (!fn) scope[name] = [...scope[name] || [], fn = { kind: 'function', name, type, params, body: null, builtin: defining }]
    return fn
  }
  const generic = [type, ...params.map(p => p.type)].find(t => t.types)
  if (generic) {
    generic.types.map((_, i) => {
      const pick = t => t.types ? t.types[i] : t
      overload(pick(type), params.map(p => ({ ...p, type: pick(p.type) })))
    })
    return eat(';')
  }
  const fn = overload(type, params)
  if (skip(';')) return
  fn.params = params
  if (!defining) return body(fn), defined.push(fn)
  // Kept as source, to compile for each shader that calls it.
  const from = start
  let depth = 0
  do depth += (tok == '{') - (tok == '}'); while (next(), depth)
  fn.text = src.slice(from, start)
  fn.set = { scope, macros }
}

// Parses a variable after its name.
const declarator = (name, type, quals, global) => {
  const v = variable(name, dims(type), quals)
  let init, captured
  if (skip('=')) {
    [captured, init] = global ? capture(() => expr(1)) : [, expr(1)]
    v.init = init
    if (v.type.size === 0) v.type = init.type
    if (global || quals.const) v.value = init.v || null
  }
  declare(name, v)
  if (!defining) genVar(v, init, captured, OPTIMIZATIONS.locals)
  return v
}

const declaration = global => {
  const quals = qualifiers()
  if (skip(';')) return
  let type = scope[tok]
  if (quals.invariant && type && type.quals) {  // invariant gl_Position;
    do {
      const name = word(), v = scope[name]
      // Built-ins are shared between parses, so they are replaced rather than changed.
      if (v.builtin && !defining) declare(name, { ...v, quals: { ...v.quals, ...quals } })
      else Object.assign(v.quals, quals)
    } while (skip(','))
    return eat(';')
  }
  if (!type && tok != 'struct' && quals.uniform) {
    type = struct(word(), true)
    if (tok == ';') {
      const block = variable('', type, quals)
      if (!defining) genVar(block)
      type.fields.map(f => declare(f.name, { kind: 'field', type: f.type, block, f }))
    }
  }
  else type = typeSpec()
  if (skip(';')) return
  do {
    const name = word()
    if (tok == '(' && global) return func(name, type)
    declarator(name, type, quals, global)
  } while (skip(','))
  eat(';')
}

const block = () => {
  eat('{')
  while (!skip('}')) statement()
}
const nested = () => scoped(() => tok == '{' ? block() : statement())

const isDeclaration = () => P[tok] < 0 || tok == 'struct' || isType(scope[tok]) && peek() != '('

// A loop condition, which may declare a variable.
const condition = () => {
  if (!isDeclaration()) return expr(0)
  const quals = qualifiers(), type = typeSpec()
  return ref(declarator(word(), type, quals, false))
}

const statement = () => releasing(() => {
  const kind = tok
  if (kind == '{') nested()
  else if (isDeclaration()) declaration(false)
  else if (skip(';'));
  else if (skip('if')) {
    const test = paren(), other = () => skip('else') && nested()
    // The side that does not run is parsed, but its code is dropped.
    if (OPTIMIZATIONS.branches && test.v) test.v[0] ? (nested(), capture(other)) : (capture(nested), other())
    else genIf(test, nested, other)
  }
  else if (skip('for')) scoped(() => {
    eat('(')
    statement()
    genLoop(false, () => {
      const test = tok == ';' ? null : condition()
      eat(';')
      return test
    }, () => {
      if (tok != ')') expr(0)
      eat(')')
    }, nested)
  })
  else if (skip('while')) scoped(() => genLoop(false, () => {
    eat('(')
    const test = condition()
    eat(')')
    return test
  }, null, nested))
  else if (skip('switch')) scoped(() => {
    const s = genSwitch(paren())
    eat('{')
    while (!skip('}')) {
      const isCase = skip('case')
      if (isCase || skip('default')) {
        genCase(s, isCase ? expr(0).v[0] : null)
        eat(':')
      }
      else statement()
    }
    genSwitchEnd(s)
  })
  else {
    if (skip('do')) genLoop(true, () => (eat('while'), paren()), null, nested)
    else if (skip('return')) genReturn(tok == ';' ? null : expr(0))
    else if (skip('break')) genBreak()
    else if (skip('continue')) genContinue()
    else if (skip('discard')) genDiscard()
    else expr(0)
    eat(';')
  }
})

// Parses `source` on top of the names and macros in `base`.
const run = (source, base, define) => {
  src = source
  pos = start = 0
  queue = []
  undo = []
  expanding = new Set
  defining = define
  defined = []
  macros = { __proto__: base.macros }
  scope = { __proto__: base.scope }
  if (define) Object.assign(scope, GROUPS)
  next()
  while (tok) declaration(true)
  if (define) for (const name in GROUPS) delete scope[name]
}

// Creates a set of built-ins from GLSL declarations, optionally extending another set.
export const define = (source, base = LANGUAGE) => {
  genBegin(new Set)
  run(source, base, true)
  return { scope, macros }
}

// Adds to `names` those of variables that the text may index by a non-constant, for the backend to keep them in memory
// if they are large. Only a guess, which affects speed, not results: `a` for a[i] and a[0].b[i], not for a[2].
const indexedIn = (text, names) => {
  const at = j => text[j] || ''
  for (let k = 0; k = text.indexOf('[', k) + 1;) {
    if (/^\s*(\d\w*\s*)?\]/.test(text.slice(k, k + 24))) continue
    // Back to the variable, past indices and fields.
    for (let j = k - 1; ;) {
      while (/\s/.test(at(--j)));
      if (text[j] == ']') for (let depth = 1; depth && j--;) depth += (text[j] == ']') - (text[j] == '[')
      else {
        const end = j + 1
        while (/\w/.test(at(j))) j--
        const word = text.slice(j + 1, end)
        while (/\s/.test(at(j))) j--
        if (text[j] != '.') {
          if (/^[a-z_]/i.test(word)) names.add(word)
          break
        }
      }
    }
  }
  return names
}

// Compiles a shader to a WebAssembly module. `exports` lists the functions to export, by name or by signature such as
// 'f(vec2,int)'. By default, that is `main`, or every function if there is no `main`. Only what they use is compiled.
export const compile = (source, builtins = LANGUAGE, options) => {
  const names = indexedIn(source, new Set)
  genBegin(names)
  run(source, builtins, false)
  return genEnd(defined, options, fn => {
    src = fn.text
    pos = start = 0
    queue = []
    expanding = new Set
    macros = { __proto__: fn.set.macros }
    scope = { __proto__: fn.set.scope }
    indexedIn(src, names)
    next()
    body(fn)
  })
}

const LANGUAGE = define('', { scope: T, macros: { __proto__: null } })

// ---- GLSL ES 3.00 built-ins: constants and stages ----

const es300Source = () => `#define GL_ES 1
#define GL_FRAGMENT_PRECISION_HIGH 1
#define __VERSION__ 300
struct gl_DepthRangeParameters { highp float near, far, diff; };
uniform gl_DepthRangeParameters gl_DepthRange;
const mediump int gl_MaxVertexAttribs = 16, gl_MaxVertexUniformVectors = 256, gl_MaxVertexOutputVectors = 16,
  gl_MaxFragmentInputVectors = 15, gl_MaxVertexTextureImageUnits = 16, gl_MaxCombinedTextureImageUnits = 32,
  gl_MaxTextureImageUnits = 16, gl_MaxFragmentUniformVectors = 224, gl_MaxDrawBuffers = 4,
  gl_MinProgramTexelOffset = -8, gl_MaxProgramTexelOffset = 7;`

const vertexSource = () => `in highp int gl_VertexID, gl_InstanceID;
out highp vec4 gl_Position;
out highp float gl_PointSize;`

const fragmentSource = () => `in highp vec4 gl_FragCoord;
in bool gl_FrontFacing;
in mediump vec2 gl_PointCoord;
out highp float gl_FragDepth;`

// es300 is shared by all shader stages, the others extend it.
export const builtins = /*#__PURE__*/ (() => {
  const sets = {}
  if (BUILTINS.es300 || BUILTINS.es300Vertex || BUILTINS.es300Fragment) {
    const es300 = define(es300Source())
    if (BUILTINS.es300) sets.es300 = es300
    if (BUILTINS.es300Vertex) sets.es300Vertex = define(vertexSource(), es300)
    if (BUILTINS.es300Fragment) sets.es300Fragment = define(fragmentSource(), es300)
  }
  return sets
})()
