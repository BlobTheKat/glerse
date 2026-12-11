// glerse: GLSL ES 3.00 -> resolved, typed IR. See README.md for the IR.
// Syntax, names and call signatures are checked; other type rules are not.

// ---- Build switches: plain constants, so that the minifier removes whatever they disable ----

// true: incorrect programs throw a SyntaxError saying what is wrong and where.
// false: no checks, for a smaller library. Incorrect or unsupported programs are undefined behaviour:
// they may give a wrong IR or throw anything. Correct programs give the same IR either way.
const STRICT = true

// Which sets of default built-ins to include in the exported `builtins`.
const BUILTINS = { es300: true, es300Vertex: true, es300Fragment: true }

// unused: leave out functions and globals that main() does not use.
// locals: treat local variables that never change as constants.
// math: use cheaper operations, e.g. x * x for pow(x, 2.).
// branches: leave out the side of an `if` that a constant condition rules out.
// Constant expressions are always replaced with their value: backends rely on it.
const OPTIMIZATIONS = { unused: true, locals: false, math: false, branches: false }

// Checks are written as `STRICT && ...` or `STRICT ? ... : ...` directly, never through a variable.

// Word/operator table. -1: qualifier, 0: reserved word, 1 and up: infix operator precedence.
const P = { __proto__: null }
;`precision const in out inout uniform layout lowp mediump highp flat smooth centroid invariant
${STRICT ? 'if else for while do switch case default return break continue discard struct true false' : ''}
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

// Number of scalars in a type.
const components = t => t.of ? t.size * components(t.of)
  : t.fields ? t.fields.reduce((n, f) => n + components(f.type), 0)
  : t.cols * t.rows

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

const { PI, abs, floor, hypot, max, min, round, sqrt } = Math
const clamp = (x, a, b) => min(max(x, a), b)
const fill = (n, f) => {
  const a = []
  for (let i = 0; i <= n - 1; i++) a.push(f(i))  // rounds n down
  return a
}
const even = x => abs(x % 1) == .5 ? 2 * round(x / 2) : round(x)
const dot = (a, b) => {
  let sum = 0
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i]
  return sum
}

// Reinterprets the bits of a float as an int and back.
const FLOAT = new Float32Array(1), INT = new Int32Array(FLOAT.buffer)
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

const construct = (type, args, first) => {
  const all = [].concat(...args), { cols, rows } = type
  return all.length > 1 && !(cols > 1 && first.cols > 1) ? type.base ? all.slice(0, cols * rows) : all
    : !type.base ? all
    : fill(cols * rows, i => {
      const c = floor(i / rows), r = i % rows
      return all.length < 2 ? cols < 2 || c == r ? all[0] : 0
        : c < first.cols && r < first.rows ? all[c * first.rows + r] : c == r
    })
}

// Whether the operands of an expression fit, so that its value can be computed. The parser does not check types, so
// expressions that do not fit are left for backends to report.
const fits = e => {
  const { kind, op, type, left, right, arg, args, test, then } = e
  if (kind == 'binary') {
    const l = left.type, r = right.type, p = P[op], ints = /int/.test(l.base)
    return p == 10 ? l.name == r.name
      : !l.cols || !r.cols ? false
      : p < 7 ? l.name == 'bool' && r.name == 'bool'
      : p == 11 ? l.name == r.name && l.rows * l.cols == 1 && l.base != 'bool'
      : p == 12 ? ints && /int/.test(r.base) && r.cols < 2 && l.cols < 2 && (r.rows < 2 || r.rows == l.rows)
      : l.base == r.base && (ints || p > 12 && op != '%' && l.base != 'bool') && (isLinear(op, l, r) ? (l.cols > 1 ? l.cols : l.rows) == r.rows
        : l.rows * l.cols < 2 || r.rows * r.cols < 2 || l.cols == r.cols && l.rows == r.rows)
  }
  if (kind == 'unary') return op == '!' ? arg.type.name == 'bool' : op == '~' ? /int/.test(arg.type.base) : arg.type.cols && arg.type.base != 'bool'
  if (kind == 'cond') return test.type.name == 'bool' && then.type.name == e.else.type.name
  if (kind != 'construct') return true
  if (!type.cols) return args.length == (type.size || type.fields.length)
  // Components in order, where the last argument may have some left over, or one scalar, or one matrix for a matrix.
  const n = args.reduce((n, a) => n + components(a.type), 0), first = args[0].type
  return args.every(a => a.type.cols) && (n >= type.cols * type.rows && n - components(args.at(-1).type) < type.cols * type.rows
    || !args[1] && (n == 1 || type.cols > 1 && first.cols > 1))
}

// Returns the value of an expression, undefined if it is not a constant expression, or null if it is one but its value
// is not known here: it uses a caller-defined built-in, or its operands do not fit.
const fold = e => {
  const { kind, op, type, fn } = e
  const convert = x => type.base == 'float' ? Math.fround(x) : type.base == 'bool' ? +!!x : type.base == 'uint' ? x >>> 0 : x | 0
  if (kind == 'const') return [].concat(e.value).map(convert)
  if (kind == 'ref') return !(e.ref.quals.const && (e.ref.init || e.ref.builtin))
    ? OPTIMIZATIONS.locals ? known.get(e.ref) : undefined
    : e.ref.value
  if (kind == 'assign' || op == ',' || fn && !fn.builtin) return
  const nodes = e.args || (kind == 'binary' ? [e.left, e.right] : kind == 'cond' ? [e.test, e.then, e.else]
    : kind == 'index' ? [e.object, e.index] : [e.arg || e.object]), args = []
  for (const node of nodes) {
    const v = fold(node)
    if (!v && v !== null) return
    args.push(v)
  }
  // In #if, where scope is null, operators work on ints as in C.
  if (args.includes(null) || STRICT && scope && !fits(e)) return null
  const [a, b, c] = args, n = components(type)
  // min() and max() would give NaN for a third argument that is undefined.
  const each = (f, a, b, c) => fill(n, i => {
    const at = a => a && a[a.length > 1 ? i : 0]
    return c ? f(at(a), at(b), at(c)) : f(at(a), at(b))
  })
  let v
  if (kind == 'unary') v = each(OPERATORS[op], [0], a)
  else if (kind == 'binary') {
    if (P[op] == 10) v = [a.every((x, i) => x == b[i]) == (op == '==')]
    else if (isLinear(op, e.left.type, e.right.type)) {
      const inner = e.right.type.rows, rows = a.length / inner
      v = fill(n, i => {
        let sum = -0  // keeps the sign of a zero
        for (let k = 0; k < inner; k++) sum += a[k * rows + i % rows] * b[floor(i / rows) * inner + k]
        return sum
      })
    }
    else v = each(op == '*' && type.base != 'float' ? Math.imul : OPERATORS[op], a, b)
  }
  else if (kind == 'cond') v = a[0] ? b : c
  else if (kind == 'swizzle') v = e.indices.map(i => a[i])
  else if (kind == 'index') v = a.slice(b[0] * n, (b[0] + 1) * n)
  else if (kind == 'field') {
    const from = components({ fields: e.object.type.fields.slice(0, e.index) })
    v = a.slice(from, from + n)
  }
  else if (kind == 'construct') v = construct(type, args, e.args[0].type)
  // Caller-defined functions may share a name with one of these, but are never evaluated.
  else if (STRICT ? !(LANGUAGE.scope[fn.name] || []).includes(fn) && !/^(dFd[xy]|fwidth)$/.test(fn.name)
    : !Object.values(inferred).includes(fn)) return null
  else v = WHOLE[fn.name] ? WHOLE[fn.name](...args, type) : each(COMPONENTWISE[fn.name], a, b, c)
  return type.base ? v.map(convert) : v
}

// Value of an expression that has to be a constant integer.
const foldInteger = e => {
  const v = fold(e)
  if (STRICT && !(v && e.type.rows == 1 && /int/.test(e.type.base))) fail('Expected a constant integer')
  return v[0]
}

// ---- Preprocessor and token stream ----

let src, pos, start, tok
let queue   // pending macro-expanded tokens, last one first; functions are run when reached
let macros, scope, undo, out
let expanding   // macros currently being expanded
let defining    // true inside define()
let usesOf      // Map of functions and globals to the Set of those they use
let uses        // the Set for the current one
let written     // Set of variables that are assigned to
let known       // Map of other local variables to their constant value

const fail = (message = `Unexpected ${tok ? `'${tok}'` : 'end of input'}`) => {
  const lines = src.slice(0, start).split`\n`
  throw SyntaxError(`${message} at ${lines.length}:${lines.pop().length + 1}`)
}

const raw = () => {
  // Every loop reads tokens, so failing on the second read past the end is enough for the parser to terminate.
  if (!STRICT && pos > src.length) throw Error()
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
  if (!STRICT && !t) pos++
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
  const value = fold(expr(0))
  if (STRICT && (tok || !value)) fail()
  scope = saved
  queue = []
  return value[0]
}

// Skips to the branch of the current #if to use next, or past its #endif.
const skipGroup = done => {
  for (let depth = 0; ;) {
    const t = tok = raw()
    if (STRICT && !t) fail()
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
    const [, id, , params, body] = /^(\w+)(\((.*?)\))?(.*)/.exec(STRICT && !/^\w/.test(rest) ? fail() : rest)
    macros[id] = { params: params?.split(',').map(s => s.trim()), body: tokens(body) }
  }
  else if (name == 'undef') macros[rest.trim()] = undefined
  else if (/^if/.test(name)) test(name, rest) || skipGroup()
  else if (/^el(se|if)$/.test(name)) skipGroup(1)
  else if (STRICT && !/^(endif|extension|pragma|line|version\s*300\s+es\s*$|$)/.test(name + rest)) fail()
}

// Returns false if `tok` is a function-like macro that is not being called.
const expand = m => {
  const args = [[]]
  let t, depth = 0
  if (m.params) {
    while ((t = pull()).call) t()
    if (t != '(') return queue.push(t), false
    while ((t = pull()) !== ')' || depth--) {
      if (STRICT && t === '') fail()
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
      const a = STRICT ? args[i] || fail() : args[i]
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

const skip = t => tok == t && (next(), true)
// Without checks these just advance. Using `next` itself would stop terser from dropping the arguments.
const eat = STRICT ? t => tok == t ? next() : fail() : () => next()
const word = STRICT ? () => {
  const c = tok.charCodeAt(0) | 32  // lower case
  return (c < 97 || c > 122) && tok[0] != '_' || P[tok] <= 0 ? fail() : next()
} : () => next()

const declare = (name, value) => {
  undo.push(name, scope[name])
  scope[name] = value
}
const scoped = f => {
  const mark = undo.length, result = f()
  while (undo.length > mark) {
    const old = undo.pop()
    scope[undo.pop()] = old
  }
  return result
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
    do a.push(item(1)); while (skip(','))
    eat(')')
  }
  return a
}
const paren = () => {
  eat('(')
  const e = expr(0)
  eat(')')
  return e
}

const constant = (type, value) => ({ kind: 'const', type, value })
const variable = (name, type, quals, init = null) => ({ kind: 'var', name, type, quals, init, value: null, builtin: defining })
const fieldOf = (object, f) => ({ kind: 'field', type: f.type, object, name: f.name, index: object.type.fields.indexOf(f) })
const reference = ref => {
  if (OPTIMIZATIONS.unused) uses.add(ref)
  return { kind: 'ref', type: ref.type, ref }
}
const root = e => e.object ? root(e.object) : e.ref
const assign = (target, op, value, post) => {
  if (OPTIMIZATIONS.locals) written.add(root(target))
  return { kind: 'assign', type: target.type, op, target, value, post }
}
const step = (target, op, post) => assign(target, op[0], constant(T[target.type.base], 1), post)

const member = object => {
  const { kind, base, size, fields } = object.type
  const name = word()
  if (fields) {
    const f = fields.find(f => f.name == name)
    return STRICT && !f ? fail(`No field '${name}'`) : fieldOf(object, f)
  }
  if (size && name == 'length') return eat('('), eat(')'), constant(T.int, size)
  const indices = [...name].map(c => 'xyzwrgbastpq'.indexOf(c) % 4)
  if (STRICT && (kind != 'num' || object.type.cols > 1 || !/^([xyzw]{1,4}|[rgba]{1,4}|[stpq]{1,4})$/.test(name)
    || indices.some(i => i >= object.type.rows))) fail(`No field '${name}'`)
  return { kind: 'swizzle', type: vec(base, name.length), object, indices }
}

// Without checks, built-in functions are not declared. Their result type follows from the name and arguments, and
// their parameters are taken from the arguments. This has to agree with the declarations used by the strict build.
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
  body: null, builtin: true
}

// Whether evaluating an expression a second time costs nothing.
const isPlain = e => e.ref || /^(swizzle|field)$/.test(e.kind) && isPlain(e.object)

// The value shared by all components of a constant expression, otherwise NaN.
const uniformValue = e => {
  const v = fold(e)
  return v && v.every(x => x == v[0]) ? v[0] : NaN
}

const cheaper = e => {
  const { kind, type, op, fn, args, left, right } = e
  if (fn && fn.name == 'pow' && isPlain(args[0]) && (STRICT ? LANGUAGE.scope.pow : Object.values(inferred)).includes(fn)) {
    const [x, y] = args, n = uniformValue(y)
    if (/^[2-5]$/.test(n)) return Array(n - 1).fill(x).reduce((left, right) => ({ kind: 'binary', type, op: '*', left, right }), x)
  }
  if (kind == 'binary' && type.kind == 'num' && !isLinear(op, left.type, right.type)) {
    const a = uniformValue(left), b = uniformValue(right)
    const neutral = /[*/]/.test(op) ? 1 : /^[+-]/.test(op) ? 0 : NaN
    if (b == neutral && left.type == type) return left
    if (a == neutral && right.type == type && /[*+]/.test(op)) return right
    // Only where the reciprocal is well within the range of a float.
    if (op == '/' && type.base == 'float' && right.type.rows == 1 && abs(Math.log10(abs(b))) < 30)
      return { ...e, op: '*', right: constant(T.float, Math.fround(1 / b)) }
  }
  return e
}

// An expression of a number type whose value is known becomes a `const` node, also if the value is not finite.
// Operands were simplified before, so only those that are constants can give a value. Chains of `.`, `[]` and
// variables are simplified as a whole, and so are evaluated.
const isConst = e => e.kind == 'const'
const simplify = e => {
  const { kind, type } = e
  const v = kind != 'const' && type.cols && (kind == 'binary' ? isConst(e.left) && isConst(e.right) : kind == 'unary' ? isConst(e.arg)
    : kind == 'cond' ? isConst(e.test) && isConst(e.then) && isConst(e.else) : !e.args || e.args.every(isConst)) && fold(e)
  return v ? constant(type, type.rows * type.cols > 1 ? v : type.base == 'bool' ? !!v[0] : v[0]) : OPTIMIZATIONS.math ? cheaper(e) : e
}

const primary = () => {
  if (tok == '(') return paren()
  const c = tok.charCodeAt(0)
  if (c > 47 && c < 58 || c == 46 && tok[1]) {  // a digit, or a dot and a digit
    const t = next()
    if (!/^(0x.*|\d+)u?$/i.test(t)) return constant(T.float, parseFloat(t))
    const int = parseInt(t, /^0\d/.test(t) ? 8 : 0)  // radix 0 detects hex
    return /u$/i.test(t) ? constant(T.uint, int >>> 0)
      : constant(T.int, int | 0)
  }
  if (tok == 'true' || tok == 'false') return constant(T.bool, next() == 'true')
  const name = word()
  if (!scope) return constant(T.int, 0)
  const s = scope[name]
  if (isType(s)) {
    let type = dims(s)
    const args = list(expr)
    if (STRICT && !args[0]) fail(`No arguments for '${type.name}'`)
    if (type.size === 0) type = array(type.of, args.length)
    return { kind: 'construct', type, args }
  }
  if (tok == '(') {
    const args = list(expr)
    const fn = s && s.find && s.find(f => matches(f.params, args)) || !STRICT && inferBuiltin(name, args)
    if (STRICT && !fn) fail(`Undefined '${name}(${args.map(a => a.type.name).join(', ')})'`)
    if (OPTIMIZATIONS.unused) uses.add(fn)
    if (OPTIMIZATIONS.locals) fn.params.map((p, i) => (p.quals.out || p.quals.inout) && written.add(root(args[i])))
    return { kind: 'call', type: fn.type, fn, args }
  }
  if (STRICT && (!s || s.find)) fail(`Undefined '${name}'`)
  return s.kind == 'var' ? reference(s) : s
}

const unary = () => {
  if (tok == '-' || tok == '+' || tok == '!' || tok == '~' || tok == '++' || tok == '--') {
    const op = next(), arg = unary()
    return op[1] ? step(arg, op, false) : simplify({ kind: 'unary', type: arg.type, op, arg })
  }
  let e = primary()
  for (;;) {
    if (skip('.')) e = member(e)
    else if (skip('[')) {
      const t = e.type, index = expr(0)
      if (STRICT) {
        const i = fold(index)
        if (i && !(i[0] >= 0 && i[0] < (t.size || (t.cols > 1 ? t.cols : t.rows)))) fail(`Index ${i[0]} out of range`)
      }
      e = { kind: 'index', type: t.of || vec(t.base, t.cols > 1 ? t.rows : 1), object: e, index }
      eat(']')
    }
    else if (tok == '++' || tok == '--') e = step(e, next(), true)
    else return simplify(e)
  }
}

// Parses operators binding tighter than `min`: 0 is a full expression, 1 excludes the comma.
const expr = min => {
  let left = unary(), p
  while ((p = P[tok]) > min) {
    const op = next()
    if (p == 2) left = assign(left, op.slice(0, -1), expr(1), false)
    else if (p == 3) {
      const then = expr(0)
      eat(':')
      left = simplify({ kind: 'cond', type: then.type, test: left, then, else: expr(1) })
    }
    else {
      const right = expr(p)
      left = simplify({ kind: 'binary', type: binaryType(op, left.type, right.type), op, left, right })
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
  if (STRICT && type.of) fail('Array of arrays')
  const unsized = tok == ']', size = unsized ? 0 : foldInteger(expr(0))
  if (STRICT && !unsized && !(size > 0)) fail('Invalid array size')
  eat(']')
  return STRICT ? dims(array(type, size)) : array(type, size)  // dims() rejects a second dimension
}

const qualifiers = () => {
  const q = {}
  while (P[tok] < 0) {
    const w = next()
    if (w == 'layout') list(() => {
      const key = next()
      q[key] = skip('=') ? foldInteger(expr(1)) : true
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
  out.structs.push(type)
  return type
}

const typeSpec = () => {
  if (skip('struct')) {
    const name = tok == '{' ? '' : word(), type = struct(name)
    declare(name, type)
    return type
  }
  return STRICT && !isType(scope[tok]) ? fail() : dims(scope[next()])
}

const param = () => {
  const quals = qualifiers(), type = typeSpec()
  return variable(tok == ',' || tok == ')' ? '' : word(), dims(type), quals)
}

// Simplifies statements and expressions again, once it is known which variables never change.
const propagate = x => {
  if (Array.isArray(x)) return x.flatMap(propagate)
  if (!x || typeof x != 'object') return x
  const { kind } = x
  if (OPTIMIZATIONS.branches && (kind == 'if' || kind == 'cond')) {
    const test = x.test = propagate(x.test)
    if (test.kind == 'const') {
      const taken = propagate(test.value ? x.then : x.else)
      return kind == 'cond' ? taken : taken.length ? { kind: 'block', body: taken } : []
    }
  }
  for (const key in x) if (!/^(type|ref|fn|quals)$/.test(key)) x[key] = propagate(x[key])
  if (kind == 'var') {
    const v = x.init && !written.has(x) && fold(x.init)
    if (v) known.set(x, v)
    // All uses of a scalar have been replaced by its value.
    return v && x.type.base && v.length < 2 ? [] : x
  }
  const e = x.type ? simplify(x) : x
  if (OPTIMIZATIONS.unused && (e.ref || e.fn)) uses.add(e.ref || e.fn)
  return e
}

const func = (name, type) => {
  const params = list(param).filter(p => p.type != T.void)
  const existing = scope[name]
  if (STRICT && existing && (!existing.find || existing[0].builtin && !defining)) fail(`Cannot redefine '${name}'`)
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
  if (OPTIMIZATIONS.unused) usesOf.set(fn, uses = new Set)
  scoped(() => {
    params.map(p => declare(p.name, p))
    fn.body = block()
    if (OPTIMIZATIONS.locals) {
      if (OPTIMIZATIONS.unused) usesOf.set(fn, uses = new Set)
      fn.body = propagate(fn.body)
    }
  })
  out.functions.push(fn)
}

// Parses a variable after its name. Globals and `const` variables need constant initializers.
const declarator = (name, type, quals, global) => {
  const v = variable(name, dims(type), quals)
  if (OPTIMIZATIONS.unused && global) usesOf.set(v, uses = new Set)
  if (skip('=')) {
    v.init = expr(1)
    if (v.type.size === 0) v.type = v.init.type
    if (global || quals.const) {
      v.value = fold(v.init)
      if (STRICT && v.value === undefined) fail(`Initializer of '${name}' is not constant`)
    }
  }
  else if (STRICT && !defining && (quals.const || v.type.size === 0)) fail(`Missing initializer for '${name}'`)
  declare(name, v)
  return v
}

// Parses a declaration, adding its variables to `to`.
const declaration = to => {
  const quals = qualifiers()
  if (skip(';')) return
  let type = scope[tok]
  if (quals.invariant && type && type.quals) {  // invariant gl_Position;
    do {
      const name = word(), v = scope[name]
      if (STRICT && !(v && v.quals)) fail(`Undefined '${name}'`)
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
      to.push(block)
      type.fields.map(f => declare(f.name, fieldOf(reference(block), f)))
    }
  }
  else type = typeSpec()
  if (skip(';')) return
  do {
    const name = word()
    if (tok == '(' && to == out.globals) return func(name, type)
    to.push(declarator(name, type, quals, to == out.globals))
  } while (skip(','))
  eat(';')
}

const block = () => {
  const body = []
  eat('{')
  while (!skip('}')) statement(body)
  return body
}

// A nested statement as an array, without an extra level for braces.
const nested = () => scoped(() => {
  if (tok == '{') return block()
  const body = []
  statement(body)
  return body
})

const isDeclaration = () => P[tok] < 0 || tok == 'struct' || isType(scope[tok]) && peek() != '('

// Parses a loop condition. `bool b = f()` becomes `bool b = f(); if (!b) break;` at the start of the body.
const condition = prelude => {
  if (!isDeclaration()) return expr(0)
  const quals = qualifiers(), type = typeSpec(), v = declarator(word(), type, quals)
  if (STRICT && !v.init) fail()
  prelude.push(v, {
    kind: 'if', test: { kind: 'unary', type: T.bool, op: '!', arg: reference(v) }, then: [{ kind: 'break' }], else: []
  })
  return null
}

// Parses a nested statement that never runs, so what it uses does not count.
const ignored = () => {
  const saved = uses
  uses = new Set
  nested()
  uses = saved
  return []
}

const statement = to => {
  const kind = tok
  if (kind == '{') to.push({ kind: 'block', body: nested() })
  else if (isDeclaration()) declaration(to)
  else if (skip(';'));
  else if (skip('if')) {
    const test = paren()
    if (OPTIMIZATIONS.branches && test.kind == 'const') {
      const then = test.value ? nested() : ignored(), other = skip('else') ? test.value ? ignored() : nested() : []
      if (then.length + other.length) to.push({ kind: 'block', body: [...then, ...other] })
    }
    else to.push({ kind, test, then: nested(), else: skip('else') ? nested() : [] })
  }
  else if (skip('for')) scoped(() => {
    const init = [], prelude = []
    eat('(')
    statement(init)
    const test = tok == ';' ? null : condition(prelude)
    eat(';')
    const update = tok == ')' ? null : expr(0)
    eat(')')
    to.push({ kind, init, test, update, body: [...prelude, ...nested()] })
  })
  else if (skip('while')) scoped(() => {
    const prelude = []
    eat('(')
    const test = condition(prelude)
    eat(')')
    to.push({ kind: 'for', init: [], test, update: null, body: [...prelude, ...nested()] })
  })
  else if (skip('switch')) scoped(() => {
    const value = paren(), cases = []
    let body
    eat('{')
    while (!skip('}')) {
      const isCase = skip('case')
      if (isCase || skip('default')) {
        cases.push({ test: isCase ? foldInteger(expr(0)) : null, body: body = [] })
        eat(':')
      }
      else statement(STRICT ? body || fail() : body)
    }
    to.push({ kind, value, cases })
  })
  else {
    if (skip('do')) {
      const body = nested()
      eat('while')
      to.push({ kind, body, test: paren() })
    }
    else if (skip('return')) to.push({ kind, value: tok == ';' ? null : expr(0) })
    else if (kind == 'break' || kind == 'continue' || kind == 'discard') to.push({ kind: next() })
    else to.push(expr(0))
    eat(';')
  }
}

// Parses `source` on top of the names and macros in `base`.
const run = (source, base, define) => {
  src = source
  pos = start = 0
  queue = []
  undo = []
  if (OPTIMIZATIONS.locals) {
    written = new Set
    known = new Map
  }
  if (OPTIMIZATIONS.unused) {
    usesOf = new Map
    uses = new Set
  }
  expanding = new Set
  defining = define
  macros = { __proto__: base.macros }
  scope = { __proto__: base.scope }
  if (define) Object.assign(scope, GROUPS)
  out = { structs: [], globals: [], functions: [] }
  next()
  while (tok) declaration(out.globals)
  if (define) for (const name in GROUPS) delete scope[name]
  const main = OPTIMIZATIONS.unused && !define && out.functions.find(f => f.name == 'main')
  if (main) {
    const used = new Set([main])
    // Iterating over a Set includes what is added to it on the way.
    for (const x of used) if (usesOf.has(x)) usesOf.get(x).forEach(y => used.add(y))
    out.functions = out.functions.filter(f => used.has(f))
    out.globals = out.globals.filter(v => used.has(v) || v.quals.in || v.quals.out || v.quals.uniform)
  }
  return out
}

// Creates a set of built-ins from GLSL declarations, optionally extending another set.
export const define = (source, base = LANGUAGE) => {
  run(source, base, true)
  return { scope, macros }
}

export const parse = (source, builtins = LANGUAGE) => run(source, builtins, false)

// protos('sin cos', 'genType(genType)') -> 'genType sin(genType);genType cos(genType);'
const protos = (names, ...signatures) => names.split(' ').map(name =>
  signatures.map(s => s.replace('(', ` ${name}(`) + ';').join('')).join('')

// Functions that can be used in constant expressions are part of the language. Their values are in COMPONENTWISE and WHOLE.
// Functions are only declared in the strict build, see resultType.
const LANGUAGE = define(!STRICT ? '' : [
  protos('radians degrees sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh exp log exp2 log2 sqrt inversesqrt abs sign floor trunc round roundEven ceil fract normalize', 'genType(genType)'),
  protos('abs sign', 'genIType(genIType)'),
  protos('atan pow mod reflect', 'genType(genType,genType)'),
  protos('mod', 'genType(genType,float)'),
  protos('modf', 'genType(genType,out genType)'),
  protos('min max', 'genType(genType,genType)', 'genType(genType,float)', 'genIType(genIType,genIType)', 'genIType(genIType,int)',
    'genUType(genUType,genUType)', 'genUType(genUType,uint)'),
  protos('clamp', 'genType(genType,genType,genType)', 'genType(genType,float,float)', 'genIType(genIType,genIType,genIType)',
    'genIType(genIType,int,int)', 'genUType(genUType,genUType,genUType)', 'genUType(genUType,uint,uint)'),
  protos('mix', 'genType(genType,genType,genType)', 'genType(genType,genType,float)', 'genType(genType,genType,genBType)'),
  protos('step', 'genType(genType,genType)', 'genType(float,genType)'),
  protos('smoothstep', 'genType(genType,genType,genType)', 'genType(float,float,genType)'),
  protos('isnan isinf', 'genBType(genType)'),
  protos('floatBitsToInt', 'genIType(genType)'),
  protos('floatBitsToUint', 'genUType(genType)'),
  protos('intBitsToFloat', 'genType(genIType)'),
  protos('uintBitsToFloat', 'genType(genUType)'),
  protos('packSnorm2x16 packUnorm2x16 packHalf2x16', 'uint(vec2)'),
  protos('unpackSnorm2x16 unpackUnorm2x16 unpackHalf2x16', 'vec2(uint)'),
  protos('length', 'float(genType)'),
  protos('distance dot', 'float(genType,genType)'),
  protos('cross', 'vec3(vec3,vec3)'),
  protos('faceforward', 'genType(genType,genType,genType)'),
  protos('refract', 'genType(genType,genType,float)'),
  protos('matrixCompMult', 'mat(mat,mat)'),
  ...[2, 3, 4].map(c => [2, 3, 4].map(r =>
    protos('outerProduct', `mat${c}x${r}(vec${r},vec${c})`) + protos('transpose', `mat${c}x${r}(mat${r}x${c})`)).join``
    + protos('determinant', `float(mat${c})`) + protos('inverse', `mat${c}(mat${c})`)),
  protos('lessThan lessThanEqual greaterThan greaterThanEqual equal notEqual', 'bvec(vec,vec)', 'bvec(ivec,ivec)', 'bvec(uvec,uvec)'),
  protos('equal notEqual', 'bvec(bvec,bvec)'),
  protos('any all', 'bool(bvec)'),
  protos('not', 'bvec(bvec)')
].flat().join`\n`, { scope: T, macros: { __proto__: null } })

// ---- GLSL ES 3.00 built-ins: constants, textures and stages ----

// '?' is an optional bias, which only fragment shaders have.
const biased = bias => [
  protos('texture', 'gvec4(gsampler2D,vec2?)', 'gvec4(gsampler3D,vec3?)', 'gvec4(gsamplerCube,vec3?)', 'gvec4(gsampler2DArray,vec3?)',
    'float(sampler2DShadow,vec3?)', 'float(samplerCubeShadow,vec4?)'),
  protos('textureProj', 'gvec4(gsampler2D,vec3?)', 'gvec4(gsampler2D,vec4?)', 'gvec4(gsampler3D,vec4?)', 'float(sampler2DShadow,vec4?)'),
  protos('textureOffset', 'gvec4(gsampler2D,vec2,ivec2?)', 'gvec4(gsampler3D,vec3,ivec3?)', 'gvec4(gsampler2DArray,vec3,ivec2?)',
    'float(sampler2DShadow,vec3,ivec2?)'),
  protos('textureProjOffset', 'gvec4(gsampler2D,vec3,ivec2?)', 'gvec4(gsampler2D,vec4,ivec2?)', 'gvec4(gsampler3D,vec4,ivec3?)',
    'float(sampler2DShadow,vec4,ivec2?)')
].join``.replaceAll('?', bias)

const es300Source = () => [
  `#define GL_ES 1
#define GL_FRAGMENT_PRECISION_HIGH 1
#define __VERSION__ 300
struct gl_DepthRangeParameters { highp float near, far, diff; };
uniform gl_DepthRangeParameters gl_DepthRange;
const mediump int gl_MaxVertexAttribs = 16, gl_MaxVertexUniformVectors = 256, gl_MaxVertexOutputVectors = 16,
  gl_MaxFragmentInputVectors = 15, gl_MaxVertexTextureImageUnits = 16, gl_MaxCombinedTextureImageUnits = 32,
  gl_MaxTextureImageUnits = 16, gl_MaxFragmentUniformVectors = 224, gl_MaxDrawBuffers = 4,
  gl_MinProgramTexelOffset = -8, gl_MaxProgramTexelOffset = 7;`,
  ...!STRICT ? [] : [
    biased(''),
    protos('texture', 'float(sampler2DArrayShadow,vec4)'),
    protos('textureSize', 'ivec2(gsampler2D,int)', 'ivec3(gsampler3D,int)', 'ivec2(gsamplerCube,int)', 'ivec3(gsampler2DArray,int)',
      'ivec2(sampler2DShadow,int)', 'ivec2(samplerCubeShadow,int)', 'ivec3(sampler2DArrayShadow,int)'),
    protos('textureLod', 'gvec4(gsampler2D,vec2,float)', 'gvec4(gsampler3D,vec3,float)', 'gvec4(gsamplerCube,vec3,float)',
      'gvec4(gsampler2DArray,vec3,float)', 'float(sampler2DShadow,vec3,float)'),
    protos('textureLodOffset', 'gvec4(gsampler2D,vec2,float,ivec2)', 'gvec4(gsampler3D,vec3,float,ivec3)',
      'gvec4(gsampler2DArray,vec3,float,ivec2)', 'float(sampler2DShadow,vec3,float,ivec2)'),
    protos('textureProjLod', 'gvec4(gsampler2D,vec3,float)', 'gvec4(gsampler2D,vec4,float)', 'gvec4(gsampler3D,vec4,float)',
      'float(sampler2DShadow,vec4,float)'),
    protos('textureProjLodOffset', 'gvec4(gsampler2D,vec3,float,ivec2)', 'gvec4(gsampler2D,vec4,float,ivec2)',
      'gvec4(gsampler3D,vec4,float,ivec3)', 'float(sampler2DShadow,vec4,float,ivec2)'),
    protos('texelFetch', 'gvec4(gsampler2D,ivec2,int)', 'gvec4(gsampler3D,ivec3,int)', 'gvec4(gsampler2DArray,ivec3,int)'),
    protos('texelFetchOffset', 'gvec4(gsampler2D,ivec2,int,ivec2)', 'gvec4(gsampler3D,ivec3,int,ivec3)', 'gvec4(gsampler2DArray,ivec3,int,ivec2)'),
    protos('textureGrad', 'gvec4(gsampler2D,vec2,vec2,vec2)', 'gvec4(gsampler3D,vec3,vec3,vec3)', 'gvec4(gsamplerCube,vec3,vec3,vec3)',
      'gvec4(gsampler2DArray,vec3,vec2,vec2)', 'float(sampler2DShadow,vec3,vec2,vec2)', 'float(samplerCubeShadow,vec4,vec3,vec3)',
      'float(sampler2DArrayShadow,vec4,vec2,vec2)'),
    protos('textureGradOffset', 'gvec4(gsampler2D,vec2,vec2,vec2,ivec2)', 'gvec4(gsampler3D,vec3,vec3,vec3,ivec3)',
      'gvec4(gsampler2DArray,vec3,vec2,vec2,ivec2)', 'float(sampler2DShadow,vec3,vec2,vec2,ivec2)', 'float(sampler2DArrayShadow,vec4,vec2,vec2,ivec2)'),
    protos('textureProjGrad', 'gvec4(gsampler2D,vec3,vec2,vec2)', 'gvec4(gsampler2D,vec4,vec2,vec2)', 'gvec4(gsampler3D,vec4,vec3,vec3)',
      'float(sampler2DShadow,vec4,vec2,vec2)'),
    protos('textureProjGradOffset', 'gvec4(gsampler2D,vec3,vec2,vec2,ivec2)', 'gvec4(gsampler2D,vec4,vec2,vec2,ivec2)',
      'gvec4(gsampler3D,vec4,vec3,vec3,ivec3)', 'float(sampler2DShadow,vec4,vec2,vec2,ivec2)')
  ]
].flat().join`\n`

const vertexSource = () => `in highp int gl_VertexID, gl_InstanceID;
out highp vec4 gl_Position;
out highp float gl_PointSize;`

const fragmentSource = () => `in highp vec4 gl_FragCoord;
in bool gl_FrontFacing;
in mediump vec2 gl_PointCoord;
out highp float gl_FragDepth;
` + (STRICT ? biased(',float') + protos('dFdx dFdy fwidth', 'genType(genType)') : '')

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
