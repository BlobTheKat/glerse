// glerse-direct-wasm: WebAssembly code generation for glerse-direct.js. The parser calls the gen* functions below while
// it reads the source, so no IR is built. glerse-direct.js exports compile() and instantiate().
// There are no checks: incorrect programs are undefined behaviour. Values, memory, imports and calls are as in
// glerse-wasm.js, and so is the code, apart from what README.md lists.
//
// The parser holds expressions as { type, v, n, p, f }, with v or at least one of the others:
// - v: the value, if constant, as a flat array of numbers as for `value` in the IR of src/glerse.js.
// - n: the scalar nodes. p: a place, read when the nodes are needed. f: returns the nodes, and sets n.
// Effects are emitted right away, and nodes are pure. The parser calls mark() after an operand and settle() after the
// later ones, which saves the operand first if they have effects.
//
// Code is an array of bytes, nested arrays, and objects: functions, whose index is known at the end, blocks, branches to
// them, and CLOSE. Nested arrays let code be put in afterwards; assemble() flattens them and works out branch depths.

// Build switch, as in glerse-wasm.js. The others are at the top of glerse-direct.js.
// true: where GLSL leaves the outcome undefined, shaders still behave predictably. Indices are clamped, x % 0 is 0, and
// variables start at 0.
// false: faster shaders, which may trap or read leftover values instead.
const SAFE = true

const MAX_SIGNATURE = 1000  // limit of parameters and results in the WebAssembly JS API
const MAX_LOCALS = 64       // variables with more scalars than this are kept in memory
const BULK = 16             // copy more scalars than this with memory.copy

export const { PI, abs, ceil, floor, hypot, max, min, round, sqrt } = Math
// Rounds n down.
export const fill = (n, f) => {
  const a = []
  for (let i = 0; i <= n - 1; i++) a.push(f(i))
  return a
}
export const FLOAT = new Float32Array(1), INT = new Int32Array(FLOAT.buffer)

// ---- WebAssembly encoding: plain constants, so that the minifier inlines them ----

const I32 = 0x7f, F32 = 0x7d, F64 = 0x7c
const BLOCK = 0x02, LOOP = 0x03, IF = 0x04, ELSE = 0x05, END = 0x0b, BR = 0x0c, BR_IF = 0x0d, RETURN = 0x0f, CALL = 0x10
const SELECT = 0x1b, LOCAL_GET = 0x20, LOCAL_SET = 0x21, GLOBAL_GET = 0x23, GLOBAL_SET = 0x24, I32_CONST = 0x41, F32_CONST = 0x43
const I32_EQZ = 0x45, I32_EQ = 0x46, I32_NE = 0x47, I32_LT_S = 0x48, I32_LT_U = 0x49, I32_GT_U = 0x4b, I32_GE_U = 0x4f
const F32_EQ = 0x5b, F32_NE = 0x5c, F32_LT = 0x5d, F32_GE = 0x60
const I32_ADD = 0x6a, I32_SUB = 0x6b, I32_MUL = 0x6c, I32_AND = 0x71, I32_OR = 0x72, I32_XOR = 0x73
const I32_SHL = 0x74, I32_SHR_S = 0x75, I32_SHR_U = 0x76
const F32_ABS = 0x8b, F32_NEG = 0x8c, F32_CEIL = 0x8d, F32_FLOOR = 0x8e, F32_TRUNC = 0x8f, F32_NEAREST = 0x90, F32_SQRT = 0x91
const F32_ADD = 0x92, F32_SUB = 0x93, F32_MUL = 0x94, F32_DIV = 0x95, F32_MIN = 0x96, F32_MAX = 0x97
const F32_CONVERT_S = 0xb2, F32_CONVERT_U = 0xb3, F32_DEMOTE = 0xb6, F64_PROMOTE = 0xbb
const I32_REINTERPRET = 0xbc, F32_REINTERPRET = 0xbe
const I32_TRUNC_S = 0xfc00, I32_TRUNC_U = 0xfc01  // two bytes

const uleb = n => n > 127 ? [n & 127 | 128, ...uleb(n >>> 7)] : [n]
const sleb = n => n >= -64 && n < 64 ? [n & 127] : [n & 127 | 128, ...sleb(n >> 7)]
const sized = bytes => uleb(bytes.length).concat(bytes)
const vector = items => uleb(items.length).concat(...items)
const scalarBytes = (type, value) => {
  if (type == F32) FLOAT[0] = value
  else INT[0] = value
  const x = INT[0]
  return [x & 255, x >> 8 & 255, x >> 16 & 255, x >>> 24]
}

// ---- Types ----

// Base types of the scalars in a type. Samplers are ints.
const flatCache = new WeakMap
export const flat = type => {
  if (!flatCache.has(type)) flatCache.set(type, type.of ? fill(type.size, () => flat(type.of)).flat()
    : type.fields ? type.fields.flatMap(f => flat(f.type))
    : type.cols ? fill(type.cols * type.rows, () => type.base)
    : type.dim ? ['int'] : [])
  return flatCache.get(type)
}
export const count = type => flat(type).length
const wasmType = base => base == 'float' ? F32 : I32

const signature = fn => `${fn.name}(${fn.params.map(p => p.type.name)})`
export const isOut = p => p.quals.out || p.quals.inout
const isIn = p => !p.quals.out

// ---- Scalar nodes ----
// The code of `args`, then `bytes`. `fixed` is 1 for variables, and 2 for constants and temporaries, which never change.

const tree = (type, args, bytes, cost = 1) => ({ type, args, bytes, cost: args.reduce((n, a) => n + a.cost, cost) })
const constant = (type, value) => ({
  ...tree(type, [], type == F32 ? [F32_CONST, ...scalarBytes(F32, value)] : [I32_CONST, ...sleb(value | 0)]),
  value: type == F32 ? value : value | 0, fixed: 2
})
const int = value => constant(I32, value)
const float = value => constant(F32, value)
const ofBase = (base, value) => constant(wasmType(base), value)
const known = n => n.value != null

// Only what keeps indices constant and literals short. Engines do the rest.
const FOLD = {
  [I32_ADD]: (a, b) => a + b, [I32_SUB]: (a, b) => a - b, [I32_MUL]: Math.imul,
  [F32_NEG]: a => -a, [F32_CONVERT_S]: a => a, [F32_CONVERT_U]: a => a >>> 0
}
const node = (op, ...args) => {
  const type = op >= F32_ABS && op <= F32_DEMOTE || op == F32_REINTERPRET ? F32 : op == F64_PROMOTE ? F64 : I32
  return FOLD[op] && args.every(known) ? constant(type, FOLD[op](...args.map(a => a.value)))
    : tree(type, args, op > 255 ? [op >> 8, op & 255] : [op])
}
const select = (test, a, b) => tree(a.type, [a, b, test], [SELECT])
const load = (type, offset, address = int(0)) => tree(type, [address], [type == F32 ? 0x2a : 0x28, 2, ...uleb(offset)])

const op1 = op => x => node(op, x), both = op => (a, b) => node(op, a, b)
const add = both(F32_ADD), sub = both(F32_SUB), mul = both(F32_MUL), div = both(F32_DIV)
const least = both(F32_MIN), most = both(F32_MAX), and = both(I32_AND), or = both(I32_OR)
const limit = (x, a, b) => least(most(x, a), b)
const root = op1(F32_SQRT), neg = op1(F32_NEG), asBits = op1(I32_REINTERPRET), asFloat = op1(F32_REINTERPRET)
const mask = (x, bits) => and(x, int(bits)), shl = (x, n) => node(I32_SHL, x, int(n)), shr = (x, n) => node(I32_SHR_U, x, int(n))

// ---- Function being compiled ----

// Its code; the types of its locals; the indices of temporaries, of variables, and by type of those free to reuse.
let code, locals, live, held, free
let current, reset         // the function being compiled, and the one that resets globals, which global scope belongs to
let breaks, continues      // labels
let fx                     // number of effects so far

const CLOSE = {}
const emit = n => {
  n.args.map(emit)
  code.push(...n.bytes)
}
// Returns the code emitted by `f`, without adding it to the function, and its result.
export const capture = f => {
  const saved = code
  code = []
  const result = f()
  const captured = code
  code = saved
  return [captured, result]
}

const open = (op, label = {}) => (code.push(op, 0x40, label), label)
const close = () => code.push(END, CLOSE)
const branch = (op, label) => code.push(op, { br: label })

// Variables are `held` until the end of their block, temporaries are `live` until the end of their statement.
const allocate = (type, hold) => {
  const index = (free[type] ||= []).pop() ?? locals.push(type) - 1
  ;(hold ? held : live).push(index)
  return index
}
const release = (list, mark) => {
  for (const index of list.splice(mark)) free[locals[index]].push(index)
}
export const releasing = f => {
  const mark = live.length
  f()
  release(live, mark)
}
export const holding = f => {
  const mark = held.length
  f()
  release(held, mark)
}
const local = (index, fixed = 2) => ({ ...tree(locals[index], [], [LOCAL_GET, ...uleb(index)]), fixed })
const setLocal = (index, n) => { emit(n); code.push(LOCAL_SET, ...uleb(index)) }
const store = (n, offset, address = int(0)) => {
  emit(address)
  emit(n)
  code.push(n.type == F32 ? 0x38 : 0x36, 2, ...uleb(offset))
}

const toTemp = n => {
  const index = allocate(n.type)
  setLocal(index, n)
  return local(index)
}
const share = n => n.fixed ? n : toTemp(n)
const save = n => n.fixed > 1 ? n : toTemp(n)

// ---- Places ----
// Where a value is: { type, cell }. cell(i) is the i-th scalar: { get() }, or { get(), set(node) } if it can be written.
// If the scalars are consecutive in memory, they are at `offset` + `base`, where `base` is a node.

// A scalar of a variable `g` that may be constant: `x` if the program never writes to it, otherwise the code `a`.
const maybe = (g, t, x, a) => ({ ...tree(t, [], [{ g, t, x, a }]), fixed: 1 })
// `g`: the global that this is part of, from its scalar `at` on, if its scalars can be constants. Reading one gives a
// placeholder, which is the constant if the program never writes the global.
const inMemory = (type, offset, base = int(0), g, at) => ({
  type, offset, base, g, at,
  cell: i => ({
    get: () => {
      const t = wasmType(flat(type)[i])
      return g ? maybe(g, t, g.value[at + i], [I32_CONST, 0, t == F32 ? 0x2a : 0x28, 2, ...uleb(offset + i * 4)])
        : load(t, offset + i * 4, base)
    },
    set: n => store(n, offset + i * 4, base)
  })
})
const inLocals = (type, indices) => ({ type, cell: i => ({ get: () => local(indices[i], 1), set: n => setLocal(indices[i], n) }) })
const inNodes = (type, nodes) => ({ type, cell: i => ({ get: () => nodes[i] }) })

// Part of a place, starting at a scalar.
const part = (p, type, from) => p.base ? inMemory(type, p.offset + from * 4, p.base, p.g, p.at + from) : { type, cell: i => p.cell(from + i) }

const read = p => fill(count(p.type), i => p.cell(i).get())
const write = (p, nodes) => {
  fx++
  nodes.map((n, i) => p.cell(i).set(n))
}

// memory.copy if `from` is a place, otherwise memory.fill with 0.
const bulk = (to, from) => {
  const isCopy = !SAFE || from
  const address = p => node(I32_ADD, p.base, int(p.offset))
  fx++
  ;[address(to), isCopy ? address(from) : int(0), int(count(to.type) * 4)].map(emit)
  code.push(0xfc, ...isCopy ? [10, 0, 0] : [11, 0])
}
// Gives a variable without an initializer its value.
const clear = p => !SAFE || (p.base ? bulk(p) : write(p, flat(p.type).map(base => ofBase(base, 0))))

const indexed = (object, i, type) => {
  const t = object.type, stride = count(type), last = (t.size || (t.cols > 1 ? t.cols : t.rows)) - 1
  // Also if not SAFE: code that is never reached must still compile.
  if (known(i)) return part(object, type, min(i.value >>> 0, last) * stride)
  i = save(i)
  if (object.base) {
    // A global that may be constant: then its value has to be in memory.
    if (object.g) copied.add(object.g)
    const bytes = node(I32_MUL, SAFE ? select(node(I32_LT_U, i, int(last)), i, int(last)) : i, int(stride * 4))
    // save() emits code, so choose() uses a branch: this load is not evaluated unless the program does so.
    return inMemory(type, object.offset, save(known(object.base) ? bytes : node(I32_ADD, object.base, bytes)))
  }
  // Not in memory: choose among all elements. The last one is used if the index is out of range.
  const is = k => node(SAFE && k == last ? I32_GE_U : I32_EQ, i, int(k))
  return {
    type,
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

// ---- Expressions ----

const constants = (type, v) => {
  const bases = flat(type)
  return v.map((x, i) => ofBase(bases[i], x))
}
export const nodes = e => e.n || (e.v ? constants(e.type, e.v) : e.f ? e.f() : read(e.p))
const placeOf = e => e.p || inNodes(e.type, nodes(e).map(save))

// Called after an operand: later ones may change what it reads.
export const mark = e => e.v || e.n?.every(n => n.fixed > 1) ? null : [code.length, fx]
// Saves the operands that later ones had an effect after, except those for which keep(i) is true.
export const settle = (marks, operands, keep) => {
  for (let i = operands.length; i--;) {
    const m = marks[i], e = operands[i]
    if (m && fx != m[1] && !keep?.(i)) {
      const [saving, n] = capture(() => nodes(e).map(save))
      e.n = n
      code.splice(m[0], 0, saving)
    }
  }
}

// ---- Module being compiled ----

let memoryEnd, segments   // end of the static memory, and the encoded initial data in it
let functions, imports    // Maps from functions and import names to { params, results, paramsAt, resultsAt, code, ... }
let places                // Map from variables, or names of built-in ones, to places
let layout                // the `globals` result
// Global variables of the source in memory. Each comes after those its initializer uses. Those with an initializer that
// is not constant have the `code` that sets them and the globals it `uses`.
let globals
let copies                // Map from constant values to their copy in memory
let written               // variables that the program writes to
let copied                // globals that may be constant, which are indexed by a non-constant
let indexedNames          // names of variables that may be indexed by a non-constant

const reserve = n => (memoryEnd += n * 4) - n * 4
const data = (type, values, offset = reserve(values.length)) => {
  segments.push([0, ...int(offset).bytes, END, ...sized(values.flatMap((v, i) => scalarBytes(wasmType(flat(type)[i]), v)))])
  return inMemory(type, offset)
}

// Set or read by the host.
const isInterface = ({ quals, builtin, init }) => quals.in || quals.out || quals.inout || quals.uniform || builtin && !init
// Built-in variables are identified by name, as `invariant` replaces them by a copy.
const keyOf = v => v.name || `block ${v.type.name}`
const layoutOf = ({ name, type, quals, builtin }, offset) => name ? layout.push({ name, type, quals, builtin, block: null, offset })
  : type.fields.map(f => {
    layout.push({ name: f.name, type: f.type, quals: { ...quals, ...f.quals }, builtin, block: type.name, offset })
    offset += count(f.type) * 4
  })
// Globals get their memory when first used, so that unused ones take none.
const storage = v => {
  let p = places.get(v) || places.get(keyOf(v))
  if (!p) {
    const { type, value, builtin } = v, offset = reserve(count(type))
    const g = !builtin && !isInterface(v) && value && v
    p = inMemory(type, offset, int(0), g, 0)
    if (value && !g) data(type, value, offset)
    places.set(builtin ? keyOf(v) : v, p)
    if (!builtin) globals.push(v)
    layoutOf(v, offset)
  }
  return p
}
const needsMemory = ({ type, name }) => count(type) > (indexedNames.has(name) ? 4 : MAX_LOCALS)
// With `values`, the variable is constant if the program never writes to it.
const newVariable = (v, values) => {
  const { type } = v
  let p
  if (needsMemory(v)) p = inMemory(type, reserve(count(type)))
  else {
    const indices = flat(type).map(base => allocate(wasmType(base), true)), { cell } = p = inLocals(type, indices)
    if (values) p.cell = i => ({ ...cell(i), get: () => maybe(v, locals[indices[i]], values[i], [LOCAL_GET, ...uleb(indices[i])]) })
  }
  places.set(v, p)
  return p
}

const importFunction = (module, name, params, results, fn) => {
  const key = module + name
  if (!imports.has(key)) imports.set(key, { module, name, params, results, fn })
  return imports.get(key)
}
const math = (name, ...args) => node(F32_DEMOTE,
  tree(F64, args.map(op1(F64_PROMOTE)), [CALL, importFunction('math', name, args.map(() => F64), [F64])], 20))

// ---- Operators ----

const cast = (n, from, to) => from == to ? n
  : to == 'float' ? node(from == 'uint' ? F32_CONVERT_U : F32_CONVERT_S, n)
  : to == 'bool' ? from == 'float' ? node(F32_NE, n, float(0)) : node(I32_NE, n, int(0))
  : from == 'float' ? node(to == 'uint' ? I32_TRUNC_U : I32_TRUNC_S, n)
  : n

const OPS = '== != < > <= >= + - * / % & | ^ << >> ^^'.split` `
// Opcodes of the same operators for int. Those for uint follow directly if they differ, which UNSIGNED has a bit for.
const INTEGER = [0x46, 0x47, 0x48, 0x4a, 0x4c, 0x4e, 0x6a, 0x6b, 0x6c, 0x6d, 0x6f, 0x71, 0x72, 0x73, 0x74, 0x75, 0x47]
const UNSIGNED = 0b1000011000111100

// isScalar: whether this is all of the operation, rather than one component.
const operate = (op, base, a, b, isScalar) => {
  const i = OPS.indexOf(op)
  if (base == 'float') return node(i < 6 ? F32_EQ + i : F32_ADD + i - 6, a, b)
  const opcode = INTEGER[i] + (base == 'uint' && UNSIGNED >> i & 1)
  if ((i == 9 || i == 10) && !(b.value && b.value != -1)) {
    // The cost makes choose() use a branch.
    if (!SAFE && isScalar && op == '%') return tree(I32, [a, b], [opcode], 20)
    b = share(b)
    let invalid = node(I32_EQZ, b)
    if (op == '/' && base == 'int') {
      a = share(a)
      invalid = or(invalid, and(node(I32_EQ, b, int(-1)), node(I32_EQ, a, int(1 << 31))))
    }
    b = select(invalid, int(1), b)
  }
  return node(opcode, a, b)
}

// Applies `f` to each component, repeating scalars.
const each = (f, ...args) => {
  const n = max(...args.map(a => a.length))
  if (n > 1) args = args.map(a => a.length > 1 ? a : a.map(share))
  return fill(n, i => f(...args.map(a => a[a.length > 1 ? i : 0])))
}
const product = (a, b) => a.map((x, i) => mul(x, b[i])).reduce(add)

const operation = (op, lt, rt, l, r) => {
  if (op == '==' || op == '!=') {
    const bases = flat(lt), equal = l.map((x, i) => operate('==', bases[i], x, r[i])).reduce(and)
    return [op == '==' ? equal : node(I32_EQZ, equal)]
  }
  if (op == '*' && lt.cols * rt.cols > 1 && lt.rows > 1 && rt.rows > 1) {
    l = l.map(share)
    r = r.map(share)
    const inner = rt.rows, rows = l.length / inner
    return fill(rows * rt.cols, i => product(fill(inner, k => l[k * rows + i % rows]), r.slice(floor(i / rows) * inner)))
  }
  return each((a, b) => operate(op, lt.base, a, b, l.length + r.length < 3), l, r)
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

'sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh exp log log2'.split` `.map(name => componentwise(name, 'G', x => math(name, x)))
componentwise('atan', 'GG', (y, x) => math('atan2', y, x))
componentwise('pow', 'GG', (x, y) => math('pow', x, y))
componentwise('exp2', 'G', x => math('pow', float(2), x))
componentwise('radians', 'G', x => mul(x, float(PI / 180)))
componentwise('degrees', 'G', x => mul(x, float(180 / PI)))
componentwise('sqrt', 'G', root)
componentwise('abs', 'G', op1(F32_ABS))
componentwise('ceil', 'G', op1(F32_CEIL))
componentwise('floor', 'G', op1(F32_FLOOR))
componentwise('trunc', 'G', op1(F32_TRUNC))
// GLSL lets round() choose the direction of halves.
componentwise('round roundEven', 'G', op1(F32_NEAREST))
componentwise('inversesqrt', 'G', x => div(float(1), root(x)))
componentwise('fract', 'G', x => sub(x = share(x), node(F32_FLOOR, x)))
const sign = base => x => node(I32_SUB, operate('>', base, x = share(x), ofBase(base, 0)), operate('<', base, x, ofBase(base, 0)))
componentwise('sign', 'G', x => node(F32_CONVERT_S, sign('float')(x)))
componentwise('sign', 'I', sign('int'))
componentwise('abs', 'I', x => select(node(I32_LT_S, x = share(x), int(0)), node(I32_SUB, int(0), x), x))
componentwise('mod', 'GG Gf', (x, y) => sub(x = share(x), mul(y = share(y), node(F32_FLOOR, div(x, y)))))

const bounds = (group, scalar, low, high) => {
  componentwise('min', group + group + ' ' + group + scalar, low)
  componentwise('max', group + group + ' ' + group + scalar, high)
  componentwise('clamp', group + group + group + ' ' + group + scalar + scalar, (x, a, b) => low(high(x, a), b))
}
const pick = (op, base) => (a, b) => select(operate(op, base, a = share(a), b = share(b)), a, b)
bounds('G', 'f', least, most)
bounds('I', 'i', pick('<', 'int'), pick('>', 'int'))
bounds('U', 'u', pick('<', 'uint'), pick('>', 'uint'))

componentwise('mix', 'GGG GGf', (x, y, a) => add(mul(x, sub(float(1), a = share(a))), mul(y, a)))
componentwise('mix', 'GGB', (x, y, a) => select(a, y, x))
componentwise('step', 'GG fG', (edge, x) => node(F32_CONVERT_S, node(F32_GE, x, edge)))
componentwise('smoothstep', 'GGG ffG', (a, b, x) => {
  a = share(a)
  const t = share(limit(div(sub(x, a), sub(b, a)), float(0), float(1)))
  return mul(mul(t, t), sub(float(3), mul(float(2), t)))
})
componentwise('isnan', 'G', x => node(F32_NE, x = share(x), x))
componentwise('isinf', 'G', x => node(F32_EQ, node(F32_ABS, x), float(Infinity)))
componentwise('floatBitsToInt floatBitsToUint', 'G', asBits)
componentwise('intBitsToFloat', 'I', asFloat)
componentwise('uintBitsToFloat', 'U', asFloat)
componentwise('matrixCompMult', 'MM', mul)

'equal notEqual lessThan greaterThan lessThanEqual greaterThanEqual'.split` `.map((name, i) => {
  const compare = base => (a, b) => operate(OPS[i], base, a, b)
  componentwise(name, 'VV', compare('float'))
  componentwise(name, 'JJ', compare('int'))
  componentwise(name, 'WW', compare('uint'))
  if (i < 2) componentwise(name, 'CC', compare('bool'))
})
whole('any', 'C', ([a]) => [a.reduce(or)])
whole('all', 'C', ([a]) => [a.reduce(and)])
componentwise('not', 'C', op1(I32_EQZ))

const length = a => a.length > 1 ? root(product(a = a.map(share), a)) : node(F32_ABS, a[0])
const subtract = (a, b) => a.map((x, i) => sub(x, b[i]))
whole('length', 'G', ([a]) => [length(a)])
whole('distance', 'GG', ([a, b]) => [length(subtract(a, b))])
whole('dot', 'GG', ([a, b]) => [product(a, b)])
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
  const front = share(node(F32_LT, product(reference, i), float(0)))
  return n.map(x => select(front, x = share(x), neg(x)))
})
whole('reflect', 'GG', ([i, n]) => {
  i = i.map(share)
  n = n.map(share)
  const d = share(mul(float(2), product(n, i)))
  return i.map((x, k) => sub(x, mul(d, n[k])))
})
whole('refract', 'GGf', ([i, n, [eta]]) => {
  i = i.map(share)
  n = n.map(share)
  eta = share(eta)
  const d = share(product(n, i)), k = share(sub(float(1), mul(mul(eta, eta), sub(float(1), mul(d, d)))))
  const total = share(node(F32_LT, k, float(0))), s = share(add(mul(eta, d), root(k)))
  return i.map((x, j) => select(total, float(0), sub(mul(eta, x), mul(s, n[j]))))
})

// The cofactor of one entry of a square matrix of size n.
const cofactor = (m, n, column, row) => {
  const d = det(m.filter((_, i) => floor(i / n) != column && i % n != row), n - 1)
  return (column + row) % 2 ? neg(d) : d
}
const det = (m, n) => n > 1 ? product(m.slice(0, n), fill(n, row => cofactor(m, n, 0, row))) : m[0]
SIZES.map(c => SIZES.map(r => whole('outerProduct', `${r}${c}`, ([a, b]) => {
  a = a.map(share)
  return b.map(share).flatMap(y => a.map(x => mul(x, y)))
})))
whole('transpose', 'M', ([m], { cols, rows }) => fill(cols * rows, i => m[i % rows * cols + floor(i / rows)]))
whole('determinant', 'Q', ([m], _, [{ cols }]) => [det(m.map(share), cols)])
whole('inverse', 'Q', ([m], { cols: n }) => {
  m = m.map(share)
  const adjugate = fill(n * n, i => share(cofactor(m, n, i % n, floor(i / n))))
  const d = share(product(m.slice(0, n), fill(n, row => adjugate[row * n])))
  return adjugate.map(x => div(x, d))
})

const packing = f => ([[x, y]]) => [or(mask(f(x), 0xffff), shl(f(y), 16))]
const unpacking = f => ([[u]]) => [f(mask(u = share(u), 0xffff)), f(shr(u, 16))]
const fixed = (low, size) => x => node(I32_TRUNC_S, node(F32_NEAREST, mul(limit(x, float(low), float(1)), float(size))))
whole('packSnorm2x16', '2', packing(fixed(-1, 32767)))
whole('packUnorm2x16', '2', packing(fixed(0, 65535)))
whole('unpackUnorm2x16', 'u', unpacking(x => div(node(F32_CONVERT_S, x), float(65535))))
whole('unpackSnorm2x16', 'u', unpacking(x => most(div(node(F32_CONVERT_S, node(I32_SHR_S, shl(x, 16), int(16))), float(32767)), float(-1))))
// Half floats: adding a float of the right magnitude makes the hardware round the mantissa to 10 bits.
whole('packHalf2x16', '2', packing(x => {
  x = share(x)
  const bits = share(asBits(x)), doubled = share(shl(bits, 1)), exponent = share(mask(doubled, 0xff000000))
  const bias = select(node(I32_LT_U, exponent, int(0x71000000)), int(0x71000000), exponent)
  const scaled = mul(mul(node(F32_ABS, x), float(2 ** 112)), float(2 ** -110))
  const rounded = share(asBits(add(asFloat(node(I32_ADD, shr(bias, 1), int(0x07800000))), scaled)))
  const half = node(I32_ADD, mask(shr(rounded, 13), 0x7c00), mask(rounded, 0xfff))
  return or(mask(shr(bits, 16), 0x8000), select(node(I32_GT_U, doubled, int(0xff000000)), int(0x7e00), half))
}))
whole('unpackHalf2x16', 'u', unpacking(h => {
  h = share(h)
  const magnitude = share(mask(h, 0x7fff))
  const normal = mul(asFloat(node(I32_ADD, shl(magnitude, 13), int(0x70000000))), float(2 ** -112))
  const subnormal = mul(node(F32_CONVERT_S, magnitude), float(2 ** -24))
  return asFloat(or(asBits(select(node(I32_LT_U, magnitude, int(0x400)), subnormal, normal)), shl(mask(h, 0x8000), 16)))
}))
// The only one with an `out` parameter: its second argument is a place.
whole('modf', 'GG', ([x, to]) => {
  x = x.map(save)
  const integers = x.map(a => save(node(F32_TRUNC, a)))
  write(to, integers)
  return subtract(x, integers)
})

const intrinsic = fn => fn.builtin && !fn.text && INTRINSICS.get(signature(fn))

// ---- Expressions: called by the parser with operands that are not all constant ----

// `r` is the variable that a place is part of.
export const genRef = v => {
  current.uses.add(v)
  return { type: v.type, p: storage(v), r: v }
}
export const genField = (e, type, from) => ({ type, p: part(placeOf(e), type, from), r: e.r })
export const genSwizzle = (e, indices, type) => {
  const p = placeOf(e)
  return { type, p: { type, cell: i => p.cell(indices[i]) }, r: e.r }
}
export const genIndex = (e, index, type) => {
  const i = nodes(index)[0]
  // A constant with an index that is not: a copy in memory if it is large.
  const p = e.p || (e.v && e.v.length > 4 && !known(i)
    ? copies.get(e.v) || copies.set(e.v, data(e.type, e.v)).get(e.v)
    : inNodes(e.type, nodes(e).map(save)))
  return { type, p: indexed(p, i, type), r: e.r }
}
export const genUnary = (op, e) => ({
  type: e.type,
  n: nodes(e).map(n => op == '+' ? n : op == '!' ? node(I32_EQZ, n) : op == '~' ? node(I32_XOR, n, int(-1))
    : n.type == F32 ? neg(n) : node(I32_SUB, int(0), n))
})
export const genBinary = (op, type, l, r) => ({ type, n: operation(op, l.type, r.type, nodes(l), nodes(r)) })

// Stores an expression in a place, `fresh` if the expression cannot refer to it. Returns the nodes if they are known.
const assignTo = (p, e, fresh) => {
  if (p.base && e.p?.base && count(p.type) > BULK) return bulk(p, e.p)
  let n = nodes(e)
  if (!fresh && n.length > 1) n = n.map(save)
  write(p, n)
  if (n.length > 1) return n
}
// `op` is '' for =. With `post`, the result is the old value, which is saved only if it is used.
export const genAssign = (target, op, e, post) => {
  const { type, p } = target
  written.add(target.r)
  if (!op) {
    const n = assignTo(p, e)
    return n ? { type, n } : { type, p }
  }
  const right = nodes(e), old = read(p).map(share), result = operation(op, type, e.type, old, right).map(save)
  const value = { type, n: result }
  if (post) {
    const hole = []
    code.push(hole)
    value.n = null
    value.f = () => {
      const saved = code
      code = hole
      value.n = old.map(save)
      code = saved
      return value.n
    }
  }
  write(p, result)
  return value
}

// `test ? a : b`, where `a` and `b` are the captured code and a function that returns the nodes.
const choose = (test, [first, a], [second, b]) => {
  const x = a(), y = b()
  if (!first.length && !second.length && [...x, ...y].reduce((n, t) => n + t.cost, 0) <= 12) {
    if (x.length > 1) test = share(test)
    return x.map((n, i) => select(test, n, y[i]))
  }
  const results = x.map(n => allocate(n.type)), set = (n, i) => setLocal(results[i], n)
  emit(test)
  open(IF)
  code.push(first)
  x.map(set)
  code.push(ELSE, second)
  y.map(set)
  close()
  return results.map(i => local(i))
}
// a and b: the captured code and value of each side.
export const genCond = (test, [a, x], [b, y]) => {
  if (test.v && x.v && y.v) {
    code.push(test.v[0] ? a : b)
    return test.v[0] ? x : y
  }
  return { type: x.type, n: choose(nodes(test)[0], [a, () => nodes(x)], [b, () => nodes(y)]) }
}
export const genLogic = (op, l, [c, r]) => {
  const and = op == '&&', type = l.type
  if (l.v) {
    if (!l.v[0] == and) return { type, v: [+!and] }
    code.push(c)
    return r.v ? { type, v: [+!!r.v[0]] } : r
  }
  const right = [c, () => [nodes(r)[0]]], other = [[], () => [int(+!and)]]
  return { type, n: choose(nodes(l)[0], and ? right : other, and ? other : right) }
}

// Adds captured code.
export const genCode = c => code.push(c)

export const genConstruct = (type, args) => {
  const { base, cols, rows } = type, n = count(type), from = args[0].type
  // Arguments of arrays and structs have the right types already.
  const all = args.flatMap(a => {
    const bases = flat(a.type)
    return base ? nodes(a).map((x, i) => cast(x, bases[i], base)) : nodes(a)
  })
  if (!base) return { type, n: all }
  if (all.length < 2) {
    const x = n > 1 ? share(all[0]) : all[0]
    return { type, n: fill(n, i => cols < 2 || floor(i / rows) == i % rows ? x : float(0)) }
  }
  return {
    type,
    n: fill(n, i => {
      if (cols < 2 || from.cols < 2) return all[i]
      const c = floor(i / rows), r = i % rows
      return c < from.cols && r < from.rows ? all[c * from.rows + r] : float(c == r)
    })
  }
}

export const genCall = (fn, args, type) => {
  const compute = intrinsic(fn), { params } = fn
  const values = args.map((a, i) => isOut(params[i]) ? (written.add(a.r), a.p) : nodes(a))
  if (compute) return { type, n: compute(values, type, args.map(a => a.type)) }

  const callee = fn.builtin && !fn.text ? importFunction('env', signature(fn), ...interfaceOf(fn), fn) : recordOf(fn)
  const { paramsAt, resultsAt } = callee
  passAll(values.flatMap((v, i) => !isIn(params[i]) ? [] : v.cell ? read(v) : v), paramsAt)
  code.push(CALL, callee)
  fx++

  const results = resultsAt != null ? callee.results.map((t, i) => load(t, resultsAt + i * 4))
    : callee.results.map(t => allocate(t)).reverse().map(i => (code.push(LOCAL_SET, ...uleb(i)), local(i))).reverse()
  // A check, kept at the end if the function can discard, which is known then.
  if (!callee.module) {
    ;(current.calls ||= []).push(callee)
    code.push({ d: callee, f: current })
  }
  let from = count(type)
  values.map((v, i) => isOut(params[i]) && write(v, results.slice(from, from += count(v.type))))
  return { type, n: results.slice(0, count(type)) }
}

// ---- Statements ----

// Declares a variable. For globals, `captured` is the code of the initializer. Other globals get their memory when used.
// `fold`: a local variable with a constant initializer is constant if the program never writes to it.
export const genVar = (v, init, captured = [], fold) => {
  if (v.quals.const && v.value) return
  if (current != reset) {
    const values = fold && init?.v && !needsMemory(v) && init.v, p = newVariable(v, values)
    // Its initializer is only needed if it is written to.
    if (values) code.push({ w: v, c: capture(() => assignTo(p, init, true))[0] })
    else init ? assignTo(p, init, true) : clear(p)
  }
  else if (isInterface(v)) storage(v)
  else if (init && !v.value) {
    v.uses = reset.uses
    v.code = [captured, capture(() => assignTo(storage(v), init, true))[0]]
  }
  reset.uses = new Set
}

// Passes parameters or results, on the stack or in memory.
const passAll = (nodes, offset) => nodes.map((n, i) => offset != null ? store(n, offset + i * 4) : emit(n))
// Returns from the current function with the given nodes, or zeros.
const leave = (nodes = current.results.map(t => constant(t, 0))) => {
  passAll(nodes, current.resultsAt)
  code.push(RETURN)
}
export const genReturn = e => {
  const { fn } = current
  leave([...e ? nodes(e) : flat(fn.type).map(base => ofBase(base, 0)), ...fn.params.filter(isOut).flatMap(p => read(places.get(p)))])
}
export const genBreak = () => branch(BR, breaks.at(-1))
export const genContinue = () => branch(BR, continues.at(-1))
export const genDiscard = () => {
  current.discards = 1
  code.push(I32_CONST, 1, GLOBAL_SET, 0)
  leave()
}

// `then` and `other` parse the two sides; `other` does nothing if there is no else.
export const genIf = (test, then, other) => {
  emit(nodes(test)[0])
  open(IF)
  then()
  const at = code.push(ELSE)
  other()
  if (code.length == at) code.pop()
  close()
}

// Each function parses one part, in the order of the source: the test, which returns null if there is none, the
// update, if not `isDo`, and the body. A `do` loop has its body first.
export const genLoop = (isDo, test, update, body) => {
  const exit = open(BLOCK), top = open(LOOP), next = {}
  const check = () => releasing(() => {
    const e = test()
    if (e && !(e.v && e.v[0])) {
      emit(node(I32_EQZ, nodes(e)[0]))
      branch(BR_IF, exit)
    }
  })
  if (!isDo) check()
  const [after] = update ? capture(() => releasing(update)) : [[]]
  breaks.push(exit)
  continues.push(next)
  open(BLOCK, next)
  body()
  close()
  breaks.pop()
  continues.pop()
  if (isDo) check()
  code.push(after)
  branch(BR, top)
  close()
  close()
}

// The parser calls genCase() at each label, and the code that follows goes to that case.
export const genSwitch = value => {
  const s = { n: save(nodes(value)[0]), exit: {}, outer: code, cases: [] }
  breaks.push(s.exit)
  code = []
  return s
}
export const genCase = (s, test) => s.cases.push({ test, code: code = [] })
export const genSwitchEnd = ({ n, exit, outer, cases }) => {
  code = outer
  open(BLOCK, exit)
  // One block per case, the first innermost. Leaving a block enters the body of its case.
  const labels = cases.map(() => open(BLOCK)).reverse()
  let other = exit
  cases.map(({ test }, i) => {
    if (test == null) return other = labels[i]
    emit(node(I32_EQ, n, int(test)))
    branch(BR_IF, labels[i])
  })
  branch(BR, other)
  for (const c of cases) {
    close()
    code.push(c.code)
  }
  close()
  breaks.pop()
}

// ---- Functions ----

// Types of the WebAssembly parameters and results of a function.
const interfaceOf = fn => {
  const types = vars => vars.flatMap(p => flat(p.type).map(wasmType))
  return [types(fn.params.filter(isIn)), types([fn, ...fn.params.filter(isOut)])]
}
// paramsAt and resultsAt are the offsets of parameters and results in memory, or null if they are passed directly.
const describe = fn => {
  const [params, results] = interfaceOf(fn), spill = types => types.length > MAX_SIGNATURE ? reserve(types.length) : null
  return { fn, params, results, paramsAt: spill(params), resultsAt: spill(results), uses: new Set }
}
const recordOf = fn => functions.get(fn) || functions.set(fn, describe(fn)).get(fn)
const direct = (types, offset) => offset == null ? types : []

// Makes `f` the function being compiled. Only the reset function is returned to, so only its state is kept.
const enter = f => {
  if (current == reset) reset.state = [code, locals, live, held, free]
  current = f
  ;[code, locals, live, held, free] = f.state || [[], [...direct(f.params, f.paramsAt)], [], [], {}]
  breaks = []
  continues = []
}
const finish = f => {
  code.push(END)
  f.code = code
  f.locals = locals.slice(direct(f.params, f.paramsAt).length)
}

export const genFunction = fn => {
  const f = recordOf(fn), { paramsAt } = f
  enter(f)
  let from = 0
  for (const p of fn.params) {
    const { type } = p, n = count(type)
    if (!isIn(p)) clear(newVariable(p))
    else {
      const passed = paramsAt != null ? inMemory(type, paramsAt + from * 4) : inLocals(type, fill(n, i => from + i))
      if (!passed.base && needsMemory(p)) write(newVariable(p), read(passed))
      else places.set(p, passed)
      from += n
    }
  }
}
export const genFunctionEnd = () => {
  const f = current
  genReturn()
  finish(f)
  enter(reset)
}

// ---- Module ----

// `names`: those of variables that may be indexed by a non-constant. More can be added until the end.
export const genBegin = names => {
  memoryEnd = 0
  segments = []
  functions = new Map
  imports = new Map
  places = new Map
  layout = []
  globals = []
  copies = new Map
  written = new Set
  copied = new Set
  indexedNames = names
  fx = 0
  current = null
  enter(reset = { params: [], results: [], uses: new Set })
}

// Code: bytes, nested code, CLOSE, branches, functions, checks for discards, variables that may be constants and code
// that sets them, and blocks.
const encode = (c, out, blocks) => {
  for (const b of c) {
    if (typeof b == 'number') out.push(b)
    else if (b.length != null) encode(b, out, blocks)
    else if (b == CLOSE) blocks.pop()
    else if (b.br) out.push(...uleb(blocks.length - 1 - blocks.lastIndexOf(b.br)))
    else if (b.results) out.push(...uleb(b.index))
    else if (b.d) b.d.discards && out.push(...b.f.check ||= checkFor(b.f))
    else if (b.g) out.push(...written.has(b.g) ? b.a : constant(b.t, b.x).bytes)
    else if (b.w) written.has(b.w) && encode(b.c, out, blocks)
    else blocks.push(b)
  }
  return out
}
// After a call in `f` to a function that discards: returns if it did.
const checkFor = f => {
  const saved = [code, current]
  code = [GLOBAL_GET, 0, IF, 0x40]
  current = f
  leave()
  code.push(END)
  const check = code
  ;[code, current] = saved
  return check
}

const assemble = (imported, defined, exported) => {
  const text = s => sized([...new TextEncoder().encode(s)])
  const section = (id, items) => [id].concat(sized(vector(items)))
  const types = []
  const typeOf = f => {
    const type = [0x60, ...vector(direct(f.params, f.paramsAt)), ...vector(direct(f.results, f.resultsAt))]
    const i = types.findIndex(t => `${t}` == type)
    return uleb(i < 0 ? types.push(type) - 1 : i)
  }
  const importEntries = imported.map(f => [...text(f.module), ...text(f.name), 0, ...typeOf(f)])
  const functionTypes = defined.map(typeOf)
  return new Uint8Array([
    0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...section(1, types),
    ...section(2, importEntries),
    ...section(3, functionTypes),
    ...section(5, [[0, ...uleb(ceil(memoryEnd / 65536) || 1)]]),
    ...section(6, [[I32, 1, I32_CONST, 0, END]]),
    ...section(7, [[...text('memory'), 2, 0], [...text('discarded'), 3, 0],
      ...exported.map(({ name, callee }) => [...text(name), 0, ...uleb(callee.index)])]),
    ...section(10, defined.map(f => sized(encode(f.code, vector(f.locals.map(t => [1, t])), [])))),
    ...section(11, segments)
  ])
}

// Finishes the module. `available` are the functions defined in the source; `exports` as for compile(). `compileBody`
// compiles a function from define() that is used.
export const genEnd = (available, { exports } = {}, compileBody) => {
  const isMain = f => f.name == 'main', matches = (f, name) => f.name == name || signature(f) == name
  const entries = available.filter(exports ? f => exports.some(name => matches(f, name)) : available.some(isMain) ? isMain : () => true)

  // What the exports use, and the globals that it needs to be set.
  const reached = new Set, used = new Set
  const walk = c => {
    for (const b of c) if (typeof b == 'object') b.length != null ? walk(b) : b.results && reach(b)
  }
  const reach = f => {
    if (reached.has(f)) return
    reached.add(f)
    if (!f.code && f.fn?.text) compileBody(f.fn)
    f.uses?.forEach(v => used.add(v))
    if (f.code) walk(f.code)
  }
  entries.map(fn => reach(functions.get(fn)))
  // The globals to set: those with an initializer that is not constant, and others that are written.
  for (let i = globals.length; i--;) if (used.has(globals[i])) globals[i].uses?.forEach(v => used.add(v))
  const sets = globals.filter(v => used.has(v) && (v.code || written.has(v) && !isInterface(v) && (v.value || SAFE))).map(v => {
    const { type, value } = v, p = places.get(v)
    return v.code || capture(() => value ? value.length > BULK ? bulk(p, data(type, value)) : write(p, constants(type, value)) : clear(p))[0]
  })
  const resets = sets.length
  if (resets) {
    code = sets
    finish(reset)
    reach(reset)
  }
  for (const v of copied) if (!written.has(v)) data(v.type, v.value, places.get(v).offset)
  // Which functions can discard.
  for (let again = 1; again;) {
    again = 0
    for (const f of reached) if (!f.discards && f.calls?.some(g => g.discards)) f.discards = again = 1
  }

  const wrappers = []
  const exported = entries.map(fn => {
    const inner = functions.get(fn), { params, results, paramsAt, resultsAt, discards } = inner
    let callee = inner
    if (resets || discards) {
      enter(callee = { params, results, paramsAt, resultsAt })
      if (discards) code.push(I32_CONST, 0, GLOBAL_SET, 0)
      if (resets) code.push(CALL, reset)
      direct(params, paramsAt).map((_, i) => emit(local(i)))
      code.push(CALL, inner)
      finish(callee)
      wrappers.push(callee)
    }
    const name = available.some(f => f != fn && f.name == fn.name) || /^(memory|discarded)$/.test(fn.name) ? signature(fn) : fn.name
    return { name, fn, callee, paramsAt, resultsAt }
  })

  const imported = [...reached].filter(f => f.module), defined = [...reached].filter(f => !f.module).concat(wrappers)
  ;[...imported, ...defined].map((f, i) => f.index = i)
  return {
    bytes: assemble(imported, defined, exported),
    globals: layout,
    imports: imported.filter(f => f.fn).map(({ name, fn }) => ({ name, fn })),
    exports: exported.map(({ callee, ...rest }) => rest)
  }
}

// Instantiates the result of compile(). `env` has the functions listed in its `imports`.
// get(name) and set(name, values) access globals as flat arrays of numbers.
export const instantiate = async ({ bytes, globals }, env = {}) => {
  const { instance } = await WebAssembly.instantiate(bytes, { math: Math, env }), { exports } = instance, { memory } = exports
  // Calls view.get* or view.set* for each scalar of a global.
  const access = (name, values) => {
    const g = globals.find(g => g.name == name), bases = flat(g.type), view = new DataView(memory.buffer)
    const result = []
    for (let i = 0, at = g.offset; i < bases.length; i++, at += 4) {
      const base = bases[i]
      // setInt32 stores the same bits as setUint32.
      if (values) base == 'float' ? view.setFloat32(at, values[i], true) : view.setInt32(at, values[i], true)
      else result.push(base == 'float' ? view.getFloat32(at, true) : base == 'uint' ? view.getUint32(at, true) : view.getInt32(at, true))
    }
    return result
  }
  return { instance, memory, exports, get: name => access(name), set: (name, values) => void access(name, Array.isArray(values) ? values : [values]) }
}
