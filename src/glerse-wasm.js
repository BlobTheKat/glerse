// glerse-wasm: glerse IR -> WebAssembly module.
//
//   import { parse, builtins } from 'glerse'
//   import { compile, instantiate } from 'glerse/wasm'
//   const shader = await instantiate(compile(parse(source, builtins.es300Fragment)), {
//     'texture(sampler2D,vec2)': (sampler, u, v) => [r, g, b, a]
//   })
//   shader.set('uTime', 1.5)
//   shader.exports.main()
//   shader.get('color')  // [r, g, b, a]
//
// Values are flattened to scalars in the same order as `value` in the IR: matrices by column, arrays and structs
// concatenated. Each scalar is an f32 or an i32 (int, uint, bool as 0 or 1, sampler as a handle chosen by the host).
//
// Memory: globals are at fixed byte offsets in the exported `memory`, 4 bytes per scalar without padding (not std140).
//
// Functions: parameters are the scalars of `in` and `inout` parameters. Results are those of the return value, then of
// `out` and `inout` parameters. Beyond 1000 scalars, the limit of engines, they are passed in memory instead.
//
// Every call of an export is one shader invocation: it first resets globals that are neither inputs, outputs nor
// uniforms. Outputs keep their value until written, so the host can preset them, e.g. gl_FragDepth.
// The exported global `discarded` is 1 if the last call of a function that can `discard` did so.
//
// Imports: `math` is the JS Math object, or anything with the same (f64) functions. `env` has the built-ins that only
// the host can provide: those without a body that are not part of the language, i.e. textures, derivatives and
// prototypes from define(). They are named by signature, e.g. 'dFdx(vec3)', and follow the convention above.
//
// Build switches, as in glerse.js: plain constants, so that the minifier removes whatever they disable.

// true: type errors that the parser does not check throw a TypeError.
// false: no checks, for a smaller library. Incorrect programs are undefined behaviour, but usually give an invalid module.
const STRICT = true

// true: where GLSL leaves the outcome undefined, shaders still behave predictably. Indices are clamped, x % 0 is 0, and
// variables start at 0.
// false: faster shaders. Indices out of range access other variables or trap, x % 0 traps for scalars, and variables start
// with leftover values. Everything that GLSL ES 3.00 defines is the same. That includes x / 0 and the smallest int / -1,
// which must not trap, and v % w, where one component that is 0 must not affect the others.
const SAFE = true

const MAX_SIGNATURE = 1000  // limit of parameters and results in the WebAssembly JS API
const MAX_LOCALS = 64       // variables with more scalars than this are kept in memory
const BULK = 16             // copy more scalars than this with memory.copy

const { floor, ceil, max, min, PI } = Math
const fill = (n, f) => {
  const a = []
  for (let i = 0; i < n; i++) a.push(f(i))
  return a
}
const error = message => { throw TypeError(message) }

// ---- WebAssembly encoding: plain constants, so that the minifier inlines them ----

const I32 = 0x7f, F32 = 0x7d, F64 = 0x7c
const BLOCK = 0x02, LOOP = 0x03, IF = 0x04, ELSE = 0x05, END = 0x0b, BR = 0x0c, BR_IF = 0x0d, RETURN = 0x0f, CALL = 0x10
const SELECT = 0x1b, LOCAL_GET = 0x20, LOCAL_SET = 0x21, GLOBAL_GET = 0x23, GLOBAL_SET = 0x24, I32_CONST = 0x41, F32_CONST = 0x43
const I32_EQZ = 0x45, I32_EQ = 0x46, I32_NE = 0x47, I32_LT_S = 0x48, I32_LT_U = 0x49, I32_GT_U = 0x4b, I32_GE_U = 0x4f
const F32_EQ = 0x5b, F32_NE = 0x5c, F32_LT = 0x5d, F32_GT = 0x5e, F32_GE = 0x60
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
const list = items => uleb(items.length).concat(...items)
const FLOAT = new Float32Array(1), INT = new Int32Array(FLOAT.buffer)
const scalarBytes = (type, value) => {
  if (type == F32) FLOAT[0] = value
  else INT[0] = value
  const x = INT[0]
  return [x & 255, x >> 8 & 255, x >> 16 & 255, x >>> 24]
}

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
const wasmType = base => base == 'float' ? F32 : I32
const same = (a, b, what) => a.name != b.name && error(`Type mismatch in ${what}: ${a.name} and ${b.name}`)

const signature = fn => `${fn.name}(${fn.params.map(p => p.type.name)})`
const isOut = p => p.quals.out || p.quals.inout
const isIn = p => !p.quals.out

// ---- Scalar nodes ----
// Expressions are compiled to one tree of these per scalar: the code of `args`, then `bytes`. Trees are pure and never
// trap; anything with an effect is emitted right away. (If not SAFE, % and loads can trap, but choose() never evaluates
// those speculatively.) A tree used twice has to go through share(), and one used after a
// later effect through save(). `fixed` is 1 for variables, and 2 for constants and temporaries, which never change.

const tree = (type, args, bytes, cost = 1) => ({ type, args, bytes, cost: args.reduce((n, a) => n + a.cost, cost) })
const constant = (type, value) => ({
  ...tree(type, [], type == F32 ? [F32_CONST, ...scalarBytes(F32, value)] : [I32_CONST, ...sleb(value | 0)]),
  value: type == F32 ? value : value | 0, fixed: 2
})
const int = value => constant(I32, value)
const float = value => constant(F32, value)
const ofBase = (base, value) => constant(wasmType(base), value)
const isConst = n => n.value != null

// Only what keeps indices constant and literals short. Engines do the rest.
const FOLD = {
  [I32_ADD]: (a, b) => a + b, [I32_SUB]: (a, b) => a - b, [I32_MUL]: Math.imul,
  [F32_NEG]: a => -a, [F32_CONVERT_S]: a => a, [F32_CONVERT_U]: a => a >>> 0
}
const node = (op, ...args) => {
  const type = op >= F32_ABS && op <= F32_DEMOTE || op == F32_REINTERPRET ? F32 : op == F64_PROMOTE ? F64 : I32
  return FOLD[op] && args.every(isConst) ? constant(type, FOLD[op](...args.map(a => a.value)))
    : tree(type, args, op > 255 ? [op >> 8, op & 255] : [op])
}
const select = (test, a, b) => tree(a.type, [a, b, test], [SELECT])
const load = (type, offset, address = int(0)) => tree(type, [address], [type == F32 ? 0x2a : 0x28, 2, ...uleb(offset)])

const unary = op => x => node(op, x), both = op => (a, b) => node(op, a, b)
const add = both(F32_ADD), sub = both(F32_SUB), mul = both(F32_MUL), div = both(F32_DIV)
const least = both(F32_MIN), most = both(F32_MAX), and = both(I32_AND), or = both(I32_OR)
const clamp = (x, a, b) => least(most(x, a), b)
const sqrt = unary(F32_SQRT), neg = unary(F32_NEG), toBits = unary(I32_REINTERPRET), fromBits = unary(F32_REINTERPRET)
const mask = (x, bits) => and(x, int(bits)), shl = (x, n) => node(I32_SHL, x, int(n)), shr = (x, n) => node(I32_SHR_U, x, int(n))

// ---- Function being compiled ----

// An entry of `code` is a byte, or an object with the `index` of a function, which is known only at the end.
let code, depth
let locals, live, free    // types of all locals; indices of those in use, and by type of those that can be reused
let current               // see describe()
let breaks, continues     // label depths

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
const local = (index, fixed = 2) => ({ ...tree(locals[index], [], [LOCAL_GET, ...uleb(index)]), fixed })
const setLocal = (index, n) => { emit(n); code.push(LOCAL_SET, ...uleb(index)) }
const store = (n, offset, address = int(0)) => {
  emit(address)
  emit(n)
  code.push(n.type == F32 ? 0x38 : 0x36, 2, ...uleb(offset))
}

// Temporaries are set once, and live until the end of the statement.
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

const inMemory = (type, offset, base = int(0)) => ({
  type, offset, base,
  cell: i => ({ get: () => load(wasmType(flat(type)[i]), offset + i * 4, base), set: n => store(n, offset + i * 4, base) })
})
const inLocals = (type, indices) => ({ type, cell: i => ({ get: () => local(indices[i], 1), set: n => setLocal(indices[i], n) }) })
const inNodes = (type, nodes) => ({ type, cell: i => ({ get: () => nodes[i] }) })

// Part of a place, starting at a scalar.
const part = (p, type, from) => p.base ? inMemory(type, p.offset + from * 4, p.base) : { type, cell: i => p.cell(from + i) }

const read = p => fill(count(p.type), i => p.cell(i).get())
const write = (p, nodes) => nodes.map((n, i) => {
  const cell = p.cell(i)
  STRICT && !cell.set ? error('Assignment to a constant or temporary value') : cell.set(n)
})

// memory.copy if `from` is a place, otherwise memory.fill with 0.
const bulk = (to, from) => {
  const isCopy = !SAFE || from
  const address = p => node(I32_ADD, p.base, int(p.offset))
  ;[address(to), isCopy ? address(from) : int(0), int(count(to.type) * 4)].map(emit)
  code.push(0xfc, ...isCopy ? [10, 0, 0] : [11, 0])
}
// Gives a variable without an initializer its value.
const clear = p => !SAFE || (p.base ? bulk(p) : write(p, flat(p.type).map(base => ofBase(base, 0))))

const indexed = e => {
  const object = place(e.object), t = object.type, stride = count(e.type)
  const last = (t.size || (t.cols > 1 ? t.cols : t.rows)) - 1
  let i = value(e.index)[0]
  if (STRICT && i.type != I32) error('Index is not an integer')
  // Also if not SAFE: code that is never reached must still compile.
  if (isConst(i)) return part(object, e.type, min(i.value >>> 0, last) * stride)
  i = save(i)
  if (object.base) {
    const bytes = node(I32_MUL, SAFE ? select(node(I32_LT_U, i, int(last)), i, int(last)) : i, int(stride * 4))
    // save() emits code, so choose() uses a branch: this load is not evaluated unless the program does so.
    return inMemory(e.type, object.offset, save(isConst(object.base) ? bytes : node(I32_ADD, object.base, bytes)))
  }
  // Not in memory: choose among all elements. The last one is used if the index is out of range.
  const is = k => node(SAFE && k == last ? I32_GE_U : I32_EQ, i, int(k))
  return {
    type: e.type,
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
  if (kind == 'ref') return storage(e.ref)
  if (kind == 'field') return part(place(object), type, object.type.fields.slice(0, index).flatMap(f => flat(f.type)).length)
  if (kind == 'index') return indexed(e)
  if (kind == 'swizzle') {
    const p = place(object)
    return { type, cell: i => p.cell(e.indices[i]) }
  }
  return inNodes(type, value(e).map(save))
}

// ---- Module being compiled ----

let memoryEnd, segments   // end of the static memory, and the encoded initial data in it
let functions, imports    // Maps from functions and import names to { index, params, results, ... }
let globals               // Map from globalKey() to the variable
let written, dynamic      // variables that are assigned to, and that are indexed by a non-constant
let owned                 // parameters and local variables
let effects               // expressions that can change a variable
let places                // Map from variables to places. Those of local variables are only valid in their function

const reserve = n => (memoryEnd += n * 4) - n * 4
const data = (type, values, offset = reserve(values.length)) => {
  segments.push([0, ...int(offset).bytes, END, ...sized(values.flatMap((v, i) => scalarBytes(wasmType(flat(type)[i]), v)))])
  return inMemory(type, offset)
}

// Built-in variables are identified by name, as `invariant` replaces them by a copy.
const globalKey = v => owned.has(v) || !v.builtin ? v : v.name || `block ${v.type.name}`
// Set or read by the host.
const isInterface = ({ quals, builtin, init }) => quals.in || quals.out || quals.inout || quals.uniform || builtin && !init
const isConstant = v => v.value && (v.quals.const || !owned.has(v) && !isInterface(v) && !written.has(globalKey(v)))
const constants = v => v.value.map((x, i) => ofBase(flat(v.type)[i], x))

const storage = v => {
  const key = globalKey(v)
  // Everything else has a place already.
  if (!places.has(key)) places.set(key, v.value.length > 4 && dynamic.has(key) ? data(v.type, v.value) : inNodes(v.type, constants(v)))
  return places.get(key)
}
const needsMemory = v => count(v.type) > (dynamic.has(v) ? 4 : MAX_LOCALS)
const newVariable = v => {
  const { type } = v
  const p = needsMemory(v) ? inMemory(type, reserve(count(type))) : inLocals(type, flat(type).map(base => allocate(wasmType(base))))
  places.set(v, p)
  return p
}

const importFunction = (module, name, params, results, fn) => {
  const key = module + name
  if (!imports.has(key)) imports.set(key, { module, name, params, results, fn })
  return imports.get(key)
}
const math = (name, ...args) => node(F32_DEMOTE,
  tree(F64, args.map(unary(F64_PROMOTE)), [CALL, importFunction('math', name, args.map(() => F64), [F64])], 20))

// ---- Operators ----

const cast = (n, from, to) => from == to ? n
  : to == 'float' ? node(from == 'uint' ? F32_CONVERT_U : F32_CONVERT_S, n)
  : to == 'bool' ? from == 'float' ? node(F32_NE, n, float(0)) : node(I32_NE, n, int(0))
  : from == 'float' ? node(to == 'uint' ? I32_TRUNC_U : I32_TRUNC_S, n)
  : n

const OPERATORS = '== != < > <= >= + - * / % & | ^ << >> ^^'.split` `
// Opcodes of the same operators for int. Those for uint follow directly if they differ, which UNSIGNED has a bit for.
const INTEGER = [0x46, 0x47, 0x48, 0x4a, 0x4c, 0x4e, 0x6a, 0x6b, 0x6c, 0x6d, 0x6f, 0x71, 0x72, 0x73, 0x74, 0x75, 0x47]
const UNSIGNED = 0b1000011000111100

// isScalar: whether this is all of the operation, rather than one component.
const operate = (op, base, a, b, isScalar) => {
  const i = OPERATORS.indexOf(op)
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
const dot = (a, b) => a.map((x, i) => mul(x, b[i])).reduce(add)

const binary = (op, lt, rt, l, r) => {
  if (op == '==' || op == '!=') {
    STRICT && same(lt, rt, `'${op}'`)
    const equal = l.map((x, i) => operate('==', flat(lt)[i], x, r[i])).reduce(and)
    return [op == '==' ? equal : node(I32_EQZ, equal)]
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
  return each((a, b) => operate(op, base, a, b, l.length + r.length < 3), l, r)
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
componentwise('sqrt', 'G', sqrt)
componentwise('abs', 'G', unary(F32_ABS))
componentwise('ceil', 'G', unary(F32_CEIL))
componentwise('floor', 'G', unary(F32_FLOOR))
componentwise('trunc', 'G', unary(F32_TRUNC))
// GLSL lets round() choose the direction of halves.
componentwise('round roundEven', 'G', unary(F32_NEAREST))
componentwise('inversesqrt', 'G', x => div(float(1), sqrt(x)))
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
  const t = share(clamp(div(sub(x, a), sub(b, a)), float(0), float(1)))
  return mul(mul(t, t), sub(float(3), mul(float(2), t)))
})
componentwise('isnan', 'G', x => node(F32_NE, x = share(x), x))
componentwise('isinf', 'G', x => node(F32_EQ, node(F32_ABS, x), float(Infinity)))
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
componentwise('not', 'C', unary(I32_EQZ))

const length = a => a.length > 1 ? sqrt(dot(a = a.map(share), a)) : node(F32_ABS, a[0])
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
  const front = share(node(F32_LT, dot(reference, i), float(0)))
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
  const total = share(node(F32_LT, k, float(0))), s = share(add(mul(eta, d), sqrt(k)))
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
const fixed = (low, size) => x => node(I32_TRUNC_S, node(F32_NEAREST, mul(clamp(x, float(low), float(1)), float(size))))
whole('packSnorm2x16', '2', pack(fixed(-1, 32767)))
whole('packUnorm2x16', '2', pack(fixed(0, 65535)))
whole('unpackUnorm2x16', 'u', unpack(x => div(node(F32_CONVERT_S, x), float(65535))))
whole('unpackSnorm2x16', 'u', unpack(x => most(div(node(F32_CONVERT_S, node(I32_SHR_S, shl(x, 16), int(16))), float(32767)), float(-1))))
// Half floats: adding a float of the right magnitude makes the hardware round the mantissa to 10 bits.
whole('packHalf2x16', '2', pack(x => {
  x = share(x)
  const bits = share(toBits(x)), doubled = share(shl(bits, 1)), exponent = share(mask(doubled, 0xff000000))
  const bias = select(node(I32_LT_U, exponent, int(0x71000000)), int(0x71000000), exponent)
  const scaled = mul(mul(node(F32_ABS, x), float(2 ** 112)), float(2 ** -110))
  const rounded = share(toBits(add(fromBits(node(I32_ADD, shr(bias, 1), int(0x07800000))), scaled)))
  const half = node(I32_ADD, mask(shr(rounded, 13), 0x7c00), mask(rounded, 0xfff))
  return or(mask(shr(bits, 16), 0x8000), select(node(I32_GT_U, doubled, int(0xff000000)), int(0x7e00), half))
}))
whole('unpackHalf2x16', 'u', unpack(h => {
  h = share(h)
  const magnitude = share(mask(h, 0x7fff))
  const normal = mul(fromBits(node(I32_ADD, shl(magnitude, 13), int(0x70000000))), float(2 ** -112))
  const subnormal = mul(node(F32_CONVERT_S, magnitude), float(2 ** -24))
  return fromBits(or(toBits(select(node(I32_LT_U, magnitude, int(0x400)), subnormal, normal)), shl(mask(h, 0x8000), 16)))
}))
// The only one with an `out` parameter: its second argument is a place.
whole('modf', 'GG', ([x, to]) => {
  x = x.map(save)
  const integers = x.map(a => save(node(F32_TRUNC, a)))
  write(to, integers)
  return subtract(x, integers)
})

const intrinsic = fn => fn.builtin && !fn.body && INTRINSICS.get(signature(fn))

// ---- Expressions ----

// Evaluates arguments from left to right. Those for which isPlace(i) is true give a place instead of nodes.
const operands = (args, isPlace) => {
  const last = args.findLastIndex(e => effects.has(e))
  return args.map((e, i) => isPlace?.(i) ? place(e) : i < last ? value(e).map(save) : value(e))
}

const isLocation = e => e.kind == 'ref' || /^(field|index)$/.test(e.kind) && isLocation(e.object)

// Stores an expression in a place, `fresh` if the expression cannot refer to it. Returns the nodes if they are known.
const assignTo = (p, e, fresh) => {
  STRICT && same(p.type, e.type, 'assignment')
  const from = p.base && count(p.type) > BULK && isLocation(e) && place(e)
  if (from?.base) return bulk(p, from)
  let nodes = from ? read(from) : value(e)
  if (!fresh && nodes.length > 1) nodes = nodes.map(save)
  write(p, nodes)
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
  let x, y
  const first = capture(() => x = a()), second = capture(() => y = b())
  if (!first.length && !second.length && [...x, ...y].reduce((n, t) => n + t.cost, 0) <= 12) {
    if (x.length > 1) test = share(test)
    return x.map((n, i) => select(test, n, y[i]))
  }
  const results = x.map(n => allocate(n.type)), set = (n, i) => setLocal(results[i], n)
  emit(test)
  open(IF)
  code = code.concat(first)
  x.map(set)
  code.push(ELSE)
  code = code.concat(second)
  y.map(set)
  close()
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

const call = ({ fn, args, type }) => {
  const compute = intrinsic(fn), { params } = fn
  const values = operands(args, i => isOut(params[i]))
  if (compute) return compute(values, type, args.map(a => a.type))

  if (STRICT && !fn.body && !fn.builtin) error(`Function '${signature(fn)}' has no body`)
  const callee = functions.get(fn) || importFunction('env', signature(fn), ...interfaceOf(fn), fn)
  const { paramsAt, resultsAt } = callee
  passAll(values.flatMap((v, i) => !isIn(params[i]) ? [] : v.cell ? read(v) : v), paramsAt)
  code.push(CALL, callee)

  const results = resultsAt != null ? callee.results.map((t, i) => load(t, resultsAt + i * 4))
    : callee.results.map(allocate).reverse().map(i => (code.push(LOCAL_SET, ...uleb(i)), local(i))).reverse()
  if (callee.discards) {
    code.push(GLOBAL_GET, 0)
    open(IF)
    leave()
    close()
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
  unary: ({ op, arg }) => value(arg).map(n => op == '+' ? n : op == '!' ? node(I32_EQZ, n) : op == '~' ? node(I32_XOR, n, int(-1))
    : n.type == F32 ? neg(n) : node(I32_SUB, int(0), n)),
  binary: ({ op, left, right }) => op == ',' ? (evaluate(left), value(right))
    : op == '&&' ? choose(condition(left), () => [condition(right)], () => [int(0)])
    : op == '||' ? choose(condition(left), () => [int(1)], () => [condition(right)])
    : binary(op, left.type, right.type, ...operands([left, right]))
}
// Returns the nodes of an expression, after emitting its effects.
const value = e => EXPRESSIONS[e.kind] ? EXPRESSIONS[e.kind](e) : read(place(e))

const condition = e => STRICT && e.type.name != 'bool' ? error(`Expected a bool, not ${e.type.name}`) : value(e)[0]

// Evaluates an expression for its effects only.
const evaluate = e => {
  if (e.kind == 'assign') assign(e)
  else if (e.op == ',') evaluate(e.left), evaluate(e.right)
  else if (effects.has(e)) value(e)
}

// ---- Statements ----

// Passes parameters or results, on the stack or in memory.
const passAll = (nodes, offset) => nodes.map((n, i) => offset != null ? store(n, offset + i * 4) : emit(n))

// Returns from the current function with the given nodes, or zeros.
const leave = (nodes = current.results.map(t => constant(t, 0))) => {
  passAll(nodes, current.resultsAt)
  code.push(RETURN)
}
const returnValue = e => {
  const { fn } = current
  STRICT && e && same(fn.type, e.type, `'return'`)
  leave([...e ? value(e) : flat(fn.type).map(base => ofBase(base, 0)), ...fn.params.filter(isOut).flatMap(p => read(places.get(p)))])
}

const block = body => releasing(() => body.map(statement))

const loop = ({ kind, init, test, update, body }) => {
  const isDo = kind == 'do'
  const exit = () => {
    const n = condition(test)
    if (n.value) return
    emit(node(I32_EQZ, n))
    branch(BR_IF, breaks.at(-1))
  }
  init?.map(statement)
  breaks.push(open(BLOCK))
  const top = open(LOOP)
  if (!isDo && test) releasing(exit)
  continues.push(open(BLOCK))
  block(body)
  close()
  continues.pop()
  if (isDo) exit()
  if (update) evaluate(update)
  branch(BR, top)
  close()
  close()
  breaks.pop()
}

const STATEMENTS = {
  block: s => block(s.body),
  if: s => {
    emit(condition(s.test))
    open(IF)
    block(s.then)
    if (s.else.length) {
      code.push(ELSE)
      block(s.else)
    }
    close()
  },
  for: loop,
  do: loop,
  switch: s => {
    const { cases } = s, n = save(value(s.value)[0])
    breaks.push(open(BLOCK))
    // One block per case, the first innermost. Leaving a block enters the body of its case.
    const labels = cases.map(() => open(BLOCK)).reverse()
    let other = breaks.at(-1)
    cases.map(({ test }, i) => {
      if (test == null) return other = labels[i]
      emit(node(I32_EQ, n, int(test)))
      branch(BR_IF, labels[i])
    })
    branch(BR, other)
    for (const c of cases) {
      close()
      c.body.map(statement)
    }
    close()
    breaks.pop()
  },
  return: s => returnValue(s.value),
  break: () => branch(BR, STRICT && !breaks.length ? error(`'break' outside of a loop or switch`) : breaks.at(-1)),
  continue: () => branch(BR, STRICT && !continues.length ? error(`'continue' outside of a loop`) : continues.at(-1)),
  discard: () => {
    code.push(I32_CONST, 1, GLOBAL_SET, 0)
    leave()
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

// Types of the WebAssembly parameters and results of a function.
const interfaceOf = fn => {
  const types = vars => vars.flatMap(p => flat(p.type).map(wasmType))
  const params = types(fn.params.filter(isIn)), results = types([fn, ...fn.params.filter(isOut)])
  if (STRICT && !fn.body && max(params.length, results.length) > MAX_SIGNATURE) error(`Parameters of '${fn.name}' are too large for an import`)
  return [params, results]
}
// paramsAt and resultsAt are the offsets of parameters and results in memory, or null if they are passed directly.
const describe = (fn, discards) => {
  const [params, results] = interfaceOf(fn), spill = types => types.length > MAX_SIGNATURE ? reserve(types.length) : null
  return { fn, params, results, paramsAt: spill(params), resultsAt: spill(results), discards }
}
const direct = (types, offset) => offset == null ? types : []

// Sets f.code and f.locals to what `body` emits.
const generate = (f, body) => {
  const params = direct(f.params, f.paramsAt)
  current = f
  code = []
  depth = 0
  locals = [...params]
  live = []
  free = {}
  breaks = []
  continues = []
  body(params)
  code.push(END)
  f.code = code
  f.locals = locals.slice(params.length)
  return f
}
const generateFunction = f => generate(f, () => {
  const { fn, paramsAt } = f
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
  block(fn.body)
  returnValue()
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
  if (kind == 'ref' && !owned.has(n.ref)) scanGlobal(n.ref)
  if (kind == 'assign') mark(written, n.target)
  if (kind == 'index' && n.index.kind != 'const') mark(dynamic, n)
  let found = kind == 'discard', hasEffects = kind == 'assign' || fn && !intrinsic(fn)
  fn?.params.map((p, i) => isOut(p) && (mark(written, n.args[i]), hasEffects = true))
  if (fn?.body) found = scanFunction(fn)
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

// Resets the globals that do not belong to the host.
const initialize = () => {
  for (const [key, v] of globals) if (!isInterface(v) && !isConstant(v)) releasing(() => {
    const p = places.get(key), { value, init } = v
    if (value) value.length > BULK ? bulk(p, data(v.type, value)) : write(p, constants(v))
    else if (init) assignTo(p, init, true)
    else if (SAFE && written.has(key)) clear(p)
  })
}

const assemble = exported => {
  const text = s => sized([...new TextEncoder().encode(s)])
  const section = (id, items) => [id].concat(sized(list(items)))

  const types = []
  const typeOf = f => {
    const type = [0x60, ...list(direct(f.params, f.paramsAt)), ...list(direct(f.results, f.resultsAt))]
    const i = types.findIndex(t => `${t}` == type)
    return uleb(i < 0 ? types.push(type) - 1 : i)
  }
  const imported = [...imports.values()], defined = [...functions.values()]
  ;[...imported, ...defined].map((f, i) => f.index = i)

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
    ...section(10, defined.map(f => {
      const bytes = list(f.locals.map(t => [1, t]))
      for (const b of f.code) b.index == null ? bytes.push(b) : bytes.push(...uleb(b.index))
      return sized(bytes)
    })),
    ...section(11, segments)
  ])
}

// Compiles the result of parse(). `exports` lists the functions to export, by name or by signature such as 'f(vec2,int)'.
// By default, that is `main`, or every function if there is no `main`. Only what they use is compiled.
// Returns:
// - bytes: the module, as a Uint8Array.
// - globals: [{ name, type, quals, builtin, block, offset }], with the byte offset of each variable in memory. Built-in
//   variables are listed if used. Members of unnamed blocks are listed one by one, with the name of their `block`.
// - imports: [{ name, fn }], the functions needed in `env`.
// - exports: [{ name, fn, paramsAt, resultsAt }]. The name is a signature if the function has overloads. The last two
//   are null, or the byte offsets of parameters or results that are passed in memory.
export const compile = (ir, { exports } = {}) => {
  memoryEnd = 0
  segments = []
  functions = new Map
  imports = new Map
  globals = new Map
  written = new Set
  dynamic = new Set
  owned = new Set
  effects = new Set
  places = new Map

  const available = STRICT ? [...new Set(ir.functions)] : ir.functions, isMain = f => f.name == 'main'
  const matches = (f, name) => f.name == name || signature(f) == name
  if (STRICT) exports?.map(name => available.some(f => matches(f, name)) || error(`No function '${name}' to export`))
  const entries = available.filter(exports ? f => exports.some(name => matches(f, name)) : available.some(isMain) ? isMain : () => true)

  ir.globals.map(scanGlobal)
  entries.map(scanFunction)

  const layout = []
  for (const [key, v] of globals) if (!isConstant(v)) {
    const { name, type, quals, builtin } = v
    let offset = reserve(count(type))
    places.set(key, inMemory(type, offset))
    if (STRICT && v.value && isInterface(v)) data(type, v.value, offset)
    if (name) layout.push({ name, type, quals, builtin, block: null, offset })
    else for (const f of type.fields) {
      layout.push({ name: f.name, type: f.type, quals: { ...quals, ...f.quals }, builtin, block: type.name, offset })
      offset += count(f.type) * 4
    }
  }

  const reset = generate({ params: [], results: [] }, initialize)
  functions.forEach(generateFunction)
  const resets = reset.code.length > 1
  if (resets) functions.set(reset, reset)

  const exported = entries.map(fn => {
    const inner = functions.get(fn), { paramsAt, resultsAt, discards } = inner
    let callee = inner
    if (resets || discards) {
      callee = generate({ ...inner }, params => {
        if (discards) code.push(I32_CONST, 0, GLOBAL_SET, 0)
        if (resets) code.push(CALL, reset)
        params.map((_, i) => emit(local(i)))
        code.push(CALL, inner)
      })
      functions.set(callee, callee)
    }
    const name = available.some(f => f != fn && f.name == fn.name) || /^(memory|discarded)$/.test(fn.name) ? signature(fn) : fn.name
    return { name, fn, callee, paramsAt, resultsAt }
  })

  return {
    bytes: assemble(exported),
    globals: layout,
    imports: [...imports.values()].filter(f => f.fn).map(({ name, fn }) => ({ name, fn })),
    exports: exported.map(({ callee, ...rest }) => rest)
  }
}

// Instantiates the result of compile(). `env` has the functions listed in its `imports`.
// get(name) and set(name, values) access globals as flat arrays of numbers.
export const instantiate = async ({ bytes, globals }, env = {}) => {
  const { instance } = await WebAssembly.instantiate(bytes, { math: Math, env }), { exports } = instance, { memory } = exports
  // Calls view.get* or view.set* for each scalar of a global.
  const access = (name, values) => {
    const g = globals.find(g => g.name == name)
    if (STRICT && !g) error(`No global '${name}'`)
    const bases = flat(g.type), view = new DataView(memory.buffer)
    if (STRICT && values && values.length != bases.length) error(`'${name}' needs ${bases.length} numbers, not ${values.length}`)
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
