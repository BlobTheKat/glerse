import test from 'node:test'
import assert from 'node:assert/strict'
import vm from 'node:vm'
import { LAX, build as buildWith, configure } from '../build.js'

// Builds variants in memory, so the tests do not depend on the switches or on the built files being up to date.
const ALL = ['es300', 'es300Vertex', 'es300Fragment']
const build = (strict, sets, { min = true, ...OPTIMIZATIONS } = {}) => {
  const switches = { STRICT: strict, BUILTINS: Object.fromEntries(sets.map(k => [k, true])), OPTIMIZATIONS }
  return min ? buildWith(switches) : configure(switches)
}
const load = code => import('data:text/javascript;base64,' + Buffer.from(code).toString('base64'))
const codes = { strict: await build(true, ALL), lax: await build(false, ALL) }
const optimized = { unused: true, locals: true, math: true, branches: true }

test('lax build has no error handling left', () => {
  assert.match(codes.strict, /throw/)
  assert.ok(!/SyntaxError|Unexpected|Undefined|fail|genType\(/.test(codes.lax))
  assert.equal(codes.lax.split('throw').length, 2)  // only the check that stops at the end of the input
  assert.ok(codes.lax.length < codes.strict.length - 800)
})
test('switches choose the built-in sets', async () => {
  for (const sets of [ALL, ['es300'], ['es300Vertex'], ['es300Fragment'], []]) for (const strict of [true, false]) {
    const code = await build(strict, sets), { builtins, define, parse } = await load(code)
    assert.deepEqual(Object.keys(builtins), sets)
    assert.equal(code.includes('gl_PointSize'), sets.includes('es300Vertex'))
    assert.equal(code.includes('gl_FragCoord'), sets.includes('es300Fragment'))
    assert.equal(code.includes('gl_DepthRange'), sets.length > 0)
    assert.equal(code.includes('texelFetch'), strict && sets.length > 0)
    assert.equal(parse('void f(float x) { sin(x); }').functions[0].body[0].fn.builtin, true)
    assert.equal(parse('float a = f(1.);', define('genType f(genType x);')).globals[0].init.type.name, 'float')
    for (const k of sets) assert.equal(parse('void f(sampler2D s) { texture(s, vec2(0)); }', builtins[k]).functions.length, 1)
  }
})

test('lax build infers the declared result type of every built-in', async () => {
  const strict = await load(codes.strict), lax = await load(codes.lax)
  let count = 0
  for (const set of ALL) {
    const { scope } = strict.builtins[set]
    for (const name in scope) for (const { params } of scope[name]?.find ? scope[name] : []) {
      const code = `void f(${params.map((p, i) => `${p.type.name} a${i}`)}) { ${name}(${params.map((p, i) => 'a' + i)}); }`
      assert.deepEqual(lax.parse(code, lax.builtins[set]), strict.parse(code, strict.builtins[set]), code)
      count++
    }
  }
  assert.ok(count > 1000)
})
test('lax build always terminates, strict build only throws SyntaxError', async () => {
  const program = `#version 300 es
struct S { float x; vec3 y[2]; }; uniform B { mat4 m; vec4 e[2]; }; uniform sampler2D s; const int N = max(1, 2);
#define F(a, b) a + b
#if defined(F) && M == 0
float g(const in vec2 a, inout S q) { return F(a.x, q.x); }
#else
#endif
void main() { S q; for (int i = 0, j = 3; i < j; i++) { if (i == 1) continue; else q.y[0].xy += F(2., 1.); }
while (bool b = q.x < 2.) q.x++; switch (N) { case 1: break; default: q.x = g(vec2(1), q); } do { q.x--; } while (q.x > 0.);
vec4 c = texture(s, vec2(q.x)) * m; c = c.x > 0. ? e[1] : vec4(c.xy, 0, 1); }`
  const tokens = program.match(/#[^\n]*\n|\w+|\s+|[^]/g)
  const extra = ['{', '}', '(', ')', '[', ';', ',', '#if 1\n', '#if (\n', '#else\n', '#endif\n', '#define Z(a) a\n', 'F(', 'struct', 'switch', 'case', '/*']
  const inputs = tokens.flatMap((_, i) => [tokens.slice(0, i).join(''), tokens.toSpliced(i, 1).join(''),
    tokens.toSpliced(i, 0, extra[i % extra.length]).join(''), tokens.slice(0, i).join('') + extra[i * 7 % extra.length]])
  const all = { ...codes, 'strict optimized': await build(true, ALL, optimized), 'lax optimized': await build(false, ALL, optimized) }
  for (const name in all) {
    const context = vm.createContext({})
    vm.runInContext(all[name].replace(/export const (\w+)=/g, 'globalThis.$1='), context)
    const run = new vm.Script('parse(input, builtins.es300Fragment)')
    for (context.input of inputs) try {
      run.runInContext(context, { timeout: 1000 })
    } catch (e) {
      assert.notEqual(e.code, 'ERR_SCRIPT_EXECUTION_TIMEOUT', `${name} hangs on: ${context.input.slice(-80)}`)
      if (/strict/.test(name)) assert.equal(e.name, 'SyntaxError', context.input.slice(-80))
    }
  }
})

for (const strict of [true, false]) {
  const label = strict ? 'strict' : 'lax'
  test(`${label}: constant folding`, async () => {
    const { parse, define, builtins } = await load(build(strict, ALL, { min: false }))
    const pre = 'uniform float u; const float K = 2.; const vec2 V = vec2(3, 4); const float W[2] = float[](5., 6.); float g = 1.; float f(float x) { return x; }\n'
    const first = (code, p = parse) => p(`${pre}void main() { ${code}; }`).functions.at(-1).body[0]
    for (const [code, type, value] of [['2. * K + 1.', 'float', 5], ['-K', 'float', -2], ['V.y', 'float', 4], ['W[1]', 'float', 6], ['dot(V, V)', 'float', 25],
      ['max(1, 2) + int(2.5)', 'int', 4], ['3u - 1u', 'uint', 2], ['K > 1. && true', 'bool', true], ['K > 5. ? 1 : 7', 'int', 7], ['(K)', 'float', 2], ['0.1', 'float', .1],
      // Vectors and matrices, as flat arrays by column, and results that are not finite.
      ['V', 'vec2', [3, 4]], ['V * 2.', 'vec2', [6, 8]], ['mat2(1, 2, 3, 4) * V', 'vec2', [15, 22]], ['ivec2(2147483647) + 1', 'ivec2', [-2147483648, -2147483648]],
      ['lessThan(V, vec2(4))', 'bvec2', [1, 0]], ['1. / 0.', 'float', Infinity], ['-(1e30 * 1e30)', 'float', -Infinity], ['sqrt(-1.)', 'float', NaN],
      ['vec2(1. / 0., 0.)', 'vec2', [Infinity, 0]]])
      {
      const e = first(code)
      assert.deepEqual([e.kind, e.type.name, e.value], ['const', type, value], code)
    }
    // Not constant, or not of a number type: unchanged. A constant condition does not make the rest constant.
    for (const code of ['u * K', 'g + 1.', 'f(1.)', 'g = 2.', 'g++', '(g, 1.)', 'true ? g : 1.', 'false && u > 0.', 'W', 'W[int(u)]', '(float[2](1., 2.))'])
      assert.notEqual(first(code).kind, 'const', code)
    assert.deepEqual(first('vec3(u, 1. + 2., V.x)').args.map(a => a.value), [undefined, 3, 3])
    // Operands that do not fit are left for backends to report, as the parser does not check types.
    if (strict) {
      for (const code of ['vec3(1, 2)', 'vec2(1, 2, 3)', 'mat2(mat3(1), 1.)', 'vec2(1) + vec3(1)', '1 + 1.', 'mat2x3(1) * vec3(1)', 'true ? 1 : 1.',
        '-true', '!1', '~1.', '1. % 2.', '1 && 2', 'vec2(1) < vec2(2)', 'vec2(1) == vec3(1)'])
        assert.notEqual(first(code).kind, 'const', code)
      assert.equal(parse('const vec3 a = vec3(1, 2);').globals[0].value, null)
    }
    assert.deepEqual([first('u * (K + 1.)').right.value, first('u * (K + 1.)').left.kind], [3, 'ref'])
    assert.equal(first('f(K * 2.)').args[0].value, 4)
    const env = define('float noise(float x); const int LIMIT;')
    assert.deepEqual(parse('void main() { noise(1.); LIMIT + 1; }', env).functions[0].body.map(e => e.kind), ['call', 'binary'])
    if (strict) for (const code of ['const float x = u;', 'float a[int(u)];', 'const float x = true ? 1. : u;', 'const float x = false ? u : 1.;',
      'const vec2 x = vec2(u);', 'const bool x = false && u > 0.;'])
      assert.throws(() => parse(`uniform float u; ${code}`), SyntaxError, code)
  })
  test(`${label}: unused optimization`, async () => {
    {
      const { parse } = await load(build(strict, ALL, { unused: true, min: false }))
      const code = `uniform float u; in vec2 i; out vec4 o; uniform B { vec4 b; };
        const vec3 A = vec3(1, 2, 3); const mat3 M = mat3(A, A, A); const vec3 A2 = vec3(1); const mat3 M2 = mat3(A2, A2, A2);
        float used = 1., idle = 2.; int shadow = 1;
        float later(float x); float leaf() { return used; } float idleLeaf() { return idle; } float idleRoot() { return idleLeaf() + M2[0][0]; }
        float over(float x) { return x; } int over(int x) { return x; }
        float mid() { return later(leaf()); }
        void main() { int shadow = over(1); shadow; o = vec4(M * vec3(mid()), 1); }
        float later(float x) { return x; }`
      const { functions, globals } = parse(code)
      assert.deepEqual(functions.map(f => `${f.name}:${f.type.name}`), ['leaf:float', 'over:int', 'mid:float', 'main:void', 'later:float'])
      assert.deepEqual(globals.map(g => g.name), ['u', 'i', 'o', '', 'A', 'M', 'used'])
      // Without main() there is nothing to start from.
      assert.equal(parse('float a = 1.; void f() {}').globals.length, 1)
      assert.equal(parse('float a = 1.; void f() {} void main();').functions.length, 1)
    }
  })
}

for (const strict of [true, false]) {
  const label = strict ? 'strict' : 'lax'
  const main = (parse, code, pre = '') => parse(`uniform float u; ${pre}\nvoid main() { ${code} }`).functions.at(-1).body
  const show = e => e.kind == 'const' ? `${e.value}` : e.kind == 'ref' ? e.ref.name : e.kind == 'binary' ? `(${show(e.left)} ${e.op} ${show(e.right)})`
    : e.kind == 'swizzle' ? `${show(e.object)}.${e.indices.join('')}` : e.kind == 'call' ? `${e.fn.name}(${e.args.map(show)})` : e.kind
  test(`${label}: locals optimization`, async () => {
    const { parse, define } = await load(build(strict, ALL, { locals: true, min: false }))
    const last = (code, pre) => show(main(parse, code, pre).at(-1))
    assert.equal(last('float r = .5; float q = r * 4.; u * (q + 1.);'), '(u * 3)')
    assert.equal(main(parse, 'float r = .5; float q = r * 4.; u * q;').length, 1)
    assert.equal(last('vec2 v = vec2(1, 2); u * v.y;'), '(u * 2)')
    assert.equal(last('for (int i = 0; i < 3; i++) { } int k = 2; k + 1;'), '3')
    // Written to in some way, so not constant.
    for (const code of ['r = 2.;', 'r++;', 'r *= 2.;', 'set(r);', 'modf(u, r);', 'if (u > 0.) { r = 1.; }', 'for (int i = 0; i < 2; i++) r += 1.;'])
      assert.equal(last(`float r = .5; float s = r + 0.; ${code} r + 1.;`, 'void set(out float x) { x = 1.; }'), '(r + 1)', code)
    assert.equal(last('vec2 v = vec2(1, 2); v.x = u; v.y;'), 'v.1')
    assert.equal(last('float a[2] = float[](1., 2.); a[0] = 3.; a[1];'), 'index')
    assert.equal(last('float r; r;'), 'r'); assert.equal(last('float r = u; r;'), 'r')
    assert.equal(last('float r = 1.; { float r = u; } r;'), '1')
    assert.equal(last('float s = 1.; float sin = sin(s); sin + u;'), `(${Math.fround(Math.sin(1))} + u)`)
    const env = define('float noise(float x);')
    assert.equal(show(parse('void main() { float s = 1.; float noise = noise(s); noise; }', env).functions[0].body.at(-1)), 'noise')
    if (strict) assert.throws(() => main(parse, 'float q = 2.; const float x = q;'), /not constant/)
  })
  test(`${label}: math optimization`, async () => {
    const { parse, define } = await load(build(strict, ALL, { math: true, min: false }))
    const pre = 'uniform vec3 v; uniform mat2 m; uniform int i; float f(float x) { return x; }'
    for (const [code, want] of [['pow(u, 2.)', '(u * u)'], ['pow(u, 4.)', '(((u * u) * u) * u)'], ['pow(v, vec3(2))', '(v * v)'], ['pow(v.x, 3.)', '((v.0 * v.0) * v.0)'],
      ['u / 2.', '(u * 0.5)'], ['v / 4.', '(v * 0.25)'], ['u * 1.', 'u'], ['1. * v', 'v'], ['v + 0.', 'v'], ['0. + u', 'u'], ['u - 0.', 'u'], ['u / 1.', 'u'], ['i * 1', 'i'],
      // Unchanged
      ['pow(u, 2.5)', 'pow(u,2.5)'], ['pow(u, 6.)', 'pow(u,6)'], ['pow(f(u), 2.)', 'pow(f(u),2)'], ['pow(2., u)', 'pow(2,u)'], ['u * vec3(1)', '(u * 1,1,1)'],
      ['0. - u', '(0 - u)'], ['1. / u', '(1 / u)'], ['u / 0.', '(u / 0)'], ['i / 2', '(i / 2)'], ['m * mat2(1, 1, 1, 1)', '(m * 1,1,1,1)'], ['m * 1.', 'm'], ['i | 0', '(i | 0)'], ['u == 0.', '(u == 0)']])
      assert.equal(show(main(parse, code + ';', pre)[0]), want, code)
    const env = define('float pow(float x, int n);')
    assert.equal(show(parse('uniform float u; void main() { pow(u, 2); }', env).functions[0].body[0]), 'pow(u,2)')
  })
  test(`${label}: branches optimization`, async () => {
    for (const locals of [false, true]) {
      const { parse } = await load(build(strict, ALL, { unused: true, branches: true, locals, min: false }))
      const pre = 'const bool ON = true; float a() { return 1.; } float b() { return 2.; } float c() { return 3.; }'
      const run = code => {
        const { functions } = parse(`uniform float u; ${pre} void main() { ${code} }`)
        return [functions.slice(0, -1).map(f => f.name).join(''), functions.at(-1).body.map(s => s.kind).join()]
      }
      assert.deepEqual(run('if (ON) a(); else b(); c();'), ['ac', 'block,call'])
      assert.deepEqual(run('if (!ON) a(); else b();'), ['b', 'block'])
      assert.deepEqual(run('if (!ON) { a(); }'), ['', ''])
      assert.deepEqual(run('if (!ON) a(); else if (u > 0.) b(); else c();'), ['bc', 'block'])
      assert.deepEqual(run('if (!ON) { if (ON) a(); b(); } c();'), ['c', 'call'])
      assert.deepEqual(run('if (u > 0.) a();'), ['a', 'if'])
      assert.deepEqual(run('bool off = !ON; if (off) a(); else b();'), locals ? ['b', 'block'] : ['ab', 'var,if'])
      if (strict) assert.throws(() => run('if (!ON) nope();'), /Undefined/)
    }
  })
}
test('build routine', async () => {
  const { parse, define, builtins } = await load(await buildWith(LAX))
  assert.deepEqual(Object.keys(builtins), [])
  const { functions, globals } = parse('out vec4 c; const bool ON = false; float f(float x) { return pow(x, 2.); } float g() { return 1.; } void main() { if (ON) g(); c = vec4(f(c.x) / 2.); }',
    define('out vec4 color;'))
  assert.deepEqual(functions.map(f => f.name), ['f', 'main'])
  assert.deepEqual([functions[0].body[0].value.op, functions[1].body.length, globals[0].name], ['*', 1, 'c'])
  assert.throws(() => configure({ NOPE: true }), /Unknown switch NOPE/)
  assert.throws(() => configure({ OPTIMIZATIONS: { nope: true } }), /Unknown switch OPTIMIZATIONS.nope/)
})

for (const [label, strict, module] of [
  ['source', true, await load(await build(true, ALL, { min: false }))],
  ['strict', true, await load(codes.strict)],
  ['lax', false, await load(codes.lax)]
]) {
  const { parse: run, define, builtins: { es300, es300Vertex, es300Fragment } } = module
  const parse = (code, builtins = es300) => run(code, builtins)
  // S-expression of the statements in `void f() { code }`.
  const sx = e => e == null ? '-' : Array.isArray(e) ? `[${e.map(sx).join(' ')}]` : ({
    const: () => String(e.value), ref: () => e.ref.name,
    unary: () => `(${e.op} ${sx(e.arg)})`, binary: () => `(${e.op} ${sx(e.left)} ${sx(e.right)})`,
    assign: () => `(${e.post ? 'post' : ''}${e.op}= ${sx(e.target)} ${sx(e.value)})`,
    cond: () => `(? ${sx(e.test)} ${sx(e.then)} ${sx(e.else)})`,
    swizzle: () => `${sx(e.object)}.${e.indices.join('')}`, field: () => `${sx(e.object)}.${e.name}`,
    index: () => `${sx(e.object)}[${sx(e.index)}]`,
    construct: () => `(${e.type.name} ${sx(e.args)})`, call: () => `(${e.fn.name} ${sx(e.args)})`,
    var: () => `(var ${e.type.name} ${e.name} ${sx(e.init)})`
  }[e.kind] || (() => e.kind))()
  const G = 'float a, b, c, d; int i, j; bool p, q; vec2 v2; vec3 v; vec4 v4; mat3 m; mat2x3 n; ivec3 iv; uint u; float arr[4]; sampler2D s; struct S { float x; vec3 y[2]; } st;\n'
  const body = (code, pre = G) => parse(`${pre}void f() { ${code} }`).functions.at(-1).body
  const one = (code, pre) => body(code, pre)[0]
  const is = (code, want, pre) => assert.equal(sx(one(code, pre)), want, code)
  const type = (code, want, pre) => assert.equal(one(code, pre).type.name, want, code)
  // Incorrect programs are undefined behaviour in the lax build.
  const throws = (f, re) => strict && assert.throws(f, re)
  const bad = (code, re) => throws(() => parse(code), e => e instanceof SyntaxError && re.test(e.message), code)

  test(`${label}: precedence and associativity`, () => {
    is('a + b * c;', '(+ a (* b c))')
    is('a - b - c;', '(- (- a b) c)')
    is('a * (b + c);', '(* a (+ b c))')
    is('a = b = c;', '(= a (= b c))')
    is('a += b, c;', '(, (+= a b) c)')
    is('p || q && p ^^ q;', '(|| p (^^ (&& q p) q))')
    is('i | j ^ i & j << 1 + 2;', '(| i (^ j (& i (<< j 3))))')
    is('a < b == p;', '(== (< a b) p)')
    is('a = p ? b : q ? c : d;', '(= a (? p b (? q c d)))')
    is('-a * !p;', '(* (- a) (! p))')
    is('a-- - --b;', '(- (post-= a 1) (-= b 1))')
    is('i++==3;', '(== (post+= i 1) 3)')
    is('a+++b;', '(+ (post+= a 1) b)')
  })
  test(`${label}: literals`, () => {
    for (const [t, v, n] of [['1', 1, 'int'], ['0x1Fu', 31, 'uint'], ['0xff', 255, 'int'], ['017', 15, 'int'], ['0xFFFFFFFF', -1, 'int'],
      ['4294967295u', 4294967295, 'uint'], ['1.', 1, 'float'], ['.5f', .5, 'float'], ['1e-3', .001, 'float'], ['1.5E+2F', 150, 'float'], ['2f', 2, 'float'], ['true', true, 'bool']]) {
      const e = one(t + ';')
      assert.deepEqual([e.value, e.type.name], [v, n], t)
    }
  })
  test(`${label}: types`, () => {
    type('v * a;', 'vec3'); type('a * v;', 'vec3'); type('a * m;', 'mat3'); type('m * v;', 'vec3'); type('-iv;', 'ivec3'); type('i << u;', 'int')
  })
  test(`${label}: matrix products`, () => {
    type('n * v2;', 'vec3'); type('v * n;', 'vec2'); type('m * n;', 'mat2x3'); type('n * transpose(n);', 'mat3')
    type('transpose(n);', 'mat3x2'); type('outerProduct(v, v2);', 'mat2x3'); type('n[0];', 'vec3'); type('n[0][1];', 'float')
  })
  test(`${label}: built-ins`, () => {
    type('texture(s, v2).rgb;', 'vec3'); type('textureSize(s, 0);', 'ivec2'); type('dot(v, v);', 'float')
    type('step(0., v);', 'vec3'); type('lessThan(v, v);', 'bvec3'); type('floatBitsToInt(v);', 'ivec3')
    type('any(lessThan(v, v));', 'bool'); type('arr.length();', 'int'); type('v == v;', 'bool'); type('v.zx;', 'vec2')
    assert.equal(one('arr.length();').value, 4)
  })
  test(`${label}: scoping and references`, () => {
    const [v1, inner, use] = body('float a = a; { int a = 1; a; } a;')
    assert.equal(v1.init.ref.type.name, 'float'); assert.notEqual(v1.init.ref, v1)
    assert.equal(inner.body[1].ref, inner.body[0]); assert.equal(use.ref, v1)
    assert.equal(sx(body('for (int k = 0, l = 1; k < l; k++) a += b; a;')[0].init), '[(var int k 0) (var int l 1)]')
    bad('void f() { for (int k = 0;;) {} k; }', /Undefined 'k' at 1:/)
  })
  test(`${label}: overloads and prototypes`, () => {
    const ir = parse('float g(vec2 x); float g(float x) { return x; } void f(float u) { g(vec2(1)); g(1.); mod(u, 1.); } float g(vec2 y) { return y.x; }')
    const [g1, f, g2] = ir.functions
    assert.deepEqual([f.body[0].fn === g2, f.body[1].fn === g1, f.body[2].fn.builtin, g1.builtin], [true, true, true, false])
    assert.equal(g2.body[0].value.object.ref, g2.params[0])
    assert.equal(parse('int f(void) { return 1; }').functions[0].params.length, 0)
  })
  test(`${label}: declarations`, () => {
    const ir = parse(`#version 300 es
      precision highp float;
      layout(location = 1) in highp vec3 pos;
      layout(std140) uniform Cam { mat4 vp; vec4 eye[2]; };
      uniform Light { vec3 dir; } light;
      const int N = 2 * 3 + 1;
      struct P { vec2 a, b[N]; } ps[2];
      float[2] z;
      invariant gl_Position;
      flat out int id;
      void main() { gl_Position = vp * vec4(pos + light.dir, 1) + eye[1]; float w[] = float[](1., 2.); }`, es300Vertex)
    assert.deepEqual(ir.globals[0].quals, { location: 1, in: true, highp: true })
    assert.deepEqual(ir.globals.map(g => g.name), ['pos', '', 'light', 'N', 'ps', 'z', 'id'])
    assert.deepEqual(ir.structs.map(s => s.name), ['Cam', 'Light', 'P'])
    assert.equal(ir.structs[2].fields[1].type.size, 7)
    assert.equal(ir.globals[5].type.size, 2)
    const [set, w] = ir.functions[0].body
    assert.equal(set.target.ref.quals.invariant, true)
    assert.equal(set.value.right.object.object.ref, ir.globals[1])
    assert.equal(w.type.size, 2)
  })
  test(`${label}: control flow`, () => {
    const [w, d, s, i] = body('while (p) a++; do { b; } while (q); switch (i) { case 1: case 2: a; break; default: b; } if (p) a; else if (q) { b; } else c;')
    assert.deepEqual([w.kind, w.init, w.body.length, d.kind], ['for', [], 1, 'do'])
    assert.deepEqual(s.cases.map(c => [c.test, c.body.length]), [[1, 0], [2, 2], [null, 1]])
    assert.equal(i.else[0].else.length, 1)
  })
  test(`${label}: preprocessor`, () => {
    is('F(F(a));', '(* 2 (* 2 a))', G + '#define F(x) (2 * (x))\n')
    is('G(a);', '(+ a b)', G + '#define F(x, y) x + y\n#define G(x) F(x, b)\n')
    is('F(vec2(a, b));', '(vec2 [a b]).0', G + '#define F(q) q.x\n')
    is('F;', 'F', 'float F;\n#define F F\n')
    is('F + F(1);', '(+ F -1)', 'int F;\n#define F(x) -x\n')
    is('M(a);', '(+ a b)', G + '#define M(x) x + /* c */ \\\n  b // d\n')
    is('A(1);', '-1', '#define A B\n#define B(x) -x\n')
    const pick = (head, want) => is('R;', want, head + '\n')
    pick('#define X 2\n#if defined(X) && X >= 2\n#define R 1\n#else\n#define R 0\n#endif', '1')
    pick('#if defined Y && Y > 2\n#define R 1\n#elif !defined(Y) // c\n#define R 2\n#elif 1\n#define R 3\n#else\n#define R 4\n#endif', '2')
    pick('#if 0\n#if 1\n#error no\n#else\n#endif\n#error \' no\n#else\n#define R 5\n#endif', '5')
    pick('#ifndef GL_ES\n#define R 0\n#else\n#define R 1\n#endif', '1')
    pick('#define X\n#undef X\n#ifdef X\n#define R 0\n#else\n#define R __VERSION__\n#endif', '300')
    assert.equal(sx(body('a = b\n#if 1\n+ c\n#else\n+ d\n#endif\n;')), '[(= a (+ b c))]')
  })
  test(`${label}: constant expressions`, () => {
    const pre = `struct Q { float a; vec3 b[2]; mat2x3 m; }; const int N = 3; const float W[N] = float[](1.5, 2.5, -3.5);
      const mat3x2 M = mat3x2(1, 2, 3, 4, 5, 6); const Q q = Q(1.5, vec3[2](vec3(1, 2, 3), vec3(4, 5, 6)), mat2x3(7, 8, 9, 10, 11, 12));\n`
    const value = (type, code, want) => {
      const v = parse(`${pre}const ${type} v = ${code};`).globals.at(-1).value
      assert.equal(v.length, want.length, code)
      want.forEach((x, i) => assert.ok(Object.is(x, v[i]) || Math.abs(x - v[i]) < 1e-6 * Math.max(1, Math.abs(x)), `${code}: ${v}`))
    }
    value('int', 'max(1, 2)', [2]); value('float', 'W[N - 1]', [-3.5]); value('int', 'W.length()', [3])
    value('vec3', 'q.b[1]', [4, 5, 6]); value('float', 'q.m[1].y', [11]); value('vec2', 'vec4(1, 2, 3, 4).bg', [3, 2])
    value('vec2', 'M * vec3(1, 2, 3)', [22, 28]); value('vec3', 'vec2(1, 2) * M', [5, 11, 17]); value('mat2', 'M * transpose(M)', [35, 44, 44, 56])
    value('mat3', 'mat3(2.)', [2, 0, 0, 0, 2, 0, 0, 0, 2]); value('mat3', 'mat3(mat2(1, 2, 3, 4))', [1, 2, 0, 3, 4, 0, 0, 0, 1])
    value('mat2', 'inverse(mat2(1, 2, 3, 4))', [-2, 1, 1.5, -.5]); value('float', 'determinant(mat3(2, 0, 0, 0, 3, 0, 0, 0, 4))', [24])
    value('int', '123456789 * 987654321', [-67153019]); value('int', '2147483647 + 1', [-2147483648]); value('uint', '0u - 1u', [4294967295])
    value('uint', '4000000000u >> 1', [2000000000]); value('int', '-7 >> 1', [-4]); value('int', '-7 / 2', [-3]); value('ivec2', 'ivec2(vec2(-1.7, 2.9))', [-1, 2])
    value('float', '0.1', [Math.fround(.1)]); value('bool', 'q == q && M != M * 2.', [1]); value('bvec2', 'lessThan(vec2(1, 3), vec2(2))', [1, 0])
    value('vec3', 'cross(vec3(1, 0, 0), vec3(0, 1, 0))', [0, 0, 1]); value('vec2', 'mix(vec2(0), vec2(2), bvec2(true, false))', [2, 0])
    value('float', 'roundEven(2.5)', [2]); value('float', 'mod(-1., 3.)', [2]); value('float', 'atan(1., -1.)', [2.3561945])
    value('int', 'floatBitsToInt(1.)', [0x3f800000]); value('uint', 'packHalf2x16(vec2(1, -2))', [0xc0003c00]); value('vec2', 'unpackSnorm2x16(0x80007fffu)', [1, -1])
    const v = parse('const float a = dFdx(1.5);', es300Fragment).globals[0].value
    assert.deepEqual(v, [0])

    const size = code => parse(code).globals.at(-1).type.size
    assert.equal(size('float a[max(1, 2)];'), 2); assert.equal(size('const ivec2 S = ivec2(3, 4); float a[S.x * S.y];'), 12)
    assert.equal(size('const float k = exp2(3.); float a[int(k)];'), 8)
    assert.deepEqual(one('switch (i) { case max(1, 3): a; case -int(2.5): b; }').cases.map(c => c.test), [3, -2])
    const [local, plain] = body('const vec2 x = vec2(1, 2) * 2.; vec2 y = x;')
    assert.deepEqual([local.value, plain.value], [[2, 4], null])
    assert.deepEqual(parse('float g = sqrt(4.);').globals[0].value, [2])

    for (const code of ['uniform float u; const float x = sin(u);', 'uniform float u; float x = u;', 'float f() { return 1.; } const float x = f();',
      'const float x = (1., 2.);', 'void f(const float n) { const float a = n; }', 'float g = 1.; float h = g;']) bad(code, /Initializer of '\w' is not constant/)
    bad('const float x;', /Missing initializer/); bad('float x[];', /Missing initializer/); bad('float a[2.];', /constant integer/)
    bad('void f() { float a[3]; a[3]; }', /Index 3 out of range/); bad('void f() { vec3 a; a[-1]; }', /Index -1 out of range/); bad('void f() { mat2x3 a; a[2]; }', /Index 2/)
    assert.equal(body('mat2x3 a; a[1][2];').length, 2)
  })
  test(`${label}: caller-defined functions in constant expressions`, () => {
    const env = define('float noise(float x); float sin(float x, float y); const int LIMIT;')
    const ir = run('const float a = noise(1.), b = a + sin(1., 2.), c = sin(0.); int d = LIMIT;', env)
    assert.deepEqual(ir.globals.map(g => g.value), [null, null, [0], null])
    throws(() => run('float a[LIMIT];', env), /constant integer/)
  })
  test(`${label}: declarations in loop conditions`, () => {
    const [w] = body('while (bool go = i > 0) { go; i--; }')
    assert.deepEqual([w.kind, w.test, w.init, w.update, w.body.length], ['for', null, [], null, 4])
    const [go, exit, use] = w.body
    assert.deepEqual([go.kind, go.name, sx(go.init), exit.kind, sx(exit.test), exit.then, exit.else], ['var', 'go', '(> i 0)', 'if', '(! go)', [{ kind: 'break' }], []])
    assert.ok(exit.test.arg.ref === go && use.ref === go)
    const [f, after] = body('for (int k = 0; const bool q = true; k++) q; q;')
    assert.deepEqual([f.test, sx(f.update), f.init[0].name, f.body[0].quals], [null, '(post+= k 1)', 'k', { const: true }])
    assert.ok(f.body[2].value === true && after.ref !== f.body[0])  // the constant q is folded
    bad('void f() { while (bool b) {} }', /Unexpected '\)'/); bad('void f() { do {} while (bool b = true); }', /Unexpected 'b'|'b'/)
  })
  test(`${label}: GLSL ES 3.00 only`, () => {
    parse('#version 300 es\nvoid main() {}'); bad('#version 100\n', /Unexpected/); bad('#version 310 es\n', /Unexpected/)
    bad('attribute vec3 p;', /'attribute'/); bad('varying vec3 p;', /'varying'/); bad('precise float p;', /'precise'/)
    bad('float a[2][3];', /Array of arrays/); bad('float[2] a[3];', /Array of arrays/); bad('in B { float x; } b;', /'B'/)
    bad('uniform sampler2D s; void f() { texture2D(s, vec2(0)); }', /Undefined 'texture2D\(sampler2D, vec2\)'/)
    bad('void f() { gl_FragColor; }', /Undefined/)
  })
  test(`${label}: stages`, () => {
    const call = (code, env) => run(`uniform sampler2D s; void f() { ${code}; }`, env)
    for (const [code, env] of [['dFdx(1.)', es300Fragment], ['gl_FragCoord', es300Fragment], ['texture(s, vec2(0), 1.)', es300Fragment], ['gl_Position', es300Vertex]]) {
      call(code, env)
      throws(() => call(code, env == es300Vertex ? es300Fragment : es300Vertex), /Undefined/)
    }
    throws(() => run('int a = gl_MaxDrawBuffers;'), /Undefined/); throws(() => run('void f() { dFdx(1.); }'), /Undefined/)
    assert.equal(parse('float a[gl_MaxDrawBuffers];').globals[0].type.size, 4)
    assert.equal(sx(one('gl_DepthRange.near;')), 'gl_DepthRange.near')
    bad('void f() { sin(1); }', /Undefined 'sin\(int\)'/); bad('void f() { vec; }', /Undefined 'vec'/)
    assert.equal(parse('float vec, genType;').globals.length, 2)  // type groups are not visible in shaders
  })
  test(`${label}: custom built-ins`, () => {
    const effect = define(`
      #define PI 3.5
      struct Surface { vec3 albedo; float rough; };
      const int LAYERS = 3;
      uniform float uTime;
      uniform Camera { mat4 view; };
      inout Surface surface;
      out vec4 color;
      genType wobble(genType x, float amount);
      genType sin(genType x, int octaves);
      void light(const in Surface s, out vec3 result);
      float helper(float x) { return x * 2.; }`, es300)
    const ir = run(`float w[LAYERS];
      void main() { surface.albedo = wobble(vec3(uTime), PI); vec3 r; light(surface, r); sin(r); sin(r, 2); helper(1.); view[0]; { float uTime; uTime; } }`, effect)
    const b = ir.functions[0].body
    assert.deepEqual([ir.globals.length, ir.functions.length, ir.structs.length], [1, 1, 0])
    assert.equal(ir.globals[0].type.size, 3)
    assert.deepEqual([b[0].value.type.name, b[0].value.fn.builtin, b[0].value.args[1].value], ['vec3', true, 3.5])
    assert.deepEqual([b[0].target.object.ref.builtin, b[0].target.object.type.builtin], [true, true])
    assert.equal(b[2].fn.params[1].quals.out, true)
    assert.notEqual(b[3].fn, b[4].fn)
    assert.equal(b[5].fn.body.length, 1)
    assert.equal(b[6].object.object.ref.type.name, 'Camera')
    assert.equal(b[7].body[1].ref.builtin, false)
    throws(() => parse('void f() { sin(1., 2); }'), /Undefined/)  // the base set is unchanged
    throws(() => define('float f(nope x);'), /'nope' at 1:9/)
  })
  test(`${label}: parses do not affect shared built-ins`, () => {
    bad('float sin(float x) { return x; }', /Cannot redefine 'sin'/)
    const env = define('#define F(x) x\nout vec4 p;')
    const inv = run('invariant p; void f() { p; }', env).functions[0].body[0].ref
    assert.deepEqual([inv.quals, inv.builtin], [{ out: true, invariant: true }, true])
    throws(() => run('#undef F\nint a = F(1);', env), /Undefined/)
    throws(() => run('int a = F(1 +);', env), SyntaxError)
    const ir = run('int a = F(1); void f() { p; }', env)
    assert.equal(ir.globals[0].init.value, 1)
    assert.deepEqual(ir.functions[0].body[0].ref.quals, { out: true })
  })
  test(`${label}: errors`, () => {
    bad('void f() {\n  float x = 1.0\n  x = 2.0;\n}', /Unexpected 'x' at 3:3/)
    bad('void f() {', /end of input/)
    bad('void f() { y; }', /Undefined 'y' at/)
    bad('void f() { vec2 v; v.q1; }', /No field/)
    bad('float a[b];', /Undefined/); bad('int n; float a[n];', /Expected a constant integer/)
    bad('#if 1\n#include <x>\n#endif', /Unexpected/); bad('#if 0\n', /end of input/); bad('#error x', /Unexpected/)
    bad('float if;', /'if'/); bad('float flat;', /'flat'/); bad('float true;', /'true'/); bad('float a[0];', /Invalid array size/); bad('float a[-1];', /Invalid array size/); bad('invariant nope;', /'nope'/); bad('#define\n', /Unexpected/); bad('#define F(a, b) a b\nint x = F(1);', /Unexpected/); bad('void f() { vec3(1,2,); }', /'\)'|'\('/); bad('void f() { vec2(); }', /No arguments for 'vec2'/); bad('void f() { vec2(1).z; }', /No field 'z'/); bad('void f() { mat2(1).x; }', /No field 'x'/); bad('float a = float[2]();', /No arguments/); bad('@', /'@'/)
    assert.equal(parse('void f() {}').functions.length, 1)  // state recovers after errors
  })
}
