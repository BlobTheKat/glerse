import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { minify } from 'terser'

// Builds of the parser and the tileshader backend with different switches, as in glerse-wasm.test.js. The scalar backend in
// src/ is the reference for whole shaders.
const read = name => readFileSync(new URL(`../${name}`, import.meta.url), 'utf8')
const load = async (name, strict, safe) => {
  const source = read(name)
  assert.match(source, /^const STRICT = /m)
  const code = source.replace(/^const STRICT = .*$/m, `const STRICT = ${strict}`).replace(/^const SAFE = .*$/m, `const SAFE = ${safe}`)
  return import('data:text/javascript;base64,' + Buffer.from(strict ? (await minify(code, JSON.parse(read('terser.json')))).code : code).toString('base64'))
}
const variants = await Promise.all([['strict', true, true], ['lax', false, true], ['lax, unsafe', false, false]].map(async ([label, strict, safe]) =>
  ({ label, strict, safe, ...await load('src/glerse.js', strict, safe), ...await load('src/glerse-tileshader.js', strict, safe) })))
const scalar = await import('../src/glerse-wasm.js')
const LANES = [0, 1, 2, 3]

// Compares flat arrays of numbers.
const close = (got, want, msg, tol = 2e-5) => {
  got = [got].flat(); want = [want].flat()
  assert.equal(got.length, want.length, msg)
  got.forEach((x, i) => assert.ok(Object.is(x, want[i]) || x == want[i] || (x != x && want[i] != want[i]) ||
    Math.abs(x - want[i]) <= tol * Math.max(1, Math.abs(want[i])), `${msg}: got ${got} want ${want}`))
}
// ---- Expressions with random arguments, to compare with the constant folder of the parser ----
let seed = 7
const rnd = () => (seed = Math.imul(seed, 1103515245) + 12345 & 0x7fffffff) / 0x7fffffff
const N = { float: 1, vec2: 2, vec3: 3, vec4: 4, mat2: 4, mat3: 9, mat4: 16, mat2x3: 6, mat2x4: 8, mat3x2: 6, mat3x4: 12, mat4x2: 8, mat4x3: 12 }
const size = t => N[t] || N[t.replace(/^[iub]/, '')] || 1
const base = t => /^(i|int)/.test(t) ? 'int' : /^u/.test(t) ? 'uint' : /^b/.test(t) ? 'bool' : 'float'
const lit = (t, lo, hi) => {
  const b = base(t), vals = Array.from({ length: size(t) }, () => {
    const x = lo + rnd() * (hi - lo)
    return b == 'float' ? Math.fround(x) : b == 'bool' ? +(x > (lo + hi) / 2) : b == 'uint' ? Math.abs(Math.round(x * 5)) : Math.round(x * 5)
  })
  const s = v => b == 'float' ? (Number.isInteger(v) ? v + '.' : String(v)) : b == 'bool' ? String(!!v) : v + (b == 'uint' ? 'u' : '')
  return { vals, text: size(t) == 1 ? s(vals[0]) : `${t}(${vals.map(s)})` }
}
const cases = []
const add = (expr, types, lo = -4, hi = 4) => cases.push({ expr, types: types.split(' '), lo, hi })
const V = ['vec2', 'vec3', 'vec4'], G = ['float', ...V], pre = (p, l) => l.map(v => v == 'float' ? { i: 'int', u: 'uint', b: 'bool' }[p] : p + v)
const M = Object.keys(N).filter(k => /mat/.test(k))
for (const t of G) {
  for (const f of 'radians degrees sin cos tan atan sinh cosh tanh asinh exp exp2 abs sign floor trunc roundEven ceil fract normalize length isnan isinf floatBitsToInt floatBitsToUint round'.split(' ')) add(`${f}(a)`, t)
  for (const f of ['asin', 'acos', 'atanh']) add(`${f}(a)`, t, -.95, .95)
  for (const f of ['log', 'log2', 'sqrt', 'inversesqrt', 'acosh']) add(`${f}(a)`, t, 1.01, 9)
  add('pow(a,b)', `${t} ${t}`, .1, 4)
  for (const f of ['atan', 'mod', 'reflect', 'min', 'max', 'step', 'distance', 'dot']) add(`${f}(a,b)`, `${t} ${t}`)
  for (const f of ['mod', 'min', 'max']) add(`${f}(a,b)`, `${t} float`)
  add('clamp(a,-1.,2.)', t); add('clamp(a,b-5.,b)', `${t} ${t}`); add('mix(a,b,c)', `${t} ${t} ${t}`); add('mix(a,b,c)', `${t} ${t} float`)
  add('mix(a,b,c)', `${t} ${t} ${pre('b', [t])[0]}`); add('step(a,b)', `float ${t}`); add('smoothstep(a,a+3.,b)', `${t} ${t}`); add('smoothstep(a,a+3.,b)', `float ${t}`)
  add('faceforward(a,b,c)', `${t} ${t} ${t}`); add('refract(a,b,c)', `${t} ${t} float`, -.6, .9)
  for (const o of ['+', '-', '*', '/']) { add(`a${o}b`, `${t} ${t}`); add(`a${o}b`, `${t} float`); add(`a${o}b`, `float ${t}`) }
  add('-a', t); add('a==b', `${t} ${t}`); add('a!=a', t); add('a==a', t)
}
for (const t of [...pre('i', G), ...pre('u', G)]) {
  const s = t[0] == 'i' ? 'int' : 'uint', z = s == 'int' ? '' : 'u'
  for (const o of ['+', '-', '*', '&', '|', '^']) { add(`a${o}b`, `${t} ${t}`); add(`a${o}b`, `${t} ${s}`); add(`a${o}b`, `${s} ${t}`) }
  for (const o of ['/', '%']) { add(`a${o}7${z}`, t); add(`a${o}(b*2${z}+1${z})`, `${t} ${t}`) }
  for (const o of ['<<', '>>']) { add(`a${o}3`, t); add(`a${o}(b&${t}(15))`, `${t} ${t}`) }
  add('~a', t); add('-a', t); add('min(a,b)', `${t} ${t}`); add('max(a,b)', `${t} ${s}`); add(`clamp(a,3${z},9${z})`, t)
  if (s == 'int') { add('abs(a)', t); add('sign(a)', t); add('intBitsToFloat(a)', t) } else add('uintBitsToFloat(a)', t)
  add(`a-100${z}<b`.replace('a', 'a.x'.slice(0, size(t) > 1 ? 3 : 1)).replace('<b', size(t) > 1 ? '<b.x' : '<b'), `${t} ${t}`)
}
for (const v of V) for (const p of ['', 'i', 'u']) for (const f of 'lessThan lessThanEqual greaterThan greaterThanEqual equal notEqual'.split(' ')) add(`${f}(a,b)`, `${p}${v} ${p}${v}`, -1, 1)
for (const v of V) { const b = 'b' + v; add('any(a)', b); add('all(a)', b); add('not(a)', b); add('equal(a,b)', `${b} ${b}`); add('notEqual(a,b)', `${b} ${b}`) }
for (const o of ['&&', '||', '^^', '==', '!=']) for (let i = 0; i < 4; i++) add(`a${o}b`, 'bool bool')
for (const o of ['<', '>', '<=', '>=']) for (const t of ['int', 'uint', 'float']) add(`a${o}b`, `${t} ${t}`)
add('cross(a,b)', 'vec3 vec3')
for (const m of M) {
  const [, c, r = c] = /mat(\d)x?(\d)?/.exec(m), T = (c, r) => c == r ? 'mat' + c : `mat${c}x${r}`
  add('matrixCompMult(a,b)', `${m} ${m}`); add('transpose(a)', m); add('outerProduct(a,b)', `vec${r} vec${c}`)
  add('a*b', `${m} vec${c}`); add('a*b', `vec${r} ${m}`); add('a*b', `${m} float`); add('a/b', `float ${m}`); add('a+b', `${m} ${m}`); add('a==b', `${m} ${m}`)
  for (const k of [2, 3, 4]) add('a*b', `${m} ${T(k, c)}`)
  add(`${m}(a)`, 'float'); for (const n of M) add(`${m}(a)`, n)
  add('a[1]', m); add('a[1].yx', m); add('a[1][0]', m)
}
for (const m of ['mat2', 'mat3', 'mat4']) { add('determinant(a)', m); add('inverse(a)', m) }
add('packSnorm2x16(a)', 'vec2', -1.5, 1.5); add('packUnorm2x16(a)', 'vec2', -.5, 1.5); add('packHalf2x16(a)', 'vec2')
add('a.zyx', 'vec3'); add('vec4(a.xy,b)', 'vec3 ivec2'); add('ivec3(a)', 'vec3'); add('bvec3(a)', 'ivec3'); add('uvec2(a)', 'bvec2'); add('vec2(a)', 'mat2'); add('float(a)', 'vec3'); add('vec4(a)', 'mat2'); add('mat2(a)', 'vec4'); add('float(a)', 'uint'); add('a?b:c', 'bool vec3 vec3'); add('uint(a)', 'float', 0, 100); add('vec3(a)', 'bool')
// Arguments of each lane, and the values that the parser folds them to.
const { parse: parseRef, builtins: { es300Fragment: fragmentRef } } = await import('../src/glerse.js')
const folded = cases.map(({ expr, types, lo, hi }) => {
  const names = ['a', 'b', 'c'], params = types.map((t, i) => `${t} ${names[i]}`).join()
  const type = parseRef(`void f(${params}) { ${expr}; }`, fragmentRef).functions[0].body[0].type.name
  const lanes = LANES.map(() => {
    const args = types.map(t => lit(t, lo, hi))
    const cs = types.map((t, i) => `const ${t} ${names[i]}=${args[i].text};`).join('')
    return { args, want: parseRef(`${cs}const ${type} r=${expr};`, fragmentRef).globals.at(-1).value }
  })
  return { expr, types, params, type, lanes }
})

for (const { label, strict, safe, parse, define, builtins: { es300, es300Fragment, es300Vertex }, compile, instantiate } of variants) {
  const build = (src, env = {}, b = es300Fragment, opt) => instantiate(compile(parse(src, b), opt), env)
  test(`${label}: agrees with the constant folder in each lane`, async () => {
    const s = await build(folded.map(({ expr, params, type }, k) => `${type} f${k}(${params}) { return ${expr}; }`).join('\n'))
    const bad = []
    folded.forEach(({ expr, types, type, lanes }, k) => {
      // Scalar k of the arguments, one value per lane.
      const args = lanes[0].args.flatMap((a, i) => a.vals.map((_, j) => lanes.map(l => l.args[i].vals[j])))
      const got = s.call('f' + k, ...args)
      const tol = /inverse|determinant|tan|pow|sinh|cosh|normalize|refract|mod/.test(expr) ? 3e-3 : 2e-5
      lanes.forEach(({ args, want }, lane) => {
        try { close(got[lane], want, `${expr} ${types} ${args.map(a => a.vals)} lane ${lane}`, tol) } catch (e) { bad.push(e.message) }
      })
    })
    assert.deepEqual(bad, [])
  })
  test(`${label}: math functions are as exact as GLSL asks for`, async () => {
    const names = 'sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh exp exp2 log log2'.split(' '), f32 = Math.fround
    const c = compile(parse(names.map(f => `float ${f}_(float x){return ${f}(x);}`).join('') + 'float pow_(float x,float y){return pow(x,y);} float atan2_(float y,float x){return atan(y,x);}'))
    const s = await instantiate(c), reference = f => f == 'exp2' ? x => 2 ** x : Math[f], MIN = 2 ** -126
    assert.deepEqual(WebAssembly.Module.imports(new WebAssembly.Module(c.bytes)), [])
    const ulp = x => 2 ** (Math.max(Math.floor(Math.log2(Math.abs(x))), -126) - 23)
    // The largest error. GLSL has no limits for trigonometry: those here are what it should be.
    const limit = (f, want, x, y) => /^exp/.test(f) ? (3 + 2 * Math.abs(x)) * ulp(want)
      : /^log/.test(f) ? x >= .5 && x <= 2 ? 2 ** -21 : 3 * ulp(want)
      : f == 'pow' ? (4 + 4 * Math.abs(y * Math.log2(x))) * ulp(want) + 1e-30
      : f == 'tan' ? 8 * ulp(want) * (1 + Math.abs(want)) + 4e-7 : 4e-7 * Math.max(1, Math.abs(want)) * (/nh$|sh$/.test(f) ? 1 + Math.abs(x) : 1)
    const check = (f, ...args) => s.call(f + '_', ...args).forEach(([got], k) => {
      const a = args.map(v => v[k]), want = reference(f)(...a)
      // Results that are denormal can be 0
      assert.ok(Object.is(got, f32(want)) || Math.abs(got - want) <= limit(f, want, ...a) || Math.abs(want) < MIN && Math.abs(got) <= MIN, `${f}(${a}): got ${got} want ${want}`)
    })
    const random = (lo, hi) => LANES.map(() => f32(lo + rnd() * (hi - lo))), same = x => LANES.map(() => x)
    const ranges = { asin: [-1, 1], acos: [-1, 1], atanh: [-1, 1], acosh: [1, 50], log: [0, 50], log2: [0, 50], sin: [-9999, 9999], cos: [-9999, 9999], tan: [-30, 30], exp: [-105, 90], exp2: [-150, 129] }
    for (let i = 0; i < 500; i++) {
      for (const f of names) check(f, random(...ranges[f] || [-20, 20]))
      for (const f of ['log', 'log2']) check(f, random(.4, 2.1))
      check('pow', random(0, 9), random(-30, 30)); check('pow', random(0, 1), random(0, 9)); check('atan2', random(-5, 5), random(-5, 5))
    }
    // Infinite, NaN or around the largest and smallest results
    const special = [0, -0, 1, -1, Infinity, -Infinity, NaN, .5, -2, 2, 8]
    for (const x of special) {
      for (const f of names) check(f, same(x))
      for (const y of special) { if (Math.abs(x) < Infinity || Math.abs(y) == Infinity || y != y) check('atan2', same(x), same(y)); if (x > 0 && (x < Infinity || y)) check('pow', same(x), same(y)) }
    }
    for (let k = -40; k <= 40; k++) { check('exp2', same(f32(128 + k * 2 ** -17))); check('exp2', same(f32(-126 + k * 2 ** -17))); check('exp', same(f32(88.72284 + k * 2 ** -17))); check('exp', same(f32(-87.33654 + k * 2 ** -17))) }
    const exact = (f, x, want) => s.call(f + '_', ...x.map(same)).forEach(([got]) => assert.equal(got, want, `${f}(${x})`))
    exact('sin', [0], 0); exact('cos', [0], 1); exact('tanh', [1000], 1); exact('tanh', [-1000], -1); exact('pow', [0, 0], 1); exact('pow', [0, 3], 0)
    for (let n = -126; n < 128; n++) { exact('exp2', [n], 2 ** n); exact('log2', [2 ** n], n) }
    // sin and cos stay in range, also where they are meaningless
    for (const f of ['sin', 'cos']) for (let x = 1; x < 3e38; x *= 1.37) s.call(f + '_', same(f32(x))).forEach(([y]) => {
      assert.ok(Math.abs(y) <= 1, `${f}(${f32(x)}) is ${y}`)
      if (x < 1e6) assert.ok(Math.abs(y - Math[f](f32(x))) < (x < 1e5 ? 2e-6 : 1e-4), `${f}(${f32(x)}) is ${y}`)
    })
    const p = await build(Array.from({ length: 8 }, (_, i) => `float p${i + 1}(float x){return pow(x,${i + 1}.);}`).join(''))
    for (let n = 1; n < 9; n++) close(p.call('p' + n, [-1.5, 0, 3, -2]).flat(), [-1.5, 0, 3, -2].map(x => x ** n), `pow(x, ${n}.)`, 1e-6)
  })
  test(`${label}: half floats, all values`, async () => {
    const s = await build('vec2 u(uint x){return unpackHalf2x16(x);} uint p(vec2 x){return packHalf2x16(x);}')
    const ref = h => { const e = h >> 10 & 31, m = h & 1023; return (h >> 15 ? -1 : 1) * (e == 31 ? m ? NaN : Infinity : e ? 2 ** (e - 25) * (1024 + m) : m * 2 ** -24) }
    for (let h = 0; h < 65536; h += 4) {
      const words = LANES.map(k => (h + k) | (65535 - h - k) << 16), got = s.call('u', words)
      LANES.forEach(k => assert.ok(Object.is(got[k][0], ref(h + k)) && Object.is(got[k][1], ref(65535 - h - k)), `${h + k} ${got[k]}`))
      const packed = s.call('p', got.map(([a]) => a == a ? a : 0), 0)
      LANES.forEach(k => got[k][0] == got[k][0] && assert.equal(packed[k][0], h + k))
    }
  })

  // Runs `src` with the same arguments in each lane, so that every lane must give `want`.
  const t = (name, src, args, want) => test(`${label}: ${name}`, async () => {
    const got = (await build(src)).call('f', ...args)
    LANES.forEach(k => close(got[k], want, `${name}, lane ${k}`))
  })
  // Runs `src` with different arguments in each lane, as in `lanes`: [[args, want], ...].
  const each = (name, src, lanes) => test(`${label}: ${name}`, async () => {
    const s = await build(src), got = s.call('f', ...lanes[0][0].map((_, i) => lanes.map(l => l[0][i])))
    LANES.forEach(k => close(got[k], lanes[k][1], `${name}, lane ${k}`))
  })
  t('loops', 'int f(int n){int s=0; for(int i=0;i<n;i++){ if(i==2) continue; if(i==6) break; s+=i; } return s;}', [100], 13)
  each('loops, lanes', 'int f(int n){int s=0; for(int i=0;i<n;i++){ if(i==2) continue; if(i==6) break; s+=i; } return s;}', [[[0], 0], [[3], 1], [[5], 8], [[100], 13]])
  t('do while continue', 'int f(int n){int s=0; do { n--; if (n==3) continue; s+=n; } while(n>0); return s;}', [5], 7)
  each('do while, lanes', 'int f(int n){int s=0; do { n--; if (n==3) continue; s+=n; } while(n>0); return s;}', [[[5], 7], [[1], 0], [[0], -1], [[3], 3]])
  t('while decl', 'int f(int n){int s=0; while(bool b = n > 0){ s+=n--; } return s;}', [4], 10)
  each('infinite for, lanes', 'int f(int n){int s=0; for(;;){ if(s>n) return s; s+=3; } }', [[[10], 12], [[0], 3], [[-1], 0], [[30], 33]])
  t('while true', 'int f(int n){int s=0; while(true){ if(s>n) break; s+=3; } return s; }', [10], 12)
  each('nested loops, lanes', 'int f(int n){int s=0; for(int i=0;i<n;i++){ for(int j=0;j<i;j++){ if(j==3) break; if((i+j)%2==1) continue; s+=i*10+j; } if (s>200) return -s; } return s;}',
    [[[1], 0], [[4], 20 + 31], [[6], 20 + 31 + 40 + 42 + 51], [[8], -(184 + 60 + 62)]])
  test(`${label}: switch`, async () => {
    const s = await build('int f(int n){int r=0; for (int i=0;i<2;i++) { switch(n){ case 1: r+=1; case 2: r+=2; break; default: r+=10; case -5: r+=20; break; case 7: continue; } r+=100; } return r;} int g(int n){switch(n){case 1: return 5;} return 6;} int h(int n){switch(n){} return 1;}')
    assert.deepEqual(s.call('f', [1, 2, 3, -5]).flat(), [206, 204, 260, 240]); assert.deepEqual(s.call('f', 7).flat(), [0, 0, 0, 0])
    assert.deepEqual(s.call('g', [1, 2, 1, 0]).flat(), [5, 6, 5, 6]); assert.deepEqual(s.call('h', 1).flat(), [1, 1, 1, 1])
  })
  each('arrays', 'float f(int i){float a[5]; for(int k=0;k<5;k++) a[k]=float(k*k); a[i]+=.5; float b[5]=a; a[i]=0.; return b[i];}', [[[3], 9.5], [[0], .5], [[4], 16.5], [[1], 1.5]])
  each('arrays in memory', 'float f(int i){float a[20]; for(int k=0;k<20;k++) a[k]=float(k*k); a[i]+=.5; if (i > 10) a[i-1]=-1.; float b[20]=a; a[i]=0.; return b[i]+b[10]+a[i];}',
    [[[3], 109.5], [[12], 144.5 + 100], [[19], 361.5 + 100], [[0], 100.5]])
  if (safe) t('index clamp', 'float f(int i){float a[3]=float[](1.,2.,3.); a[i]=9.; return a[0]+a[1]*10.+a[2]*100.;}', [-1], 921)
  if (safe) each('index clamp in memory', 'float f(int i){float a[12]; for(int k=0;k<12;k++) a[k]=0.; a[i]=9.; return a[0]+a[11]*10.;}', [[[-1], 90], [[0], 9], [[11], 90], [[100], 90]])
  each('vector index', 'vec4 f(int i){vec3 v=vec3(1,2,3); v[i]=7.; float r=v[i]; v.zyx[i]+=1.; return vec4(v,r);}', [[[0], [7, 2, 4, 7]], [[1], [1, 8, 3, 7]], [[2], [2, 2, 7, 7]], [[0], [7, 2, 4, 7]]])
  t('matrix index', 'vec3 f(int i,int j){mat3 m=mat3(1.); m[i][j]=5.; m[j]=m[j].zxy; m[i].xy*=2.; return m[i];}', [1, 2], [0, 2, 5])
  t('rvalue index', 'vec2 g(int i){return vec2(i,i+1);} float f(int i){return g(5)[i]+vec2[](vec2(1,2),vec2(3,4))[i].y+mat2(1,2,3,4)[i][1-i];}', [1], 6 + 4 + 3)
  t('swizzle write', 'vec4 f(){vec4 v=vec4(1,2,3,4); v.wx=v.xy; v.yz=v.zy; v=v.wzyx; return v;}', [], [1, 2, 3, 2])
  t('order of effects', 'ivec4 f(int i){int a=i+++i; int b=i; int c=(i=10)+i; int d=i-(i=3); return ivec4(a,b,c,d);}', [1], [3, 2, 20, 7])
  t('order: vectors', 'vec2 g(inout vec2 v){v+=1.;return v;} vec4 f(){vec2 v=vec2(1); vec2 a=v+g(v)*10.+v; return vec4(a,v);}', [], [23, 23, 2, 2])
  t('post/pre', 'ivec4 f(int i){int a[3]; a[0]=a[1]=a[2]=0; int j=0; a[j++]=i++; a[j++]+=++i; return ivec4(a[0],a[1],i,j);}', [5], [5, 7, 7, 2])
  t('short circuit', 'int c; bool g(bool x){c++;return x;} int f(){ c=0; bool a=g(false)&&g(true); bool b=g(true)||g(true); bool d=false?g(true):false; if(a||!b||d) c+=100; return c;}', [], 2)
  each('short circuit, lanes', 'int c; bool g(bool x){c++;return x;} int f(int n){ c=0; bool a=n>0&&g(n>1); bool b=n<3||g(n>5); return c*100+int(a)*10+int(b);}',
    [[[0], 1], [[1], 101], [[2], 111], [[9], 211]])
  t('out params', 'void g(in float x, out vec2 o, inout int n, float m[2]){o=vec2(x,m[1]);n*=2;m[1]=0.;x=9.;} vec4 f(){vec4 r; int n[2]; n[1]=4; float m[2]=float[](5.,6.); int i=1; g(1.,r.wx,n[i],m); r.y=float(n[1]); r.z=m[1]; return r;}', [], [6, 8, 6, 1])
  each('out params and returns, lanes', 'float g(float x, out float o, inout int n){ o=-1.; if (x < 0.) { n=0; return -x; } o=x*2.; if (x > 5.) return 5.; n+=1; o+=1.; return x; } vec3 f(float x){ float o; int n=7; float r=g(x,o,n); return vec3(r,o,n); }',
    [[[-3], [3, -1, 0]], [[1], [1, 3, 8]], [[9], [5, 18, 7]], [[2], [2, 5, 8]]])
  t('modf', 'vec4 f(vec2 v){vec4 r; r.zw=modf(v,r.xy); return r;}', [1.5, -2.25], [1, -2, .5, -.25])
  t('structs', 'struct S{float x; vec2 y[2]; mat2 m;}; S mk(float a){return S(a,vec2[](vec2(a),vec2(2.*a)),mat2(a));} vec4 f(int i){S s[2]; s[0]=mk(1.); s[i]=mk(3.); s[i].y[i].x+=1.; S q=s[i]; return vec4(q.y[1],q.m[1][1],float(s[0]==mk(1.)));}', [1], [7, 6, 3, 1])
  each('const tables', 'const float W[12]=float[](1.,2.,3.,4.,5.,6.,7.,8.,9.,10.,11.,12.); float g(int i){return W[i];} float f(int i){const int T[5]=int[](5,4,3,2,1); return W[i]+g(T[i])+float(W.length());}',
    [[[1], 2 + 5 + 12], [[0], 1 + 6 + 12], [[4], 5 + 2 + 12], [[3], 4 + 3 + 12]])
  t('shadowing', 'float f(float a){float b=a; {float a=b+1.; b=a*2.;} for(int a=0;a<2;a++) b+=float(a); return a+b;}', [3], 12)
  if (safe) t('locals zeroed in loops', 'int f(){int s=0; for(int i=0;i<3;i++){int k; k+=1; s+=k; float a[100]; a[i]+=1.; s+=int(a[0]+a[1]+a[2]);} return s;}', [], 6)
  each('integer edges', 'ivec4 f(int a,int b){return ivec4(a/b,a%b,a/(b+1),(a+5)%(b+1));}', [[[-2147483648, -1], [-2147483648, 0, -2147483648, 0]],
    [[7, 2], [3, 1, 2, 0]], [[-7, 2], [-3, -1, -2, -2]], [[2147483647, -2], [-1073741823, 1, -2147483647, 0]]])
  each('unsigned division', 'uvec2 f(uint a,uint b){return uvec2(a/b,a%b);}', [[[-1, 3], [1431655765, 0]], [[-1, -2], [1, 1]], [[7, 0], [7, 0]], [[100, 7], [14, 2]]])
  each('shifts, lanes', 'ivec3 f(int a,int b){return ivec3(a<<b,a>>b,int(uint(a)>>uint(b)));}', [[[1, 4], [16, 0, 0]], [[-16, 2], [-64, -4, 1073741820]], [[5, 0], [5, 5, 5]], [[3, 31], [-2147483648, 0, 0]]])
  t('comma', 'int f(int a){int b=(a++,a+=2,a); return b,a*b;}', [1], 16)
  t('compound mat', 'vec2 f(vec2 v){mat2 m=mat2(1,2,3,4); m*=m; v*=m; return v;}', [1, 2], [7 + 20, 15 + 44])
  t('big arrays', 'float[1200] mk(float x[1200], float s){ for(int i=0;i<1200;i++) x[i]*=s; return x; } float f(int n){ float a[1200]; for(int i=0;i<1200;i++) a[i]=float(i); float b[1200]=mk(mk(a,2.),3.); return b[n]+a[n]; }', [100], 700)
  t('many locals params', 'mat4 g(mat4 a, mat4 b){return a*b;} float f(){mat4 a=mat4(2.); a=g(g(a,a),a); return a[3][3];}', [], 8)
  test(`${label}: globals reset and uniforms`, async () => {
    const s = await build(`float acc${safe ? '' : ' = 0.'}; int n = 3; float big[20] = float[](1.,2.,3.,4.,5.,6.,7.,8.,9.,10.,11.,12.,13.,14.,15.,16.,17.,18.,19.,20.);
    layout(std140) uniform B { mat2 m; vec2 off[2]; }; uniform L { vec3 d; } light; uniform bool on; uniform uint U; out vec4 color; uniform float un;
    in float x;
    void main(){ acc+=1.; n+=1; big[n]+=1.; color=vec4(m*off[n-3],acc,big[4]); if(on && x > 0.) color.x=light.d.y+float(U); }`)
    s.set('m', [1, 0, 0, 2]); s.set('off', [9, 9, 3, 4]); s.set('light', [1, 2, 3]); s.set('U', 4294967295); s.set('on', false); s.set('x', [1, 0, 1, 0])
    assert.deepEqual(s.get('m'), [1, 0, 0, 2])
    for (let i = 0; i < 3; i++) { s.exports.main(); assert.deepEqual(s.get('color'), LANES.map(() => [3, 8, 1, 6])) }
    s.set('on', true); s.exports.main(); assert.deepEqual(s.get('color').map(c => c[0]), [2 ** 32, 3, 2 ** 32, 3]); assert.equal(s.get('U')[0], 4294967295)
    s.set('x', -1, 0); s.exports.main(); assert.deepEqual(s.get('color').map(c => c[0]), [3, 3, 2 ** 32, 3]); assert.deepEqual(s.get('x', 0), [-1])
    if (strict) assert.throws(() => s.set('m', 1)), assert.throws(() => s.get('zzz'))
  })
  test(`${label}: discard`, async () => {
    const s = await build(`in float x; out vec4 c; float g(float v){ if(v<0.) discard; return v; } float h(float v){return g(v)+1.;} void main(){ c=vec4(0); c.x=h(x); c.y=1.; }`)
    s.set('x', [-1, 1, -2, 3]); s.exports.main(); assert.equal(s.exports.discarded.value, 0b0101)
    assert.deepEqual(s.get('c', 1), [2, 1, 0, 0]); assert.deepEqual(s.get('c', 3), [4, 1, 0, 0]); assert.deepEqual(s.get('c', 0), [0, 0, 0, 0])
    s.set('x', 1); s.exports.main(); assert.equal(s.exports.discarded.value, 0); assert.deepEqual(s.get('c'), LANES.map(() => [2, 1, 0, 0]))
    const t = await build(`in float x; out vec4 c; void main(){ c=vec4(1); for (int i=0;i<4;i++) { if (float(i)==x) discard; c.x+=1.; } c.y=2.; }`)
    t.set('x', [0, 2, 9, 3]); t.exports.main(); assert.equal(t.exports.discarded.value, 0b1011)
    assert.deepEqual(t.get('c'), [[1, 1, 1, 1], [3, 1, 1, 1], [5, 2, 1, 1], [4, 1, 1, 1]])
  })
  test(`${label}: imports`, async () => {
    const env = define(`float noise(vec2 p); void light(const in vec3 s, out vec3 r, inout int n); genType sin(genType x, int o); const int LIMIT; float helper(float x){ float t = x; return t*2.; }
      uniform Cam { mat2 view; }; struct Surface { vec3 a; float r; }; inout Surface surface; uniform float uTime;`, es300)
    const c = compile(parse(`const float k = noise(vec2(1,2)); uniform highp sampler3D tex; out vec4 o;
      void main(){ vec3 r; int n=2; light(vec3(1,2,3),r,n); o=vec4(r.x+k,float(n+LIMIT),helper(2.)+sin(1.,3)+sin(0.),view[1].x); o+=texture(tex,vec3(.5)).wzyx; surface.a*=uTime; }`, env))
    assert.deepEqual(c.imports.map(i => i.name).sort(), ['light(vec3,vec3,int)', 'noise(vec2)', 'sin(float,int)', 'texture(sampler3D,vec3)'])
    const s = await instantiate(c, { 'noise(vec2)': (x, y) => x + y, 'light(vec3,vec3,int)': (a, b, c, n) => [c, b, a, n * 10], 'sin(float,int)': (x, o) => x * o,
      'texture(sampler3D,vec3)': (t, u, v) => [t, u, v, 0] })
    s.set('LIMIT', 5); s.set('view', [1, 2, 3, 4]); s.set('tex', 8); s.set('surface', [[1, 2, 3, 4], [2, 2, 2, 2], [0, 0, 0, 0], [1, 1, 1, 1]]); s.set('uTime', 2)
    s.exports.main(); assert.deepEqual(s.get('o'), LANES.map(() => [6, 25.5, 7.5, 11])); assert.deepEqual(s.get('surface'), [[2, 4, 6, 4], [4, 4, 4, 2], [0, 0, 0, 0], [2, 2, 2, 1]])
  })
  test(`${label}: imports are called for the lanes that run them`, async () => {
    const lanes = []
    const s = await build(`uniform highp sampler3D tex; in float x; out vec4 o; void main(){ o = vec4(0); if (x > 0.) o = texture(tex, vec3(x, 1, 0)); else if (x < -5.) discard; bool b = texture(tex, vec3(9)).x > 0. && x > 0.; o.w = float(b); }`,
      { 'texture(sampler3D,vec3)': (t, u, v) => (lanes.push(u), [u * 2, t, v, 1]) })
    s.set('tex', 3); s.set('x', [1, -1, -9, 2]); s.exports.main()
    assert.deepEqual(lanes, [1, 2, 9, 9, 9]); assert.equal(s.exports.discarded.value, 0b0100)
    assert.deepEqual(s.get('o', 0), [2, 3, 1, 1]); assert.deepEqual(s.get('o', 1), [0, 0, 0, 0]); assert.deepEqual(s.get('o', 3), [4, 3, 1, 1])
  })
  test(`${label}: derivatives`, async () => {
    const s = await build(`in vec2 p; out vec4 c; out vec3 w; void main(){ float v = p.x * p.x + 3. * p.y * p.x; c = vec4(dFdx(v), dFdy(v), dFdx(p)); w = fwidth(vec3(-v, p)); }`)
    s.set('p', [[2, 5], [2, 6], [3, 5], [3, 6]]); s.exports.main()
    // v: 34, 40, 54, 63
    assert.deepEqual(s.get('c'), [[20, 6, 1, 0], [23, 6, 1, 0], [20, 9, 1, 0], [23, 9, 1, 0]])
    assert.deepEqual(s.get('w'), [[26, 1, 1], [29, 1, 1], [29, 1, 1], [32, 1, 1]])
  })
  test(`${label}: builtin vars, invariant`, async () => {
    const s = await build('in vec3 pos; invariant gl_Position; void main(){ gl_Position=vec4(pos*float(gl_VertexID+gl_MaxDrawBuffers),1); gl_PointSize=1.; }', {}, es300Vertex)
    s.set('pos', [1, 2, 3]); s.set('gl_VertexID', [1, 2, 3, 4]); s.exports.main(); assert.deepEqual(s.get('gl_Position'), [1, 2, 3, 4].map(n => [1, 2, 3].map(x => x * (n + 4)).concat(1)))
  })
  test(`${label}: overloads, unused code, errors`, async () => {
    const s = await build('float g(vec2 x){return x.x;} float g(float x){return x;} float memory(){return 1.;}')
    assert.deepEqual(Object.keys(s.exports).sort(), ['discarded', 'g(float)', 'g(vec2)', 'memory', 'memory()'])
    assert.equal(compile(parse('uniform sampler2D s; vec4 u(){return texture(s,vec2(0));} void main(){}', es300)).imports.length, 0)
    if (!strict) return  // incorrect programs are undefined behaviour
    const bad = (src, re, o) => assert.throws(() => compile(parse(src, es300), o), re)
    bad('int f(int n); int g(int n){return f(n);} int f(int n){return g(n);}', /recursive/); bad('float g(float x); float f(){return g(1.);}', /no body/)
    bad('void f(){float x=true;}', /mismatch/); bad('void f(){int i; i+1.;i=i+1.;}', /Invalid operands/); bad('void f(){const int i=1; i=2;}', /constant/); bad('void f(){}', /No function/, { exports: ['z'] })
    bad('void f(){ vec2 a; vec3 b; float f=(a*b).x; }', /Invalid operands/); bad('void f(){ mat2 m; vec3 v; float f=(m*v).x; }', /Invalid operands/)
    bad('void f(){break;}', /outside/); bad('void f(){ if (1) ; }', /bool/); bad('void f(){ vec3 a = vec3(1,2); }', /Wrong number/)
    bad('uniform float u; void f(){ u = 1.; }', /constant/)
  })
  t('x / 0 and min / -1 do not trap', 'int f(int a,int b){int x=a/0; int y=a/(b+1); uint z=uint(a)/uint(b+1); return a/b;}'.replace('a/0', 'a/(b-b)'), [-2147483648, -1], -2147483648)
  t('vector % with a zero component', 'ivec2 f(ivec2 a,ivec2 b){return ivec2((a%b).y,(a%b.y).x);}', [7, 8, 0, 3], [2, 1])
  each('% only where the test holds', 'int f(int a,int b){return b!=0?a%b:-1;}', [[[7, 0], -1], [[7, 4], 3], [[8, 0], -1], [[9, 2], 1]])
  each('indices only where the test holds', 'const float W[6]=float[](1.,2.,3.,4.,5.,6.); float f(int i){float a[8]; a[2]=1.; return i>=0&&i<6&&W[i]>0.?W[i]*a[2]:7.;}', [[[1e9], 7], [[-5], 7], [[2], 3], [[5], 6]])
  t('unreachable index out of range', 'float f(int i){float a[8]; a[0]=3.; if(i>5) a[(0,-1)]=1.; return a[0];}', [1], 3)
  each('nested conditionals with effects', 'int c; int g(int x){c+=x; return x;} int f(int n){c=0; int r=n>0?(n>1?g(1):g(2)+(n>0&&g(3)>2?g(4):0)):(n<-1||g(5)>9?g(6):g(7)); return r*100+c;}',
    [[[1], 609], [[0], 712], [[2], 101], [[-2], 606]])
  // That uses the JS Math functions, so the last bits of sin() differ: hash() can't multiply it by as much as usual.
  test(`${label}: raymarcher, compared with the scalar backend`, async () => {
    const src = `#version 300 es
    precision highp float; uniform vec2 uRes; uniform float uTime; out vec4 color;
    struct Hit { float d; int id; };
    mat2 rot(float a){ float c=cos(a), s=sin(a); return mat2(c,-s,s,c); }
    float hash(vec2 p){ return fract(sin(dot(p, vec2(12.9898,78.233)))*43.7585); }
    Hit scene(vec3 p){ p.xz *= rot(uTime); vec3 q=abs(p)-vec3(.6); float box=length(max(q,0.))+min(max(q.x,max(q.y,q.z)),0.)-.1; float fl=p.y+1.; return box<fl?Hit(box,1):Hit(fl,2); }
    vec3 normal(vec3 p){ vec2 e=vec2(1e-3,0); return normalize(vec3(scene(p+e.xyy).d-scene(p-e.xyy).d, scene(p+e.yxy).d-scene(p-e.yxy).d, scene(p+e.yyx).d-scene(p-e.yyx).d)); }
    void main(){ vec2 uv=(2.*gl_FragCoord.xy-uRes)/uRes.y; vec3 ro=vec3(0,.5,-4), rd=normalize(vec3(uv,2)); float t=0.; Hit h;
      for(int i=0;i<64;i++){ h=scene(ro+rd*t); if(h.d<1e-3||t>20.) break; t+=h.d; }
      if(t>20.){ color=vec4(0,0,0,1); return; }
      vec3 n=normal(ro+rd*t); vec3 a = h.id==1?vec3(1,.5,.2):vec3(.4); color=vec4(a*max(dot(n,normalize(vec3(1,2,-1))),.1)+hash(uv)*.01,1); }`
    const ir = parse(src, es300Fragment), c = compile(ir), s = await instantiate(c), r = await scalar.instantiate(scalar.compile(ir))
    assert.deepEqual(c.imports, [])
    for (const x of [s, r]) { x.set('uRes', [32, 16]); x.set('uTime', .6) }
    for (let y = 0; y < 16; y += 2) for (let x = 0; x < 32; x += 2) {
      const coords = LANES.map(k => [x + (k >> 1) + .5, y + (k & 1) + .5, 0, 1])
      s.set('gl_FragCoord', coords); s.exports.main()
      coords.forEach((coord, k) => { r.set('gl_FragCoord', coord); r.exports.main(); close(s.get('color', k), r.get('color'), `pixel ${coord}`, 5e-5) })
    }
  })
}

// ---- Random programs ----

// Random int programs, generated as GLSL and JS side by side, as in glerse-wasm.test.js. Each lane gets other arguments,
// so that lanes take different paths. SEED and COUNT in the environment run other ones.
const gen = (seed, defined) => {
  const rnd = n => (seed = Math.imul(seed ^ seed >>> 15, 0x2c1b3c6d) + 0x9e3779b9 | 0, ((seed ^ seed >>> 13) >>> 0) % n)
  const pick = a => a[rnd(a.length)]
  const zeros = defined ? '=int[7](0,0,0,0,0,0,0)' : ''
  let vars, id = 0, calls = true
  // lvalue: [glsl, js]
  const lv = d => {
    const v = pick(vars.filter(v => !v.ro))
    if (v.n == 1) return [v.name, v.name]
    if (rnd(2)) { const k = rnd(v.n); return [v.kind == 'vec' && rnd(2) ? `${v.name}.${'xyzw'[k]}` : `${v.name}[${k}]`, `${v.name}[${k}]`] }
    const [g, j] = ex(Math.min(d, 1))
    return defined ? [`${v.name}[uint(${g})%${v.n}u]`, `${v.name}[cl((${j}>>>0)%${v.n},${v.n})]`]
      : [`${v.name}[${g}|(g*0)]`, `${v.name}[cl(${j},${v.n})]`]
  }
  const ex = d => {
    if (d <= 0 || !rnd(5)) {
      if (rnd(3)) { const v = pick(vars); if (v.ro || v.n == 1) return [v.name, v.name]; return lv(0) }
      const c = rnd(20) - 6; return [`(${c})`, `(${c})`]
    }
    const k = rnd(14)
    if (k < 6) { const o = pick(['+', '-', '*', '/', '%', '&', '|', '^', '<<', '>>']), [a, b] = ex(d - 1), [c, e] = ex(d - 1)
      if (defined && o == '%') {
        const [x, y] = [0, 0].map(() => pick(vars.filter(v => v.n == 1)).name)
        return rnd(2) ? [`(${y}!=0?${x}%${y}:${x})`, `(${y}!=0?op['%'](${x},${y}):${x})`] : [`(${a}%(${c}|(g*0)|1))`, `op['%'](${b},${e}|1)`]
      }
      // Constant division by zero and shifts out of range are undefined, and may be folded to another value by the parser.
      return [`(${a}${o}${/[/%<>]/.test(o) ? `(${c}|(g*0))` : c})`, `op['${o}'](${b},${e})`]
    }
    if (k == 6) { const [a, b] = co(d - 1), [c, e] = ex(d - 1), [f, g] = ex(d - 1); return [`(${a}?${c}:${f})`, `(${b}?${e}:${g})`] }
    if (k == 7) { const [a, b] = lv(d), o = pick(['++', '--']), post = rnd(2); const s = o[0], u = s == '+' ? '-' : '+', el = /\[/.test(b); return [post ? `(${a}${o})` : `(${o}${a})`, post ? (el ? `(${b}${o})` : `((${b}=${b}${s}1|0)${u}1|0)`) : el ? `(${o}${b}|0)` : `(${b}=${b}${s}1|0)`] }
    if (k == 8) { const [a, b] = ex(d - 1); return [`(-(${a}))`, `(-(${b})|0)`] }
    if (k == 9) { const [a, b] = ex(d - 1), [c, e] = ex(d - 1); return [`min(${a},${c})`, `Math.min(${b},${e})`] }
    if (k == 10 && calls) { const [a, b] = ex(d - 1), v = pick(vars.filter(v => v.kind == 'vec' && v.n == 3)); return [`h(${a},${v.name})`, `h(${b},${v.name})`] }
    if (k == 11) { const [a, b] = lv(0), [c, e] = ex(d - 1); return [`(${a}=${c})`, `(${b}=${e})`] }
    if (k == 12) { const [a, b] = ex(d - 1), [c, e] = ex(d - 1); return [`(${a},${c})`, `(${b},${e})`] }
    return lv(d)
  }
  const co = d => {
    const k = rnd(5)
    if (d > 0 && k == 0) { const [a, b] = co(d - 1), [c, e] = co(d - 1), o = pick(['&&', '||']); return [`(${a}${o}${c})`, `(${b}${o}${e})`] }
    if (d > 0 && k == 1) { const [a, b] = co(d - 1); return [`(!${a})`, `(!${b})`] }
    const [a, b] = ex(d), [c, e] = ex(d), o = pick(['<', '>', '<=', '>=', '==', '!=']); return [`(${a}${o}${c})`, `(${b}${o}${e})`]
  }
  const body = (d, n) => { const save = vars; vars = [...vars]; const out = Array.from({ length: n }, () => st(d)); vars = save; return [out.map(x => x[0]).join(' '), out.map(x => x[1]).join(' ')] }
  const st = d => {
    const k = rnd(d > 0 ? 12 : 6)
    if (k < 3) { const [a, b] = lv(2), [c, e] = ex(3), o = pick(['', '', '+', '-', '*', '^', '/']); return o ? [`${a}${o}=${c};`, `as('${o}',()=>0);{${/cl\(/.test(b) ? `let r=${b.slice(0, b.indexOf('['))},i=${b.slice(b.indexOf('[') + 1, -1)},v=${e};r[i]=op['${o}'](r[i],v);` : `let v=${e};${b}=op['${o}'](${b},v);`}}`] : /cl\(/.test(b) ? [`${a}=${c};`, `{let r=${b.slice(0, b.indexOf('['))},i=${b.slice(b.indexOf('[') + 1, -1)};r[i]=${e};}`] : [`${a}=${c};`, `${b}=${e};`] }
    if (k == 3) { const [a, b] = ex(3); return [`${a};`, `${b};`] }
    if (k == 4) { const [a, b] = ex(2), name = 'v' + id++; vars.push({ name, n: 1 }); return [`int ${name}=${a};`, `let ${name}=${b};`] }
    if (k == 5) { const n = pick([2, 3, 4, 7]), name = 'w' + id++, kind = n < 7 ? 'vec' : 'arr', [a, b] = ex(1); vars.push({ name, n, kind }); return kind == 'vec' ? [`ivec${n} ${name}=ivec${n}(${a});`, `let ${name}=new Int32Array(${n}).fill(${b});`] : [`int ${name}[7]${zeros};`, `let ${name}=new Int32Array(7);`] }
    if (k < 8) { const [a, b] = co(2), [c, e] = body(d - 1, 2), [f, g] = body(d - 1, 1); return rnd(2) ? [`if(${a}){${c}}`, `if(${b}){${e}}`] : [`if(${a}){${c}}else{${f}}`, `if(${b}){${e}}else{${g}}`] }
    if (k < 10) {
      const i = 'i' + id++, n = 1 + rnd(4), save = vars; vars = [...vars, { name: i, n: 1, ro: true }]
      const [a, b] = body(d - 1, 3), q = rnd(3) ? null : co(1), w = pick(['break', 'continue']); vars = save
      const x = q ? `if(${q[0]}) ${w};` : '', y = q ? `if(${q[1]}) ${w};` : ''
      return rnd(3) ? [`for(int ${i}=0;${i}<${n};${i}++){${x}${a}}`, `for(let ${i}=0;${i}<${n};${i}++){${y}${b}}`]
        : [`{int ${i}=0; do{${x}${a}}while(++${i}<${n});}`, `{let ${i}=0; do{${y}${b}}while(++${i}<${n});}`]
    }
    if (k == 10) { const [a, b] = ex(2), cs = [0, 1, 2, 3].slice(0, 1 + rnd(4)), df = rnd(cs.length + 1); let g = '', j = ''
      const save = vars
      cs.forEach((c, i) => { const [x, y] = body(d - 1, 1), br = rnd(2) ? 'break;' : ''; const l = i == df ? 'default' : `case ${c - 1}`; g += `${l}: {${x}} ${br}`; j += `${l}: {${y}} ${br}` }); vars = save
      return [`switch(${a}){${g}}`, `switch(${b}){${j}}`] }
    const [a, b] = ex(2); return rnd(3) ? [`g^=${a};`, `{let v=${b};g^=v;}`] : [`if(${a}==3) return ${a};`, `if(${b}==3) return ${b};`]
  }
  const base = [{ name: 'g', n: 1 }, { name: 'G', n: 7, kind: 'arr' }]
  calls = false; vars = [...base, { name: 'a', n: 1 }, { name: 'p', n: 3, kind: 'vec' }]
  const h = body(1, 3), hr = ex(2)
  calls = true; vars = [...base, { name: 'a', n: 1 }, { name: 'b', n: 1 }, { name: 'c', n: 3, kind: 'vec' }]
  const f = [0, 1, 2, 3, 4, 5].map(() => st(3)), fr = ex(3)
  return [`int g${defined ? '=0' : ''}; int G[7]${zeros}; int h(int a, inout ivec3 p){${h[0]} return ${hr[0]};}
    int f(int a,int b){ivec3 c=ivec3(1,2,3); g=G[0]=0; ${f.map(x => x[0]).join('\n')} return ${fr[0]};}`,
    // Globals are always written, as constant ones are not in memory. inout is copy-in copy-out.
    `let g=0,G=new Int32Array(7); const as=()=>0; const h_=(a,p)=>{${h[1]} return ${hr[1]};}; const h=(a,q)=>{const p=q.slice(),r=h_(a,p);q.set(p);return r};
    const f=(a,b)=>{let c=Int32Array.of(1,2,3); ${f.map(x => x[1]).join('\n')} return ${fr[1]};}; const r=f(a,b); return [r,g,...G]`]
}
const op = { '+': (a, b) => a + b | 0, '-': (a, b) => a - b | 0, '*': Math.imul, '/': (a, b) => b ? a / b | 0 : a, '%': (a, b) => b ? a % b | 0 : 0,
  '&': (a, b) => a & b, '|': (a, b) => a | b, '^': (a, b) => a ^ b, '<<': (a, b) => a << b, '>>': (a, b) => a >> b }
const cl = (i, n) => i >>> 0 < n ? i : n - 1
const SEED = +process.env.SEED || 0, COUNT = +process.env.COUNT || 60
const ARGS = [[[0, 1], [5, -3], [-7, 2], [3, 3]], [[1, 0], [-1, -1], [2, 9], [-5, 4]]]

for (const { label, safe, parse, compile, instantiate } of variants) for (const defined of safe ? [true, false] : [true])
  test(`${label}: random programs${defined ? ', well defined' : ''}`, async () => {
    for (let seed = SEED; seed < SEED + COUNT; seed++) {
      const [glsl, js] = gen(seed * 7919 + 1, defined), expected = new Function('op', 'cl', 'a', 'b', js)
      const shader = await instantiate(compile(parse(glsl)))
      for (const lanes of ARGS) {
        let got
        try {
          const results = shader.call('f', lanes.map(l => l[0]), lanes.map(l => l[1])), g = shader.get('g'), G = shader.get('G')
          got = LANES.map(k => [...results[k], ...g[k], ...G[k]])
        } catch (e) { got = e.message }
        assert.deepEqual(got, lanes.map(([a, b]) => expected(op, cl, a, b).map(x => x | 0)), `seed ${seed} (${lanes})\n${glsl}`)
      }
    }
  })
