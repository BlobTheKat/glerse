// Random GLSL ES 3.00 programs for testing glerse-wgsl.js.
let seed
const rnd = n => { seed = Math.imul(seed ^ seed >>> 15, 0x2c1b3c6d); seed = Math.imul(seed ^ seed >>> 12, 0x297a2d39); seed ^= seed >>> 15; return (seed >>> 0) % n }
const pick = a => a[rnd(a.length)]
const T = ['float', 'int', 'uint', 'bool', 'vec2', 'vec3', 'vec4', 'ivec2', 'ivec3', 'bvec2', 'uvec2', 'mat2', 'mat3', 'mat2x3', 'S', 'float[3]']
const program = (s, literal) => {
  seed = s * 7919 + 13; for (let i = 0; i < 5; i++) rnd(2)
  let id = 0, depth = 0, ctr = 0, loops = 0, inFn = false
  let vars = [['float', 'uf'], ['vec3', 'uv'], ['mat2', 'um'], ['int', 'ui'], ['bool', 'ub'], ['vec2', 'ua[1]'], ['vec2', 'v'], ['int', 'n'], ['int', 'm'], ['S', 'us'], ['float[3]', 'uarr'], ['mat3', 'uS.mm'], ['mat2x3', 'uR']].map(([t, n]) => ({ t, n, ro: true }))
  const size = t => +(/\d$/.exec(t)?.[0] || 1)
  const all = t => {
    const r = vars.filter(x => x.t == t).map(x => x.n)
    for (const x of vars) {
      if (x.t == 'S' && t == 'float') r.push(x.n + '.a'); if (x.t == 'S' && t == 'vec2') r.push(x.n + '.b'); if (x.t == 'S' && t == 'bool') r.push(x.n + '.c'); if (x.t == 'S' && t == 'mat2') r.push(x.n + '.m')
      if (x.t == 'float[3]' && t == 'float') r.push(`${x.n}[${rnd(3)}]`, `${x.n}[(n + ${rnd(3)}) % 3]`)
      if (x.t == 'mat3' && t == 'vec3') r.push(`${x.n}[${rnd(3)}]`, `${x.n}[m % 3]`); if (x.t == 'mat2' && t == 'vec2') r.push(`${x.n}[${rnd(2)}]`)
      if (/^vec[234]$/.test(x.t) && t == 'float') r.push(`${x.n}.${'xyzw'[rnd(size(x.t))]}`, `${x.n}[n % ${size(x.t)}]`)
      if (/^ivec[23]$/.test(x.t) && t == 'int') r.push(`${x.n}.${'xyz'[rnd(size(x.t))]}`)
      if (/^vec[34]$/.test(x.t) && t == 'vec2') r.push(`${x.n}.${pick(['xy', 'zx', 'yy', 'bg'])}`)
    }
    return r
  }
  const writable = t => { const s = vars, w = vars.filter(x => !x.ro); vars = w; const r = all(t).filter(x => !/\.yy$/.test(x)); vars = s; return r }
  const lit = t => ({ float: () => pick(['1.', '.5', '2.25', '-1.5', '0.', '3.']), int: () => String(rnd(9)), uint: () => rnd(9) + 'u', bool: () => pick(['true', 'false']) }[t]())
  const e = t => {
    if (++depth > 5) { depth--; const a = all(t); if (a.length) return pick(a); return ctor(t, true) }
    const r = expr(t); depth--; return r
  }
  const ctor = (t, leaf) => {
    const g = leaf ? (t => all(t).length && rnd(2) ? pick(all(t)) : lit(t)) : e
    if (/^(float|int|uint|bool)$/.test(t)) return g == lit ? lit(t) : leaf ? lit(t) : `${t}(${t == 'uint' ? `abs(${e('int')})` : e(pick(t == 'int' ? ['bool', 'uint'] : t == 'bool' ? ['int'] : ['int', 'bool', 'uint']))})`
    if (t == 'S') return `S(${g('float')}, ${leaf ? ctor('vec2', 1) : e('vec2')}, ${g('bool')}, ${leaf ? ctor('mat2', 1) : e('mat2')})`
    if (t == 'float[3]') return `float[3](${g('float')}, ${g('float')}, ${g('float')})`
    if (t == 'mat2') return pick([`mat2(${g('float')})`, `mat2(${[1, 2, 3, 4].map(() => g('float'))})`, leaf ? 'mat2(1.)' : `mat2(${e('vec2')}, ${e('vec2')})`, leaf ? 'mat2(2.)' : `mat2(${e('mat3')})`])
    if (t == 'mat3') return pick([`mat3(${g('float')})`, leaf ? 'mat3(1.)' : `mat3(${e('vec3')}, ${e('vec3')}, ${e('vec3')})`, leaf ? 'mat3(2.)' : `mat3(${e('mat2')})`, leaf ? 'mat3(.5)' : `mat3(${e('vec4')}, ${e('vec2')}, ${e('vec3')})`])
    if (t == 'mat2x3') return leaf ? 'mat2x3(1.)' : pick([`mat2x3(${e('vec3')}, ${e('vec3')})`, `mat2x3(${e('mat3')})`])
    const b = { v: 'float', i: 'int', u: 'uint', b: 'bool' }[t[0]], n = size(t)
    if (leaf || rnd(2)) return `${t}(${Array.from({ length: n }, () => g(b))})`
    return n > 2 ? pick([`${t}(${e((b == 'float' ? '' : b[0]) + 'vec2')}, ${Array.from({ length: n - 2 }, () => e(b))})`, `${t}(${e(b)})`]) : pick([`${t}(${e(b)})`, t == 'vec2' ? `vec2(${e('ivec2')})` : t == 'ivec2' ? `ivec2(${e('bvec2')})` : `${t}(${e(b)})`])
  }
  // A side effect on a variable that nothing else reads until the next statement.
  const fx = t => { if (t != 'int' || inFn || ctr > 200) return null; const x = `c${ctr++}`; return pick([`(${x}++)`, `(++${x})`, `(${x} += ${rnd(5) + 1})`, `bump(${x})`, `(${x} = ${e('int')})`, `(${x} -= 2, ${x} * 3)`]) }
  const expr = t => {
    const a = all(t), k = rnd(12)
    if (k < 3 && a.length) return pick(a)
    if (k == 3) return ctor(t)
    if (k == 4 && t != 'S' && !t.includes('[')) return `(${e('bool')} ? ${e(t)} : ${e(t)})`
    if (k == 5) { const x = fx(t); if (x) return x }
    if (k == 6 && t == 'float') return `(uarr2[${rnd(3)}] * ${e('float')})`
    if (t == 'bool') return pick([() => `(${e('bool')} && ${e('bool')})`, () => `(${e('bool')} || ${e('bool')})`, () => `(${e('bool')} ^^ ${e('bool')})`, () => `!${e('bool')}`, () => `(${e('int')} ${pick(['<', '>', '<=', '>=', '==', '!='])} ${e('int')})`,
      () => { const u = pick(['ivec2', 'ivec3', 'bvec2', 'uvec2', 'bool']); return `(${e(u)} ${pick(['==', '!='])} ${e(u)})` }, () => `any(${e('bvec2')})`, () => `(${e('int')} > ${rnd(6)} && (${e('int')} < 4 || ${e('bool')}))`])()
    if (t == 'bvec2') return pick([() => `lessThan(${e('ivec2')}, ${e('ivec2')})`, () => `not(${e('bvec2')})`, () => ctor(t), () => `equal(${e('uvec2')}, ${e('uvec2')})`])()
    if (/^i/.test(t)) return pick([() => `(${e(t)} ${pick(['+', '-', '*', '&', '|', '^'])} ${e(rnd(3) ? t : 'int')})`, () => `(${e(t)} / ${rnd(4) + 1})`, () => `(abs(${e(t)}) % ${rnd(6) + 1})`, () => `(${e(t)} << ${rnd(5)})`, () => `(${e(t)} >> ${rnd(5)}u)`, () => `-(${e(t)})`, () => `~${e(t)}`, () => `${pick(['min', 'max'])}(${e(t)}, ${e('int')})`])()
    if (/^u/.test(t)) return pick([() => `(${e(t)} ${pick(['+', '-', '*', '&', '|', '^'])} ${e(rnd(3) ? t : 'uint')})`, () => `(${e(t)} / ${rnd(4) + 1}u)`, () => `(${e(t)} >> ${rnd(5)})`, () => `-(${e(t)})`, () => `~${e(t)}`])()
    const num = () => (x => `(${e(t)} ${x} ${e(rnd(3) && !(t == 'mat2x3' && x == '*') ? t : 'float')})`)(pick(['+', '-', '*']))
    if (t == 'float') return pick([num, num, () => `(${e(t)} / ${pick(['2.', '3.', '(1.5 + abs(sin(' + e(t) + ')))'])})`, () => `${pick(['sin', 'cos', 'fract', 'abs', 'sign', 'floor'].slice(0, 2).concat('abs'))}(${e(t)})`, () => `dot(${e('vec3')}, ${e('vec3')})`, () => `-(${e(t)})`, () => `clamp(${e(t)}, -2., 2.)`, () => `helper(${e('float')}, ${e('vec2')})`, () => `(${e('vec3')} * ${e('mat3')}).y`, () => `determinant(${e('mat2')})`])()
    if (/^vec/.test(t)) { const n = size(t); return pick([num, num, () => `(${e(t)} / 3.)`, () => `(${e('float')} * ${e(t)})`, () => `mix(${e(t)}, ${e(t)}, ${e('float')})`, ...(n == 2 ? [() => `(${e('mat2')} * ${e(t)})`, () => `(${e('vec3')} * ${e('mat2x3')})`, () => `mix(${e(t)}, ${e(t)}, ${e('bvec2')})`] : n == 3 ? [() => `(${e(t)} * ${e('mat3')})`, () => `(${e('mat2x3')} * ${e('vec2')})`, () => `cross(${e(t)}, ${e(t)})`, () => `${e('mat3')}[${rnd(3)}]`] : []), () => `clamp(${e(t)}, -3., 3.)`, () => `min(${e(t)}, ${e('float')})`])() }
    if (/^mat/.test(t)) return pick([num, () => `(${e(t)} / 2.)`, () => `(${e(t)} + ${e('float')})`, () => ctor(t), ...(t == 'mat2x3' ? [() => `(${e('mat3')} * ${e(t)})`, () => `(${e(t)} * ${e('mat2')})`, () => `outerProduct(${e('vec3')}, ${e('vec2')})`] : [() => `(${e(t)} * ${e(t)})`, () => `transpose(${e(t)})`, () => `matrixCompMult(${e(t)}, ${e(t)})`]), () => `-(${e(t)})`])()
    return a.length && rnd(2) ? pick(a) : ctor(t)
  }
  const block = (n, ind) => { const s = vars.length, l = []; for (let i = 0; i < n; i++) l.push(stmt(ind)); vars.length = s; return `{\n${l.join('\n')}\n${ind}}` }
  const stmt = ind => {
    const i2 = ind + '  ', k = rnd(16)
    if (k < 5) { const t = pick(T), x = e(t), n = rnd(4) ? `x${id++}` : pick(['a', 'b', 'q', 't']); if (vars.some(x => x.n == n) || id > 999) { return ind + `g += ${e('float')} * .01;` } vars.push({ t, n }); return ind + `${t} ${n} = ${x};` }
    if (k < 10) { const t = pick(T), w = writable(t); if (!w.length) return ind + `g += ${e('float')} * .01;`; const op = /^(bool|bvec2|S|float\[3\])$/.test(t) ? '=' : pick(t == 'mat2x3' ? ['=', '+='] : ['=', '+=', '-=', '*=', '=']); return ind + `${pick(w)} ${op} ${e(t)};` }
    if (ind.length > 8) return ind + `g += ${e('float')} * .01;`
    if (k == 10) return ind + `if (${e('bool')}) ${block(rnd(3) + 1, i2)}${rnd(2) ? ` else ${block(rnd(3) + 1, i2)}` : ''}`
    if (k == 11) { const v = `i${id++}`; loops++; vars.push({ t: 'int', n: v, ro: true }); const c = rnd(3) ? '' : `${i2}if (${e('bool')}) ${pick(['continue', 'break'])};\n`; const b = block(rnd(3) + 1, i2); vars.splice(vars.findIndex(x => x.n == v), 1); loops--; return ind + `for (int ${v} = 0; ${v} < ${rnd(4) + 1}${rnd(3) ? '' : ` && ${e('bool')}`}; ${v}++${rnd(4) ? '' : ', g += .1'}) {\n${c}${b}\n${ind}}` }
    if (k == 12) { const v = `i${id++}`; const b = block(rnd(2) + 1, i2); return ind + `{ int ${v} = 0; ${rnd(2) ? `do {\n${i2}if (${v} == 1 && ${e('bool')}) continue;\n${b}\n${ind}} while (++${v} < ${rnd(3) + 1});` : `while (${v}++ < ${rnd(3) + 1})\n${b}`} }` }
    if (k == 13) { const cs = [...Array(rnd(4) + 1).keys()].map(c => { const b = block(rnd(2) + 1, i2); return `${i2}${rnd(4) == 0 && c == 1 ? 'default' : `case ${c}`}: ${rnd(5) ? b : ''} ${rnd(3) ? 'break;' : ''}` }); return ind + `switch (abs(${e('int')}) % 5) {\n${cs.join('\n')} g += .5;\n${ind}}` }
    if (k == 14) { const w = writable('float'), z = writable('vec2'); if (!w.length || !z.length) return ind + 'g++;'; return ind + `g += two(${pick(w)}, ${pick(z)}, ${e('S')}) * .1;`.replace(/two\((\w+)[^,]*, (\1)\b[^,]*/, 'two(g2, v2') }
    return ind + `g ${pick(['+=', '-='])} ${e('float')} * .1;`
  }
  inFn = true; vars = vars.filter(x => !/^[nmv]$/.test(x.n)); vars.push({ t: 'float', n: 'x' }, { t: 'vec2', n: 'y' }, { t: 'int', n: 'n', ro: true }, { t: 'int', n: 'm', ro: true })
  const h = `float helper(float x, vec2 y) { int n = int(abs(x)) % 3, m = 1;\n  y *= .5;\n${block(0, '')}  ${['x = ' + e('float'), 'if (' + e('bool') + ') return ' + e('float')].join(';\n  ')};\n  return ${e('float')}; }`.replace(/helper\((?!float x, vec2 y)/g, 'pass(')
  inFn = false; vars = vars.filter(x => !/^[xynm]$/.test(x.n)); vars.push({ t: 'vec2', n: 'v', ro: true }, { t: 'int', n: 'n', ro: true }, { t: 'int', n: 'm', ro: true }, { t: 'float', n: 'g2' }, { t: 'vec2', n: 'v2' })
  if (literal) vars = [{ t: 'float', n: 'g2' }, { t: 'vec2', n: 'v2' }]
  const body = Array.from({ length: 9 }, () => stmt('  ')).join('\n')
  const sum = vars.filter(x => !x.ro).map(x => ({ float: x => x, int: x => `float(${x} % 1000)`, uint: x => `float(${x} % 1000u)`, bool: x => `float(${x})`, vec2: x => `dot(${x}, vec2(1, .3))`, vec3: x => `dot(${x}, vec3(1, .3, .7))`, vec4: x => `dot(${x}, vec4(1, .3, .7, 2))`, ivec2: x => `float((${x}.x ^ ${x}.y) % 999)`, ivec3: x => `float((${x}.x ^ ${x}.y - ${x}.z) % 999)`, uvec2: x => `float((${x}.x ^ ${x}.y) % 999u)`, bvec2: x => `float(${x}.x) + float(${x}.y) * 2.`, mat2: x => `dot(${x}[0], ${x}[1])`, mat3: x => `dot(${x}[0], ${x}[2].zxy)`, mat2x3: x => `dot(${x}[0], ${x}[1].zxy)`, S: x => `${x}.a + ${x}.b.y + float(${x}.c) + ${x}.m[1].x`, 'float[3]': x => `${x}[0] + ${x}[1] * ${x}[2]` }[x.t](x.n)))
  const parts = [0, 1, 2].map(i => sum.filter((_, j) => j % 3 == i).map(x => `clamp(${x}, -1e4, 1e4)`).join(' + ') || '0.')
  const cs = Array.from({ length: ctr }, (_, i) => `c${i}`)
  return `#version 300 es
precision highp float; precision highp int;
struct S { float a; vec2 b; bool c; mat2 m; };
in vec2 v_; flat in ivec3 fi; out vec4 o;
uniform float uf; uniform vec3 uv; uniform mat2 um; uniform int ui; uniform bool ub; uniform vec2 ua[2]; uniform S us; uniform float uarr[3];
struct M { mat3 mm; }; layout(std140, row_major) uniform B { M uS; mat2x3 uR; float uarr2[3]; };
float g = 0.;
int bump(inout int x) { x += 2; return x * 2; }
float pass(float x, vec2 y) { return x * .5 + y.x; }
float two(inout float a, out vec2 b, S s) { float t = a; a = s.a * .5; b = vec2(t, s.b.x); return t + s.b.y; }
${h}
void main() { vec2 v = floor(v_ * 8.) / 8.; int n = int(v_.x * 8.), m = int(v_.y * 8.); float g2 = .5; vec2 v2 = vec2(1, 2);
${cs.length ? `  int ${cs.map((c, i) => `${c} = ${i % 4}`).join(', ')};` : ''}
${body}
  int C = 0;${cs.map(c => ` C = (C * 3 + ${c}) % 10007;`).join('')}
  o = vec4(${parts.join(', ')}, float(C) + g); }`
}
const VS = `#version 300 es
out vec2 v_; flat out ivec3 fi;
void main() { vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4. - 1.; v_ = p * .5 + .5; fi = ivec3(5, -3, 2); gl_Position = vec4(p, .3, 1); }`
// Random programs whose results GLSL defines. `literal`: with fewer variables, so more constant expressions.
export const fuzz = (from, count, literal = false) =>
  Array.from({ length: count }, (_, i) => ({ name: `fuzz ${from + i}${literal ? ' literal' : ''}`, vs: VS, fs: program(from + i, literal), eps: 5e-3 }))
