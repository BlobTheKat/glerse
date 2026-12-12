# glerse

A tiny GLSL ES 3.00 parser. It produces a typed IR with names already resolved, meant as the input to a WGSL or WASM backend. A [WASM backend](#wasm-backend) and a [WGSL backend](#wgsl-backend) are included, as well as a [direct build](#direct-build) that compiles GLSL to WASM without the IR. Built-ins are supplied by the caller, so you can define your own kinds of shader.

```js
import { parse, builtins } from 'glerse'
const { structs, globals, functions } = parse(source, builtins.es300Fragment)  // throws SyntaxError with line:column
```

## Files

- `src/`: the sources. `glerse.js` is the parser, `glerse-wasm.js` and `glerse-wgsl.js` are the backends. `glerse-direct.js` and `glerse-direct-wasm.js` are the direct build's parser and code generator.
- `dst/`: the minified files that the package exports. `npm run build` writes `glerse.min.js`, `glerse-wasm.min.js`, `glerse-wgsl.min.js` and `glerse-direct.min.js`, and `npm run build:lax` writes [`glerse.lax.min.js`](#lax-build), [`glerse-wasm.lax.min.js`](#wasm-backend), [`glerse-wgsl.lax.min.js`](#wgsl-backend) and [`glerse-direct.lax.min.js`](#direct-build). Run them after changing `src/`.
- `test/`: `npm test` builds and tests its own variants of the parser. For the WGSL backend it compares the output with `test/wgsl/snapshot.json` (`UPDATE_SNAPSHOT=1` writes a new one after an intended change) and validates it with naga if `deno` is installed. `WGSL_GPU=1` also runs each test shader in WebGL2 and its WGSL in WebGPU in headless Chrome, and compares the pixels. `node test/wgsl/bench.mjs` times the backend.

## Build switches

Three constants at the top of `src/glerse.js` decide what `npm run build` includes. Disabled code is removed by the minifier.

- `STRICT`: when `true`, incorrect programs throw a `SyntaxError` with a reason and position. When `false`, there are no checks, and incorrect programs are undefined behaviour: they may give a wrong IR or throw anything, but parsing still terminates. The same goes for anything listed under [Limits](#limits), even if it is valid GLSL. Use it only for shaders that already pass the strict build. The IR is the same in both. Built-in functions are not declared in this build: calls that match nothing else are treated as built-ins, with a type based on their name, and `builtins` only holds variables, constants and macros.
- `BUILTINS`: which default sets to put in `builtins`. Disabled sets are absent from the object.
- `OPTIMIZATIONS`: changes to the IR that do not affect what a program does. Constant expressions are always [replaced by their value](#what-is-already-done-for-a-backend), as the backends rely on it.
  - `unused` (347 / 132 bytes minified / gzipped in strict): functions and globals that `main` does not use are left out. Inputs, outputs, uniforms and `structs` are always kept, as is everything if there is no `main`. A constant whose uses were all folded may remain.
  - `locals` (522 / 210 bytes, off by default): local variables that are never written to after a constant initializer count as constants. Scalar ones are removed. Makes parsing about 25% slower.
  - `math` (690 / 274 bytes, off by default): `pow(x, 2.)` to `pow(x, 5.)` become multiplications if `x` is a variable, field or swizzle. `x / 2.` becomes `x * .5`, and `x * 1.`, `x / 1.`, `x + 0.` and `x - 0.` become `x`. Results can differ in the last bit.
  - `branches` (192 / 69 bytes, off by default): an `if` with a constant condition is replaced by the side that runs, and `unused` ignores the other side. With `locals`, this includes `?:` and conditions that only become constant through `locals`.

Sizes with `unused`:

| Minified / gzipped | strict | lax |
|---|---|---|
| All sets | 22.0 / 8.7 KB | 15.4 / 7.0 KB |
| No sets | 18.2 / 7.8 KB | 14.5 / 6.6 KB |

### Lax build

`npm run build:lax` ignores the switches in `src/glerse.js` and writes `dst/glerse.lax.min.js`, available as `glerse/lax`: no checks, no default built-ins, and `unused`, `math` and `branches`. It is 15.3 / 6.9 KB. `builtins` is empty, so use `define` for variables such as `gl_Position`. Built-in functions work without being declared.

`build.js` exports `build(switches, file)` for other combinations. It returns the minified code of `file`, `src/glerse.js` by default, with the switches replaced; `LAX` in the same file shows the format.

## Built-ins

`parse(source, builtins)` knows the GLSL language plus the set you pass. The language includes every built-in function that GLSL allows in constant expressions (math, geometry, matrix, vector comparison, packing), so `sin` always works. Derivatives are the exception, as they belong to fragment shaders.

The defaults are in the exported `builtins` object:

| key | contents |
|---|---|
| `es300` | Texture functions, constants and macros shared by all stages |
| `es300Vertex` | `es300` plus `gl_Position`, `gl_PointSize`, `gl_VertexID`, `gl_InstanceID` |
| `es300Fragment` | `es300` plus `gl_FragCoord`, `gl_FragDepth`, `gl_FrontFacing`, `gl_PointCoord`, derivatives and texture `bias` overloads |

`define(source, base)` creates a set from GLSL declarations. `base` is optional and is not modified.

```js
import { define, parse, builtins } from 'glerse'

const effect = define(`
  #define PI 3.14159265
  struct Surface { vec3 albedo; float roughness; };
  uniform float uTime;
  inout Surface surface;
  float noise(vec2 p);
  genType wobble(genType x, float amount);
`, builtins.es300)

parse('void main() { surface.albedo *= wobble(vec3(uTime), PI); }', effect)
```

- Variables, structs, uniform blocks, constants, macros and function prototypes all work. A function may have a body, which is kept on `fn.body`.
- Prototypes can use type groups: `genType`, `genIType`, `genUType`, `genBType`, `vec`, `ivec`, `uvec`, `bvec`, `mat`, `gvec4`, `gsampler2D`, `gsampler3D`, `gsamplerCube`, `gsampler2DArray`. One overload is made per member, and groups in the same prototype advance together. Shaders cannot see these names.
- `define` can add overloads to functions in `base`. Shaders cannot overload or redefine built-in functions, as in GLSL ES 3.00, but they can shadow them with variables.
- Variables, functions and structs from `define` have `builtin: true`, and are not listed in the module returned by `parse`.
- Sets are shared between parses; do not mutate them. Identify built-in variables by `name`: a shader containing `invariant gl_Position;` gets its own copy.

## WASM backend

`glerse/wasm` compiles the IR to a WebAssembly module and runs it. It is a separate file without dependencies, 19.0 / 8.4 KB minified / gzipped.

```js
import { parse, builtins } from 'glerse'
import { compile, instantiate } from 'glerse/wasm'

const ir = parse(`
  uniform sampler2D uImage;
  uniform vec2 uSize;
  out vec4 color;
  void main() { color = texture(uImage, gl_FragCoord.xy / uSize).bgra; }
`, builtins.es300Fragment)

const shader = await instantiate(compile(ir), {
  'texture(sampler2D,vec2)': (sampler, u, v) => [u, v, 0, 1]  // your own texture lookup
})
shader.set('uSize', [640, 480])
shader.set('gl_FragCoord', [320.5, 240.5, 0, 1])
shader.exports.main()  // one invocation, here one pixel
shader.get('color')    // [0, 0.501..., 0.500..., 1]
```

- `compile(ir, { exports })` returns `{ bytes, globals, imports, exports }`. `bytes` is the module. The `exports` option lists functions by name, or by signature such as `'f(vec2,int)'`. The default is `main`, or every function if there is no `main`. Only what they use is compiled.
- `instantiate(compiled, env)` resolves to `{ instance, memory, exports, get, set }`. `get(name)` and `set(name, values)` access inputs, outputs and uniforms, including built-in ones that the shader uses, and members of unnamed uniform blocks.

**Values** are flat lists of scalars in the same order as `value` in the [IR](#ir). Floats are `f32`. Everything else is `i32`: bools are 0 or 1, and samplers are numbers of your choice that are passed on to the texture functions.

**Imports**: the module does not contain the built-in functions that need the host: textures, derivatives and prototypes from `define` without a body. Pass them in `env`, named by signature. `compile` lists those that are needed in `imports`, and instantiation fails if one is missing. Trigonometry, exponentials and the like come from the JS `Math` object, which `instantiate` passes as the import module `math`.

**Calls**: exported and imported functions take the scalars of their `in` and `inout` parameters. They return those of the result, then of `out` and `inout` parameters: one number, or an array if there are several. `uint`s are passed as signed numbers, so use `x >>> 0`; `get` already does.

**Memory**: for speed, write to `memory` directly instead of using `get` and `set`. Each entry of `globals` has a `name`, `type` and byte `offset`. Scalars take 4 bytes each without padding, so uniform blocks do **not** have the std140 layout.

**Invocations**: each call of an export is a new invocation, so globals that are not inputs, outputs or uniforms are reset. Outputs keep their value until they are written: set `gl_FragDepth` beforehand if the shader may not write it. After a `discard`, `shader.exports.discarded.value` is 1.

**Limits**

- Invocations run one at a time and do not see their neighbours, so there is no default for `dFdx`, `dFdy` and `fwidth`.
- Recursion is rejected, as in GLSL.
- Precision qualifiers are ignored: everything has 32 bits.
- Integer `x / 0` is `x`, but constant expressions evaluated by the parser may differ, e.g. `5 / 0` is 0.

**Build switches** at the top of `src/glerse-wasm.js`, both `true` by default:

- `STRICT`: when `true`, type errors that the parser does not find, such as `float x = true;`, throw a `TypeError`. When `false`, there are no checks, and the size is 17.6 / 7.8 KB. `npm run build:lax` writes this build as `dst/glerse-wasm.lax.min.js`, available as `glerse/wasm/lax`, with `SAFE` as it is in the source.
- `SAFE`: when `true`, shaders are predictable where GLSL leaves the outcome undefined: indices are clamped, `x % 0` is 0, and variables without an initializer are 0. When `false`, an index out of range accesses other variables or traps, `x % 0` traps for scalars, and variables start with leftover values, also from earlier invocations. Anything that GLSL ES 3.00 defines is the same in both. The size hardly changes. Shaders only get much faster if they have large arrays without an initializer, which are otherwise cleared at each declaration.

## Direct build

`glerse/direct` turns GLSL into a WebAssembly module in one pass, without building the IR. It does the same as `glerse/lax` with `glerse/wasm/lax`, but `glerse/direct/lax` is one file of 32.7 / 14.2 KB minified / gzipped instead of 15.3 + 17.6 / 6.9 + 7.8 KB, and transpiles about 30% faster. The modules it makes run as fast and are about 2% smaller in total, though a few are slightly larger.

```js
import { compile, instantiate, builtins } from 'glerse/direct'

const shader = await instantiate(compile(source, builtins.es300Fragment), env)
```

- `compile(source, builtins, { exports })` returns what `compile` of the [WASM backend](#wasm-backend) returns, and `instantiate` is the same. Everything said there about values, imports, calls, memory and invocations holds here too.
- `define(source, base)` and `builtins` work as in the [parser](#built-ins). The body of a function from `define` is kept as text and compiled into each shader that calls it.
- There is no `parse`, and no IR.

**Differences** from the parser and the WASM backend:

- There are no checks, as with `STRICT = false` in both. Incorrect programs are undefined behaviour, but compiling always terminates. Use it for shaders that already pass the strict builds.
- Recursion is not rejected. It works, within the WASM stack.
- Functions and globals that the exports do not use are always left out, as with `unused`.
- Whether an array or struct is kept in WASM locals or in memory depends on its size and on whether the source indexes a variable with the same name with a non-constant index anywhere. This only affects speed.

**Build switches** at the top of `src/glerse-direct.js`: `BUILTINS`, as in the [parser](#build-switches), and these `OPTIMIZATIONS`, all off by default:

- `locals` (no size cost): local variables that are never written to after a constant initializer count as constants.
- `math` (352 / 157 bytes): the same as in the parser. Results can differ in the last bit.
- `branches` (95 / 43 bytes): an `if` or `?:` with a constant condition compiles only the side that runs. With `locals`, this includes conditions that only become constant through `locals`.

`SAFE` at the top of `src/glerse-direct-wasm.js` is the same as in the WASM backend.

`npm run build` writes `dst/glerse-direct.min.js` with the switches as they are in `src/`. `npm run build:lax` writes `dst/glerse-direct.lax.min.js`, available as `glerse/direct/lax`, with `DIRECT_LAX` from `build.js`: no default built-ins, `math` and `branches`. `build(switches, DIRECT)` builds other combinations, as for the parser.

## WGSL backend

`glerse/wgsl` translates the IR to WGSL for WebGPU. It is a separate file without dependencies, 31.0 / 13.5 KB minified / gzipped, and works with any build of the parser from the same version.

```js
import { parse, builtins } from 'glerse'
import { toWGSL, linkWGSL } from 'glerse/wgsl'

const { vertex, fragment, buffers, textures, attributes, targets, warnings } =
  linkWGSL(parse(vs, builtins.es300Vertex), parse(fs, builtins.es300Fragment))
```

- `linkWGSL(vertexIR, fragmentIR, options)` translates both stages together: varyings are matched by name and uniforms are shared. It returns the WGSL of each stage plus the resources below.
- `toWGSL(ir, options)` translates one module and returns `{ code, initFunction, names, ... }`. With `stage: 'vertex'` or `'fragment'` it makes an entry point. Without one, all functions are translated, `in` and `out` globals become private variables, `initFunction`, if not null, must be called before any other function, and `names` gives the WGSL name of each function by its GLSL signature, as in `{ 'mainImage(vec4, vec2)': 'a' }`.

**Names** in the WGSL are short and made up (`a`, `b`, … `Z`, then longer ones), so they never clash with WGSL keywords or built-ins. The exceptions are the entry point, whatever `prelude` declares, and structs from `define` with their members: those keep their names, so `prelude` can use them, and they must be valid in WGSL. `prelude` cannot use other names from GLSL; pass values to its functions as parameters. Resources, attributes and varyings are reported by their GLSL names.

**Options**: `entryPoint` (`'main'`), `group` (bind group of all resources, 0), `flipY` (false), `convertDepth` (true: clip space depth -w..w becomes 0..w), `varyings` (`{ name: location }`, for `toWGSL`), `prelude` (WGSL put before the code), `functions` (WGSL for bodiless prototypes from `define`, by name or signature, as a function name or `(...args) => expression`) and `variables` (WGSL expressions for variables from `define`).

**Resources** the code uses:

- `buffers`: `{ name, type, group, binding, size, members }`, all in std140 layout. Each member has a `name`, `type`, `offset` and `size`, arrays a `stride`, matrices a `columnStride` and `rowMajor`, and structs their own `members`. Each uniform block gets its own buffer, named after the block, and so does each element of an array of blocks, as in `B[0]`. All other uniforms, structs included, are members of the buffer `uniforms`.
- `textures`: `{ name, type, group, binding, samplerBinding, sampleType, viewDimension }`. Samplers in arrays and structs become separate textures, named like `a[0]` and `s.a`.
- `attributes` and `targets`: `{ name, type, location }` of vertex inputs and fragment outputs. `varyings`: `{ name: location }`.

**Differences from OpenGL**

- Unless `flipY` is set, using `gl_FragCoord` adds a float `gl_ViewportHeight` to `uniforms`: set it to the height of the render target. With `flipY`, framebuffers have the OpenGL layout but the winding order is reversed, so use `frontFace: 'cw'`.
- Integer textures are read at the nearest texel with clamp-to-edge wrapping. Integer cube maps are bound as `'2d-array'`.
- Flat varyings come from the first vertex rather than the last.
- Points are one pixel: `gl_PointSize` is ignored and `gl_PointCoord` is the center.
- Comparison samplers read level 0 in vertex shaders and when given a level or gradient.

Those that change what a shader does are listed in `warnings`. Arrays of samplers and of uniform blocks need constant indices; other unsupported input throws an `Error`.

**Build switch**: `STRICT` at the top of `src/glerse-wgsl.js`, `true` by default. When `false`, there are no checks: incorrect input, such as stages that do not link, a missing `main()` or a `prelude` without a function the shader needs, gives invalid WGSL or throws anything, but translation always ends. Correct input gives the same WGSL. `npm run build:lax` writes this build as `dst/glerse-wgsl.lax.min.js`, available as `glerse/wgsl/lax`. It is 29.7 / 13.0 KB.

## What is already done for a backend

- The preprocessor has run: macros, `#if` and `defined` are gone.
- Every expression has a `type`. Overloads and `T[]` sizes are resolved.
- Names are object references (`ref.ref`, `call.fn`), so shadowing needs no scope tracking.
- Members of unnamed uniform blocks become `field` accesses on the block variable.
- `++`, `--`, `=` and `+=` are all `assign`; `while` is `for`; `a, b` declarations are split; parentheses are gone.
- Constant expressions are evaluated: array sizes, case labels and layout values are numbers, and constant variables have a `value`.
- Every expression of a number type whose operands are constants is replaced by a `const` node with its value, also for vectors and matrices, and also if it is infinite or NaN, as for `1. / 0.`. So a backend only meets constants as operands. Expressions whose operands do not fit, such as `vec3(1, 2)` or `1 + 1.`, are left as they are for the backend to report, and so is `true ? x : 1.` if `x` is not constant.
- `while (bool b = f()) {...}` has no condition. Its body starts with `bool b = f(); if (!b) break;`. The same goes for `for`.

## IR

All nodes and types are discriminated by `kind`.

**Types** (compare by `name`)

| kind | fields |
|---|---|
| `num` | `name`, `base` (`float` `int` `uint` `bool`), `cols`, `rows`. Scalar 1x1, `vec3` 1x3, `mat2x3` 2x3 |
| `array` | `name`, `of`, `size` |
| `struct` | `name`, `fields: [{ name, type, quals }]`, `block` (a uniform block rather than a struct type), `builtin` |
| `sampler` | `name`, `base`, `dim` (`2D` `3D` `Cube` `2DArray`), `shadow` |
| `void` | `name` |

**Module**: `structs` (uniform blocks included), `globals` (`var`s), `functions` (those with a body, in source order). The `unused` optimization removes some of them.

- `var`: `name`, `type`, `quals`, `init`, `value`, `builtin`. `quals` holds qualifiers and layout together: `{ in: true, highp: true, location: 0 }`. An unnamed block's variable has the name `''`.
  - `value` is the evaluated `init` of `const` variables and globals, otherwise null. It is a flat array of numbers: matrices by column, arrays and structs concatenated, bools as 0 or 1. Floats are rounded to 32 bits.
  - `value` is also null if `init` uses a function or constant from `define` whose value is unknown to the parser, or has operands that do not fit.
- `function`: `name`, `type` (return type), `params` (`var`s), `body` (null if only declared), `builtin`

**Expressions** (all have `type`)

| kind | fields |
|---|---|
| `const` | `value`: a number, or a bool for `bool`. For vectors and matrices a flat array, as for `value` of a `var`. May be infinite or NaN |
| `ref` | `ref` (a `var`) |
| `unary` | `op` (`+` `-` `!` `~`), `arg` |
| `binary` | `op` (including `,`), `left`, `right` |
| `assign` | `target`, `op` (`''` for plain `=`), `value`, `post` (true: the result is the old value, as in `i++`) |
| `cond` | `test`, `then`, `else` |
| `swizzle` | `object`, `indices` (0 to 3) |
| `field` | `object`, `name`, `index` |
| `index` | `object`, `index` |
| `construct` | `args` |
| `call` | `fn` (a `function`), `args` |

**Statements**: any expression, `var`, or one of these. Every body is an array.

| kind | fields |
|---|---|
| `block` | `body` |
| `if` | `test`, `then`, `else` |
| `for` | `init` (array), `test`, `update` (either may be null), `body` |
| `do` | `body`, `test` |
| `switch` | `value`, `cases: [{ test, body }]`. `test` is null for `default`; cases fall through unless they `break` |
| `return` | `value` (may be null) |
| `break` `continue` `discard` | |

## Limits

- With `STRICT`, syntax, names and call signatures are checked, as are swizzles and constructors without arguments. Other type rules are not: `float x = true;` parses. Constant expressions that break them are not evaluated, so `const vec3 v = vec3(1, 2);` parses with an unknown `value`. The WASM backend checks more of them.
- Only GLSL ES 3.00 is accepted. `#version` may be omitted, but any version other than `300 es` throws.
- Where GLSL requires a constant expression (array sizes, case labels, `const` and global initializers), the strict build rejects anything else, and constant indices that are out of range.
- Built-ins from `define` cannot be used in array sizes or case labels unless they are constants with an initializer.
- As the specification requires, `dFdx`, `dFdy` and `fwidth` are 0 in constant expressions. Chrome rejects them there.
- `__LINE__` and `__FILE__` are not defined. Default `precision` statements are dropped.
- Nodes carry no source positions.
