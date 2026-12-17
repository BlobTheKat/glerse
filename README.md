# glerse

A tiny GLSL ES 3.00 parser. It produces a typed IR with names already resolved, meant as the input to a WGSL or WASM backend. A [WASM backend](#wasm-backend), a [tileshader backend](#tileshader-backend) that runs four invocations at once with SIMD WASM and a [WGSL backend](#wgsl-backend) are included, as well as a [direct build](#direct-build) that compiles GLSL to WASM without the IR. Built-ins are supplied by the caller, so you can define your own kinds of shader.

```js
import { parse, builtins } from 'glerse'
const { structs, globals, functions } = parse(source, builtins.es300Fragment)  // throws SyntaxError with line:column
```

## Files

- `src/`: the sources. `glerse.js` is the parser, `glerse-wasm.js`, `glerse-tileshader.js` and `glerse-wgsl.js` are the backends. `glerse-direct.js` and `glerse-direct-wasm.js` are the direct build's parser and code generator.
- `dst/`: the minified files that the package exports. `npm run build` writes `glerse.min.js`, `glerse-wasm.min.js`, `glerse-tileshader.min.js`, `glerse-wgsl.min.js` and `glerse-direct.min.js`, and `npm run build:lax` writes [`glerse.lax.min.js`](#lax-build), [`glerse-wasm.lax.min.js`](#wasm-backend), [`glerse-tileshader.lax.min.js`](#tileshader-backend), [`glerse-wgsl.lax.min.js`](#wgsl-backend) and [`glerse-direct.lax.min.js`](#direct-build). Run them after changing `src/`.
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

## Tileshader backend

`glerse/tileshader` compiles the IR to a WebAssembly module that uses simd128 to run four invocations at once, one in each 32-bit lane. It has the same `compile` and `env` as the [WASM backend](#wasm-backend), builds in the derivatives and [texture sampling](#textures), and can also compile a shader into a [pipeline](#pipelines) for the software rasteriser of [Gamma](https://github.com/project-locus/gamma). It is a separate file without dependencies, 45.9 / 19.6 KB minified / gzipped.

```js
import { parse, builtins } from 'glerse'
import { compile, instantiate } from 'glerse/tileshader'

const shader = await instantiate(compile(parse(source, builtins.es300Fragment), { textures: { uImage: 'rgba8unorm' } }))
shader.set('uImage', address)    // of a gm_texture in shader.memory
shader.set('uSize', [640, 480])  // uniforms are shared by all lanes
shader.set('gl_FragCoord', [[0.5, 0.5, 0, 1], [0.5, 1.5, 0, 1], [1.5, 0.5, 0, 1], [1.5, 1.5, 0, 1]])
shader.exports.main()  // four invocations, here a 2x2 quad of pixels
shader.get('color')    // [[r, g, b, a], [r, g, b, a], [r, g, b, a], [r, g, b, a]]
shader.get('color', 2) // [r, g, b, a] of lane 2
```

**Lanes** are a 2x2 quad, down first, then right: lane 2 * dx + dy. `dFdy` is lane 1 - lane 0 for lanes 0 and 1, and lane 3 - lane 2 for lanes 2 and 3. `dFdx` is lane 2 - lane 0 for lanes 0 and 2, and lane 3 - lane 1 for lanes 1 and 3. `fwidth` is `abs(dFdx) + abs(dFdy)`. These are fine derivatives, computed in all lanes even where some do not run, as GLSL leaves derivatives in divergent control flow undefined. Whether lane 1 is one pixel up or down on screen is the host's choice, through the `gl_FragCoord` it sets: lane 1 should have the larger `y` for `dFdy` to have the usual sign.

**Memory**: each entry of `globals` also has `lanes`. With 1, the global is a uniform or a built-in constant without a value: its scalars take 4 bytes, shared by all lanes, as in the WASM backend. With 4, each scalar takes 16 bytes, one for each lane: scalar `i` of lane `k` is at `offset + 16 * i + 4 * k`. Bools are 0 or 1 in memory, as for the host.

**Host API**: `get(name, lane)` returns the scalars of one lane, or for globals with 4 `lanes` and no `lane` given, four arrays. `set(name, values, lane)` takes a number or a flat array, which goes to all lanes or to `lane`, or four arrays, one per lane. For a scalar, four numbers are one per lane too. Uniforms ignore `lane`.

**Calls**: exports take nothing and return nothing, as WebAssembly cannot pass `v128` to JS. Each entry of `exports` has the byte offsets `paramsAt` and `resultsAt` of the scalars of the parameters and results, 16 bytes each, as above. `call(name, ...args)` writes them, runs the export and returns the results as four flat arrays, one per lane: each argument is a number for all lanes, or an array of four numbers, one per lane.

```js
const shader = await instantiate(compile(parse('int f(int n) { int s = 0; for (int i = 0; i < n; i++) s += i; return s; }')))
shader.call('f', [0, 1, 4, 10])  // [[0], [0], [6], [45]]
```

**Invocations**: each call of an export runs all four lanes. Lanes that take different paths through `if`, `?:`, `&&`, `||`, loops and `switch` run under a mask: each path runs if any lane takes it, and lanes outside it keep their values. `break`, `continue`, `return` and `discard` take lanes out of the mask until the end of the loop, iteration, function or invocation. After a `discard`, bit `k` of `shader.exports.discarded.value` is 1 if lane `k` discarded.

**Imports** have the same signatures and calling convention as in the WASM backend, and are called once for each lane that runs the call, in lane order, with the scalars of that lane. The module `math` is not imported.

**Math**: trigonometry, exponentials and the like are computed with simd128 in `f32`, as exact as GLSL ES 3.00 asks for (4.5.1): `exp(x)` and `exp2(x)` within 3 + 2 * |x| ULP, `log` and `log2` within 3 ULP, or 2^-21 from 0.5 to 2, and `pow(x, y)` as `exp2(y * log2(x))`. Trigonometry has no limits in GLSL. Here, the error of `sin` and `cos` is about 1e-7 up to a few thousand and 1e-6 at 1e5. It grows quickly above 1e6, where results soon are meaningless, though always from -1 to 1. The last bits differ from the WASM backend, which uses the JS `Math` functions, so noise such as `fract(sin(x) * 43758.5453)` has another pattern. Denormal numbers count as 0. `pow(x, y)` is undefined in GLSL if `x` is negative. Here it is multiplied out if `y` is a constant integer from 1 to 8, and NaN otherwise.

**Differences** from the WASM backend:

- `dFdx`, `dFdy` and `fwidth` are built in, not imported. So are the functions for 2D textures, and samplers are addresses.
- Nothing traps. Integer division is done in `f64`, which is exact. Indices into arrays in memory are always clamped, also with `SAFE = false`, as lanes that do not run may hold any index. `x / 0` is `x` and `x % 0` is 0 in both builds, and the smallest int / -1 is itself, as in the WASM backend.
- Variable shifts and integer division go through small helper functions, as simd128 has no instructions for them.
- Arrays with more than 8 scalars that are indexed by a non-constant are kept in memory, rather than 4.

On a raymarcher, it renders about 1.8 times as fast as the WASM backend in Node. The gain depends on how often the lanes of a quad take different paths, and is larger if the shader uses functions such as `sin` or `pow`.

### Textures

There are no texture units. The value of a sampler is the address of a `gm_texture` (see [pipelines](#pipelines)) in the memory of the module: the options, the size, the number of layers and levels, the range of levels, and the address of each level. All of it is read at run time. Only the pixel format of each sampler is compiled in, from `textures`, an option of `compile` and of [`link`](#pipelines):

```js
textures: { uImage: 'rgba8unorm', uList: ['r8unorm', 'rgba16float'], uNone: null }
```

- The keys are the names of uniforms. One with several samplers, i.e. an array or struct, takes one format for all or an array with one for each, in order. Samplers that the shader does not use need none.
- `null` is for a sampler without a texture, which must be given explicitly. It reads as (0, 0, 0, 1) without using the address. Any other sampler that is read must have the address of a valid descriptor.
- Functions with sampler parameters work for samplers of different formats, which then costs a few comparisons of addresses per call. Calls that name the uniform directly have no such cost. Samplers in arrays need a constant index.

**Functions**: all of GLSL ES 3.00 for `sampler2D` and `sampler2DArray`, also with `i` and `u`: `texture`, `textureProj`, `textureLod`, `textureGrad` and their combinations, also with `Offset` and bias, `texelFetch`, `texelFetchOffset` and `textureSize`. A `sampler2D` reads layer 0. Those for 3D, cube and shadow samplers are still imports from `env`, as a `gm_texture` cannot describe them.

**Filters** are those that Gamma sets up in WebGL for the options. Integer and depth formats always use the nearest texel of level 0. For others, `UPSCALE_SMOOTH`, `DOWNSCALE_SMOOTH` and `MIPMAP_SMOOTH` choose the filter, and `ANISOTROPY` takes up to 16 samples. The implicit level is computed once for each quad, from lanes 0, 1 and 2. `texelFetch` clamps coordinates out of range, so nothing outside of a valid texture is read.

**Formats** are those of [targets](#pipelines) except `stencil8`, plus `rgb9e5ufloat`. Float samplers read unorm, snorm, float and depth formats, with the depth in `r`. `usampler` reads uint and `isampler` sint formats.

### Pipelines

The `gm_*` structs are those of [`src/gm_raster.h`](src/gm_raster.h). The rasteriser that implements the rest of that header is not part of glerse, but of [Gamma](https://github.com/project-locus/gamma).

`pipeline(ir)` compiles a fragment shader into a `gm_pipeline`: `void (const gm_tile *, const gm_mask *, const gm_frag *)`, called from the C rasteriser for each primitive in a tile. It compiles everything that depends only on the shader, and returns `link(config)`. That compiles the rest from the state of a draw (formats of targets and textures, blending, depth and stencil, how inputs and uniforms are fed), then assembles and instantiates the module.

```js
import { parse, builtins } from 'glerse'
import { pipeline } from 'glerse/tileshader'

const link = pipeline(parse(source, builtins.es300Fragment))
const scratch = malloc(link.scratchSize)  // per worker, aligned to 16
const { pipeline: fn, module } = await link({
  memory, scratch,                        // the rasteriser's memory, shared or not
  perspective: true,
  inputs: { uv: 2, tint: { plane: 4, flat: true } },
  uniforms: { uColor: { bindings: 0 }, uTex: { bindings: 16 }, uOffset: { sprite: 48 } },
  targets: [
    { format: 'rgba8unorm', blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one' } } },
    { format: 'depth32float', depthCompare: 'greater', depthWriteEnabled: true }
  ],
  textures: { uTex: 'rgba8unorm' }        // uTex is the address of a gm_texture, here at byte 16 of the bindings
})
table.set(index, fn)  // the gm_pipeline of a gm_draw is this index in the rasteriser's table
```

Once per call, the pipeline copies the uniforms and sets the flat inputs (those declared `flat`, and those without floats). It then computes every expression of the shader that has no effects and reads only these and constants, and keeps the results, which the shader then reads instead of computing them for each quad. They are computed even if the shader would not reach them, which is safe as nothing traps. `link.invariants` is how many such expressions there are.

The entry and the reset of globals are compiled into the pipeline itself, not called. Globals that no other function uses live in locals of the pipeline rather than in the static memory: inputs that `inputs` lists, `gl_FragCoord`, `gl_FrontFacing`, `gl_PointCoord`, outputs and the shader's own globals. So `link.globals` gives the offsets that the host can use for uniforms and for inputs that are not listed, but the pipeline may not read or write the static memory of others.

Then, for each quad of the tile that the mask covers, the pipeline:

1. Sets the inputs from the planes of the `gm_frag`, and `gl_FragCoord` from the tile and `inv_w`.
2. Tests depth and stencil, if the shader does not write `gl_FragDepth`. A quad with no lane left to write skips the shader. Lanes that fail a test still run it when the shader can discard and the stencil state writes, as they write the stencil unless they discard.
3. Runs the shader on all four lanes, so that derivatives also hold for lanes outside the mask.
4. Tests depth and stencil if the shader wrote `gl_FragDepth`, then writes depth for the lanes that passed both tests, and the stencil for all lanes that are covered and did not discard.
5. Blends and writes each colour target, for the lanes that passed the tests.

**config**:

- `memory`: the `WebAssembly.Memory` of the rasteriser. `scratch`: the address of `link.scratchSize` bytes for the static memory of this instance: globals, large arrays, spilled parameters and constant tables. Each worker that shares the memory needs its own.
- `env`: the imports of the shader, if it has any, as for `instantiate`. They are called once per lane.
- `textures`: the format of each sampler, see [Textures](#textures). Link again for textures with other formats. Other properties of a texture need no new pipeline.
- `perspective`: `gm_frag.perspective`, compiled in. Interpolated inputs are then divided by `inv_w`.
- `inputs`: `{ name: plane }` or `{ name: { plane, flat } }`. Scalar `i` of the input comes from `planes[plane + i]`. Ints, `flat` inputs and those with `flat: true` take the raw 32 bits of `v`, once per call. Inputs that are not listed keep what is in the static memory.
- `uniforms`: `{ name: { sprite: offset } }` or `{ name: { bindings: offset } }`. Before the quads, each is copied from that byte offset of `gm_frag.sprite` or `gm_frag.bindings` to the static memory, with 4 bytes per scalar as in `link.globals`. Others keep what the host writes at `scratch + offset`. Names that the shader does not use are ignored.
- `targets`: one per slot of `gm_target`, in order. Each has a `format`, by its WebGPU name. A colour target writes the output with `layout(location = output)`, or the output named `output`. By default, `output` is the number of colour targets before it. Colour targets may have a `blend`, a `GPUBlendState`, and a `writeMask`, a `GPUColorWrite` (15 by default). The depth/stencil target may have `depthCompare` and `depthWriteEnabled`. The stencil is not part of the config: each call reads the one-bit state of `gm_frag.stencil` (bits 0-3 `IF_SET`, `IF_UNSET`, `UNSET`, `SET`, and bits 4-6 the stencil bit they apply to, as in `gm_stencil_test` and `gm_stencil_write`), and 0 tests and writes nothing. Slots whose `base` is `NULL` are skipped, and an absent depth/stencil buffer passes its tests.
- `blendConstant` (`[0, 0, 0, 0]`).
- `depthScale` (`1e-19`): the fragment depth, also `gl_FragCoord.z`, is `depthScale * inv_w`. `gl_FragCoord.w` is `inv_w`.
- `frontFacing` (`true`): `gl_FrontFacing`, or `'frag'` to read it from `gm_frag.front`.

**Formats**: `r`, `rg`, `rgb`, `rgba` with `8unorm`, `8snorm`, `8uint`, `8sint`, `16unorm`, `16snorm`, `16uint`, `16sint`, `16float`, `32uint`, `32sint`, `32float`, plus `bgra8unorm`, `rgb565unorm`, `rgba4unorm`, `rgb5a1unorm`, `rgb10a2unorm`, `rg11b10ufloat`, `depth16unorm`, `depth24plus` (24-bit depth in the high 3 bytes), `depth24plus-stencil8` (the same, with the stencil in the low byte), `depth32float`, `depth32float-stencil8` (8 bytes: depth, stencil, 3 bytes of padding) and `stencil8`. `rgb` formats have a fourth, unused channel, so `rgb8unorm` takes 4 bytes. Packed formats are laid out as the packed types of WebGL: `UNSIGNED_SHORT_5_6_5`, `_4_4_4_4` and `_5_5_5_1`, `UNSIGNED_INT_2_10_10_10_REV`, `_10F_11F_11F_REV` and, for textures only, `_5_9_9_9_REV`. Unorm and snorm values are rounded to nearest, with halves to even. Blending applies to float, unorm and snorm targets. Integer outputs are truncated to their bytes.

`link` resolves to `{ bytes, module, instance, pipeline }`. To share the compiled code between workers, post `module` to them and instantiate it with `{ env: { ...env, memory, scratch: new WebAssembly.Global({ value: 'i32' }, address) } }`. `link.compile(config)` returns only the `bytes`, without waiting. It takes `shared: true` for a shared memory instead of `memory` and `scratch`. `link.globals` lists the shader's globals as `compile` does, with offsets from `scratch`.

**Build switches** at the top of `src/glerse-tileshader.js`, both `true` by default:

- `STRICT`: as in the WASM backend. When `false`, the size is 43.9 / 18.8 KB. `npm run build:lax` writes this build as `dst/glerse-tileshader.lax.min.js`, available as `glerse/tileshader/lax`.
- `SAFE`: when `true`, variables without an initializer are 0. When `false`, they start with leftover values, also from earlier invocations. Shaders only get much faster if they have large arrays without an initializer.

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
