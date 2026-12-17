// node build.js        dst/glerse.min.js, dst/glerse-wasm.min.js, dst/glerse-tileshader.min.js, dst/glerse-wgsl.min.js and
//                      dst/glerse-direct.min.js, with the switches as they are in src/
// node build.js lax    dst/glerse.lax.min.js, with the switches in LAX, dst/glerse-wasm.lax.min.js, dst/glerse-tileshader.lax.min.js and
//                      dst/glerse-wgsl.lax.min.js, without checks, and dst/glerse-direct.lax.min.js, with the switches in DIRECT_LAX
import { readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { minify } from 'terser'

const read = name => readFileSync(new URL(name, import.meta.url), 'utf8')

export const LAX = {
  STRICT: false,
  BUILTINS: {},
  OPTIMIZATIONS: { unused: true, math: true, branches: true }
}

// The same for the direct build, which has no checks to turn off and always leaves out what main() does not use.
export const DIRECT_LAX = {
  BUILTINS: {},
  OPTIMIZATIONS: { math: true, branches: true }
}

// The direct build is two modules, which become one: the backend, then the parser. Only what the parser exports stays
// exported, with instantiate().
export const DIRECT = 'src/glerse-direct.js'
const joined = () => read('src/glerse-direct-wasm.js').replace(/^export (const|let) (?!instantiate)/gm, '$1 ')
  + read(DIRECT).replace(/^import \{[^}]*\} from '\.\/glerse-direct-wasm\.js'\n/m, '').replace(/^export \{ instantiate \}.*\n/m, '')

// Returns a source, the parser by default, with some of its switches replaced. Anything not listed in an object is turned off.
export const configure = (switches, file = 'src/glerse.js') => {
  let code = file == DIRECT ? joined() : read(file)
  for (const name in switches) {
    const value = switches[name]
    let found = false
    code = code.replace(new RegExp(`^const ${name} = (.*)$`, 'm'), (_, current) => {
      found = true
      const keys = [...current.matchAll(/(\w+):/g)].map(m => m[1])
      for (const key in Object(value)) if (!keys.includes(key)) throw Error(`Unknown switch ${name}.${key}`)
      return `const ${name} = ${keys.length ? `{ ${keys.map(k => `${k}: ${!!value[k]}`).join(', ')} }` : value}`
    })
    if (!found) throw Error(`Unknown switch ${name}`)
  }
  return code
}

const minified = async code => (await minify(code, JSON.parse(read('terser.json')))).code
export const build = (switches = {}, file) => minified(configure(switches, file))

if (process.argv[1] == fileURLToPath(import.meta.url)) {
  const files = process.argv[2] == 'lax' ? {
      'glerse.lax.min.js': await build(LAX), 'glerse-wasm.lax.min.js': await build({ STRICT: false }, 'src/glerse-wasm.js'),
      'glerse-tileshader.lax.min.js': await build({ STRICT: false }, 'src/glerse-tileshader.js'),
      'glerse-wgsl.lax.min.js': await build({ STRICT: false }, 'src/glerse-wgsl.js'),
      'glerse-direct.lax.min.js': await build(DIRECT_LAX, DIRECT)
    }
    : { 'glerse.min.js': await build(), 'glerse-wasm.min.js': await minified(read('src/glerse-wasm.js')),
      'glerse-tileshader.min.js': await minified(read('src/glerse-tileshader.js')),
      'glerse-wgsl.min.js': await minified(read('src/glerse-wgsl.js')), 'glerse-direct.min.js': await build({}, DIRECT) }
  for (const file in files) {
    writeFileSync(new URL('dst/' + file, import.meta.url), files[file])
    console.log(`dst/${file}: ${files[file].length} bytes`)
  }
}
