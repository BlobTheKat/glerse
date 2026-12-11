// node build.js        dst/glerse.min.js, dst/glerse-wasm.min.js and dst/glerse-wgsl.min.js, with the switches as they are in src/
// node build.js lax    dst/glerse.lax.min.js, with the switches in LAX, and dst/glerse-wasm.lax.min.js and dst/glerse-wgsl.lax.min.js,
//                      without checks
import { readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { minify } from 'terser'

const read = name => readFileSync(new URL(name, import.meta.url), 'utf8')

export const LAX = {
  STRICT: false,
  BUILTINS: {},
  OPTIMIZATIONS: { unused: true, math: true, branches: true }
}

// Returns a source, the parser by default, with some of its switches replaced. Anything not listed in an object is turned off.
export const configure = (switches, file = 'src/glerse.js') => {
  let code = read(file)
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
      'glerse-wgsl.lax.min.js': await build({ STRICT: false }, 'src/glerse-wgsl.js')
    }
    : { 'glerse.min.js': await build(), 'glerse-wasm.min.js': await minified(read('src/glerse-wasm.js')),
      'glerse-wgsl.min.js': await minified(read('src/glerse-wgsl.js')) }
  for (const file in files) {
    writeFileSync(new URL('dst/' + file, import.meta.url), files[file])
    console.log(`dst/${file}: ${files[file].length} bytes`)
  }
}
