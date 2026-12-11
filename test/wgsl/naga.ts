// deno run -A --unstable-webgpu naga.ts modules.json: validates [[name, code]] with naga, the WGSL compiler of Deno and Firefox.
const d = await (await navigator.gpu.requestAdapter()).requestDevice(); let ok = 0, bad = 0
for (const [n, code] of JSON.parse(await Deno.readTextFile(Deno.args[0]))) { d.pushErrorScope('validation'); d.createShaderModule({ code }); const e = await d.popErrorScope(); if (e) { if (bad++ < 15) console.log('NAGA', n, e.message.slice(0, 700)) } else ok++ }
console.log('naga', { ok, bad })
