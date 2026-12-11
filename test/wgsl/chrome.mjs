// Runs page.js in headless Chrome with WebGPU, and returns functions to call it.
import { spawn } from 'child_process'; import fs from 'fs'; import http from 'http'; import os from 'os'; import path from 'path'
export const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
export const launch = async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'glerse-chrome-'))
  const server = http.createServer((q, r) => { r.setHeader('content-type', 'text/html'); r.end('<!doctype html><script>' + fs.readFileSync(new URL('page.js', import.meta.url), 'utf8') + '</script>') }).listen(0, '127.0.0.1')
  await new Promise(r => server.once('listening', r))
  const p = spawn(CHROME, ['--headless=new', `--user-data-dir=${dir}`, '--remote-debugging-port=0', '--no-first-run', '--enable-unsafe-webgpu', '--disable-background-networking', `http://127.0.0.1:${server.address().port}/`], { stdio: ['ignore', 'ignore', 'pipe'] })
  const ws = await new Promise(r => { let s = ''; p.stderr.on('data', d => { s += d; const m = /ws:\/\/\S+/.exec(s); if (m) r(m[0]) }) })
  const port = new URL(ws).port; let t
  while (!(t = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type == 'page' && t.url.startsWith('http://127')))) await new Promise(r => setTimeout(r, 100))
  const s = new WebSocket(t.webSocketDebuggerUrl); await new Promise(r => s.onopen = r)
  let id = 0; const wait = new Map; s.onmessage = m => { const d = JSON.parse(m.data); wait.get(d.id)?.(d) }
  const evaluate = async e => { const d = await new Promise(r => { wait.set(++id, r); s.send(JSON.stringify({ id, method: 'Runtime.evaluate', params: { expression: e, awaitPromise: true, returnByValue: true } })) })
    if (d.result?.exceptionDetails) throw Error(d.result.exceptionDetails.exception?.description || JSON.stringify(d.result.exceptionDetails)); return d.result.result.value }
  while (!(await evaluate('document.readyState == "complete" && typeof init == "function"'))) await new Promise(r => setTimeout(r, 100))
  const version = await evaluate('init()')
  return { version, both: c => evaluate(`runBoth(${JSON.stringify(c)})`), evaluate, close: async () => { p.kill('SIGKILL'); server.close(); server.closeAllConnections(); await new Promise(r => p.once('exit', r)); await new Promise(r => setTimeout(r, 500)); try { fs.rmSync(dir, { recursive: true, force: true }) } catch {} } }
}
