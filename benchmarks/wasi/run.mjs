import { readFile } from 'node:fs/promises'
import { WASI } from 'node:wasi'

const wasm = process.argv[2]
const wasi = new WASI({ version: 'preview1', args: [wasm], returnOnExit: true })
const module = await WebAssembly.compile(await readFile(wasm))
const imports = wasi.getImportObject()
// The compiler emits the wasi-libc name, with the preview1 ABI.
imports.env = { __wasi_clock_time_get: imports.wasi_snapshot_preview1.clock_time_get }
const instance = await WebAssembly.instantiate(module, imports)
process.exitCode = wasi.start(instance)
