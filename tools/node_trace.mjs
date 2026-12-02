#!/usr/bin/env node
// Arnés de Node (subtarea F0.3): ejecuta el juego JS (core.js) sin navegador
// y escribe las trazas de referencia (contrato C6) para los tests de paridad.
//
//   node tools/node_trace.mjs trabajo.json [salida.jsonl[.gz]]
//
// trabajo.json es {"cases": [...]} y cada caso es de uno de estos tipos:
//   {"kind": "rng", "seed": 7, "n": 1000}
//       los primeros n números aleatorios de esa semilla
//   {"kind": "map", "cfg": {...}, "seed": 7, "n_rows": 200}
//       las primeras n_rows filas del mapa
//   {"kind": "trajectory", "name": "...", "level": "v1", "cfg": {...},
//    "seed": 7, "actions": [1, 0, 3, ...], "state_every": 25}
//       una partida: una línea por paso
//
// La salida es un objeto JSON por línea (JSONL); si el nombre acaba en .gz,
// se comprime. Sin nombre de salida, se escribe en pantalla. El mismo
// trabajo da siempre exactamente la misma salida: eso es lo que comprueba el
// test de determinismo del JS.
//
// No hace falta ejecutarlo a mano: lo llama tools/gen_parity.py (make traces).

import { readFileSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import {
  createGame,
  generateMap,
  mulberry32,
  runtimeSeed,
  TILE_SIZE,
} from "../environment_JS/core.js";

// Números aleatorios de los dos generadores (el del mapa y el de los trenes)
function rngCase({ seed, n }) {
  const rand = mulberry32(seed);
  const runtime = mulberry32(runtimeSeed(seed));
  return [{
    kind: "rng",
    seed,
    runtime_seed: runtimeSeed(seed),
    values: Array.from({ length: n }, () => rand()),
    runtime_values: Array.from({ length: Math.min(n, 100) }, () => runtime()),
  }];
}

// Las primeras filas del mapa de una semilla
function mapCase({ cfg, seed, n_rows }) {
  return [{ kind: "map", seed, rows: generateMap(cfg, seed, n_rows) }];
}

// Vehículos de las filas cercanas al jugador: [[fila, x], ...].
// Misma selección que CrossingSim.trace_vehicles() en Python.
function traceVehicles(world, behind = 2, ahead = 7) {
  const out = [];
  const p = world.player;
  for (let r = p.row - behind; r <= p.row + ahead; r++) {
    if (r < 1 || r > world.rows.length) continue;
    const row = world.rows[r - 1];
    if (row.removed) continue;
    if (row.type !== "car" && row.type !== "truck") continue;
    for (const v of row.vehicles) out.push([r, v.x]);
  }
  return out;
}

// "Foto" de un paso. Mismas claves que snapshot() en sim/trace.py.
function snapshot(game, head) {
  const w = game.world;
  const p = w.player;
  return {
    ...head,
    t: w.steps,
    row: p.row,
    tile: p.tile,
    x: p.x,
    y: p.y,
    max_row: p.maxRow,
    dead: w.gameOver,
    reason: w.deathReason,
    cam_y: w.camera.y / TILE_SIZE,
    mult: game.speedMultiplier(),
    valid: game.validActions(),
    vehicles: traceVehicles(w),
  };
}

// Una partida completa: una línea inicial (t=0) y una por acción.
// Se para al morir. Mismo formato que replay() en sim/trace.py.
function trajectoryCase({ name, level, cfg, seed, actions, state_every = 25 }) {
  const game = createGame(cfg, seed);
  const head = { kind: "trajectory", case: name, level, seed };

  // La primera línea guarda también la configuración, para que el test
  // pueda repetir la partida en Python sin buscarla en otro sitio
  const first = snapshot(game, head);
  Object.assign(first, { action: null, moved: false, cfg, state: game.state() });
  const lines = [first];

  for (const action of actions) {
    const events = game.step(action);
    const line = snapshot(game, head);
    Object.assign(line, { action, moved: events.moved, new_rows: events.new_rows });
    // De vez en cuando, y al morir, también el estado crudo completo (C2)
    if (line.t % state_every === 0 || events.dead) line.state = game.state();
    lines.push(line);
    if (events.dead) break;
  }
  return lines;
}

const RUNNERS = { rng: rngCase, map: mapCase, trajectory: trajectoryCase };

function main() {
  const [jobPath, outPath] = process.argv.slice(2);
  if (!jobPath) {
    console.error("uso: node tools/node_trace.mjs trabajo.json [salida.jsonl[.gz]]");
    process.exit(2);
  }

  const job = JSON.parse(readFileSync(jobPath, "utf8"));
  const lines = [];
  for (const c of job.cases) {
    const run = RUNNERS[c.kind];
    if (!run) throw new Error(`Tipo de caso desconocido: ${c.kind}`);
    for (const line of run(c)) lines.push(JSON.stringify(line));
  }
  const text = lines.join("\n") + "\n";

  if (!outPath) process.stdout.write(text);
  else if (outPath.endsWith(".gz")) writeFileSync(outPath, gzipSync(text, { level: 9 }));
  else writeFileSync(outPath, text);
}

main();
