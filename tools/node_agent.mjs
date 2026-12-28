#!/usr/bin/env node
// Un episodio completo dirigido por el adaptador, con core.js en Node en lugar
// del navegador (es el "navegador" de los tests de punta a punta).
//
//   node tools/node_agent.mjs ws://127.0.0.1:8765 [nivel] [semilla]
//
// Escribe en pantalla {"actions": [...], "max_row", "reason", "steps"}, para
// compararlo con la misma partida jugada en Python.

import { connectAgent } from "../environment_JS/agent-client.js";
import { createGame, DEFAULT_CONFIG } from "../environment_JS/core.js";

const [url, level = null, seedArg = null] = process.argv.slice(2);
if (!url) {
  console.error("uso: node tools/node_agent.mjs ws://host:puerto [nivel] [semilla]");
  process.exit(2);
}
const seed = seedArg === null ? null : Number(seedArg);

try {
  const agent = await connectAgent({ url, level, seed });
  const game = createGame({ ...DEFAULT_CONFIG, ...agent.ready.cfg }, seed);
  const actions = [];

  const result = await new Promise((resolve) => {
    agent.play(
      game,
      (action) => {
        actions.push(action);
        game.step(action);
      },
      { onEpisodeEnd: resolve }
    );
  });

  console.log(
    JSON.stringify({ actions, max_row: result.maxRow, reason: result.reason, steps: game.world.steps })
  );
  agent.close();
} catch (error) {
  console.error(error.message);
  process.exit(1);
}
