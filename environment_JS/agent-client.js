// agent-client.js — deja que un modelo de Python juegue el juego del navegador.
//
// Uso (lo hace render.js cuando la URL lleva ?agent=ws://127.0.0.1:8765):
//
//   const agent = await connectAgent({ url, level, seed });  // saluda al servidor
//   const game = createGame({ ...DEFAULT_CONFIG, ...agent.ready.cfg }, seed);
//   agent.play(game, execute);   // empieza la partida
//
// execute(action) lo pone quien llama: tiene que avanzar el juego un paso y
// devolver una promesa que se resuelva al terminarlo. En el navegador son los
// 12 ticks a ritmo real; en tools/node_agent.mjs es game.step(action).
// Tras reiniciar el juego (Retry), llamar a agent.newEpisode().
//
// Lo mismo sirve para cualquier modelo (PPO, MaskablePPO, DQN): el servidor decide.
// Mensajes: adapter/protocol.py. WebSocket es el del navegador o el de Node >= 22.

export const PROTOCOL = 1;
export const REPLY_TIMEOUT_MS = 2000; // si Python tarda más, se avisa en pantalla

export function connectAgent({ url, level = null, seed = null, WebSocketImpl = globalThis.WebSocket }) {
  const ws = new WebSocketImpl(url);
  const send = (message) => ws.send(JSON.stringify(message));
  let onMessage = null; // quién atiende los mensajes una vez empezada la partida

  // Primera fase: saludo. La promesa se resuelve cuando Python responde "ready".
  return new Promise((resolve, reject) => {
    // Al abrirse la conexión, el primer mensaje siempre es "hello"
    ws.onopen = () => send({ type: "hello", protocol: PROTOCOL, seed, ...(level && { level }) });

    ws.onerror = () => reject(new Error(`no se pudo conectar con el agente en ${url}`));
    ws.onclose = () => reject(new Error("el agente cerró la conexión"));

    ws.onmessage = (event) => {
      const message = JSON.parse(event.data);
      if (message.type === "error") return reject(new Error(`agente: ${message.msg}`));
      if (message.type !== "ready") return;

      // Saludo hecho: a partir de ahora los mensajes los atiende la partida
      ws.onmessage = (e) => onMessage?.(JSON.parse(e.data));
      ws.onclose = null;
      resolve(makeAgent(message));
    };
  });

  // Segunda fase: la partida, ya con las reglas de Python (`ready`) en la mano.
  function makeAgent(ready) {
    const limits = ready.episode; // { target_row, max_steps }
    let episode = -1; // número de episodio; sube con cada newEpisode()
    let timer = null; // aviso de "esperando al agente"
    let game = null;
    let execute = null;
    let callbacks = null;

    // ¿Terminó el episodio? Devuelve el motivo, o null si sigue
    function endReason() {
      const w = game.world;
      if (w.gameOver) return w.deathReason; // murió: "car", "truck", "camera"
      if (w.player.maxRow >= limits.target_row) return "target"; // llegó a la meta
      if (w.steps >= limits.max_steps) return "max_steps"; // se acabó el tiempo
      return null;
    }

    // Le manda a Python el estado actual y espera su acción
    function sendState() {
      send({
        type: "state",
        episode,
        step: game.world.steps, // para saber a qué estado responde cada acción
        state: game.state(), // el estado completo del juego
        valid: game.validActions(), // la máscara: qué acciones tienen efecto ahora
      });
      timer = setTimeout(() => callbacks.onStatus("esperando al agente"), REPLY_TIMEOUT_MS);
    }

    // Llega un mensaje de Python durante la partida
    async function handle(message) {
      if (message.type === "error") return callbacks.onStatus(`error: ${message.msg}`);
      if (message.type !== "action") return;

      clearTimeout(timer);
      callbacks.onStatus("jugando");

      // Una acción que no corresponde al estado actual (llegó tarde) se ignora
      if (message.episode !== episode || message.step !== game.world.steps) {
        console.warn("acción descartada: no corresponde a este paso", message);
        return;
      }

      await execute(message.action); // el juego avanza un paso (0,2 s de juego)

      const reason = endReason();
      if (!reason) return sendState(); // sigue: otro estado, otra acción

      // Terminó: se avisa a Python y se espera a que alguien llame a newEpisode()
      const maxRow = game.world.player.maxRow;
      send({ type: "episode_end", episode, max_row: maxRow, reason });
      callbacks.onEpisodeEnd({ episode, reason, maxRow });
    }

    return {
      ready, // algo, level, cfg, episode...

      // Empieza a jugar. callbacks: onEpisodeEnd({episode, reason, maxRow}) y onStatus(texto)
      play(g, run, { onEpisodeEnd = () => {}, onStatus = () => {} } = {}) {
        game = g;
        execute = run;
        callbacks = { onEpisodeEnd, onStatus };
        onMessage = handle;
        this.newEpisode();
      },

      // Otro episodio con el mismo mapa. Llamar justo después de reiniciar el juego.
      newEpisode() {
        episode += 1;
        callbacks.onStatus("jugando");
        sendState();
      },

      close: () => ws.close(),
    };
  }
}
