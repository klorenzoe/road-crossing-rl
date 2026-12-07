// core.js — la lógica del juego, y nada más: sin Three.js, sin DOM y sin
// reloj real.
//
// Todo lo que pasa en una partida depende solo de (configuración, semilla,
// acciones). Este mismo código lo usan:
//   - render.js, que lo dibuja en el navegador;
//   - tools/node_trace.mjs, que lo ejecuta en Node para los tests de paridad.
// sim/ (Python) es una copia de este archivo, y los tests de paridad
// comprueban que las dos versiones se comportan exactamente igual.
//
// Contratos (docs/diseno_proyecto.html, sección 7):
//   C1  createGame(cfg, seed) -> { reset, step, tick, state, validActions, ... }
//   C2  game.state() devuelve el estado crudo como JSON
//
// IMPORTANTE: cada cuenta con decimales de este archivo está escrita igual,
// y en el mismo orden, en sim/crossing_sim.py. Si cambias una fórmula aquí,
// cámbiala también allí y ejecuta `make traces && make parity`.

// ---------------------------------------------------------------------------
// Constantes del tablero y del tiempo
// ---------------------------------------------------------------------------

// 17 casillas de ancho (de la -8 a la 8), de 42 px cada una
export const TILE_SIZE = 42;
export const MIN_TILE = -8;
export const MAX_TILE = 8;
export const TILES_PER_ROW = MAX_TILE - MIN_TILE + 1;

// Las filas que quedan más de 20 por detrás de la fila máxima se borran
export const ROWS_KEPT_BEHIND = 20;
// Las filas nuevas se generan de 20 en 20
export const ROWS_PER_CHUNK = 20;

// El juego avanza en "ticks" fijos de 1/60 s, nunca con el reloj real
export const DT = 1 / 60;
// Un salto dura exactamente 12 ticks (0,2 s). Se cuentan con un entero:
// sumar 1/60 doce veces no da exactamente 0,2 y podría salir un tick de más.
export const STEP_TICKS = 12;

// Un vehículo o tronco que sale por un lado (más allá de x = ±420) reaparece
// en el otro
export const ROW_BEGIN = (MIN_TILE - 2) * TILE_SIZE; // -420
export const ROW_END = (MAX_TILE + 2) * TILE_SIZE; // 420

// Hitboxes: media anchura (halfX) y media profundidad (halfY) en px, medidas
// de las mallas 3D del juego original:
//   pollo:  cuerpo de 15 x 15
//   coche:  cuerpo de 60 x 30 + ruedas de 12 x 33                -> 60 x 33
//   camión: carga de 70 x 35 (x=-15) + cabina de 30 (x=35)       -> 100 x 35
//   tren:   3 vagones de 84 separados 6, de 34 de fondo          -> 264 x 34
export const HITBOX = {
  player: { halfX: 7.5, halfY: 7.5 },
  car: { halfX: 30, halfY: 16.5 },
  truck: { halfX: 50, halfY: 17.5 },
  train: { length: 264, halfY: 17 },
};

export const TRAIN_CAR_LENGTH = 84;
export const TRAIN_CAR_GAP = 6;
export const TRAIN_CARS = 3;
export const TRAIN_LENGTH = TRAIN_CARS * (TRAIN_CAR_LENGTH + TRAIN_CAR_GAP);

// Discrete(5): el número de cada acción es su posición en esta lista.
// El entorno de Gymnasium usa la misma numeración.
export const ACTIONS = ["idle", "forward", "backward", "left", "right"];

// ---------------------------------------------------------------------------
// Configuración
// ---------------------------------------------------------------------------
// Todas las mecánicas extra están desactivadas por defecto: el baseline es
// solo hierba, carreteras, coches y camiones.

export const DEFAULT_CONFIG = {
  // Mapa reproducible (null = una semilla aleatoria en cada partida)
  seed: null,

  // Factor de velocidad de coches y camiones
  vehicleSpeedScale: 1,

  // Cámara que avanza sola: si te quedas atrás, mueres
  cameraScroll: false,
  cameraSpeed: 0.6, // filas por segundo
  cameraGrace: 2, // segundos antes de que empiece a moverse
  cameraDeathRows: 5, // mueres si quedas tantas filas por detrás de su centro

  // Vehículos, cámara y trenes aceleran cuanto más lejos llegas
  speedup: false,
  speedupPerRow: 0.02, // +2 % por fila alcanzada
  speedupMax: 2, // tope del multiplicador

  // Vías de tren con un semáforo que avisa antes de cada tren
  trains: false,
  trainProbability: 0.15, // probabilidad de que una fila nueva sea una vía
  trainWarning: 1, // segundos que parpadea el semáforo antes del tren
  trainSpeed: 900, // píxeles por segundo
  trainInterval: [3, 7], // segundos entre trenes

  // Ríos con troncos flotantes
  water: false,
  waterProbability: 0.2, // probabilidad de que una fila nueva sea un río
  logLength: [2, 4], // casillas
  logSpeed: [60, 90, 120], // velocidades posibles, píxeles por segundo

  // Ticks que dura la acción "quieto" (12 = 0,2 s, como un salto)
  idleTicks: STEP_TICKS,
};

// Niveles de dificultad: ?difficulty=1..5 (o su nombre). Cada nivel solo
// cambia algunos valores de DEFAULT_CONFIG.
export const DIFFICULTY_LEVELS = [
  {
    name: "muy-facil",
    label: "Muy fácil",
    config: { vehicleSpeedScale: 0.6 },
  },
  {
    name: "facil",
    label: "Fácil",
    config: {
      vehicleSpeedScale: 0.8,
      trains: true,
      trainProbability: 0.1,
      trainWarning: 1.5,
      trainInterval: [5, 9],
    },
  },
  {
    name: "medio",
    label: "Medio",
    config: {
      vehicleSpeedScale: 1,
      speedup: true,
      speedupPerRow: 0.01,
      speedupMax: 1.5,
      trains: true,
      trainProbability: 0.15,
      water: true,
      waterProbability: 0.15,
      logLength: [3, 4],
    },
  },
  {
    name: "dificil",
    label: "Difícil",
    config: {
      vehicleSpeedScale: 1.1,
      cameraScroll: true,
      cameraSpeed: 0.5,
      speedup: true,
      speedupPerRow: 0.02,
      speedupMax: 2,
      trains: true,
      trainProbability: 0.2,
      water: true,
      waterProbability: 0.2,
      logLength: [2, 3],
    },
  },
  {
    name: "muy-dificil",
    label: "Muy difícil",
    config: {
      vehicleSpeedScale: 1.25,
      cameraScroll: true,
      cameraSpeed: 0.8,
      cameraDeathRows: 4,
      speedup: true,
      speedupPerRow: 0.03,
      speedupMax: 2.5,
      trains: true,
      trainProbability: 0.25,
      trainWarning: 0.7,
      water: true,
      waterProbability: 0.25,
      logLength: [2, 3],
      logSpeed: [90, 120, 150],
    },
  },
];

// Busca un nivel por número ("3") o por nombre ("difícil", "dificil", "muy facil"...)
export function findDifficulty(raw) {
  if (!raw) return null;
  const value = raw
    .trim()
    .toLowerCase()
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "") // quita las tildes: "difícil" -> "dificil"
    .replace(/[\s_]+/g, "-");
  const index = Number(value);
  if (Number.isInteger(index) && index >= 1 && index <= DIFFICULTY_LEVELS.length)
    return DIFFICULTY_LEVELS[index - 1];
  return DIFFICULTY_LEVELS.find((level) => level.name === value) ?? null;
}

// Completa una configuración parcial con los valores por defecto
export function resolveConfig(overrides = {}) {
  return { ...DEFAULT_CONFIG, ...overrides };
}

// ---------------------------------------------------------------------------
// Números aleatorios
// ---------------------------------------------------------------------------

// mulberry32: dada una semilla, devuelve una función que produce siempre la
// misma secuencia de números en [0, 1). sim/rng.py la reproduce bit a bit.
export function mulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Semilla del segundo generador (los tiempos entre trenes). Va aparte del
// generador del mapa para que lo que pase durante la partida nunca cambie el
// mapa de una semilla.
export function runtimeSeed(seed) {
  return (seed ^ 0x9e3779b9) >>> 0;
}

// Entero aleatorio entre min y max, ambos incluidos
function randInt(rand, min, max) {
  return min + Math.floor(rand() * (max - min + 1));
}

// Elemento aleatorio de una lista
function randomElement(rand, array) {
  return array[Math.floor(rand() * array.length)];
}

// Decimal aleatorio entre min y max
function randomBetween(rand, [min, max]) {
  return min + rand() * (max - min);
}

// Interpolación lineal: de x (t=0) a y (t=1). Igual que THREE.MathUtils.lerp.
function lerp(x, y, t) {
  return (1 - t) * x + t * y;
}

// ---------------------------------------------------------------------------
// Generación del mapa
// ---------------------------------------------------------------------------
// Los colores y la altura de los árboles solo le importan al dibujo, pero se
// sacan igualmente del generador: si se quitaran, cambiarían todos los mapas.

const VEHICLE_COLORS = [0xa52523, 0xbdb638, 0x78b14b];
const TREE_HEIGHTS = [20, 45, 60];
const LANE_SPEEDS = [125, 156, 188]; // px/s

export function generateRows(rand, cfg, amount) {
  const rows = [];
  for (let i = 0; i < amount; i++) rows.push(generateRow(rand, cfg));
  return rows;
}

function generateRow(rand, cfg) {
  // Los tipos opcionales solo consumen números aleatorios si están activados,
  // así el baseline genera exactamente los mismos mapas que antes.
  if (cfg.water && rand() < cfg.waterProbability)
    return generateRiverMetadata(rand, cfg);
  if (cfg.trains && rand() < cfg.trainProbability)
    return generateRailMetadata(rand, cfg);

  const type = randomElement(rand, ["car", "truck", "forest"]);
  if (type === "car") return generateCarLaneMetadata(rand);
  if (type === "truck") return generateTruckLaneMetadata(rand);
  return generateForestMetadata(rand);
}

// Bosque: 4 árboles en casillas distintas
function generateForestMetadata(rand) {
  const occupiedTiles = new Set();
  const trees = Array.from({ length: 4 }, () => {
    let tileIndex;
    do {
      tileIndex = randInt(rand, MIN_TILE, MAX_TILE);
    } while (occupiedTiles.has(tileIndex));
    occupiedTiles.add(tileIndex);

    const height = randomElement(rand, TREE_HEIGHTS);
    return { tileIndex, height };
  });

  return { type: "forest", trees };
}

// Carril con `count` vehículos, separados al menos `gap` casillas libres
function generateLane(rand, type, count, gap) {
  const direction = randomElement(rand, [true, false]); // true: hacia la derecha
  const speed = randomElement(rand, LANE_SPEEDS);

  const occupiedTiles = new Set();
  const vehicles = Array.from({ length: count }, () => {
    let initialTileIndex;
    do {
      initialTileIndex = randInt(rand, MIN_TILE, MAX_TILE);
    } while (occupiedTiles.has(initialTileIndex));
    // Ocupa su casilla y el margen a cada lado
    for (let d = -gap; d <= gap; d++) occupiedTiles.add(initialTileIndex + d);

    const color = randomElement(rand, VEHICLE_COLORS);
    return { initialTileIndex, color, x: initialTileIndex * TILE_SIZE };
  });

  return { type, direction, speed, vehicles };
}

function generateCarLaneMetadata(rand) {
  return generateLane(rand, "car", 3, 1); // 3 coches, 1 casilla libre alrededor
}

function generateTruckLaneMetadata(rand) {
  return generateLane(rand, "truck", 2, 2); // 2 camiones, 2 casillas libres alrededor
}

// Vía de tren (fase 2; el simulador de Python todavía no la tiene)
function generateRailMetadata(rand, cfg) {
  return {
    type: "rail",
    direction: randomElement(rand, [true, false]),
    phase: "idle", // idle -> warning (semáforo) -> passing (tren) -> idle
    timer: randomBetween(rand, cfg.trainInterval),
    train: { x: 0, visible: false },
  };
}

// Río con 2 o 3 troncos (fase 2)
function generateRiverMetadata(rand, cfg) {
  const direction = randomElement(rand, [true, false]);
  const speed = randomElement(rand, cfg.logSpeed);
  const [minLength, maxLength] = cfg.logLength;

  // Casillas ocupadas por un tronco, más una casilla libre a su alrededor
  const occupiedTiles = new Set();
  const logs = [];
  const count = randInt(rand, 2, 3);

  for (let i = 0; i < count; i++) {
    const length = randInt(rand, minLength, maxLength);
    for (let attempt = 0; attempt < 30; attempt++) {
      const startTile = randInt(rand, MIN_TILE, MAX_TILE - length + 1);
      let free = true;
      for (let tile = startTile - 1; tile <= startTile + length; tile++) {
        if (occupiedTiles.has(tile)) free = false;
      }
      if (!free) continue;

      for (let tile = startTile; tile < startTile + length; tile++) {
        occupiedTiles.add(tile);
      }
      logs.push({
        startTile,
        length,
        x: (startTile + (length - 1) / 2) * TILE_SIZE,
      });
      break;
    }
  }

  return { type: "river", direction, speed, logs };
}

// Solo el mapa, sin partida (lo usa la batería de paridad)
export function generateMap(cfg, seed, amount) {
  return generateRows(mulberry32(seed), resolveConfig(cfg), amount);
}

// ---------------------------------------------------------------------------
// Geometría
// ---------------------------------------------------------------------------

// ¿Se tocan dos cajas? Cada una se da por su centro (x, y) y su media
// anchura y profundidad. Tocarse justo en el borde ya cuenta, como en
// THREE.Box3 del juego original.
function overlaps(ax, ay, ahx, ahy, bx, by, bhx, bhy) {
  return !(
    ax + ahx < bx - bhx || // a está entera a la izquierda de b
    ax - ahx > bx + bhx || // a está entera a la derecha de b
    ay + ahy < by - bhy || // a está entera por debajo de b
    ay - ahy > by + bhy // a está entera por encima de b
  );
}

function trainStartX(direction) {
  return direction ? (MIN_TILE - 3) * TILE_SIZE : (MAX_TILE + 3) * TILE_SIZE;
}

function trainHasLeft(rowData) {
  const x = rowData.train.x;
  return rowData.direction
    ? x > (MAX_TILE + 3) * TILE_SIZE + TRAIN_LENGTH
    : x < (MIN_TILE - 3) * TILE_SIZE - TRAIN_LENGTH;
}

// Índice del tronco que hay bajo la posición x, o -1 si es agua
function findLogUnder(row, x) {
  return row.logs.findIndex(
    (log) => Math.abs(x - log.x) <= (log.length * TILE_SIZE) / 2
  );
}

// Coloca x en el centro de la casilla del tronco más cercana
function snapToLog(log, x) {
  const firstTileX = log.x - ((log.length - 1) * TILE_SIZE) / 2;
  const tile = Math.min(
    Math.max(Math.round((x - firstTileX) / TILE_SIZE), 0),
    log.length - 1
  );
  return firstTileX + tile * TILE_SIZE;
}

// ---------------------------------------------------------------------------
// La partida
// ---------------------------------------------------------------------------

export function createGame(config = {}, seed = null) {
  const cfg = resolveConfig(config);

  let rand = Math.random; // generador del mapa
  let runtimeRand = Math.random; // generador de los tiempos entre trenes
  let currentSeed = null;

  // El estado completo de la partida está en este objeto. render.js lo lee para
  // dibujar, pero nunca lo modifica directamente.
  const world = {
    rows: [], // rows[i] es la fila i + 1; la fila 0 y las negativas son hierba
    firstActiveRow: 0, // índice en rows de la primera fila que no se ha borrado
    player: null,
    camera: { y: 0, gameTime: 0 },
    tick: 0, // ticks de 1/60 s desde el reinicio
    steps: 0, // llamadas a step() desde el reinicio
    gameOver: false,
    deathReason: null,
  };

  function newPlayer() {
    return {
      x: 0, // posición en px (cambia suavemente durante el salto)
      y: 0,
      row: 0, // fila y casilla: solo cambian al terminar el salto
      tile: 0,
      maxRow: 0, // la puntuación
      move: null, // dirección del salto en curso, o null si está parado
      moveTick: 0, // ticks que lleva el salto, de 1 a STEP_TICKS
      startX: 0, // desde dónde empezó el salto
      startY: 0,
      ridingLog: null, // tronco sobre el que va: { rowIndex, logIndex }
    };
  }

  // La fila rowIndex, o null si es hierba (<= 0) o aún no existe
  function rowAt(rowIndex) {
    if (rowIndex < 1 || rowIndex > world.rows.length) return null;
    return world.rows[rowIndex - 1];
  }

  // Con speedup, todo va un speedupPerRow más rápido por fila, con un tope
  function speedMultiplier() {
    if (!cfg.speedup) return 1;
    return Math.min(cfg.speedupMax, 1 + cfg.speedupPerRow * world.player.maxRow);
  }

  function addRows() {
    world.rows.push(...generateRows(rand, cfg, ROWS_PER_CHUNK));
  }

  // Empieza una partida. reset(seed) cambia de semilla; reset() repite la última.
  function reset(newSeed) {
    if (newSeed !== undefined) currentSeed = newSeed;
    else if (currentSeed === null) currentSeed = seed;

    // Sin semilla, se elige una al azar, y queda guardada en world.seed para
    // poder repetir la partida
    const actualSeed =
      currentSeed === null || currentSeed === undefined
        ? Math.floor(Math.random() * 4294967296)
        : currentSeed;
    world.seed = actualSeed >>> 0;

    rand = mulberry32(world.seed);
    runtimeRand = mulberry32(runtimeSeed(world.seed));

    world.rows.length = 0;
    world.firstActiveRow = 0;
    world.player = newPlayer();
    world.camera.y = 0;
    world.camera.gameTime = 0;
    world.tick = 0;
    world.steps = 0;
    world.gameOver = false;
    world.deathReason = null;

    addRows();
    return state();
  }

  function endGame(reason) {
    if (world.gameOver) return; // solo cuenta la primera causa de muerte
    world.gameOver = true;
    world.deathReason = reason;
    world.player.move = null;
    world.player.moveTick = 0;
  }

  // -- Movimientos ------------------------------------------------------------

  // ¿Se puede saltar en esa dirección? No se sale del tablero ni atraviesa árboles.
  function isValidMove(direction) {
    const p = world.player;
    let row = p.row;
    let tile = p.tile;
    if (direction === "forward") row += 1;
    else if (direction === "backward") row -= 1;
    else if (direction === "left") tile -= 1;
    else if (direction === "right") tile += 1;
    else return false;

    // Fila -1 o borde del tablero
    if (row === -1 || tile === MIN_TILE - 1 || tile === MAX_TILE + 1)
      return false;

    const finalRow = rowAt(row);
    // Fila ya borrada (muy por detrás)
    if (finalRow && finalRow.removed) return false;
    // Árbol
    if (
      finalRow &&
      finalRow.type === "forest" &&
      finalRow.trees.some((tree) => tree.tileIndex === tile)
    )
      return false;

    return true;
  }

  // Empieza un salto, si es posible. Un solo salto a la vez: no hay cola.
  function requestMove(direction) {
    const p = world.player;
    if (world.gameOver || p.move) return false;
    if (!isValidMove(direction)) return false;

    p.move = direction;
    p.moveTick = 0;
    p.startX = p.x;
    p.startY = p.row * TILE_SIZE;
    p.ridingLog = null;
    return true;
  }

  // Máscara [quieto, adelante, atrás, izquierda, derecha]: qué acciones
  // tendrían efecto ahora. "Quieto" siempre es válida.
  function validActions() {
    const p = world.player;
    const free = !world.gameOver && !p.move;
    return ACTIONS.map((a, i) => (i === 0 ? true : free && isValidMove(a)));
  }

  // -- Un tick de 1/60 s --------------------------------------------------------

  // Mueve coches, camiones y troncos; los que salen por un lado reaparecen
  // por el otro
  function animateVehicles(delta) {
    const multiplier = speedMultiplier();

    for (let i = world.firstActiveRow; i < world.rows.length; i++) {
      const rowData = world.rows[i];
      let items;
      let scale = 1;
      if (rowData.type === "car" || rowData.type === "truck") {
        items = rowData.vehicles;
        scale = cfg.vehicleSpeedScale;
      } else if (rowData.type === "river") items = rowData.logs;
      else continue;

      const distance = rowData.speed * scale * multiplier * delta;

      for (const item of items) {
        // Se mira la x antes de moverla
        if (rowData.direction) {
          item.x = item.x > ROW_END ? ROW_BEGIN : item.x + distance;
        } else {
          item.x = item.x < ROW_BEGIN ? ROW_END : item.x - distance;
        }
      }
    }
  }

  // Ciclo de cada vía: espera -> semáforo -> pasa el tren -> espera
  function animateTrains(delta) {
    const multiplier = speedMultiplier();

    for (let i = world.firstActiveRow; i < world.rows.length; i++) {
      const rowData = world.rows[i];
      if (rowData.type !== "rail") continue;

      rowData.timer -= delta;

      if (rowData.phase === "idle" && rowData.timer <= 0) {
        rowData.phase = "warning";
        rowData.timer = cfg.trainWarning;
      }

      if (rowData.phase === "warning" && rowData.timer <= 0) {
        rowData.phase = "passing";
        rowData.train.x = trainStartX(rowData.direction);
        rowData.train.visible = true;
      }

      if (rowData.phase === "passing") {
        const distance = cfg.trainSpeed * multiplier * delta;
        rowData.train.x += rowData.direction ? distance : -distance;

        if (trainHasLeft(rowData)) {
          rowData.phase = "idle";
          rowData.train.visible = false;
          rowData.timer =
            randomBetween(runtimeRand, cfg.trainInterval) / multiplier;
        }
      }
    }
  }

  // Avanza el salto en curso un tick (1/12 del salto)
  function animatePlayer() {
    const p = world.player;
    if (!p.move) return;

    p.moveTick += 1;
    const progress = p.moveTick / STEP_TICKS; // de 1/12 a 12/12

    // Destino: siempre el centro de una casilla, aunque salte desde un tronco
    let endX = Math.round(p.startX / TILE_SIZE) * TILE_SIZE;
    let endY = p.startY;
    if (p.move === "left") endX -= TILE_SIZE;
    if (p.move === "right") endX += TILE_SIZE;
    if (p.move === "forward") endY += TILE_SIZE;
    if (p.move === "backward") endY -= TILE_SIZE;

    p.x = lerp(p.startX, endX, progress);
    p.y = lerp(p.startY, endY, progress);

    if (p.moveTick >= STEP_TICKS) stepCompleted();
  }

  // Fin del salto: actualiza fila, casilla y fila máxima
  function stepCompleted() {
    const p = world.player;
    const direction = p.move;
    p.move = null;
    p.moveTick = 0;

    if (direction === "forward") p.row += 1;
    if (direction === "backward") p.row -= 1;
    p.tile = Math.round(p.x / TILE_SIZE);

    p.maxRow = Math.max(p.maxRow, p.row);

    // Si quedan menos de 10 filas por delante, se generan más
    if (p.row > world.rows.length - 10) addRows();

    // Al caer en un río: sobre un tronco, o al agua
    const row = rowAt(p.row);
    if (row && row.type === "river") {
      const logIndex = findLogUnder(row, p.x);
      if (logIndex < 0) {
        endGame("water");
        return;
      }
      p.x = snapToLog(row.logs[logIndex], p.x);
      p.tile = Math.round(p.x / TILE_SIZE);
      p.ridingLog = { rowIndex: p.row, logIndex };
    }
  }

  // Sobre un tronco, el jugador se mueve con él; si lo saca del tablero, muere
  function rideLog(delta) {
    const p = world.player;
    if (!p.ridingLog || p.move) return;

    const row = rowAt(p.ridingLog.rowIndex);
    const distance = row.speed * speedMultiplier() * delta;
    p.x += row.direction ? distance : -distance;
    p.tile = Math.round(p.x / TILE_SIZE);

    if (p.tile < MIN_TILE || p.tile > MAX_TILE) endGame("edge");
  }

  function updateCamera(delta) {
    const p = world.player;
    const camera = world.camera;

    // Sin cámara que avanza, simplemente sigue al jugador
    if (!cfg.cameraScroll) {
      camera.y = p.y;
      return;
    }

    camera.gameTime += delta;

    // Pasado el periodo de gracia, avanza sola
    if (camera.gameTime > cfg.cameraGrace) {
      camera.y += cfg.cameraSpeed * TILE_SIZE * speedMultiplier() * delta;
    }

    // Si el jugador va por delante, lo alcanza poco a poco
    if (p.y > camera.y) {
      camera.y += (p.y - camera.y) * Math.min(1, delta * 4);
    }

    // Si el jugador se queda demasiado atrás, muere
    if (p.y < camera.y - cfg.cameraDeathRows * TILE_SIZE) {
      endGame("camera");
    }
  }

  // Filas donde puede haber choque: la actual y, durante un salto, la de destino
  function rowsToCheck() {
    const p = world.player;
    const rows = [p.row];
    if (p.move === "forward") rows.push(p.row + 1);
    if (p.move === "backward") rows.push(p.row - 1);
    return rows;
  }

  // ¿Toca el pollo algún vehículo o tren?
  function hitTest() {
    const p = world.player;
    const ph = HITBOX.player;

    for (const rowIndex of rowsToCheck()) {
      const row = rowAt(rowIndex);
      if (!row || row.removed) continue;
      const rowY = rowIndex * TILE_SIZE;

      if (row.type === "car" || row.type === "truck") {
        const hb = HITBOX[row.type];
        for (const vehicle of row.vehicles) {
          if (
            overlaps(p.x, p.y, ph.halfX, ph.halfY, vehicle.x, rowY, hb.halfX, hb.halfY)
          ) {
            endGame(row.type);
            return;
          }
        }
      }

      if (row.type === "rail" && row.phase === "passing") {
        const half = HITBOX.train.length / 2;
        // El tren se construye desde su frente hacia atrás
        const centerX = row.direction ? row.train.x - half : row.train.x + half;
        if (
          overlaps(p.x, p.y, ph.halfX, ph.halfY, centerX, rowY, half, HITBOX.train.halfY)
        ) {
          endGame("train");
          return;
        }
      }
    }
  }

  // Borra las filas que quedan más de 20 por detrás de la fila máxima
  function cleanupRows() {
    const keepFrom = world.player.maxRow - ROWS_KEPT_BEHIND;
    while (
      world.firstActiveRow < world.rows.length &&
      world.firstActiveRow + 1 < keepFrom
    ) {
      world.rows[world.firstActiveRow].removed = true;
      world.firstActiveRow++;
    }
  }

  // Un tick. El orden es el del bucle del juego original y no se debe cambiar:
  // sim/crossing_sim.py hace lo mismo en el mismo orden.
  function tick() {
    if (world.gameOver) return;
    world.tick += 1;
    animateVehicles(DT);
    animateTrains(DT);
    animatePlayer();
    rideLog(DT);
    updateCamera(DT);
    hitTest();
    cleanupRows();
  }

  // -- Una decisión del agente (C1) --------------------------------------------

  // Primera mitad de step(): aplica la acción y dice cuántos ticks dura el
  // paso. step() es beginStep() seguido de esos ticks; render.js los usa por
  // separado para reproducir una partida a velocidad real.
  function beginStep(action) {
    const p = world.player;
    if (world.gameOver) return { moved: false, ticks: 0 };
    world.steps += 1;
    let moved = false;
    if (action !== 0 && !p.move) moved = requestMove(ACTIONS[action]);
    const ticks = moved || p.move ? STEP_TICKS : cfg.idleTicks;
    return { moved, ticks };
  }

  // Una decisión: 12 ticks (0,2 s), o idleTicks si se queda quieto; menos si
  // muere antes. Un movimiento inválido cuenta como "quieto".
  function step(action) {
    const p = world.player;
    const before = p.maxRow;
    let moved = false;

    if (!world.gameOver) {
      const begun = beginStep(action);
      moved = begun.moved;
      for (let i = 0; i < begun.ticks && !world.gameOver; i++) tick();
    }

    return {
      new_rows: p.maxRow - before, // filas nuevas superadas
      dead: world.gameOver,
      death_reason: world.deathReason,
      moved, // false si fue "quieto" o un movimiento inválido
    };
  }

  // -- Estado crudo (C2) --------------------------------------------------------
  // Mismo formato que CrossingSim.state() en Python. Es lo que el adaptador
  // enviará a Python para que la política decida.

  function rowState(rowIndex) {
    const multiplier = speedMultiplier();
    if (rowIndex <= 0) return { index: rowIndex, type: "grass" };

    const row = rowAt(rowIndex);
    if (!row) return { index: rowIndex, type: "unknown" };

    const out = { index: rowIndex, type: row.type };
    if (row.removed) out.removed = true;

    if (row.type === "forest") {
      out.trees = row.trees.map((tree) => tree.tileIndex);
    } else if (row.type === "car" || row.type === "truck") {
      out.direction = row.direction ? 1 : -1;
      out.speed = row.speed * cfg.vehicleSpeedScale * multiplier; // px/s efectivos
      out.vehicles = row.vehicles.map((v) => ({
        x: v.x,
        half_len: HITBOX[row.type].halfX,
      }));
    } else if (row.type === "river") {
      out.direction = row.direction ? 1 : -1;
      out.speed = row.speed * multiplier;
      out.logs = row.logs.map((log) => ({ x: log.x, length: log.length }));
    } else if (row.type === "rail") {
      out.direction = row.direction ? 1 : -1;
      out.phase = row.phase;
      out.timer = row.timer;
      out.train_x = row.train.x;
    }
    return out;
  }

  // Por defecto, las filas de r-1 a r+5 (las que verá el agente)
  function state({ behind = 1, ahead = 5 } = {}) {
    const p = world.player;
    const rows = [];
    for (let r = p.row - behind; r <= p.row + ahead; r++) rows.push(rowState(r));

    return {
      t: world.steps,
      time: world.tick / 60,
      seed: world.seed,
      player: {
        row: p.row,
        tile: p.tile,
        max_row: p.maxRow,
        x: p.x,
        moving: p.move !== null,
      },
      camera: {
        enabled: !!cfg.cameraScroll,
        y_rows: world.camera.y / TILE_SIZE,
        death_rows: cfg.cameraDeathRows,
      },
      speed_multiplier: speedMultiplier(),
      rows,
      dead: world.gameOver,
      death_reason: world.deathReason,
    };
  }

  reset(seed);

  return {
    config: cfg,
    world,
    reset,
    step,
    beginStep,
    tick,
    state,
    requestMove,
    validActions,
    speedMultiplier,
    get seed() {
      return world.seed;
    },
  };
}
