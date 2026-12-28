/*

Learn how to code this game step by step on YouTube:

https://youtu.be/vNr3_hQ3Bws

or on:

https://javascriptgametutorials.com/

*/

// render.js — dibuja con Three.js el estado de core.js y recoge el teclado.
//
// La lógica está en core.js y avanza en ticks fijos de 1/60 s. Este archivo
// va acumulando el tiempo real y ejecuta tantos ticks como quepan: para una
// persona el juego se siente igual que antes, pero la partida depende solo
// de la semilla y de los movimientos.
//
// Este archivo nunca cambia el estado del juego directamente: solo a través
// de game.requestMove(), game.tick(), game.beginStep() y game.reset().
//
// Partes:
//   1. Configuración desde la URL (y modo repetición)
//   2. Mallas 3D (copiadas del juego original)
//   3. Escena: crea, mueve y borra las mallas según world
//   4. Interfaz y teclado
//   5. Repetición de partidas del simulador de Python y modo agente
//   6. Bucle: tiempo real -> ticks fijos

import * as THREE from "https://esm.sh/three";
import { connectAgent } from "./agent-client.js";
import {
  DEFAULT_CONFIG,
  DT,
  MAX_TILE,
  MIN_TILE,
  STEP_TICKS,
  TILE_SIZE,
  TILES_PER_ROW,
  TRAIN_CAR_GAP,
  TRAIN_CAR_LENGTH,
  TRAIN_CARS,
  createGame,
  findDifficulty,
} from "./core.js";

// ---------------------------------------------------------------------------
// 1. Configuración desde la URL
// ---------------------------------------------------------------------------
// Cualquier valor de DEFAULT_CONFIG se puede cambiar desde la URL, p. ej.
//   index.html?cameraScroll=1&speedup=1&trains=1&water=1&seed=42
// Los booleanos admiten 1/0/true/false y los rangos se escriben "min,max".

function loadConfig() {
  const params = new URLSearchParams(window.location.search);
  const config = { ...DEFAULT_CONFIG };

  const difficulty = findDifficulty(params.get("difficulty"));
  if (difficulty) Object.assign(config, difficulty.config);
  config.difficulty = difficulty ? difficulty.label : null;

  for (const key of Object.keys(DEFAULT_CONFIG)) {
    if (!params.has(key)) continue;
    const raw = params.get(key).trim();
    const defaultValue = DEFAULT_CONFIG[key];

    if (typeof defaultValue === "boolean") {
      config[key] = raw === "" || raw === "1" || raw.toLowerCase() === "true";
    } else if (Array.isArray(defaultValue)) {
      const values = raw
        .split(",")
        .map(Number)
        .filter((value) => !Number.isNaN(value));
      if (values.length) config[key] = values;
    } else if (raw !== "" && !Number.isNaN(Number(raw))) {
      config[key] = Number(raw);
    }
  }

  return config;
}

// Modo repetición: ?replay=replays/demo_v1.json[&speed=2]
// Reproduce una partida jugada en el simulador de Python (nivel, semilla y
// acciones). Como core.js y sim/ coinciden bit a bit, es exactamente la
// misma partida. Estos archivos los escribe tools/export_replay.py.
const URL_PARAMS = new URLSearchParams(window.location.search);
const REPLAY = await loadReplay(URL_PARAMS.get("replay"));
const SPEED = Math.max(0.1, Number(URL_PARAMS.get("speed")) || 1);

async function loadReplay(path) {
  if (!path) return null;
  const response = await fetch(path);
  if (!response.ok) throw new Error(`No se pudo cargar la repetición ${path}`);
  return response.json();
}

// Modo agente: ?agent=ws://127.0.0.1:8765&level=v3&seed=42
// Un modelo de Python (adapter/server.py) juega en lockstep; las reglas del nivel
// las manda el servidor, para que sean las del entrenamiento.
const AGENT_SEED = URL_PARAMS.has("seed") ? Number(URL_PARAMS.get("seed")) : null;
const AGENT = await loadAgent(URL_PARAMS.get("agent"));

async function loadAgent(url) {
  if (!url || REPLAY) return null;
  try {
    return await connectAgent({ url, level: URL_PARAMS.get("level"), seed: AGENT_SEED });
  } catch (error) {
    alert(`${error.message}\nSe usa el teclado.`);
    return null;
  }
}

const CONFIG = REPLAY
  ? { ...DEFAULT_CONFIG, ...REPLAY.cfg, seed: REPLAY.seed }
  : AGENT
    ? { ...DEFAULT_CONFIG, ...AGENT.ready.cfg, seed: AGENT_SEED }
    : loadConfig();
const game = createGame(CONFIG, CONFIG.seed);
const world = game.world;

// ---------------------------------------------------------------------------
// 2. Mallas 3D (del juego original)
// ---------------------------------------------------------------------------

function Camera() {
  const camera = new THREE.OrthographicCamera(0, 0, 0, 0, 100, 900);
  updateCameraFrustum(camera);

  camera.up.set(0, 0, 1);
  camera.position.set(300, -300, 300);
  camera.lookAt(0, 0, 0);

  return camera;
}

function updateCameraFrustum(camera) {
  const size = 300;
  const viewRatio = window.innerWidth / window.innerHeight;
  const width = viewRatio < 1 ? size : size * viewRatio;
  const height = viewRatio < 1 ? size / viewRatio : size;

  camera.left = width / -2;
  camera.right = width / 2;
  camera.top = height / 2;
  camera.bottom = height / -2;
  camera.updateProjectionMatrix();
}

function Texture(width, height, rects) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  context.fillStyle = "#ffffff";
  context.fillRect(0, 0, width, height);
  context.fillStyle = "rgba(0,0,0,0.6)";
  rects.forEach((rect) => {
    context.fillRect(rect.x, rect.y, rect.w, rect.h);
  });
  return new THREE.CanvasTexture(canvas);
}

const carFrontTexture = new Texture(40, 80, [{ x: 0, y: 10, w: 30, h: 60 }]);
const carBackTexture = new Texture(40, 80, [{ x: 10, y: 10, w: 30, h: 60 }]);
const carRightSideTexture = new Texture(110, 40, [
  { x: 10, y: 0, w: 50, h: 30 },
  { x: 70, y: 0, w: 30, h: 30 },
]);
const carLeftSideTexture = new Texture(110, 40, [
  { x: 10, y: 10, w: 50, h: 30 },
  { x: 70, y: 10, w: 30, h: 30 },
]);

const truckFrontTexture = Texture(30, 30, [{ x: 5, y: 0, w: 10, h: 30 }]);
const truckRightSideTexture = Texture(25, 30, [{ x: 15, y: 5, w: 10, h: 10 }]);
const truckLeftSideTexture = Texture(25, 30, [{ x: 15, y: 15, w: 10, h: 10 }]);

function Car(initialTileIndex, direction, color) {
  const car = new THREE.Group();
  car.position.x = initialTileIndex * TILE_SIZE;
  if (!direction) car.rotation.z = Math.PI;

  const main = new THREE.Mesh(
    new THREE.BoxGeometry(60, 30, 15),
    new THREE.MeshLambertMaterial({ color, flatShading: true })
  );
  main.position.z = 12;
  main.castShadow = true;
  main.receiveShadow = true;
  car.add(main);

  const cabin = new THREE.Mesh(new THREE.BoxGeometry(33, 24, 12), [
    new THREE.MeshPhongMaterial({
      color: 0xcccccc,
      flatShading: true,
      map: carBackTexture,
    }),
    new THREE.MeshPhongMaterial({
      color: 0xcccccc,
      flatShading: true,
      map: carFrontTexture,
    }),
    new THREE.MeshPhongMaterial({
      color: 0xcccccc,
      flatShading: true,
      map: carRightSideTexture,
    }),
    new THREE.MeshPhongMaterial({
      color: 0xcccccc,
      flatShading: true,
      map: carLeftSideTexture,
    }),
    new THREE.MeshPhongMaterial({ color: 0xcccccc, flatShading: true }), // top
    new THREE.MeshPhongMaterial({ color: 0xcccccc, flatShading: true }), // bottom
  ]);
  cabin.position.x = -6;
  cabin.position.z = 25.5;
  cabin.castShadow = true;
  cabin.receiveShadow = true;
  car.add(cabin);

  car.add(Wheel(18));
  car.add(Wheel(-18));

  return car;
}

function Truck(initialTileIndex, direction, color) {
  const truck = new THREE.Group();
  truck.position.x = initialTileIndex * TILE_SIZE;
  if (!direction) truck.rotation.z = Math.PI;

  const cargo = new THREE.Mesh(
    new THREE.BoxGeometry(70, 35, 35),
    new THREE.MeshLambertMaterial({
      color: 0xb4c6fc,
      flatShading: true,
    })
  );
  cargo.position.x = -15;
  cargo.position.z = 25;
  cargo.castShadow = true;
  cargo.receiveShadow = true;
  truck.add(cargo);

  const cabin = new THREE.Mesh(new THREE.BoxGeometry(30, 30, 30), [
    new THREE.MeshLambertMaterial({
      color,
      flatShading: true,
      map: truckFrontTexture,
    }), // front
    new THREE.MeshLambertMaterial({
      color,
      flatShading: true,
    }), // back
    new THREE.MeshLambertMaterial({
      color,
      flatShading: true,
      map: truckLeftSideTexture,
    }),
    new THREE.MeshLambertMaterial({
      color,
      flatShading: true,
      map: truckRightSideTexture,
    }),
    new THREE.MeshPhongMaterial({ color, flatShading: true }), // top
    new THREE.MeshPhongMaterial({ color, flatShading: true }), // bottom
  ]);
  cabin.position.x = 35;
  cabin.position.z = 20;
  cabin.castShadow = true;
  cabin.receiveShadow = true;
  truck.add(cabin);

  truck.add(Wheel(37));
  truck.add(Wheel(5));
  truck.add(Wheel(-35));

  return truck;
}

function Wheel(x) {
  const wheel = new THREE.Mesh(
    new THREE.BoxGeometry(12, 33, 12),
    new THREE.MeshLambertMaterial({
      color: 0x333333,
      flatShading: true,
    })
  );
  wheel.position.x = x;
  wheel.position.z = 6;
  return wheel;
}

function DirectionalLight() {
  const dirLight = new THREE.DirectionalLight();
  dirLight.position.set(-100, -100, 200);
  dirLight.up.set(0, 0, 1);
  dirLight.castShadow = true;

  dirLight.shadow.mapSize.width = 2048;
  dirLight.shadow.mapSize.height = 2048;

  dirLight.shadow.camera.up.set(0, 0, 1);
  dirLight.shadow.camera.left = -400;
  dirLight.shadow.camera.right = 400;
  dirLight.shadow.camera.top = 400;
  dirLight.shadow.camera.bottom = -400;
  dirLight.shadow.camera.near = 50;
  dirLight.shadow.camera.far = 400;

  return dirLight;
}

function Grass(rowIndex) {
  const grass = new THREE.Group();
  grass.position.y = rowIndex * TILE_SIZE;

  const createSection = (color) =>
    new THREE.Mesh(
      new THREE.BoxGeometry(TILES_PER_ROW * TILE_SIZE, TILE_SIZE, 3),
      new THREE.MeshLambertMaterial({ color })
    );

  const middle = createSection(0xbaf455);
  middle.receiveShadow = true;
  grass.add(middle);

  const left = createSection(0x99c846);
  left.position.x = -TILES_PER_ROW * TILE_SIZE;
  grass.add(left);

  const right = createSection(0x99c846);
  right.position.x = TILES_PER_ROW * TILE_SIZE;
  grass.add(right);

  return grass;
}

// Flat row made of a playable middle section and two darker side sections
function FlatRow(rowIndex, middleColor, sideColor, z = 0) {
  const row = new THREE.Group();
  row.position.y = rowIndex * TILE_SIZE;

  const createSection = (color) => {
    const section = new THREE.Mesh(
      new THREE.PlaneGeometry(TILES_PER_ROW * TILE_SIZE, TILE_SIZE),
      new THREE.MeshLambertMaterial({ color })
    );
    section.position.z = z;
    return section;
  };

  const middle = createSection(middleColor);
  middle.receiveShadow = true;
  row.add(middle);

  const left = createSection(sideColor);
  left.position.x = -TILES_PER_ROW * TILE_SIZE;
  row.add(left);

  const right = createSection(sideColor);
  right.position.x = TILES_PER_ROW * TILE_SIZE;
  row.add(right);

  return row;
}

function Road(rowIndex) {
  return FlatRow(rowIndex, 0x454a59, 0x393d49);
}

function Rail(rowIndex) {
  const row = FlatRow(rowIndex, 0x7a6a58, 0x5f5245);

  // Two metal rails along the whole row
  [-9, 9].forEach((y) => {
    const rail = new THREE.Mesh(
      new THREE.BoxGeometry(TILES_PER_ROW * TILE_SIZE * 3, 3, 3),
      new THREE.MeshLambertMaterial({ color: 0xb0b8c4 })
    );
    rail.position.y = y;
    rail.position.z = 1.5;
    rail.receiveShadow = true;
    row.add(rail);
  });

  // Warning lights share one material so they blink together. They sit
  // between tiles on the row edge so the player never walks through them.
  const lightMaterial = new THREE.MeshLambertMaterial({
    color: 0x552222,
    emissive: 0x000000,
  });

  [-6, 0, 6].forEach((tile) => {
    const x = (tile + 0.5) * TILE_SIZE;
    const y = -TILE_SIZE / 2 + 3;

    const pole = new THREE.Mesh(
      new THREE.BoxGeometry(3, 3, 24),
      new THREE.MeshLambertMaterial({ color: 0x555555 })
    );
    pole.position.set(x, y, 12);
    pole.castShadow = true;
    row.add(pole);

    const light = new THREE.Mesh(new THREE.BoxGeometry(7, 7, 7), lightMaterial);
    light.position.set(x, y, 27);
    row.add(light);
  });

  return { row, lightMaterial };
}

// The train is built from its front (x = 0) backwards along -x
function Train(direction) {
  const train = new THREE.Group();
  if (!direction) train.rotation.z = Math.PI;

  for (let i = 0; i < TRAIN_CARS; i++) {
    const centerX =
      -TRAIN_CAR_LENGTH / 2 - i * (TRAIN_CAR_LENGTH + TRAIN_CAR_GAP);
    const color = i === 0 ? 0xd64541 : 0x3d6fb6;

    const body = new THREE.Mesh(
      new THREE.BoxGeometry(TRAIN_CAR_LENGTH, 34, 32),
      new THREE.MeshLambertMaterial({ color, flatShading: true })
    );
    body.position.x = centerX;
    body.position.z = 22;
    body.castShadow = true;
    body.receiveShadow = true;
    train.add(body);

    train.add(Wheel(centerX + 25));
    train.add(Wheel(centerX - 25));
  }

  const cabin = new THREE.Mesh(
    new THREE.BoxGeometry(26, 28, 12),
    new THREE.MeshLambertMaterial({ color: 0x333333, flatShading: true })
  );
  cabin.position.x = -20;
  cabin.position.z = 44;
  cabin.castShadow = true;
  train.add(cabin);

  return train;
}

function Water(rowIndex) {
  return FlatRow(rowIndex, 0x4fa4e8, 0x3b86c4, -3);
}

function Log(length) {
  const log = new THREE.Group();

  const body = new THREE.Mesh(
    new THREE.BoxGeometry(length * TILE_SIZE - 6, TILE_SIZE * 0.7, 8),
    new THREE.MeshLambertMaterial({ color: 0x8b5a2b, flatShading: true })
  );
  body.position.z = -2;
  body.castShadow = true;
  body.receiveShadow = true;
  log.add(body);

  return log;
}

function Tree(tileIndex, height) {
  const tree = new THREE.Group();
  tree.position.x = tileIndex * TILE_SIZE;

  const trunk = new THREE.Mesh(
    new THREE.BoxGeometry(15, 15, 20),
    new THREE.MeshLambertMaterial({
      color: 0x4d2926,
      flatShading: true,
    })
  );
  trunk.position.z = 10;
  tree.add(trunk);

  const crown = new THREE.Mesh(
    new THREE.BoxGeometry(30, 30, height),
    new THREE.MeshLambertMaterial({
      color: 0x7aa21d,
      flatShading: true,
    })
  );
  crown.position.z = height / 2 + 20;
  crown.castShadow = true;
  crown.receiveShadow = true;
  tree.add(crown);

  return tree;
}

function Player() {
  const player = new THREE.Group();

  const body = new THREE.Mesh(
    new THREE.BoxGeometry(15, 15, 20),
    new THREE.MeshLambertMaterial({
      color: "white",
      flatShading: true,
    })
  );
  body.position.z = 10;
  body.castShadow = true;
  body.receiveShadow = true;
  player.add(body);

  const cap = new THREE.Mesh(
    new THREE.BoxGeometry(2, 4, 2),
    new THREE.MeshLambertMaterial({
      color: 0xf0619a,
      flatShading: true,
    })
  );
  cap.position.z = 21;
  cap.castShadow = true;
  cap.receiveShadow = true;
  player.add(cap);

  const playerContainer = new THREE.Group();
  playerContainer.add(player);

  return playerContainer;
}

function Renderer() {
  const canvas = document.querySelector("canvas.game");
  if (!canvas) throw new Error("Canvas not found");

  const renderer = new THREE.WebGLRenderer({
    alpha: true,
    antialias: true,
    canvas: canvas,
  });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;

  return renderer;
}

function disposeObject(object) {
  object.traverse((child) => {
    if (child.geometry) child.geometry.dispose();
    if (child.material) {
      const materials = Array.isArray(child.material)
        ? child.material
        : [child.material];
      materials.forEach((material) => material.dispose());
    }
  });
}

// ---------------------------------------------------------------------------
// 3. Escena: las mallas siguen a world (el estado de core.js)
// ---------------------------------------------------------------------------

const scene = new THREE.Scene();
const map = new THREE.Group();
scene.add(map);

const player = Player();
scene.add(player);

scene.add(new THREE.AmbientLight());

const dirLight = DirectionalLight();
dirLight.target = player;
player.add(dirLight);

const cameraRig = new THREE.Group();
const camera = Camera();
cameraRig.add(camera);
scene.add(cameraRig);

// Una entrada por fila de world.rows: { mesh, items: [mallas], light?, train? }
let rowViews = [];
// Índice en world.rows de la primera fila cuya malla sigue en la escena
let firstShownRow = 0;

function clearMap() {
  map.children.forEach(disposeObject);
  map.remove(...map.children);
  rowViews = [];
  firstShownRow = 0;

  // Hierba por debajo de la fila de salida
  for (let rowIndex = 0; rowIndex > -10; rowIndex--) map.add(Grass(rowIndex));
}

function buildRow(rowData, rowIndex) {
  const view = { mesh: null, items: [] };

  if (rowData.type === "forest") {
    view.mesh = Grass(rowIndex);
    rowData.trees.forEach(({ tileIndex, height }) =>
      view.mesh.add(Tree(tileIndex, height))
    );
  } else if (rowData.type === "car" || rowData.type === "truck") {
    view.mesh = Road(rowIndex);
    const Vehicle = rowData.type === "car" ? Car : Truck;
    rowData.vehicles.forEach((vehicle) => {
      const ref = Vehicle(vehicle.initialTileIndex, rowData.direction, vehicle.color);
      view.items.push(ref);
      view.mesh.add(ref);
    });
  } else if (rowData.type === "rail") {
    const rail = Rail(rowIndex);
    view.mesh = rail.row;
    view.light = rail.lightMaterial;
    view.train = Train(rowData.direction);
    view.train.visible = false;
    view.mesh.add(view.train);
  } else if (rowData.type === "river") {
    view.mesh = Water(rowIndex);
    rowData.logs.forEach((log) => {
      const ref = Log(log.length);
      view.items.push(ref);
      view.mesh.add(ref);
    });
  }

  map.add(view.mesh);
  return view;
}

function syncRows() {
  // Filas nuevas: se crean sus mallas
  for (let i = rowViews.length; i < world.rows.length; i++) {
    rowViews.push(buildRow(world.rows[i], i + 1));
  }

  // Filas que core.js ha borrado: se quitan de la escena
  while (firstShownRow < world.firstActiveRow) {
    const view = rowViews[firstShownRow];
    if (view.mesh) {
      map.remove(view.mesh);
      disposeObject(view.mesh);
      view.mesh = null;
    }
    firstShownRow++;
  }

  // Lo que se mueve: vehículos, troncos, trenes y semáforos
  for (let i = world.firstActiveRow; i < world.rows.length; i++) {
    const rowData = world.rows[i];
    const view = rowViews[i];

    if (rowData.type === "car" || rowData.type === "truck") {
      rowData.vehicles.forEach((v, k) => (view.items[k].position.x = v.x));
    } else if (rowData.type === "river") {
      rowData.logs.forEach((log, k) => (view.items[k].position.x = log.x));
    } else if (rowData.type === "rail") {
      view.train.position.x = rowData.train.x;
      view.train.visible = rowData.train.visible;
      let on = rowData.phase === "passing";
      if (rowData.phase === "warning")
        on = Math.floor(rowData.timer * 8) % 2 === 0;
      view.light.emissive.setHex(on ? 0xff2020 : 0x000000);
    }
  }
}

const ROTATIONS = { forward: 0, left: Math.PI / 2, right: -Math.PI / 2, backward: Math.PI };

function syncPlayer() {
  const p = world.player;
  const body = player.children[0];

  player.position.x = p.x;
  player.position.y = p.y;

  if (p.move) {
    const progress = p.moveTick / STEP_TICKS;
    body.position.z = Math.sin(progress * Math.PI) * 8;
    body.rotation.z = THREE.MathUtils.lerp(
      body.rotation.z,
      ROTATIONS[p.move],
      progress
    );
  } else {
    body.position.z = 0;
  }

  cameraRig.position.x = p.x;
  cameraRig.position.y = world.camera.y;
}

// ---------------------------------------------------------------------------
// 4. Interfaz y teclado
// ---------------------------------------------------------------------------

const scoreDOM = document.getElementById("score");
const resultDOM = document.getElementById("result-container");
const finalScoreDOM = document.getElementById("final-score");

// core.js no tiene cola de movimientos. Para que jugar sea cómodo, la tecla
// pulsada durante un salto se guarda aquí y se envía al terminarlo (solo la
// última).
let pendingMove = null;

function queueMove(direction) {
  if (world.gameOver || REPLAY || AGENT) return;
  if (world.player.move) pendingMove = direction;
  else game.requestMove(direction);
}

function startGame() {
  game.reset();
  clearMap();
  pendingMove = null;
  player.children[0].rotation.z = 0;
  accumulator = 0;
  clock.getDelta(); // Discard the time spent on the Game Over screen

  if (scoreDOM) scoreDOM.innerText = "0";
  if (resultDOM) resultDOM.style.visibility = "hidden";
  if (REPLAY) replay = { next: 0, ticksLeft: 0, done: false };
  if (AGENT) {
    agentRun = null;
    agentEnded = false;
    if (agentStarted) AGENT.newEpisode();
  }
}

// Fin de la partida: muerte, fin de la repetición o episodio del agente terminado
function isOver() {
  return world.gameOver || replay?.done || agentEnded;
}

function retry() {
  if (isOver()) startGame();
}

// ---------------------------------------------------------------------------
// 5. Repetición
// ---------------------------------------------------------------------------

let replay = null; // { next, ticksLeft, done }

// Modo agente: el paso que Python ha pedido, repartido en el tiempo real
let agentRun = null; // { ticksLeft, resolve }
let agentEnded = false;
let agentStarted = false;
let agentStatus = "";

// Mismas llamadas que game.step(): beginStep y luego sus ticks. Resuelve al terminar el paso.
function executeAgentAction(action) {
  return new Promise((resolve) => {
    const { ticks } = game.beginStep(action);
    if (ticks === 0) return resolve();
    agentRun = { ticksLeft: ticks, resolve };
  });
}

function agentTick() {
  game.tick();
  agentRun.ticksLeft--;
  if (agentRun.ticksLeft === 0 || world.gameOver) {
    const { resolve } = agentRun;
    agentRun = null;
    resolve();
  }
}

const ACTION_NAMES = ["quieto", "adelante", "atrás", "izquierda", "derecha"];

const hudDOM = REPLAY || AGENT ? document.createElement("div") : null;
if (hudDOM) {
  hudDOM.id = "replay-hud";
  Object.assign(hudDOM.style, {
    position: "absolute", top: "20px", right: "20px", padding: "8px 12px",
    background: "rgba(0,0,0,0.65)", color: "white", font: "14px/1.4 monospace",
    borderRadius: "6px", whiteSpace: "pre", pointerEvents: "none",
  });
  document.body.appendChild(hudDOM);
  document.getElementById("controls")?.style.setProperty("display", "none");
}

// Un tick de la repetición: las mismas llamadas que game.step() (beginStep y
// luego sus ticks), pero repartidas en el tiempo real para poder verlas.
function replayTick() {
  if (replay.ticksLeft === 0) {
    if (replay.next >= REPLAY.actions.length) {
      replay.done = true;
      return;
    }
    replay.ticksLeft = game.beginStep(REPLAY.actions[replay.next++]).ticks;
    if (replay.ticksLeft === 0) return;
  }
  game.tick();
  replay.ticksLeft--;
}

function updateHud() {
  if (!hudDOM) return;
  if (AGENT) {
    const { algo, level } = AGENT.ready;
    const status = world.gameOver
      ? `muerto (${world.deathReason}) · R para repetir`
      : agentEnded ? "episodio terminado · R para repetir" : agentStatus;
    hudDOM.textContent =
      `AGENTE ${algo} · ${level} · semilla ${AGENT_SEED ?? "aleatoria"}\n` +
      `paso ${world.steps} · fila ${world.player.row} · máx ${world.player.maxRow}\n${status}`;
    return;
  }
  const last = REPLAY.actions[replay.next - 1];
  const status = world.gameOver
    ? `muerto (${world.deathReason})`
    : replay.done ? "fin de la repetición (R para repetir)" : "jugando";
  hudDOM.textContent =
    `REPETICIÓN del sim · ${REPLAY.label ?? REPLAY.level ?? ""}\n` +
    `nivel ${REPLAY.level} · semilla ${REPLAY.seed} · x${SPEED}\n` +
    `paso ${world.steps}/${REPLAY.actions.length} · acción: ${last === undefined ? "-" : ACTION_NAMES[last]}\n` +
    `fila ${world.player.row} · máx ${world.player.maxRow} · ${status}` +
    (world.gameOver || replay.done ? `\n${checkAgainstPython()}` : "");
}

// La partida tiene que acabar exactamente igual que en el simulador de Python
function checkAgainstPython() {
  const exp = REPLAY.expected;
  if (!exp) return "";
  const p = world.player;
  const same =
    world.steps === exp.steps &&
    p.row === exp.row &&
    p.tile === exp.tile &&
    p.maxRow === exp.max_row &&
    world.gameOver === exp.dead &&
    world.deathReason === exp.reason;
  window.crossyRoad.replayMatchesPython = same;
  return same ? "✓ igual que en Python" : "✗ distinto de Python";
}

const buttons = ["forward", "backward", "left", "right"];
buttons.forEach((direction) =>
  document
    .getElementById(direction)
    ?.addEventListener("click", () => queueMove(direction))
);

const KEYS = {
  ArrowUp: "forward",
  ArrowDown: "backward",
  ArrowLeft: "left",
  ArrowRight: "right",
};

window.addEventListener("keydown", (event) => {
  if (KEYS[event.key]) {
    event.preventDefault(); // Avoid scrolling the page
    queueMove(KEYS[event.key]);
  } else if (
    isOver() &&
    (event.key === "Enter" || event.key === "r" || event.key === "R")
  ) {
    event.preventDefault(); // Avoid also clicking a focused Retry button
    retry();
  }
});

document.querySelector("#retry")?.addEventListener("click", retry);

// ---------------------------------------------------------------------------
// 6. Bucle: entra tiempo real, salen ticks fijos
// ---------------------------------------------------------------------------

const clock = new THREE.Clock();
let accumulator = 0;

const renderer = Renderer();

function animate() {
  // Como mucho 0,1 s por fotograma: evita saltos enormes al volver a la pestaña
  accumulator += Math.min(clock.getDelta(), 0.1) * (REPLAY ? SPEED : 1);

  while (accumulator >= DT && !world.gameOver && !replay?.done) {
    accumulator -= DT;
    if (REPLAY) {
      replayTick();
      continue;
    }
    if (AGENT) {
      // Sin paso pendiente el juego está en pausa esperando la acción
      if (agentRun) agentTick();
      else accumulator = 0;
      continue;
    }
    game.tick();
    if (!world.player.move && pendingMove) {
      game.requestMove(pendingMove);
      pendingMove = null;
    }
  }
  updateHud();

  syncRows();
  syncPlayer();
  if (scoreDOM) scoreDOM.innerText = world.player.maxRow.toString();

  if (world.gameOver && resultDOM && resultDOM.style.visibility !== "visible") {
    if (finalScoreDOM) finalScoreDOM.innerText = world.player.maxRow.toString();
    resultDOM.style.visibility = "visible";
  }

  renderer.render(scene, camera);
}

startGame();
renderer.setAnimationLoop(animate);

if (AGENT) {
  agentStarted = true;
  AGENT.play(game, executeAgentAction, {
    onEpisodeEnd: () => (agentEnded = true),
    onStatus: (status) => (agentStatus = status),
  });
}

window.addEventListener("resize", () => {
  updateCameraFrustum(camera);
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// Acceso desde la consola del navegador, para depurar o controlar el juego
window.crossyRoad = {
  config: game.config,
  game,
  world,
  get metadata() {
    return world.rows;
  },
  get position() {
    return { currentRow: world.player.row, currentTile: world.player.tile };
  },
  queueMove,
  retry,
  state: () => game.state(),
  validActions: () => game.validActions(),
  get seed() {
    return game.seed;
  },
  get maxRow() {
    return world.player.maxRow;
  },
  get gameOver() {
    return world.gameOver;
  },
  get deathReason() {
    return world.deathReason;
  },
  get speedMultiplier() {
    return game.speedMultiplier();
  },
};

// Límites del tablero, para consultarlos desde la consola
window.crossyRoad.board = { MIN_TILE, MAX_TILE, TILE_SIZE };
