/*

Learn how to code this watch step by step on YouTube:

https://youtu.be/vNr3_hQ3Bws

or on:

https://javascriptgametutorials.com/

*/


import * as THREE from "https://esm.sh/three";

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------
// Every extra mechanic is OFF by default so the baseline stays simple.
// Any value can be overridden from the URL, e.g.
//   index.html?cameraScroll=1&speedup=1&trains=1&water=1&seed=42
// Booleans accept 1/0/true/false, ranges are written as "min,max".

const DEFAULT_CONFIG = {
  // Reproducible maps (null = random every game)
  seed: null,

  // Speed factor for cars and trucks
  vehicleSpeedScale: 1,

  // Camera that keeps moving forward; falling behind it kills you
  cameraScroll: false,
  cameraSpeed: 0.6, // rows per second
  cameraGrace: 2, // seconds before the camera starts moving
  cameraDeathRows: 5, // rows behind the camera centre that kill you

  // Everything gets faster the further you go
  speedup: false,
  speedupPerRow: 0.02, // +2% per row reached
  speedupMax: 2, // speed multiplier cap

  // Railway rows with a warning light before each train
  trains: false,
  trainProbability: 0.15, // chance of a new row being a railway
  trainWarning: 1, // seconds the light blinks before the train
  trainSpeed: 900, // pixels per second
  trainInterval: [3, 7], // seconds between trains

  // River rows with floating logs
  water: false,
  waterProbability: 0.2, // chance of a new row being a river
  logLength: [2, 4], // tiles
  logSpeed: [60, 90, 120], // possible speeds, pixels per second
};

// Difficulty levels: ?difficulty=1..5 (or its name). Each one only overrides
// some values of DEFAULT_CONFIG, and any other URL parameter still wins over
// the level, e.g. ?difficulty=4&trains=0. Without ?difficulty the game is
// the baseline.
const DIFFICULTY_LEVELS = [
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

function findDifficulty(raw) {
  if (!raw) return null;
  const value = raw
    .trim()
    .toLowerCase()
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "") // "difícil" -> "dificil"
    .replace(/[\s_]+/g, "-");
  const index = Number(value);
  if (Number.isInteger(index) && index >= 1 && index <= DIFFICULTY_LEVELS.length)
    return DIFFICULTY_LEVELS[index - 1];
  return DIFFICULTY_LEVELS.find((level) => level.name === value) ?? null;
}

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

const CONFIG = loadConfig();

// ---------------------------------------------------------------------------
// Random numbers (seedable)
// ---------------------------------------------------------------------------

let rand = Math.random;

function seedRandom() {
  if (CONFIG.seed === null) {
    rand = Math.random;
    return;
  }

  // mulberry32
  let state = CONFIG.seed >>> 0;
  rand = () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randInt(min, max) {
  return min + Math.floor(rand() * (max - min + 1));
}

function randomElement(array) {
  return array[Math.floor(rand() * array.length)];
}

function randomBetween([min, max], random = rand) {
  return min + random() * (max - min);
}

// ---------------------------------------------------------------------------
// Board
// ---------------------------------------------------------------------------

const minTileIndex = -8;
const maxTileIndex = 8;
const tilesPerRow = maxTileIndex - minTileIndex + 1;
const tileSize = 42;

// Rows further than this behind the best row are removed from the scene
const rowsKeptBehind = 20;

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

export const truckFrontTexture = Texture(30, 30, [
  { x: 5, y: 0, w: 10, h: 30 },
]);
export const truckRightSideTexture = Texture(25, 30, [
  { x: 15, y: 5, w: 10, h: 10 },
]);
export const truckLeftSideTexture = Texture(25, 30, [
  { x: 15, y: 15, w: 10, h: 10 },
]);


function Car(initialTileIndex, direction, color) {
  const car = new THREE.Group();
  car.position.x = initialTileIndex * tileSize;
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

  const frontWheel = Wheel(18);
  car.add(frontWheel);

  const backWheel = Wheel(-18);
  car.add(backWheel);

  return car;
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
  grass.position.y = rowIndex * tileSize;

  const createSection = (color) =>
    new THREE.Mesh(
      new THREE.BoxGeometry(tilesPerRow * tileSize, tileSize, 3),
      new THREE.MeshLambertMaterial({ color })
    );

  const middle = createSection(0xbaf455);
  middle.receiveShadow = true;
  grass.add(middle);

  const left = createSection(0x99c846);
  left.position.x = -tilesPerRow * tileSize;
  grass.add(left);

  const right = createSection(0x99c846);
  right.position.x = tilesPerRow * tileSize;
  grass.add(right);

  return grass;
}

// Flat row made of a playable middle section and two darker side sections
function FlatRow(rowIndex, middleColor, sideColor, z = 0) {
  const row = new THREE.Group();
  row.position.y = rowIndex * tileSize;

  const createSection = (color) => {
    const section = new THREE.Mesh(
      new THREE.PlaneGeometry(tilesPerRow * tileSize, tileSize),
      new THREE.MeshLambertMaterial({ color })
    );
    section.position.z = z;
    return section;
  };

  const middle = createSection(middleColor);
  middle.receiveShadow = true;
  row.add(middle);

  const left = createSection(sideColor);
  left.position.x = -tilesPerRow * tileSize;
  row.add(left);

  const right = createSection(sideColor);
  right.position.x = tilesPerRow * tileSize;
  row.add(right);

  return row;
}

const metadata = [];

const map = new THREE.Group();

// Index of the first row in metadata that is still in the scene
let firstActiveRow = 0;

function initializeMap() {
  // Remove all rows
  metadata.length = 0;
  firstActiveRow = 0;
  map.children.forEach(disposeObject);
  map.remove(...map.children);

  // Add new rows
  for (let rowIndex = 0; rowIndex > -10; rowIndex--) {
    const grass = Grass(rowIndex);
    map.add(grass);
  }
  addRows();
}

function addRows() {
  const newMetadata = generateRows(20);

  const startIndex = metadata.length;
  metadata.push(...newMetadata);

  newMetadata.forEach((rowData, index) => {
    const rowIndex = startIndex + index + 1;
    let row;

    if (rowData.type === "forest") {
      row = Grass(rowIndex);

      rowData.trees.forEach(({ tileIndex, height }) => {
        const three = Tree(tileIndex, height);
        row.add(three);
      });
    }

    if (rowData.type === "car") {
      row = Road(rowIndex);

      rowData.vehicles.forEach((vehicle) => {
        const car = Car(
          vehicle.initialTileIndex,
          rowData.direction,
          vehicle.color
        );
        vehicle.ref = car;
        row.add(car);
      });
    }

    if (rowData.type === "truck") {
      row = Road(rowIndex);

      rowData.vehicles.forEach((vehicle) => {
        const truck = Truck(
          vehicle.initialTileIndex,
          rowData.direction,
          vehicle.color
        );
        vehicle.ref = truck;
        row.add(truck);
      });
    }

    if (rowData.type === "rail") {
      const rail = Rail(rowIndex);
      row = rail.row;
      rowData.light = rail.lightMaterial;

      const train = Train(rowData.direction);
      train.visible = false;
      train.position.x = trainStartX(rowData.direction);
      rowData.train = train;
      row.add(train);
    }

    if (rowData.type === "river") {
      row = Water(rowIndex);

      rowData.logs.forEach((log) => {
        const ref = Log(log.length);
        ref.position.x = (log.startTile + (log.length - 1) / 2) * tileSize;
        log.ref = ref;
        row.add(ref);
      });
    }

    rowData.mesh = row;
    map.add(row);
  });
}

// Remove rows that are far behind the player to keep memory bounded
function cleanupRows() {
  const keepFrom = maxRow - rowsKeptBehind; // rowIndex, metadata index + 1
  while (firstActiveRow < metadata.length && firstActiveRow + 1 < keepFrom) {
    const rowData = metadata[firstActiveRow];
    if (rowData.mesh) {
      map.remove(rowData.mesh);
      disposeObject(rowData.mesh);
    }
    rowData.removed = true;
    firstActiveRow++;
  }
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

const player = Player();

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

const position = {
  currentRow: 0,
  currentTile: 0,
};

const movesQueue = [];

// Best row reached in this game (the score)
let maxRow = 0;

// Where the current step started (the player may be off-grid on a log)
const stepStart = { x: 0, y: 0 };

// Log the player is standing on, if any: { row, log }
let ridingLog = null;

let gameOver = false;
let lastDeathReason = null;

function initializePlayer() {
  // Initialize the Three.js player object
  player.position.x = 0;
  player.position.y = 0;
  player.children[0].position.z = 0;
  player.children[0].rotation.z = 0;

  // Initialize metadata
  position.currentRow = 0;
  position.currentTile = 0;
  maxRow = 0;
  ridingLog = null;

  // Clear the moves queue and any step in progress
  movesQueue.length = 0;
  moveClock.stop();
}

function queueMove(direction) {
  if (gameOver) return;

  const isValidMove = endsUpInValidPosition(
    {
      rowIndex: position.currentRow,
      tileIndex: position.currentTile,
    },
    [...movesQueue, direction]
  );

  if (!isValidMove) return;

  movesQueue.push(direction);
}

function stepCompleted() {
  const direction = movesQueue.shift();

  if (direction === "forward") position.currentRow += 1;
  if (direction === "backward") position.currentRow -= 1;
  // The player always lands on a tile centre (see setPosition)
  position.currentTile = Math.round(player.position.x / tileSize);

  maxRow = Math.max(maxRow, position.currentRow);

  // Add new rows if the player is running out of them
  if (position.currentRow > metadata.length - 10) addRows();

  if (scoreDOM) scoreDOM.innerText = maxRow.toString();

  // Landing on a river row: either on a log or in the water
  const row = metadata[position.currentRow - 1];
  if (row && row.type === "river") {
    const log = findLogUnder(row, player.position.x);
    if (!log) {
      endGame("water");
      return;
    }
    player.position.x = snapToLog(log, player.position.x);
    position.currentTile = Math.round(player.position.x / tileSize);
    ridingLog = { row, log };
  }
}

function endGame(reason) {
  if (gameOver) return;
  gameOver = true;
  lastDeathReason = reason;
  movesQueue.length = 0;
  moveClock.stop();

  if (finalScoreDOM) finalScoreDOM.innerText = maxRow.toString();
  if (resultDOM) resultDOM.style.visibility = "visible";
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

function Road(rowIndex) {
  return FlatRow(rowIndex, 0x454a59, 0x393d49);
}

function Rail(rowIndex) {
  const row = FlatRow(rowIndex, 0x7a6a58, 0x5f5245);

  // Two metal rails along the whole row
  [-9, 9].forEach((y) => {
    const rail = new THREE.Mesh(
      new THREE.BoxGeometry(tilesPerRow * tileSize * 3, 3, 3),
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
    const x = (tile + 0.5) * tileSize;
    const y = -tileSize / 2 + 3;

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

const trainCarLength = 84;
const trainCarGap = 6;
const trainCars = 3;
const trainLength = trainCars * (trainCarLength + trainCarGap);

// The train is built from its front (x = 0) backwards along -x
function Train(direction) {
  const train = new THREE.Group();
  if (!direction) train.rotation.z = Math.PI;

  for (let i = 0; i < trainCars; i++) {
    const centerX = -trainCarLength / 2 - i * (trainCarLength + trainCarGap);
    const color = i === 0 ? 0xd64541 : 0x3d6fb6;

    const body = new THREE.Mesh(
      new THREE.BoxGeometry(trainCarLength, 34, 32),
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

function trainStartX(direction) {
  return direction
    ? (minTileIndex - 3) * tileSize
    : (maxTileIndex + 3) * tileSize;
}

function trainHasLeft(rowData) {
  const x = rowData.train.position.x;
  return rowData.direction
    ? x > (maxTileIndex + 3) * tileSize + trainLength
    : x < (minTileIndex - 3) * tileSize - trainLength;
}

function Water(rowIndex) {
  return FlatRow(rowIndex, 0x4fa4e8, 0x3b86c4, -3);
}

function Log(length) {
  const log = new THREE.Group();

  const body = new THREE.Mesh(
    new THREE.BoxGeometry(length * tileSize - 6, tileSize * 0.7, 8),
    new THREE.MeshLambertMaterial({ color: 0x8b5a2b, flatShading: true })
  );
  body.position.z = -2;
  body.castShadow = true;
  body.receiveShadow = true;
  log.add(body);

  return log;
}

function findLogUnder(row, x) {
  return row.logs.find(
    (log) => Math.abs(x - log.ref.position.x) <= (log.length * tileSize) / 2
  );
}

// Snap x to the closest tile centre of the log
function snapToLog(log, x) {
  const firstTileX = log.ref.position.x - ((log.length - 1) * tileSize) / 2;
  const tile = THREE.MathUtils.clamp(
    Math.round((x - firstTileX) / tileSize),
    0,
    log.length - 1
  );
  return firstTileX + tile * tileSize;
}

function Tree(tileIndex, height) {
  const tree = new THREE.Group();
  tree.position.x = tileIndex * tileSize;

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

function Truck(initialTileIndex, direction, color) {
  const truck = new THREE.Group();
  truck.position.x = initialTileIndex * tileSize;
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

  const frontWheel = Wheel(37);
  truck.add(frontWheel);

  const middleWheel = Wheel(5);
  truck.add(middleWheel);

  const backWheel = Wheel(-35);
  truck.add(backWheel);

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

function calculateFinalPosition(currentPosition, moves) {
  return moves.reduce((position, direction) => {
    if (direction === "forward")
      return {
        rowIndex: position.rowIndex + 1,
        tileIndex: position.tileIndex,
      };
    if (direction === "backward")
      return {
        rowIndex: position.rowIndex - 1,
        tileIndex: position.tileIndex,
      };
    if (direction === "left")
      return {
        rowIndex: position.rowIndex,
        tileIndex: position.tileIndex - 1,
      };
    if (direction === "right")
      return {
        rowIndex: position.rowIndex,
        tileIndex: position.tileIndex + 1,
      };
    return position;
  }, currentPosition);
}

function endsUpInValidPosition(currentPosition, moves) {
  // Calculate where the player would end up after the move
  const finalPosition = calculateFinalPosition(currentPosition, moves);

  // Detect if we hit the edge of the board
  if (
    finalPosition.rowIndex === -1 ||
    finalPosition.tileIndex === minTileIndex - 1 ||
    finalPosition.tileIndex === maxTileIndex + 1
  ) {
    // Invalid move, ignore move command
    return false;
  }

  const finalRow = metadata[finalPosition.rowIndex - 1];

  // Rows far behind have been removed from the scene
  if (finalRow && finalRow.removed) return false;

  // Detect if we hit a tree
  if (
    finalRow &&
    finalRow.type === "forest" &&
    finalRow.trees.some((tree) => tree.tileIndex === finalPosition.tileIndex)
  ) {
    // Invalid move, ignore move command
    return false;
  }

  return true;
}

function generateRows(amount) {
  const rows = [];
  for (let i = 0; i < amount; i++) {
    const rowData = generateRow();
    rows.push(rowData);
  }
  return rows;
}

function generateRow() {
  // Optional row types only consume random numbers when enabled, so the
  // baseline generates exactly the same maps as before.
  if (CONFIG.water && rand() < CONFIG.waterProbability)
    return generateRiverMetadata();
  if (CONFIG.trains && rand() < CONFIG.trainProbability)
    return generateRailMetadata();

  const type = randomElement(["car", "truck", "forest"]);
  if (type === "car") return generateCarLaneMetadata();
  if (type === "truck") return generateTruckLaneMetadata();
  return generateForesMetadata();
}

function generateForesMetadata() {
  const occupiedTiles = new Set();
  const trees = Array.from({ length: 4 }, () => {
    let tileIndex;
    do {
      tileIndex = randInt(minTileIndex, maxTileIndex);
    } while (occupiedTiles.has(tileIndex));
    occupiedTiles.add(tileIndex);

    const height = randomElement([20, 45, 60]);

    return { tileIndex, height };
  });

  return { type: "forest", trees };
}

function generateCarLaneMetadata() {
  const direction = randomElement([true, false]);
  const speed = randomElement([125, 156, 188]);

  const occupiedTiles = new Set();

  const vehicles = Array.from({ length: 3 }, () => {
    let initialTileIndex;
    do {
      initialTileIndex = randInt(minTileIndex, maxTileIndex);
    } while (occupiedTiles.has(initialTileIndex));
    occupiedTiles.add(initialTileIndex - 1);
    occupiedTiles.add(initialTileIndex);
    occupiedTiles.add(initialTileIndex + 1);

    const color = randomElement([0xa52523, 0xbdb638, 0x78b14b]);

    return { initialTileIndex, color };
  });

  return { type: "car", direction, speed, vehicles };
}

function generateTruckLaneMetadata() {
  const direction = randomElement([true, false]);
  const speed = randomElement([125, 156, 188]);

  const occupiedTiles = new Set();

  const vehicles = Array.from({ length: 2 }, () => {
    let initialTileIndex;
    do {
      initialTileIndex = randInt(minTileIndex, maxTileIndex);
    } while (occupiedTiles.has(initialTileIndex));
    occupiedTiles.add(initialTileIndex - 2);
    occupiedTiles.add(initialTileIndex - 1);
    occupiedTiles.add(initialTileIndex);
    occupiedTiles.add(initialTileIndex + 1);
    occupiedTiles.add(initialTileIndex + 2);

    const color = randomElement([0xa52523, 0xbdb638, 0x78b14b]);

    return { initialTileIndex, color };
  });

  return { type: "truck", direction, speed, vehicles };
}

function generateRailMetadata() {
  return {
    type: "rail",
    direction: randomElement([true, false]),
    phase: "idle",
    timer: randomBetween(CONFIG.trainInterval),
  };
}

function generateRiverMetadata() {
  const direction = randomElement([true, false]);
  const speed = randomElement(CONFIG.logSpeed);
  const [minLength, maxLength] = CONFIG.logLength;

  // Tiles taken by a log, plus a one-tile gap around it
  const occupiedTiles = new Set();
  const logs = [];
  const count = randInt(2, 3);

  for (let i = 0; i < count; i++) {
    const length = randInt(minLength, maxLength);
    for (let attempt = 0; attempt < 30; attempt++) {
      const startTile = randInt(minTileIndex, maxTileIndex - length + 1);
      let free = true;
      for (let tile = startTile - 1; tile <= startTile + length; tile++) {
        if (occupiedTiles.has(tile)) free = false;
      }
      if (!free) continue;

      for (let tile = startTile; tile < startTile + length; tile++) {
        occupiedTiles.add(tile);
      }
      logs.push({ startTile, length });
      break;
    }
  }

  return { type: "river", direction, speed, logs };
}

// Global speed multiplier (difficulty)
function speedMultiplier() {
  if (!CONFIG.speedup) return 1;
  return Math.min(CONFIG.speedupMax, 1 + CONFIG.speedupPerRow * maxRow);
}

const moveClock = new THREE.Clock(false);

function animatePlayer() {
  if (!movesQueue.length) return;

  if (!moveClock.running) {
    moveClock.start();
    // Leaving whatever log we were standing on
    ridingLog = null;
    stepStart.x = player.position.x;
    stepStart.y = position.currentRow * tileSize;
  }

  const stepTime = 0.2; // Seconds it takes to take a step
  const progress = Math.min(1, moveClock.getElapsedTime() / stepTime);

  setPosition(progress);
  setRotation(progress);

  // Once a step has ended
  if (progress >= 1) {
    stepCompleted();
    moveClock.stop();
  }
}

function setPosition(progress) {
  const startX = stepStart.x;
  const startY = stepStart.y;
  // Always land on a tile centre, even when jumping off a moving log
  let endX = Math.round(startX / tileSize) * tileSize;
  let endY = startY;

  if (movesQueue[0] === "left") endX -= tileSize;
  if (movesQueue[0] === "right") endX += tileSize;
  if (movesQueue[0] === "forward") endY += tileSize;
  if (movesQueue[0] === "backward") endY -= tileSize;

  player.position.x = THREE.MathUtils.lerp(startX, endX, progress);
  player.position.y = THREE.MathUtils.lerp(startY, endY, progress);
  player.children[0].position.z = Math.sin(progress * Math.PI) * 8;
}

function setRotation(progress) {
  let endRotation = 0;
  if (movesQueue[0] == "forward") endRotation = 0;
  if (movesQueue[0] == "left") endRotation = Math.PI / 2;
  if (movesQueue[0] == "right") endRotation = -Math.PI / 2;
  if (movesQueue[0] == "backward") endRotation = Math.PI;

  player.children[0].rotation.z = THREE.MathUtils.lerp(
    player.children[0].rotation.z,
    endRotation,
    progress
  );
}

const clock = new THREE.Clock();

function forEachActiveRow(callback) {
  for (let i = firstActiveRow; i < metadata.length; i++) {
    callback(metadata[i]);
  }
}

function animateVehicles(delta) {
  const beginningOfRow = (minTileIndex - 2) * tileSize;
  const endOfRow = (maxTileIndex + 2) * tileSize;
  const multiplier = speedMultiplier();

  // Animate cars, trucks and logs
  forEachActiveRow((rowData) => {
    let items;
    let scale = 1;
    if (rowData.type === "car" || rowData.type === "truck") {
      items = rowData.vehicles;
      scale = CONFIG.vehicleSpeedScale;
    } else if (rowData.type === "river") items = rowData.logs;
    else return;

    const distance = rowData.speed * scale * multiplier * delta;

    items.forEach(({ ref }) => {
      if (!ref) throw Error("Vehicle reference is missing");

      if (rowData.direction) {
        ref.position.x =
          ref.position.x > endOfRow ? beginningOfRow : ref.position.x + distance;
      } else {
        ref.position.x =
          ref.position.x < beginningOfRow ? endOfRow : ref.position.x - distance;
      }
    });
  });
}

function animateTrains(delta) {
  const multiplier = speedMultiplier();

  forEachActiveRow((rowData) => {
    if (rowData.type !== "rail") return;

    rowData.timer -= delta;

    if (rowData.phase === "idle" && rowData.timer <= 0) {
      rowData.phase = "warning";
      rowData.timer = CONFIG.trainWarning;
    }

    if (rowData.phase === "warning") {
      const on = Math.floor(rowData.timer * 8) % 2 === 0;
      rowData.light.emissive.setHex(on ? 0xff2020 : 0x000000);

      if (rowData.timer <= 0) {
        rowData.phase = "passing";
        rowData.light.emissive.setHex(0xff2020);
        rowData.train.position.x = trainStartX(rowData.direction);
        rowData.train.visible = true;
      }
    }

    if (rowData.phase === "passing") {
      const distance = CONFIG.trainSpeed * multiplier * delta;
      rowData.train.position.x += rowData.direction ? distance : -distance;

      if (trainHasLeft(rowData)) {
        rowData.phase = "idle";
        rowData.train.visible = false;
        rowData.light.emissive.setHex(0x000000);
        // Runtime timings use Math.random so they never shift the seeded map
        rowData.timer = randomBetween(CONFIG.trainInterval, Math.random) / multiplier;
      }
    }
  });
}

// Move the player together with the log it is standing on
function rideLog(delta) {
  if (!ridingLog || movesQueue.length) return;

  const { row } = ridingLog;
  const distance = row.speed * speedMultiplier() * delta;
  player.position.x += row.direction ? distance : -distance;
  position.currentTile = Math.round(player.position.x / tileSize);

  if (
    position.currentTile < minTileIndex ||
    position.currentTile > maxTileIndex
  ) {
    endGame("edge");
  }
}

const cameraRig = new THREE.Group();
let gameTime = 0;

function updateCamera(delta) {
  cameraRig.position.x = player.position.x;

  if (!CONFIG.cameraScroll) {
    cameraRig.position.y = player.position.y;
    return;
  }

  gameTime += delta;

  // Keep moving forward on its own
  if (gameTime > CONFIG.cameraGrace) {
    cameraRig.position.y +=
      CONFIG.cameraSpeed * tileSize * speedMultiplier() * delta;
  }

  // Catch up smoothly if the player gets ahead of the centre
  if (player.position.y > cameraRig.position.y) {
    cameraRig.position.y +=
      (player.position.y - cameraRig.position.y) * Math.min(1, delta * 4);
  }

  // Falling too far behind the camera kills the player
  if (
    player.position.y <
    cameraRig.position.y - CONFIG.cameraDeathRows * tileSize
  ) {
    endGame("camera");
  }
}

document
  .getElementById("forward")
  ?.addEventListener("click", () => queueMove("forward"));

document
  .getElementById("backward")
  ?.addEventListener("click", () => queueMove("backward"));

document
  .getElementById("left")
  ?.addEventListener("click", () => queueMove("left"));

document
  .getElementById("right")
  ?.addEventListener("click", () => queueMove("right"));

window.addEventListener("keydown", (event) => {
  if (event.key === "ArrowUp") {
    event.preventDefault(); // Avoid scrolling the page
    queueMove("forward");
  } else if (event.key === "ArrowDown") {
    event.preventDefault(); // Avoid scrolling the page
    queueMove("backward");
  } else if (event.key === "ArrowLeft") {
    event.preventDefault(); // Avoid scrolling the page
    queueMove("left");
  } else if (event.key === "ArrowRight") {
    event.preventDefault(); // Avoid scrolling the page
    queueMove("right");
  } else if (
    gameOver &&
    (event.key === "Enter" || event.key === "r" || event.key === "R")
  ) {
    event.preventDefault(); // Avoid also clicking a focused Retry button
    retry();
  }
});

function rowsToCheck() {
  const rows = [position.currentRow];
  // While jumping, the player also overlaps the destination row
  if (movesQueue[0] === "forward") rows.push(position.currentRow + 1);
  if (movesQueue[0] === "backward") rows.push(position.currentRow - 1);
  return rows;
}

function hitTest() {
  const playerBoundingBox = new THREE.Box3();
  playerBoundingBox.setFromObject(player);

  const hits = (object) =>
    playerBoundingBox.intersectsBox(new THREE.Box3().setFromObject(object));

  for (const rowIndex of rowsToCheck()) {
    const row = metadata[rowIndex - 1];
    if (!row || row.removed) continue;

    if (row.type === "car" || row.type === "truck") {
      for (const { ref } of row.vehicles) {
        if (!ref) throw Error("Vehicle reference is missing");
        if (hits(ref)) return endGame(row.type);
      }
    }

    if (row.type === "rail" && row.phase === "passing" && hits(row.train)) {
      return endGame("train");
    }
  }
}

const scene = new THREE.Scene();
scene.add(player);
scene.add(map);

const ambientLight = new THREE.AmbientLight();
scene.add(ambientLight);

const dirLight = DirectionalLight();
dirLight.target = player;
player.add(dirLight);

const camera = Camera();
cameraRig.add(camera);
scene.add(cameraRig);

const scoreDOM = document.getElementById("score");
const resultDOM = document.getElementById("result-container");
const finalScoreDOM = document.getElementById("final-score");

initializeGame();

function retry() {
  if (gameOver) initializeGame();
}

document.querySelector("#retry")?.addEventListener("click", retry);

function initializeGame() {
  seedRandom();
  initializePlayer();
  initializeMap();

  gameOver = false;
  lastDeathReason = null;
  gameTime = 0;
  clock.getDelta(); // Discard the time spent on the Game Over screen
  cameraRig.position.set(0, 0, 0);

  // Initialize UI
  if (scoreDOM) scoreDOM.innerText = "0";
  if (resultDOM) resultDOM.style.visibility = "hidden";
}

const renderer = Renderer();
renderer.setAnimationLoop(animate);

window.addEventListener("resize", () => {
  updateCameraFrustum(camera);
  renderer.setSize(window.innerWidth, window.innerHeight);
});

function animate() {
  // Avoid huge jumps after the tab was in the background
  const delta = Math.min(clock.getDelta(), 0.1);

  if (!gameOver) {
    animateVehicles(delta);
    animateTrains(delta);
    animatePlayer();
    rideLog(delta);
    updateCamera(delta);
    hitTest();
    cleanupRows();
  }

  renderer.render(scene, camera);
}

// Read-only hooks for debugging and for driving the game from scripts
window.crossyRoad = {
  config: CONFIG,
  metadata,
  position,
  queueMove,
  retry,
  get maxRow() {
    return maxRow;
  },
  get gameOver() {
    return gameOver;
  },
  get deathReason() {
    return lastDeathReason;
  },
  get speedMultiplier() {
    return speedMultiplier();
  },
};
