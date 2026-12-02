# Crossy Road

Juego en el navegador creado con JavaScript y Three.js.

## Código original

Este proyecto parte del [código original de Hunor Marton en CodePen](https://codepen.io/HunorMarton/pen/JwWLJo).

## Requisitos

- Python 3.
- Un navegador moderno y conexión a Internet para cargar Three.js y la fuente.

## Encender el servidor

Abre una Terminal dentro de esta carpeta (`game`) y ejecuta:

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

[https://hunormarton.com/](https://hunormarton.com/).
Deja la Terminal abierta y entra en [http://127.0.0.1:8000](http://127.0.0.1:8000).

Abre el juego desde esa dirección; abrir `index.html` con doble clic puede impedir que cargue el JavaScript.

## Jugar

Usa las flechas del teclado o los botones de la pantalla para moverte. Al perder, la partida se congela. Pulsa **Retry**, **Enter** o **R** para volver a empezar.

La puntuación es la fila más lejana alcanzada, así que no baja al retroceder.

## Parámetros

Por defecto el juego es el **baseline**: solo hierba, carreteras, coches y camiones. Cada mecánica extra se activa por separado añadiendo parámetros a la URL. Los valores por defecto están en `DEFAULT_CONFIG`, al principio de `script.js`. Los booleanos admiten `1/0/true/false` y los rangos se escriben `min,max`.

### Niveles de dificultad

`?difficulty=` admite un número del 1 al 5 o su nombre. Cada nivel fija varios de los parámetros de la tabla siguiente. Cualquier parámetro que se añada además en la URL tiene prioridad sobre el nivel, por ejemplo `?difficulty=4&trains=0`. Sin `difficulty`, se juega el baseline.

| Nivel | Valor | Qué activa |
|---|---|---|
| Muy fácil | `1` / `muy-facil` | Solo coches y camiones, al 60 % de velocidad. |
| Fácil | `2` / `facil` | Vehículos al 80 % y algunas vías de tren con aviso largo (1,5 s). |
| Medio | `3` / `medio` | Velocidad normal, trenes, ríos con troncos largos (3-4) y aceleración suave (+1 %/fila, máx. ×1,5). |
| Difícil | `4` / `dificil` | Vehículos al 110 %, cámara que avanza (0,5 filas/s), más trenes y ríos, troncos cortos y aceleración (+2 %/fila, máx. ×2). |
| Muy difícil | `5` / `muy-dificil` | Vehículos al 125 %, cámara rápida (0,8 filas/s) y menos margen, aviso de tren corto (0,7 s), troncos cortos y rápidos y aceleración (+3 %/fila, máx. ×2,5). |

Los valores exactos están en `DIFFICULTY_LEVELS`, en `script.js`.

### Todos los parámetros

| Parámetro | Por defecto | Descripción |
|---|---|---|
| `difficulty` | — | Nivel de dificultad (1-5); ver arriba. |
| `seed` | — | Semilla del mapa: el mismo número genera siempre el mismo mapa, también al pulsar Retry. |
| `vehicleSpeedScale` | `1` | Factor de velocidad de coches y camiones. |
| `cameraScroll` | `0` | La cámara avanza sola. Si te quedas atrás, mueres. Si vas más rápido que ella, te sigue. |
| `cameraSpeed` | `0.6` | Velocidad de la cámara, en filas por segundo. |
| `cameraGrace` | `2` | Segundos antes de que la cámara empiece a moverse. |
| `cameraDeathRows` | `5` | Filas por detrás del centro de la cámara a partir de las que mueres. |
| `speedup` | `0` | Todo acelera según la fila máxima alcanzada: coches, camiones, troncos, trenes y cámara. |
| `speedupPerRow` | `0.02` | Incremento del multiplicador por fila (0.02 = +2 %). |
| `speedupMax` | `2` | Multiplicador máximo. |
| `trains` | `0` | Añade vías de tren. Un semáforo parpadea antes de que pase el tren. |
| `trainProbability` | `0.15` | Probabilidad de que una fila nueva sea una vía. |
| `trainWarning` | `1` | Segundos de aviso antes del tren. |
| `trainSpeed` | `900` | Velocidad del tren (píxeles/s). |
| `trainInterval` | `3,7` | Segundos entre trenes (rango aleatorio). |
| `water` | `0` | Añade ríos con troncos. Caer al agua mata, el tronco te arrastra y si te saca por el borde mueres. |
| `waterProbability` | `0.2` | Probabilidad de que una fila nueva sea un río. |
| `logLength` | `2,4` | Longitud de los troncos en casillas (rango). |
| `logSpeed` | `60,90,120` | Velocidades posibles de los troncos (píxeles/s). |

Ejemplos:

- Baseline: <http://127.0.0.1:8000/>
- Nivel medio: <http://127.0.0.1:8000/?difficulty=3>
- Muy difícil con mapa fijo: <http://127.0.0.1:8000/?difficulty=muy-dificil&seed=42>
- Solo cámara que avanza: <http://127.0.0.1:8000/?cameraScroll=1>
- Todo activado con mapa fijo: <http://127.0.0.1:8000/?cameraScroll=1&speedup=1&trains=1&water=1&seed=42>

Para depurar o controlar el juego desde la consola del navegador existe `window.crossyRoad`. Expone `config`, `metadata`, `position`, `maxRow`, `gameOver`, `deathReason`, `speedMultiplier`, `seed`, `queueMove(dir)` y `retry()`, y además `game` (la API de `core.js`), `world` (el estado completo), `state()` (el estado crudo C2) y `validActions()`.

## Apagar el servidor

Pulsa **Ctrl + C** en la Terminal donde lo encendiste. Para volver a jugar, ejecuta de nuevo el comando anterior.

## Archivos

- `index.html`: estructura de la página.
- `style.css`: estilos.
- `core.js`: lógica del juego, sin Three.js ni DOM. Se ejecuta igual en el navegador y en Node.
- `render.js`: gráficos (Three.js), teclado y bucle de animación. Dibuja el estado de `core.js`.
- `package.json`: solo marca la carpeta como módulo ES para que Node pueda importar `core.js`.

## Juego determinista (fase 0)

`script.js` se dividió en `core.js` y `render.js` para que una partida dependa solo de la configuración, la semilla y los movimientos. Así se puede entrenar con el port a Python (`sim/`) y comprobar con los tests de paridad que se comporta igual que el juego. Para ello el juego cambia ligeramente respecto al original:

| Antes | Ahora | Efecto al jugar |
|---|---|---|
| El tiempo de cada fotograma venía del reloj real. | Paso fijo de 1/60 s. `render.js` acumula el tiempo real y ejecuta tantos pasos fijos como quepan. | Ninguno apreciable. |
| Un salto duraba 0,2 s medidos con el reloj. | Un salto dura exactamente 12 pasos (contados con un entero). | Ninguno. |
| Cola de movimientos ilimitada. | `core.js` admite un solo movimiento a la vez. `render.js` guarda la última tecla pulsada durante un salto y la envía al terminarlo. | Pulsar varias teclas muy rápido ya no encadena más de dos saltos. |
| Colisiones con cajas calculadas a partir de las mallas 3D (cambiaban un poco al girar el pollo). | Cajas explícitas: jugador 15 × 15, coche 60 × 33, camión 100 × 35, tren 264 × 34 px. | Choques un poco más previsibles durante los giros. |
| Los tiempos entre trenes usaban `Math.random` sin semilla. | Usan un segundo generador mulberry32 con semilla derivada de la del mapa. | Con `?seed=` también se repiten los trenes. |
| Sin `?seed`, la partida no se podía repetir. | Sin `?seed` se elige una semilla al azar y se puede leer en `crossyRoad.seed`. | Ninguno. |

El mapa que genera cada semilla no cambia: se consumen los mismos números aleatorios en el mismo orden (incluidos los colores y la altura de los árboles).

Para usar el juego desde código (como hacen el arnés de Node y el futuro adaptador):

```js
import { createGame } from "./core.js";
const game = createGame({ vehicleSpeedScale: 0.6 }, 42);  // configuración, semilla
const events = game.step(1);   // 0 quieto, 1 adelante, 2 atrás, 3 izquierda, 4 derecha
game.state();                  // estado crudo (contrato C2)
game.validActions();           // [true, ...] máscara de acciones válidas
```
