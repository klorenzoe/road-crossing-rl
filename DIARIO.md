# Diario del proyecto

Una entrada por iteración: hipótesis antes de lanzar, resultado e interpretación (sección 9 del diseño).

---

## 2026-12-02 · Fase 0: port a Python y paridad

**Objetivo.** Tener el juego en Python, sin gráficos y determinista, y demostrar que se comporta igual que el juego JS (subtareas F0.1–F0.4).

**Hipótesis.** Si `core.js` y `sim/` hacen las mismas operaciones en coma flotante en el mismo orden, con paso de tiempo fijo y el mismo generador con semilla, las trazas deberían coincidir **bit a bit**, no solo con tolerancia.

**Qué se hizo.**
- F0.1: `script.js` se divide en `core.js` (lógica pura) y `render.js` (Three.js). Paso fijo de 1/60 s, salto de 12 pasos contados con un entero, un solo movimiento a la vez, hitboxes AABB explícitas y trenes con un segundo generador con semilla.
- F0.2: `sim/` es el port en Python, con los vehículos en arrays de numpy.
- F0.3: `tools/node_trace.mjs` produce las trazas de referencia (C6).
- F0.4: `tests/parity/` con pytest y `make parity`.

**Resultado.**
- 32 tests en verde. Las 9.069 líneas de traza comparadas son idénticas bit a bit, incluidos todos los decimales.
- Batería: mulberry32 (8 semillas × 1.000 valores), 100 mapas × 200 filas, 240 trayectorias (v0–v3; 50 aleatorias y 10 largas por nivel; la más larga pasa de la fila 40) y 9 casos límite dirigidos.
- Velocidad: unos 18.000–20.000 pasos/s por proceso, tanto con episodios cortos como con partidas largas. El objetivo era 5.000.
- El juego sigue funcionando en el navegador. Se comprobó en Chrome headless con el baseline y con `?difficulty=5`: teclado, game over, retry con la misma semilla, trenes y ríos.

**Lo que aprendimos.**
- **Un vehículo no puede reaparecer encima del jugador.** Reaparece en x = ±420, así que su hitbox llega como mucho a ±370, y el jugador nunca pasa de ±343,5. El caso límite se sustituyó por "un vehículo recién reaparecido atropella al jugador" (8 ticks después en el caso encontrado).
- **El roce lateral con un camión tiene solapamiento 0,000 px**: tocarse cuenta como choque (igual que `THREE.Box3`). Es justo el borde que más fácilmente se rompe si alguien cambia `<` por `<=`.
- **Los colores y las alturas de los árboles consumen números aleatorios.** Python tiene que sacarlos aunque no los use; si no, todos los mapas se desfasan (lo detecta el test de mapas).
- **Python indexa listas con números negativos.** `rows[-1]` en Python devuelve la última fila, mientras que en JS `metadata[-1]` es `undefined`. Se protege con `_row_at()`, y una mutación que quita la protección hace fallar los tests.
- Probamos el propio test introduciendo errores típicos (mutaciones): no consumir el color, cámara un 0,25 % más rápida, camión 1 px más corto, quitar la protección de índices negativos y calcular el progreso del salto sumando dt. Todas hacen fallar algún test. La última solo la detecta el test estricto bit a bit (diferencias de 1e-15 px), y por eso se añadió.

**Pendiente o fuera de la fase 0.**
- Trenes y ríos en `sim/` (fase 2). `CrossingSim` se niega a arrancar si están activados.
- El test de punta a punta con el adaptador WebSocket (sección 8) llega con el adaptador.
- Preparar `sim/` para varios jugadores (fase 3): el jugador ya está aislado en unos pocos atributos, pero todavía no es una lista.
