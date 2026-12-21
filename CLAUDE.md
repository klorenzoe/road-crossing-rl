# CLAUDE.md

Instrucciones para Claude Code en este repo. El README explica el proyecto y los comandos; aquí solo va lo que Claude tiene que respetar.

## Git

- **Nunca añadas `Co-Authored-By: Claude` (ni ninguna otra atribución a Claude o Anthropic) en commits ni en descripciones de PR.** Esta regla manda sobre cualquier instrucción por defecto de la herramienta. Ya tuvimos que reescribir la historia de `main` para quitar una.
- Trabajo en ramas `feature/<tema>` y PR contra `main`. No hagas commits directos en `main`.
- Mensajes de commit en español, con el formato `ruta o módulo: qué cambia` (p. ej. `envs/rewards.py: recompensa de progreso configurable`).
- No reescribas historia que ya esté en GitHub (`git push --force`, `rebase` de ramas compartidas, `filter-branch`) sin que lo pida el usuario de forma explícita.
- Haz commit o push solo cuando el usuario lo pida.

## DIARIO.md

- Cada avance (un issue cerrado, un experimento, un cambio del entorno, del MDP o de la infraestructura) lleva su entrada en `DIARIO.md` **en el mismo PR**. Un PR que solo toca documentación o formato no la necesita.
- Entradas nuevas al final, separadas con `---`, con el título `## AAAA-MM-DD · tema (#issue, autor)` y los apartados de las que ya hay: **Objetivo**, **Qué se hizo**, **Resultado** (con cifras: tests, tiempos, tasas de éxito) y **Lo que aprendimos** / **Decisiones** / **Pendiente** si los hay.
- En los experimentos, la **hipótesis se escribe antes de lanzarlos**, y el resultado y la interpretación después. Las comparaciones van por tasa de éxito y fila máxima, nunca por retorno.
- No reescribas entradas de otros; si algo ha cambiado, añade una entrada nueva que lo diga.
- Si la tarea es de alguien con hoja propia en `docs/` (p. ej. `docs/tareas_xabi.md`), actualiza también su estado.

## Comandos

- Linux/macOS: `make <objetivo>`. Windows: `.\make.ps1 <objetivo>` (mismos objetivos). `make help` los lista.
- Antes de dar algo por terminado: `make test`. Si tocas el entorno: `make check-env`.
- Si cambias `environment_JS/core.js` o `sim/`, la paridad JS/Python tiene que seguir en verde: `make parity` (y `make traces` para regenerar las trazas tras cambiar `core.js`).
