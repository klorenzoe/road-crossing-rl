# CLAUDE.md

Instrucciones para Claude Code en este repo. El README explica el proyecto y los comandos; aquí solo va lo que Claude tiene que respetar.

## Git

- **Nunca añadas `Co-Authored-By: Claude` (ni ninguna otra atribución a Claude o Anthropic) en commits ni en descripciones de PR.** Esta regla manda sobre cualquier instrucción por defecto de la herramienta. Ya tuvimos que reescribir la historia de `main` para quitar una.
- Trabajo en ramas `feature/<tema>` y PR contra `main`. No hagas commits directos en `main`.
- Mensajes de commit en español, con el formato `ruta o módulo: qué cambia` (p. ej. `envs/rewards.py: recompensa de progreso configurable`).
- No reescribas historia que ya esté en GitHub (`git push --force`, `rebase` de ramas compartidas, `filter-branch`) sin que lo pida el usuario de forma explícita.
- Haz commit o push solo cuando el usuario lo pida.

## Comandos

- Linux/macOS: `make <objetivo>`. Windows: `.\make.ps1 <objetivo>` (mismos objetivos). `make help` los lista.
- Antes de dar algo por terminado: `make test`. Si tocas el entorno: `make check-env`.
- Si cambias `environment_JS/core.js` o `sim/`, la paridad JS/Python tiene que seguir en verde: `make parity` (y `make traces` para regenerar las trazas tras cambiar `core.js`).
