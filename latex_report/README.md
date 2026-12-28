# Informe en LaTeX

Informe final del proyecto (`informe.tex`), en español. El PDF compilado, `informe.pdf`, está versionado.

## Compilar

Desde la raíz del repo:

```bash
make report              # Linux / macOS
.\make.ps1 report        # Windows (PowerShell)
```

Sobrescribe `latex_report/informe.pdf`. No hay que instalar nada aparte: `tecto==0.17.0` (el compilador [Tectonic](https://tectonic-typesetting.github.io/) empaquetado para pip) está en `requirements.txt`, así que lo instala `./setup.sh` / `.\setup.ps1` en el `.venv`. Si ya tienes `tecto`/`tectonic` o `latexmk` en el sistema, también sirven.

- La primera compilación necesita internet: Tectonic descarga los paquetes LaTeX que usa y los guarda en su caché.
- Si ya tenías el `.venv`, ejecuta una vez `pip install -r requirements.txt` (o `./setup.sh`) para que aparezca `tecto`.
- Sin instalar nada: sube esta carpeta a Overleaf y compila `informe.tex`.

## Estructura

```
latex_report/
├── informe.tex          preámbulo, portada, resumen y orden de las secciones
├── secciones/           una sección por archivo (entorno_mdp, port_paridad, algoritmos, infraestructura,
│                        experimentos, adaptador, conclusiones, apendices)
├── referencias.bib      bibliografía (BibTeX)
├── figuras/             gráficas e imágenes (\includegraphics las busca aquí)
└── informe.pdf          resultado de make report
```

## Cómo se edita

- Lo que aún no se sabe (resultados pendientes, etc.) va con `\todo{...}`, que sale en rojo en el PDF. Búscalos con `grep -rn "todo{" latex_report/`.
- Las cifras salen de `README.md`, `DIARIO.md` y `docs/`. Si cambias una cifra en el diario, cámbiala también aquí.
- Cuando haya gráficas, guárdalas en `figuras/` (mejor en PDF) e inclúyelas como en el comentario de `secciones/experimentos.tex`.
- Dos personas que regeneren el PDF en ramas distintas tendrán un conflicto en el binario: se resuelve recompilando con `make report`.
