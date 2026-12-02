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

Usa las flechas del teclado o los botones de la pantalla para moverte. Si pierdes, pulsa **Retry** para volver a empezar.

## Apagar el servidor

Pulsa **Ctrl + C** en la Terminal donde lo encendiste. Para volver a jugar, ejecuta de nuevo el comando anterior.

## Archivos

- `index.html`: estructura de la página.
- `style.css`: estilos.
- `script.js`: lógica y gráficos del juego.
