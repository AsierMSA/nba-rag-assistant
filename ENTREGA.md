# Guía de entrega

Este documento concentra las comprobaciones finales. La copia que se entregue debe contener el código, la documentación y los dos PDF oficiales, pero no secretos, índices locales, cachés ni resultados temporales.

## Contenido de la entrega

- `src/`, `scripts/` y `web/`: aplicación y herramientas.
- `tests/`: pruebas automatizadas.
- `config/`: ejemplos de configuración y casos de evaluación.
- `docs/`: corpus oficial y documentación para el TFM.
- `Dockerfile.api`, `docker-compose.yml` y `requirements.txt`: entorno reproducible.
- `README.md`: instalación, uso, API y resolución de problemas.

No deben incluirse `.env`, `data/rag_index.db`, `data/qdrant/`, `__pycache__/`, entornos virtuales ni claves. Estas rutas ya están cubiertas por `.gitignore`.

## Validación técnica final

Ejecutar desde la raíz del repositorio, con Python 3.10 o superior:

```bash
python -m pip install -r requirements.txt
python -m compileall -q src scripts tests
python -m unittest discover -s tests
python scripts/evaluate_nba_planner.py
```

Con Docker disponible:

```bash
cp config/env.example .env
docker compose config
docker compose up --build -d
docker compose ps
curl --fail http://localhost:8000/api/health
curl --fail http://localhost:8000/api/status
```

En Fedora con Podman y SELinux enforcing:

```bash
sudo dnf install podman podman-compose git
chmod +x scripts/fedora_up.sh
./scripts/fedora_up.sh
curl --fail http://localhost:8000/api/health
```

Después se indexa el corpus y se ejecutan los benchmarks siguiendo `docs/tfm/validacion_funcional.md`. Los resultados nuevos deben guardarse con fecha, commit, modelos y parámetros; no se deben presentar resultados históricos como si pertenecieran a otra ejecución.

## Revisión funcional manual

1. Abrir `http://localhost:8080` y confirmar que carga sin errores.
2. Consultar una regla, una cuestión del CBA, un dato NBA vivo y una pregunta mixta.
3. Subir un TXT o PDF propio, consultarlo, sustituirlo y repetir la misma versión.
4. Comprobar fuentes, páginas, estado final del streaming y mensajes de error.
5. Revisar `http://localhost:8000/docs` y capturar la versión usada en la memoria.

## Cierre documental

- Completar los campos pendientes de `docs/tfm/plantilla_memoria.md`.
- Actualizar fecha, commit y entorno de `docs/tfm/validacion_funcional.md`.
- Sustituir métricas históricas por una ejecución final cuando los servicios estén disponibles.
- Preparar capturas homogéneas siguiendo `docs/tfm/guia_presentacion_tfm.md`.
- Revisar ortografía, numeración, bibliografía, licencias de recursos y formato exigido por la universidad.

La ausencia de Python y Docker en una máquina de empaquetado no invalida la evidencia anterior, pero debe declararse y no permite afirmar que esa copia se volvió a ejecutar allí.
