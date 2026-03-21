# Архитектура SITL-решения (OF + QGC + окно видео)

Документ описывает актуальную архитектуру интеграции оптического потока с ArduPilot SITL, QGroundControl и локальным выводом видео в окно (без RTSP).

## Цели решения

- Запускать `ArduPilot SITL` и `GDCOpticalSensors` в одном сценарии.
- Подключать `QGroundControl` параллельно с OF-сервисом без конфликтов портов.
- Визуализировать поток OF в локальном OpenCV-окне.
- Синхронизировать виртуальную камеру с фактическим состоянием аппарата в SITL.

## Компоненты

- `scripts/run_sitl_sim.py`
  Оркестратор запуска/остановки SITL и OF-сервиса, генератор `configs/sitl_generated.json`.
  Ожидает готовность SITL через TCP-пробу порта 5760 (с экспоненциальным backoff, таймаут 60 с).

- `GDCOpticalSensors/launcher/optical_flow.py`
  Главный лаунчер OF-сервиса. Поднимает процессы FC/OF/SimController/VideoStream и соединяет их через `MailServiceThread`.
  В режиме симуляции `sim-controller-process` является обязательным (fatal при ошибке запуска).

- `GDCOpticalSensors/platforms/video/sim.py`
  Виртуальная камера (`SimVideoInput`), рендер карты.
  Поддерживает два движка: `opencv` (homography transform) и `pybullet` (физический рендер с текстурой).
  Если видеострим отключён, OF-ядро получает кадры напрямую в grayscale (`get_frame_grayscale`), минуя конвертацию BGR→NV12→Gray.

- `GDCOpticalSensors/platforms/sim/controller.py`
  `SimulationController`: читает телеметрию SITL через MAVLink, публикует `sim_state` и синтез дальномера.
  MAVLink-буфер дренируется полностью за один тик (while-цикл).
  Публикация `sim_state`/`rangefinder` происходит только при поступлении новых данных (dirty-flag).

- `GDCOpticalSensors/platforms/sim/sensors.py`
  Синтетические сенсоры: `SimulatedRangefinder` (шум + задержка), `SimulatedIMU` (акселерометр по dv/dt, гироскоп по угловым скоростям из ATTITUDE.rollspeed/pitchspeed/yawspeed).

- `GDCOpticalSensors/utils/debugger.py`
  `Sib5xVideoStream`: вывод OF-потока в режимах `window`, `shm`, `rtsp`.

## Процессы и IPC

Внутри OF-сервиса работают отдельные процессы:

- `fc-process` — обмен с FC по MAVLink (обязательный).
- `of-camera-process` — расчёт optical flow по кадрам (обязательный).
- `sim-controller-process` — получение позы/скоростей из SITL (обязательный в режиме симуляции).
- `video-stream-process` — визуализация (`window`/`shm`/`rtsp`).
- опционально `stats-miner-process`, `video-record-process`.

Связь между процессами организована через `MailBox` (mp.Queue, maxsize=4) + `MailServiceThread` (pub/sub маршрутизация).

Ключевые сообщения:

- `sim_state` (из `sim-controller-process` → в `of-camera-process`): поза камеры из SITL. Публикуется только при поступлении новых MAVLink-данных.
- `optical_flow_camera` (из `of-camera-process` → в `fc-process`): результат OF для FC.
- `optical_flow_stream` (из `of-camera-process` → в `video-stream-process`): кадр + векторы для визуализации.
- `rangefinder` (из `sim-controller-process` → в `fc-process`): синтетический дальномер с моделированной задержкой и шумом.

## Сетевые каналы и порты

Рекомендуемая схема без конфликтов:

- `OF FC link`: `tcp:127.0.0.1:5760`
  (канал OF-сервиса к SITL, `SERIAL0`)

- `QGroundControl`: `udp:14550`
  (отдельный MAVLink-выход SITL для QGC)

- `SimulationController`: `udpin:127.0.0.1:14551`
  (отдельный поток телеметрии для синхронизации сим-камеры)

Важно: `QGC` и `SimulationController` не должны делить один и тот же UDP-порт.

## Синхронизация картинки с SITL

1. `SimulationController` подключается к SITL и запрашивает телеметрию (30 Гц):
   - `LOCAL_POSITION_NED` — позиция (x, y) и высота (-z), скорости (vx, vy, vz).
   - `ATTITUDE` — углы (roll, pitch, yaw) и угловые скорости (rollspeed, pitchspeed, yawspeed).
   - `GLOBAL_POSITION_INT` — используется как fallback для высоты (`relative_alt`), только если `LOCAL_POSITION_NED` ещё не получен.
2. MAVLink-буфер вычитывается полностью за один тик контроллера (100 Гц цикл).
3. `sim_state` публикуется в mailbox только при наличии новых данных (dirty-flag).
4. `of-camera-process` перед рендером кадра применяет последний `sim_state` в `SimVideoInput`.
5. Если приходит внешний `sim_state`, внутренняя "самофизика" камеры отключается.

### Ориентация камеры (roll / pitch / yaw)

`OpenCVRenderer` проецирует 4 луча из камеры через полную матрицу вращения **R = Rz(yaw) · Ry(pitch) · Rx(roll)** на плоскость земли (z=0). Это даёт:

- **yaw** — поворот поля зрения на земле (как было раньше).
- **pitch** — трапецеидальное искажение: ближний край кадра захватывает меньше земли, дальний — больше.
- **roll** — наклон поля зрения вбок + боковое смещение проекции.

### Поворот выходного изображения

Параметр `camera.rotation_deg` (0 / 90 / 180 / 270) поворачивает выходной кадр без смены размеров. Реализовано через ремаппинг destination-точек гомографии, а не через `cv2.rotate`, что позволяет избежать пересчёта размеров фрейма по всему пайплайну. По умолчанию 90° CCW (камера смонтирована боком).

## Карта и текстуры

- Источник задаётся в `simulation.map.texture_path`.
- Если путь пустой, генерируется процедурная debug-текстура (сетка + маркеры + шум).
- Для `.tif/.tiff` — fallback-цепочка: OpenCV → `tifffile` → `rasterio`.

## Рендеринг

Два движка:

- **opencv** (по умолчанию) — гомография через `cv2.getPerspectiveTransform`/`warpPerspective`. Поддерживает `render_grayscale()` для прямого рендера без конвертации цветовых пространств.
- **pybullet** — физический рендер через PyBullet. Текстура применяется к ground plane через `changeVisualShape`.

### Оптимизация grayscale

Когда видеострим/запись отключены, OF-ядро получает кадры через `get_frame_grayscale()`, минуя цепочку BGR→NV12→YUV2GRAY. Это экономит ~2 конвертации цветового пространства на кадр.

## Режим локального окна

Видео без RTSP:

- `kernel.video_output_enable = true`
- `kernel.video_output.enabled = true`
- `kernel.video_output.mode = "window"`

Кадры выводятся через `cv2.imshow`, закрытие окна — `q` или `Esc`.

## Оркестрация запуска

`run_sitl_sim.py` поддерживает:

- `--qgc`, `--qgc-port` — канал для QGroundControl.
- `--sim-mav-port` — отдельный порт телеметрии для SimController.
- `--extra-mav-port` — дополнительный UDP MAVLink-выход SITL для стороннего ПО (можно указывать несколько раз).
  Реализовано отдельным локальным форвардером `tcp:127.0.0.1:5760 -> udpout:127.0.0.1:<port>`, поэтому не конфликтует с `SERIALx` в SITL.
- `--video-window`, `--video-fps` — локальный вывод видео.
- `--wipe`, `--rebuild` — управление состоянием/сборкой SITL.

Ожидание готовности SITL реализовано через TCP-пробу порта 5760 (с экспоненциальным backoff), вместо фиксированного sleep.

Остановка всей process-group SITL — через `killpg` + `setsid`, чтобы не оставались хвосты `sim_vehicle.py`/`arducopter`.

## Типовой запуск

```bash
python scripts/run_sitl_sim.py \
  --config configs/sitl_simulation.json \
  --ardupilot-path ~/Projects/gaskar/flight-controller/ardupilot \
  --qgc \
  --qgc-port 14550 \
  --sim-mav-port 14551 \
  --video-window \
  --video-fps 60
```

## Диагностические маркеры в логах

Ожидаемые признаки корректной работы:

- `SITL TCP port 5760 is ready` (TCP health check пройден)
- `Connection opened: tcp:127.0.0.1:5760` (OF → SITL)
- `Simulation controller started`
- `Received LOCAL_POSITION_NED from SITL`
- `Received ATTITUDE from SITL`
- `UDP connection 127.0.0.1:14550` (канал QGC)
- `Grayscale shortcut enabled` (опционально, если видеострим отключён)

Если этих строк нет, причина обычно в маршрутизации MAVLink или конфликте портов.
Если `sim-controller-process` не стартовал, сервис завершится с кодом 3 (fatal в режиме симуляции).
