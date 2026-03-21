# SITL Simulation Guide

Руководство по интеграции с ArduPilot SITL для тестирования алгоритма оптического потока без реального оборудования.

## Обзор

Режим симуляции позволяет:

- Тестировать алгоритм оптического потока с синтетическими кадрами
- Генерировать данные дальномера на основе высоты
- Интегрироваться с ArduPilot SITL для полноценного closed-loop тестирования
- Отлаживать и профилировать код без физического дрона

## Архитектура

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  SimVideoInput  │────▶│  OpticalFlowLoop │────▶│ FlightController│
│  (рендер карты) │     │  (алгоритм OF)   │     │   (MAVLink FC)  │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                          │
┌─────────────────┐                                       │
│ SimController   │◀──────────────────────────────────────┤
│ (SITL telemetry)│                                       │
└────────┬────────┘                                       │
         │                                                ▼
         │                                    ┌─────────────────┐
         └───────────────────────────────────▶│  ArduPilot SITL │
                                              │  (sim_vehicle)  │
                                              └─────────────────┘
```

## Быстрый старт

### 1. Установка зависимостей

```bash
# Основные зависимости (если ещё не установлены)
pip install -e .

# Опционально: PyBullet для физического рендера
pip install pybullet
```

### 2. Установка ArduPilot (для полного SITL)

```bash
# Клонировать ArduPilot
git clone --recurse-submodules https://github.com/ArduPilot/ardupilot.git ~/ardupilot

# Установить зависимости ArduPilot
cd ~/ardupilot
Tools/environment_install/install-prereqs-ubuntu.sh -y

# Установить переменную окружения
export ARDUPILOT_HOME=~/ardupilot
```

### 3. Запуск симуляции

```bash
# Полный запуск (SITL + OF сервис)
python scripts/run_sitl_sim.py

# Только OF сервис (если SITL уже запущен)
python scripts/run_sitl_sim.py --no-sitl

# С кастомным конфигом
python scripts/run_sitl_sim.py --config configs/sitl_simulation.json
```

### 4. Подключение QGroundControl

1. Запустите QGroundControl
2. Добавьте соединение: UDP, порт 14550
3. QGC должен автоматически подключиться к SITL

## Конфигурация

### Минимальный конфиг для симуляции

```json
{
  "simulation": {
    "enabled": true,
    "engine": "opencv"
  }
}
```

### Полный конфиг симуляции

```json
{
  "simulation": {
    "enabled": true,
    "engine": "opencv",
    "map": {
      "texture_path": "",
      "size_m": 100.0,
      "tile_repeat": 10
    },
    "camera": {
      "fov_deg": 60.0,
      "width": 640,
      "height": 480,
      "fps": 60
    },
    "sensors": {
      "rangefinder_noise_cm": 2.0,
      "rangefinder_delay_ms": 10.0,
      "imu_accel_noise": 0.01,
      "imu_gyro_noise": 0.001,
      "imu_delay_ms": 5.0
    },
    "sitl": {
      "enabled": true,
      "vehicle": "copter",
      "frame": "quad",
      "speedup": 1,
      "mavlink_port_in": 14551,
      "mavlink_port_out": 14550
    },
    "initial_state": {
      "altitude_m": 5.0
    }
  }
}
```

### Параметры simulation.engine

| Значение | Описание |
|----------|----------|
| `opencv` | Простой рендер через OpenCV homography. Быстрый, не требует GPU. |
| `pybullet` | Физический рендер через PyBullet. Более реалистичный, требует `pip install pybullet`. |

## Режимы работы

### 1. Автономная симуляция (без SITL)

Полезно для unit-тестов и отладки алгоритма OF:

```python
from GDCOpticalSensors.platforms.video.sim import SimVideoInput
from GDCOpticalSensors.platforms.sim.controller import ManualSimulationController

# Создать контроллер
controller = ManualSimulationController()

# Установить состояние
controller.set_position(x=0, y=0, altitude=10.0)
controller.set_velocity(vx=1.0, vy=0, vz=0)

# Обновить симуляцию
controller.update(dt=0.016)
```

### 2. Интеграция с SITL

Полный closed-loop тест:

```bash
# Терминал 1: Запуск симуляции
python scripts/run_sitl_sim.py

# Терминал 2: MAVProxy для управления (опционально)
mavproxy.py --master=udp:127.0.0.1:14550 --out=udp:127.0.0.1:14551
```

## Тестирование

### Запуск smoke-тестов

```bash
# Все тесты симуляции
pytest tests/test_simulation.py -v

# Конкретный тест
pytest tests/test_simulation.py::TestSimVideoInput -v
```

### Ручная проверка

```bash
# Запустить симуляцию с логированием
python scripts/run_sitl_sim.py --config configs/sitl_simulation.json

# Проверить CSV логи
ls -la /tmp/gdc-sitl-logs/
cat /tmp/gdc-sitl-logs/*/flow_vectors.csv | head -20
```

## Troubleshooting

### SITL не запускается

```bash
# Проверить путь к ArduPilot
echo $ARDUPILOT_HOME
ls $ARDUPILOT_HOME/Tools/autotest/sim_vehicle.py

# Запустить SITL вручную для диагностики
cd $ARDUPILOT_HOME
Tools/autotest/sim_vehicle.py -v copter -f quad --no-mavproxy
```

### Нет heartbeat от SITL

```bash
# Проверить порты
netstat -ulnp | grep 1455

# Проверить конфиг
cat /tmp/gdc_sitl_config.json | jq '.fc.url'
```

### Кадры не отличаются при движении

- Проверьте `simulation.camera.fps` — низкий FPS при высокой скорости даёт мало различий между кадрами
- Увеличьте `simulation.map.tile_repeat` для большей детализации
- Используйте текстуру с выраженной структурой

## Производительность

### Типичные показатели (OpenCV engine)

| Разрешение | FPS (target) | FPS (actual) | CPU |
|------------|--------------|--------------|-----|
| 320x240    | 60           | 60           | ~15% |
| 640x480    | 60           | 58-60        | ~30% |
| 1280x720   | 30           | 28-30        | ~50% |

### Оптимизация

1. Используйте `opencv` engine для максимальной скорости
2. Уменьшите разрешение камеры для отладки
3. Отключите CSV логирование в production тестах:
   ```json
   {"csv_logs": {"enabled": false}}
   ```

## API Reference

### SimVideoInput

```python
class SimVideoInput(VideoInputBase):
    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 60,
        fov_deg: float = 60.0,
        map_size_m: float = 100.0,
        texture_path: str = "",
        engine: str = "opencv",
        initial_altitude: float = 5.0,
    ): ...

    def get_state(self) -> SimulationState: ...
    def set_camera_position(self, x, y, altitude): ...
    def set_camera_velocity(self, vx, vy, vz=0): ...
```

### SensorSynthesizer

```python
class SensorSynthesizer:
    def __init__(
        self,
        rangefinder_config: Optional[dict] = None,
        imu_config: Optional[dict] = None,
    ): ...

    def get_rangefinder_data(self, current_time_s) -> Optional[RangefinderData]: ...
    def get_imu_data(self, current_time_s) -> Optional[IMUData]: ...
```

## Дальнейшее развитие

Planned improvements:

1. **Gazebo интеграция** — более реалистичная 3D среда
2. **ROS2 bridge** — для интеграции с ROS-based стеком
3. **HIL режим** — Hardware-in-the-Loop с реальным Pixhawk
4. **Replay mode** — воспроизведение записанных полётных логов
