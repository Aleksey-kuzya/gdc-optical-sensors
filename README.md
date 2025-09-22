### GDCOpticalSensors — полный разбор проекта и практическое руководство

Этот проект — сервис обработки видеопотока с вычислением оптического потока и интеграцией с MAVLink (дроны/пилоты). Здесь собраны подробности по структуре, конфигурации, запуску, а также «как быстро залезть и починить». Все пути и названия файлов указаны так, чтобы можно было безболезненно навигировать по коду.


## Быстрый старт

- **Требования**: Python 3.11+, `opencv-python`, `pydantic`, `aiofiles`, `pymavlink`, GStreamer с плагинами (v4l2src, mppjpegdec, videoscale, videocrop, videoconvert, appsink).
- **Установка зависимостей**:
```bash
cd /home/vpodusenko/git-projects/sheregesh/utils/gdc-optical-sensors
pip install -e .
```
- **Конфигурация**: по умолчанию читается из `/etc/gdc/GDCOpticalSensors/config.json`. Если файла нет — создастся дефолтный при первом запуске.
- **Запуск сервиса**:
```bash
gdc-optical-flow-sensor
```
CLI точка входа маппится на `GDCOpticalSensors.utils.optical_flow:Launcher.main` (см. ниже расхождения по именам).


## Архитектура верхнего уровня

- `GDCOpticalSensors/config/` — типобезопасная конфигурация (Pydantic) + менеджер конфигов с асинхронной записью/нормализацией.
- `GDCOpticalSensors/core/` — базовые интерфейсы и инфраструктура:
  - `core/base/` — унифицированные абстракции: почтовые ящики и рассылка (IPC/mail), MAVLink-обвязка, базовый видео-интерфейс.
  - `core/interface/` — абстрактные интерфейсы домена (например, `VideoInterface`).
  - `core/logger.py` — единая система логирования с цветной консолью и ротируемыми файлами.
- `GDCOpticalSensors/kernel/` — прикладные алгоритмы. Здесь основная логика оптического потока.
- `GDCOpticalSensors/platforms/` — реализации под конкретные платформы/протоколы:
  - `platforms/video/gst.py` — видеозахват через GStreamer в OpenCV.
  - `platforms/mav/` — два процесса MAVLink: контроллер полета и приемник оптического потока/дистанс-сенсора.
- `GDCOpticalSensors/utils/` — утилиты/запускатели. Точка входа и основной рантайм-«оркестратор» находятся здесь.
- `tests/` — тесты на IPC/почту и видео-базу.


## Конфигурация (Config)

Файл: `GDCOpticalSensors/config/optical_flow.py`

- Модели:
  - `VideoConfig`: `device`, `width`, `height`, `fps`.
  - `MavLinkFCConfig`: настройки подключения к FC (обычно UDP `udpin:0.0.0.0:14551`).
  - `MavLinkOFConfig`: настройки подключения к сенсору оптического потока по UART (`("/dev/ttyS1", 115200)`).
  - `Config`: агрегирует `video`, `fc`, `of`.
- Менеджер: `OpticalFlowConfigManager` (унаследован от `ConfigManager`).

Файл: `GDCOpticalSensors/config/manager.py`

- `ConfigManager` — асинхронный менеджер: load/save/patch/set/reload с ленивой инициализацией, нормализацией и резейвом.
- Путь по умолчанию: `/etc/gdc/GDCOpticalSensors/config.json`.
- Переменные окружения: метод `update_from_env(prefix="GDC_")` понимает айдишники вида `GDC_video__device=/dev/video2`, `GDC_fc__url="udpin:0.0.0.0:14551"` и т.д. Поддерживается JSON, true/false, целые.

Пример минимального `config.json` (создастся автоматически при первом старте, но можно править руками):
```json
{
  "video": {"device": "/dev/video0", "width": 320, "height": 240, "fps": 60},
  "fc": {"name": "zhuk", "url": "udpin:0.0.0.0:14551", "tx_queue_size": 4, "rx_queue_size": 4},
  "of": {"name": "of", "device": ["/dev/ttyS1", 115200], "tx_queue_size": 4}
}
```


## Логирование

Файл: `GDCOpticalSensors/core/logger.py`

- Глобальный логгер `FlightAssistant` с цветной консолью и двумя ротируемыми файлами:
  - Все логи: `~/.local/share/flight-assistant/logs/flight-assistant.log` (если нет прав на запись в `/var/log/flight-assistant`).
  - Ошибки: `~/.local/share/flight-assistant/logs/errors.log`.
- Получение логгера по имени: `get_logger("ComponentName")` вернет `FlightAssistant.ComponentName`.
- Можно добавить кастомный файл через `get_custom_logger(name, path, max_level)`.


## IPC: почтовые ящики и рассылка

Файл: `GDCOpticalSensors/core/base/mail.py`

- `MailBox` — двунаправленная очередь (input/output) на `multiprocessing.Queue`. Методы:
  - `put_input_wait/put_input`, `get_input_wait/get_input` и аналоги для output.
  - Очереди ограничены по размеру, реализовано сбрасывание head при переполнении, таймауты.
- `MailServiceBase` — сервис-«почтальон»: собирает сообщения из всех `output` подписанных ящиков по типам и рассылает в их `input`.
  - Частота основного цикла регулируется `_sleeper_freq_hz`; по умолчанию 500 Гц.
  - Подписки управляются через `register_mailbox` и `subscribe(mailbox, type)`.
- `MailServiceThread` — потоковая реализация `MailServiceBase` (демон-поток).

Назначение в проекте: связывает два MAVLink-процесса между собой (сенсор → FC) и, при необходимости, другие продюсеры/консьюмеры сообщений.


## MAVLink: обвязка и процессы

База: `GDCOpticalSensors/core/base/mavlink.py`

- `MavLinkEntry` — класс-обертка над `pymavlink.mavutil.mavlink_connection` с потоками:
  - Reader-loop: получает `recv_match` и дергает callback по `message.id`.
  - Writer-loop: периодические коллбеки с дискретизацией по тикам.
  - Поддержка `start_process(config: dict)` — запуск в отдельном процессе с собственным `MailBox` и `stop_event`.
  - Регистрация коллбеков: `add_mav_reader_callback(message_id, rate_hz, callback)` и `add_callback(name, rate_hz, callback)`.

Реализации: `GDCOpticalSensors/platforms/mav/`

- `flight_controller.py` → `MavLinkFlightController`:
  - На старте добавляет периодический `heartbeat` и `mailbox`-коллбек.
  - При получении из mailbox типов `rangefinder` и `optical_flow` — отправляет их в MAVLink (`self._conn.mav.send(data)`).
- `optical_flow.py` → `MavLinkOpticalFlow`:
  - Регистрирует ридер-коллбеки для сообщений `OPTICAL_FLOW` и `DISTANCE_SENSOR` (в коде стоит id 0 в качестве workaround).
  - Складывает входящие сообщения в `mailbox` типа `"optical_flow"` и `"rangefinder"`.


## Видео: захват через GStreamer

Файл: `GDCOpticalSensors/platforms/video/gst.py`

- `CvGstVideo` наследует `VideoBase` и строит GStreamer-пайплайн для OpenCV `VideoCapture`:
  - Базовый пайплайн: `v4l2src device=/dev/videoX ! image/jpeg,width=...,height=...,framerate=... ! mppjpegdec ! queue ... ! [mods] ! videocvt ! video/x-raw,format=NV12 ! appsink drop=true ...`
  - Модификаторы: `add_scale(width,height)`, `add_crop(left,right,top,bottom)` — влияют на конечную форму и пайплайн.
  - `get_frame()` возвращает кадр, проверки на opened/ошибки.

База интерфейсов: `GDCOpticalSensors/core/interface/video.py` и `core/base/video.py`.

- `VideoInterface` определяет контракт (open/is_opened/close/get_frame/get_shape).
- `VideoBase` реализует проверку состояний, кэш формы, и делегирует специфичные части в `_open_impl/_get_frame_impl/...`.


## Алгоритм: Optical Flow (Lucas–Kanade с фильтрацией выбросов)

Файл: `GDCOpticalSensors/kernel/optical_flow.py`

- Класс `OpticalFlow`:
  - Предобработка: `pre_process(gray)` — GaussianBlur (ядро 3x3).
  - `process(gray, capture_time)` — основная логика:
    - Центр-кроп по `crop_factor` и масштабирование `scale_factor` для ускорения.
    - Управляемый поиск/реюз corner-фич (GoodFeaturesToTrack) с параметрами стабильности и ограничением по времени жизни `max_feature_lifetime`.
    - Lucas–Kanade (calcOpticalFlowPyrLK) вперед и обратная проверка (reverse flow check) для фильтрации некорректных треков.
    - Фильтрация выбросов по MAD; взвешенное среднее по обратной ошибке.
    - Масштабирование результата к исходным координатам и коэффициент усиления `amplification_factor`.
    - Сохраняет компоненты: `roll_vector`, `pitch_vector` и возвращает точки/вектора:
      - `(scaled_good_new, flow_vectors_x, flow_vectors_y, dt)`.
  - Настройки во время выполнения: `set_amplification_factor`, `set_outlier_threshold`, `set_feature_tracking_params`, `reset_feature_tracking`.

Важно: текущая реализация содержит заглушки `pass` в середине и `get_flow_points/get_stabilized_frame` — обращайте внимание, если правите возвращаемые значения или хотите визуализацию.


## Оркестровка (Launcher) и основной цикл

Файл: `GDCOpticalSensors/utils/optical_flow.py`

- Точка входа CLI: в `pyproject.toml` задано `gdc-optical-flow-sensor = GDCOpticalSensors.utils.optical_flow:Launcher.main`, однако в файле класс называется `Sib5xOpticalFlowLauncher` и метод `main`. Используйте экспортированную `main` из этого класса.
- Основные компоненты:
  - `optical_flow_loop(stop_event)`: читает конфиг, открывает `CvGstVideo`, крутит цикл захвата, дергает `OpticalFlow.process`, логирует roll/pitch вектора с нормализацией по FPS и размеру кадра.
  - `OpticalFlowProcess`: обертка, чтобы крутить `optical_flow_loop` в отдельном процессе.
  - `Sib5xOpticalFlowLauncher.main`: инициализирует конфиг, стартует два MAVLink-процесса (`MavLinkFlightController`, `MavLinkOpticalFlow`), поднимает `MailServiceThread`, подписывает типы `rangefinder`/`optical_flow`, ждет бесконечно.

Поток данных (в общем виде):

1) Видео: `CvGstVideo` → кадр NV12 → `cv2.cvtColor(..., COLOR_YUV2GRAY_NV12)` → `OpticalFlow.pre_process` → `OpticalFlow.process` → `roll_vector/pitch_vector` и точки потока.
2) MAVLink: `MavLinkOpticalFlow` читает `OPTICAL_FLOW`/`DISTANCE_SENSOR` → кладет в свой mailbox `output`.
3) MailServiceThread собирает почту по типам и раскладывает в `input` всех подписчиков.
4) `MavLinkFlightController` в своем `mailbox`-коллбеке берет входящие типы и шлет их в MAVLink (`mav.send`).


## Точки, куда удобно «залезть и починить»

- Хотите изменить камеру/параметры GStreamer: правьте `GDCOpticalSensors/platforms/video/gst.py` (`_open_impl` строит pipeline) и/или `config.json` (`video.device`, `width`, `height`, `fps`).
- Фильтрация/чувствительность оптического потока: `GDCOpticalSensors/kernel/optical_flow.py` — параметры `feature_params`, `lk_params`, `outlier_threshold`, `amplification_factor`, reverse-flow пороги.
- Частоты/тайминги IPC: `GDCOpticalSensors/core/base/mail.py` — `_pertiod_hz` и `_put_max_retry`, поведение при переполнении очередей.
- Частоты/события MAVLink: `GDCOpticalSensors/core/base/mavlink.py` — `add_mav_reader_callback`, `add_callback`; а также конкретные реализации в `platforms/mav/*`.
- Структура конфигов и дефолты: `GDCOpticalSensors/config/optical_flow.py` и поведение загрузки/сохранения в `config/manager.py`.
- Логи/уровни: `GDCOpticalSensors/core/logger.py` → `get_logger`, `set_level`, `get_custom_logger`.


## Сборка и тесты

- Установка dev-зависимостей на базе `pyproject.toml` уже покрыта, дополнительных файлов нет. Запуск тестов:
```bash
pytest -q
```
- Покрытие тестами:
  - Почтовые ящики и рассылка (`tests/test_mail.py`) — проверяет и edge cases, и производительность базовых частей.
  - База видео (`tests/test_video.py`) — контракт и поведение `VideoBase`.


## Известные особенности и мелкие шероховатости

- В `kernel/optical_flow.py` есть несколько `pass` и заглушек методов — продумайте, как вы хотите экспортировать точки/стабилизированные кадры, прежде чем строить вокруг этого UI/телеметрию.
- В `utils/optical_flow.py` имя класса `Sib5xOpticalFlowLauncher`, а в `pyproject.toml` указан `Launcher.main`. В поставляемой версии экспорт привязан к нужному `main`, но если будете переименовывать — не забудьте поправить entry point.
- В `platforms/mav/optical_flow.py` для `DISTANCE_SENSOR` используется `message id = 0` как workaround. При наличии корректного ID на вашей прошивке замените на `mavutil.mavlink.MAVLINK_MSG_ID_DISTANCE_SENSOR`.


## Примеры быстрой модификации

- Поменять устройство камеры и частоту кадров через переменные окружения:
```bash
export GDC_video__device="/dev/video2"
export GDC_video__fps=30
gdc-optical-flow-sensor
```

- Увеличить усиление амплитуды потока в рантайме (правка кода):
```python
from GDCOpticalSensors.kernel.optical_flow import OpticalFlow
of = OpticalFlow()
of.set_amplification_factor(2.0)
```

- Настроить логирование в отдельный файл:
```python
from pathlib import Path
from GDCOpticalSensors.core.logger import get_custom_logger
logger = get_custom_logger("MyModule", Path("my_logs/app.log"))
logger.info("hello")
```


## Версии и entry points

- Версия пакета: хранится в `GDCOpticalSensors/__init__.py` как `__version__`.
- CLI: в `pyproject.toml`
```toml
[project.scripts]
gdc-optical-flow-sensor = "GDCOpticalSensors.utils.optical_flow:Launcher.main"
```
Если будете менять имена классов/методов — синхронизируйте эту строку с фактическим экспортируемым callable.


## Где искать что (по файлам)

- `GDCOpticalSensors/config/manager.py` — универсальная работа с конфигом: загрузка, сохранение, patch/set, env update.
- `GDCOpticalSensors/config/optical_flow.py` — схема конфига и менеджер для сервиса оптического потока.
- `GDCOpticalSensors/core/base/mail.py` — IPC «почта»: очереди и сервис-рассылка, потоковая реализация.
- `GDCOpticalSensors/core/base/mavlink.py` — MAVLink-скелет: коннект, reader/writer threads, форк в процессы, callbacks API.
- `GDCOpticalSensors/core/base/video.py` — базовая реализация видео-интерфейса (контроль состояния и кэш формы).
- `GDCOpticalSensors/core/interface/video.py` — чистый интерфейс и `Profile`.
- `GDCOpticalSensors/core/logger.py` — логгер, уровни, файловая и консольная конфигурация.
- `GDCOpticalSensors/kernel/optical_flow.py` — алгоритм вычисления оптического потока и управления фичами.
- `GDCOpticalSensors/platforms/video/gst.py` — GStreamer-пайплайн под OpenCV, масштабирование/кроп.
- `GDCOpticalSensors/platforms/mav/flight_controller.py` — MAVLink FC: heartbeat, рассылка полученной из mailbox телеметрии в MAVLink.
- `GDCOpticalSensors/platforms/mav/optical_flow.py` — MAVLink OF: прием сообщений сенсора, публикация в mailbox.
- `GDCOpticalSensors/utils/optical_flow.py` — запускалка: конфиг, подъем процессов, настройка почты, основной цикл оптического потока.
- `tests/test_mail.py`, `tests/test_video.py` — поведение IPC и видео-абстракций.


## Локальный чек-лист при отладке

1) Проверяйте права и присутствие устройства: `ls -l /dev/video*`.
2) Убедитесь, что стоят плагины GStreamer, и `cv2.VideoCapture(..., cv2.CAP_GSTREAMER)` действительно открывается.
3) Запустите с повышенной подробностью логов, если нужно:
```python
from GDCOpticalSensors.core.logger import logger
logger.set_level("DEBUG")
```
4) Для MAVLink по UDP — проверьте порт и firewall. Для UART — права на `/dev/tty*` и baudrate.
5) Если не приходит `OPTICAL_FLOW`/`DISTANCE_SENSOR` — смотрите ридер-коллбеки и id сообщений.


## Лицензирование и авторство

Структура и код — внутренний утилитарный проект для работы с оптическими сенсорами GDC. При доработках держите контракт интерфейсов (`VideoInterface`, `MavLinkEntry`) и поведение почты стабильными — от этого зависит изоляция модулей и читаемость.


