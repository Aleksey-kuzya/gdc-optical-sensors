# Ноутбук `analyse_compare_4_logs.ipynb`

Кратко: что сделать после `git pull`, чтобы открыть и выполнить ноутбук.

## 1. Окружение Python

В корне репозитория `gdc-optical-sensors`:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -e ".[notebook]"
```

Группа `[notebook]` ставит зависимости для Jupyter и графиков (`matplotlib`, `ipykernel`, `jupyter`); основной пакет тянет `numpy`, `pymavlink` и др.

## 2. Переменная `ARDUPILOT_HOME`

Ноутбук читает логи из каталога **`$ARDUPILOT_HOME/logs/`** (имена файлов задаются в коде ячейки).

У каждого разработчика свой путь к клону **ArduPilot**. Задайте **абсолютный** путь к корню репозитория ArduPilot, например:

```bash
export ARDUPILOT_HOME="/path/to/ardupilot"
```

Удобно добавить эту строку в **`~/.bashrc`** или **`~/.zshrc`**, затем `source ~/.bashrc`.

**Важно:** процесс Jupyter в Cursor/VS Code **не наследует** `export` из отдельного терминала. Варианты:

- полностью закрыть Cursor и запустить его **из терминала**, где уже выполнен `source ~/.bashrc` и виден `echo "$ARDUPILOT_HOME"`;
- или задать переменную в **настройках окружения** IDE для Python/Jupyter.

После смены переменной выполните **Restart Kernel** в ноутбуке и снова запустите ячейки.

Проверка в ячейке:

```python
import os
print(repr(os.environ.get("ARDUPILOT_HOME")))
```

Должна выводиться строка с путём, не `None`.

## 3. Открытие в Cursor / VS Code

1. Открыть `notebooks/analyse_compare_4_logs.ipynb`.
2. **Select Kernel** → выбрать интерпретатор из venv:  
   `.../gdc-optical-sensors/.venv/bin/python` (или ваш путь к venv).
3. При необходимости: **Notebook: Restart Kernel**, затем **Run All** или по очереди.

Первый прогон может занять много времени из‑за размера `.BIN` логов.

## 4. Файлы логов

В ноутбуке ожидаются `.BIN` в `$ARDUPILOT_HOME/logs/` с именами, указанными в словаре `bin_paths` (при необходимости замените имена под свои логи).

## 5. Опционально: классический Jupyter в браузере

```bash
source .venv/bin/activate
jupyter notebook notebooks/analyse_compare_4_logs.ipynb
```
