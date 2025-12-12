#!/usr/bin/env python3
"""
Скрипт для отключения MAVLink rangefinder через GPIO.

Использование:
    python disable_mav_rangefinder.py [--chip gpiochip0] [--line 17] [--active-high]
"""

import argparse
import sys

try:
    import gpiod
    HAS_GPIOD = True
    # Определяем версию gpiod API
    if hasattr(gpiod, 'LineSettings'):
        GPIOD_V2 = True
    else:
        GPIOD_V2 = False
except ImportError:
    HAS_GPIOD = False
    GPIOD_V2 = False


def disable_mav_rangefinder(gpio_chip: str, gpio_line: int, active_high: bool):
    """Отключение MAVLink rangefinder через GPIO."""
    
    if not HAS_GPIOD:
        print("Ошибка: библиотека gpiod не установлена")
        print("Установите: pip install gpiod")
        sys.exit(1)
    
    try:
        if GPIOD_V2:
            # gpiod v2.x API
            from gpiod.line import Direction, Value
            
            chip = gpiod.Chip(gpio_chip)
            
            # Для отключения MAV: если active_high, ставим INACTIVE (низкий уровень)
            # Если active_low, ставим ACTIVE (высокий уровень)
            if active_high:
                output_value = Value.INACTIVE  # LOW = отключено
            else:
                output_value = Value.ACTIVE    # HIGH = отключено (инверсная логика)
            
            line_settings = gpiod.LineSettings(
                direction=Direction.OUTPUT,
                output_value=output_value
            )
            line_config = {gpio_line: line_settings}
            
            request = chip.request_lines(
                consumer="disable_mav_rangefinder",
                config=line_config
            )
            
            print(f"MAVLink rangefinder ОТКЛЮЧЕН")
            print(f"  GPIO chip: {gpio_chip}")
            print(f"  GPIO line: {gpio_line}")
            print(f"  Active high: {active_high}")
            print(f"  Установлено значение: {'LOW' if active_high else 'HIGH'}")
            
            # Освобождаем ресурсы (но состояние GPIO сохранится)
            request.release()
            chip.close()
            
        else:
            # gpiod v1.x API
            chip = gpiod.Chip(gpio_chip)
            line = chip.get_line(gpio_line)
            line.request(consumer="disable_mav_rangefinder", type=gpiod.LINE_REQ_DIR_OUT)
            
            # Для отключения MAV: если active_high, ставим 0, иначе 1
            if active_high:
                value = 0  # LOW = отключено
            else:
                value = 1  # HIGH = отключено (инверсная логика)
            
            line.set_value(value)
            
            print(f"MAVLink rangefinder ОТКЛЮЧЕН")
            print(f"  GPIO chip: {gpio_chip}")
            print(f"  GPIO line: {gpio_line}")
            print(f"  Active high: {active_high}")
            print(f"  Установлено значение: {value}")
            
            line.release()
            
    except Exception as e:
        print(f"Ошибка: {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Отключение MAVLink rangefinder через GPIO"
    )
    parser.add_argument(
        "--chip", "-c",
        default="gpiochip4",
        help="GPIO chip (по умолчанию: gpiochip4)"
    )
    parser.add_argument(
        "--line", "-l",
        type=int,
        default=11,
        help="Номер GPIO line (по умолчанию: 17)"
    )
    parser.add_argument(
        "--active-high",
        action="store_true",
        default=True,
        help="Active high логика (по умолчанию: True)"
    )
    parser.add_argument(
        "--active-low",
        action="store_true",
        help="Active low логика"
    )
    
    args = parser.parse_args()
    
    # Если указан active-low, меняем логику
    active_high = not args.active_low if args.active_low else args.active_high
    
    disable_mav_rangefinder(args.chip, args.line, active_high)


if __name__ == "__main__":
    main()


