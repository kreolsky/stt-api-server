import argparse
from app.service import WhisperServiceAPI

def main():
    """
    Локальный, OpenAI совместимый API сервис распознавания речи
    на моделях GigaAM и TinyASR.
    """

    # Парсинг аргументов командной строки
    parser = argparse.ArgumentParser(description="Сервис распознавания речи")
    parser.add_argument("--config", help="Путь к файлу конфигурации", default="config.json")
    
    args = parser.parse_args()
    
    # Запуск сервиса
    service = WhisperServiceAPI(args.config)
    service.run()


if __name__ == "__main__":
    main()
