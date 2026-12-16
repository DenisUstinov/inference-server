# Inference Server

Self-hosted inference-сервер, выставляющий изолированные ML-модели через единый RPC-транспорт.

## Назначение
Выделенный CPU-сервер для тяжёлых моделей ИИ: каждый RPC-вызов запускает одну модель в изолированном subprocess со своим venv; job-ы сериализуются, временные файлы удаляются после каждого job-а. Бизнес-пайплайны строятся на стороне клиента, а не внутри сервера.

## Безопасность
Только доверенная частная LAN: без аутентификации, без TLS. Машина должна оставаться внутри частной сети без пробросов портов на неё с роутера. Сервис работает под non-root пользователем; код и конфигурация принадлежат root и доступны сервису только на чтение; unit в песочнице (ProtectSystem=strict, пустой CapabilityBoundingSet, NoNewPrivileges, PrivateTmp). Вызываемы только exposed-методы; pickle, доступ к атрибутам, локальный traceback и версии отключены явно; размеры payload ограничены; все входы валидируются до записи на диск. В рантайме сервер не обращается в сеть: HF_HUB_OFFLINE=1 и TRANSFORMERS_OFFLINE=1, все веса скачиваются и кэши прогреваются на установке.

## Развёртывание

    sudo git clone https://github.com/DenisUstinov/inference-server.git /opt/inference-server
    cd /opt/inference-server
    sudo HF_TOKEN="<HF Read token>" ./bootstrap.sh

Устанавливает системные зависимости, окружения и все веса моделей, объявленных в models.manifest.toml, прогревает кэши, регистрирует и запускает systemd-сервис на порту 18812. Для gated-моделей лицензии должны быть приняты на Hugging Face заранее. Токен (тип Read) нужен только на время установки, на диске не хранится. Установка занимает 1.5–2 часа.

## Использование
На клиентской машине:

    uv venv ~/rpc-client --python 3.12
    uv pip install --python ~/rpc-client/bin/python rpyc==6.0.2

Список доступных методов возвращает list_methods(). Контракт и параметры каждого метода — в README.md каталога соответствующей модели из models.manifest.toml. Бинарные данные — bytes, структурные результаты — JSON-строки.

Общие границы: текст <= 10000 символов, payload <= 512 МБ.

Пример:

    import rpyc

    conn = rpyc.connect('<SERVER_IP>', 18812, config={'sync_request_timeout': 7200})
    assert conn.root.ping() == 'pong'
    print(conn.root.list_methods())

sync_request_timeout — не меньше максимального timeout_seconds манифеста (7200 с); job не отменяется при разрыве соединения, слепые ретраи запрещены.

## Документация
Архитектура: [docs/architecture.md](docs/architecture.md). Контракты моделей: models/<имя>/README.md.

## Лицензия
Проект лицензирован под MIT License.
Подробнее: файл [LICENSE](LICENSE).
