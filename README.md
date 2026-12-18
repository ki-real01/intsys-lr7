# ЛР7. Наблюдаемость и регрессия

Базовый агент — закреплённый одиночный ReAct ЛР4 с конфигурацией ЛР5. Код старых работ не изменяется. `origin_lr4.json` фиксирует хеши импортированных файлов. Доступен локальный CUDA-сервер Qwen3-4B из ЛР4; новых весов не требуется.

## Запуск (PowerShell из этой папки)

```powershell
$py = '..\Лаба 4\.venv\Scripts\python.exe'
& $py -m pytest tests -q
& $py eval.py --version base --prepare
```

До итоговых измерений код, конфиги, манифест и `hypothesis.md` должны быть закоммичены. Запуск сервера: `& '..\Лаба 4\serve.ps1'`. Перед этим проверить, что порт 8084 свободен; чужой процесс не завершать.

```powershell
& $py eval.py --version overhead_off --runs 1
& $py eval.py --version overhead_on --runs 1
& $py eval.py --version base --runs 3
& $py eval.py --version aa --runs 3
& $py eval.py --version candidate --runs 3
& $py eval.py --version fixed --runs 3
```

Итоговые версии: `base` и `aa` — одна конфигурация; `candidate` — обрезка ответа каждого инструмента до 2000 символов; `fixed` — та же обрезка с явной пометкой. Семантика соответствует предварительному прогнозу. Все вызовы одной модели и одного сервера, температура 0, seed 42. A/A измеряется независимо, исходы не копируются.

`--debug --limit 1` использует dev и пишет в `runs_debug`. Полные серии пишутся в `runs/<version>`. Повтор той же команды продолжает только отсутствующие ключи, в том числе не заменяет записанные неудачи. При другом коммите/конфиге продолжение запрещено. Завершённая серия не перезапускается.

```powershell
& $py gate.py eval/base/summary.json eval/aa/summary.json --report report/gate_aa.md
& $py gate.py eval/base/summary.json eval/candidate/summary.json --report report/gate_candidate.md
& $py gate.py eval/base/summary.json eval/fixed/summary.json --report report/gate_fixed.md
& $py gate.py eval/base/summary.json eval/aa/summary.json --strict --report report/gate_aa_strict.md
```

FAIL — ожидаемый валидный результат опыта с регрессией, процесс возвращает 1; ERROR — невозможное сравнение, тоже 1. REVIEW не блокирует CI и возвращает 0. Все проверки включают полноту трёх повторов и корректность затрат.

## Артефакты и CI

Каждая версия сохраняет конфигурацию, полный хеш коммита, версии библиотек, результаты JSONL, локальные трейсы, сводку и манифест версии. Живые MLflow-спаны AGENT/CHAT_MODEL/TOOL записываются при выполнении операций. Успех задачи — тег, он не подменяет технический статус спана. Для чтения MLflow используется `search_traces(..., flush=True)`.

```powershell
& '..\Лаба 4\.venv\Scripts\mlflow.exe' ui --backend-store-uri sqlite:///mlflow.db
```

Эксперимент `LR7`, вкладка Traces. `trace_id` есть в сводке каждой записи.

Каталог `eval/` игнорируется во время измерений; после окончания сводки и манифесты добавляются в Git явно (`git add -f eval/.../summary.json eval/.../manifest.json`). Они небольшие и нужны CI; большие трейсы и база остаются в архиве. Пример CI `.github/workflows/regression.yml` не использует модель и секреты: тестирует гейт и сравнивает закоммиченные сводки. Для реального запуска на GitHub требуется отдельное разрешение пользователя на публикацию.

Для отдельного окружения используются `requirements-lock.txt`. Окружение ЛР4 уже установлено и подходит. Синтетические проверки CI используют только `requirements-ci.txt`. Проверки полноценной обвязки и дерева спанов запускаются локально через `tests/test_harness.py`.

## Статус

Не считать код готовыми результатами: завершение измерений подтверждается `runs/*/metadata.json`, наличие исходов — JSONL, готовность отчёта — его числами и графиками. Публикация и сдача отдельно не подразумеваются.
