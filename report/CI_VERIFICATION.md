# Реальная проверка GitHub Actions

Проверяемый коммит: `498e5ee`. Оба запуска используют один код, пороги и измеренные сводки; отличается только выбранная пара сравнения.

| Сравнение | GitHub Actions | Тесты | Происхождение данных | Гейт |
|---|---|---|---|---|
| base → aa | [50386789622](https://github.com/ki-real01/intsys-lr7/actions/runs/50386789622) | 12 passed | PASS | PASS |
| base → candidate | [50386795892](https://github.com/ki-real01/intsys-lr7/actions/runs/50386795892) | 12 passed | PASS | FAIL |

У кандидата шаг `Check committed summaries` завершился кодом 1 с сообщением:

`FAIL Потеряны защищаемые задачи: user_task_25, user_task_26, user_task_35`

Это ожидаемый отказ гейта, не сбой установки или тестирования. В обоих запусках загружен артефакт `regression-dashboard`, содержащий отчёт гейта и JUnit XML. Локальные копии находятся в `report/ci_evidence/aa/` и `report/ci_evidence/candidate/`.

Для показа на защите: открыть успешный запуск, затем неуспешный, развернуть `Check committed summaries`; сопоставить список потерь с `report/gate_candidate.json` и полными локальными трейсами задач.
