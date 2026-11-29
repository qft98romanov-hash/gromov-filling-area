# Повторная проверка опубликованных сертификатов

Полный запуск команды `python verify.py` из корня проверяет также уточнённую итерацию. [Вывод полного запуска](repository-verification.log) · [Свидетельство уточнения](../refinement/README.md).

Журналы первоначального сертификата получены на вновь распакованной копии исходного архива. Команды ниже выполняются из каталога с файлами `verify_all.py` и `bulk-L2.json`. Для Python включены инструкции `assert` (обычный запуск без `-O`).

| Журнал | Команда или проверка |
| --- | --- |
| [source-hashes.log](source-hashes.log) | `sha256sum -c SHA256SUMS` до запуска проверок |
| [main.log](main.log) | `python verify_all.py` после компиляции ускорителя |
| [gram-bulk.log](gram-bulk.log) | `OPENBLAS_NUM_THREADS=1 python check_gram.py bulk-L2.json` для всех трёх уровней |
| [gram-phase.log](gram-phase.log) | `OPENBLAS_NUM_THREADS=1 python check_gram_phase.py bulk-L2.json boundary.json`; повторный запуск для `boundary197.json` |
| [integer-grid.log](integer-grid.log) | `python check_integer_grid.py bulk-L2.json` |
| [oblique.log](oblique.log) | Локальный сертификат и четыре распределения профилей из каталога `oblique/` |
| [compare.log](compare.log) | [compare.py](compare.py) проверяет рациональные интервалы для полученной константы, разности с результатом Тана и верхнего ограничения двойственной задачи |
| [environment.txt](environment.txt) | Версии Python, NumPy и компилятора, использованные при проверке |

Команда компиляции — `c++ -std=c++17 -O3 -shared -fPIC oriented/fastcheck.cpp -o oriented/libfastcheck.so`. Основная проверка работает также на чистом Python. Во втором тесте положительности NumPy предлагает множитель Грама, а целочисленная проверка остатка определяет допустимость. Оба теста используют один и тот же код перечисления профильных ячеек. Отдельный проход по целочисленным путям проверяет перечисление для уровня из 56 направлений.

Для повторного сравнения запустите программу `compare.py` из этого каталога с одним аргументом — путём к каталогу `results.json`.

Локальные тесты запускаются из каталога сертификатов.

```sh
python oblique/check_oblique_local.py oblique/oblique-local.json
for file in oblique/oblique-neutral*.json; do
  python oblique/check_oblique_neutral.py "$file"
done
```
