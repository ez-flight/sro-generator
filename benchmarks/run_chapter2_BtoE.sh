#!/usr/bin/env bash
# Дозапуск экспериментальных серий B–E главы 2 без серии A (A уже завершена,
# её результаты в output/chapter2_article/ не трогаются).
# Возобновляемый: при прерывании перезапустите с теми же аргументами —
# флаг --resume пропустит уже записанные испытания.
#
# Использование:
#   bash benchmarks/run_chapter2_BtoE.sh            # дозапуск B–E с resume
#   WORKERS=4 bash benchmarks/run_chapter2_BtoE.sh  # иное число процессов
set -u
cd "$(dirname "$0")/.."

PY=.venv/bin/python
OUT=output/chapter2_article
WORKERS="${WORKERS:-3}"

echo "=== $(date '+%F %T') Старт серий B–E (workers=$WORKERS, out=$OUT) ==="

for SERIES in B C D E; do
    echo "=== $(date '+%F %T') Серия $SERIES ==="
    "$PY" benchmarks/chapter2_joint_study.py \
        --series "$SERIES" --resume --workers "$WORKERS" --output "$OUT" \
        || { echo "!!! Серия $SERIES завершилась с ошибкой — см. $OUT/run_log.md"; exit 1; }
done

echo "=== $(date '+%F %T') Все серии завершены ==="
echo "Проверьте: $OUT/run_log.md (строка ИТОГ — нарушений инвариантов должно быть 0),"
echo "           $OUT/article_results.json, $OUT/manifest.json"
