# BTCW OpenCL Miner — Stage 2B

## Изменения

Горячий путь майнинга больше не создаёт промежуточные массивы:

```c
uchar der_sig[73];
uchar preimage[82];
```

ECDSA-функция `ecdsa_sign_rs()` возвращает скаляры `r` и `s`. Функция
`double_sha256_nonce_der_scalars()` формирует каноническое DER-представление
непосредственно в одном 64-байтном SHA-256 блоке и сразу выполняет два SHA-256.

Также устранён промежуточный массив первого digest размером 32 байта во втором
SHA-256: рабочий блок и состояние используются повторно.

Диагностический kernel сохраняет прежний DER-вывод через совместимый wrapper
`ecdsa_sign()`, чтобы не ломать существующие проверки.

## Проверки

- OpenCL CL1.2 syntax check: успешно.
- `tools/test_stage2b_der_hash.py`: 10025 тестов, включая DER sign padding и
  ведущие нули — новый и старый double-SHA256 полностью совпадают.
- Stage 2A rolling schedule `w[16]` сохранён.

## Запуск теста

```bash
python3 tools/test_stage2b_der_hash.py
```

Перед первым запуском удалить старый OpenCL cache:

```bash
rm -rf release/kernel_cache
```
