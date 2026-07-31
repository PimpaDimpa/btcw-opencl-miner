# BTCW OpenCL Miner — Stage 1B

Изменения Linux-версии:

- ручной выбор `LOCAL_WORK_SIZE` из командной строки;
- варианты `NONCES_PER_THREAD=1/2/4`, задаваемые при запуске и компилируемые через OpenCL build options;
- отдельный кеш OpenCL-бинарника для каждого варианта nonce/thread;
- вывод `CL_KERNEL_WORK_GROUP_SIZE`, `CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE`, `CL_KERNEL_PRIVATE_MEM_SIZE` и `CL_KERNEL_LOCAL_MEM_SIZE`;
- ключ и `hash_no_sig` загружаются на GPU только при фактическом изменении задания;
- автоматический local size изменён с 256 на консервативные 64 для тяжёлого по регистрам ядра;
- удалены оставшиеся предупреждения о `zero_nonce` и `first_sentinel_seen`.

## Параметры запуска

```text
./btcw_opencl_miner GPU GLOBAL LOCAL NONCES_PER_THREAD
```

- `GPU`: номер GPU, начиная с 1;
- `GLOBAL`: global work size, `0` — автоматический;
- `LOCAL`: local work size, `0` — автоматический;
- `NONCES_PER_THREAD`: только `1`, `2` или `4`.

Примеры:

```bash
./btcw_opencl_miner 1 524288 64 1
./btcw_opencl_miner 1 524288 64 2
./btcw_opencl_miner 1 524288 64 4
./btcw_opencl_miner 1 524288 128 1
```
