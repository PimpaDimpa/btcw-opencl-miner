# BTCW OpenCL Miner — оптимизация этапа 1A

В этой версии выполнены три безопасные оптимизации без изменения алгоритма BTCW:

1. Удалён GPU-буфер `hashrate_ctr` и общий для всех потоков `atomic_add`.
2. Количество обработанных nonce рассчитывается на хосте как `GLOBAL_WORK_SIZE * HOST_NONCES_PER_THREAD` после завершения каждого запуска ядра.
3. Буфер `result_nonce` читается с GPU только когда `result_found != 0`.

Изменены файлы:

- `mining_kernel.cl`
- `opencl_miner_linux.cpp`
- `opencl_miner.cpp`

`HOST_NONCES_PER_THREAD` в хост-коде должен совпадать с `NONCES_PER_THREAD` в `mining_kernel.cl`. В этой версии оба значения равны 4.
