# LP-enose firmware snapshot

These files are unmodified copies from
[kubascikmichal/LP-enose](https://github.com/kubascikmichal/LP-enose) at commit
`4a7ad716b5b87797b2d7fd27697292d1bf391696`:

- `main/main.c`
- `main/lp_core/main.c`
- `main/lp_core/bme690_shared_config.h`
- `main/lp_core/model_params.h` (the upstream placeholder)

`odorclf` extracts `bme690_normalize()` and `classify()` verbatim from `main/lp_core/main.c` and compiles them on
the host against each generated `model_params.h`, to prove that the device and the Python emulator agree. Point
`$LP_ENOSE_DIR` at a live checkout to verify against newer firmware instead of this snapshot.
