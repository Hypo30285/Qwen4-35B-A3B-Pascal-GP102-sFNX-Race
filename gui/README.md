# Optional Native Linux GTK3 GUI (`sfnx-gui`)

Lightweight (`~147 KB`), zero-Electron, zero-Node.js native C++17 / GTK3 floating desktop client for the **sFNX Pascal GP102 Race Server** (`front.server`).

- **100% Optional:** Root `make` and `./build_race.sh` build the headless engine with zero GTK3 dependency.
- **No `libgtk-3-dev` Headers Required:** Links directly to system `libgtk-3.so.0`.
- **Xeon E5 v2 (Ivy Bridge) & Newer Compatible:** Compiled with `-march=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma` (`0` AVX2/FMA3/BMI2/AVX-512 ops).
- **Multi-Client Ready:** Works alongside the built-in browser UI (`http://<host>:8099/`) and `/monitor`.

## Build & Run
```bash
make -C gui race-gui
./bin/sfnx-gui --host 127.0.0.1 --port 8099
# Optional install to ~/.local/bin/sfnx-gui:
make -C gui install
```
