# Optional Native Linux GTK3 GUI (`sfnx-gui`)

Lightweight (`~147 KB`), zero-Electron, zero-Node.js native C++17 / GTK3 floating desktop client for the **sFNX Pascal GP102 Race Server** (`front.server`).

- **100% Optional:** Root `make` and `./build_race.sh` build the headless engine with zero GTK3 dependency.
- **No `libgtk-3-dev` Headers Required:** Links directly to system `libgtk-3.so.0`.
- **Xeon E5 v2 (Ivy Bridge) & Newer Compatible:** Compiled with `-march=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma` (`0` AVX2/FMA3/BMI2/AVX-512 ops).
- **Multi-Client Ready:** Works alongside the built-in browser UI (`http://<host>:8099/`) and `/monitor`.
- **Live Agent Bus Sidecar & Pop-Out Viewer:** Click **`📡 Sidecar`** in the top bar to expand an inline split pane streaming 2-way agent/harness traffic from `$XDG_DATA_HOME/z420_agent_bus/bus.jsonl` (or `~/.local/share/z420_agent_bus/bus.jsonl`), or click **`🪟 Pop Out`** to open an independent resizable viewer window (closing hides instead of quitting, and **`⬅ Dock`** moves it back inline). Uses `O(1)` `stat()` mtime/size caching (polling only while visible), filter views (`All Messages`, `2-Way`, `Latest 15`), and a POSIX `flock`-safe bottom composer to post notes onto the bus.

## Build & Run
```bash
make -C gui race-gui
./bin/sfnx-gui --host 127.0.0.1 --port 8099
# Optional custom Agent Bus path:
./bin/sfnx-gui --bus-file /path/to/bus.jsonl
# Optional install to ~/.local/bin/sfnx-gui:
make -C gui install
# Verify Ivy Bridge ISA safety & offline/live self-tests:
make -C gui isa-check test test-live
```
