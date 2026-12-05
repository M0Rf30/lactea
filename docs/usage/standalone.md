# Standalone app

```sh
lactea --dir /usr/share/projectM/presets
lactea --audio-file song.flac --preset foo.milk
```

Keys: N/→/Space next, P/← previous, R random, L lock, F/F11 (or double-click) fullscreen, D dump the pipeline
stages as PNG, F8 MD3 auto hard cut mode (`--compat milkdrop3`, or `--compat auto` on a MilkDrop 3 preset), Esc/Q
quit. All options: [`app.md`](../app.md).

The compatibility mode is picked per preset automatically (projectM or MilkDrop 3; MilkDrop 2 only as a fallback
for a preset projectM rejects because its code does not compile); `--compat projectm|milkdrop2|milkdrop3` fixes it.
