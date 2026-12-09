# AION 2 on the Pad 4: FEX crash handoff

State on 2026-12-08, for an agent who picks up the FEX side. AION 2 (Steam
app 3393110, Unreal Engine 5, NCGuard anti-cheat) runs on the OnePlus Pad 4
(`ssh iceland`) through Valve's ARM64 Steam, the FEX compat tool (app 3127680),
SteamLinuxRuntime_4 and GE-Proton11-17-x86_64. It reaches its own menus and
then crashes with access violations at garbage addresses. The goal is to find
which part of FEX translates something wrong, and fix it in our FEX.

## Rules

- Do not disassemble or otherwise analyse AION2.exe, NCGuard (bb64.dll) or
  any other game binary. Diagnose at the FEX, Wine and kernel level: FEX
  options, FEX's own code and instrumentation, Wine logs, crash reports.
- Our FEX patches stay in this repository. Nothing goes upstream (FEX forbids
  AI-written code).
- Never wait with `pgrep -f` / `pkill -f` patterns inside an `ssh '...'`
  string that also contain the game's name: the pattern matches the ssh
  shell itself and kills your session. Use the scripts here, copied to the
  Pad's home.
- Never leave `PROTON_LOG` on unattended (a crash loop once wrote 6 GB).
- One run takes about 3 minutes. Check in short steps (under a minute each)
  and take screenshots (`phonewave/tools/phone-shot iceland`); never wait
  blindly for minutes.
- The game drains the battery faster than the charger fills it. Check
  `/sys/class/power_supply/qcom-battmgr-bat/capacity` before long sessions.

## What is fixed already

1. Kernel: `CONFIG_PROC_MEM_ALWAYS_FORCE=y` in
   `linux-perpetua/arch/arm64/configs/mobile.config` (uncommitted), running as
   devices-535. Wine's WriteProcessMemory writes `/proc/PID/mem`; the v7.3
   default refused it.
2. FEX patch `recipes/denial-fex/cross-process-smc.patch` (uncommitted, not
   in the PKGBUILD yet). mtrack never sees writes from another process. Now
   every FEX listens on abstract socket `FEX-SMC-<pid>`, and x64
   pwrite64/pwritev/pwritev2 to `/proc/PID/mem` and process_vm_writev tell the
   target which range to invalidate. Test: `tests/fex-smc/xpatch.c` (static
   x86-64) prints "child: sees new code" under the patched FEX with default
   SMC checks.
3. FEX disk code cache deadlock, avoided with `FEX_DISKCACHE=0`, not fixed.
   Valve's compat tool turns DiskCache on (see Config below). DiskCache.Lookup
   in `CompileBlock` (FEXCore/Source/Interface/Core/Core.cpp, around line 876)
   reads guest code pages under a shared `CodeInvalidationMutex`. The
   anti-cheat makes pages inaccessible on the fly, so that read faults, the
   fault goes to the guest with the lock still held, and the next
   `mprotect` that needs an invalidation waits forever. Symptom: idle game,
   main thread in GuestMprotect -> InvalidateGuestCodeRange -> lock(), every
   other thread in lock_shared(); backtraces in `aion-bt-all.txt`. Clue in
   the Proton log: a guest read fault at a page-aligned address reported at
   an ntdll RIP. Fix to write: make that page read fault-safe (or skip the
   cache for pages that are not readable).

4. FEX SVE predicate corruption after `rdtscp` (`recipes/denial-fex/sve-predicate-after-syscall.patch`,
   uncommitted, not in the PKGBUILD yet). On Linux ARM64, `svc #0` discards all
   SVE predicate registers (`p0..p15`, plus upper Z bits on 256-bit SVE).
   `DEF_OP(ProcessorID)` (`MiscOps.cpp`) issued an inline `svc #0` (`SYS_getcpu`)
   and called `FillStaticRegs({.FPRs = false})`, which passed
   `.SetPredRegs = Options.FPRs` (`false`) to `FillSpecialRegs`, leaving
   `PRED_TMP_16B` (`p6`) zeroed until the next full `FillStaticRegs()`. On
   128-bit SVE hosts (Snapdragon 8 Elite), `psllq` (`VUShlSWide`) emits
   `movprfx` + merging-predicated `lsl zDst.d, p6/m, ...`, which became a
   no-op when `p6 == 0`. In OpenSSL `ssl_cipher_collect_ciphers` (`+0xbd19a00`),
   that left `{2, 3} << 5` unshifted, writing `co_list[1].next = RBX + 2`
   instead of `RBX + 0x40` and causing `ssl_create_cipher_list` (`+0xbd1a93b`)
   to read `node[0].cipher >> 16` (`0x6fffd9xx`). Fixed in
   `Arm64Emitter::FillStaticRegs`, `MiscOps.cpp`, and signal/pause return
   trampolines. Reproducer: `tests/fex-smc/sve-rdtscp.c` (prints `rdtscp=2`
   before fix, `rdtscp=64` after).
5. Denial X11 title NUL panic deployed to `iceland` (`denial 0.2.1.r781.g13b06986-1`).

## The open crash (RESOLVED)

The `HttpManagerThread` access violations (`0x6fffd9b3`, `0x6fffd96d`,
`0x0000725e`) were all caused by item 4 above (`sve-predicate-after-syscall.patch`).
With that patch deployed and default FEX settings (`FEX_DISKCACHE=0` only),
AION 2 logs in and enters the character lobby cleanly. Item 3 (DiskCache
deadlock) remains open; OOM at 3D lobby load is a separate Pad RAM limit
(~11 GB RAM + 5.5 GB swap vs GameThread + Turnip GEM + Steam webhelpers).

### Historical crash table (before fix)

| Run (crash folder) | Settings | Result |
|---|---|---|
| UECC-...0426A873..._0000, 20:20 | DiskCache off | AV reading 0x000000006fffd9b3, during loading |
| UECC-...3682E8BD..._0000, 20:49 | DiskCache off, clean Steam restart | AV reading 0x000000006fffd96d, during loading |
| UECC-...621C6E0D..._0000, 20:56 | DiskCache off, Multiblock off | reached Select Faction, then AV reading 0x000000000000725e |
| one run, 20:38 | DiskCache off | reached the title screen, then "Failed to reset Steam account linking" (NP:1138:100134); maybe unrelated |

- 0x6FFFD9B3 and 0x6FFFD96D look like a real address in the game's range
  (0x6FFFD9xxxxxx) with its low 16 bits cut off. The crash report's call
  stack is only `ntdll + ea94` repeated (nested exception dispatch).
- `FEX_MULTIBLOCK=0` only moved the crash.
- `FEX_SMCCHECKS=full` is not usable: two `winedevice.exe` processes (the
  anti-cheat's driver host) each spin a full core and the game never starts.
  So a "does full SMC fix it" test needs another way (see ideas).
- Normal start-up is very exception-heavy: a typical run logs about 18,000
  EXCEPTION_BREAKPOINT and 18,000 EXCEPTION_ACCESS_VIOLATION (the game
  decrypts its own code page by page from a vectored handler). FEX's SIGILL
  path reports trapno 0 (Wine logs "Got unexpected trap 0") but Wine still
  raises the right exception; not the cause.

### Ideas, cheapest first (one setting per run)

FEX options go in GE-Proton's `user_settings.py` (they pass through as
environment variables). Names and defaults are in
`FEXCore/Source/Interface/Config/Config.json.in`; check there before use.

1. `FEX_X87REDUCEDPRECISION=0`: Valve's compat tool config sets it to 1.
2. `FEX_HOSTFEATURES=disable<feature>`, one at a time, for features the Pad's
   CPU (Snapdragon 8 Elite, Oryon) has and FEX uses: `afp`, `rpres`, `flagm`,
   `flagm2`, `lrcpc2`, `cssc`, `sve`. AFP and RPRES change floating point
   results; LRCPC changes the load paths TSO uses.
3. TSO: `FEX_TSOENABLED`, `FEX_HALFBARRIERTSOENABLED=0`,
   `FEX_VECTORTSOENABLED=1`, `FEX_MEMCPYSETTSOENABLED=1`,
   `FEX_STRICTINPROCESSSPLITLOCKS=1`, `FEX_VOLATILEMETADATA=0`.
4. `FEX_MAXINST=1`: tiny blocks. Slow, but if the crash disappears the bug is
   in block-level optimisation (flags, register cache) and not one
   instruction.
5. Stale code inside the process: mtrack misses writes through a second
   mapping of the same physical page (Wine section views, shared memory).
   Check whether the game maps the same file or section twice with one view
   writable and one executable (`/proc/PID/maps` of the big AION2.exe
   process, the GameThread one, while it loads). If so, FEX needs to track
   aliases, and full SMC checks for just those ranges would test it.
6. Compare against the Proton log: `PROTON_LOG=1` (attended only) shows each
   exception with its RIP and registers. Find the first unhandled one (the
   last before `NCCrashReporter.dll` loads) and which module the RIP is in
   from the loaddll lines. Its registers are fine to read; disassembling the
   game code there is not.

## Where things are

| What | Where |
|---|---|
| FEX source (commit 76adaa0f, with our patch applied) | `~/.cache/denial-gaming/makepkg/denial-fex/src/FEX` on this computer |
| Build for the Steam compat tool | `~/.cache/denial-gaming/makepkg/denial-fex/src/build-steam` (BUILD_STEAM_SUPPORT=ON, no LTO). Build: `tools/buildwatch start fex-steam -- cmake --build build-steam --target FEX FEXServer`, then `tools/buildwatch wait fex-steam` (about 45 s) |
| Symbols | The link strips. For a symbolized twin with the same addresses: take the last command of `ninja -t commands Bin/FEX`, drop `-Xlinker --strip-all`, output `Bin/FEX.sym`; then `llvm-symbolizer --obj=Bin/FEX.sym` with offset = address minus the FEX load base from `/proc/PID/maps` |
| Backtraces on the Pad | `sudo -n gdb -p PID -batch -ex "thread apply all bt 25"` |
| Compat tool on the Pad | `~/.local/share/Steam/steamapps/common/FEX-Emu/usr/bin/`: `FEX` and `FEXServer` are ours (patched); Valve's are `FEX.valve`, `FEXServer.valve`. Install: `cat Bin/FEX \| ssh iceland 'cat > .../FEX.new && chmod +x .../FEX.new && mv -f .../FEX.new .../FEX'` (cp onto a running binary fails) |
| FEX config the compat tool uses | `~/.local/share/Steam/steamapps/compatdata/3393110/fex-emu/Config.json` (DiskCache 1, X87ReducedPrecision 1, RootFS `/usr/share/guestos/fex-mesa/`) |
| Proton settings | `~/.local/share/Steam/compatibilitytools.d/GE-Proton11-17-x86_64/user_settings.py`. Current: `FEX_DISKCACHE=0`, `PROTONFIXES_DISABLE=1`, `FEX_MULTIBLOCK=0`. Logging: add `"PROTON_LOG": "1", "PROTON_LOG_DIR": "/home/logix"`, log at `~/steam-3393110.log` |
| Crash reports | prefix `drive_c/users/steamuser/AppData/Local/AION2/Saved_Steam/Crashes/UECC-*/` (`CrashContext.runtime-xml`, `UEMinidump.dmp`) under `~/.local/share/Steam/steamapps/compatdata/3393110/pfx/` |
| Anti-cheat and game logs | same prefix: `AppData/Local/Temp/ncglog/ncg_*.log`, `AppData/Local/NCSOFT/NccrData/com.ncsoft.aion2global/*.breadcrumb.log`, `AppData/Local/AION2/Saved_Steam/Logs/` |
| Scripts (copy to the Pad's home, run with `sh`) | this folder: `aion-launch.sh` (launch and wait), `aion-stop.sh` (stop the game), `aion-restart.sh ""` (stop and relaunch), `aion-state.sh SECONDS` (wait until the game process is that old, print its threads), `steam-compat.sh APP TOOL` (set Steam's compat tool with Steam stopped) |
| Test programs | `tests/fex-smc/xpatch.c` (cross-process code patch), `tests/fex-smc/tfint3.c` (int3 under the trap flag; FEX matches native). Build `gcc -O2 -static` for x86-64; run on the Pad with `FEX_ROOTFS=/usr/share/guestos/fex-mesa .../usr/bin/FEX ./xpatch` |
| Findings so far | memory note `steam-proton-on-pad4` |

## Before each run

1. Stop Droidloom: `XDG_RUNTIME_DIR=/run/user/1000 systemctl --user stop
   droidloom-recovery.service droidloom.service`. The game needs over 5 GB of
   the Pad's 11 GB and the crash handler grows to 4.5 GB; with Android
   running, the kernel kills it. Something in the session target starts
   Droidloom again; check before each launch. Start it again when done.
2. Denial on the Pad still panics on X11 titles containing a NUL (fixed in
   Denial `dev` 13b06986, not deployed). Keep `PROTONFIXES_DISABLE=1`, or
   GE's Zenity dialog takes the whole session down.
3. `sudo modprobe ntsync` after each Pad boot (not autoloaded).
4. If Steam was killed (for example by the OOM killer), restart it with
   `steam-compat.sh 3393110 GE-Proton11-17-x86_64` before launching; a Steam
   with a dead web helper ignores launch requests.
