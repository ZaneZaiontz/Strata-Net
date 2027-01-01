# Strata across two or more PCs (remote stage)

> **Experimental and opt-in.** The Qwen3.8-Flash-Next family only. Measured on three PCs (Linux and Windows) with two
> models (RVN IQ3_S, Huihui UD-Q4_K_XL). Nothing changes unless the engine is started with `--remote-stage` or
> `--stage-worker`. How it works inside, every measurement and what is still open:
> [remote-stage/ENGINEERING.md](remote-stage/ENGINEERING.md). Raw numbers:
> [lask3802/Strata, branch remote-stage-data](https://github.com/lask3802/Strata/blob/remote-stage-data/bench/results/2026-10-10-remote-stage/README.md).

A layer split ([MULTI_GPU.md](MULTI_GPU.md)) runs layers 0 to K-1 on one card and K onward on the next, with one
hand-off per verify window. The remote stage puts the later layers in a **worker process on another PC** and does
that hand-off over TCP:

- the **main PC** runs layers 0 to K-1, the output head, the draft (MTP) layer, sampling and the API server;
- a **worker PC** runs layers K to 47 without the head (`strata --serve --stage-worker PORT --stage-begin K`), or a
  middle range that it hands on to the next worker (a relay);
- each PC keeps an expert cache for **its own layers only**, its own CPU expert pool, its own part of the session
  (the K/V of its attention layers, the state of its GDN layers), and loads only its own layers' experts into RAM.

What it buys: more VRAM for the expert cache and more RAM for the experts. What it costs: one network round trip per
verify window per worker, and every prompt chunk's rows over the network. Decode does not run on two PCs at once: a
window goes through the stages one after the other.

## When it helps (measured)

lask3802 measured three PCs on engine 0.1.41, 2026-10-09 and 2026-10-10: PC A with an RTX 3080 10 GB (the main PC),
PC B with an RTX 2080 Ti 11 GB and PC C with an RTX 3070 8 GB, on 1 GbE and 10 GbE. The rig, the settings and every
table are in [ENGINEERING.md, Measurements](remote-stage/ENGINEERING.md#measurements). In short:

- **Two PCs decoded 18-44% faster than the 3080 alone** with RVN IQ3_S: the two caches hold more of the experts.
- **Long prompts need a large chunk.** At 2048 every split read prompts slower than the 3080 alone; at 5888-8192 the
  split was faster from 32K on.
- **A Windows worker needs its clocks locked.** With the 3070's clocks left to the driver, a third PC made things
  slower. Locked, three PCs read 100K prompts the fastest of all (1,640 tok/s) and decoded about as fast as two
  ([below](#windows-lock-the-worker-gpus-clocks)).
- **A model too large for one 10 GB card** (Huihui UD-Q4_K_XL, 71.7 GiB of experts): two PCs decoded 42% faster and
  read prompts 2.2-3.6x faster, a 100K prompt in 88 s instead of 293. A third PC paid off for long prompts only.
- **Moving layers between three PCs did not help:** the time to fill the pipeline, not its slowest stage, set the
  speed.

The tables were not run again on later engines. The checks after each rebase are in ENGINEERING.md:
[0.1.42](remote-stage/ENGINEERING.md#after-the-rebase-onto-0142-2026-10-11),
[0.1.43](remote-stage/ENGINEERING.md#after-the-rebase-onto-0143-2026-10-12),
[0.1.43.1](remote-stage/ENGINEERING.md#after-the-rebase-onto-01431-2026-10-13),
[0.1.44.1](remote-stage/ENGINEERING.md#after-the-rebase-onto-01441-2026-10-14).

## Windows: lock the worker GPU's clocks

A worker's GPU is idle between its decode windows (the other stages run meanwhile: ~25-45 ms each window). The
Windows driver (WDDM; WSL2 runs through it too) lowers the clocks in that time; the Linux driver did not. Sampled every
100 ms through the same decode benchmark (RVN IQ3_S, layers 40-47 on the worker):

| worker GPU | P2 (full clocks) | memory clock | GPU wait per window (8 layers) | short decode |
|---|---:|---|---:|---:|
| RTX 3070, Windows, driver's choice | 6% of samples (P3 34%, P5 51%, P8 8%) | 810 MHz in 51% of samples, 5,001 in 35%, 6,801 in 6% | 11.9-22.2 ms | 33.8 |
| RTX 3070, Windows, `nvidia-smi -lgc 1500,1905 -lmc 7001,7001` | 100% | 6,801 MHz | 3.7-4.1 ms | 41.8 |
| RTX 2080 Ti, Linux | 100% | 6,800 MHz | 4.6-5.9 ms | 41.6-41.8 |

Prompt chunks (long, steady work) were barely affected: the 3070 on Windows read its 8 layers of a 5888-token chunk in
855-877 ms unlocked and 709-711 ms locked, the 2080 Ti in 1,044-1,143 ms. Locked, the 3070 drew 57 W on average
(151 W peak, 59 °C) during the run.

Locking needs an administrator. Either run `nvidia-smi -lgc MIN,MAX -lmc MIN,MAX` yourself before starting the worker
and `nvidia-smi -rgc -rmc` afterwards (a reboot resets them too), or give the node agent `"gpu_clocks"` and run it as
administrator: it locks them while a worker runs and resets them when none does. Under WSL2, lock them from Windows.
Pick values the card supports (`nvidia-smi -q -d SUPPORTED_CLOCKS`). This may also matter for cards in one Windows PC
with an in-process layer split; not measured.

## What you need

- **Linux or Windows on every PC.** Measured: Linux (a container and a host), Windows 11 native, and Windows 11
  through WSL2. A Windows build needs MSVC 2022 and the CUDA 13 toolkit; when installing only some of the toolkit's
  parts, include `crt` and `nvvm` (CUDA 13 ships them separately, and nvcc fails without them). Put `cudart64_13.dll`,
  `cublas64_13.dll` and `cublasLt64_13.dll` (in CUDA 13's `bin\x64`) next to `strata.exe`.
- **OpenSSL 1.1.1 or later when you build the engine** (the link's TLS): `libssl-dev` on Ubuntu / Debian; on Windows
  its static libraries (the full "Win64 OpenSSL" install, or vcpkg's `x64-windows-static`; point `OPENSSL_ROOT_DIR`
  at it), since an engine that needed an OpenSSL DLL would not start where that DLL is missing. A build without them
  runs everything else and refuses a remote stage with "this build has no TLS"; a release build
  (`STRATA_PORTABLE`) stops instead, unless `-DSTRATA_STAGE_TLS=OFF`.
- **An NVIDIA card the engine supports on every PC** (RTX 20 or newer); each PC's build covers its own card.
- **The same model on every PC:** the same pack directory (both sides compare a fingerprint of its `index.txt` and
  `native_experts.txt` and refuse a mismatch), the GGUF shards (a worker reads every shard's header and its own
  layers' tensors; `terminal/tools/stage_ship.py` sends just that), and the expert profile. The fingerprint covers the pack's
  index files, not the weights.
- **A native pack that takes its experts from the GGUF** (no `experts.bin`, no `--shared-expert-arena`): only that
  loader can hold a range of layers. Anything else stops at start with "a layer range needs a native pack read from
  its GGUF".
- **RAM for its own layers' experts** on each PC, pinned: 1.11 GiB a layer for RVN IQ3_S, 1.47-1.90 GiB for
  UD-Q4_K_XL. On Windows, Task Manager shows this as "shared GPU memory" (below).
- **A network the PCs share**, and the ports open: the worker's (7841 here) and, with the tools, the agent's (7840).
  - Windows: an inbound firewall rule for those TCP ports, limited to the local subnet.
  - WSL2: mirrored networking (`networkingMode=mirrored` in `.wslconfig`), and a Hyper-V firewall rule for the ports
    (`New-NetFirewallHyperVRule` with WSL's VM creator id). The WSL VM keeps the page cache of every file it read or
    wrote and does not give it back to Windows; cap its memory in `.wslconfig` and let the node agent drop the
    cache (its default).

## Two PCs

**1. A key on each PC.** The link is TLS 1.3, and each PC links only with the PCs whose certificate it holds
([Security](#security)). Make each PC's key once:

```
strata --stage-keygen /opt/strata/stage-tls pc-b      # on the worker PC; on the main PC: ... pc-a
```

The folder then holds `key.pem` (this PC's private key; it stays on this PC), `cert.pem` (its certificate, with the
name given and a SHA-256 fingerprint, also printed) and an empty `peers/`. Without a name the certificate holds the
PC's host name, and a TLS handshake shows the certificate to anyone who reaches the PC's agent's, engine's or an open
invite's port. Copy the main PC's `cert.pem` into the worker's `peers/` (as `pc-a.pem`) and the worker's into the main
PC's `peers/` (as `pc-b.pem`), by any route (scp, a USB stick): a certificate is not secret, but every certificate in a
`peers/` folder may link with that PC, so put only your own PCs' there. Compare the fingerprint the other PC printed
with the one in this PC's log when it first links (the log shows its first 16 hex digits).

**2. Start the worker first** (the worker PC, here 192.0.2.11, running layers 26-47):

```
export STRATA_STAGE_TLS=/opt/strata/stage-tls
export LD_LIBRARY_PATH=/opt/strata/bin       # where the engine's CUDA libraries are, if not installed system-wide
/opt/strata/bin/strata --serve --stage-worker 7841 --stage-begin 26 --stage-bind 192.0.2.11 \
  --pack /data/packs/<pack> \
  --native /data/models/<model>/<model>-00001-of-0000N.gguf \
  --ple-gguf /data/models/<model>/<model>-00002-of-0000N.gguf \
  --expert-profile /opt/strata/data/expert-profile.bin --expert-cache auto --prefill 5888 \
  --spec 4 --max-context 131072 --kv int8 --kv-resident 32768
```

On Windows the same arguments go to `strata.exe` (`set STRATA_STAGE_TLS=%USERPROFILE%\strata\stage-tls` first). It is ready
when the log says `strata stage worker: listening on 192.0.2.11:7841 (TLS 1.3: this PC is pc-b SHA256:1f0c9a7d5e2b8346;
2 certificates accepted)` (its own and pc-a's). It runs without stdin and serves one main
process at a time; when the main process goes away it waits for the next one. The worker does not read the PLE table
(layer 1 always runs on the main PC), but the argument checks still want `--ple-gguf` or a shard that holds it.

**3. Then the main PC.** Add these to the model's config (`strata-*.json`, `"args"`), and its key folder to `"env"`:

```json
"args": [ "...the model's usual args...",
          "--prefill", "5888",
          "--layer-split", "26", "--split-device", "0", "--remote-stage", "192.0.2.11:7841" ],
"env": { "STRATA_STAGE_TLS": "/opt/strata/stage-tls" }
```

Then start the server as usual. `--layer-split K --split-device 0` keeps the head on this card and sends layers K
onward to the worker. Keep the split in `"args"` (the config's `"layer_split"` key is for cards in one PC);
`--conversation-cache-mib` may stay: a remote main process turns conversation parking off and says so in one line.
The main process connects once, at start, and stops if the worker is not listening. The log then says:

```
strata generate: remote stage: conversation checkpoints are off, every prompt is read from token 0
strata generate: remote stage: this process holds layers 0-25, the rest on 192.0.2.11:7841
strata serve: layer split: layers 0-25 (CUDA0), 26-47 (192.0.2.11:7841), the head (CUDA0), one hand-off per window
strata serve: remote stage: TLS 1.3, this PC is "pc-a" SHA256:8b51e2c04d9f6a13, 2 certificates accepted
strata serve: remote stage 192.0.2.11:7841: layers 26-47 there (prompt chunk 5888, context 131072; pc-b (SHA256:1f0c9a7d5e2b8346), TLSv1.3 TLS_AES_128_GCM_SHA256)
```

The worker's log names the main process the same way: `main process 192.0.2.10 (pc-a (SHA256:8b51e2c04d9f6a13),
TLSv1.3 TLS_AES_128_GCM_SHA256): layers 26.. here`.

**What must agree** (each side checks the other's hello and says which number differs): the model pack, `--kv`, and
K (`--layer-split K` on the main PC, `--stage-begin K` on the worker). The worker's `--prefill`, `--max-context` and
`--spec` must be at least the main process's. Everything else is each PC's own choice: `--expert-cache`,
`--kv-resident`, `--vram-reserve-mib`, the CPU threads. A worker takes no `--mtp`: the draft layer runs in the main
process, with the head (a worker started with it stops and says so).
The K/V check covers `--kv` only, not `STRATA_KV_ROT`: no K/V bytes cross the link (the messages carry tokens, the
hand-off rows, image positions and checkpoint ids; each side keeps its own layers' K/V and checkpoint parts).

`STRATA_ROUTE_TAIL_SKIP` changes answers and its default differs by build and by card: 7 on CUDA serve since 0.1.42,
and since 0.1.43 also on RDNA 4 (HIP), but off when 90% or more of the experts are in the GPU cache (60% on a HIP
layer split, which a remote main counts as; `STRATA_TAIL_SKIP_MAX_CACHED` moves the line; on a remote stage
the main process counts its own layers' experts, the nearest it can see to the whole split's). So the main process's
rank goes in the hello and every worker uses it, as the stages of a split in one process share one rank (a worker says
so in one line when its own differed). The other routing variables that change answers
(`STRATA_ROUTE_PRIOR`, `STRATA_ROUTE_RESIDENT` and their kin) are not sent: set them alike on every PC.

### Several graphics cards in the main PC

The main process can run its layers over several graphics cards of its PC before the hand-off. List every cut, the
worker's first layer last, and one card fewer than cuts in `--split-device`:

```
"gpu": [0, 1],
"args": [ ..., "--layer-split", "8,30", "--split-device", "1", "--remote-stage", "192.0.2.11:7841" ]
```

CUDA0 runs layers 0-7, CUDA1 runs 8-29 with the head and the draft layer, the worker runs 30 onward. `"gpu"` sets the
card order (nvidia-smi numbers): the last card holds the head and the draft layer, so put the larger card last.
`--layer-split K --split-device 0` is the one-card form. The worker sees no difference: the hello carries the last
cut.

```
strata generate: remote stage: parking, session files and --pipeline-windows are off (not supported on several GPUs yet)
strata serve: layer split: layers 0-7 (CUDA0), 8-29 (CUDA1), 30-47 (192.0.2.11:7841), the head (CUDA1), one hand-off per window
```

- Off on such a main, with that line: parking, session files and `--pipeline-windows`. Conversation checkpoints work as
  with one card (`--prompt-cache N`): each card keeps its own layers' part, as on a plain layer split, and the worker
  keeps its part. With parking off, a switch to another conversation reads that conversation from token 0. A worker on
  several cards keeps no checkpoints yet, so it refuses a main with `--prompt-cache N`.
  Refused at start: `--layer-split auto`, `STRATA_SPLIT_OVERLAP` and `--loop-adapter`.
- The last card's reserve is the one a one-card main keeps on its card. `--vram-reserve-later-mib N` sets the reserve
  of every card after the first by hand (default: `--vram-reserve-mib`). On the last card N is the whole floor, as
  `--vram-reserve-mib` is on one card.
- In a pool the main PC's second usable card is on unless you switch it off on the Map: the next Apply writes these
  flags, with the cut between the cards by SMs and top clock, each card within its share of the VRAM.
- **With a NemoChonk model** one of the main PC's two cards can hold only experts. `"gpu"` then names the card with the
  layers first, and the flags are `--layer-split K --split-device 0 --peer-device 1 --peer-direct 1`: that card runs
  layers 0 to K-1 and the head, and the second card only holds experts for it. There `--vram-reserve-mib`
  counts for both cards, and `--vram-reserve-later-mib` is not used. Main PC alone keeps both cards that way
  when you picked both, or with nothing picked when its run config already names both. The pool sets these four flags
  itself, so the next Apply replaces any values of your own. A member with two cards still shares its layers between
  them.
  `"expert_card"` in the cluster file's `"main"` block, beside `"cards"`, says which card holds the experts: a card's
  number, `"none"` (both share the layers, with the flags above and no `--peer-*`; alone the larger card runs them all),
  or left out for the pool's own pick. That is the smaller card, or shared layers when the model's facts say that the
  larger card cannot hold them. A number that is not one of two cards in use counts as left out.
- With `STRATA_REMOTE_TIMING=1` every card prints its own time per prompt chunk (`strata prefill: CUDA0 layers 0-7,
  ...`); the last card's line is the sending line, with its card at the end.

### Several graphics cards in a worker PC

A worker can run its layers over several cards of its PC too. List cuts inside its own layers and one later card per
cut in `--split-device`; CUDA0 runs from `--stage-begin` to the first cut:

```
strata --serve --gpu 1,0 --stage-worker 7841 --stage-begin 18 --layer-split 45 --split-device 1 ...
```

`--gpu` sets the card order in nvidia-smi numbers: here card 1 is CUDA0 and runs layers 18-44, card 0 is CUDA1 and
runs 45 onward. The main process sees no difference.

```
strata stage worker: layers on 2 GPUs, so no conversation checkpoints, parked conversations or session files yet (a main process with --prompt-cache N is refused at its hello)
```

- Refused at start: `--layer-split auto`, a cut outside the worker's own layers, GPU 0 in `--split-device`, and
  `STRATA_SPLIT_OVERLAP`.
- In a pool a PC's second usable card is on unless you switch it off on the Map, and the next Apply starts the
  worker on both. A relay worker (`--stage-end`) on several cards has not been run: the pool keeps a relay on one card
  and refuses two you picked.
- Use one card when one card holds the worker's layers. An RTX 3080 10 GB with an RTX 3070 8 GB gave the same answers
  as the RTX 3080 alone but decoded about 9% slower.

## Join with an invite

The steps of a join, from the invite to the approve, are in [POOLS.md, By hand](POOLS.md#by-hand). This part is
what `stage_join.py` does underneath.

`terminal/tools/stage_join.py` does step 1 above and a worker's `node.json` without copying anything by hand. **This
changes the join for anyone who used it before:** a PC that joins is no longer trusted at once but waits until the main
PC's admin runs `stage_join.py approve`, and `invite` needs `--cluster`. Both PCs need this version for a join: a main
PC from before it refuses a new PC with the "used, expired or cancelled" line.

Its commands on the main PC, once a PC has joined:

```
python tools/stage_join.py list pool/cluster.json                       # the members and the waiting PCs
python tools/stage_join.py approve 0123456789abcdef pool/cluster.json   # the waiting PC becomes a member
python tools/stage_join.py refuse 0123456789abcdef pool/cluster.json    # the waiting PC is dropped
python tools/stage_join.py rename 0123456789abcdef "Server 2" pool/cluster.json
python tools/stage_join.py remove 0123456789abcdef pool/cluster.json --config pool/main.json
```

The server does each of these as well, for the main PC and its LAN: see [Members](#members-post-poolmembers).

Both sides use `~/strata-node/node.json` unless given another (its `tls_dir`, else `stage-tls/` next to it) and make
the key with this install's engine when there is none: node.json's `exe`, else `terminal/engine/`. For an engine
somewhere else, give it to either command as `--exe ENGINE`; `join` writes it into a new `node.json`. `list`,
`approve`, `refuse`, `remove` and `rename` use the cluster file's `tls_dir` (`STRATA_STAGE_TLS` wins). `invite`
makes a missing cluster file with its own key folder as `tls_dir`, and refuses a cluster file that names another key
folder (or none), so the join checks the same `peers/` that `approve` writes to. Keep one cluster file per folder:
`members.json` and `members.lock` belong to the folder, so two cluster files there would share them.

**What waits where.** A PC that joined waits in `members.json`, beside the cluster file, as `"waiting"`: its name (`PC
2`, `PC 3` and so on, never its host name), its certificate, its agent address, when it joined and its join's random
value (what its code is made from). Nothing else changes
on the main PC: its certificate is in no folder of the key folder and the PC is not in `cluster.json`, so no engine or
agent here trusts it, and `stage_tune.py start` refuses it with one line. The join keeps the certificate as one plain
copy, written again from its own bytes, and refuses one with bytes after it. `approve` checks that stored copy again,
writes the PC into `cluster.json`'s `nodes` (its name, its certificate's `fingerprint`, `"agent":
"https://ADDRESS:7840"`, `"host": "ADDRESS"` and `"port": 7841`), then puts the same copy in `peers/`, then drops the
waiting entry. It refuses a removed PC and a PC whose agent address is already a member's. `refuse` drops the waiting
entry and nothing else; the refused PC keeps the main PC as its overseer until its owner deletes that certificate. A
join is refused, with the listener's usual answer, when the certificate is the main PC's own, in its `peers/`, waiting
already (unless the join asks for a code: then its entry is made again from this join alone, value, agent address,
name and time, so an approve never trusts an address from an earlier join), removed, or in
`cluster.json` already. One invite takes at most 64 joins, joins again included.

The worker has the main PC's certificate in `peers/` and in `overseers/` as soon as it joined, so only the main PC
drives its agent, and a `node.json` if it had none. A `node.json` it had keeps everything but a `bind` or
`agent_bind` that names another specific address: those become the address the join went out on, the one the main PC
reaches. An empty one or `0.0.0.0` already listens there and is kept, and a join over loopback (a tunnel, a test)
changes nothing unless `join --address HOST` is given. Then `bind` becomes HOST when it is an address this PC can
listen on, else `0.0.0.0`; a new `node.json` takes the same. `join` prints each change; restart the agent afterwards,
since it reads `node.json` only when it starts. `--address` is what the worker connects to: a LAN address, a
forwarded port or a tailnet address (`HOST:PORT`, IPv4, port 7839 by default). The listener runs only while an invite
waits, and the joining PC must reach it: open the main PC's invite port (`JOIN_PORT` in `stage_join.py`, 7839, or the
port given in `--address`) in its firewall for the join. Once an invite is used, has run out or was cancelled,
nothing listens there either, so a join that cannot connect names both causes and what to do for each: a new invite,
or that port opened or tunnelled. It takes at most 16 connections at once and 2 from one
address, and cuts each off 15 s after it came, so a stranger who sends slowly cannot keep the joining PC out for the
hour.

The member tells the main PC where its agent is: the address its join went out on, unless it gives `join --address
HOST`. A member behind NAT, reached through a forwarded port, passes its public name or address that way; its
`bind` stays the local address it listens on.

**Removing a member.** `remove` takes a member out on the main PC's side: it adds its fingerprint to `members.json`'s
`"removed"`, then deletes its certificate from every file of `peers/` (other certificates in a shared file stay), then
its entry in `cluster.json`, then its facts and links in the `check.json` beside it. A member that serves is refused:
give the run config that serves now with `--config`, and a member in its `"pool_members"` is not removed, or give
`--not-serving` when no running layout uses it. A run config without `"pool_members"` does not say who serves, so
`remove` stops and says so. The main PC itself cannot be removed. Engines that run now read `peers/` when they started,
so they still accept the removed PC until they restart, and the other members keep their own copy of its certificate
until it is deleted there by hand (a removal from the server also takes it out of their `link-test/`, and out of
the `peers/` where an apply handed it to a neighbour). A removed PC cannot join again with the same certificate.

**Names.** `rename` takes 1 to 32 letters, digits, spaces, dots, dashes or underscores, not starting or ending with a
space, not 16 hex characters (that reads as an id), not `Main PC` and not a name another member or waiting PC has. A
`--members` list with the old name stops working.

Every change to `members.json` reads and writes it whole while it holds `members.lock` beside it, so two commands at
once cannot lose each other's change. Keep the cluster file's folder on a local drive, not a network folder:
`members.lock` is the system's file lock, and on a network folder it may not keep two writers apart. A command cut off
half way (a crash, a power cut) is finished the next time `invite`, `list`, `approve`, `refuse`, `remove` or `rename`
runs, which prints a line for it: an approved PC whose certificate did not reach `peers/` gets it, and a removed PC's
certificate and entry are deleted, also a copy of its certificate put back in `peers/` by hand.

No `"ship": true` is written: over the internet a member downloads the model itself with `stage_fetch.py` (below)
instead of receiving it from the main PC. `approve` prints that command for the PC, with `--cluster` so the model
lands in its entry. Given the run config this PC serves the model with (`approve ID pool/cluster.json --config
RUN_CONFIG`, else the cluster file's `main` block's `config`), the command is whole: the repository from the folder
setup keeps `--native` in (`models/<owner>--<name>/`) with setup's pinned commit (a repository setup does not
pin gets a note to add the commit this PC's files came from, or the PCs report a pack mismatch), the shards as a pattern of `--native`'s name, `--pack`,
`--compat-bf16` when the pack's `conversions.json` says it was built with it, and `--profile` from
`--expert-profile`. What it cannot read is printed as a placeholder with what goes there. A `--config` that cannot be
read approves nothing; a `main` block's config that cannot be read only leaves the placeholders. The tuner and the planner
still need the file's `main` block and each PC's `ram_keep_mib`.

**Over Tailscale:** [POOLS.md, Over the internet](POOLS.md#over-the-internet).

The invite is a secret until it is used: whoever has it can join first, and then waits for approval like anyone. The
worker checks the main PC's certificate against the fingerprint in the invite, so nobody in between can stand in for
it, but a worker that joins someone else's invite is driven by them: joining decides who drives this PC, so `join`
stops on a PC whose `overseers/` already holds a certificate. On a PC that has `peers/` but no `overseers/` yet, every
PC in `peers/` drives its agent until the join; afterwards only the inviting PC does. `join` names the certificates in
`peers/` that lose that before it sends the request (they still link with the PC's workers). The firewall rules for
the ports and starting the agent with the PC are still manual.

## Download the model on each PC

Shipping a whole model from the main PC is slow over a home upload link. Instead, each PC's agent can download the
model from Hugging Face itself. On the main PC:

```
python tools/stage_fetch.py start --agent https://HOST:7840 [--agent ...] REPO[@COMMIT] 'UD-IQ4_XS/*.gguf' \
    --pack PACK [--compat-bf16] --profile expert-profile.bin [--cluster pool/cluster.json]
python tools/stage_fetch.py status --agent https://HOST:7840 --watch
python tools/stage_fetch.py cancel --agent https://HOST:7840
```

`start` matches the patterns against the repository's files at one commit (setup's pinned one for that repository,
else its current one) and sends each agent the exact list. The agent downloads the files into
`data_dir/models/<owner>--<name>/` under their Hugging Face names, one job at a time, and checks each file against
the size and SHA-256 that huggingface.co's API gives for that commit. `start` follows the agents until they finish;
Ctrl+C stops following, not the downloads. A stopped download resumes when the same `start` is run again, and files
already checked are skipped. Less than 10 GiB left free after the download is refused before anything is written.
`python tools/stage_fetch.py get REPO@COMMIT FILE... --data-dir DIR` does the same on the PC where it runs.

The check protects the transfer: the files are the ones the repository holds at that commit, whatever mirror or CDN
served them. It says nothing about the content, since the repository's owner chose both the bytes and the hash.
Whoever picks the repository picks what the PCs run.

`--pack PACK` has each PC build the engine's pack in `data_dir/packs/PACK` once every file has passed its check, with
its own `tools/iq_pack.py` (setup's step, about 30 seconds, numpy needed: `"python"` in node.json picks the agent's
Python). Pass `--compat-bf16` when setup's pack for that model uses it (UD-Q4_K_XL, Gyro); the wrong choice shows up
as a pack mismatch when the PCs link, not as wrong answers. `--profile NAME` copies the install's `data/NAME` to
`data_dir/data/`. A `/start` then names `{"dir": "<owner>--<name>", "native": "<shard 1>", "pack": PACK, "profile":
NAME}` (the job's `"model"` when it is done). With `--cluster pool/cluster.json` too, `start` writes that into the
member's entry there as `"model"` once its download is done, under the members lock, and only for an approved member
(one whose certificate is in `peers/`); a download that failed, or one Ctrl+C stopped following, writes nothing. The same `start` run again then writes
it, after a new job that checks every file again (none is downloaded) and rebuilds the pack, which replaces the pack a
running worker uses. The pack is built in a new folder that replaces the old one of that name only when it is whole. A pack that cannot be built fails the job with one line and keeps the downloaded files
and the old pack.

Only a PC in the agent's `overseers/` (or the PC itself) may use `/fetch`. Downloads are on for a node.json without
the setting: the main PC can make it download any public model repository. A join writes `"allow_fetch": false`
into a new node.json unless the join tool gets `--download`. To turn downloads off, put `"allow_fetch": false` in
node.json; `STRATA_NO_ACQUIRE` in the agent's environment turns them off too. Only public repositories work (no token is sent).

If the agent stops, its download stops too. On Windows a killed agent takes its download with it. On Linux the
download ends at its next progress line, about every 2 s while a large file downloads; in the worst case a download
that is checking a file's SHA-256, or fetching a file under 256 MB in one stream, runs on until that file is done.
Until it ends, a new `/fetch` into the same folder fails with "still running".

## From a join to a serving pool

The steps are in [POOLS.md, By hand](POOLS.md#by-hand), steps 1 to 6, or the Pools page does them
([POOLS.md, On a LAN](POOLS.md#on-a-lan)). This part is what `stage_tune.py start` does.

`stage_tune.py start` takes the split you give it instead of tuning one. It checks the split first (whole numbers,
each above the one before, inside the model's layers, one for each member that serves) and that the run config names
an engine. Then it asks each of those members' agents for `/info`, writes `pool/main.json` (the run config given with
`--config`, else cluster.json's `main` block, with `--layer-split`, `--remote-stage`, `STRATA_STAGE_TLS` and
`"stage_agents"` naming each member's own agent address) and `pool/nodes.json`, starts each member's worker through its agent as `apply` does, and
prints the command that serves `pool/main.json`. It does not start the server. The server, once it is up with a run
config that names a pool, prints the Pools page's address (`open http://127.0.0.1:8095/#pool for the Pools page`).

Every member of cluster.json serves unless `--members NAME[,NAME...]` names the ones that do, by their names in
cluster.json and in chain order: `--layer-split 30 --members "PC B"` serves on this PC and PC B only. Only the named
members are asked for `/info`, counted for the split, written to `nodes.json` and started. The others are standby
members: a PC that joined, say for its link tests, and holds no layers. They stay in cluster.json, so the Pools page
still shows their facts and tests their links, and it lists them under Standby. A name cluster.json does not have, or
one given twice, stops `start` with one line, and so does a split with fewer cuts than members (without `--members`,
that line names it). So does a member that serves while its certificate is not in this PC's `peers/`, a PC that joined
and waits for approval or one that was removed, before any agent is asked or anything written:

```
stage_tune: PC 3 is not trusted by this PC: its certificate is not in /path/to/stage-tls/peers (a PC that joined waits for stage_join.py approve)
```

The main's settings that a worker must agree on go to it with each start: `--kv`, `--spec` and `--vision` from the run
config, after the member's own `node.json` `args`, so the main's value wins; the prompt chunk and `--max-context` go
too. `pool/main.json` also names the cluster file as `"pool"`, for the [Pools page](#the-pools-page-get-pool), with
every cut of the chain as `"pool_cuts"`, the ids of the members it started, in chain order, as `"pool_members"` (a PC's
id is the first 16 hex characters of its certificate's fingerprint), the model's facts for its estimates as
`"pool_facts"` and the K/V copy each PC pins per layer as `"pool_node_facts"` (`{"kv_host_layer": N}`, a node fact the
planner would refuse as a model fact). A run config without `"pool_members"` (an older one, or one written by hand)
reads as every member of cluster.json serving while the engine has a `--remote-stage`, and as this PC serving alone
without one. An older run config has no `"pool_node_facts"` either, and then what-if rows leave the K/V copies out (the
server's log says so once) until `stage_tune.py start` writes it again. The cuts and
facts are read here, before the server starts, because `strata --plan-sizes` runs the engine's PCIe probe, which takes a
CUDA context and 256 MiB of VRAM; when they cannot be read `start` says so and goes on without them. The engine args
they were read with are saved beside them as `"pool_args"`; when the config's own `"args"` differ from them later by
more than the layout flags (`--layer-split`, `--split-device`, `--remote-stage`, and for a NemoChonk model
`--peer-device` and `--peer-direct`), the server hands no measured figure to
the estimates. The member's worker runs the model its cluster.json entry names as `"model"` (a model in its data folder,
written as a `/start` names one: the `"model"` of its `/fetch` job, which `stage_fetch.py start --cluster` writes),
else the one its `node.json` names (`pack`,
`native`, `expert_profile`); with neither, its agent refuses and `start` stops with a line that says both ways. An entry
can still name the model the pool ran before (another `"native"` file name than the main's, or a `"pack"` on one side
only). Its worker then gets the main's own names. When any
start fails, `start` stops the workers this run already started, by agent and port. It also stops the failing member's
port when that start may have changed it: the agent's answer names the port (it took the port, then the worker did not
come up), or no answer came at all (a timeout, say, and the worker can still come up). A start the agent refused without
taking the port leaves the old worker there running, so a pool that served before keeps serving when the first start is
refused. `start` names each worker it stopped (or that still runs, when its agent did not stop it). A pool's `main.json`
can be given as the run config with `--config`: its `--conversation-cache-mib` and other settings are kept and its
layout flags replaced, not repeated, and `start` reads the model's facts again.

Before any worker starts, `start` (and `apply`) checks that each member holds every byte its new layers need. A member's
files can be a shipped part (`stage_ship.py`): sparse files holding only some layers. A hole reads as zeros, so a worker
started on layers it was not sent would load zeros and answer wrong without an error. For each member whose entry names
a `"model"`, `start` reads the headers of the model files `main.json` runs (`--native` and the shards beside it,
`--pack`, `--expert-profile`, relative to its `cwd`; no model data) and asks the member's agent for `/ranges` of each
file it needs: every shard, every pack file and the profile. The profile is `data/expert-profile.bin` when the entry
names no `"profile"`, whatever the member's own `node.json` sets, so an entry with a `"model"` should name its
`"profile"`. A file passes when its size is the main's and it is whole, or when it is a shipped part of the same file
whose ranges cover the header, the tensors of those layers and the non-layer tensors (all of a pack or profile file).
Nothing is copied. If a file does not pass, `start` stops with one line and writes nothing, so the output folder stays
as it was:

```
stage_tune: PC B not started on layers 30-47: models/owner--name/m-00002-of-00004.gguf lacks bytes these layers need
```

Each file it lacks says why: `is not there`, `has another size`, `is part of another copy` or `lacks bytes these layers
need` (at most three, then `and N more`); ship the layers (`stage_ship.py`) and run `start` again. An answer from the
agent that cannot be read stops it with one line, and so does a `"model"` without a `"dir"` (in `apply`, which runs
`nodes.json` as it is, also one that is not the main's), and a run config without `--native`, `--pack` or
`--expert-profile`. An agent from before this check does not answer `"recorded"`, so `start` refuses that
member whenever its entry names a `"model"`, with `its agent is too old to say which parts of its files it holds: update it to this PC's release`: update
the member's release. A member whose entry names no `"model"` runs the model its own `node.json` names, which the main
cannot see: `start` prints `NAME: its model is set in its own node.json, so this PC cannot check that its drive holds
its layers` and goes on as before. When every worker runs, a leftover `apply.json` in the output folder (the record of a
layout change that was cut off) is removed.

When a member's host, or the address its name resolves to, is not a loopback, private (RFC 1918) or link-local
address, a tailnet address included, `start` writes `STRATA_REMOTE_ROWS=bf16` into `main.json`'s env and says so:
the rows cross at half the bytes, and answers differ only in rounding. It also notes `"pool_rows": "bf16"`, so a
later `start` or apply with every member on the LAN takes that bf16 out again. Only the run config decides: any
other `STRATA_REMOTE_ROWS` key in its env, even an empty one, is left as it is, so for fp32 over the internet put
`"STRATA_REMOTE_ROWS": "fp32"` there, and to keep bf16 on the LAN delete `"pool_rows"`. `--layer-split K1,K2` with
two members makes the first a relay.
`python tools/stage_tune.py stop pool/cluster.json pool` stops the workers that `start` started, each on its own
port (from `pool/nodes.json`); other workers on those PCs keep running.

Once the server serves `pool/main.json`, another layout of the cluster's PCs (other cuts, another member) can be saved
on the Pools page and applied through `POST /pool/apply`, without the command line: see
[Applying a layout](#applying-a-layout-post-poolapply).

## More than two PCs (relay workers)

A middle worker runs a range of layers and hands its rows to the next worker; the next worker's reply comes back
through it: main -> B -> C -> B -> main. The main process is configured exactly as for two PCs (it sees one worker).
Start the **last** worker first; a relay worker connects to the next one when it starts (it retries for a minute).

```
# PC C, layers 40-47:
strata --serve --stage-worker 7841 --stage-begin 40 ...model and context args as above...
# PC B, layers 24-39, relaying to C:
strata --serve --stage-worker 7841 --stage-begin 24 --stage-end 40 --stage-next 192.0.2.12:7841 ...
# PC A (main), layers 0-23: --layer-split 24 --split-device 0 --remote-stage 192.0.2.11:7841
```

Measured with three PCs ([ENGINEERING.md](remote-stage/ENGINEERING.md#three-pcs-rvn-iq3_s-2026-10-09)). A relay carries every prompt chunk and every window twice, so give it the
fastest link: on 1 GbE the relay's link was the limit.

Each PC needs the certificates of the PCs it links with: here B holds A's and C's, A and C hold B's (the node agents'
clients count too: a PC that ships or tunes needs its certificate on every node). Holding every PC's on every PC is
also fine.

A PC that joined with an invite holds only the main PC's certificate in its `peers/`; the other members' certificates
that the server hands out for link tests go into its `link-test/`, which no engine reads. When the Pools page applies or
compares a layout and every other check has passed, the server gives each worker the certificates of its neighbours in
the chain that its `peers/` lacks, through the agent's `POST /trust` with `"peers": true`. It does this only when the
apply or comparison was started under the same rule as managing members (the main PC or its LAN, see
[Members](#members-post-poolmembers)); started from anywhere else, it is refused with "Server 2 and PC 3 are neighbours
in this layout but do not hold each other's cert.pem yet, ...: start it from there once, or copy them by hand". That
rule is a choice made for the owner, who can change it. It sends only the certificate of an approved member, from the
main PC's own `peers/`, matched by the fingerprint of that member's cluster entry, and only to a member whose agent
takes orders from the main PC. A member that refuses or does not answer stops the apply with "PC 3 did not take the
certificates of its neighbours in this layout: ...", and the members before it in the chain keep what they were given.
An agent too old to take `"peers"` writes them into its `link-test/` instead, so its neighbours still do not link: the
apply is refused ("... were sent each other's cert.pem but still cannot link: update their agents, ...") and the copy by
hand is still needed. A PC in a member's `peers/` may also drive that member's worker as its main process, so the Pools
page then no longer shows the line that members take orders only from this PC and themselves. A handed-out certificate
stays when the layout changes, and is taken back when its PC is removed from the pool; a copy made by hand is not
(unless it is named exactly as `/trust` names one), so it has to be deleted there by hand.

## Images (`--vision`)

Pictures work on a split as on one card ([DETAILS.md](DETAILS.md#images-vision)): the main PC's server config has its
usual `"vision"` section, and the encoder (`strata-vision` and the mmproj file) runs on the main PC only. **Start
every worker with `--vision` too.** A worker needs no encoder; the flag gives it a position table. With the node
agent, put `"--vision"` in the worker's `"extra"` (for the tuner, in the node's `"extra"`).

Why the worker needs it: a picture's tokens enter at layer 0, on the main PC, but every attention layer rotates each
cell by its position, and this model places a picture's cells on a (t, h, w) grid and every token after the picture
by the picture's extent, not by its token count. So before each request with a picture, the main process sends the
worker its position table (12 bytes a cell, for the cells the request can reach); a relay worker passes it on. The
first text request after a picture sends "plain positions again" (no table); other text requests send nothing.

The hello checks it: a worker without `--vision` refuses a main process with it. A worker with `--vision` serves a
main process without it.

## Options

| flag or variable | where | what it does |
|---|---|---|
| `--remote-stage HOST:PORT` | main | the (first) worker's address. Needs `--serve` and `--layer-split K --split-device 0`, or the form for several cards |
| `--layer-split K --split-device 0` | main | K is the first layer the worker runs (2 or more): this PC runs 0 to K-1 and the head |
| `--layer-split K1[,K2..],K --split-device D1[,D2..]` | main | the same over several cards of this PC: CUDA0 runs 0 to K1-1, D1 the next range, the last card up to K-1 and the head ([Several graphics cards in the main PC](#several-graphics-cards-in-the-main-pc)) |
| `--vram-reserve-later-mib N` | main | the reserve of every card after the first, with several cards (default: `--vram-reserve-mib`) |
| `--stage-worker PORT` | worker | serve a main process on this TCP port instead of stdin. Needs `--serve`. With `--layer-split`: [Several graphics cards in a worker PC](#several-graphics-cards-in-a-worker-pc) |
| `--stage-begin K` | worker | the first layer this worker runs: the main process's K (or the previous relay's `--stage-end`); 2 or more, below the layer count |
| `--stage-end K2`, `--stage-next HOST:PORT` | relay worker | run layers K to K2-1 and hand the rest to the worker at HOST:PORT. Both or neither |
| `--stage-bind ADDR` | worker | the address to listen on (default: every interface, IPv4 and IPv6) |
| `STRATA_STAGE_TLS=DIR` | every PC | this PC's key folder: `key.pem`, `cert.pem` and `peers/` (`*.pem`, `*.crt`). Required: without it a remote stage does not start. Read at start; restart a stage after changing `peers/` |
| `strata --stage-keygen DIR [NAME]` | every PC | make DIR's key and certificate (Ed25519, NAME or the PC's host name) and an empty `peers/`, and make DIR this user's alone (mode 0700; on Windows only this user, SYSTEM and Administrators). DIR must be new or empty, this user's own (another user's folder is refused; on Windows one the Administrators own is accepted too), not held open by a process that may move it, and not a link or, on Windows, a junction (a folder holding other files is refused, its permissions left as they were; what a keygen left once its `key.pem` was removed, a `cert.pem` and an empty `peers/`, is not in the way: both are made again), and it never overwrites a key |
| `STRATA_STAGE_TOKEN` | | no longer used (it was the shared secret before TLS): a stage that finds it says so and goes on |
| `STRATA_REMOTE_ROWS=fp32\|bf16` | main | the format of the rows on the link: the verify windows' (both ways), the prompt rows going to the worker, and the prompt rows coming back, which only the drafter reads. It sets all three; `STRATA_REMOTE_ROWS_WINDOW`, `STRATA_REMOTE_ROWS_PROMPT` and `STRATA_REMOTE_ROWS_DRAFT` set one each. Default: fp32, except the rows coming back, bf16 (half the bytes; the answers change no more than between two runs). bf16 on the other two changes answers a little and helps on a slow link. A worker takes what its main process asks for; one of 0.1.62 or earlier gets fp32 on every stream unless all three ask for bf16 ([ENGINEERING.md](remote-stage/ENGINEERING.md#row-formats-per-stream-2026-11-20)) |
| `STRATA_REMOTE_TIMING=1` | any | per-stage timing lines: each prompt chunk, and every 64 windows (see below) |
| `STRATA_ADAPT_OVERLAP=1` | any | let the adaptive tier's copies land while the next window runs (opt-in on every PC since 0.1.43.1). On a worker it was not measured faster ([ENGINEERING.md](remote-stage/ENGINEERING.md#after-the-rebase-onto-0143-2026-10-12)) |
| `STRATA_REMOTE_TIMEOUT_S` | any | seconds a send or receive may block before the link counts as dead (default 300). After the hello, a worker waits for the next message without a limit. The engine's watchdog does not count a send or receive under way, so this is also how long a link that moves nothing can hold a request (see below) |
| `STRATA_REMOTE_CONNECT_S` | main | seconds the main process keeps trying to connect, every 2 s, while the worker's name does not resolve, nothing listens at its address or the network does not reach it: at its start, and when a request finds the link lost (default 180; 0: one try, with the link's own time-outs). That is the whole wait: each try's connect and the worker's reply to its hello (a worker serving another main process answers once the new one takes it over) get what is left of it, at most `STRATA_REMOTE_TIMEOUT_S` a try (a name with several addresses: 10 s at most for each but the last; the name's lookup itself is not cut short). During a request the main process prints `INFO remote_stage_wait=S` every 10 s meanwhile, so the server does not take the wait for a frozen engine, and a STOP (the client went away) ends the wait at once: that request ends, the main engine stays, and the next request tries again. A refusal (a certificate, the model, the layers, the chunk) is not tried again. A worker down for longer is still found: that request ends with the error, the main engine stays, and the next request tries anew |
| `STRATA_REMOTE_TAKEOVER_S` | worker | seconds the connection served must have had no message read, being read, or a reply going out before a new main process may take the worker over (default 30; 0: never, a new one waits until the old one closes) |

Fixed: a peer that connects but has not finished the TLS handshake and sent its hello within 10 s is dropped; on an idle link, TCP keepalive notices a peer
that vanished without closing (power, cable) in about a minute. A new main process waits (in the worker's listen backlog, unread)
until the connection served has had no message read, being read, or a reply going out for
`STRATA_REMOTE_TAKEOVER_S` (30 s); then a hello the worker accepts takes it over and the old connection ends as a
closed one does, so a main process that started again after its PC lost power is served within that time. A
request's own pauses (the main process's part of a prompt chunk, for instance) must stay under
`STRATA_REMOTE_TAKEOVER_S`; raise it on a slow main PC. A take-over can only happen when another main process
connects meanwhile; between its requests a live main process can be taken over. A connection the worker accepted
while the served main process was idle is closed when the served one sends again before the new one's hello is
decided; its main process connects again (every 2 s, within `STRATA_REMOTE_CONNECT_S`). So two live main processes
pointed at one worker take turns: each takes it over after the other's 30 s without a message, and every request
then starts by connecting again. When the old connection closes, the new one is served at once. A hello the worker
refuses leaves the old connection alone. A link lost while the main process
was idle is made again at the next request's start (the same hello, tried as at the start; the request's image
positions are sent again), with one line, `the link to HOST:PORT was lost (...): connected again`. Each request's
start checks the link first, with nothing sent (the worker sends nothing unasked, so a connection it closed has
something to read), so a request that sends nothing before its first window (one that continues the live session,
with `--prompt-cache`) finds the loss there too. After a reconnect the worker holds no session and no checkpoint
part: with `--prompt-cache` that request reads its prompt from token 0, and one line says so
([remote-stage/CHECKPOINTS.md](remote-stage/CHECKPOINTS.md#after-a-reconnect)). The exception is the same worker
process and the same main process on both sides of the drop (a link that broke, not a process that ended): the
worker keeps that main process's checkpoint parts, and the request resumes from the deepest checkpoint both hold, so
only the turns after it are read again. Both PCs need this version for that; with an older one on either side it
reads from token 0 as before. Measured through a shaping proxy at 15 ms and 20 Mbit/s each way (default rows), the
link cut for 2 s between the second and third turn of a conversation whose first turn held 12,772 tokens: the third
turn read 36 tokens in 2.1 s (4.8 s to its answer, the reconnect included); without it, all 12,834 in 231.3 s. A
worker killed between turns comes back as a new process with nothing kept, and the next turn reads from token 0.
Without `--prompt-cache` there are no checkpoints, so every turn reads from token 0 anyway. That needs the
loss seen: a worker process that ended or a link that was reset is seen at once, but when the worker's PC vanished
without a word a request in the first minute or so (before the keepalive notices) waits for its first reply. When
that is the reply to its reset or checkpoint restore (a new conversation, or a reply sent back changed), the main
process prints `INFO remote_stage_wait=S` meanwhile and the server stops it at `"recover_wait_s"`; the request then
ends and the main engine stays. A request that continues the live session waits for its first prompt chunk or window
instead, up to `STRATA_REMOTE_TIMEOUT_S`, and is then recovered as below. A link lost in the middle of a
request ends that request but not the main engine (with `--pipeline-windows` or `--batch` it still ends the engine),
and the server keeps the request and continues it
([A PC drops in the middle of an answer](#a-pc-drops-in-the-middle-of-an-answer)).

The main engine's watchdog (`STRATA_WATCHDOG_S`) does not count the time a send or receive on the link is under way,
each one up to `STRATA_REMOTE_TIMEOUT_S`. Over a slow link that time is long: one 2,944-token prompt chunk is 120 MB
of fp32 rows, about 50 s each way at 20 Mbit/s, and the watchdog used to stop the engine in the middle of a 4K
prompt. Meanwhile the main process prints `INFO remote_stage_wait=S` every 10 s, so the server's check for a frozen
engine (`STRATA_ENGINE_STALL_S`) leaves it alone too. A link that moves nothing still ends the request: the send or
receive times out and the request gets the remote-stage error and a 503 (the runs below were before the main engine
stayed up after a lost link: it was started again then). Measured through a shaping proxy (15 ms each way, 20 Mbit/s, fp32 rows, default settings): a 4,179-token
prompt read in 119 s and an 8,478-token one in 190 s, with no watchdog stop; the link cut to 0.001 Mbit/s 30 s into
the 8,478-token prompt ended that request 293 s later with `remote stage: send failed: Broken pipe` and a 503, and
the next request was answered 39 s after (the main engine started again). Without the 10 s lines the server had
ended the silent engine 152 s into the same stall, as frozen. With the rows coming back in bf16 (the default since)
the same 4,179-token prompt read in 85 s, and with `STRATA_REMOTE_ROWS=bf16` in 61 s.

A worker stuck in a message it serves (a window, a prompt chunk, a
commit, a reset, a position table, a checkpoint save or restore) for `STRATA_WATCHDOG_S` (60 s) ends with a stall
report, as a main process does, and its agent starts it again ([Tools](#tools)). A relay's waits for its next worker
do not count: they end by the link's timeouts, and the next worker has its own watchdog. A relay looks at its link to
the next worker about once a second while its main process is idle; when that link is gone (the next worker started
again, its PC or the network went), the relay closes its main process's connection, so the main process's next
request connects again, and the relay links its next worker again at that request's reset. (Without it, that
request's first message failed at the relay and the main engine ended.) A next worker lost in the middle of a
request ends that request as a lost link does (the server recovers it the same way). On Windows a worker's port is bound exclusively (`SO_EXCLUSIVEADDRUSE`), so
a second worker on the same port fails as it does on Linux.

A worker also ends itself when it cannot serve any more: after a fatal error of its own GPU, and after a window that
timed out on it. This holds for `strata` and for `strata-nemochonk` (a NemoChonk pass that hangs ends by the watchdog
above). In most cases it sends the error to the main process first (a commit and a position table have no reply).
Then it ends with exit code 3 and the log line `strata stage worker: ERROR: the worker ends so that the node agent can
start it again`. The agent starts it after 5 s, doubling up to 300 s ([Tools](#tools)). Without an agent, or with
`"restart": false`, start it by hand. Meanwhile:

- the main engine ends the request it was working on and stays loaded, and a new request waits for the worker for up to
  `STRATA_REMOTE_CONNECT_S` (180 s);
- with `--pipeline-windows` or `--batch` (there also when the link is lost before an error arrives), on an error at a
  request's start (its reset or restore) and with `strata-nemochonk`, the main engine ends too, and the server starts it
  again;
- the server goes on with the answer when it can
  ([A PC drops in the middle of an answer](#a-pc-drops-in-the-middle-of-an-answer)).

The link's messages have not changed, so an older worker or main process with the same protocol still links. An older
worker does not end after such an error: restart it by hand.

**Timing lines** (`STRATA_REMOTE_TIMING=1`), what the tuner reads:

```
strata prefill: layers 8-29, chunk T=2944 at 2944: own 1033 ms, waited 0 ms for the previous send (CUDA1), CPU share busy  (main, relay)
strata prefill: CUDA0 layers 0-7, chunk T=2944 at 2944: own 599 ms, CPU share held     (each other card of a split)
strata remote: chunk T=2944: 2016 ms from its send to its rows = worker 474 + link and queue 1542 (2944 rows back; rows fp32 out, bf16 back: encode 0 + decode 8 ms of it)
strata remote: 64 windows: mean 23.04 ms a round trip = worker 21.87 + link 1.17 (last: ...)             (main)
strata remote: main process between windows 25.32 ms each (64 windows: head, drafter, layers 0-K)       (main)
strata remote: request 6738.4 ms: prompt 527.0 ms, 8 windows = network 11.6 + main 81.9 + worker 26.1 + drive 0.0
  + left 407.4; decode 6211.4 ms, 365 windows = network 1029.5 + main 3060.0 + worker 2083.6 + drive 0.0
  + left 38.3                                                                            (main, one line)
strata stage worker: chunk T=<tokens> at <position>: read in <ms> ms                                   (worker)
strata stage worker: windows: own layers 11.08 ms, next worker 8.59 ms each (64 windows; wait for the GPU 10.42,
  pool + plan 0.41, host staging 0.00)                                                                  (worker)
```

"link and queue" of a chunk includes the time it waited behind earlier chunks (the chunks are pipelined). A worker's
own window time splits into waiting for its GPU, the CPU expert pool and the plan, and host staging: a GPU wait far
above another card's for the same layers points at clocks (Windows, above).

The request line comes once per request, after `strata serve: prompt ...`, and splits that line's prompt and generated
times (in ms, to 0.1) into five parts that add up to each:

- `request`: `prompt` plus `decode`, the serve line's two times (not the request's whole wall time).
- `prompt`: everything the request read before its first token, a short prompt read as windows (`--short-read`)
  included, so those windows are never in `decode`. `decode`: the serve line's generated time, from its first window
  to the end of the generated part. `windows`: the round trips in that part.
- `network`: the main's wait on the link less the worker's own time. For windows, their round trips less what the
  worker reports. For a prompt read in chunks, each read's time less the main's own time on its chunks, the worker's
  time on its last chunk and the main's work after that chunk's reply. Earlier chunks overlap the main's own work, so
  only the last one is taken out.
- `main`: the main's own time, less `drive`: between one window's reply and the next window's send (none before the
  first window of a prompt read or of decode), its own layers of each prompt chunk, and what it does after the last
  reply of a read in chunks (the drafter's pass over the last chunk and checkpoint saves).
- `worker`: the worker's own time on the windows, and on the last chunk of each prompt read. In a chain of three or
  more PCs the first worker's time holds its wait on the next worker.
- `drive`: the engine's own count of time waiting on reads of expert data from the model's files, on the Linux file
  tier with io prefetch (the `decode waited` of `file tier I/O this request`), 0 when nothing was read there. With
  the background-read overlap modes or several waiting threads it can be more than the time the main was blocked.
  Reads that come in through the mapping without io prefetch are page faults inside the main's own work and are not
  counted. The worker's own reads are inside `worker`.
- `left`: the rest of the part: before its first window (a checkpoint restore, the reset of the worker's session),
  checkpoint saves between prompt reads, and after its last window.

`stage_tune.py start` turns these lines on in the main's run config, since the Pools page's measured figures are read
from them (see "The Pools page"). In a run config written by hand, put `"STRATA_REMOTE_TIMING": "1"` in its `"env"`.
At steady decode they add two lines to the main engine's log every 64 windows, about 3,600 lines (about 0.4 MB) an
hour of answering, plus two lines per prompt chunk and one per request. Strata does not trim that log; a log rotated in place is followed.

## A PC drops in the middle of an answer

When the link is lost in the middle of a request (a worker that ended, a PC or network that went away, the worker's
own error) the main engine waits for its GPU, ends that request with the error after a line
`INFO remote_stage_kept=1`, closes the link and stays loaded. The server does not end the request then: it sends the
prompt plus the tokens already written at once, the way it already continues an answer at a thinking budget, and the
engine connects to the worker again inside that request (every 2 s for `STRATA_REMOTE_CONNECT_S`; the worker's node
agent starts a worker that ended again, after 5 s and more). The client gets nothing twice and misses nothing. With
`--prompt-cache` and the same worker process on the other side (a link that broke, not a worker that ended), the
engine resumes that prompt from the deepest checkpoint both sides still hold; otherwise it reads it from token 0, so
a long conversation adds its reading time to the wait.

A main engine that is killed, a GPU fault, and a main started with `--pipeline-windows` or `--batch` still end the
engine. The server then starts it again on a thread, which connects as at any start, and continues the answer once it
is ready. An older server ignores the `INFO` line: it waits 15 s for an end that does not come, then goes on with the
same engine.

What a client sees meanwhile, about every 5 s:

| Client | While it waits |
|---|---|
| The built-in web chat | "system dropped - recovering..." under the answer, gone when the answer carries on |
| `/v1/chat/completions`, streamed | a chunk with an empty delta and `"strata_status": {"state": "recovering", "message": "system dropped - recovering...", "reason": <the engine's error>}`; SSE comments between |
| `/v1/messages`, streamed | `event: ping` with the same `strata_status` in its data |
| `/v1/responses`, streamed | `response.in_progress` with the same `strata_status` |
| any of them, not streamed | nothing until the whole answer comes, as a normal 200 |

Nothing is ever written into the answer's own text. `"recover_wait_s"` in the server's config is how long a request
waits, counted from the drop (default 300 s; 0 turns this off and gives the behaviour before it). It also limits the
engine's own reconnect: a main engine that stayed up and still waits for its worker when the time is up (it would
try for `STRATA_REMOTE_CONNECT_S`, 180 s) is stopped then, and a request that finds the link lost as it starts, or
gets no reply to its reset or checkpoint restore, counts from the start of the engine's wait. The server checks at the engine's wait lines, which come every 10 s, so
the end can come up to 10 s late. A prompt the engine reads again after it connected is never cut short; that time
comes on top. When the time is up, when the engine cannot be started, or when the engine is lost again before it
wrote one more token, the request ends as before: a streamed answer with an error event after the text it already
has, any other with 503 `server_error` and `Retry-After: 30`.
The engine's start goes on after a request gave up, and the next request waits for it. Requests with pictures and a
server with batch slots (`"parallel"`) are not recovered: they end as before.

Thinking, tool calls and stop sequences come out as they would without the drop, because the server's parser and its
stop matching simply carry on with the next token. Two things differ from an answer that never dropped: the
repeat, frequency and presence penalties only count the tokens written after the drop (the engine counts a reply's
tokens from its own request, and the earlier ones are prompt now), and with a temperature above 0 the rest is a new
sample. With temperature 0 it is the same text up to the engine's own small run-to-run differences.

Measured on two PCs over the LAN (RTX 3080 main, RTX 5070 worker, v31 IQ4_XS, K=30), asking for a numbered list of
60 items with temperature 0. Every recovered answer had each number once and in order. "Drop" is the kill; the
worker's restart wait is its agent's (5 s, doubling after each end within ten minutes):

| What was dropped | Client | What it got | Drop to the answer going on |
|---|---|---|---|
| the worker engine (`kill -9`), agent wait 5 s | chat, streamed | 9 status chunks, then the rest | 42.8 s |
| the same | messages, streamed | 9 status pings, then the rest | 44.3 s |
| the worker engine, agent wait 20 s | chat, not streamed | a whole 200 after 62.3 s | 58.0 s |
| the main engine (`kill -9`) | chat, streamed | 5 status chunks, then the rest | 27.2 s |
| the main engine | chat, not streamed | a whole 200 after 31.8 s | 27.6 s |
| the worker engine 2,944 tokens into reading a 13,076-token prompt, agent wait 5 s | chat, streamed | 9 status chunks, then the answer | 49.9 s to the first token (6.8 s without a drop) |
| the worker stopped through its agent (so it stays down) | chat, streamed | 60 status chunks over 300 s, then the error event `remote stage: the peer closed the connection` after the 22 items it had | - |

After that last one the worker was started again: the main engine's start that was still running connected, and the
next request was answered 4.9 s after the worker listened.

Those runs ended the main engine at every drop. With the main engine staying up, the same pair, model and list (each
case run as many times as shown; the link cut at a TCP proxy on the main PC that closes both sides and refuses new
connections while it is cut, no shaping):

| What was dropped | Main engine | What it got | Drop to the answer going on |
|---|---|---|---|
| the link cut for 2 s in the middle of the answer (3 runs) | the same process | 3 status chunks, then the rest | 3.2-3.3 s (2 s of it the cut) |
| the link cut for 2 s 3-6 s into reading a 13,844-token prompt (4 runs) | the same process | 7 status chunks, then the answer | first token at 13.0-16.1 s (7.6-7.9 s without a drop) |
| the worker engine (`kill -9`) in the middle of the answer, agent wait 5 s, no proxy | the same process | 7 status chunks, then the rest | 43.4 s |
| the link cut and left cut | the same process | 18 status chunks, then the error event after 12 items | the request ended 179 s after the cut (`STRATA_REMOTE_CONNECT_S`); the next request after the link came back was answered in 3.1 s |
| the same with `"recover_wait_s": 30` (3 runs, a later build) | the same process | 3 status chunks, then the error event after 7 items | the request ended 30.3-30.5 s after the cut; the next request after the link came back was answered in 0.3 s |
| the link cut for 5 s in the middle of the answer, default `"recover_wait_s"` (3 runs) | the same process | 2 status chunks, then the rest | 6.6-6.9 s |

A worker PC that vanishes without a word between turns, played by the same proxy going silent (it forwards nothing
and keeps every connection open, then closes them all when the link comes back), on a 3,100-token conversation:

| The next request | `"recover_wait_s"` | Link | What it got | Main engine |
|---|---|---|---|---|
| turn 3 with turn 2's reply changed (a checkpoint restore; 3 runs) | 30 | left silent | 503 after 30.1 s; the next request after the link came back answered in 0.5 s | the same process |
| the same (1 run) | 300 | left silent | 503 after 310 s; the next request answered in 0.5 s | the same process |
| the same (2 runs) | 30 | back after 15 s | the answer after 19.0 s | the same process |
| a new conversation (a reset; 1 run each) | 30 | left silent / back after 15 s | 503 after 29.1 s / the answer after 15.5 s | the same process |
| turn 3 continuing the live session (1 run each) | 30 | left silent / back after 15 s | 503 after 328 s (`STRATA_REMOTE_TIMEOUT_S`, then 30 s) / the answer after 15.8 s | the same process |

Before this, a reset or restore that got no reply waited silently for up to `STRATA_REMOTE_TIMEOUT_S`, a STOP could
not end it, and when the reconnect after it failed the main engine ended and was started again.

## Overlapping the decode windows (`--pipeline-windows 2`)

`--pipeline-windows 2` works on the main process (a link lost in the middle of a request still ends a main started with it): the decode loop of [MULTI_GPU.md](MULTI_GPU.md) runs with two
stages, layers 0 to K-1 as the front stage and the worker followed by this PC's head as the last one. While the
worker and the head verify window N, layers 0 to K-1 already run window N+1 on the guess that N is accepted whole;
a wrong guess is undone on this PC (its layers' recurrent state comes back from a snapshot). The worker only ever
gets verified windows, in the serial loop's order, so it needs no new flag. `1` overlaps only the prompt's short
reads. With `--adapt-async` it stays off (not measured with a remote stage; the log says so). Both stages share this
PC's GPU: the second verify window of each and two copies of layers 0 to K-1's
recurrent state are kept out of the expert cache (444 MiB at K=26; the log says so in one line). With the automatic
cache that took an RTX 3080 main process from 2153 to 1951 slots on engine 0.1.43 (the 0.1.43 speed runs below showed 2152
to 1951, as this branch's do). Decode on `spec_prompts.py` (40 prompts of 200
tokens), RTX 3080 main (layers 0-25) + RTX 2080 Ti worker over 10 GbE, RVN IQ3_S, `--spec 4`, this change on engine
0.1.43 (the build before this branch's reconnect and hello changes), one binary in one session, off-on-on-off: 62.8,
70.4, 70.7 and 62.7 tok/s (+12%). This branch on the same PCs, model and prompts, one binary in one session,
off-on-on-off: 65.0, 71.5, 70.8 and 65.4 tok/s (+9%; 2152 and 1951 slots).

**Comparing answers byte for byte with the serial loop.** The cache size is part of the result: a different number
of slots places other experts on the CPU, and that moves near-tie tokens. `--pipeline-windows 2` with the automatic
cache therefore compares two cache sizes, not two loops. To compare the loops:

- give both runs the same fixed `--expert-cache N` (at most what `--pipeline-windows 2` leaves: the slot count its
  log shows), and `--pcie-frac 0 --adapt-every 0 --adapt-swaps 0` on both PCs;
- run the worker with `STRATA_IQ_MT_MIN=1 STRATA_PREFILL_CPU_SHARE=0`;
- set `STRATA_ROUTE_TAIL_SKIP=0` on the main process (the worker takes the main process's value; its log says so):
  the skip depends on which rows share a window;
- compare the first replay on a freshly started server with the first replay on another one.

Measured with this change carried onto engine 0.1.43 (the build before this branch's reconnect and hello changes),
RTX 3080 main (layers 0-25) + RTX 2080 Ti worker over 10 GbE, greedy, `--spec 4 --mtp-max-t 1 --suffix-draft 0`
(one-token windows), two 4-turn conversations of 16K-token prompts, 8 answers per run:

| what differs between the two runs | answers the same |
|---|---|
| `--pipeline-windows 0` vs `2`, automatic cache | 2 of 8 |
| `--pipeline-windows 0` at `--expert-cache 1951` vs `0` at 2153 | 2 of 8 (the same answers differ) |
| `--expert-cache 1951`, first replay on fresh servers: `0` three times, `2` four times | 8 of 8, but one `2` run 5 of 8 (at the same near-tie tokens) |
| `--expert-cache 1951`, one server switched between `2`, `0`, `1` and `2` (`STRATA_PIPELINE_DEBUG=1` and `STRATA_PIPELINE_SWITCH=<file>`: the engine reads `pw=0`, `pw=1` or `pw=2` from that file at every request) | 8 of 8 |

Replays 2 to 4 on one server drifted with either setting (`0`: 5, 7 and 4 of 8; `2`: 8, 4, 4 and 6, 4, 3), so a
later replay does not compare the loops; the cause of that drift is not known.

The same comparison on this branch, the same PCs, flags and conversations, at `--expert-cache 1951`, each run the
first replay on a freshly started server, against the first `--pipeline-windows 0` server of this branch (its answers
are the same as the first server's of the branch this one is built on):

| runs | servers with all 8 answers the same |
|---|---|
| `--pipeline-windows 0`, the branch this one is built on | 2 of 2 |
| `--pipeline-windows 0`, three more servers | 2 of 3 (the third: 4 of 8, from the second conversation's first answer on) |
| `--pipeline-windows 2` | 4 of 4 |
| `--pipeline-windows 2`, every third or every second guess made wrong on purpose (`STRATA_PIPELINE_DEBUG=1` and `STRATA_PIPELINE_FORCE_MISS=3` or `2`; these runs set the same value as `force_miss=3` or `2` in the switch file): 256 to 317 of about 545 decode windows undone per run | 2 of 3 (the third: 6 of 8) |

The runs that differ took another word partway into an answer, with `0` as well as with `2`; one server switched
between `2`, `0`, `1` and `2` on this branch gave 8, 6, 6 and 8 of 8, the later replays' drift above. Without
`--pipeline-windows` this branch gave the same answers as the branch it is built on, two freshly started servers
each, all four runs the same: the 8 above on the split; the 8 on one RTX 3080 alone (`--expert-cache 1500`); five
greedy prompts (code, prose, Chinese, a sum, a summary of a 9,364-token prompt; up to 200 tokens each, 132, 117, 169,
200 and 200 generated) on the split. Windows of more than one token were not compared, on either base.

## Picking K and the chunk

What the measurements say (re-measure on your PCs; `terminal/tools/stage_tune.py` does it):

- **Use a large prompt chunk on every PC** (5888 or more), not the 2048 default of a plain split. Each chunk streams
  the experts it routes to over PCIe, layer by layer, so a larger chunk spreads that cost over more tokens.
- **A larger chunk takes VRAM from the main card's decode cache.** At 8192 the 3080 had 65 MiB free and ran out at the
  first long prompt; `--vram-reserve-mib 1200` fixed it. The start-up line `N MiB of VRAM free with everything loaded
  - LOW ... add --vram-reserve-mib M` gives the number.
- **Give the faster stage more layers, and re-balance after changing the chunk.** Balance by each stage's measured
  time per layer, not by VRAM: with clocks locked the 3070 was faster per layer than the 2080 Ti (decode 3.7-4.1 vs
  4.6-5.9 ms for the same 8 layers; prompt chunks 709 vs 1,044-1,143 ms). On Q4_K_XL with 24 / 16 / 8 layers the 3080
  was the slow stage of a prompt and the 3070 the fast one.
- **For packs whose layers differ in size** (the Unsloth UD packs: layers 2, 4, 30, 46 and 47 hold up to 1.3-1.5x the
  expert bytes of the others), balance by bytes; the tuner does.
- **On a desktop card, size the cache by VRAM.** `--expert-cache N` on a native pack is a budget of N times the
  model's largest expert blob, filled with this worker's (smaller) blobs: on UD-Q4_K_XL layers 40-47, N=1000 gave
  1,248 slots and N=1800 gave 1,766 (VRAM-capped, 183 MiB left).

### Asking the planner (`strata --plan-split FACTS`)

`strata --plan-split FACTS` prints the split the planner (`engine/src/net/stage_split.cpp`, from StrataPool) picks
for a set of PCs, as one line of JSON, and exits. It loads no model and touches no GPU, so it also runs on a PC
without a GPU driver. `stage_tune.py plan` (below) gathers the facts and asks it, but nothing applies its answer
yet: the server, the node agent and `stage_tune.py tune` still use the split you give them.

FACTS is a text file of `key=value` words (`#` starts a comment line) and one `node=NAME ...` line per PC, the main
PC first. Bytes are bytes, times are milliseconds, link speeds Mbit/s. An example for an RTX 3080 main and an
RTX 5070 worker on 1 GbE (the real file gives the expert sizes per layer):

```
layers=48
experts=512
profile=/path/to/expert-profile.bin
slot_bytes=2380800
layer_arena_bytes=1218969600
layer_kv=0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1
session_base_bytes=314572800 session_layer_bytes=110773898
window_tokens=1.83 window_rows=2 answer_tokens=400 miss_ms=76
node=main vram_room=7253741185 ram_room=56913559552 layer_ms=0.508 kv_host_layer=276488519 up_mbit=941 down_mbit=941 delay=worker:0.2
node=worker vram_room=11302600704 ram_room=24252514304 layer_ms=0.475 kv_host_layer=276488519 up_mbit=941 down_mbit=941
```

It answers `{"ok":true,"at":[31],"nodes":[{"name":"main","first":0,"last":30,...},{"name":"worker","first":31,
"last":47,...}],"window_ms":33.1,"decode_tok_s":55.3,...}` with the real per-layer sizes.

- **Model, required:** `layers`; `slot_bytes` (VRAM per cached expert), `layer_arena_bytes` (RAM for all of a
  layer's experts) and `session_layer_bytes` (a layer's VRAM besides its experts: session state and dense weights),
  each one value for every layer or one per layer, comma-separated; and `miss_ms`, what one window pays per unit of
  routed mass that no cache holds (the planner weighs the profile's ranks as a power law). It has no default: a
  worker here reads its missed experts over PCIe, and on an RTX 5070 worker that measured about 40 ms per row a
  window verifies (75 ms on prose at 2 rows, 150 ms on code at 4), against the 190 ms StrataPool measured for
  misses its CPUs computed. **Optional:** `session_base_bytes` (VRAM a range
  takes whatever its layers), `layer_kv` (per layer, 1 where a `--kv-resident` PC keeps a pinned K/V copy),
  `profile` with `experts` (the expert profile the main runs with: without one no cache fills, so VRAM does not
  limit the plan), and the planner's workload and link settings, whose defaults and meaning are in
  `engine/include/strata/net/stage_split.hpp`: `window_tokens`, `window_rows`, `row_bytes`, `ring`, `split_uplink`,
  `hop_overhead_ms`, `hop_ms`, `prompt_tokens`, `prompt_chunk`, `prompt_row_bytes`, `drafter_row_bytes`,
  `drafter_rows`, `answer_tokens`, `kv_copies`, `first_min`. The three row sizes are the three streams of
  `STRATA_REMOTE_ROWS`: `row_bytes` the windows', `prompt_row_bytes` the prompt rows going out and
  `drafter_row_bytes` the ones coming back (unset: `prompt_row_bytes`). Their defaults are fp32 rows, but the engine
  sends the rows coming back as bf16 unless told otherwise, so for its default formats give half of
  `prompt_row_bytes` there (20480). On the test pair that took a 4K prompt over 20 Mbit/s from 40% high to within 1%.
  `split_uplink` (0 or 1, default 0) is for a PC that sends two ways at once while a prompt is read, the middle PC
  of a chain: 0 sends both through one queue at its full upload, and its two receives share its download the same
  way; 1 gives each direction half of its upload. When uploads, not downloads, are the limit (the usual home link),
  the two are the low and the high end of the prompt estimate; two PCs and decode come out the same either way.
- **A split of your own:** `at=30` (or `at=16,32` for three PCs) scores that split over every node in the order
  given instead of searching, so a split you chose gets the same estimate.
- **Measured timings:** a line `calib windows=N fixed_ms=MS net_ms=MS scale=S,S,... seen=K` in the text of StrataPool's
  `SplitCalib` (`stage_split.hpp`). A window then costs `fixed_ms` (the main's own work outside its layers: head,
  sampling, drafter) plus `net_ms` plus each node's predicted time times its scale. It needs at least 200 measured
  windows, and a search stays within 3 layers of a split in `seen`, keeping the nodes in the order given.
  `STRATA_REMOTE_TIMING=1` on the main gives the numbers every 64 windows: the `link` part of a round trip is
  `net_ms`; the worker's part over the worker's `ms` in the plan for that split without `calib` is its scale. The
  main's time between windows is its layers and `fixed_ms` together, which the lines do not separate: give the main
  the worker's scale, and `fixed_ms` that time less the main's `ms` times the scale. Take the timings from the same
  kind of work as `window_tokens`. SplitCalib has no term for the rows a window verifies, and every part grows with
  them: on the test pair the main's time between windows was 22 ms on prose and 33 ms on code. There, timings from
  three prose and three code requests predicted three other requests of each kind within 2%, at the split they came
  from and at the planner's own pick one layer away; without them the estimate was 6-8% low on prose and 11-12%
  high on code.
- **Node, required:** `vram_room` (free VRAM with nothing loaded, less the reserves; on the main also less the head,
  the drafter and the other weights outside the layers), `ram_room` (RAM available with nothing loaded, less what
  the engine takes besides its experts and K/V copies and a margin for the system: 3.4-3.6 GiB on the test worker,
  the same through a 30K-token prompt; 0: no limit), `layer_ms` (GPU time per layer per decode window). **Optional:** `pf_layer_ms` and `pf_layer_chunk_ms` (below), `kv_host_layer`, `pin_room`,
  `up_mbit`, `down_mbit`, `delay=OTHER:MS,...` (one-way, to other nodes by name). With no speed, delay or link on any
  node a crossing costs `hop_ms`.
- **Links, optional:** a line `link=A:B` with any of `up_mbit` (A to B), `down_mbit` (B to A), `delay` (one-way,
  both ways) and `lan=1` gives a pair of PCs its own numbers, such as two homes with two PCs each where only the hop
  between the homes is slow. A crossing between the two takes the link's speed in place of the sender's upload and
  the receiver's download, and the link's delay wins over a `delay=` on either node line. A number left out, or a
  speed of 0, falls back to the node lines. Without `lan=1` a link still shares each PC's upload and download with
  the PC's other links while a prompt is read, as node speeds do, and with `split_uplink=1` a PC that sends two ways
  gets half of each link's speed. `lan=1` marks a path of its own, such as a LAN, that shares nothing with the PCs'
  internet lines. Link lines may come anywhere in the file, each pair only once. A pair without a link line gets the
  node lines' speeds and delays, or 940 Mbit/s and no delay where they give none. So give every pair that crosses the
  slow hop a link line, or give the node lines the internet speeds: with only the three neighbours' lines and no
  speeds on the nodes, the planner's search left c out and sent b's rows straight to d as a LAN crossing. For a and b
  in one home and c and d in another:

  ```
  link=a:b up_mbit=940 down_mbit=940 lan=1
  link=c:d up_mbit=940 down_mbit=940 lan=1
  link=a:c up_mbit=22 down_mbit=22 delay=10.5
  link=a:d up_mbit=22 down_mbit=22 delay=10.5
  link=b:c up_mbit=22 down_mbit=22 delay=10.5
  link=b:d up_mbit=22 down_mbit=22 delay=10.5
  ```

  The Pools page's estimate sends a link line for every pair of a pool's PCs with a measured link, with `lan=1` only
  for a link of kind `lan`. `stage_tune.py plan` sends none.
- **Prompt speed:** a node's GPU takes `pf_layer_chunk_ms` plus `pf_layer_ms` per 1,000 tokens for each of its
  layers and each prompt chunk. Without the chunk part a fast link's prompt estimate is low at small chunks: a third
  of the real time at chunk 368 on the test pair's LAN. To get both, read one long prompt (10K tokens or more) on the
  LAN at two chunk sizes far apart, such as 2944 and 368. With the main the slowest part, each takes about
  chunks x A + tokens x B ms: solve the two for A and B, then `pf_layer_chunk_ms` is A and `pf_layer_ms` is
  1,000 x B, each divided by the main's layers. On the test pair, with 30 layers on the main, the 12,781-token runs
  gave A = 388 ms and B = 0.373 ms, so `pf_layer_chunk_ms=12.9 pf_layer_ms=12.4`, within 16% of 24 measured
  prompts on the LAN and two slower links. The planner's test uses a fit to all eight LAN runs instead, A = 415 and
  B = 0.300 (13.8 and 10.0), within 7%; it also predicted the main at 38 layers within 8%, where the chunk part had
  grown with the layers. Set both on every PC where they can be measured: one that is not the slowest part now
  may be after a re-split.

The answer has `ok`, `at` (the `--layer-split` value), `nodes` (the PCs it uses in chain order, each with its first
and last layer, its ms per window, cached experts and RAM), `window_ms`, `decode_tok_s`, `prompt_ms`, `request_ms`
and the `inputs` it used. Exit 0 with a plan; 3 when nothing fits (the line says why); 2 on bad facts (stderr says
what is wrong). The planner measures nothing: its estimate is only as good as `layer_ms`, `pf_layer_ms` and
`window_tokens`, which come from real runs.

### Gathering the facts (`stage_tune.py plan`)

`python3 terminal/tools/stage_tune.py plan cluster.json FACTS` writes the facts file for the PCs of a cluster.json
(the tuner's, below: this PC is the main, then the nodes in their order), runs `strata --plan-split FACTS` with the
main's `exe` and prints the plan and its estimate. `--facts-only` stops after writing the file. It starts nothing and
changes no config. Run it on the main PC with its server stopped: the main's VRAM and RAM are read there and then. A
node's come from its agent's `/info` as they were the last time no worker of that agent ran.

- **From the main config's files:** `layers`, `experts`, `slot_bytes` and `layer_arena_bytes` from the pack's
  `native_experts.txt`; `profile` from `--expert-profile`; `prompt_chunk` from a numeric `--prefill`; with
  `--kv-resident`, `layer_kv` (the full-attention layers, from the GGUF's `full_attention_interval`); from its env
  over this shell's, half the fp32 row size for each stream `STRATA_REMOTE_ROWS` sends as bf16 (the size given in
  `"facts"`, else the planner's), so `drafter_row_bytes=20480` with nothing set.
- **For a model without a pack** (a NemoChonk GGUF) the engine's `--plan-sizes` gives the layers, the experts' sizes
  (0 for a layer without experts), the bytes of a decode row and of a prompt row, and the prompt rows a drafter needs
  back. Without drafting a window is one row and one token, and the estimates use that. With drafting they start
  from the same, and a pool's prose and code each get their own counts once 200 windows of that kind are measured.
  `plan` has no such counts: give `window_tokens` and `window_rows` in `"facts"`.
- **From the engine:** `session_base_bytes`, `session_layer_bytes` (a range's session state and dense weights),
  `kv_host_layer` and a default `vram_keep_mib` for the main and for the nodes (below), from `strata --serve ARGS
  --plan-sizes` with the main's `exe` and the main config's args and env.
  It sizes them as a load does, prints them and exits before loading anything; it gave the same answer with the GPU
  driver hidden from it. Every session holds one full-attention state even without such a layer, so the base keeps
  it: a range that holds such layers but not the first one is priced one state high. On the test pair that state
  was 65 MiB, and a load took what it printed plus about 40 MiB of scratch for the projections.
- **From each PC:** `vram_room`, the free VRAM of the cards it uses (its entry's `"cards"`, the main's run config's
  `"gpu"`, else CUDA's device 0), each less the entry's `vram_keep_mib`, summed; `ram_room`, the available
  RAM less its `ram_keep_mib`; `layer_ms` from each card's SMs (read from the driver) and the highest clock
  nvidia-smi allows it, by the formula of the engine's own layer split, weighted by the cards' free VRAM. The
  engine's split takes CUDA's lower boost clock instead; on the test pair that priced a layer about 23% higher and
  put the estimate further from the measured speed.
- **Measured on each pair of neighbours**, through their agents: a 1 MiB probe each way, then as much as takes about
  5 s at the probe's speed, 1 to 64 MiB, each send given 60 s, and once more sized from that when it took under
  half the time (a probe reads low on a long round trip); a send that times out leaves the last good measurement
  (`up_mbit` and `down_mbit`, a PC's best toward a neighbour) and 20 round trips with the handshakes left out,
  all on one kept connection (an older agent closes it after each round trip), half their median as `delay`.
  On the test pair over 1 GbE that gave 937 and 887 Mbit/s and 0.20 ms (a median round trip of 0.41 ms, measured
  against an older agent, so on a new connection each time); through `wan_proxy.py` set to 15 ms and 20 Mbit/s each
  way, 20 and 20 Mbit/s and 17.6 ms, measured the old way as half the 90th percentile (the proxy itself adds 1 to
  2 ms each way once its delay is on).
- **Given in cluster.json**, since they need a real run:

```json
"main": {"config": "...", "exe": "...", "ram_keep_mib": 6144},
"nodes": [{"name": "worker", "agent": "...", "host": "...", "ram_keep_mib": 6144}],
"plan": {"facts": {"window_tokens": 1.83, "window_rows": 2, "answer_tokens": 400, "miss_ms": 76},
         "calib": "windows=384 fixed_ms=17.1 net_ms=3.7 scale=0.705,0.705 seen=30"}
```

  - `vram_keep_mib`, optional: the VRAM the engine takes or keeps free besides what `--plan-sizes` gives for its
    layers: the CUDA context, the reserves of its line `expert cache auto: ... N MiB reserved (+N MiB for the draft
    head, +N MiB for what is allocated after the cache)` and on the main the drafter and the head. Without it the
    engine's default is used, from the constants its own layer split plans with (a 1,550 MiB context, the reserves,
    and on the main a 410 MiB head and a 1,000 MiB drafter; a node takes `--vram-reserve-later-mib`, else
    `--vram-reserve-mib`, of the main config). That default is safe but high: 4475 and 3161 MiB on the test pair,
    982 and 1936 MiB above the values read off a run, so the caches are planned too small; the tool says so for each
    PC that gets it. From a run: the idle free VRAM less the free VRAM in that line and the engine's sizes for that
    PC's layers, plus the line's reserves (3493 MiB on the test main, 1225 on the worker).
  - `ram_keep_mib`: what the engine takes besides its experts and K/V copies, plus a margin (see `ram_room` above).
  - `session_base_bytes`, `session_layer_bytes` and `kv_host_layer` may still be given (the last in `"node_facts"`),
    and then win; with all three given the engine is not asked. The hand-made `session_base_bytes` of older files
    counted the CUDA context and their `vram_keep_mib` did not, so dropping the three facts but keeping such a
    `vram_keep_mib` makes each PC look 270 to 515 MiB roomier than it is.
  - `window_tokens`, `window_rows`, `miss_ms` and `calib`, as described above. No memory fact needs a real run.
  - `pf_layer_ms` and `pf_layer_chunk_ms`, in a PC entry's own `"facts"`, with `prompt_tokens` in `"facts"`.

  Everything in `"facts"` is written as given and wins over what was gathered, as does a PC entry's own `"facts"`
  (`layer_ms`, for one).

On the test pair it wrote the hand-made file behind the example above, except for the links it measured (937 and 887
Mbit/s where 941 was assumed, 0.36 ms against 0.2) and the free memory of the day (within 0.2%), and the planner
gave the same split at 31 with 33.5 ms a window against 33.1. With the engine's sizes it chose 31 too, and its expert
cache sizes there were within 3 slots of a real load's. With no memory value in cluster.json at all it still chose
31, but planned 1,016 and 2,798 cached experts where a real load had 1,439 and 3,607. Where an agent is older than the
tool (no `idle` or GPU speed in `/info`, no `/source`, no round trips from `/send`) it stops and names that agent:
update it.

## Tools

Three Python scripts (standard library only) in `terminal/tools/`. The agent and the shipper run on Linux and Windows; `stage_tune.py tune` runs on a Linux main PC (it starts and stops the server with `pgrep` / `kill`), `stage_tune.py apply` anywhere. Their docstrings are the
full usage; `python -m unittest tools.test_stage_node` (from `terminal/`) tests the agent's file store and restarts, its TLS, and the
shipper's paths.

**`terminal/tools/stage_node.py`: a node agent** on each worker PC. It starts and stops that PC's stage workers on request
and reports the PC (GPU, RAM, CPU) and the link speed toward other nodes. It speaks HTTPS (TLS 1.3 only) with the
PC's key folder, the workers' (`"tls_dir"`, or `STRATA_STAGE_TLS`, which wins), and serves only a client whose
certificate is in that folder's `peers/` or `overseers/` (or is its own); the shipper and the tuner check the agent's
certificate against their own `peers/`. With an `overseers/` folder, only those PCs drive the agent, and a client
whose certificate is only in `link-test/` runs the link tests alone, with or without `overseers/`
([Security](#security)). A client that is refused is closed in the handshake, and the agent prints
`stage_node: ADDRESS refused: TLS: ...`; every request it serves names its client in the agent's log. An `http://`
agent address in an older config is taken as `https://`.

```
python3 terminal/tools/stage_node.py node.json
```

```json
{ "exe": "/opt/strata/bin/strata", "lib_dirs": ["/opt/strata/bin"],
  "bind": "192.0.2.11", "agent_bind": "0.0.0.0", "agent_port": 7840, "log_dir": "/opt/strata/stage",
  "args": ["--spec", "4", "--max-context", "131072", "--kv", "int8", "--kv-resident", "32768"],
  "tls_dir": "/opt/strata/stage-tls",
  "data_dir": "/data/stage",
  "gpu_clocks": {"graphics": [1500, 1905], "memory": [7001, 7001]} }
```

- `POST /start` (`{"begin": K, "end": K2, "next": "host:port", "port": 7841, "prefill": 5888, "cache": "auto",
  "extra": [...], "model": {"dir": ..., "native": ..., "pack": ..., "profile": ..., "ple": ...}}`) answers when the
  worker listens, or with the log's tail when it exits. `"model"` names a model shipped under `data_dir`:
  `data_dir/models/<dir>/<native>`, `data_dir/packs/<pack>`, optionally `data_dir/data/<profile>` (else node.json's
  `expert_profile`, else `data_dir/data/expert-profile.bin`) and `--ple-gguf data_dir/models/<dir>/<ple>` (a worker
  never runs the PLE layer; the engine finds the shard by name). Names of letters, digits, `.`, `_` and `-` only, not
  dots alone and not a Windows device name, so every path stays inside `data_dir`. So **one agent serves every model
  shipped to it**; without `"model"` the worker runs the model node.json names (`pack`, `native`, `ple_gguf`,
  `expert_profile`, optional with `data_dir`).
- `"nemochonk"` in node.json names a second engine program, for a model without a pack (a NemoChonk GGUF, whose
  `"model"` has no `"pack"`):

  ```json
  "nemochonk": {"exe": "/opt/strata/bin/strata-nemochonk", "args": ["--cpu-threads", "8"],
                "lib_dirs": ["/opt/strata/bin"]}
  ```

  `stratanet join` and `stratanet update` write the block when a release has the program. The main PC has no
  node.json: `stratanet model FILE.gguf` names the program in its run config ([POOLS.md](POOLS.md)). `null` means
  none. `"exe"` is needed, the other two are optional. The program gets its own `"args"`, never the ones above it, and
  node.json's `"lib_dirs"` when it names none. Only this file can name the program, not a `/start`. Keep the program
  and its libraries outside `data_dir`, where a `/put` could replace them. The agent reads node.json when it starts, so
  restart it after a change. With an unknown key or a wrong type in the block it does not start. `GET /info` then has
  `"nemochonk": {"version": ...}`, what the program prints for `--version`: null when it does not run, or has not
  answered yet (`/info` waits one second for it, and a later one has it). For such a model the agent refuses a `/start`,
  and the worker on that port keeps running, when:
  - node.json has no `"nemochonk"` block;
  - a shard is missing or cannot be read, or the file is another model's;
  - `"extra"` has a flag other than `--max-context`, `--stage-bind`, `--vram-reserve-mib`, `--vram-reserve-later-mib`
    and `--kv` (`"extra_allow"` does not count here);
  - `"cache"` is not `auto`, or `"session_dir"` is true;
  - a check every model gets fails: the cards, the RAM the PC lends or has free.
- `"gpu": [CARD, ...]` in a `/start` runs the worker on those graphics cards, numbered as nvidia-smi numbers them
  (the engine's `--gpu`), run by VRAM, the largest last, whatever order the list has. With two or more cards,
  `"split": [K1, ...]` gives the layer each card after the first starts at, one cut fewer than the cards, inside the
  worker's layers (the engine's `--layer-split K1,... --split-device 1,...` on a worker, which needs an engine that
  runs a worker on several cards); several cards without it are refused, and so are cuts beside one card.
  `/info`'s `"ports"` gives each worker's `"split"`, and its `"start_split": true` says the agent takes it. Without
  `"gpu"` the worker runs on the card CUDA numbers 0. `"cards": [CARD, ...]` in node.json limits the cards the PC
  lends: a `/start` naming another is refused, and one without `"gpu"` runs on CUDA 0's card, or the first card it
  lends when that one is kept out. The pool sends `"gpu"` whenever the owner, the lender or the default names cards,
  two at most (`GET /pool`'s `"cards_per_pc"`). A VRAM limit is shared over the cards by their size: the first card's
  reserve goes as `--vram-reserve-mib`, the later cards' as `--vram-reserve-later-mib`.
- `"gpu_clocks": {"graphics": [MIN, MAX], "memory": [MIN, MAX], "gpu": INDEX}` locks the GPU's clocks (on GPU INDEX
  and the worker's cards, else every GPU) while a worker runs. It is meant for Windows workers, and works on any OS
  where the agent runs as administrator (Windows) or root; otherwise the `/start` reply and the tuner say "NOT
  locked". The clocks are reset when no worker runs: after a `/stop`, a worker that exits (also while its restart
  waits), or the agent stopped with Ctrl+C or Ctrl+Break (SIGTERM on Linux). A killed agent or a closed console
  window leaves them locked until `nvidia-smi -rgc -rmc` or a reboot. `"agent_bind"` lets the agent listen on every
  interface, so the tuner's link test runs over the stage link when the workers use a second NIC.
- A worker that ends without a `/stop` (a stall report, an error of its own GPU, a crash) is started again with its port's last `/start`
  that listened, after 5 s, doubling up to 300 s; a run of 10 minutes or more starts the wait from 5 s again, and a
  restart that fails counts as an end. Each decision is a line on the agent's stdout. `/stop`, a new `/start` on the
  port and the agent's end cancel a pending restart. A refused `/start` (a flag not allowed, a model not shipped)
  changes nothing on its port. `"restart": false` in node.json turns it off. `stage-worker-PORT.prev.log` is the
  last run that listened before the current one (`GET /log?port=P&prev=1`): a start moves the log there only when
  its run listened, so a stall report survives restarts that fail before they listen. `GET /info` has `"ports"`: per
  port, whether it runs, the restarts so far, the last exit
  (code, time), the next start's time while one is pending (epoch seconds), `"begin"` and `"end"`, the layers of
  the last `/start` that listened there (null when none is remembered; `"end"` null for the last worker), and
  `"gpu"`, the cards it runs on. Each card in `GET /info` has `"link_gbps"` and `"link_at"`: the speed from RAM to
  the card the engine measured at a worker's start (its "PCIe probe" line, read from the log) and when, kept in
  `card-links.json` beside the logs; null when never measured, or when the card at that number has another name now.
- Other endpoints: `GET /ping`, `GET /live` (each GPU's load, temperature, power, `"used_mib"`, `"vram_mib"` and `"shared"`,
  `"cpu_load"` and RAM),
  `GET /info` (GPU with its SMs and highest clock, RAM, `"cpu"` with the CPU's model and
  physical cores, `"engine"`: the release the agent's files come from (a packaged Terminal's `VERSION`, else the source
  tree's `LINK_VERSION`), with data_dir `"drive"`: `"kind"` (`nvme`, `sata`, `usb`, `hdd` or null), `"pcie_gen"` (NVMe
  on Linux only), `"writable"` (checked once), `"total_mib"`, `"free_mib"` and after a `POST /drive` its rates in
  `"read"`, or null if the folder is missing or its free space can't be read; the clock setting, and in `"idle"` the
  free VRAM and RAM last read while no worker of this agent ran; `"trust"`: `"peers"`, `"link_test"` and
  `"drivers"`, the ids (the first 16 hex characters of a fingerprint) in `peers/`, in `link-test/` and of the PCs
  that drive the agent, this PC included, with `"drivers"` null without an `overseers/` folder, and `"trust"` null
  while the key folder does not load), `POST /stop`, `GET /log`, `POST /sink`, `GET /source`
  and `POST /send` (a link test; `"pings": N` adds N round trips, and the answer says how this PC reaches the target:
  `"kind"` `lan`, `direct` or `relayed` with its `"region"`, or null; `GET /source?mib=0&bytes=B` answers B bytes and
  `"bursts": [B, ...]` on `/send` answers `"bursts_ms"`, the median of five requests of each size on one warm
  connection, with B from 1 byte to 1 MiB and up to 16 sizes; `"mib"` on either is 0 to 64 and `"pings"` at most 100,
  anything else gets 400), `POST /put`, `GET /ranges`, `GET /sha256` (for `stage_ship.py`), `POST /fetch` and
  `GET /fetch` (for `stage_fetch.py`, [Download the model on each PC](#download-the-model-on-each-pc)). A stop waits up
  to 180 s for the worker to exit (a worker with ~30 GB of pinned experts takes more than 30 s to unpin).
- `POST /drive` (`{"seconds": S}`, 2 by default, at most 10; overseers only): times reads of the model file under
  data_dir past the page cache, S seconds in decode's pattern (three 768 KiB slices at random places in flight
  together) and S in prompt's (32 readers of 6 MiB windows). The file is the one with the most stored bytes, skipping
  unfinished downloads and (on Linux) mostly empty files. It answers `{"ok": true, "decode_mb_s", "prompt_mb_s",
  "direct", "file_mib", "at"}`: MB/s, `"direct"` false when the file system refused unbuffered reads (the rates are
  then the page cache's), the stored MiB read from and the time (epoch seconds). A failed probe answers 400 with
  `{"ok": false, "error": ...}`, and a second probe while one runs answers **409** with `"error": "busy"`. The last
  good probe's rates show in `GET /info`'s `"drive"` as `"read"` until the agent restarts.
- `POST /service` (`{"name": NAME, "action": "start" | "stop" | "status"}`, opt-in): runs one of node.json's
  `"services"` - `{"NAME": {"start": [ARG, ...], "stop": [...], "status": [...], "timeout_s": 300}}` - and answers its
  exit code, seconds and the last 40 lines of its output. Only those argument lists run (no shell, nothing taken from
  the request), one `/service` at a time (a second one meanwhile answers **409** at once), at most `timeout_s` (1 to
  3600 s; then the command and what it waits for are ended). For another engine's helper on this PC
  that a main process elsewhere switches to, for example one behind a server's `model_control`
  (DETAILS.md, "Sharing the GPU"). A command that leaves a daemon behind (`setsid nohup`) still returns: the output is
  read from a file, not a pipe. A daemon it starts runs in the agent's service, so restarting the agent's unit ends it.
- `POST /trust` (`{"add": [PEM, ...], "drop": [FINGERPRINT, ...], "peers": true?}`, an overseer or this PC): hands
  out certificates. Without `"peers"` they may run the link tests and nothing more: it writes only the key folder's
  `link-test/`, one file per certificate named from its whole SHA-256 fingerprint (`FINGERPRINT.pem`) and holding the
  certificate written again from its DER, and `drop` deletes the files there that hold that certificate. With
  `"peers": true` it works on `peers/` instead, the folder the workers link with, and a PC added there gets what any
  PC in `peers/` gets: its engine may link with this PC's workers and drive them as their main process, and it may run
  the agent's link tests (the server gives a worker its chain neighbours this way). An add is written the same way,
  and a drop deletes only `FINGERPRINT.pem` holding that certificate alone, so a file put there by hand stays.
  `overseers/` and `cert.pem` are never touched, and one call changes one folder. It answers `{"ok": true, "added":
  N, "dropped": N}`. A PC without an `overseers/` folder answers **403** (`this PC has no overseers/ folder: give it
  certificates by hand`). It answers **400** and writes nothing when any entry is refused: a PEM that does not hold
  exactly one certificate or does not load, this PC's own certificate or an overseer's (to add or to drop), a drop
  that is not 64 lower case hex characters, more than 64 entries in `add` or in `drop`, a `"peers"` that is not true
  or false, or an add that would leave more than 64 files in the folder. The agent reads the folder again on its next
  request, so no restart is needed. While a file in `link-test/` does not load (one put there by hand, say), the
  agent leaves the folder out and says so in its log: `peers/` and `overseers/` keep working, and the PCs only in
  `link-test/` are refused until it loads.
- Every JSON body the agent reads is at most 256 KiB: a `Content-Length` that is not a number, is negative or is
  over that answers **400** and closes the connection. `/put` and `/sink` are not JSON and read their bodies in
  pieces, as before.
- Shipped files are sparse: on Windows they are marked sparse and grown with `SetEndOfFile` (NTFS and ReFS would
  otherwise write the gaps as zeros), so 84.77 GiB of shards holding 8 layers took 11.94 GiB of disk. A drive that
  cannot hold sparse files (FAT32, exFAT) is refused with that reason.
- `GET /ranges?path=P` answers `{"ok": true, "path", "size", "ranges", "fp", "recorded"}`: the file's size (null when it
  is missing), the byte ranges written so far, the fingerprint of the file they came from, and `"recorded"`, true when
  `P.ranges.json` is there. A recorded file is a shipped part, holes everywhere but its ranges, even with no range yet
  (a `/put` writes the record before its first byte); a file without one, a finished download say, is whole. A hole
  reads as zeros, so the agent's `/start` would run on it without an error: `stage_tune.py start` reads `"recorded"`
  before it starts a worker.

**`terminal/tools/stage_ship.py`: send a node only its layers.** From the PC that holds the whole model it sends, to a node
agent's `data_dir`: every GGUF shard's header and the tensors of the node's layers at their own offsets, in files of
the shards' full sizes (sparse on the node, so the loader and the pack's index work unchanged); the non-layer tensors
except the PLE table (`per_layer_token_embd`, ~26.8 GB for RVN IQ3_S), which only a node running layer 1 would need;
the pack directory, the expert profile and optionally the engine's directory. For a NemoChonk GGUF leave `--pack-dir`
and `--profile` out. Every `*.gguf` in `--model-dir` counts as a shard, so keep other models, quants and companion files
(`mtp-`, `mmproj-`) out of that folder. What the node already has is skipped
(a source file whose header or size changed voids what was written of it), and every 64 MiB piece's sha256 is
compared on arrival.

```
python3 terminal/tools/stage_ship.py --agent https://192.0.2.11:7840 --tls-dir /opt/strata/stage-tls \
    --model-dir /data/models/<model> --pack-dir /data/packs/<pack> \
    --profile /opt/strata/data/expert-profile.bin --layers 26-47
```

- The pieces overlap: a reader thread reads and hashes them ahead, and `--parallel N` senders (default 4) put them,
  each on its own keep-alive connection, so reading, the link and the node's writes run at once instead of in turn.
  At most N + 3 pieces are in memory (448 MiB with 4). `--parallel 1` sends one piece at a time.
- The first piece that fails (an HTTP error, a sha256 that differs) stops the run with its file and offset; the
  pieces that arrived are in the node's `/ranges`, so the same command resumes.
- The agent takes several `/put`s to one file at once (each at its own offsets) and keeps the connection open after
  a `/put` answered ok; every other answer closes it. The shipper sends each piece's sha256, and the agent records
  the piece only when the bytes that arrived match it (a damaged piece is sent again on resume).
- An older agent (one request a connection) and an older shipper work with the new ones, but an older agent ignores
  the sha256 it is sent: it records a damaged piece, and a resume skips it. Update the agent first.
- Measured on one Windows PC through a link emulator (30 MB/s shared, 5 ms added each way, 1 GiB): the one-at-a-time
  shipper 28.1 MB/s, the new one 29.4 (the link full). With a node that takes 1 s more per piece (a slow disk's
  flush), 19.4 MB/s before, 25.3 with `--parallel 3` and 28.2 with `--parallel 4`. Not yet measured on a real WAN.

Measured over 1 GbE: RVN IQ3_S layers 36-47 to a WSL2 node, 16.64 GiB in 217 s; RVN layers 40-47 and UD-Q4_K_XL
layers 40-47 to a Windows node, 11.39 GiB in 211 s and 15.51 GiB in 184 s; UD-Q4_K_XL layers 24-39 to a Linux node,
27.63 GiB in 342 s, and layers 40-47 more later (12.85 GiB in 162 s, the rest skipped). The UD-Q4_K_XL workers and
PC C's RVN workers in the measurements above ran from these sparse files (PC B's RVN worker had a full copy).

**`terminal/tools/stage_tune.py`: the layer-split tuner**, run on the main PC. It measures for real: for every configuration
it restarts the workers (through their agents) and the main server, reads one long prompt and three short ones, and
takes each stage's own times from the timing lines.

```
python3 terminal/tools/stage_tune.py tune  cluster.json OUTDIR    # measure and search; writes OUTDIR/main.json, nodes.json, report.md
python3 terminal/tools/stage_tune.py apply cluster.json OUTDIR    # start the workers as nodes.json says, then serve OUTDIR/main.json
```

```json
{ "main": {"config": "/opt/strata/strata-q4_k_xl.json", "exe": "/opt/strata/build/strata",
           "cwd": "/opt/strata", "python": "/opt/strata/.venv/bin/python", "port": 8080,
           "api_key_file": "/opt/strata/api-key", "extra": []},
  "nodes": [{"name": "pc-b", "agent": "https://192.0.2.11:7840", "host": "192.0.2.11", "port": 7841, "ship": true,
             "cache": "auto", "max_layers": 24},
            {"name": "pc-c", "agent": "https://192.0.2.12:7840", "host": "192.0.2.12", "port": 7841, "ship": true,
             "cache": 1000, "max_layers": 14}],
  "ship": {"model_dir": "/data/models/<model>", "pack_dir": "/data/packs/<pack>",
           "profile": "/opt/strata/data/expert-profile.bin"},
  "tls_dir": "/opt/strata/stage-tls", "corpus": "/opt/strata/corpus.txt",
  "goal": {"measure_tokens": 32000, "answer_tokens": 500,
           "profile": [[8000, 0.3], [32000, 0.5], [100000, 0.2]], "max_context": 131072},
  "chunks": [5888], "max_runs": 8, "init_splits": [24, 40] }
```

- The nodes run in the order listed (every node but the last is a relay).
- The model's layer count and each layer's bytes come from the GGUF next to the main config's `--native`, so a split is
  balanced by bytes; `max_layers` caps a node by its RAM.
- The search: a first split by VRAM (or `init_splits`); the split that gives every stage the same measured prompt time
  per byte; the larger chunks at the better of the two (a chunk that runs out of VRAM is tried once more with the
  reserve the engine asks for); then each split point two and then one layer either way while that wins.
- The best few then read every prompt length of `goal.profile` (the score: the weighted mean of prompt / prefill +
  answer / decode), and the winner reads one prompt near `max_context` (131072, or the model's 262144).
- With `"ship": true` the tuner sends each node the layers it lacks before starting it and names the model in its
  `/start`. The report adds a note for a Windows (or WSL2) node whose clocks are not locked.
- On A + B with RVN IQ3_S (one node, 9 configurations, 12 minutes; [its report](https://github.com/lask3802/Strata/blob/remote-stage-data/bench/results/2026-10-10-remote-stage/data/tuner-rvn-2pc-report.md)) it picked K=26 at chunk 5888, the same as the
  table. On A + B + C with UD-Q4_K_XL (8 searched configurations, two profile runs and the max-context check: 33
  minutes, including shipping 18.5 GiB of layers the nodes lacked) it kept 24 / 16 / 8 at chunk 5888: a weighted
  request of 49.1 s, and a 125,230-token prompt read at 1,410 tok/s with decode at 33.8. Its report:
  [data/tuner-q4xl-3pc-report.md](https://github.com/lask3802/Strata/blob/remote-stage-data/bench/results/2026-10-10-remote-stage/data/tuner-q4xl-3pc-report.md).

`main.json` is a server config that names the main PC's key folder in its `"env"` (`STRATA_STAGE_TLS`, from
`"tls_dir"`); the folder's `key.pem` is what to keep private.

**`stage_tune.py check cluster.json OUTDIR`: test every pair of PCs.** It reads this PC and every node's `/info`,
then tests the link of every pair of PCs: 20 round trips on one kept connection (median, 90th percentile and
`loss`), then 1, 8 and 32 MiB each way, and whether the link is on the LAN, direct or relayed (Tailscale's answer on
the sending PC). `loss` is the share of round-trip requests that failed, not of packets. Each MiB size is timed on a
new connection, its handshakes included, so on a long round trip the smallest size reads low. Then short bursts each
way (`"bursts"`: for 25,000 to 400,000 bytes, the median ms of five requests on a connection already in use, as
`[bytes, a to b, b to a]`) and 8 MiB both ways at once (`"both_mbit"`: `[a to b, b to a]`). A pair that includes
this PC is tested from here. Any other pair goes through both PCs' `/send`: the first PC's for the round trips and a
to b, the second's for b to a. Tests that share a PC never run at the same time: they run in rounds with each PC in
one test per round (5 PCs take 5 rounds of 2 tests, 10 take 9 rounds of 5). The results go in `OUTDIR/check.json`,
written whole or not at all after every round, so a run that is stopped keeps what it had. A PC is named by the
first 16 hex characters of its certificate's fingerprint, never by its address, so every node in the cluster file
needs its `"fingerprint"` (`stage_join.py approve` writes it); a node without a `"name"` is saved as
"PC 1", "PC 2" and so on, by its place in the file. A pair that cannot be reached, or whose round trips all got lost, is
saved with a short reason (`refused`, `timed out`, `HTTP 404`, `no ping answered`, `agent too old`, never an
address) and the other pairs are still tested; no transfer is tried then. A PC whose `/info` gets no answer, or one
that is not JSON, has its pairs saved with that reason at once and is left out of the rounds (an HTTP error from
`/info`, such as a 403 for a PC that only allows link tests, does not leave it out). A PC that stops answering
during the round trips holds its round up to 30 s when this PC tests it, up to 120 s through another PC's `/send`.
After them it holds it at most about 7 minutes from here and about 8 through `/send`, since the larger sizes, the
bursts and the both-ways test are skipped once a size comes back neither way. An agent of 0.1.62-link.1 or older
answers `/send` without round trips, so a pair it has to test through its `/send` is saved as `agent too old`. A
pair tested from here, or through a newer PC's `/send`, still gets every number the older agent can give: it says
nothing about the link's kind, a size it cannot send is null, and a pair with an agent too old for bursts or the
both-ways test has no `"bursts"` or `"both_mbit"`. `check` exits with 1, after writing the file, when no pair was
measured. Two nodes can only test their link when each holds the other's certificate in `peers/`. For the Pools page
give `check` the cluster file's own folder as OUTDIR: the server reads `check.json` from there. This PC's entry is
named "Main PC" and holds the same facts as an agent's `/info`, its release included, except the drive: this PC is
read without a model folder, so its `drive` is null. An entry saved by an older agent has no release, so it reads as
needing a test for its hardware until `check` is run again. A new run keeps the file's other entries, and a failed
test never wipes a measured result: a pair or a PC whose new test failed keeps its last measured entry, and an entry
with an error is saved only where nothing measured is.

### The Monitor's Pools card

The web app's Monitor tab is built around the pool:

- On top: how many PCs are fine, need a look or are unknown (PCs on standby included, offline ones not counted), and
  the problems the server found, each with its PC and since when.
- The pool's line (name, model state, model, PCs, problems, tok/s), what it is doing now, and where a step's time goes
  (each PC's own layers, plus the link when there are only two PCs).
- A table with one line per PC in chain order, then the PCs on standby, dimmed, and a totals line. Each line has the
  PC's layers, a mark (OK, a problem and how long it has lasted, Unknown, On standby or Offline), its own layers and
  the network time to it (the round trip per verify window when that is not split, or the link's state when it is
  not connected: Connecting, Reconnecting, Idle: the link closed with the engine kept, the next request connects
  again; Down). A line opens into that PC's cards, with graphs of the last 5 minutes the page was open. When Apply
  moves the main PC to other cards, its graphs start again on them.
- The Log card: the problems of the last 7 days, newest first, ten at a time with Show older.

On a narrow screen each PC is a short row with its mark and one figure. A remote stage that no pool holds gets a
section of its own. A server with no pool, or whose `GET /pool` fails, shows this PC alone.

Add `screen` to the page's address, or press Screen view on the Monitor, for a display left on: it shows only the
count, the problems and a tile per PC, and says so when the server has not answered for 10 s. Esc leaves it.

The server finds the problems itself (`serve/health.py`), in its own check every 15 s, with or without a page open.
`GET /metrics?workers=1` returns the last check's `"problems"` and its time as `"checked_at"`. When the last check is
more than 45 s old, the page shows "Last checked" with its time and counts no PC as fine.

| Problem | Starts | Clears |
|---|---|---|
| Link down | Down or Reconnecting for 10 s (not when the model was unloaded on purpose), Idle while the PC's agent or worker is down, or a first link still Connecting after 300 s | when connected |
| Not answering | the PC's agent does not answer for 20 s | when it answers |
| No worker | no worker runs there for 20 s | when one runs |
| Hot | a card at 85 °C or more | under 82 °C |
| VRAM nearly full | less than 256 MiB free on a card that does not share the system's memory | 512 MiB free |
| RAM nearly full | less than 512 MiB available | 1 GiB available |

The checks are 15 s apart, so a wait can run up to 15 s longer. Figures come from each PC's `GET /live` and this PC's
own tiles. A figure that is missing, not a number, below zero or older than 30 s is not judged. A problem whose
figure goes missing stays for up to 30 s; on a PC on standby it clears at once when the pool finds that PC offline. A
worker is matched to its pool PC by its address in the cluster file, or by its place in the run config's
`"pool_members"`, so its problems keep the PC's id while the chain is still being found.

During a pool job (an apply, a benchmark, a link test, adding or removing a PC, finding the fastest setup) the check
still reads `/live` and judges the cards and the RAM. Link, agent and worker problems stay as they were, except that a
Not answering ends when the PC's `/live` answers.

What the server asks for:

| Asked | What | How often |
|---|---|---|
| Every PC of the pool in use with an agent, serving or on standby | `GET /live` | each check, and every 5 s while a Monitor tab is open |
| Each worker's agent in the chain (`"stage_agents"`) | `GET /live` | each check, and every 2 s while a Monitor tab is open |
| The same agents, and every PC of the pool in use | `GET /info` | at most every 15 s, by the pool's own read while other PCs serve, a page's `GET /pool` or a page's read of the chain; the check asks a chain worker only when none of these did in the last 15 s, and never during a pool job |
| Each worker's agent in the chain | the worker's `GET /log` | at most every 15 s, only while the Monitor or the Pools tab is open |

Callers share one `/live` answer per agent for 2 s, so no agent is asked twice in that time. An agent too old to have
`/live` answers 404 once and is not asked again until its `/info` names another release or the server restarts; its
row says the agent is too old to send live figures. Each call to an agent is cut 8 s after it connects, and the
chain's agents are asked at the same time, so one slow agent delays a check by two calls at most. The Pools tab asks
nobody for `/live`. A PC taken out of use is not asked and not judged. An approved PC in use that does not serve is on
standby; one whose agent does not answer is offline, and is not judged or counted.

One check costs each PC in use one `GET /live`, which starts no process and writes no log line there. A chain worker
also gets a `GET /info` (one `nvidia-smi` run and one log line) when nothing else asked in the last 15 s. On this PC
the check reads the cluster file, `pools.json`, `check.json` and the engine's new log lines. It reads no worker's log,
so links past the first are known only while the Monitor or the Pools tab is open.

Each problem's start and end go into `health-log.json` beside the cluster file, kept 7 days. The file is written
through a temporary file when a problem starts or ends, and again at the next check when a write fails. After a
restart a problem keeps its old start only if the first check sees it again; otherwise it ends at the restart and the
Log card says the server was down. A file that cannot be read as a log is kept aside as `health-log.json.bad` and a
new log starts. `GET /pool/log?n=N` gives the N newest entries (10 by default).

Link states and round trips come from the main engine's log, so the run config needs `"log"`; the round trips also
need `STRATA_REMOTE_TIMING=1` in its `"env"`. The server reads the log while a Monitor tab is open and at each check;
a long log since the last read is counted at up to 256 MiB per read (the reconnects show as "≥ N" and the state
"catching up" until then). A log rotated in place (emptied or cut short, as `copytruncate` does) is followed: what was
read keeps its order. A rotation is seen by the log being shorter than what was read, or by its first 64 bytes being
other ones (a rotated log grown past that before the next read); a new log that begins with the old one's first 64
bytes and has grown past it is not seen as one.

Each row also shows the PC's GPU load, temperature and power, its VRAM, its CPU load, the RAM in use and its expert
cache. This PC's figures are those of its own metric cards (with several cards: the mean load, the hottest card and
the total power). A worker with several cards shows the same over the cards its agent names for its port in
`GET /info` "ports" ("gpu"): VRAM summed, and each card's own figures in its opened row. An agent that names none
shows the first card. A worker's GPU, VRAM, expert cache,
engine version and own time per window come from that PC's node agent (`GET /info` and `GET /log`), and its GPU load,
temperature, power, VRAM in use and CPU load from the agent's `GET /live`. An agent too old to have `/live` shows "–"
for GPU and CPU, but its RAM still shows. The chain's agents are asked only when the run config says so:

- `"stage_agents"` not set, or `false` (the default): no agent is asked.
- `"stage_agents": true`: each worker's agent at the worker's host, port 7840, a relay's next worker's too.
- `"stage_agents": {"192.0.2.11:7841": "https://192.0.2.21:7840"}`: the agents it names, and no other (a worker
  that is not in it is shown without them). Use it when the agent listens on another address than the worker, for
  example a second network card. An `http://` address from an earlier run config is asked as `https://`.

The server speaks HTTPS to that URL with the engine's key folder (`STRATA_STAGE_TLS` in the engine's environment),
as the engine's link does: the agent's certificate must be this PC's or one in its `peers/`, and the agent takes the
connection only with this PC's certificate in its own `peers/`. For the main PC's first worker these are the
certificates the link already exchanges; a relay's next worker links with the relay, not with this PC, so its agent
is reached only once the two PCs hold each other's `cert.pem` too.
No proxy, no plain HTTP, and a redirect is not followed. An agent that refuses, or one this PC does not accept, shows
its TLS error on the card. The run config is read when the server starts. The key folder is read again when it
changes, so a PC that joined later (`tools/stage_join.py`) or a new key is picked up without a restart.

### The Pools page (`GET /pool`)

The web app's Pools tab draws one answer, `GET /pool` (with the API key when the server has one). The server gives
it only when the run config names a cluster file as `"pool"` (`stage_tune.py start` writes it, and so does **Start a
pool** below; a relative path is read from the run config's folder), else it answers 404.

On a 404 the tab shows a card with the commands of [From a join to a serving pool](#from-a-join-to-a-serving-pool) and a
**Start a pool** button, which calls `POST /pool/start`. That route is guarded like `POST /pool/members` (this PC
itself, JSON from the server's own page) and takes no input. It does what `stage_join.py invite` does first: this PC's
key in node.json's key folder if it has none, made by the engine the server runs, in the environment the server starts
it in (node.json's `"exe"` and `"lib_dirs"` only when the server runs no engine), and `terminal/pool/cluster.json` if
there is none (one that names another key folder is refused, and an existing file is never written over). It leaves
`overseers/` alone: the first invite makes it, as `invite` does. From then on the server has a pool of this PC alone,
and the page opens the Map, where **+ Add PCs** makes the first invite. It also adds `"pool"`, that file's full path, to the server's
run config and nothing else, written as the Settings page writes it (the earlier file kept as `.bak`), so a restart
finds the pool again; a run config that names a pool already is refused. A server started without a run config keeps the
pool in memory only: after a restart the card shows again and the button takes the same file. The members hold layers
once `stage_tune.py start` wrote `pool/main.json` and the server was restarted with it.

Its PCs are this PC and every node of the cluster file that has a `"fingerprint"`: a node without one is left out,
and the server's log says so. A PC is named by its cluster file `"name"`, else "PC n" by its place in the file, and
never by its address; the server's own PC is "Main PC". From the cluster file's folder the server reads:

- `check.json`, the results of `stage_tune.py check`: each PC's saved facts and each pair's link.
- `pools.json`, the pools: `{"v": 1, "pools": [{"name": "Pool A", "model": "MODEL", "pcs": [ID, ID], "cuts": [30],
  "path": "chain"}], "standby": []}`, each pool's PCs in chain order. While there is no such file, the answer has one
  pool that mirrors what serves: this PC, then the run config's `"pool_members"` (when the run config has no such
  list, every node of the cluster file while the engine has a `--remote-stage`, else none), with the run config's
  `"pool_cuts"` while its first cut equals the engine's last `--layer-split` (the one it uses), else that
  `--layer-split`. The other nodes are standby members, listed in
  `"standby"`: the page draws them there, never as a stage, and says they hold no layers. The Map's Apply
  writes the file through `POST /pool/layout` (below).

A saved pool is `"applied"` when it is the layout that serves: the same model, the same approved PCs in the same order,
the same cuts, as a chain (a PC that is not approved is left out of both sides). Any other saved pool is a draft, which
changes nothing that serves. The answer's `"serving"` is always the layout that serves now, in a pool's shape without a
name, also when no saved pool equals it:
`{"model": "MODEL", "pcs": [ID, ID], "cuts": [30], "path": "chain", "estimate": {...}, "measured": {...},
"workers": {ID: "runs"}, "line": null}`. `"workers"` says, for each PC of it but this one, what that PC's agent said
at its last `/info` about the worker on the cluster entry's port: `runs`, `gone` (the agent answers and runs none
there), `silent` (the agent does not answer) or `unknown` (an agent too old to list its workers, a PC not in the
cluster file, no look since the last apply ended, an apply running (a comparison's too), a look older than three
looks' time, 45 s, or, with a run config without `"pool_members"`, a PC approved after the start: only as many members
as there are cuts held layers then). `"line"` says it in words: for a gone worker "No worker runs on Server 2, so
requests are not answered until the pool is started again: ..." with the steps of the "nothing serves" line (and the
server's log gets the command), for a silent agent "No answer from Server 2: the pool may not be serving. Check that
the PC is on and someone is logged in there, or run stratanet resume on it."; otherwise it is null. The Map then says the pool does
not serve for a gone worker, and marks a silent PC "Not answering". The server only says it: it refuses
no request on it.

Each PC's facts come from its agent's `/info` (this PC's are read here), asked at most every 15 s and only while the
page asks, on threads of their own, so a slow agent never holds the answer. The first request after the server starts
waits up to 2 s for the first answers. A later one also waits up to 2 s if the PCs are being asked right then and a
request to the model has finished or an apply has ended since the last time. Its estimate is then the one
`POST /pool/estimate` gives, and a new worker reads "runs". A PC that has not answered shows its saved facts as
offline. A PC is approved
when its certificate is in this PC's `peers/`; one whose certificate is removed from there while it serves shows as not
approved, and its pool's estimate then reads "cuts do not match the PCs" (with `"pool_facts"` in the run config; without
them no pool has an estimate). Every PC and link says whether it needs a new test: never tested, older than 7 days, its
hardware or release changed, or the link's kind changed (seen from here, for this PC's own links). A drive read that
went through the file cache never shows as measured. Each pool of the serving model, and `"serving"`, gets an estimate
from `"pool_facts"` and from what the PCs measured while they served, made again only when what it rests on changes;
pools with the same PCs and cuts share one, so a renamed pool keeps its estimate. A draft's estimate is the one
`POST /pool/estimate` answers for a row of its approved PCs, cuts and path (keep included), so the page's live
estimate and the draft's are the same numbers; the Map asks for its own again whenever the server's estimates
change, since both move with every new measured prompt. It is made only while no request is served: until then a draft
keeps the estimate it had, or has none, and a served request never waits on it. A pool without an approved PC has none.
Its planner facts give each pair of the pool's PCs with a measured link its own speeds and delay, so a slow hop between
two LAN pairs is priced at its own speed. A layout other than the serving one has its rows priced in the format it
would run with once applied: bf16 where an apply would write `STRATA_REMOTE_ROWS=bf16` for its PCs, else what the run
config's env sets, leaving out a bf16 that `start` wrote itself (`"pool_rows"`). The serving layout keeps the facts its
engine was started with. No run of three or more PCs was measured, so such a pool's estimate lists "three or more PCs"
in its `"untested"`. The protection the page shows is only what this build does: TLS 1.3 with pinned certificates on
every link, a relayed link that carries only encrypted data, the API key when the server has one, and `control` and
`invite` only while the members' own reports prove them (see [Members](#members-post-poolmembers)).
The answer holds no address, URL, path or error text. A PC goes by the name the cluster file gives it, which for a PC
that joined with `stage_join.py` is `PC 2`, `PC 3` and so on until it is renamed (`stage_join.py rename`).

Each PC also has `"room"`, how many of the serving model's layers its RAM holds by the planner's RAM rule (the most
layers of which any run fits, each its experts' arena plus its pinned K/V copies, within the RAM less the keep, and
within the available RAM less 4608 MiB when its agent read it; a Windows member about half its RAM at most), null
without a RAM figure or the model's facts, `"free"`, what its agent last read free while none of its workers ran
(`{"vram_mib", "ram_mib", "at", "sets_room"}`, `sets_room` true when that lowers its room; null for the main PC and an
older agent), and `"network"`, the name
of its network ([Members](#members-post-poolmembers)), else null. `"other_models"` lists the other models this PC
holds, the GGUF models in the serving model's folder and, when that folder sits in a `models` folder, in the folders
beside it: `[{"name", "layers", "bytes", "rooms": {ID: N or null}}]`, each PC's room for it by the same rule without
the pinned K/V copies, `"rooms"` null when the shards' headers do not give every layer's experts (a dense model). Only
the headers are read, on the background look, and kept until a shard changes. The page's Map draws all of it, and the
fastest setup's job adds `"fastest_run"` and `"fastest"` ([The fastest setup](#the-fastest-setup-post-poolfastest)).

While the page is open, the server gathers what a serving chain of two PCs measured: the requests it noted (it keeps the
last 500) and the main engine's timing lines. That needs the timing lines on (`STRATA_REMOTE_TIMING=1`) and the run
config's `"args"`, as its file holds them, to match its `"pool_args"` apart from the layout flags. Otherwise the log
says once why, naming the flags that differ, and every estimate reads "needs test". Requests served while the page is
closed are gathered the next time it is open, unless the engine restarted in between. A benchmark (Tests and results)
gathers its own requests at once, page open or not, so it is the quickest way to a new pool's first estimate; until one
runs or the pool serves enough requests, the card says so. When more than 1 MiB of log came
since the last look, only its last MiB is read line by line. A serving chain of three or more PCs is not measured yet:
the log says so once per engine run, and while such a pool has no estimate its card says that is why.

What it gathers goes into `results.jsonl` beside `check.json`, one line for the main and one for the worker per look. A
line holds sums: the decode windows of the requests that count (finished, with 32 windows or more), the main's time per
row (each request's window less the planner's network and the worker's share), the worker's per-window samples of decode
windows (up to `--spec` rows), each PC's prompt chunks (the first after an engine start left out), the tokens and rows
per window of prose and of code, the prompt times, and how many text prompts read 50 to 64 tokens against how many main
chunk lines of that size there were (fewer chunk lines than prompts means the main reads such prompts as windows). A
main on several cards counts each chunk as its slowest card (the cards work on different chunks at once), and adds once
per prompt the time the last card waits for the first chunk: the other cards' own time on it, fitted against its size.
With NemoChonk the main's cards read a chunk one after the other, so a chunk counts as the sum of its cards. Its chunks
15,000 tokens or more into a prompt, once there are any, set the time of a chunk with its experts in VRAM.
No address, host or user name, path, PC name, prompt or answer goes into a line.

A line's key is the PC, its role, the model, the size of the model's files and a short hash of the engine's settings:
every flag with its value and every `STRATA_*` variable the run config's `"env"` sets or the server gives the engine a
default for, with the value the engine gets, a path by its last part only. The layout flags (`--layer-split`,
`--split-device`, `--remote-stage`, and for a NemoChonk model `--peer-device` and `--peer-direct`), the three flags
the server adds itself and `STRATA_REMOTE_TIMING` are left out. The key lists a PC's two cards in the order they run,
and names the main PC's card that only holds experts (`"expert_card"`; a benchmark row does too). So a changed setting
starts a new key, whose figures count again after 200 windows. A setting given only through the shell that starts the
server is not seen, so put engine settings in the run config.

A PC's figure for a layout adds the newest lines of its key until they hold 5,000 windows, and needs 200 of them. It
takes the lines of that very layout first, so a cut that was served is priced from its own lines, then those of each
other layout of its key, newest first, and keeps the first that gives a figure. A best row (see `POST /pool/estimate`)
starts from the serving layout's lines. The worker also needs samples of two sizes (one is enough without drafting,
when every window has one row), and each PC needs prompt chunks of two sizes, the larger at least twice the smaller. A
line older than 7 days, or of a PC whose hardware or engine
changed since, no longer counts. Past 1,000 lines each key keeps its newest lines up to 5,000 windows (at most 500
lines), so one busy model never pushes out another's, and a line the server does not understand is skipped. A PC
without a figure is named in the log once, with the reason.

An estimate's `"assumed"` lists what it rests on that was not measured for its layout: `prose counts` or `code counts`
(the pool served fewer than 200 windows of that kind, so reference counts are used), `rows` (a kind's rows per window
lie outside what a PC was measured over), `cut` (a PC holds another number of layers than it was measured with),
`first token` (priced as a prompt chunk), `cold experts` (NemoChonk only: a 4K and a 30K prompt were not both
measured, so the main's extra time for experts not in VRAM is left out and prompt times may read low), `one prompt`
(NemoChonk only: a prompt time was measured only once. If a PC was busy then, the figure can be too high until the
benchmark has run twice more), `long prompts` (no chunk 15,000 tokens or more into a prompt was measured;
a 30K prompt then reads about 9% low) and `near cut` (a best row's search stopped at the main's lowest layer count, see
`POST /pool/estimate`). The first token of the 50-token reference request is priced as the windows a main reads a short
prompt in, when it was seen doing so. That rule is checked against prompts of 44 to 56 tokens; a shorter prompt reads
about 0.115 s low. The 4K and 30K prompt figures add 0.115 s a request, a fixed part the planner does not price: it was
measured on the short prompts of one pool and is taken as the same for every pool. The first token gets none of it:
read as windows it already matches what was measured, and priced as a prompt chunk it is marked `first token`. Every
figure is the engine's own time: a client sees its first token a little later.

After an answer, NemoChonk's VRAM holds the experts that answer used. The next prompt needs others. Until those are in
VRAM, each chunk copies them to the GPU or leaves them to the processor ([NEMOCHONK.md](NEMOCHONK.md),
`--cold-min-tokens`). So the first chunks take longer than later ones. The planner does not know this before a run, so
measured prompts (the benchmark's, or any other of that size) correct the first token, 4K and 30K figures. The serving
layout shows its measured times. Another cut of the same PCs adds what the planner left out, scaled by the main's
layers. A prompt sent right after another one reads faster than the 4K figure. NemoChonk's main sends a chunk only when
the worker is done with the one before, so the estimate adds the link's time for a chunk to the worker's.

A pool's `"measured"` is what that very layout measured, each figure a number or null: `prose_tok_s` and `code_tok_s`
pooled over its requests, `first_token_s`, `prompt_4k_s` and `prompt_30k_s` the median time to read prompts within 10%
of 50 (without pictures), 3,804 and 30,137 tokens (33, 2,766 and 21,512 for NemoChonk, whose tokenizer reads the
benchmark's prompts as fewer tokens). It is null while the layout has no line that counts.

The page's test buttons send `POST /pool/check` (JSON from the server's own page, with the API key when there is one).
`{}` tests every pair of approved PCs whose link, or either PC's own entry, was never tested or needs a new test,
`{"pcs": [ID, ...]}` every pair of approved PCs with one of those PCs, and `{"pair": [A, B]}` that pair. The ids are
PCs of the cluster file, and both PCs of every pair must be approved. Without a pool the answer is 404; a body that is
not an object, one with both keys, an id that is not an approved PC, or a pair of one PC gets 400. The answer comes at
once, `{"ok": true, "pairs": N}`, and the check runs on its own thread in the server, the same check as
`stage_tune.py check` for those pairs: the facts of the PCs of those pairs read again (no other PC is), pairs with this
PC tested from here and the others through a PC's `/send`. `check.json` is written after every round with only those
PCs and pairs put in, so a check that stops (the server ends) keeps every other result, and a failed test keeps the last
measured result of its pair or PC: an entry with an error is saved only where nothing measured is. `GET /pool`'s
`"check"` says whether one runs, how many of its rounds are done, how many pairs it has (`"pairs"`) and how many of them
ended with an error (`"failed"`); its `"error"` holds a short reason only when the whole check could not start or
stopped. A link whose saved entry is an error carries that short reason as `"error"`, and the page reads "Test failed:
REASON" there. After a check the page saw running it says "Test finished." or "Test finished. N of M links could not
be tested."; a page opened later shows no such line. One check runs at a time: a second one, or one asked while a
request is being served or a layout is being applied, gets 409. A request that arrives while a check runs is served as
usual, but both are slower then, since the check's transfers share the link: the request takes longer and the numbers
measured meanwhile read low. No drive is tested from here.

`POST /pool/estimate` answers "what if" for the serving model (JSON from the server's own page, with the API key when
there is one). It takes up to 12 rows, each a layout of approved PCs and made-up ones in chain order, the first the
main:

```json
{"new":   [{"id": "new-1", "gpu": "RTX 5070", "vram_mib": 12288, "ram_mib": 32768}],
 "links": [{"a": "9f2c41d07a3be118", "b": "new-1", "ping_ms": 20, "mbit": [300, 300], "kind": "direct"}],
 "rows":  [{"pcs": ["9f2c41d07a3be118", "new-1"], "cuts": [30]}, {"pcs": ["9f2c41d07a3be118"]}]}
```

The answer is `{"v": 1, "estimates": [...]}`, one estimate per row in the same order, in the shape of a pool's
`"estimate"` and always with `"assumed"`. A row's `"cuts"` may be left out for one PC (it has none) or for as many PCs
as serve (it takes the serving cuts). Otherwise it needs one cut fewer than its PCs, or `"best"`. Cuts of the right
number that do not rise, or that fall outside the model's layers, do not get a 400: that row reads "cuts do not match
the PCs". A row's `"path"` is `"chain"` (when left out) or `"ring"`, which the planner prices with the last PC sending
straight back to the main; the engine has only the chain, so a ring row is a preview. A best row is a chain.

- **A best row** (`"cuts": "best"`, at most one per call) lets the planner pick the cuts, on the 4K prose job. It may
  drop or move any PC after the main; the main stays first. Its answer adds `"layout": {"pcs": [...], "cuts": [...]}`,
  the PCs the planner kept in its order and their cuts, and is the estimate of that layout; a dropped or moved PC shows
  by comparing it with the row's `"pcs"`. Two limits hold the search near what was measured: the main keeps at least
  its measured layers less 3 (the planner's own trust distance), and every PC keeps the what-if RAM keep (below). When
  the first limit is what stopped the search, `"assumed"` holds `near cut`: a pick with the main holding fewer layers
  was not tried. A row with a PC that has no figure in its role, measured or taken from a PC with the same GPU (below),
  reads "needs test" without a search, and so does a row with a pair of PCs without a link, with that pair in
  `"untested"`. `GET /pool` never searches.

- **A made-up PC** (`"new"`, at most 7) has an id of letters, digits, `.`, `_` or `-` (at most 32) that no PC of the
  cluster file has, a GPU name, and VRAM and RAM in MiB. It is always untested. It takes the measured figure, in the
  role it holds in the row, of the first approved PC that uses exactly one GPU of the same name (case and the words
  "NVIDIA" and "GeForce" ignored) and VRAM within 10%. Its GPU entry in `"working"` then reads `"source": "assumed"`
  with `"like"` naming that PC, and `"assumed"` gets `same GPU`. With no such PC measured in that role it has no GPU
  time, and the row reads "needs test", or the planner's reason when the layout cannot fit even so: such a row is
  asked once more with stand-in GPU times, since with the cuts given only RAM decides whether it fits.
- **A PC that never served** (or has no figure in the role it holds in the row) is treated the same way when it
  uses exactly one GPU: it takes the figure of a PC with the same GPU, marked `same GPU`. So a layout with a
  new member has an estimate as soon as its link test passed, until it serves and its own figure replaces that one.
  With no PC of that GPU measured, as in a pool that has not served yet, it still reads "needs test". The serving
  layout's own row, and its estimate in `GET /pool`, take such a figure too, marked `same GPU` in the same way; a
  PC's own figure wins once it has one.
- **A typed link** (`"links"`) gives a pair's round trip in ms and its speeds a to b, then b to a, in Mbit/s. Its
  `"kind"` is `lan`, `direct` or `relayed` (`direct` when left out), which sets the band and the relayed ranges. It
  replaces a measured link of the same pair for this answer, is always untested, and a typed link between neighbours
  adds `typed link` to `"assumed"`. Every pair of a row needs a link, measured or typed, else the row reads
  "needs test" with the pair in `"untested"` (not the serving layout with nothing made up, which is read as
  `GET /pool` reads it). A typed link never changes the row format: apply decides that from the PCs' addresses, and
  a made-up PC has none, so a made-up PC behind a typed `relayed` link is priced in the format the row's real PCs give
  (fp32 unless the run config's env sets bf16).
- **Memory.** In a what-if row each PC's RAM room is its RAM less the cluster file's `ram_keep_mib` for it, else 6144
  MiB (what a worker was measured to take besides its experts and K/V, plus the engine's own floor), and the pinned K/V
  copies count against it (`kv_host_layer`, which `stage_tune.py start` saves as the run config's
  `"pool_node_facts"`), so a PC that would run short of RAM in use does not read as fitting. With its agent's reading
  of what is free, the room is also at most the available RAM less 4608 MiB (a worker's 3.7 GiB beside its layers and
  some to spare), and its VRAM room at most the free VRAM. The serving layout with
  nothing made up holds neither: it serves, so it fits, and that row is exactly the pool's estimate in `GET /pool`.
  A typed link between two of its PCs makes it a what-if row like any other, keep and K/V copies included.

Without a pool, or without `"pool_facts"`, the answer is 404. A body of another shape, an id that is not an approved or
made-up PC, a link from a PC to itself or a pair typed twice, cuts of the wrong number, more than one best row, or more
than 12 rows gets 400.
While a request is being served or queued (asked before every row), or while another estimate runs, the answer is
409. A running check does not block it. The rows are worked out on the request's own thread, about 85 ms per planner
call and up to about 10 calls a row. When the planner fails, that row and every later one read "the planner failed"
without asking it again. Nothing is written, no agent is asked, and nothing it answers can be applied. It knows no
other model than the serving one, searches for cuts only in a best row, and has no drive term (a made-up PC has no
drive).

`POST /pool/layout` saves the pools (the Map's Apply sends it) as `pools.json` (JSON from the server's own
page, with the API key when there is one). Its body is the file's shape, `{"v": 1, "pools": [{"name", "model", "pcs",
"cuts", "path"}], "standby": [ID, ...]}`: 1 to 8 pools, each with a name of 1 to 32 characters (trimmed; no control
character, line break or direction mark) that no other pool has, 1 to 8 PCs in chain order, cuts that rise from 1 (and
go no higher than the model's layers less one, when the layer count is known) and number one fewer than the pool's
approved PCs (none when it has none), and a path of `chain` or `ring`; no PC may be named twice. A PC that is not
approved may be in a pool or on standby, and it holds no layers. A body of another shape gets 400. A pool of another
model than the one served, or a PC that is not in the cluster file, gets 409: the page read an older pool and has to
load it again. The file is written whole, through a temporary file beside it, with only those fields; the answer is
`{"ok": true}`, and the next `GET /pool` works out the drafts' estimates. Two saves: the last one wins. Saving never
touches an engine, an agent or the cluster file, and nothing serves differently until a layout is applied (below). A
pool whose first PC is not this PC (which holds the first layers), or a ring, can be saved but can never be applied.
While an apply or a comparison runs (below), a save gets 409 `apply_running` ("A layout is being applied. Try again when
it ends.") or `bench_running` ("A benchmark is running. Try again when it ends.").

### Applying a layout (`POST /pool/apply`)

`POST /pool/apply` switches the pool to a saved pool: it stops the engines, starts them with the new ranges, and puts
the old layout back when a start fails. It is guarded like `POST /pool/check` (JSON from the server's own page, else
415; the API key when there is one). The body names a pool of `pools.json` as it is saved: `{"name": "Pool B", "pcs":
[ID, ID], "cuts": [32]}`. The answers:

- **202** `{"ok": true}`: every check below passed, and the apply runs on a thread of its own. `GET /pool`'s
  `"apply"` follows it.
- **400** for a body of another shape; **404** without a pool, or without a saved pool of that name.
- **409** `layout_stale` when the body is not that pool as `pools.json` holds it (the page read an older file) or the
  pool is of another model than the one served; `check_running` while a link test runs, `apply_running` while another
  apply runs, `members_running` while a members action runs, `bench_running` while a benchmark runs; `settings_saving`
  while the Settings view saves the run config; `apply_refused` with one of the lines below, or "The server is shutting
  down." while it does.

Everything that refuses an apply is checked before anything stops, in this order, and the first that holds is the
answer. The agents are only asked (`/info`, `/ranges`, `/fetch`), each call for at most 10 s; nothing is started or
stopped, and nothing is written but, at the last check, the neighbours' certificates a member lacks in its `peers/`
(see [More than two PCs](#more-than-two-pcs-relay-workers)), after which its `/info` is read again:

| What | The line |
|---|---|
| A ring | A ring cannot be applied: the engine runs only a chain. |
| The first PC is not this PC | Its first PC must be Main PC, which holds the first layers and the head. |
| Right after a server start: Main PC has two or more cards, they are not read yet, and `check.json` lacks their SMs or top clock, or, for Main PC alone, a card that its pick or run config names. Also when `nvidia-smi` is there but the last reading gave no card, for Main PC alone with such a card named. Apply then asks for the reading. Not on an AMD or Intel engine | Main PC's graphics cards have not been read yet. Try again in a moment. |
| It serves already (not while the last apply's `down` stands and the engine has not been loaded since: the files still name that layout, but it does not serve) | This layout is already serving. |
| This PC was a member before, and its model files hold only the layers it was sent: its own new layers are missing | The main PC holds only a part of m.gguf: 5120 MiB of what is needed is missing, as m.gguf.ranges.json beside it says. Put the whole file there, delete that .ranges.json file, then try again. |
| With a NemoChonk model and `"expert_card": "none"`: Main PC holds too few layers to cut between two cards | Main PC holds too few layers in this layout to share them between two graphics cards. |
| A member not approved | PC 3 is not approved yet: approve it or move it to standby. |
| A member's agent does not answer `/info` | PC 3 does not answer: start its agent, then try again. |
| Another release (the agent's `"engine"` against this PC's; two unknown ones count as the same) | PC 3 runs release A, this PC runs B: update it first. |
| With a NemoChonk model: no `"nemochonk"` in the agent's `/info` | PC 3 has no NemoChonk engine in its node.json: add it there first. This PC runs B. |
| With a NemoChonk model: another version of that engine there than this PC's | PC 3 runs NemoChonk engine A, this PC runs B: update it first. |
| With a NemoChonk model: that engine there or here did not give its version. It may only have been slow: a member is asked twice, and the next apply asks again | PC 3's NemoChonk engine did not give its version: try again. If that does not help, check that the engine starts there. |
| The new run config cannot be made (`stage_tune.py`'s own checks of the split, the members and their trust) | The new run config could not be made: the server's log says why. |
| A member's model is set in its own `node.json` | PC 3's model is set in its node.json, so this server cannot see its files: name the model in the cluster file. |
| A member's agent would refuse a flag its new worker gets (the agent's `/info` lists what it allows in `"extra_allow"`; an agent too old to list them is not checked, and refuses at the start as before) | PC 3's agent would refuse --bad-flag: add each to extra_allow in its node.json, or take it out of the cluster file. |
| A member lacks bytes of its new layers, and this PC's own files lack them too | The line above about a part of m.gguf. |
| A member lacks a byte of its new layers (the same check as `start`'s, above) | PC 3 does not hold layers 30 to 47 on its drive: download the model there (stage_fetch.py), then apply. |
| A member's new port runs, supervises or is about to restart a worker the old `nodes.json` does not name | PC 3 already runs a worker on its port that this pool did not start. |
| An old worker no longer runs the layers of the old `nodes.json`, or the engine does not link to its first worker | The pool was changed from outside since it was started: start it again by hand (stage_tune.py start), then apply. |
| The run config has no `"pool_facts"`, and a layout over members serves | The model's facts were never saved: start the pool once more with stage_tune.py start, then apply. |
| The same, and the run config has no `"pool_members"` either (the engine links to a worker of a pool set up by hand) | This pool has no layout yet: run stage_tune.py start, then restart the server on the run config it writes (pool/main.json). |
| A PC of the layout has no RAM figure in `check.json` (a link test fills it in) | PC 3's RAM is not known yet, so the fit cannot be checked: run a link test first. |
| It does not fit (each PC's RAM less 6144 MiB, or its `ram_keep_mib`, and its free RAM less 4608 MiB by its agent's newest reading; a PC without a measured speed does fit) | This layout does not fit: REASON. For each PC whose free RAM set its room it adds: Other programs on PC 3 leave 12.0 GiB of its RAM free. |
| With a NemoChonk model and a card named for the experts on Main PC, or Main PC alone with the pool's own pick or on one card: the card for the layers cannot hold all of Main PC's layers, the head, the engine's work buffers and the VRAM reserve (its whole VRAM counts, not what is free now) | This layout does not fit: Main PC's RTX 3080 cannot hold layers 0 to 20 and the head (10.2 GiB needed, 10.0 GiB of VRAM), and the other card only holds experts. On one card the line ends after the sizes. |
| With a NemoChonk model and `"expert_card": "none"`: one of Main PC's two cards cannot hold its part of the layers (the work buffers, the reserve and the head's room count on both); alone, the larger card cannot hold them all | This layout does not fit: Main PC's RTX 3070 cannot hold layers 0 to 7 (9.1 GiB needed, 8.0 GiB of VRAM). |
| The planner failed or took too long, so the fit is not known | The fit could not be checked: the server's log says why. |
| A link between neighbours of the chain was never tested | The link between Main PC and PC 3 was never tested: run a link test first. |
| A `before_load` command or `model_control` in the run config (another program could take the GPU meanwhile) | This server runs a before_load command or model_control, so another program could take the GPU while the engines restart: apply by hand (stage_tune.py start). |
| A member's agent runs a download | PC 3 is downloading a model: try again when it ends. |
| A member's agent does not answer whether it runs one | PC 3 does not answer: start its agent, then try again. |
| No `nodes.json` beside the run config, or a run config without `"pool_members"`, while a layout over members serves | This pool was started by an older stage_tune.py: start it once more from the command line. |
| The run config's file changed since the server started (a Settings save, an edit by hand) | The run config changed since this server started. Restart the server, then apply. |
| Two neighbouring members, neither of them this PC, of whom one does not hold the other in its `peers/` and this PC holds no certificate of one of them (the `"peers"` of its agent's `"trust"` in `/info`; an agent too old to report it is not checked), so their workers cannot link ([More than two PCs](#more-than-two-pcs-relay-workers)) | Server 2 and PC 3 are neighbours in this layout, but their workers cannot link without each other's cert.pem: copy Server 2's from its key folder into PC 3's peers/ folder and PC 3's into Server 2's, where it is missing, then try again. Nothing was changed. |
| The same, when the apply or comparison was not started by a PC that may manage the pool (members.refusal: the main PC or its LAN) | Server 2 and PC 3 are neighbours in this layout but do not hold each other's cert.pem yet, and the main PC hands them out only when this is started on it or from its LAN: start it from there once, or copy them by hand. Nothing was changed. |
| A member that lacks a chain neighbour in its `peers/` does not take that neighbour's certificate (its agent refuses `/trust` or does not answer) | PC 3 did not take the certificates of its neighbours in this layout: make sure its agent runs and this PC is in its overseers/ folder, or copy them into its peers/ folder by hand, then try again. Nothing was stopped, and the members before it in the chain keep any certificates they were given. |
| A member took them, but its agent still does not report them (an agent too old to take `"peers"`) | Server 2 and PC 3 were sent each other's cert.pem but still cannot link: update their agents, or copy Server 2's from its key folder into PC 3's peers/ folder and PC 3's into Server 2's by hand, then try again. Nothing was stopped. |
| An agent's answer cannot be read | The checks could not be finished: the server's log says why. |

**A first layout.** While Main PC serves alone (a pool from **Start a pool**), Apply gives the pool its first layout
the same way, with no old workers: no `nodes.json` is read and none is stopped. The new run config keeps the model
name clients use. A `--prefill` that is not a number (setup's `auto`) becomes 2048, and a missing `--max-context`
131072, since every worker needs a number; Main PC's engine gets the same two values as its workers, so a restart loads
what was tried. Without saved facts, or with facts saved for other engine arguments than the new run config's
(`"pool_args"`, the layout flags left out), the apply starts with a step of its own, `facts`: after the wait for
requests the engine stops, `strata --plan-sizes` reads the facts with the engine's own exe and environment, the engine
starts again on its old arguments and the facts are saved in the run config. Then the fit is checked with the other
checks, asked again. A failure there leaves Main PC serving alone ("The model's facts could not be read or saved: the
server's log says why. Main PC serves alone again."). The lines of the way back say "Main PC serves alone again", or
that Main PC did not come back serving alone either. A first layout that did not finish (the server stopped, or its
way back ended `down`) leaves `apply.json`: the next start says "A first layout did not finish, so Main PC serves
alone, as its run config says. A worker of that layout may still run on PC 3: the next apply stops it.", and the next
apply counts those workers as the pool's own and stops each one that still runs where no new worker takes its port.

**Another model.** To switch the pool to another model, apply Main PC alone, which stops the workers. Then start the
server on the other model's run config (with the same `"pool"`) and apply a layout. A member's entry in the cluster file
names one model. When that is not the one served, its worker gets Main PC's names, and the layers it lacks are copied to
it. The entry stays as it is.

- **A folder for each run config.** `nodes.json` and `apply.json` lie beside the run config the server runs, and
  `stage_tune.py start` writes `main.json` there too, so two models in one folder would overwrite each other's files.
- **One set of settings for each member.** Flash Next's workers get all of an entry's `"extra"` and `"cache"`. A
  NemoChonk worker gets only what its engine takes: `--vram-reserve-mib`, `--vram-reserve-later-mib`, `--stage-bind` and
  `--max-context` (where Main PC's value wins, as for Flash Next). `--kv` always comes from Main PC's run config: every
  PC needs the same one, and the two models take different values. All other flags are left out, and `"cache"` counts
  as `auto`. The entry is not changed, so the next Flash Next layout uses all of it again. The apply's result names
  what was left out: "Pool B serves now. Saved settings not used for this model: --kv-resident, "cache" (PC 3).
  They stay saved." `stage_tune.py start` prints them too. If you set `"cache"` to keep VRAM free on a member, set
  its VRAM limit instead: that one counts for both models.
- **When Main PC cannot hold the whole model.** To serve a NemoChonk model alone, its RAM must hold every expert. With
  less, you cannot go through Main PC alone, to that model or away from it. Switch from the command line instead: stop
  the server, stop the workers with `stage_tune.py stop CLUSTER OLD_FOLDER`, run `stage_tune.py start CLUSTER NEW_FOLDER
  --layer-split K --config RUN_CONFIG` for the other model, then start the server on the `main.json` it wrote. This way
  copies nothing, so send each member its layers of that model first (`stage_ship.py`).

**Main PC alone.** A saved pool of Main PC alone (`"pcs": [MAIN], "cuts": []`) is applied as any other: the
workers stop, `nodes.json` is removed, and the engine starts on the run config without `"pool_cuts"`,
`"pool_members"` and the layout flags. If it does not start, the pool from before is put back. After an apply that
ended `down` it starts the engine again. When the model needs more RAM than Main PC has, the engine reads the rest
from its drive by its own rule, which is slower. `"drive_read": false` in the cluster file's `"main"` block (the
switch "Read from the drive when memory is short" in Main PC's panel) refuses such a layout instead: "Main PC's
RAM holds about 47 of the 54 GiB the model needs there. Turn on "Read from the drive when memory is short" in its
panel to apply this layout.", or, with its RAM not known, the line for that above. The NemoChonk engine keeps every
expert in RAM, so there a layout that does not fit Main PC's RAM is refused, whatever the switch says. Only Main PC
reads from its drive. The run config keeps the pool's `--prefill`, `--max-context` and model name.
With both cards picked or none, the engine shares all layers between Main PC's two usable NVIDIA cards, and the run
config gets `"gpu"`. The cut is the engine's own, as at any server start on two cards (`--layer-split auto`, or the run
config's `"layer_split"`), and is not written into the args. Where it cannot, it runs on the larger card of the pick,
or of those its run config names. With one card picked it runs on that one. Parking and `--pipeline-windows` work on
both cards here. Session files, `STRATA_ADAPT_OVERLAP`, `STRATA_PCIE_BALANCE` and `STRATA_HC_REQ8` do not: with no pick
they keep it on one card, with both picked they are off (a Qwen4 model's session files work on both). An AMD or Intel engine runs on the largest
picked card alone. The NemoChonk engine is different, see
[Several graphics cards in the main PC](#several-graphics-cards-in-the-main-pc).

Then the apply, in this order:

1. **Waiting for requests.** From here a new request to `/v1/chat/completions`, `/v1/messages` or `/v1/responses` gets
   503 with `Retry-After: 30` and "The pool is changing its layout. Try again in a minute or two." (code
   `pool_applying`), and so do `POST /load` and `POST /v1/images/generations` (the words without the code).
   `POST /unload` and the idle unload answer busy while the engine runs and "not loaded" once it is down. A request that
   was running or queued before is answered on the old layout: the apply waits for it, at most 300 s. Past that nothing
   is changed, requests are served again, and the result says so. Then every check above is asked once more, since the
   wait can be long: one that refuses now changes nothing either, and the result is `unchanged` with its line (the
   pool's own line when `pools.json` changed meanwhile).
2. **Stopping.** `apply.json` is written beside the run config, this PC's engine stops, and every worker of the old
   `nodes.json` is stopped, each on its own port. One that does not stop counts as a failed start: no new worker starts.
3. **Starting a worker**, one step for each, the last of the chain first, through its agent as `stage_tune.py start`
   does it.
4. **Starting Main PC**: the engine starts again on its own arguments with only `--layer-split`, `--split-device`,
   `--remote-stage` (for a NemoChonk model also `--peer-device` and `--peer-direct`) and `STRATA_REMOTE_ROWS` changed,
   with one try. Its READY is waited for at most 300 s, whatever
   `engine_ready_s` says; then the server does what follows any load (a saved conversation comes back, the VRAM
   reserve a client asked for is applied again). No `--plan-sizes` run happens: the saved facts are kept. From this
   start on, `GET /pool`'s `"serving"` already holds the new PCs and cuts, while `"apply"` still runs, so the page
   reads the pool as not serving until the apply ends.
5. **Done**: `nodes.json` is written, then the run config (every Settings edit and the saved facts kept), then
   `apply.json` is deleted, and `GET /pool` reads the new layout as serving. When only that delete fails, the result is
   still `applied` and the log says so.

One call to an agent takes at most 660 s. From the step times of the two-PC runs measured so far, requests get 503s for
about 68 to 104 s; a way back takes about as long again. A link test, a model switch and a Settings save answer 409
while an apply runs.

The worst case, from the caps in the code: 300 s of waiting for requests; the checks asked again (10 s for each agent
call: three for each new member and one for each of its model files, one for each old member, and up to 60 s for the
planner); up to 45 s for this PC's engine to stop; 660 s for each old worker's stop; 660 s for each new worker's start,
and 660 s more for the stop of the one that fails; 360 s for Main PC (READY, then 60 s to end a start that did not get
there). A way back adds 660 s for each new worker's stop, 660 s for each old worker's start (and 660 s for a failing
one's stop) and 360 s for Main PC. Not all of these fall on one path: after a new worker fails Main PC is not started,
and after an old worker fails on the way back it is not started again. The longest path with one old and one new
worker is a Main PC that does not start and then an old worker that does not start either: 300 + 45 + 660 (the old
worker's stop) + 660 (the new worker's start) + 360 (Main PC) + 660 (the new worker's stop) + 660 (the old worker's
start) + 660 (its stop) = 4,005 s. So a client can be kept at 503 for up to about 67 minutes plus the checks; each more
worker adds up to 1,320 s.

**The way back.** When a step fails, the engine gets its old arguments back, every new worker that started is stopped by
its agent and port (a failing one too, when its agent took the port or did not answer), the old workers start again
from the old `nodes.json`, and the engine starts on its old arguments with one try. The files were never changed, so
`apply.json` is deleted: the result is `back`, "Pool B could not start: REASON. The old layout serves again." The
reasons are fixed: `Main PC's engine did not stop`, `Server 2's worker did not stop`, `Server 2's worker did not
start`, `Main PC's engine did not start`, `its files could not be written`, `an agent's answer could not be read`; an
agent's or the engine's own words go only to the server's log. A new worker that does not stop on the way back is
named in the log and at the end of the line ("A worker of the new layout may still run on PC 3."). When the way back
fails too, nothing serves: the engine is ended (it may still have run on the new layout), the result is `down`,
`apply.json` stays, and the server's log names the command that starts the old workers, with the Python the server
runs under and `stage_tune.py`'s full path, so it works from any folder; start the agent of every worker that does not
answer first. The line says the same: "Pool B could not start, and the old layout did not come back either: REASON.
Nothing serves now: start the agent of every worker that does not answer, then start the old workers with
stage_tune.py apply (the server's log gives the whole command), then send a request." The next request starts this
PC's engine again on its old arguments, as after any crash. When Main PC's start does not reach READY in 300 s and then
cannot be ended either, on the apply or on the way back, that start still holds the engine, so it is not started
again: the result is `down` with its own line, "Pool B could not start, and the old layout did not come back either:
REASON. Nothing serves now, and the engine cannot start again until this server is restarted: start the agent of
every worker that does not answer, then start the old workers with stage_tune.py apply (the server's log gives the whole
command), then restart the server. Its files still hold the old layout, so it comes up on it." On the apply, REASON is
that Main PC's engine did not stop.
An error nobody expected ends the apply as `down` too, with the reason that an agent's answer could not be read.

What is on disk:

| When | The run config | `nodes.json` | `apply.json` |
|---|---|---|---|
| Before the apply, and while it waits for requests | old | old | none |
| From stopping until Main PC is up | old | old | `{"v": 1, "pool", "from": {"main", "nodes"}, "to": {"main", "nodes"}}` |
| Done | new (written second) | new (written first) | deleted last |
| After a way back | old | old | deleted |
| After a way back that failed | old | old | kept |

`GET /pool`'s `"apply"` says how it goes: `{"running", "pool", "pcs", "cuts", "from", "step", "pc", "step_s", "done",
"steps", "result", "line", "at"}`. `pcs` and `cuts` are the layout it loads and `from` the PCs that served when it
started, in chain order, so the Map shows the PCs it adds and takes out until it ends. `step` is
`waiting`, `stopping`, `worker` (with the PC's name in `pc`), `main` or `back`, and `step_s`
the seconds spent in it; `done` and `steps` count the steps (on a way back `steps` becomes the steps up to the one
that failed plus one for the way back, so a two-PC apply whose worker does not start reads "step 4 of 4" while the
old layout is put back, and one whose Main PC does not start reads "step 5 of 5"); `result` is `applied`, `back`,
`down` or `unchanged` (nothing was changed) with its fixed `line`, and `at` when it ended. It holds no agent's or
engine's text. A `down` result (the cut-off one below included) is no longer shown once the server's engine has been
loaded again: `"apply"` then holds no result, since the old layout serves. A `STRATA_REMOTE_ROWS` that
`stage_tune.py start` or an apply wrote by itself is taken out of the new run config when every member of the new
layout is on the LAN; one the person wrote stays.

**A server stopped in the middle.** A server's start never starts or stops a worker. When it finds `apply.json` beside
its run config, it reads it against the files, and writes only files:

- both files already hold the new layout (only the delete of `apply.json` failed): `apply.json` is removed and the
  log says nothing was cut off;
- the run config is the old one but `nodes.json` holds the new layout (cut off between the two writes): the old
  `nodes.json` is written back from `apply.json`, and the log says so;
- a first layout (`"from"` names no worker) whose run config is not written yet: no `nodes.json` is written,
  one that holds the new workers is removed, and `"apply"` reads `down` with the first layout's line above;
- otherwise an apply was cut off: the log says so, that the old workers may be down, and the command that starts them
  again (as above, with the server's own Python and the tool's full path), and names every PC whose worker of the new
  layout may still run. `GET /pool`'s `"apply"` reads `down` with that line.

The old run config and `nodes.json` are then whole on disk, so `stage_tune.py apply CLUSTER OUTDIR` starts the old
workers and removes `apply.json` (and so does `stage_tune.py start`); the next request then starts this PC's engine. A
worker of the new layout that still runs is stopped through its agent (`/stop` with its port).

### Benchmarks (`POST /pool/bench`)

`POST /pool/bench` measures the pool for real: the server sends a short, fixed set of requests to its own engine,
works out the five figures the page shows (prose and code tok/s, first token, the 4K and 30K prompts), and keeps a row
beside what the estimate said. With a list of layouts it compares them: it applies each in turn, benchmarks it, and
puts the layout that served back at the end. It is guarded like `POST /pool/apply` (JSON from the server's own page,
else 415; the API key when there is one).

**The requests**, one at a time, in this order: a warm-up ("Reply with one word: ready.", 8 tokens, not counted), three
prose requests (a short story about a lighthouse keeper, how a refrigerator keeps food cold, the story again; 400
tokens each), three code requests (a Python LRU cache class with type hints and a test; 500 tokens), three short
questions (why the sky is blue, houseplants in winter, bicycle gears; 200 tokens), a 4K prompt (a log haystack of
about 3,800 tokens with a passphrase in the middle; 32 tokens) and a 30K prompt (the same at about 30,100 tokens; 32
tokens). The 30K prompt is sent only when every neighbour link of the layout was a LAN when tested and still is one
where this PC sees its kind now, and the engine's context holds at least 31,161 tokens; otherwise its figure is null
and the page reads "Left out". Each prompt starts with "Request N." or "Batch N.", N new on every run, so nothing is read from the
conversation cache. Each request goes through the same code a chat request takes after HTTP, so it is a served
request like any other: it shows in the Monitor's history and totals (not in the request list) and its timings are
gathered into `results.jsonl` under the layout it ran on, before any apply starts a new engine run. On the request
itself: thinking off, temperature 0, repetition penalty 1, frequency and presence penalties 0, and no conversation
checkpoint, whatever the shared Chat settings say. On a single-slot engine a benchmark still replaces the conversation
the engine holds, so the next turn of a chat reads its prompt again.

**The figures**, with the page's own arithmetic, from the benchmark's own history rows (each found by its request's
id): decode tok/s per kind pooled over the requests with 32 decode windows or more (an answer counts as code at 2.8
tokens a window or more, so the short questions count as prose; for a NemoChonk model, with or without
`--lookup`, the benchmark's own code requests count as code), and the median engine prompt time of the prompts within
10% of 50, 3,804 and 30,137 tokens read
(the model's own sizes, as above). One request may take at most 300 s and the whole benchmark at most
900 s. The benchmark stops at the first request that fails, hits a cap or is cancelled, and keeps the figures of the
requests that finished.

**The body and the answers.** `{}` benchmarks the layout that serves (named as the saved pool equal to it, else
"Serving now"). `{"layouts": [{"name": "Wide", "pcs": [ID, ID], "cuts": [34]}, ...]}` compares 2 to 4 layouts of the
serving model, each checked as `POST /pool/layout` checks a pool, named once, none given twice. They need not be saved
pools: on the page, Compare's "Add another layout" takes any approved PCs after this PC, in the order they are
ticked, with the planner's best cuts filled in, so a PC reached over the internet can be compared with one on the LAN.
The layout that serves is always part of a comparison and goes last; when it is not in the list it is added (named as
above), so a list without it holds 1 to 3.

- **202** `{"ok": true}`: it runs on a thread of its own and `GET /pool`'s `"bench"` follows it.
- **400** for another body; **404** without a pool.
- **409** `layout_stale` for a layout that names a PC the cluster file no longer has; `bench_refused` with "A layout of
  one PC alone is not benchmarked in this build.", "The server is shutting down." or, for `{}`, "The model is not
  loaded: send it a request, then run the benchmark." (while it runs nothing may start the engine, its own requests
  included); `check_running`, `apply_running`, `members_running`, `bench_running` ("A benchmark is running. Try again
  when it ends.") while the pool does any of these; `settings_saving` while the Settings view saves the run config;
  `switching` ("The model is being switched."); `request_running` ("A request is being served. Try again in a
  moment.") while a request is reserved, running or queued: it is refused, not waited for; `apply_refused` with "NAME:
  LINE" when a layout of a comparison cannot be applied, LINE being one of the apply's lines above. Every layout of a
  comparison is asked before anything runs, the one that serves too, for every reason but "This layout is already
  serving.", so the end is known to be able to put it back.
- **500** "Nothing was run: bench.json could not be written beside the cluster file."

Before the 202 the agents are only asked: nothing is started, applied or written.

**While it runs** the server holds the same flag an apply holds: a request to `/v1/chat/completions`, `/v1/messages` or
`/v1/responses` gets 503 with `Retry-After: 30`, code `pool_benchmarking` and "The pool is running a benchmark. Try
again in a few minutes.", also while a comparison applies a layout; `POST /load` and `POST /v1/images/generations` get
503 with those words, `POST /unload` and the idle unload answer busy, and a link test, an apply, a members action, a
model switch and a Settings save get 409 (`bench_running` for the last two, with the same words). On the test PCs
one benchmark took about 67 s with the 30K prompt and 52 s without; a comparison of two layouts about 5 minutes of
503, the engine down about 3 of them. The worst case from the caps: 900 s for each benchmark, and for each apply
what the apply section above gives (about 67 minutes with one worker on each side), so two layouts can keep clients
at 503 for over two hours.

**A comparison**, step by step: the estimate of every layout is taken first (as `POST /pool/estimate` answers it,
with what was served so far gathered), then for each layout: its apply (the apply above, run inside the benchmark's
hold of the pool, on the layout as given), its benchmark, what it measured gathered, and its row. How each apply
ends:

| The apply | The row | Then |
|---|---|---|
| `applied` (or "This layout is already serving." for the one that served: an earlier step went back onto it) | the benchmark's | the next layout |
| `unchanged` (refused at its turn: something changed since the checks) | `refused`, with the apply's line | the next layout |
| `back` (its start failed, the old layout serves again) | `did not start`, with the apply's line | the next layout |
| `down` | `did not start`, with the apply's line | stops at once: no further apply is tried, the result is `down` with the apply's line, which says what to run |
| "The server is shutting down." (at a turn, or at the restore after a cancel) | none | stops: the result is `cut off`, and `bench.json` stays for the next start |

When the last apply (the layout that served) does not end applied, the result is `not restored`: "Pool A could not be
put back after the comparison: LINE Pool B serves now.", where Pool B is the last layout that did apply (after `back`
and after `unchanged` alike) and LINE is the apply's line without "The old layout serves again." (that old layout
is Pool B). The page shows it as an error that stays.

An error the comparison does not expect, while another layout serves, puts the layout that served back the same way:
the result is `failed` ("The comparison stopped on an error: the server's log says why. Pool A serves again."), or
`not restored` or `down` as above. When putting it back itself stops on an error, the result is `not restored`: "The
comparison stopped on an error and Pool A could not be put back: the server's log says why. Pool B serves now."

**Cancel.** `POST /pool/bench/cancel` (the same guard, any body): the request that runs is cancelled at once; an apply
that runs is never cut, the comparison stops after it. Then, when another layout serves, the layout that served is
applied again, without a benchmark. 200 `{"ok": true}`, or 409 `bench_idle` "No benchmark is running." A cancelled
layout gets a row that says so (`cancelled`, with the figures of the requests that finished).

**`GET /pool`'s `"bench"`**: `{"running", "kind" ("one" or "compare"), "pool" (the layout of this step), "step"
("apply", "bench", "restore" or null), "request", "requests" (the request that runs and how many there are), "layout",
"layouts", "seconds" (since the start, while it runs), "result", "line", "at"}`. No text of an agent or an engine is
in it. The results and their lines:

| `result` | `line` |
|---|---|
| `ok` | "The benchmark of Pool A ran.", or for a comparison "The comparison ran: Pool A serves again." (for three or more PCs: "Measured on the whole chain only: no estimate can rest on it yet.") |
| `failed` | "Request 3 of 12 failed: the server's log says why.", or "The benchmark stopped on an error: the server's log says why.", or for a comparison that put the layout back "The comparison stopped on an error: the server's log says why. Pool A serves again." |
| `capped` | "Request 5 of 12 took longer than 300 s, so the benchmark stopped there." or "The benchmark took longer than 900 s, so it stopped at request 5 of 12." |
| `cancelled` | "The benchmark was cancelled at request 3 of 12.", or for a comparison "The comparison was cancelled: Pool A serves again." |
| `not restored` | as above |
| `down` | the apply's line |
| `cut off` | "A comparison was cut off when the server stopped, so the last layout it applied may still serve.", and at the next start "A comparison did not put back the layout that served before it, so the last layout it applied may still serve. The layout from before was Pool A on Main PC, Server 2 (cut at 30): to put it back, lay it out on the Map and apply it." (its PCs named as the cluster file names them) |

**What is kept.** One row per benchmarked layout in `bench.jsonl` beside the cluster file, the newest 200 kept,
written whole each time:

```json
{"v": 1, "at": 1764288000, "run": 1764287900, "pool": "Pool A",
 "model": {"name": "MODEL", "layers": 48, "bytes": 94489280512}, "engine": "0.1.66", "settings": "0123456789ab",
 "main_gpus": [1], "layout": {"pcs": [ID, ID], "cuts": [30]},
 "links": [{"a": ID, "b": ID, "kind": "lan", "ping_ms": 0.41, "mbit": [932.0, 862.0]}],
 "estimate": {...}, "own_lines": false,
 "measured": {"prose_tok_s": 67.68, "code_tok_s": 82.74, "first_token_s": 0.55, "prompt_4k_s": 3.66, "prompt_30k_s": null},
 "skipped": ["prompt_30k_s"],
 "diff": {"prose_tok_s": 0.0, "code_tok_s": -1.2, "first_token_s": 0.0, "prompt_4k_s": 2.2, "prompt_30k_s": null},
 "requests": [11, 11], "wall_s": 52.3, "result": "ok", "line": null}
```

`run` is when the comparison started (the benchmark's start for one alone); `engine` this PC's release; `settings`
the engine settings' key of the measured lines, with `STRATA_REMOTE_ROWS` (in any form) mixed in when the engine has
it, so rows measured on other row formats never share it; `main_gpus` the cards this PC's engine ran on, numbered as
nvidia-smi numbers them ([] when every card is off, null when the run config names none); `links` the newest link test
of each neighbour pair (`mbit` a to b, then b to a); `estimate` the estimate object as it was before the run;
`own_lines` whether it rested on that very layout's own measured lines (a second comparison of a layout estimates it
from the lines the first one left, so its difference is near 0 by construction); `skipped` the figures not run by design
(the 30K prompt over a link that is not a LAN, or past the context); `diff` (measured less estimate) over estimate in %,
0 inside the estimate's range, else from its nearer end, null where a side is missing, and always null for three or more
PCs (no per-PC figure is gathered for those, so no estimate rests on their figures); `requests` answered and sent;
`wall_s` the benchmark's own time. `result` is `ok`, `failed`, `capped`, `cancelled`, `refused` or `did not start`, with
`line`. No prompt, answer, PC name or address is in a row: a PC that `line` names is kept by its id. A row never feeds
an estimate (its requests already did, through `results.jsonl`).

While a comparison runs, `bench.json` beside the cluster file holds `{"v": 1, "from": {"name", "pcs", "cuts"},
"layouts": [NAMES], "at"}`; it is deleted at the end once the layout that served before serves again (or no other
layout was applied), and when the next benchmark starts. It stays when a shutdown cut the comparison off, and when
another layout was applied and the old one was not put back (`not restored`, `down`, or a restore after an error that
itself failed). A server that finds it at its start says once in its log and in `"bench"` (`cut off`, above) which
layout served before; it applies nothing and changes no other file: what serves is what the run config holds (after
each applied layout the run config holds that one). When that is the layout from before (the same PCs and cuts), it
was put back since: the server says nothing and deletes the file.

**`GET /pool/history`** (the guard of `GET /pool`) answers `{"v": 1, "rows": [...]}`, newest first:

- `"type": "bench"`: a row of `bench.jsonl` as above, with `"old": true` when it is older than 7 days or of another
  release than this PC runs, and its `line` naming each PC as the cluster file names it now ("a removed PC" for one it
  no longer holds);
- `"type": "served"`: `{"at", "model", "layout": {"pcs", "cuts"}, "measured"}` for each layout whose served requests
  the main measured, read from `results.jsonl` as `pools[].measured` reads it (nothing new is kept);
- `"type": "link"`: each link test of `check.json`, as `GET /pool`'s links, with its `"at"`.

**`GET /pool/share?at=AT`** (the same guard) builds the result file of the `bench.jsonl` row whose `at` is AT, for the
user to save and post; the app sends it nowhere. 400 without a whole-number AT, 404 without such a row:

```json
{"strata_net_result": 1, "bench": 1, "date": "2026-11-28", "engine": "0.1.66",
 "model": {"name": "UD-IQ4_XS-v31", "layers": 48, "bytes": 94489280512},
 "layout": [{"pc": 1, "role": "head", "layers": [0, 29], "gpus": [{"name": "RTX 3080", "vram_mib": 10240}],
             "ram_mib": 64512, "drive": {"kind": "nvme", "pcie_gen": 4, "read_mb_s": 2300.0}},
            {"pc": 2, "role": "worker", "layers": [30, 47], "gpus": [{"name": "RTX 5070", "vram_mib": 12227}],
             "ram_mib": 31744, "drive": {"kind": "usb", "pcie_gen": null, "read_mb_s": null}}],
 "links": [{"between": [1, 2], "kind": "lan", "ping_ms": 0.4, "mbit": [930.0, 860.0]}],
 "estimated": {"prose_tok_s": [60.0, 70.0], ...}, "measured": {"prose_tok_s": 66.67, ...},
 "difference_pct": {"prose_tok_s": 0.0, ...}, "left_out": []}
```

Every field comes from a fixed list: `bench` is the benchmark's version (it changes when the requests do); `date` the
row's UTC date (no time); `engine` the release, kept only when it is 1 to 32 letters, digits and `.+-`; `model.name`
the model file name's last part without `.gguf` and a shard's `-00001-of-00004`, kept only when it is 1 to 96 letters,
digits, spaces and `()._+-`; each PC by its place in the chain, never by its name or id, with its layers, its GPUs
(on the head only those of the row's `main_gpus`; "NVIDIA" and "GeForce" dropped, "unknown" for a name that is
not 1 to 40 of the characters above), its RAM to the GiB and its
drive's kind (`nvme`, `sata`, `hdd`, `usb`), PCIe generation and read rate (two significant figures); no CPU; each
link's kind, ping (to 0.1 ms) and rates in chain order (two significant figures), never its region. Then every string
of the file is checked: the redactor of `bench_redaction.py` (this PC's host and user names, home and temp folders,
private addresses), given the API key and every PC's id, fingerprint, name, host and agent address and every saved
pool's name, must change nothing; no string may hold `/`, `\`, `@` or `:`, nor, but the release, a dotted IPv4 form.
A field that fails is null and named in `left_out` by its path (`engine`, `model.name`, `layout.0.gpus.1.name`), and
so is a release or model name left out by its rule, and a figure the row's `skipped` names (`measured.prompt_30k_s`).
The PCs' GPUs, RAM and drive are taken as `GET /pool` takes them
when the file is built (read now from a PC that answers, else what `check.json` holds), also for an older row: a row
keeps no hardware but `main_gpus`.

One PC alone is not benchmarked in this build, and nothing schedules a benchmark: it runs only when asked.

### The fastest setup (`POST /pool/fastest`)

`POST /pool/fastest` runs the Map's **Test and find the fastest setup** (its six steps as the page shows them are in
[POOLS.md, The Map](POOLS.md#the-map)). It is guarded like `POST /pool/apply` and takes `{}`.

- **202** `{"ok": true}` once it holds the pool; it runs on a thread of its own. From then on clients get "try again"
  (a benchmark's flag), and an apply, a benchmark, a link test or a members action gets 409 `fastest_running` ("The
  fastest setup is being looked for. Try again when that ends.").
- **400** for another body; **404** without a pool; **409** `fastest_refused` "Two ready PCs are needed: approve a PC
  and start its agent, then try again." (ready: approved, its agent answers, not getting the model), the pool's busy
  answer, `settings_saving`, the refusal Apply gives the layout that serves (the job must be able to put it back), a
  ready PC that is downloading a model, or a benchmark's refusals; **500** "Nothing was run: fastest-run.json could not
  be written beside the cluster file."

Before the 202 it writes `fastest-run.json` beside the cluster file: the layout that serves and, while the main PC
serves alone, its run config. The job removes it at its end, unless the end is "not restored".

**The steps as the server runs them.** Step 1 asks every approved PC's agent for `/info` itself and fixes from the
answers which PCs the whole job uses (it stops when fewer than two answer), tests each pair that needs it (as
`POST /pool/check` with `{}`), then benchmarks the layout that serves, also the main PC alone. Step 2 gathers what was
served, then takes each ready PC in id order that has no figure as a worker, its own or one of a PC with the same GPU,
and whose RAM holds a layer: it applies the main PC and that PC, giving the PC as many layers as its room holds but at
most half the model's, and benchmarks it. From the main PC alone it first applies the first such pair as the pool's
first layout, which reads the model's facts ([Applying a layout](#applying-a-layout-post-poolapply)); when no ready PC
holds a layer it stops with "No ready PC has the RAM for one layer of this model." Step 3 reads the pool once and asks
one best row over the ready PCs, the main PC first and the others by id, with one `now` for every estimate. Steps 4 and
5 apply and benchmark the planner's pick. Step 6 takes a fixed list near it (the pick without its last PC, and the pick
with each other ready PC in place of its last PC, by id) and benchmarks the two the planner estimates fastest. It
also benchmarks the pick with one PC's cards flipped, once for each PC of the pick that may use two graphics cards and
whose cards the owner did not pick (`"cards_by"` none or `"fastest"`): one card becomes its two largest, two become its
larger one alone. A member is tried that way only when Apply would take it (its agent takes `"split"`, it is the last
PC, the main PC keeps no conversation checkpoints); the main PC is tried either way, but not alone.
A trial that Apply refuses is skipped and its reason says why. After a trial, every layout
the job loads, the layout from before too, runs each PC on the cards it ran on before the job. A winner on other cards
has them written on those PCs with `"cards_by": "fastest"` once it serves; an owner's pick is never changed. The
highest measured prose wins unless it is within 2% of the pick, and the winner serves only when it is more than 2%
faster than what step 1 measured. Otherwise the layout from before is put back and the end gives both figures: "Main PC
alone is still the fastest: 70.0 tok/s against 66.7 for the best one tried." or "Pool A stays: the best one tried was
not more than 2% faster (66.7 against 66.0 tok/s)." Every benchmark of the job is saved as a row, as a benchmark's is.

**Cancel.** `POST /pool/fastest/cancel` (the body is not read) answers 200 `{"ok": true}`, or 409 `fastest_idle` "The
fastest setup is not being looked for." The request a benchmark runs stops at once; an apply or a link test is finished
first. A cancel, or a step that fails, puts back the layout from before (from the main PC alone: its run config and
engine from before), and the end says what serves. An apply of the job that leaves nothing serving ends it "not
restored", except from the main PC alone, which is then taken back alone.

**`GET /pool`'s `"fastest_run"`** follows it: `{"running", "step", "doing", "seconds", "measuring": {"pc", "n", "of",
"skipped"}, "trying": {"n", "of"}, "result", "line", "setup", "measured", "at"}`. `"doing"` is the step's words with
what it does now, for example "Testing the links: round 1 of 2", "Measuring the layout that serves now: request 3 of
12", "Measuring each PC: reading the model's facts", "Loading it: PC 3" or "Putting back the layout from before".
`"result"` is `ok`, `cancelled`, `failed`, `not restored` or `cut off`. A server that starts and finds
`fastest-run.json` while the layout from before does not serve says "A search for the fastest setup was cut off or
could not put back what served before it. What serves now is a layout it tried, not the one from before.", then names
the layout from before, and gives it as `"from": {"pcs", "cuts"}`; nothing is applied, and the Map offers it as a
draft when it has two PCs or more. When the layout from before serves, the file is removed and nothing is said.

**`"fastest"`** is the last result, `fastest.json` beside the cluster file, or null (none, another shape, or removed
because the next one could not be written): `{"v": 1, "at", "pcs" (the PCs it chose from), "search" ("every", or
"shortcut" from four ready PCs on), "setup": {"pcs", "cuts", "path"}, "measured", "tried": [{"pcs", "cuts",
"prose_tok_s"}], "before": {"pcs", "cuts", "prose_tok_s"}, "end", "reasons": {ID: {"code", "figure", "pc"}}}`. A setup
or a row of `"tried"` that ran a PC on other cards carries `"cards": {ID: [CARD, ...]}`, and that PC's reason `"cards":
{"tried": [its cards in the pick, the other cards], "prose": [the pick's prose, that setup's], "kept": the cards it
serves on now}`, with `"first_token_s"`, `"prompt_4k_s"` and `"prompt_30k_s"` in the same order. A trial Apply refused
gives `{"tried", "code": "apply_refused", "refused": LINE}`, and a PC kept from the trial `{"code", "skipped": LINE}`,
the code `not_nvidia`, `relay_cards`, `agent_cards` or `checkpoint_cards`. A benchmark row gives each PC's cards as
`"cards": {ID: [CARD, ...]}`. A server that starts during a trial on the main PC's cards finds `fastest-run.json`, whose
layout from before names the cards it ran on, says the run was cut off, and writes those cards as the main PC's pick
(unless the owner picked them), so an Apply of that layout puts them back. A job whose way back fails does the same and
says so. `"end"` is `new`, `before_faster` or `before_within_2pct`; the reason codes are `head`, `before`, `won`,
`fastest_link`, `picked`, `within_2pct`, `measured_slower`, `estimated_slower`, `does_not_fit`, `no_figure` and
`not_answering`. The setup can be the main PC alone (`"pcs": [MAIN], "cuts": []`), which the Map applies as any other
([Applying a layout](#applying-a-layout-post-poolapply), "Main PC alone").

### Members (`POST /pool/members`)

`POST /pool/members` does on the server what `stage_join.py invite`, `approve`, `refuse`, `remove` and `rename` do
(see [Join with an invite](#join-with-an-invite)), with the same code, under the same `members.lock`, and each action
but `cancel`, `more` and `show` first finishes a change a crash cut off, as the command line does. The body is one action:

```json
{"invite": {"address": "HOST[:PORT]"}}
{"invite": {"address": "HOST[:PORT]", "minutes": 30}}
{"more": 30}
{"show": true}
{"cancel": true}
{"approve": "0123456789abcdef"}
{"approve": "0123456789abcdef", "code": "otter-maple-42"}
{"refuse": "0123456789abcdef"}
{"refuse_all": true}
{"remove": "0123456789abcdef"}
{"rename": "0123456789abcdef", "name": "Server 2"}
{"network": ["0123456789abcdef", "9f2c41d07a3be118"], "name": "Home"}
```

**Who may call it: the main PC and its LAN** (`members.refusal`; `POST /pool/start` and the `local` of an
apply, a benchmark and the fastest setup follow the same rule). On top of the guard of `POST /pool/check` (JSON from
the server's own page, else 415; the API key when there is one), a request needs no `Forwarded`, `X-Forwarded-For`,
`X-Real-IP` or `CF-Connecting-IP` header, an `Origin` that is absent or its own `Host`, and one of:

- a loopback peer (`::ffff:127.0.0.1` counts) with a `Host` of `localhost`, `127.0.0.1` or `[::1]` (any port);
- a peer on the LAN (RFC 1918 or link-local IPv4, IPv6 `fc00::/7` or `fe80::/10`, an IPv4-mapped one by its
  IPv4; not `100.64.0.0/10`, so not a tailnet) with a `Host` that is a private or loopback address literal (any port),
  and the API key when the server has one. `"pool_lan": false` in the run config turns this one off.

This holds whatever `allowed_hosts` says. A name is never taken as `Host`: a web page under a name that points at the
main PC's address (127.0.0.1 on the main PC, its LAN address elsewhere) is the same origin to the browser, so without
this rule it could make an invite, join its own PC and approve it. A request from the LAN with a name gets 403 "Open
this page by the main PC's IP address (numbers such as 10.0.0.10), not by a name, to manage members.", any other
refused request "Members are managed on the main PC or from its LAN: open this page on the main PC, from its LAN by its
IP address, or through an ssh tunnel." (with `"pool_lan": false`, "Members are managed on the main PC itself: open this
page there (localhost) or through an ssh tunnel."). Without an API key, anyone on the LAN who can open the page can
manage the pool, so set one on a network you share. Loopback lets in anyone who can open a connection on the
main PC: its other users, programs the server runs (model tools), and whatever forwards a port to loopback without a
header (`ssh -R`, socat, `netsh portproxy`, WSL's forwarding; the client sets the `Host` then). A reverse proxy in front
of the server must add `X-Forwarded-For` or not end on loopback or a LAN address, and a tunnel or port forwarder on the
main PC makes the requests it carries count as this PC's own. The guard does not stop a file tool: without an API key
anyone who reaches the server, and with one every key holder, can use an MCP tool that writes files, when the server
runs one, to change the main PC's `peers/` or `overseers/`. So when the server runs such a tool, the guard protects the
members only on a server with an API key whose holders are all trusted. The command line stays a second way to do each
action.

**The key folder.** The server's key folder (`STRATA_STAGE_TLS` in the engine's environment, the run config's `"env"`
included, else the cluster file's `tls_dir`) must be the cluster file's `tls_dir`, as `invite` checks on the command
line, so the join is checked against the `peers/` an approval writes to. Otherwise every action but `cancel`, `more`
and `show` gets 409
and the log names both folders.

**The answers.** 200 `{"ok": true, "message": LINE}` (an invite and a removal answer more, below, and an approval
adds `"fetch"`, the download command `approve` prints); 400 for another body; 404 without a pool;
409 `{"error": {"type": "members_refused", "message": LINE}}` with the command line's own
line ("No PC with this id is waiting.", "PC 3 serves now. Apply a layout without it first, then remove it.", "The main
PC cannot be removed.", "That name is taken." and the others), or `check_running`, `apply_running`, `bench_running` or
`members_running` ("The members are being changed. Try again in a moment.") while a link test, an apply, a benchmark or
another action runs, since every action but `cancel`, `more` and `show` waits for none to run; 500 when a file cannot be written (why, in
the log only). The route's own answers are sent with `Cache-Control: no-store` (the guard's refusals hold nothing to
keep).

**An invite** runs `stage_join.py`'s listener inside the server, with its limits, on the port of `address` (7839 when
it has none), for one join and at most an hour. `address` is what goes in the invite, the address the new PC reaches:
IPv4 or a name; left out, this PC's address on the default route. The new PC must reach it there: open that port in
the main PC's firewall. The main PC gets an `overseers/` folder when it has none, as with `invite`. The answer,
`{"ok": true, "invite": "strata-net:...", "until": EPOCH}`, is the only place the invite ever is: it never goes into
the log, `GET /pool`, an error line or a URL, and the server keeps only its expiry time. A second invite while one is
open gets 409 "An invite is already open. Cancel it first.", a port in use 409 "Port 7839 is in use on this PC
(another invite?).", and an address that is not `HOST[:PORT]`, or is IPv6, 400 "Not an address the new PC can reach:
give an IPv4 address or a name, with :PORT if not 7839." A join, the expiry or `{"cancel": true}` closes the listener
(the answer to a cancel comes after it closed: "The invite is cancelled.", or 409 "No invite is open.").

**An invite for many PCs** is one with `"minutes"` (1 to 120): any number of PCs may join on it until it closes,
each one only a waiting PC, as with any invite. `{"more": N}` moves its end N minutes later (1 to 120), never past two
hours from now nor four hours after it opened, and answers `{"ok": true, "until": EPOCH}`; at four hours it is refused
with 409 "An invite stays open 4 hours at most: close it and add PCs again for a new line." `{"show": true}` gives the invite again,
`{"ok": true, "invite": "strata-net:...", "until": EPOCH}`: the server keeps this invite in memory while it is open,
for this route alone, never for the log or `GET /pool`. Both are refused with 409 "No invite is open." once it closed,
and with "This invite is for one PC: it cannot be made longer or shown again." for an invite without `"minutes"`. The
expiry or `{"cancel": true}` closes it, and then every PC that joined on it and was not approved is refused: it joins
again on a new invite, so a flood of joins never outlives the invite. `{"refuse_all": true}` refuses every waiting PC
at once ("No PC is waiting." when none does). At most 32 PCs wait at once, whatever the invite: a join past that is refused
with 503 and nothing of it is kept. The joining PC says the pool has too many PCs waiting, and the log says "32 PCs
wait for approval already". Only a join with the invite's token gets that far: any other is refused as before.

**An approve with `"code"`** names the code the owner compared (null for a PC that showed none) and is refused with
409 "This PC joined again since its code was shown: compare the new code, then approve." when the PC's entry now has
another code, so a join again between the owner's look and the click is never approved unseen. The page always sends
it; without it the approve goes by the id alone, as the command line's does.

**A network's name** (`{"network": [IDS], "name": NAME}`, which the Map sends with every PC its LAN links join)
is written as `"network"` on each of those PCs' cluster entries, the main PC's on the cluster file's `"main"`; `""`
takes it away. A name follows the rule of a layout's name (1 to 32 characters, no control character or direction
mark). An id that is not a PC of the pool, or a name that breaks the rule, gets 409 and changes nothing. The Map
names an outline with the name most of its PCs have, else "Network 1", "Network 2".

**A waiting PC** is read from `members.json` alone. It is never in `"pcs"`, is not asked for `/info`, tested or
looked up for a link kind: the main PC opens no connection to the address it gave.

**After an approval** the next look at the PCs starts the link test of every pair with the new PC that needs one, by
itself and once: only when no link test, apply, benchmark, members action or "fastest setup" job runs and no request
is being served (else at a later look). It is not started again by itself, also when a pair fails; Test again does.

**The model after an approval.** An approve from the page also starts the new PC's model download, on a thread of
its own, once, never holding up or failing the approve. It sends the PC's agent the `POST /fetch` body that the
command in the approve's `"fetch"` sends when run (`stage_join.fetch_source` and `stage_fetch.start_body`, shared by
both). A PC whose agent already holds every file the model's layers from 1 up need (its `/ranges`, as an apply checks
them) gets no download, only its `"model"` in the cluster file. Every look reads each member's `GET /fetch`, and each
PC in `GET /pool` has `"fetch"`: null (no download known), `{"state": "getting", "done_bytes": N, "total_bytes": N or
null}` (null until every file's size is known), `{"state": "done"}`, or `{"state": "failed", "line": "..."}` with what
to do: the agent did not answer, it does not allow downloads, it has too little disk, or its log or the server's says
why. A download that is done and matches the main PC's run config gets its model written into the member's cluster
entry, also one that was running when the server restarted: that one is read from the agent, never started again.
While a PC is getting the model the fastest setup's job leaves it out, and an estimate row with it reads "needs test"
with it in `"untested"`.

**The handout.** Members test their links with each other's certificates in their `link-test/` folder, which allows
link tests and nothing else (the agent's `POST /trust`). At every look at the PCs (while the page asks, at most every
15 s), and right after an approval or a removal before the answer, the server reads each approved member's `/info`
and, where its `"trust"` differs from what it should hold, posts the difference to its `/trust`: its `link-test/`
holds every other approved member's certificate (taken from this PC's `peers/`) and none of a removed PC's, and a
removed PC's certificate that an apply put in its `peers/` is taken back (its `/info` is then read again). A
member that does not answer is brought up to date the first time it answers again. A member whose agent is too old to
report `"trust"` is left alone, and so is one whose agent this PC does not drive (no `overseers/` folder, or this PC
not in it: its agent refuses `/trust`; the log names it once). The first look after the server starts also finishes
an approval or removal a crash cut off, as the command line does (each later look tries again until it could), and a
removed PC is never handed out.

**Every call to a member is pinned.** Each call the server's pool code makes to a member's agent (the Pools page's
`/info`, the handout's `/trust`, the model download's `/fetch` and `/ranges`, a link test's calls, and an apply's
checks, stops, starts and way back) accepts only the certificate of that member's own cluster entry (its
`"fingerprint"`), never all of `peers/`, and follows no redirect. A cluster entry that gives another member's agent address, or this PC's, reaches nobody: that PC reads as
offline, its link test fails, and an apply that needs it is refused as "PC 5 does not answer". A worker of the old
`nodes.json` is pinned to the one cluster entry with its agent address, and named as that entry is now (so a member
renamed since the start is still stopped); when no entry or more than one has that address, it gets no call. A
cluster entry without a `"fingerprint"` gets no call at all, so a pool started by hand whose `nodes.json` names such a
member cannot be applied to from the page: give the entry its `"fingerprint"` (what `approve` writes, see
[Join with an invite](#join-with-an-invite)), start the pool again with `stage_tune.py start`, then apply. The
Monitor's Pools card is the one place that still reads the workers' agents with any certificate this PC's key
folder accepts, not pinned to each member: it only reads (`GET /info`, `GET /live` and `GET /log`), and only from
the addresses in the main's own run config ([The Monitor's Pools card](#the-monitors-pools-card)).

**A removal** is refused for a PC of the serving layout (this PC and the run config's `"pool_members"`), for this PC,
and while a link test, an apply or a benchmark runs. A run config without `"pool_members"` (one an older
`stage_tune.py start` wrote) does not say which members serve, so every member counts as serving and every removal is
refused: start the pool once more with `stage_tune.py start`, or remove the PC on the command line with `--not-serving`
when no running layout uses it. It writes in the command line's order (`"removed"`, `peers/`, the cluster entry), then
the handout drops the PC from every member. Running workers are not restarted. The message is "PC 3 removed. Engines
started before now still accept it until they restart.", and `"still"` lists, from each member's own report after the
handout, every member that may still trust the removed PC:

- "PC 2 did not answer and may still trust it: it is told when it answers."
- "PC 2's agent is too old to say what it trusts: look in its peers/ and link-test/ by hand."
- "PC 2 keeps a copy in its peers/ that this PC cannot delete: delete it there by hand." (a copy made by hand; the
  same for its `link-test/` when this PC does not drive its agent)
- "PC 2 still trusts it: it is told again when it answers." (its `/trust` refused the drop)

`GET /pool` gains, for this:

- `"waiting"`: `[{"id": ID, "name": "PC 3", "at": EPOCH, "code": "amber-kite-42"}]`, the PCs that joined and wait,
  from `members.json` alone. `"code"` is the short code the PC showed when it joined, null for a PC too old to show
  one (compare the id then).
- `"invite"`: `{"until": EPOCH, "many": BOOL, "joined": N}` while an invite is open (`"many"` for one with
  `"minutes"`, `"joined"` the PCs that joined on it), else `null`. Never the invite.
- Two lines of `"protection"`, each only while its proof holds, from each approved member's own `/info` (pinned, as
  above) at the last look, after `tls` and before `relay`:
  - `control`, "members take orders only from this PC and themselves": this PC's own agent takes orders from this PC
    alone (it has an `overseers/` folder with no other certificate), and every approved member reports exactly itself
    and this PC as the PCs that drive its agent, and this PC alone in its `peers/` (a PC there drives the member's
    worker as a main process). A member that did not answer or does not report, a second overseer, and another PC's
    certificate in a member's `peers/` (a neighbour's an apply handed out, or a copy made by hand) each leave it out.
    It rests on each member's word, which is enough for a line about members that tell the truth: a member that lies
    misstates only its own PC.
  - `invite`, "3 PCs approved" (the count of approved PCs): every approved member answered with its lists and has this
    PC among its drivers (so it can be told), no member and not this PC holds a removed PC's certificate in `peers/`,
    `link-test/` or `overseers/`, and after a removal every member was seen with no worker running and no removed PC in
    its `peers/` since then (a worker reads `peers/` when it starts, so one started before, or while a copy by hand was
    there, may still accept the removed PC). That last part is known only to the running server: after its restart,
    once any PC was ever removed, a member that runs a worker leaves the line out until it is seen without one.
  - `neighbours` is never listed: every member gets every other member's certificate, not only its neighbours'.

## What is turned off or refused

- **Refused at start** on a build without TLS (`-DSTRATA_STAGE_TLS=OFF`: the Windows AMD engine,
  `terminal/tools/hip/build_windows.bat`): every remote stage, as the main PC or as a worker ("this build has no TLS").
- **Refused at start** with a remote stage: `--batch`, `--peer-device`, `--control-vector` (and the speed
  projection, which is one), `--expert-cache-remote`, `--prefill-head-alias`, and `--pipeline-windows` on a worker
  (the main process takes it, see [Overlapping the decode windows](#overlapping-the-decode-windows---pipeline-windows-2)).
  So are a Qwen3.6-35B-A3B file (its own engine path, one GPU) and the Metal build.
- **Turned off without an error** (the log says so): the prompt cache, conversation
  parking (`--conversation-cache-mib`) and mid-prompt checkpoints (each PC holds only its layers' state, so every
  prompt is read from token 0), `--kv-grow`, pin by need (`STRATA_PIN_BY_NEED=1`: the prefix pinning stays), and
  `--adapt-async 1` on a worker (it runs the blocking adaptive tier between its windows) and in the expert arena's
  mode on the main PC (0.1.44's copy-in tier: off until it is measured with a remote stage). With `--prompt-cache N`
  given on the main process, conversation checkpoints at the prompt's turn boundaries come back: the worker keeps its
  layers' part of each ([remote-stage/CHECKPOINTS.md](remote-stage/CHECKPOINTS.md): later turns of a 16K-token chat
  get their first token in 0.32-0.44 s instead of 14.2-15.1 s on an RTX 3080 + RTX 2080 Ti, engine 0.1.43).
  Mid-prompt checkpoints and parking stay off, and session files are refused.
- **Not checked** with a remote stage: `STRATA_PREFILL_HELP`, `--adapt-async 1` on the main PC in the resident RAM
  mode, `--resident-experts`,
  `--mmap-experts` / `--resident-budget-gib` (the mapped expert source gets no layer range; it maps the whole pack),
  `STRATA_PF_FUSED=1`.
- **What 0.1.45 adds**, as it applies to a remote stage (read from the code; none of it run with a remote stage):
  - `STRATA_PCIE_BALANCE=1` is taken by a worker only. The main process runs a split of two stages (`n_stages`,
    `engine/src/program/generate.cpp:8860`), and the balance is set only on a verifier of one stage
    (`engine/src/program/generate.cpp:9153`), which a worker is. On the worker it then turns Expert Deferral off at start-up
    (`engine/src/core/verify.cpp:798-809`): with `STRATA_PCIE_BALANCE=1` on both PCs, the main PC's layers keep deferral and
    the worker's run without it. As anywhere, it needs a native pack on one GPU, no `--batch` and no `--pcie-frac`
    (`engine/src/program/generate.cpp:3561`).
  - `--prompt-cache-spread` (with `--prompt-cache N` on the main process): one rule, `evict_victim`
    (`engine/src/program/generate.cpp:9683-9709`), picks the checkpoint the main process drops
    (`engine/src/program/generate.cpp:9883`) and forecasts the chain it sends the worker as `keep`
    (`engine/src/program/generate.cpp:9739-9744`, `9753`). The worker keeps what it is told and never evicts on its own
    (`engine/src/program/generate.cpp:11821`, `11869`).
  - `STRATA_CKPT_POOL=1` recycles the main process's own checkpoint buffers (`engine/src/program/generate.cpp:9721`, `9884`).
    A worker's parts are in its own store (`engine/src/program/generate.cpp:11822`), which the pool does not use.
  - `STRATA_PRIMARY_DEVICE` is allowed on a worker: the refusal is for a layer split
    (`engine/src/program/generate.cpp:2998`), and a worker takes none (`engine/src/program/generate.cpp:2932-2935`). Its session then
    runs on that device (`engine/src/program/generate.cpp:3479`, `5165`). On the main process it is refused, since
    `--remote-stage` needs `--layer-split` (`engine/src/program/generate.cpp:2931`).
  - No effect with a one-card remote main (refused on a main over several cards): `STRATA_SPLIT_OVERLAP` needs a split over two GPUs
    (`engine/src/program/generate.cpp:8923`), and the main process's is on one (`--split-device 0`,
    `engine/src/program/generate.cpp:2892`, `2931`), while a worker has no split (`engine/src/program/generate.cpp:8897`).
    `STRATA_HANDOFF_PIPE` and `--prefill-pipe` act between a prompt path and its next stage in the same process
    (`engine/src/prefill/prefill.cpp:1424`, `2306`), and a remote stage's prompt path has none
    (`engine/src/program/generate.cpp:8654`, `8664`).

## Security

Every connection of a split (main to worker, relay to next worker) and every request to a node agent is TLS 1.3,
and each end checks the other's certificate against its own folder: the PC's own certificate and those in `peers/`.

What it protects against:

- **Someone reading or changing the traffic.** Prompt chunks, verify windows, the hidden states and the agent's
  files are encrypted and authenticated (AES-128-GCM between two engines; the agent's HTTPS takes its Python's
  choice of TLS 1.3's ciphers). A changed or replayed record ends the connection.
- **A worker that is not yours.** The main process (and a relay) links only with a worker whose certificate it
  holds. A PC that answers at the worker's address instead (a changed DNS name or DHCP lease, ARP spoofing, another
  machine on the port) fails the handshake, and the main process says whose certificate it was:
  `refused the worker at HOST:PORT: TLS: NAME (SHA256:...) is not this PC's nor in its peers/ folder`.
- **A main process that is not yours.** A worker and an agent serve only a client whose certificate they hold. A
  client with another certificate, or none, is closed in the handshake, before the worker or the agent reads a
  message from it, and the worker's log says why. A main process it serves is named in the log by its certificate's
  name and fingerprint.

What it does not do:

- **A PC whose `key.pem` was copied is that PC** to every PC that holds its certificate, and whoever can write a
  `peers/` folder chooses whom that PC accepts. `--stage-keygen` makes the folder the user's alone (mode 0700; on
  Windows a DACL of that user, SYSTEM and Administrators, not the one a folder under `C:\` inherits, which lets every
  signed-in user change it); keep it so, and run Strata as that user. To shut a PC out, delete its certificate from
  every `peers/`, `overseers/` and `link-test/` folder and restart the stages there: they read the folder at start,
  and nothing else revokes a certificate. An agent reads its folder again on its next request after a change, also
  on a connection already open, so it needs no restart. While a changed `peers/` or `overseers/` folder does not
  load (a half-copied file, say), the agent accepts only this PC until it does; a `link-test/` folder that does not
  load is only left out. The certificates' dates are not checked: a pinned certificate is the PC, also on a PC
  whose clock is wrong.
- **Few roles.** A main process can drive every worker that accepts it. A client that drives an agent can do
  whatever the agent allows: start the engine with the flags it allows, write files under `data_dir` and (with
  `"allow_put_bin"`) the engine itself. An agent run as administrator for `"gpu_clocks"` starts its workers as
  administrator too. Without an `overseers/` folder in the key folder, every PC the agent accepts drives it, except
  one only in `link-test/`. With one, only this PC and the PCs whose certificates are in `overseers/` do, and a PC
  that is only in `peers/` gets the link tests and a 403 for everything else. A PC only in `link-test/` gets the
  same, also without an `overseers/` folder; a certificate there that is also in `peers/` or `overseers/` keeps what
  those give it:

  | Path | A PC only in `peers/` (with `overseers/`) | A PC only in `link-test/` |
  |---|---|---|
  | `/ping`, `/sink`, `/source` | allowed: the link tests the tuner runs between neighbours | allowed |
  | `/info`, `/live`, `/log`, `/ranges`, `/sha256` | refused: they show the PC, its workers and its files | refused |
  | `/start`, `/stop`, `/put`, `/service`, `/fetch`, `/drive` | refused: they run or change things on the PC | refused |
  | `/send` | refused: it makes the agent connect to an address of the caller's choice | refused |
  | `/trust` | refused: it changes whom the agent accepts (only an overseer or this PC) | refused |

  The engine reads only `peers/`, so a PC that is only in `overseers/` drives the agent but does not link with its
  workers, and the agent's own client side (`/send`) does not take it as an agent. Only the agent reads
  `link-test/`: no engine links with a PC that is only there, and no tool counts it as a peer. The agent's own client
  side takes it as an agent, so two PCs whose overseer gave each the other's certificate with `POST /trust` can test
  their link without a certificate of each other in `peers/`, which would also let each drive the other's worker as
  its main process.
- **The sizes and times of messages are visible.** Someone on the network sees when a prompt is read and roughly
  how long it is (a chunk's size), and the pace of the answer (one round trip a window).
- **Floods.** Anyone who reaches the port can open connections. A worker serves one main process at a time and drops
  a connection that has not finished the handshake and its hello within 10 s; still bind the worker and the agent to
  the LAN address (`--stage-bind`, `"agent_bind"`) and firewall their ports. The agent takes at most 32 open
  connections from one address and closes the next one as it comes: keep `stage_ship.py --parallel` well under that,
  and PCs behind one public address share the 32 when they reach the same agent.
- **No address checks.** A PC is known by its certificate, not its address, so a worker may move to another address
  or NIC without new certificates.
- **The PC's OpenSSL configuration does not apply to the link.** The engine sets the versions, ciphers, keys and the
  security level (2) itself and does not read `openssl.cnf`, so a system-wide crypto policy (a higher security level, a FIPS provider) changes
  nothing on the link, and every PC links the same way. (A policy at security level 4 made the Ed25519 certificates
  unusable when the file was read.) The node agent's HTTPS is Python's, which reads the file; the agent sets the
  same security level itself, so such a policy does not stop it either.

Why it is built this way: each PC makes its own key, and the certificates are pinned (a peer's certificate must be
one in the folder, itself: one that a certificate there signed is refused), with no certificate authority, so there
is no key that could vouch for a PC nobody copied. TLS 1.3 only, with a full handshake on every connection (no
session tickets, no resumption, no 0-RTT data): a connection is made once at start and again after a lost link, so
the handshake's round trip is paid there; each message then pays for its encryption and the records' 22 bytes each.
Each direction changes its keys after 16 GiB (a TLS 1.3 KeyUpdate). Older builds (protocol 5, plain TCP with
`STRATA_STAGE_TOKEN`) cannot link with this one: this build says the other speaks no TLS
([Troubleshooting](#troubleshooting)), and an older main process sees the connection close (an older worker: "bad
message magic"). What the encryption costs, measured between two PCs over 10 GbE: 10-25 us more for a decode
window, a split that decodes as fast as without it, and ~32K-token prompts read about 4.5% slower in two runs of each
([ENGINEERING.md](remote-stage/ENGINEERING.md#tls-13-and-mutual-certificates)).

## What it works with

| | status |
|---|---|
| Model family | Qwen3.8-Flash-Next only (48 layers, 512 experts top-10, 4 hyper-connection streams, n_embd 2560). The hello checks the geometry. A Qwen3.6-35B-A3B file (0.1.44 runs it from the same binary, on its own engine path) is refused at start |
| RVN IQ3_S, native pack read from its GGUF | **measured** (two and three PCs) |
| Huihui UD-Q4_K_XL (Unsloth UD layout), native pack read from its GGUF | **measured** (one, two and three PCs) |
| Other quantizations and models of the family (the official IQ3_S, IQ3_XXS, IQ2_XS, Coder, Swift 1.5, UD-IQ4_XS) | not tested. The hand-off is fp32 rows whatever the quantization, the arena range is cut by layer from the pack's expert table and the shipper works by tensor name |
| Images (`--vision` on the main PC and every worker) | **measured** on two PCs (RVN IQ3_S, the encoder on the main PC's CPU); through a relay worker not run |
| A pack with `experts.bin`, or `--shared-expert-arena` | refused at start (the layer range needs the GGUF loader) |
| Linux, NVIDIA (CUDA 13.0) | measured: Ubuntu 24.04 in an LXC container (main), a Linux host with kernel 6.14 (worker) |
| Windows 11 native, NVIDIA (MSVC 2022, CUDA 13.0) | measured as a worker (and its node agent); as the main PC not tested here (a user ran one: see the AMD row) |
| WSL2 (Windows 11, mirrored networking) | measured as a worker |
| AMD (HIP) | Linux: builds (ROCm 7.0, gfx1100, in a container); not run here: no AMD card was available. A user ran a Radeon 8060S (gfx1151, Windows) as the worker of an RTX 5070 main PC over USB4, on 0.1.45.3-link.1 ([report](https://github.com/Niko1221/Strata/pull/1748#issuecomment-6332714185)), before TLS. **Since 0.1.54-link.1 a Windows AMD PC cannot take part in a remote stage**, as the main PC or as a worker: `terminal/tools/hip/build_windows.bat` builds with `-DSTRATA_STAGE_TLS=OFF` (no static OpenSSL has been tried with its compiler), and such an engine refuses `--remote-stage` and `--stage-worker` at start ("this build has no TLS"); Link's releases ship no Windows AMD engine of their own. A Linux AMD build has TLS as the others (a release build, `packaging/build_hip_linux.sh`, needs the static OpenSSL there too) |

| Intel (SYCL) | the SYCL port builds (oneAPI 2026.1.1, in a container) but has no remote stage: it keeps its own copies of the engine files this feature changes |
| Apple (Metal, 0.1.44) | refused at start: the Metal backend runs each verify window itself, past the remote stage's hooks. Its build compiles the link's code so the binary links (not built here: no Mac) |
| Links | measured on 1 GbE and on 10 GbE (limited to ~400 MB/s by its slot) |

## Troubleshooting

| message or symptom | what to do |
|---|---|
| decode slower on a Windows or WSL2 worker than its card should be; the worker's `wait for the GPU` far above another card's for the same layers | lock its clocks ([above](#windows-lock-the-worker-gpus-clocks)) |
| `N MiB of VRAM free with everything loaded - LOW` on a card that also drives a desktop | a smaller `--expert-cache N` (on a native pack N counts the largest blob, see [Picking K](#picking-k-and-the-chunk)); the desktop's own VRAM use moves |
| Task Manager shows many GB of "shared GPU memory" on a Windows worker | its pinned experts (12.2 GiB for 8 UD-Q4_K_XL layers), not a spill: it stayed at 14.6 GB while the worker's VRAM went from 6.8 to 5.3 GB |
| `verify: instantiate: out of memory` at the first long prompt; at start `... add --vram-reserve-mib M` | add `--vram-reserve-mib M` (the tuner adds 100 more) or use a smaller `--prefill` |
| `remote stage: cannot connect to HOST:PORT` | the main process tried for `STRATA_REMOTE_CONNECT_S` (180 s) after `waiting for the worker at HOST:PORT`. A worker that comes back later (a reboot that takes longer) is still found: the server's next request starts the main engine again, which tries anew. Start the worker and wait for `listening on`; check `--stage-bind`, the address and the firewall (Windows: an inbound rule; WSL2: a Hyper-V firewall rule too) |
| `cannot connect ...: No route to host` over a second NIC that shows its link up | check that it receives at all (`ip -s link`); a 10 GbE card here received nothing after its host rebooted until the link was taken down and up |
| a worker restarted right after a stop fails (little VRAM free) | the previous worker is still unpinning (more than 30 s with ~30 GB of experts); wait until its process is gone |
| `remote stage: no credentials folder (STRATA_STAGE_TLS)`, or `cannot read DIR/key.pem` | make the PC's key (`strata --stage-keygen DIR`) and set `STRATA_STAGE_TLS=DIR` for every stage ([Two PCs](#two-pcs)) |
| `remote stage: refused the worker at HOST:PORT: TLS: NAME (SHA256:...) is not this PC's nor in its peers/ folder` | the main PC (or the relay) does not hold that worker's certificate: copy the worker's `cert.pem` into this PC's `peers/` and start the main process again. If NAME is not your worker, another PC answers at that address |
| `remote stage: the worker refused: TLS: the peer does not accept this PC's certificate (...)` | copy this PC's `cert.pem` into the worker's `peers/` and start the worker again (it reads `peers/` at start). The worker's log names the certificate it refused |
| `the peer refused the handshake (...): no TLS 1.3 cipher suite, key exchange or signature algorithm in common, ...` | not a refused certificate: the other side is not this build of the engine (a changed one, or something else on the port). The same build on every PC |
| `the peer does not speak TLS 1.3 (...)`, or `... in the TLS handshake (a peer without TLS - an older Strata - or one that refused this PC)` | the other side runs a build from before TLS (protocol 5), or something else listens on the port: the same build of the engine on every PC |
| `this build has no TLS (it was built without OpenSSL 1.1.1 or later)` | build the engine again with OpenSSL's development files (`libssl-dev`); CMake's warning names what it did not find |
| the shipper or the tuner fails with an SSL error (`CERTIFICATE_VERIFY_FAILED`, `alert unknown ca`, `certificate required`); the agent prints `stage_node: ADDRESS refused: TLS: ...` | the same certificates as for the link, both ways: this PC's `cert.pem` in the node's `peers/`, the node's in this PC's (`--tls-dir`, `"tls_dir"`). The agent picks up a change in its `peers/` on the next connection |
| `the main process reads images (--vision): start this worker with --vision too` | add `--vision` to every worker's command, a relay's next worker's too ([Images](#images---vision)) |
| `remote stage: the two sides differ (protocol ..., first remote layer ..., K/V type ..., model pack ...)` | the same build of the engine on every PC, the same pack, and `--stage-begin` = the previous stage's K (a K/V type there: both PCs run a build from before the K/V element check - the same `--kv` and `--kv-resident` on both, or newer builds) |
| `remote stage: the two sides differ (K/V type --kv ...)` | the same `--kv` on every PC |
| `the main process reads prompts in chunks of N tokens, this worker's chunk is M` | the worker's `--prefill` must be at least the main process's chunk |
| `this worker lends the prompt path buffers for M tokens, the main process sends chunks of N` at a long prompt | the worker's cache can lend the buffers neither for the main process's chunk nor for its own `--prefill` (0.1.43.1 halves such a loan); start the main process with `--prefill M`. When only the main process's chunk cannot be lent whole (a smaller chunk can need more slots; a multi-GPU worker reads short requests in its `STRATA_SPLIT_SMALL_OWN` chunks), the worker says at the hello `its prompts lend for this worker's own chunk (M)` and needs nothing |
| `the main process's context (N) or window (T) is larger than this worker's` | the worker's `--max-context` and `--spec` must be at least the main process's |
| `ArenaExpertSource: a layer range needs a native pack read from its GGUF` | a pack directory with `experts.bin`: use a copy without it; drop `--shared-expert-arena` |
| `strata generate: remote stage: it does not support ...` | remove that flag (see above) |
| a request fails with a link error (`remote stage: ...`) or the worker's own (`remote stage (worker): ...`) | the server answers it with 503 `server_error` and `Retry-After: 30` (an error event once a stream has started), not a 400: the request was not at fault. The link was lost in the middle of the request and the engine had not connected again and gone on within `"recover_wait_s"` (300 s; [A PC drops in the middle of an answer](#a-pc-drops-in-the-middle-of-an-answer)) or its own `STRATA_REMOTE_CONNECT_S` (180 s), it was lost again before one more token, or `"recover_wait_s"` is 0. The main engine stays loaded (with `--pipeline-windows` or `--batch` it ends, and the next request starts it again: the server tries three times, 15 s apart); the next request connects anew (taking the worker over from its old connection once that has been silent for `STRATA_REMOTE_TAKEOVER_S`). If the worker itself ended (a stall report, or it exited), its agent starts it again after 5 s and more (`GET /info`, `"ports"`); the log of its last run that listened is `stage-worker-PORT.prev.log`. Without an agent, or with `"restart": false`, start it again by hand |
| the main process waits at its start, then `receive failed: timed out (no reply to the hello)` (with `STRATA_REMOTE_CONNECT_S=0`: `receive failed: timed out`) | the worker took the connection but did not answer within `STRATA_REMOTE_CONNECT_S` (180 s; with 0, `STRATA_REMOTE_TIMEOUT_S`): it is stuck in a message, or still serves another main process (taken over once it has been silent for `STRATA_REMOTE_TAKEOVER_S`, 30 s); a stuck worker ends by itself after `STRATA_WATCHDOG_S` (60 s) |
| two main processes take one worker from each other, requests failing on both | two main PCs (or two servers) point `--remote-stage` at the same worker: a worker serves one main process, and a second one waits until the first has been silent for `STRATA_REMOTE_TAKEOVER_S` (between its requests), then takes it over; so they take turns, and every request starts by connecting again |
| decode slower than expected on Linux | look at `decode expert cache hit rate` on every PC; keep the adaptive tier on everywhere (do not set `--adapt-every 0`) |
| numbers that move between runs | record the other load on every PC and repeat runs: the same configuration decoded a ~30K prompt's answer at 50.2 and 44.0 tok/s twenty minutes apart |
