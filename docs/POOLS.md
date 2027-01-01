# Pools: one model on several PCs

A pool runs one model across two or more PCs. The main PC holds the first layers and each other PC holds a later
range. The main PC alone is a pool too: what does not fit its RAM is read from its drive, which is slower. This
page gets you to a first pool, on a LAN or over the internet. The details are in [REMOTE_STAGE.md](REMOTE_STAGE.md).
The pictures use made-up PCs.

The Pools tab has three pages: the Map ([The Map](#the-map) below), where it opens, Tests and results, and Security.

![The Map on the Pools tab](img/pools/map.png)
The Map with the **+ Add PCs** box open: two PCs serve and two wait on standby.

![Pools Tests and results page](img/pools/compare.png)
Tests and results: the setups that Test and find the fastest setup tried, and the history of tests.

## What you need

- PCs with an NVIDIA card and the same Strata-Net release. An AMD card on Linux works with an engine you build for
  it, but this is experimental.
- A model of the Qwen3.8-Flash-Next family that the main PC already serves alone, from a native pack read from its
  GGUF. That is the pack setup builds with `tools/iq_pack.py`: it has no `experts.bin`, so the engine reads the
  experts straight from the GGUF shards ([REMOTE_STAGE.md, What you need](REMOTE_STAGE.md#what-you-need)). The other
  PCs get the files they need from the pool.
- A network path where each PC can open a TCP connection to the others: the same LAN, or a VPN such as Tailscale.
- Open ports: TCP 7840 (the agent) and 7841 (the worker) on each other PC, and TCP 7839 on the main PC while an
  invite waits.
- To start the pool from the Pools page: the main PC's server running with its run config (`--config`), which is
  where the page saves the pool. Without one the pool is gone after a restart.

Run the `python tools/...` commands from the `terminal/` folder, with `python3` instead of `python` where a PC only has
that. The commands the tools print already name the Python that runs them. The examples use made-up addresses:
192.0.2.10 for the main PC and 192.0.2.11 for the other PC. `~` is your home folder.

## What a member needs

- Windows or Linux with an NVIDIA card, and Strata-Net from the same release. An RTX 20 series or newer card with
  driver 580 or newer gets the CUDA 13 engine. An older card (Pascal, Volta) or driver gets the CUDA 12 engine, which
  releases have for Windows only ([OLDER_GPUS.md](OLDER_GPUS.md#nvidia-the-cuda-12-engine)). An AMD card needs an
  engine you build ([AMD_HIP.md](AMD_HIP.md)). A Mac cannot be a member yet.
- Nothing else set up: the first join installs what a member needs and no model ([By hand](#by-hand), step 2). A PC
  where setup already ran keeps what it has.
- The owner's invite line and one command ([By hand](#by-hand), step 2). It writes `~/strata-node/node.json`, this
  PC's key and a file that starts the agent at login. Downloads stay off unless you add `--download`.
- The owner's server can then start this PC's own engine with layers and flags from a fixed list, copy files into
  the data folder (the agent keeps 10 GiB free), let other pool PCs link with this PC's workers, and read the PC's
  name, OS build, CPU, cards, RAM and free disk.
- It cannot run another program, write outside the data folder, set the expert cache past your `--max-vram`, or
  download a model unless you joined with `--download`. `stratanet pause` stops it at once, and `leave` removes
  its certificates and the ones it added.

## On a LAN

Open the Pools page on the main PC (localhost), or from another PC on its LAN by the main PC's IP address
(`http://10.0.0.10:8095/`, not a name, with the server set to listen there: [Who manages the
pool](#who-manages-the-pool)), and:

1. **Start a pool.** The "No pool yet" card has the button. It makes this PC's key and `pool/cluster.json`, adds the
   pool to the server's run config and opens the Map.
2. **+ Add PCs.** The box shows the join line, with Copy and a join file for Windows and Linux. Send it privately to
   each new PC's owner, who runs it there ([By hand](#by-hand), steps 2 and 3). This PC must accept TCP 7839 while
   the invite is open: the box folds out the firewall rule.
3. **Approve.** A PC that joined waits on the shelf with a short code. Press **Approve** when its screen shows the
   same code. Its link is then tested. Downloads are off by default, so the PC reads "No model here": the pool
   copies the layers it needs from the main PC when a layout uses it.
4. **Test and find the fastest setup.** It turns on once a second PC is ready, then measures the PCs and loads the
   fastest layout it finds. **Use this PC** and **Apply** do it by hand. The first time, the engine stops while the
   model's facts are read. When a step fails, the main PC serves alone again.

### By hand

The same from the command line.

**1. Make an invite** (main PC):

```
python tools/stage_join.py invite --address 192.0.2.10 --cluster pool/cluster.json
```

It prints a line starting with `strata-net:` and waits. Send that line to the other PC's owner privately: whoever
has it can join. It is good for one PC and one hour.

**2. Join** (other PC). Either way works on a PC with nothing set up.

From a clone: get the repo, then run `stratanet` in its top folder, where `START-HERE.bat` and `setup.sh` are:

```
git clone https://github.com/ZaneZaiontz/Strata-Net
cd Strata-Net
.\stratanet.cmd join strata-net:...       Windows
./stratanet join strata-net:...           Linux
```

From the releases page: download `stratanet-install.ps1` (Windows) or `stratanet-install.sh` (Linux) and run it
with the `strata-net:...` part of the line:

```
powershell -ExecutionPolicy Bypass -File stratanet-install.ps1 strata-net:...      Windows
sh stratanet-install.sh strata-net:...                                              Linux
```

The script downloads that release's `strata-net.tar.gz`, checks it against the release's `SHA256.txt`, unpacks it
into `%LOCALAPPDATA%\Programs\Strata-Net` (Windows) or `~/.local/share/strata-net` (Linux) and joins from there.
`-Dir` (`--dir`) picks another folder. Options the script does not know, such as `--data-dir`, go on to the join.
`--dry-run` downloads nothing and prints what it would do. Without a line it only installs. Each release's script
installs that release, so for a newer one use the newest release's script.

On a PC with nothing set up, the first join makes the Python environment with setup. On Windows that installs
Python 3.12 for your user if it is missing. On Linux without a Python that can make a venv, `setup.sh` installs one
with sudo, so it may ask for your password once. The join says so first. Then it downloads the engine from
Strata-Net's release, checks it against the release's `SHA256.txt`, and gets NVIDIA's CUDA libraries with pip (about
0.4 GB, or 0.7 GB for CUDA 12). No model. If it stops part way, run the same join again: it gets only what is
missing.

The join puts `stratanet` on your PATH, so later it works from any folder: a link in `~/.local/bin` on Linux, a small
launcher in `%LOCALAPPDATA%\Strata-Net\bin` on Windows (open a new terminal first). The newest install you joined from
wins. The old names `strata-net-join` and `./strata-net-join.sh` still work. Any other command goes to `strata`:
`stratanet serve` runs `strata serve`.

Then it joins, writes `~/strata-node/node.json` if there is none, and shows a short code such as
`otter-maple-42` with the line `Tell the pool's owner this code.` The Map can also save a join file that runs this
line: put it in the Strata-Net folder and run it.

**3. The agent** (other PC). The join tool starts it now and each time you log in on this PC, with no administrator
prompt: from `Strata-Net agent.cmd` in your Startup folder on Windows (a minimized window called "Strata-Net agent"),
from the systemd user unit `~/.config/systemd/user/strata-net-agent.service` on Linux. It is ready at
`stage_node: listening on https://192.0.2.11:7840`. The main PC needs no agent. On Linux the agent stops when you log
out unless linger is on: the join prints the line, `sudo loginctl enable-linger USER`.

On Windows the tool also prints the firewall rule the pool needs, which takes an administrator, so it does not add it.
Run it once in PowerShell as administrator:

```
New-NetFirewallRule -DisplayName "Strata-Net pool" -Direction Inbound -Protocol TCP -LocalPort 7840,7841 -RemoteAddress LocalSubnet -Action Allow
```

`stratanet pause` stops the agent and takes its start at login away, and `stratanet resume` brings both
back. `stratanet leave` pauses and removes the main PC's certificate, so it no longer drives this PC, and the
certificates it added so other PCs could link with this one. The key,
`node.json`, the agent's logs and the model files it got stay in `~/strata-node` until you delete that folder.
`--dry-run` prints each step instead of doing it.

`stratanet status` shows where this PC stands: its pool, whether the agent runs and starts at login, the limits, the
data folder and the engine. The agent's own output is in its window on Windows and in
`journalctl --user -u strata-net-agent` on Linux. `stratanet update` gets the newest code and engine in a git checkout
and restarts the agent if it was running. On a PC with no model it also updates the engine, which
`START-HERE.bat --update` and `./setup.sh --update` skip. In a folder from an install script it updates only the
engine, and prints the line that installs the newest release's code. Run that, then `stratanet update` again.

On a pool member whose engine is gone, `stratanet update` installs it again: the release's engine for this PC's NVIDIA
card, checked against `SHA256.txt`, and NVIDIA's CUDA libraries, as the first join does. That holds for a PC
that left its pool too: `stratanet leave` keeps its `node.json`. An engine without a `BUILD.json` beside it was not
installed by setup, and the update leaves it alone. On a PC with an NVIDIA card, to get the release's engine instead,
move that file away and run `stratanet update`.

A join and an update also get the engine for NemoChonk GGUF models when this PC runs a CUDA 13 engine from a release
that has one (`strata-nemochonk-gguf-*.zip`), and `node.json` gets a `"nemochonk"` block that names it. A
`"nemochonk"` block of your own is kept, and `"nemochonk": null` keeps that engine off this PC. In a git checkout, the
first `stratanet update` from an older release still runs that release's steps, so it gets neither this engine nor a
missing normal one. Run `stratanet update` a second time.

The NemoChonk engine goes beside the first one. Once an update has replaced both, `setup.py --rollback-engine` rolls
both back. After this engine's first install there is no older one, so only the first engine goes back and this one
stays.

The main PC needs the same release of that engine as its members. Run `stratanet update` there too, with the server
stopped: on a main PC (it has `terminal/pool/cluster.json` and no `node.json`) it gets the engine the same way.

**Serve a NemoChonk GGUF file.** The pool must exist already ([On a LAN](#on-a-lan)), since only the normal engine can
make this PC's key. Without a pool, `stratanet model` works only when the NemoChonk engine is here already, for
example put here by hand, and the model then runs on this PC alone. With a pool, on the main PC:

1. Run `stratanet update` here and on each member.
2. Run `stratanet model FILE.gguf`. The engine checks the file first. If it refuses the file, the command stops with
   the engine's own message. Otherwise the command gets the tokenizer (56 MB, once) and writes the run config into
   `terminal/pool/NAME/`, where NAME is the file's name. `--dry-run` shows what it would write.

   A new run config gets a context of 262,144 tokens when that fits this PC's largest card, else 65,536, and the
   command says why. The engine says how much of one card the whole model takes, not counting experts, and the command
   compares that with the card's size. It also warns when the card is too small even for 65,536 tokens.

   `--context N` sets another context. If it does not fit, the command warns but writes it anyway. The server then most
   likely stops at its start with `ERROR loading engine: cudaMalloc(N MiB) failed on GPU 0: out of memory`. Run the
   command again with a smaller `--context`. The same can happen when other programs use much of the card. A smaller
   context also leaves more of the card for experts.
3. If a server runs now, apply the main PC alone on its Map, then stop it. Start the new one with the
   `stratanet serve --config ...` line the command prints.
4. Move layers to the other PCs on the Map and press **Apply**.

The server uses the address, port and API key of the run config in `terminal/` that names this pool. When there is
none or more than one, it listens on this PC only, on port 8080. Running the command again keeps your changes to the
file. To go back to Qwen, do step 3 with its run config. The settings a member has for Qwen can stay in the cluster
file: Apply leaves out the ones NemoChonk does not use and names them in its result, and Qwen gets them again
([Another model](REMOTE_STAGE.md#applying-a-layout-post-poolapply)). If the main PC's RAM cannot hold every expert, that
part also says how to start with another PC.

**Serve Qwen 4 on one PC.** Qwen4-35B-A3B needs an engine compiled for its shape. Releases have it for Linux and CUDA 13
as `strata-qwen4-linux-x64.zip`. Setup and `stratanet` do not download it. With this engine Qwen 4 has run on one PC
only, not across PCs.

1. Download the zip and check it against the release's `SHA256.txt`. Unpack it into a folder of its own, from the top
   folder: `unzip strata-qwen4-linux-x64.zip -d terminal/engine/q4_lite`. Never unpack it into `terminal/engine`
   itself: it would replace the normal engine and its `BUILD.json`.
2. Make the model's files and its run config ([QWEN4_35B.md](QWEN4_35B.md), steps 2 and 3). In the run config, set
   `"exe"` to the full path of `terminal/engine/q4_lite/strata`, `"arch"` to `"qwen4exp_q4_lite"` and `"tokenizer"` to
   the full path of the pack's `tokenizer` folder, set `"gpu"` to your own cards, and copy `"lib_dirs"` from the run
   config of your normal model. A run config from `strata launch` has `"component:strata-q4-lite"` as its `"exe"`,
   which is upstream's engine without the remote stage: put the path there instead.
3. Stop the server that runs now, then run `stratanet serve --config FILE` with that run config.

An update does not touch this folder. After one, unpack the new release's zip there again.

The join takes a few more options. `--data-dir DIR` is where this PC keeps models (`data_dir` in `node.json`); the
join prints it with its drive's free space and stops when this PC cannot write there. Downloads onto this PC are off:
the pool copies the layers it needs from its main PC. `--download` turns them on (`allow_fetch`), so an approve
downloads the whole model from Hugging Face onto this PC. A `node.json` from an earlier join keeps its setting.
`--max-vram GB` and `--max-ram GB` cap what this PC lends the pool ([Limits](#limits) below), and
`stratanet limit --max-vram GB --max-ram GB` changes them later without joining again: 0 takes one away, no
option shows them, and the agent reads them at each start. A new `node.json` also has an empty `"env"` for values
this PC's engine needs in its environment, such as `"HSA_ENABLE_SDMA": "0"`. The agent and every worker it starts get
them; restart the agent after a change.

The manual way, without the join tool, from `terminal/`: join, then start the agent with the command the join printed
last, keep it running, and start it again after each restart of the PC.

```
python tools/stage_join.py join strata-net:...
python tools/stage_node.py ~/strata-node/node.json
```

**4. Approve it** (main PC). The invite's window says `PC 2 joined and waits for approval (id 0123456789abcdef,
code otter-maple-42, ...)`. Ask the other PC's owner which code their screen shows. The code comes from that PC's
certificate and a random value picked after it, so matching codes mean the PC that joined is yours and not someone
else who got the invite first. If they differ, run `stage_join.py refuse ID pool/cluster.json` and make a new invite.
When either PC is an older version, both show the 16-character id instead: compare that.

```
python tools/stage_join.py approve 0123456789abcdef pool/cluster.json --config strata-MODEL.json
```

`--config` is the run config the main PC serves the model with alone. It lets `approve` print step 5's command
whole.

**5. Get the model onto the other PC** (main PC). Skip this for a PC with downloads off: the first apply copies the
layers it needs. For one that joined with `--download`, an approve from the Pools page starts this by itself: the PC
shows "getting the model" until the download is done, then its model is in `pool/cluster.json`. If the download did
not start or did not finish, fix what its line names and run the command below. After `stage_join.py approve`, run
the command it printed. It is quoted for the shell of the PC that printed it, and on Linux it looks like this:

```
python tools/stage_fetch.py start --agent https://192.0.2.11:7840 --tls-dir ~/strata-node/stage-tls \
    --cluster pool/cluster.json OWNER/NAME@COMMIT '*MODEL-?????-of-00004.gguf' --pack PACK --profile expert-profile.bin
```

The repository comes from the folder setup keeps the model in (`models/OWNER--NAME/`), with the commit setup pins
for it, so both PCs get the same files. `--compat-bf16` is added when the pack was built with it, and the rest comes
from the run config. If one of them cannot be read, the line says what to fill in: REPO is the model's Hugging Face
owner/name, and @COMMIT the commit the main PC's files came from.

When the download is done, `--cluster` writes the model into PC 2's entry in `pool/cluster.json` and prints it. If
you stop following it with Ctrl+C, nothing is written. Running the same command again once the download is done
writes it, but first checks every file again and rebuilds the pack, so do it before the pool starts.

**6. Start the pool** (main PC). Stop the server first if it serves the model alone. A split at 30 keeps layers 0-29
here and gives 30-47 to PC 2:

```
python tools/stage_tune.py start pool/cluster.json pool --layer-split 30 --config strata-MODEL.json
```

It starts PC 2's worker and ends with `start the server: python ...`. Run that command.

**7. Open the Pools page** on the main PC at the address the server prints once it is up, as `open
http://127.0.0.1:8095/#pool for the Pools page`. The Map shows "Pool A". Open it on the main PC, or by the main PC's IP
address from a PC on its LAN: adding, approving and removing PCs is refused from anywhere else.

**8. Test the links.** On the Map, press **Test links** in the panel beside it. It takes seconds and stops nothing.
Then the link shows its ping; pick it for its speed each way.

**9. Read the estimate** in the same panel: prose in tok/s, and under **All figures** Prose and Code in tok/s, First
token, 4K prompt and 30K prompt. Before the link test it says "No estimate yet. Press Test links first." After it,
until the pool has answered some requests with the page open, it says "No estimate yet. Press Benchmark, or keep this
page open while the pool serves requests." That button (step 11) is the quickest way.

A layout with a PC that has never served still gets an estimate once its link is tested: that PC takes the figures of
a measured PC with the same GPU, and the estimate says so. With no such PC measured it reads "needs test" until it
serves.

**10. Change and apply a layout.** On the Map, give a PC a layer fewer or more, or drag a border on the strip, then
press **Apply** ([Changing the layout by hand](#the-map)). Every check runs before anything stops, and a refusal
changes nothing. Then the engines restart: clients get "try again" for a minute or two. **Test and find the fastest
setup** does this step for you.

**11. Run the benchmark.** In the pool's panel, press **Benchmark**, then **Run benchmark**. It takes a few minutes
and stops after 15 at most, and clients get "The pool is running a benchmark. Try again in a few minutes."
**All figures** then shows the measured figures beside the estimate.

**12. Compare layouts.** On Tests and results, open **More**, and under "Add another layout" tick the PCs that follow
the main PC, in order. The planner's best first layers are filled in. Change them if you like, then press **Add**. The
layouts do not need saving. To compare your LAN layout with one that uses a PC over the internet, tick that PC instead.
Then press **Compare in turn** and **Compare**. Each layout is applied and benchmarked in turn, and the one serving now
goes last, so it serves again at the end. Count on a few minutes per layout, and no requests are answered meanwhile. The
result shows the layouts side by side.

**13. Share the result.** In **History** on Tests and results, press a benchmark's line, then **Show the file to
share**, then **Save the file**. It holds no address, host name, user name, prompt or answer, and nothing is sent
anywhere.

To add a PC later, press **+ Add PCs** on the Map and run steps 2 and 3 on that PC. Once the codes match, press
**Approve** beside it; the link test then starts by itself, and the download too for a PC that joined with
`--download`. Step 4's command still works for one PC, followed by step 5.

## The Map

The Map shows the pool that serves now, on one page:

- **The chain.** One card per PC in chain order, with its layers and how full its room is ("26 of 48": it holds 26
  layers and its RAM has room for 48 of this model). Between two cards is their link: a line with a head at each end, since the answer comes
  back along it, thicker for faster, solid for a LAN, dotted for the internet, dashed when relayed, with its ping. A
  line under the chain adds the pings up ("1 to 3: 9.5 ms · there and back 19.0 ms · links only"), and the strip under
  it shows each PC's part of the model's layers. **Rows** wraps the chain like a snake; **Stops** puts it on one line
  that never wraps, which reads better with many PCs. The page remembers the choice.
- **Networks.** PCs joined by LAN links are one network, drawn as one outline around them. There is no outline while
  the whole chain is one network. Press a network's name to rename it ("Home"); every PC on it keeps the name.
- **The totals** in one line: PCs, the VRAM and RAM they lend, and the room of all PCs against the layers the model
  needs. A PC out of use is not counted.
- **The shelf** under it: PCs waiting for approval (with their codes), getting the model, having layers copied or
  testing their link, on standby, and not answering.
- **The panel** beside it shows what you pick: the pool (its measured or estimated speed, Test links, Benchmark, "Why
  this setup?"), a PC (its cards, RAM, free memory, room, layers, link, limits, Test, Take out, Rename, Remove), a link (ping, speed
  each way, Test again) or the model (its size, the room each PC has for it, and one line for each other model on this PC: "Every
  PC can hold it", "Mini PC cannot hold it" or "Does not fit this pool"). Choosing another model there changes
  nothing.
- **Graphics cards:** a PC's panel shows each graphics card's slot and how fast data moved from RAM to it at the
  engine's last start there. A PC with two or more cards lists one per line, with each card's layers when they split
  the PC's share and the head on the card that holds it; its box on the map and its row on the Monitor show the same.
  A PC with two or more cards has a switch per card, a member's beside its limits ([Limits](#limits)), and says
  whether you picked them or left them to the fastest test. A tick past the cards a PC may use unticks the others, and
  the last ticked card cannot be unticked. While the main PC keeps conversation checkpoints (`--prompt-cache N`), a
  member may use one card and its panel says so; the main PC's own cards are not held to that. A card its lender keeps
  out shows off and locked; when it is the one you picked, the panel says to tick another. A pick or a default the PC
  does not run yet counts from the next load, with Load again.

**Memory.** Each PC in the chain has a **Memory** drop-down: closed, one bar for its graphics card and one for its
RAM; open, the size of each part. The graphics card splits into layers, cache, expert cache, other and free, the RAM
into the model, the cache copy, other and free. Layers, model, cache and cache copy are worked out from the model and the
context length. The expert cache and the used and free memory are read from the PC, and other is what is left. On the
main PC, other also holds saved conversations kept in RAM and the drafter's own cache. A draft shows no memory, since
the figures are for the layout that serves.

**+ Add PCs** has an **Other address** field for an invite through a tunnel or a VPN address. When a worker stops, the
Map says the pool does not serve and offers **Start it again**; when a PC does not answer, it asks you to switch it on
first. Requests get a refusal with the same words meanwhile.

**Changing the layout by hand.** Pick a PC to get its controls: one layer fewer or more, earlier or later in the
chain, take it out. Drag a card, or drag a border on the strip (or move it with the arrow keys). **Use this PC**
puts a PC on standby into the chain with half the layers of the PC before it, and shows what that costs. Every change
is a draft with its estimate beside the speed now, **Undo** and **Discard**. **Apply** saves it as the serving pool
and loads it, after a confirm step; clients get "try again" for a minute or two. Apply stays off while a PC holds
more than its room, layers are left to place, or a PC is out of use. The main PC alone can be applied too: when the
model does not fit its memory, it reads the rest from its drive, which is slower. With "Read from the drive when
memory is short" off in its panel, Apply stays off for such a layout. Only the main PC reads from its drive. A pool
holds 8 PCs at most.

**Layers are copied by themselves.** When a layout gives a PC layers it does not hold, the apply copies them there
first, with nothing to press: Apply, Undo, **Back to the fastest setup**, the first layout and every layout **Test and
find the fastest setup** loads. A PC with no model gets everything its layers need, so "No model here" is only a fact.
The layers come from the main PC, the only PC that can send today, over the pool's own link: nothing is downloaded,
and downloads being off does not stop it. The old layout serves while they are copied; the pool stops only for the load.
The confirm step says what is copied and about how long ("First copies layers 40 to 47 to PC 3, about 5 min."), and
the PC's card and chip show "Copying layers 40 to 47 from Main PC" with a thin bar. Cancel on the chip stops it, and
what arrived is kept for the next copy. The apply stops before copying when the PC's drive is too full or the layers
need more RAM than its limit. The PC's agent also refuses a file that would leave its drive with less than 10 GiB
free. A failed copy shows "Copy failed" on the card and its line under the chip.

**Test and find the fastest setup.** One button that runs six fixed steps, the same in the same order every time,
shown as a stepper with the step it is on and Cancel:

1. **Check:** looks at every PC afresh, tests each link that needs it, and measures the layout that serves now.
2. **PCs:** measures each PC that has no figure yet, with a short run of the main PC and that PC. From the main PC
   alone it first gives the pool its first layout, which reads the model's facts.
3. **Plan:** the planner works out the fastest setup from those figures.
4. **Load:** applies it.
5. **Measure:** benchmarks it.
6. **Compare:** tries the two setups nearest to it and keeps the fastest.

"Fastest" means measured prose tok/s. What served at step 1 stays unless a setup tried is more than 2% faster, so the
button never leaves the pool slower than it found it, as far as the benchmark tells. The same PCs, the same test
results and the same starting point give the same setup. Count on about 6 minutes for each PC step 2 measures and a
few minutes for each benchmark; clients get "try again" until it ends. Afterwards "Why this setup?" says in a few
words why each PC is where it is, or left out. For a PC with two graphics cards it also gives both card setups'
prose figure and 4K prompt time and the cards it kept, or why it did not try the other: the test scores prose alone,
so this shows when a faster answer costs a slower prompt. The line under the strip offers **Back to the fastest setup**
whenever the Map shows something else. When PCs were
added or removed since, it says once that the fastest setup may differ.

What it cannot reach: the planner learns speeds only from chains of two PCs, so a chain of three or more is planned
from those figures; and it never gives the main PC more than 3 layers fewer than it was measured with, so a split
that moves much of the model off the main PC is never tried. With four or more PCs it does not try every order.

**Cancel** stops a benchmark at once and waits for an apply or a link test to end, then puts the layout from before
back. If the server stops in the middle, the next start says so on the Map and names the layout from before; for one
of two PCs or more, **Put it back** makes it a draft to apply. A run that could not put the layout from before back
says so in red.

### Free memory

A member's agent reads its free VRAM and RAM while none of its workers runs, and the PC's panel shows it as **Free
now** ("4.8 of 16 GB VRAM, 19 of 62 GB RAM", with the time it was read while a worker runs there). A PC lends no
more than is free: its room is at most that free RAM less 4.5 GiB for the worker itself, and the Room row then says
"set by its free RAM". An idle PC keeps the room its total RAM gives. The apply's fit check uses the newest reading,
and the PC's agent refuses a worker whose layers need more than its free RAM less those 4.5 GiB when it starts. The
main PC's own free memory is not counted.

### Limits

A PC's panel has **Use at most** VRAM and RAM in GB (empty for all of it), **In use** and **Save**. The PC's lender
can set the same on their side with the join tool, and the lower of the two counts. A limited PC shows it where its
memory shows ("8 of 12 GB").

- **Cards**: in a pool, every usable graphics card of a PC is on unless you switch it off on the Map, two per PC at
  most. Usable means an NVIDIA card of 3.5 GB or more that its lender lends. In a pool the Map's switches decide each
  PC's cards, the main PC's too; the card choice in Settings applies when the PC serves outside a pool. A PC with one
  usable card uses it as before (the main PC its run config's `"gpu"`, a member CUDA's device 0). Untick a card to
  leave it out (`"cards"` in `POST /pool/members`, also for the main PC; an empty list is no card on a member), then
  apply the pool again. Nothing moves before an apply or a test: a PC that would run on other cards shows the change
  as pending. In a pool with a member two cards share the PC's layers by SMs and top clock, each within its share of
  the VRAM, the larger card last (on the main PC it holds the head), and no cut comes before layer 2. With a NemoChonk model one of the main
  PC's two cards can hold only experts instead (see **Expert card** below). Where a second card cannot run, the PC
  stays on one and its panel says why: a member that passes layers on to another PC, a member whose agent is older, a
  member while the main PC keeps conversation checkpoints (`--prompt-cache N`), a main PC that parks conversations,
  keeps session files (`slot_save_path`), or uses `--pipeline-windows`, `--loop-adapter`, `STRATA_SPLIT_OVERLAP`,
  `STRATA_ADAPT_OVERLAP`, `STRATA_PCIE_BALANCE` or `STRATA_HC_REQ8`, and a PC that holds too few layers to cut. A main PC
  with a NemoChonk model still uses both: its engine has none of those features. Two cards you picked are refused at
  Apply on a member in one of those cases, on any PC that holds too few layers to cut (a NemoChonk main PC only with
  **No expert card**), and when they are not NVIDIA cards. Two cards you picked on a main PC that uses one of those
  features are applied, those features are off there, and its panel says so. When a start fails with a card that was on
  by default, the line names that card. The main PC serving alone also uses both cards, switched on by default or by
  you, and shows a pending change while it runs on others. The engine then picks the cut itself, as at any server start
  on two cards, and the Map shows the one it runs. There only session files, `STRATA_ADAPT_OVERLAP`,
  `STRATA_PCIE_BALANCE` and `STRATA_HC_REQ8` keep it on the larger card, until you pick both: parking,
  `--pipeline-windows`, `--loop-adapter` and `STRATA_SPLIT_OVERLAP` work on two cards without a member, and with a
  Qwen4 model session files do too. Two cards you picked that cannot share the layers are not refused there: the larger
  one runs alone. With a NemoChonk model one of the two cards holds experts, and with nothing picked it stays on the
  cards its run config names (a pending change shows when that leaves one of them idle). On an AMD or Intel engine the
  main PC alone runs on the largest card you picked, or stays on those its run config names. **Test and find
  the fastest setup** also tries each PC that may use two cards on its other card set, and a PC whose two cards are
  still pending on both. A setup is kept only when it wins by the test's 2% bar, and a winner's cards are stored as the
  test's choice; otherwise a pending default stays pending. The test never changes cards you picked, does not try a
  main PC on two cards while it uses one of those features, and ends each PC on cards it measured in that test or on
  what it ran before; a comparison also loads a PC with pending cards on what it ran. If the server stops in the middle
  of a card trial, the card the main PC ran before is stored as the test's choice, so its second card stays off until
  you switch it on or a later test keeps both. **Leave to the fastest test** beside your pick (`"cards": null` in `POST
  /pool/members`) keeps the cards as they are, and the test may then change them; it also clears your choice of expert
  card. A lender can keep cards out with `"cards"` in its node.json; a card kept out is never used, even when you
  picked it, and a PC with no card left takes no layers.
- **Expert card**: only for a NemoChonk model, and only on a main PC with two cards. One card runs all of the main PC's
  layers and the head, and the other only holds experts for it. Each card's line in the main PC's panel and its box on
  the Map say what the card does now. **Experts go on** picks the card (`"expert_card"` beside `"cards"` in `POST
  /pool/members`):
  - **Let the pool pick** (`null`): the experts go on the smaller card, the one with less VRAM. That wrote faster than
    shared layers in the one test so far, with two unequal cards. When the larger card cannot hold the layers, as can
    happen with a long context, both cards share them, so with a second PC in the pool Apply never refuses this choice
    over a card's size. The main PC serving alone cannot share them: there Apply refuses layers that do not fit the
    larger card, or the only card in use.
  - **One of the two cards** (its number): the experts go there, and the other card runs the layers. Apply refuses it
    when the layers do not fit.
  - **No expert card, both share the layers** (`"none"`): the layers are cut between the cards as with any other model.
    Apply refuses it when a card cannot hold its part, or when there are too few layers to cut. With the main PC serving
    alone the choice reads **No expert card, the larger card runs every layer**, and the other card does nothing.

  The sizes are those `stage_tune.py start` last read, so run it again after you change the context.

  Save stores the choice and makes the cards your pick. It counts from the next load, which **Load again** starts. A
  benchmark, a comparison or the fastest test also loads the saved choice. The estimate of the serving layout does not
  check a choice you just saved, only Apply does. A member with two cards always shares its layers between them and has
  no such choice.
- **VRAM**: its workers start with `--vram-reserve-mib`, so the engine's automatic expert cache stops at the limit.
  Under the lender's limit that is the card's free VRAM at the worker's start less the limit, so the worker takes at
  most the limit even while other programs hold part of the card; under yours alone it is the card's size less it.
  On Windows the engine does not see most of what other programs hold, so there the reserve is the card's size less
  the lower of the limit and the free VRAM, with or without a limit: a worker can get less than the limit while a
  game holds the card, never more. Under a lender's limit the agent refuses a start with any other cache size
  (cluster.json `"cache"`), and a limit larger than the card adds no reserve. Nothing else the engine puts on the card is capped.
- **RAM**: the room per PC, the planner, the drafts and the apply's fit check use it, so a layout over it stops with
  one line. The lender's agent also refuses a worker whose layers' experts need more RAM than its own limit. The
  memory a running worker takes beyond that is not capped.
- **In use** off: the PC stays on the shelf as "Out of use", with no layers, no link test, no copy and no place in
  the fastest setup. A lender who wants out runs `stratanet pause`, and the PC reads "Not answering".

The main PC has no limits on the Map.

## Over the internet

The steps are the same. What changes:

- **The path.** Strata opens no port on a home router and does not get through NAT. Each PC needs an address the
  others reach on the ports above: from a VPN such as Tailscale, or ports you forward on your router yourself.
- **The invite** is made for the address the other PC reaches: `--address TAILNET-ADDRESS`, the main PC's tailnet
  address (the same goes in **Other address** on the Map). The join then goes out over the tailnet, so the other
  PC is reached at its tailnet address too. The join writes that address as `bind` in its `node.json`, or moves a
  `bind` that names another address there, so its agent and worker listen on the tailnet with nothing set by hand. A
  `bind` of `0.0.0.0` is kept as it is: use that when the PC must also stay reachable on its LAN address.
- **The rows.** What goes between the PCs is the model's hidden state, one row of numbers per token, handed from the
  last layer on one PC to the first layer on the next. Off the LAN `stage_tune.py start` says `a member is off the
  LAN: the rows cross as bf16 (half the bytes)`: they are sent at half precision, and answers differ only in rounding.
- **The link kind** in a link's tooltip on the Map reads "Direct, internet" when Tailscale links the PCs directly, and "Relayed"
  when it passes the traffic through its relay servers. A relayed link works, but it is slow.
- **The benchmark** sends the 30K prompt only when every link between neighbouring PCs is a LAN. Otherwise that
  figure reads "Left out".
- **The estimate's band** is the slowest link kind in the layout: LAN, direct or relayed. On LAN and direct links
  each figure is one number. On a relayed link it is a range, since measured relayed runs decoded up to 1.5 times
  faster than the planner's figure and read prompts in 0.95 to 1.35 times its time.

## Three or more PCs

Add each PC as in "To add a PC later", then put them in a layout on the Map, or let **Test and find the fastest setup**
do it. A worker hands its rows straight to the next one, so neighbours must trust each other, and the join only made
each PC trust the main PC. So apply or compare a layout of three or more PCs from the Pools page **on the main PC or its
LAN** ([Who manages the pool](#who-manages-the-pool)): the main PC then hands each PC its neighbours' certificates. The
Map's Apply says what that allows: "When this is started on the main PC or from its LAN, the main PC gives each worker
in the chain its chain neighbours' certificates. From then on those neighbours can drive that worker's engine, until
they are removed from the pool." The Security page then drops "members take orders only from this PC and themselves".
Started from anywhere else, Apply is refused with a line that says to start it from there once.

A first `stage_tune.py start` of three or more PCs hands out nothing: copy the certificates by hand first, as in
[Two neighbours cannot link](#two-neighbours-cannot-link), or start with two PCs and apply the bigger layout from the
page.

## Who manages the pool

Starting a pool, inviting, approving, refusing, renaming and removing PCs, and setting a PC's limits and "In use" work
on the main PC and from any PC on its LAN: a private address (`10.x`, `172.16-31.x`, `192.168.x`, link-local, IPv6
`fc00::/7` and `fe80::/10`). A tailnet address (`100.64.0.0/10`), a public address and a request through a reverse
proxy are refused. On a server with an API key, the page needs the key too. Without one, anyone on the LAN
who can open the page can do all of this, so set a key on a network you share.

By default the server listens on 127.0.0.1, so only the main PC itself reaches the page. For the LAN, add
`"host": "0.0.0.0"` to its run config ([Network access](DETAILS.md#network-access)). Open the page by the main PC's IP
address, such as `http://10.0.0.10:8095/`, not by a name. A web page under another name can point that name at the main
PC's address, and the browser then lets it send requests as if it were the page; an address cannot be borrowed that way.
Opened by a name, the page says "Open this page by the main PC's IP address (numbers such as 10.0.0.10), not by a name,
to manage members."

To go back to the main PC only, set `"pool_lan": false` in the server's run config and restart the server.

## Known limits

- A pool serves one model. The model of a pool that exists cannot be changed from the page.
- A member's limits cap the expert cache and its layers' experts in RAM, not the rest a worker takes
  ([Limits](#limits)).

## When something does not work

**`stage_join: cannot reach 192.0.2.10:7839 (...). Either no invite waits there now ...`** when joining: the line
names both causes, since they look the same from the joining PC. If the invite was used, ran out or was closed, ask
for a new one. Otherwise the main PC's firewall blocks the invite port: open TCP 7839 on the main
PC for the join, or tunnel it with ssh. With a tunnel, make the invite for the tunnel's end and give the join the
joining PC's own address:

```
ssh -N -L 7839:127.0.0.1:7839 USER@192.0.2.10                                       # joining PC, keep it open
python tools/stage_join.py invite --address 127.0.0.1 --cluster pool/cluster.json     # main PC
python tools/stage_join.py join strata-net:... --address 192.0.2.11                   # joining PC
```

**"No answer from PC 2: the pool may not be serving. Check that the PC is on and someone is logged in there, or run
stratanet resume on it."**, "PC 2 does not answer: start its agent, then try again." or
"Test failed: timed out": PC 2's agent is not running, or its port 7840 cannot be reached. Start the agent
([By hand](#by-hand), step 3) and check that PC's firewall. If the join changed its `node.json`, restart the agent.

**`stage_join: the invite was refused (used, expired or cancelled): ask for a new one`**: the main PC is waiting on
a different invite, or this PC already joined or was removed. Ask for a new invite. A removed PC cannot
join again with the same certificate: delete the key folder the message names, and the join makes a new key.

**`stage_join: the pool has too many PCs waiting for approval`**: 32 PCs already wait on the main PC. Its owner
approves or refuses some, then this PC joins again with the same line while the invite is open.

**"Members are managed on the main PC or from its LAN: open this page on the main PC, from its LAN by its IP address,
or through an ssh tunnel."**: open `http://localhost:8095/` on the main PC, `http://10.0.0.10:8095/` from a PC on its
LAN, or tunnel it from anywhere else with `ssh -N -L 8095:127.0.0.1:8095 USER@192.0.2.10`. With `"pool_lan": false`
the line is "Members are managed on the main PC itself: ...", and only the main PC or a tunnel works.

### Two neighbours cannot link

When the main PC does not hold a neighbour's certificate, Apply says "PC 2 and PC 3 are neighbours in this layout,
but their workers cannot link without each other's cert.pem: copy PC 2's from its key folder into PC 3's peers/ folder
and PC 3's into PC 2's, where it is missing, then try again. Nothing was changed." Copy them by hand, any way you like
(they are not secret):

- PC 2's `~/strata-node/stage-tls/cert.pem` into PC 3's `~/strata-node/stage-tls/peers/`, as `pc-2.pem`.
- PC 3's `~/strata-node/stage-tls/cert.pem` into PC 2's `~/strata-node/stage-tls/peers/`, as `pc-3.pem`.

The key folder is `node.json`'s `tls_dir` when it names one. Then press **Apply** again. The agents read `peers/` on
their next request.
