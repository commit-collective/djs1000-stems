# djs1000-stems

`stemd` is the companion service for the [DJS-1000 Stems mod](https://commitcollective.cc/djs1000/mods/).
Tap **STEMS → SPLIT** on a sample track to send its audio to a computer running `stemd`.
[Demucs](https://github.com/facebookresearch/demucs) separates it into vocals and instrumental,
or drums, bass, vocals and other. The stems are saved beside the original sample. They match its
format and length so the same loops and patterns still fit.

## What you need

- [DJS-1000 Mods v0.6.0 or later](https://commitcollective.cc/djs1000/mods/), with **Stems** enabled.
  The mod is in beta and off by default.
- A computer that can reach the DJS-1000 over the local network. Connect the DJS by Ethernet.
  The computer can use Ethernet or Wi-Fi on the same network.
- [Python](https://www.python.org/downloads/) 3.11 or later for the setup below. Python 3.12 is a good
  choice for a new installation. A GPU is optional. CPU separation works too and takes longer.

The service has been tested on Windows with CPU and NVIDIA CUDA, and on macOS with Apple silicon.
The setup below also covers Linux, which is not tested end to end yet.

## 1. Install and start the service

Download the Source code ZIP from the [latest release](https://github.com/commit-collective/djs1000-stems/releases/latest)
or clone the repository. Open a terminal in the extracted folder.

**Linux or macOS**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install ".[demucs]"
.venv/bin/stemd check --download
.venv/bin/stemd serve --token YOURWORD
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[demucs]"
.\.venv\Scripts\stemd.exe check --download
.\.venv\Scripts\stemd.exe serve --token YOURWORD
```

Choose your own token and use it again in the DJS settings. The check downloads the model weights
on first run. On macOS with Python from python.org, run "Install Certificates.command" once, from the
Python folder in Applications, or the download fails with `CERTIFICATE_VERIFY_FAILED`.

For a specific CPU or GPU build, use the [PyTorch install selector](https://pytorch.org/get-started/locally/)
and install its recommended `torch` and matching `torchaudio` into the same environment before
installing `.[demucs]`.

Use the computer's IPv4 address on the DJS network. The service lists local addresses at startup.
If the computer has several network connections, use `--bind ADDRESS` to listen only on the DJS
network's address. If a firewall blocks the connection, allow inbound TCP 4790 from the DJS or
its subnet. Run the service on a network you trust. Press Ctrl+C to stop it.

### Start it at login

The `scripts` folder has a starter for each system. It reads the token from `token.txt` in the
repository folder. If that file is empty, it uses the `STEMD_TOKEN` environment variable instead.
The log goes to the window and to `stemd.log`.

**macOS**

1. In Finder, open the `scripts` folder, right-click `start-stemd.command` and choose Open. The first
   time, macOS asks you to confirm. The service creates an empty `token.txt` and stops.
2. Open `token.txt` in TextEdit, write your token and save. Open `start-stemd.command` again. The
   service starts in a Terminal window. Close the window to stop it.
3. In System Settings, General, Login Items, click + under Open at Login and choose `start-stemd.command`.

**Windows**

1. Double-click `scripts\serve.cmd`. The first time, it creates an empty `token.txt` and waits for a key.
2. Open `token.txt` in Notepad, write your token and save. Double-click `serve.cmd` again to start the service.
3. Press Win+R, type `shell:startup` and press Enter. Drag `serve.cmd` into that folder with the right
   mouse button and choose Create shortcuts here.

**Linux**

Write your token in `token.txt`, then add the full path of `scripts/start-stemd.command` to your
desktop's startup applications settings.

<details>
<summary>Windows installer and firewall</summary>

The optional installer creates `.venv`, selects a CPU or NVIDIA PyTorch build and downloads the model.
Run it from the repository folder. Add `-Torch cpu` to force the CPU build.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
```

If Windows Firewall blocks the DJS, run this once in an administrator PowerShell. The Public
profile covers direct Ethernet connections that Windows classifies as unidentified.

```powershell
New-NetFirewallRule -DisplayName stemd -Direction Inbound -Protocol TCP -LocalPort 4790 -Action Allow -Profile Private,Public -RemoteAddress LocalSubnet
```

</details>

### Choose the model

Demucs's `htdemucs` is the default. `--model` picks another one, with `stemd serve`, `separate` and `check`.

| `--model` | What it is |
| --- | --- |
| `htdemucs` | The default. |
| `htdemucs_ft` | Demucs, a little better and four times slower. |
| `stem-fission-small` | Meta's [Stem Fission](https://github.com/facebookresearch/stem-fission) v1-Small, a newer model. Installed apart. |

Stem Fission Small needs Python 3.11, PyTorch 2.11 and 1.8 GB for its weights. Meta gives 4 GB as the
GPU memory it uses. On Windows, the installer adds it.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -StemFission
```

On Linux or macOS, install it in the same environment.

```sh
.venv/bin/python -m pip install ".[demucs,stem-fission]"
.venv/bin/stemd check --download --model stem-fission-small
```

Then start the service with it.

```sh
stemd serve --model stem-fission-small --token YOURWORD
```

The starters in `scripts` take the option too, as in `scripts\serve.cmd --model stem-fission-small`. For a
Windows shortcut, open its Properties and add ` --model stem-fission-small` at the end of Target, after any
closing quote.

## 2. Connect the DJS-1000

On the USB stick, edit `djs1000-mods/djs1000-mods.txt` and add or update these lines.

```ini
stems = on
stems-host = 192.168.1.20
stems-token = YOURWORD
stems-count = 4
```

Replace the example address and token. Use `stems-count = 2` for vocals and instrumental.
If you started the service with a custom `--port`, append it to the address in `stems-host`.
Restart the DJS if you just enabled the mod. Open a sample track's menu, then select **STEMS → SPLIT**.
The page shows progress and displays the stems when they arrive.

### With the emulator

Use `127.0.0.1` for `stems-host` when the service and emulator backend run in the same Linux
environment. If the backend runs in WSL or a Linux VM and the service runs on the host, use a
host address reachable from the guest. See the [DJS-1000 emulator setup guide](https://github.com/commit-collective/djs1000-emulator/blob/main/docs/running.md)
for platform and network details.

### With Rephrase

[Rephrase](https://github.com/commit-collective/rephrase) can send each take as soon as it is recorded, so its stems are
ready when you ask for them. They wait in the computer's temporary folder until then. Stems nobody asks for are freed
after 12 hours, or when all of them take more than 2 GB. Change this with `--ahead-hours` and `--ahead-mb`, or use
`--ahead-mb 0` to turn it off.

## Check the connection

From the same computer, send a WAV to the running service. In the examples below, use the same `stemd` executable as in the install step.

```sh
stemd send 127.0.0.1 "Loop.wav" --token YOURWORD --count 4
```

Use the service computer's address if testing from another machine or if the service is bound to
a specific address. The results go into `Loop (stems)` beside the file.
`stemd separate "Loop.wav" --count 4` splits the file locally without a server.

| On the DJS | What to check |
| --- | --- |
| NO COMPUTER ANSWERS | Check the service is running, the address is reachable and the firewall allows the connection. |
| REFUSED BY COMPUTER | Check the service log for the reason. A wrong token means the two settings differ. |
| CONNECTION LOST | Check the network connection and the service log for an interrupted split. |

Run `stemd check` to see which device is selected. If the GPU setup fails, try `stemd serve --device cpu --token YOURWORD`.
See `stemd serve --help` for model, network and sample-length options.

## Developing

Install with `python -m pip install .` to run the tests or use `stemd serve --fake --token YOURWORD` without PyTorch.
The fake separator supplies filtered copies for testing the connection. The [protocol](stemd/protocol.py)
describes the exchange with the mod.

```sh
python -m unittest discover -s tests -v
```

Set `STEMD_TEST_DEMUCS=1` to also run the separation tests when Demucs is installed.

## Licences

Choose the [MIT licence](LICENSE-MIT) or the [Apache 2.0 licence](LICENSE-APACHE).
Demucs is an MIT-licensed dependency pinned to 4.0.1. Its model weights are downloaded separately.
Stem Fission is an optional MIT-licensed dependency, code and weights, pinned to a commit.
