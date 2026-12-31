# Changelog

Newest first. A release is a tagged commit.

## Not yet released

A second separation model, Meta's Stem Fission, can be used in place of Demucs.

### The service

- `--model stem-fission-small` separates with Stem Fission Small. Demucs stays the default.
- `scripts\install.ps1 -StemFission` installs it on Windows. The README has the steps for macOS and Linux.
- `stemd check --model` checks the model you name.

## v0.2.0

Samples can be split ahead of time, so their stems are ready when you ask for them.

### The service

- An app that supports it, such as Rephrase, can have a sample split before you ask for its stems.
- A sample you ask for goes before the ones split ahead.
- Stems nobody asks for are freed after 12 hours, or when they take more than 2 GB. Change this with `--ahead-hours`
  and `--ahead-mb`.

## v0.1.2

The service can start at login on macOS, Windows and Linux, with the token kept in a text file.

### The service

- `stemd serve --token-file token.txt` reads the token from a file, and uses `STEMD_TOKEN` when the file is empty.
- `scripts/start-stemd.command` starts it on macOS and Linux. `scripts\serve.cmd` on Windows now reads `token.txt` too,
  and keeps its window open when the service stops on an error.

## v0.1.1

A clearer way past a failed model download on macOS.

### Fixes

- When the model's download fails for lack of certificates, `stemd` says how to fix it, and the README covers it for
  Python from python.org on macOS.

## v0.1.0

The first release: a computer on the network that splits the DJS-1000's samples into stems, for the `stems` mod of
DJS-1000 mods v0.6.0.

### The service

- `stemd serve` separates each sample it is sent with Demucs, into 2 or 4 stems, on an NVIDIA GPU or the processor.
- Each stem has its sample's format and exact length.
- The unit sees how far a separation is, and samples wait their turn one at a time.
- A token keeps other computers out, and a request is checked before its sample is taken in.
- `--fake` answers with filtered copies of the sample, with no model.

### Tools

- `stemd check` says what it runs on, and `stemd separate` makes the stems of a local file.
- `stemd send` sends a sample as the unit does, to check a service from another computer.

### Windows

- `scripts\install.ps1` installs it with PyTorch for the computer's GPU, and `scripts\serve.cmd` starts it, also from
  the Startup folder.
