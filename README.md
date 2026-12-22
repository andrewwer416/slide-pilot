# Slide Pilot Match 0.2.0rc8

**[Upgrade guide](UPGRADE.md)** · [Download this build](https://github.com/andrewwer416/slide-pilot/archive/refs/heads/match-v0.2.0rc8.zip)

This release adds a diagram reader to a working Slide Pilot installation. The model can investigate a particular line or caption, and the automatic reader can check disputed routes against a second measurement of the page. The package also runs independently through a command line or MCP client. It leaves your existing image, library and chat Pipe in place.

## See how it reads a slide

Download and extract the ZIP. Open **Start here.html** locally. No server, inference hardware or account is needed to use the viewer.

| Open | Try this |
|---|---|
| **Inkling.html** | On slide 2, choose Pine. The first reading swapped the two lists. Follow its path to Nevada. |
| **Glimmer.html** | Start without a page hint. Inspect the contact sheets, then trace Pine to Mesa on page 5. Look at the gap beside Larch. |
| **Ask about Pine.html** | Ask the same question on three images. The correct result changes from a loose end to Nevada to Texas. |

Each example uses recorded visual observations from generated presentations. The reader rechecks the original image when you replay it. Glimmer’s page search and detailed reading were captured separately. The sample answers are illustrations. They do not establish reliability on new presentations or with a particular model quantization.

## Install

On Linux or WSL with Python 3.10 and venv available, run this from the extracted directory.

```sh
sh upgrade.sh
```

This checks the release files, creates a fresh environment, installs the reader and tests both profiles with saved responses. The first installation needs access to a package index or a local wheel mirror. No large model is installed or started.

Use [the upgrade guide](UPGRADE.md) to connect to an approved vision server, use the tools from OpenCode or generate a companion for a 4.3 or 4.4 chat export. The shipped WebUI examples are disabled and restricted by default. Review the Function code before importing it.

## Scope

This is a release candidate for evaluation. Thin strokes, shared branches, ambiguous pictured subjects and detached captions can still cause wrong answers. Inspect the highlighted route in the original image before relying on it. The reader does not provide a customer accuracy guarantee.

The package includes the Python source under `source/`, a ready-to-install wheel, CPU weights, the corresponding third-party notices, two sample presentations, example chat Functions and MCP configurations. Keep the actual model server and its access credentials under your control.
