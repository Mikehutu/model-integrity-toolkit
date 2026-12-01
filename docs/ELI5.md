# ELI5 — what this tool does, in plain words

No jargon. If you can copy-paste two commands, you can use this.

## The problem

A big AI model is not one file. It is a folder of files — often 40 or 50 of them,
called shards. There is also a small index file that lists how many shards there
should be. Think of it as the packing list inside the box.

When you download a model, three things can go wrong:

1. **The download stopped early.** You have 2 shards out of 48, but nothing
   complains. The folder looks like a model.
2. **The weights are in subfolders.** Some models keep their files in
   `transformer/` and `vae/`. A tool that only looks at the top level sees
   nothing — and reports "fine".
3. **A file changed after you downloaded it.** One byte different. Nobody notices.

All three are the same failure: something says "looks good" without checking.

## The analogy

Imagine a delivery company that confirms your parcel by weighing the **labels**
on the boxes, not the boxes.

- Two of forty-eight crates delivered? Still gets a tracking number.
- All crates in the basement instead of the hallway? Still gets a tracking number.
- Someone swapped the contents of one crate? Same tracking number.

That tracking number is `weightprobe hash`. It is a real, useful fingerprint —
but it fingerprints the **layout** (file names, headers, offsets), not the
**contents**. It is not lying. It is answering a different question than the one
you are asking.

## What `mit` does

Three steps, in order, every time:

1. **Read the packing list.** Open `model.safetensors.index.json` and count how
   many shards it declares. Then count how many actually exist.
   If they don't match — stop. Exit code 2. No "looks fine".
2. **Hash every file's contents.** SHA-256, the same hash your bank uses. Store
   one hash per file next to the model's name.
3. **Check later.** Re-hash the files and compare. One byte changed, one file
   added, one file missing — exit code 1.

So `mit` answers the question you actually care about: *are these the same bytes
I approved, and are they all here?*

## The commands, in plain words

| Command | What it means |
|---|---|
| `mit scan <folder>` | "Look at this folder and tell me what it is." Read-only, changes nothing. |
| `mit baseline <folder>` | "Remember exactly what this is." Refuses if the folder is incomplete. |
| `mit verify <folder>` | "Is it still exactly that?" Exit 0 = yes, 1 = changed, 2 = can't prove it. |
| `mit audit --roots <dir>` | "Do this for every model folder under here, and write me a report." |
| `mit report` | "Print the table of everything I've remembered." |

Exit codes are the whole interface:

- **0** — checked, complete, unchanged.
- **1** — checked, and something changed.
- **2** — could not check. Incomplete, empty, nested-only, or no baseline yet.

`2` is the important one. It is what stops a half-downloaded model from
"verifying" against another half-downloaded model.

## What it cannot do

**It cannot tell you whether a model is safe.** It can tell you the bytes are
unchanged since you recorded the baseline. If the model was already poisoned
before you recorded it, every hash will match and the tool will say "fine" —
because the bytes genuinely are the ones you approved.

That is not a bug, it is the boundary. Catching a backdoor needs a trusted
original to compare against, which is a different problem.

So: record the baseline **right after downloading**, on the machine that
downloaded it. A baseline recorded after tampering certifies the tampering.

## Try it in 60 seconds

```bash
git clone https://github.com/Mikehutu/model-integrity-toolkit
cd model-integrity-toolkit
bash repro/run_repro.sh
```

It builds four tiny fake models (about 1 KB each — no 50 GB download), runs both
tools, and prints PASS or FAIL. You will see:

- a folder with 2 of 48 shards get a fingerprint anyway
- an empty folder and a folder with real weights get the **same** fingerprint
- one flipped byte change nothing in the fingerprint — and make `mit` fail
