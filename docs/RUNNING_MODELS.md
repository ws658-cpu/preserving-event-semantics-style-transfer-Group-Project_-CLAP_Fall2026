# Running a model

Every model goes through the same three phases with the same command. Only
the model connection differs.

| Phase | Rewrites | Prompts (without retries) | Purpose |
|---|---|---|---|
| pilot | 6 | 10 | Check that everything works on one passage (C38) |
| dev | 120 | 200 | The development set |
| test | 360 | 600 | The results; requires the frozen prompts (v2) |

A run can be stopped at any time (Ctrl+C, a closed laptop, a lost
connection). Running the same command again continues where it stopped and
never repeats a finished request. Check progress with:

```bash
style-transfer status --model-key <model key> --phase <phase>
```

## Getting the collected runs instead of re-running

The Gemini runs (and every run registered later) can be downloaded:

```bash
style-transfer download-runs
style-transfer status --model-key gemini_api --phase test
```

## Gemini (Gemini API)

**One-time key setup.** Create a key at https://aistudio.google.com/apikey.
Save it outside the project folder, typed hidden:

```bash
mkdir -p ~/.config/style_transfer
read -s "k?Paste your Gemini API key, then press Enter: "
printf %s "$k" > ~/.config/style_transfer/gemini_api_key; chmod 600 ~/.config/style_transfer/gemini_api_key; unset k
```

(In bash, use `read -s -p "Paste your Gemini API key: " k`.) Alternatively,
set the `GEMINI_API_KEY` environment variable. Never commit the key.

**Run:**

```bash
style-transfer run --backend gemini --phase pilot
style-transfer run --backend gemini --phase dev
style-transfer run --backend gemini --phase test
```

**Settings sent with every request:**

| Setting | Value |
|---|---|
| Model | `gemini-4-hydrogen` (the model that answered is recorded from each response) |
| Thinking level | `low`, the lowest level Gemini 4 supports |
| Output limit | 2048 tokens for every stage (thinking tokens count toward it), so B and C plans have matched limits |
| Seed | 5400 |
| Tools | none |
| Storage | `store=False`: the provider does not keep the interaction for later retrieval |

**Recorded for every response:** the interaction ID, the model that
answered, the API status, the token counts, and any HTTP errors waited out.

**How API outcomes are recorded:**

| API outcome | Recorded as | Retried? |
|---|---|---|
| `incomplete` (stopped at the output limit) | truncated | yes (retry rule) |
| `failed` or `cancelled` | interface_error | yes (retry rule) |
| Empty text / refusal wording | empty / refusal | yes (retry rule) |
| HTTP 429 or 5xx (rate limit, server busy) | not recorded | waited out inside the connection, up to 6 times with growing pauses |
| Quota still exhausted after that | nothing recorded | the run pauses; run the command again later |
| Any other API error | interface_error | yes (retry rule) |

**Limitations to report:** Gemini 4 models ignore temperature and similar
sampling settings; thinking cannot be switched off; the seed does not
guarantee identical outputs; and the provider can update the model behind the
model code, so collection times are recorded.

## Qwen or Llama (Hugging Face)

The model runs on your own GPU or on Google Colab. Decoding is greedy (the
model always picks its most likely next word), and every stage has the same
limit of 1024 new tokens. An answer that reaches the limit without finishing
is recorded as truncated and retried.

**Model and version.** Use the instruction-tuned model agreed by the group,
for example `Qwen/Qwen2.5-7B-Instruct`. Pin the exact version with
`--revision <commit hash>` (shown under "Files and versions" on the model's
Hugging Face page); the loaded version is recorded either way. Choose a short
`--model-key` for the run folder, for example `qwen2.5-7b-instruct`, and use
the same one for all three phases.

**Llama models are gated.** Accept the license on the model's Hugging Face
page, create an access token (Settings, Access Tokens), and log in once with
`huggingface-cli login` (or `from huggingface_hub import login; login()` in
Colab).

**Memory.** A 7-8 billion parameter model in 16-bit precision needs about
16 GB of GPU memory. A 24 GB GPU (for example an L4 or A100 runtime on Colab)
is the safe choice; a 16 GB T4 may run out of memory.

### On Google Colab

Choose a GPU runtime (Runtime, Change runtime type), then run these cells:

```python
from google.colab import drive

drive.mount("/content/drive")  # runs are saved on your Drive, so they survive a disconnect
```

```bash
!git clone https://github.com/ws658-cpu/preserving-event-semantics-style-transfer-Group-Project_-CLAP_Fall2026.git
%cd preserving-event-semantics-style-transfer-Group-Project_-CLAP_Fall2026
!pip install -q -e ".[hf]"
!style-transfer download-data
```

```bash
!style-transfer run --backend hf --phase pilot \
    --hf-model-id Qwen/Qwen2.5-7B-Instruct --model-key qwen2.5-7b-instruct \
    --runs-dir /content/drive/MyDrive/style_transfer_runs
```

Check `outputs.csv` of the pilot, then run `--phase dev` and `--phase test`
with the same options. If Colab disconnects, run the setup cells and the same
command again; it continues where it stopped.

### On your own computer

```bash
conda env create -f environment.yml
conda activate style-transfer
pip install -e ".[hf]"
style-transfer download-data
style-transfer run --backend hf --phase pilot --hf-model-id Qwen/Qwen2.5-7B-Instruct --model-key qwen2.5-7b-instruct
```

## Sharing a finished model's runs

Run folders are not committed; they are shared through the Google Drive
folder and registered in the repository:

1. Upload the model's run folders to the shared Drive folder as
   `runs/<model key>/pilot__v2/`, `runs/<model key>/dev__v2/`, and
   `runs/<model key>/test__v2/`, each with its five files (`attempts.jsonl`,
   `sessions.jsonl`, `run_manifest.json`, `outputs.csv`, `attempts.csv`).
2. Register them (this looks up each file on Drive and fingerprints the local
   copy):

   ```bash
   style-transfer register-runs --model-key qwen2.5-7b-instruct --runs-dir <your runs folder>
   ```

3. Commit the updated `src/style_transfer/config/runs_registry.json` on a
   branch and open a pull request. After it is merged, `download-runs` fetches
   the new runs for everyone.
