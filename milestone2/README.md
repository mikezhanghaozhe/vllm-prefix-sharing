# Milestone 2

## 1. Prepare the trace (`prepare.py`)

Turns ShareGPT conversations into a trace of token-ID requests that `run.py`
replays. It cleans each conversation (slide 6), builds one request per
assistant reply with the full chat history as the prompt, and gives every turn
a Poisson sending time.

We use `ShareGPT_V3_unfiltered_cleaned_split.json` from
[ShareGPT_Vicuna_unfiltered](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered).

```bash
curl -fL -o ShareGPT_V3_unfiltered_cleaned_split.json \
  https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json

python milestone2/prepare.py ShareGPT_V3_unfiltered_cleaned_split.json sharegpt-trace.json \
  --count 100 --seed 42 --rate 2.0 --context 8192
```

| Option | Meaning |
| --- | --- |
| `--model` | Tokenizer and chat template (default `Qwen/Qwen2.5-0.5B-Instruct`) |
| `--count` | Number of conversations to select |
| `--seed` | Seed for choosing conversations and sending times |
| `--rate` | Poisson rate λ, in requests per second |
| `--context` | Longest prompt + response allowed, in tokens |

Expected output for the command above:
`Selected 100 conversations, 66 with follow-ups. Skipped 0 conversations over the 8192-token limit.`
