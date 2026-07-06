# Session Reuse Chat

The engine now has a reusable conversation state for multi-turn chat. The
design follows the same idea as a KV-cache chat loop: keep the already evaluated
prefix in memory, append only the new user-turn tokens, and generate from the
resulting state instead of replaying the whole conversation.

## DCA State

`Qwen3_5::Session` owns finite state only:

- token history as integer ids,
- current hidden vector in Q8.8,
- per-linear-layer convolution history and Gated DeltaNet recurrent Q16 state,
- per-full-attention-layer K/V history in Q16,
- explicit position and token counters.

There is no hidden floating-point cache. New tokens are evaluated through the
same integer/fixed-point path used by normal generation.

## API

```cpp
model::Qwen3_5 model(cfg);
model.Load();

auto session = model.CreateSession();

model::Qwen3_5::GenerationConfig gen;
gen.max_tokens = 128;
gen.stream_callback = [](const std::string& piece) {
    std::cout << piece << std::flush;
};

auto result = model.GenerateWithSession(
    session,
    "<|im_start|>user\nhello\n<|im_end|>\n<|im_start|>assistant\n",
    gen);

auto stats = model.GetSessionStats(session);
```

`GenerateWithSession` appends `prompt_delta` to the existing finite state,
generates tokens, and leaves the state ready for the next turn. The generated
token is also evaluated into the state before stopping, including an EOS token,
so the next user turn sees the complete prior sequence.

## CLI

Interactive chat:

```powershell
.\build_codex\dca_transformer.exe `
  --model '<model.gguf>' `
  --chat `
  --max-tokens 128 `
  --system 'You are a concise assistant.'
```

Scripted chat with comparison against cold replay:

```powershell
.\build_codex\dca_transformer.exe `
  --model '<model.gguf>' `
  --chat-script .\chat_turns.txt `
  --max-tokens 16 `
  --compare-session
```

`--chat-script` reads one user turn per UTF-8 line. `--compare-session` runs
the same turn twice: once with the reusable session and once by replaying the
full text prefix through `Generate`. It reports reused prefix tokens, newly
evaluated prompt tokens, timings, and whether the outputs match.

## Current Comparison

Synthetic fixture, deterministic smoke path:

```text
turn 1: reused prefix tokens 0, output match yes
turn 2: reused prefix tokens 29, new prompt tokens evaluated 21, output match yes
```

Local target model, layered DCA path, two scripted Chinese turns, one generated
token per turn:

```text
turn 1: reused prefix tokens 0,  new prompt tokens evaluated 12,
        reuse time 25.0864s, cold replay time 23.7718s, output match yes
turn 2: reused prefix tokens 16, new prompt tokens evaluated 10,
        reuse time 20.2476s, cold replay time 48.9397s, output match yes
```

The first turn has no reusable prefix, so reuse is not faster. From the second
turn onward, the engine evaluates only the new chat delta while keeping prior
K/V and recurrent states. That is the path needed for practical continuous
dialogue.

## References

- Hugging Face cache strategies:
  https://huggingface.co/docs/transformers/main/en/kv_cache
- Hugging Face chat templates:
  https://huggingface.co/docs/transformers/main/en/chat_templating
- llama.cpp chat formatting source:
  https://github.com/ggml-org/llama.cpp/blob/master/common/chat.cpp
