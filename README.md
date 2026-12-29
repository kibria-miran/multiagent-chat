# multiagent-chat

Two NIM models having a live debate via the AutoGen multi-agent framework.

## Models
- `nvidia/nemotron-3.5-bolt-e4b` — Scientist
- `nvidia/nemotron-3.5-lightning-30b-a3b` — Philosopher

## Setup

```bash
git clone git@github.com:kibria-miran/multiagent-chat.git
cd multiagent-chat
uv venv .venv --python 3.12
source .venv/bin/activate
pip install autogen-agentchat 'autogen-ext[openai]'
```

## Run

```bash
export NIM_API_KEY="nvapi-..."
python nim_chat.py
```

Set your `NIM_API_KEY` environment variable and change the `task=` string in `nim_chat.py` to any debate topic you like.
