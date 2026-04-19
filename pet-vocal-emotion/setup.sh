#!/usr/bin/env bash
# One-shot setup. Run once on the laptop before the first demo.
# Idempotent — safe to re-run.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"

# ---- find python 3.11 --------------------------------------------------------
PY=""
for cand in python3.11 /opt/homebrew/opt/python@3.11/bin/python3.11 /usr/local/opt/python@3.11/bin/python3.11; do
  if command -v "$cand" >/dev/null 2>&1; then
    PY="$cand"
    break
  fi
done

if [[ -z "$PY" ]]; then
  cat <<EOF
error: python 3.11 not found.

Install it with Homebrew (recommended on macOS):
  brew install python@3.11

Then re-run this script.
EOF
  exit 1
fi

echo "==> python: $($PY --version) at $PY"

# ---- venv --------------------------------------------------------------------
if [[ ! -d venv ]]; then
  echo "==> creating venv"
  "$PY" -m venv venv
fi
source venv/bin/activate

echo "==> upgrading pip"
pip install --quiet --upgrade pip

echo "==> installing requirements (this may take a minute)"
pip install --quiet -r requirements.txt

# ---- prewarm emotion2vec + Silero VAD so first real run is fast --------------
echo "==> prewarming models (~300MB emotion2vec + ~1MB Silero VAD, cached after)"
HF_HUB_DISABLE_XET=1 python -c "
from pet_emotion import PetAnalyzer, HumanSpeechFilter
print('   loading analyzer (downloads + loads weights)...')
analyzer = PetAnalyzer(weights_dir='weights')
print('   running inference on a sample to warm JIT / caches...')
r = analyzer.analyze_file('samples/dog_growl.wav', species='dog')
print(f\"   analyzer ok. verdict={r['verdict']} detail={r.get('verdict_detail')}\")
print('   loading Silero VAD...')
hf = HumanSpeechFilter()
hf._ensure_loaded()
print('   VAD ok.')
"

# ---- env file probe ----------------------------------------------------------
echo "==> checking for telegram credentials"
if [[ -f .env ]] || [[ -f ../telegram.env ]] || [[ -f ../.env ]]; then
  echo "   found env file — telegram should work."
else
  cat <<EOF

   no telegram env found. For alerts + /status, create one:

     cp .env.example .env
     # edit .env with your TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID

   Or put a telegram.env in the workspace root (one level up).
   Without it, the server still runs — just without phone alerts.
EOF
fi

cat <<EOF

==> setup complete.

Next:
  ./run_server.sh              # start analyzer + telegram bot
  # or manually:
  source venv/bin/activate && python scripts/server.py --species dog
EOF
