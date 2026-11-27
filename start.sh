#!/usr/bin/env bash
# Opens Motion Studio (starts its server on :5180 if needed) in its own app window.
export DISPLAY="${DISPLAY:-:0}"
DIR="$(cd "$(dirname "$0")" && pwd)"
LOGS="$HOME/.local/share/ai-staff/logs"; mkdir -p "$LOGS"
if ! ss -ltn 2>/dev/null | grep -q ':5180 '; then
  (cd "$DIR" && setsid npm run dev >> "$LOGS/motion-studio.log" 2>&1 < /dev/null &)
  for i in $(seq 1 40); do ss -ltn 2>/dev/null | grep -q ':5180 ' && break; sleep 0.25; done
fi
# Voice for the chat windows: Qwen TTS (:8085, GPU) + the wav/caption proxy (:8087). Skipped if already up.
if ! ss -ltn 2>/dev/null | grep -q ':8085 ' && [ -x "$HOME/start-pinkie-voice.sh" -o -f "$HOME/start-pinkie-voice.sh" ]; then
  setsid bash "$HOME/start-pinkie-voice.sh" >> "$LOGS/tts-base.log" 2>&1 < /dev/null &
fi
if ! ss -ltn 2>/dev/null | grep -q ':8087 ' && [ -f "$HOME/.local/share/ai-staff/echo/tts-proxy.mjs" ]; then
  setsid node "$HOME/.local/share/ai-staff/echo/tts-proxy.mjs" >> "$LOGS/tts-proxy.log" 2>&1 < /dev/null &
fi
# Chatterbox Turbo voice (:8089) — real laughs/sighs in the cloned voice. Loads the model on first use only.
CB="$HOME/.local/share/ai-staff/chatterbox"
if ! ss -ltn 2>/dev/null | grep -q ':8089 ' && [ -x "$CB/venv/bin/python" ]; then
  (cd "$CB" && setsid ./venv/bin/python server.py >> "$LOGS/chatterbox.log" 2>&1 < /dev/null &)
fi

[ -n "$MOTION_STUDIO_NO_WINDOW" ] && exit 0

if xdotool search --name "^Motion Studio$" >/dev/null 2>&1; then
  xdotool search --name "^Motion Studio$" | head -1 | xargs -r xdotool windowactivate
else
  # Own Chrome profile = separate browser process; never touches AIRI or your main Chrome.
  setsid google-chrome --user-data-dir="$HOME/.local/share/ai-staff/studio/chrome-profile" --no-first-run \
    --no-default-browser-check --app="http://127.0.0.1:5180/" --window-size=1500,920 \
    >> "$LOGS/motion-studio-window.log" 2>&1 < /dev/null &
fi
