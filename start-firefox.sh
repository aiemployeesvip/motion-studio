#!/usr/bin/env bash
# Motion Studio in Firefox — Firefox receives touchpad pinch gestures on X11 (Chrome doesn't),
# so pinch-to-zoom works on Linux laptops. Same server as start.sh; its own Firefox profile.
export DISPLAY="${DISPLAY:-:0}"
export MOZ_USE_XINPUT2=1
DIR="$(cd "$(dirname "$0")" && pwd)"
LOGS="$HOME/.local/share/ai-staff/logs"; mkdir -p "$LOGS"
# start the server + voices exactly like the normal launcher, but don't open Chrome
MOTION_STUDIO_NO_WINDOW=1 "$DIR/start.sh"
PROFILE="$HOME/snap/firefox/common/motion-studio-profile"   # snap Firefox can only use profiles in its own folder
mkdir -p "$PROFILE"
[ -f "$PROFILE/user.js" ] || cat > "$PROFILE/user.js" <<'JS'
user_pref("browser.shell.checkDefaultBrowser", false);
user_pref("browser.aboutwelcome.enabled", false);
user_pref("datareporting.policy.dataSubmissionEnabled", false);
user_pref("browser.startup.homepage_override.mstone", "ignore");
user_pref("apz.gtk.touchpad_pinch.enabled", true);
user_pref("media.autoplay.default", 0);
JS
if xdotool search --name "Motion Studio — Mozilla Firefox" >/dev/null 2>&1; then
  xdotool search --name "Motion Studio — Mozilla Firefox" | head -1 | xargs -r xdotool windowactivate
  exit 0
fi
setsid firefox --no-remote --profile "$PROFILE" --new-window "http://127.0.0.1:5180/" >> "$LOGS/motion-studio-firefox.log" 2>&1 < /dev/null &
# open it big, like the app window it replaces
W=$(xdotool search --sync --name "Motion Studio" 2>/dev/null | head -1)
[ -n "$W" ] && { wmctrl -i -r "$W" -b add,maximized_vert,maximized_horz 2>/dev/null || xdotool windowsize "$W" 100% 100%; }
