#!/usr/bin/env bash
# Start PinchPaint from WSL: attach the webcam, run the app, then return the webcam
# to Windows. Arguments are forwarded, for example ./run.sh --resume
# If the wrong camera is chosen, set its BUSID: PINCHPAINT_BUSID=2-6 ./run.sh
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

DEVICE=/dev/video0
CAMERA=${PINCHPAINT_CAMERA:-0}
attached_busid=""

fail() { echo "$*" >&2; exit 1; }

find_usbipd() {
    command -v usbipd.exe && return
    local default="/mnt/c/Program Files/usbipd-win/usbipd.exe"
    [[ -x $default ]] && echo "$default"
}

return_camera() {
    if [[ -n $attached_busid ]]; then
        "$usbipd" detach --busid "$attached_busid" || true
    fi
}

attach_camera() {
    usbipd=$(find_usbipd) || fail "No camera at $DEVICE, and usbipd was not found in Windows."

    local devices line busid
    devices=$("$usbipd" list | tr -d '\r' | grep -E '^[0-9]+-[0-9]+' || true)
    if [[ -n ${PINCHPAINT_BUSID:-} ]]; then
        line=$(awk -v id="$PINCHPAINT_BUSID" '$1 == id' <<< "$devices")
    else
        line=$(grep -iE 'camera|webcam|usb video' <<< "$devices" | head -n 1 || true)
    fi
    if [[ -z $line ]]; then
        fail "Could not find the camera. Windows lists these devices:"$'\n'"$devices"$'\n'"Choose one with: PINCHPAINT_BUSID=<BUSID> ./run.sh"
    fi
    busid=${line%% *}

    if [[ $line == *"Not shared"* ]]; then
        fail "The camera must be shared once. In PowerShell as administrator, run:"$'\n'"  usbipd bind --busid $busid"
    fi

    if [[ $line != *Attached* ]]; then
        echo "Attaching camera $busid..."
        "$usbipd" attach --wsl --busid "$busid" || fail "Could not attach the camera. Close Windows apps that use it and try again."
        attached_busid=$busid
    fi

    for _ in {1..50}; do
        # Give Ubuntu a moment to set the camera's permissions.
        [[ -e $DEVICE ]] && sleep 1 && return
        sleep 0.2
    done
    fail "The camera was attached, but $DEVICE did not appear."
}

[[ -x .venv/bin/python ]] || fail "No .venv found. Create it and install requirements.txt first."

trap return_camera EXIT
[[ -e $DEVICE ]] || attach_camera

if [[ ! -r $DEVICE || ! -w $DEVICE ]]; then
    echo "Ubuntu needs your password to allow access to the camera."
    sudo chmod a+rw "$DEVICE"
fi

# Many webcams halve their frame rate in dim light. Ask for a steady rate instead.
# The setting has two names, and some cameras do not have it at all.
if command -v v4l2-ctl > /dev/null; then
    v4l2-ctl -d "$DEVICE" --set-ctrl=exposure_dynamic_framerate=0 > /dev/null 2>&1 ||
        v4l2-ctl -d "$DEVICE" --set-ctrl=exposure_auto_priority=0 > /dev/null 2>&1 ||
        echo "Note: this camera has no steady frame rate setting; use good lighting."
fi

.venv/bin/python main.py --camera "$CAMERA" "$@"
