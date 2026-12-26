# BETTA SOLVER

A monochrome, hand-tracking air-mouse interface for macOS, Windows, and Linux.

Move your hand in front of your webcam. The tips of your **thumb, index finger, and middle finger** form a triangle; the centre of that triangle controls the cursor. Extend your **pinky finger** to perform a left click.

## Features

- Real-time hand tracking with MediaPipe
- Adaptive One Euro filtering for smoother cursor movement
- Background camera thread to keep the PySide6 interface responsive
- Three-finger triangle cursor target
- Pinky-extension click gesture with edge detection and cooldown
- Live camera preview, FPS, tracking state, and click counter
- Mouse control starts disabled for safety

## Requirements

- Python 3.10 or 3.11 recommended
- A webcam
- macOS, Windows, or Linux

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/ianisking808-blip/abosoluteslovermouse.git
cd abosoluteslovermouse
```

### 2. Create a virtual environment

macOS / Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run

```bash
python absolute_solver.py
```

## macOS permissions

If the camera preview is blank, allow your terminal or Python app to use the camera:

**System Settings → Privacy & Security → Camera**

For cursor movement and clicking, allow the terminal or Python app under:

**System Settings → Privacy & Security → Accessibility**

Restart the app after changing permissions.

## Controls

| Control | Action |
|---|---|
| Thumb + index + middle fingertips | Cursor target |
| Extend pinky | Left click |
| Pause tracking | Stops hand tracking and disables mouse control |
| Enable mouse | Enables actual cursor movement and clicking |
| Sensitivity slider | Adjusts cursor travel |

Mouse control is off when the app starts. Enable it only when you are ready to use the air mouse.

## Smoothing

BETTA SOLVER uses an adaptive **One Euro filter**. It reduces small hand tremors when your hand is still while increasing responsiveness during faster movement. The filter settings are in `OneEuroFilter` near the top of `absolute_solver.py`.

## Safety

- Move the cursor to the top-left corner to trigger PyAutoGUI's fail-safe.
- Keep mouse control disabled while positioning your hand.
- This project controls your local computer's mouse. Review the source before running it.

## Troubleshooting

**ModuleNotFoundError**

Activate your virtual environment and run:

```bash
python -m pip install -r requirements.txt
```

**Camera not found**

Close other apps using the webcam and check camera permissions.

**Mouse does not move on macOS**

Grant Accessibility permission to the terminal/Python app, then restart the app.

**MediaPipe installation issues**

Use Python 3.10 or 3.11 and install from the provided requirements file.

## License

This repository currently has no open-source license. Please ask the repository owner for permission before copying, modifying, or redistributing the code.
