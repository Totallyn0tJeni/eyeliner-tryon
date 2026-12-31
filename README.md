# Burgundy Liner Try-On

See a makeup look on your own face, live, before you commit to it. This webcam app finds your eyes and lips in real time and draws eyeliner, a wing, a lash tint and lipstick in the shade you pick.

![The try-on adding liner, a wing, lash tint and lipstick, cycling through the five shades, then a before and after split](demo.gif)

*The face in this demo was made with artificial intelligence in Canva and is not a real person. The makeup was drawn on it by this app's photo mode.*

Built from the "Burgundy Liner Try-On" beginner computer vision build guide by Hinna, with bug fixes and a lipstick mode added.

## What it uses

- **MediaPipe Face Landmarker:** a pretrained model from Google that finds 478 points on a face in every frame.
- **OpenCV:** draws the makeup shapes and blends them into the video.
- **NumPy:** does the point math (curves, directions, averaging).

## Set it up on Windows

You need Python 3.10, 3.11 or 3.12, a webcam, and about 10 minutes. Check your version first:

```
python --version
```

If it says 3.13 or newer, install Python 3.12 from python.org and tick "Add python.exe to PATH" in the installer.

Then open Command Prompt in the folder that holds this project and run these one at a time:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

You'll know the virtual environment is on when you see `(venv)` at the start of the line. The next time you open Command Prompt, only `venv\Scripts\activate` is needed.

On a Mac, use `python3 -m venv venv` and `source venv/bin/activate` instead.

## Run it

```
python burgundy_tryon.py
```

The first run downloads the face model (about 3.7 megabytes) once. When Windows asks for camera access, allow it. A window opens with your webcam and the liner follows your eyes.

Try it on a photo instead:

```
python burgundy_tryon.py --image yourphoto.jpg
```

Save the result of a photo straight to a file, with no window:

```
python burgundy_tryon.py --image yourphoto.jpg --out result.png
```

Add `--lips` to either command to start with lipstick on.

## Controls

Click the video window first, then use these keys.

| Key | What it does |
| --- | --- |
| `l` | Liner on or off |
| `m` | Lash tint on or off |
| `w` | Wing on or off |
| `p` | Lipstick on or off |
| `c` | Cycle shades: plum burgundy, blackberry, mulberry, wine red, classic black |
| `d` | Show the face mesh dots |
| `b` | Before and after split screen |
| `[` and `]` | Softer or bolder makeup |
| `h` | Hide the on-screen text (good for filming) |
| `s` | Save a snapshot, without the on-screen text |
| `q` | Quit (closing the window also quits) |

## How it works

1. **Find the face.** MediaPipe returns 478 numbered points on the face for every frame, and each number always lands on the same spot. The `EYES` list stores the points along each upper and lower eyelid, from the inner corner to the outer corner. `LIPS_OUTER` and `LIPS_INNER` trace the lips.
2. **Draw the liner.** Nine points per lid would look jagged, so `densify()` spreads 40 evenly spaced points along the curve. Each point is nudged slightly away from the center of the eye so the line sits on the lash line. The line gets thicker toward the outer corner, and the wing is a triangle pointing outward and up.
3. **Add the lash tint.** Short strokes fan out from the upper lid and get longer toward the outer corner, the way real lashes do, with a soft line along the lash roots and a few faint strokes on the lower lid.
4. **Add the lipstick.** The outer lip outline is filled, then the inside of the mouth is cut back out so teeth stay their own color.
5. **Blend it so it looks real.** Nothing is drawn straight onto the face. Shapes go onto a black and white mask, the mask is blurred for soft edges, and then it mixes the shade into the video at partial opacity. That's why it looks like makeup and not a sticker.
6. **Keep it steady.** Faces move a little even when you hold still. The `Smoother` class averages each frame's points with the frame before, so the makeup doesn't shake.

## Make it yours

### Add your own shade

Shades live in the `SHADES` list near the top of `burgundy_tryon.py`. OpenCV stores colors as blue, green, red, which is the reverse of the usual red, green, blue order. Split a hex code into red, green and blue, then flip the order:

| Hex | Red, green, blue | What you type in the code |
| --- | --- | --- |
| `#4A0E36` | 74, 14, 54 | `(54, 14, 74)` |
| `#800020` | 128, 0, 32 | `(32, 0, 128)` |

Then add a line to the list:

```python
("my shade", (54, 14, 74)),
```

### Change the shape

- **Thicker or thinner liner:** change `0.025 + 0.05 * t` in `paint_eye`.
- **Longer or shorter wing:** change `width * 0.30`.
- **A more lifted wing:** raise `0.85` in `unit(out_dir + 0.85 * up)`.
- **Sheerer or richer lipstick:** change `0.45` in `apply_makeup`.

## Troubleshooting

| If you see this | Try this |
| --- | --- |
| `pip install` fails | Your Python is probably too new. Use 3.10, 3.11 or 3.12. |
| A crash that says `Check failed: service_ Service is unavailable` | Run `pip install "mediapipe==0.10.35"` and try again. |
| A certificate error while the model downloads | On a Mac, open Applications, then the Python folder, and double click `Install Certificates.command`. On Windows, try again on another network. |
| The window is black or the wrong camera opens | Change `CAMERA_INDEX = 0` to `1` at the top of the file. |
| The camera won't open at all | Windows: Settings, then Privacy and security, then Camera, and turn on camera access for desktop apps. Close any other app using the camera, like a video call. |
| You see `(base)` next to `(venv)` | Run `conda deactivate`, then `venv\Scripts\activate` again. |
| "no face found" | Face a window or lamp and move a little closer. |

## What I changed from the original guide

- **Closing the window now quits.** Before, clicking the window's close button didn't stop the program.
- **A cut-off model download no longer breaks the app.** The model downloads to a temporary file first and is only renamed once it's complete. Before, a half-downloaded file made every later run crash.
- **The model is saved next to the script.** Running it from another folder no longer downloads it again.
- **Only one copy of OpenCV is installed.** MediaPipe already brings in `opencv-contrib-python`, so installing `opencv-python` as well put two copies of the same module in the environment.
- **Very small or cut-off eyes are skipped** instead of being drawn as tiny broken shapes.
- **Added:** lipstick mode (`p` key and `--lips`), and `--out` to save a photo result without opening a window.

## Tested

- Photo mode on two sample portraits with Python 3.10, 3.11 and 3.12 and MediaPipe 0.10.35 (results were identical on all three).
- Every key's setting change, every shade, the before and after split, the face mesh dots, and a photo with no face.
- Webcam mode hasn't been tested yet, because it needs a real camera.

## What I'd improve next

<!-- Write three sentences in your own words here once you've used it. Some starting ideas: -->

- Match the liner shade to eye color automatically, using MediaPipe's iris points (468 to 477).
- Put it on a web page with Streamlit or Flask so friends can try it without installing anything.
- Add blush and a lower liner option for a full glam mode.

## Credit

Based on the "Burgundy Liner Try-On" build guide by Hinna (Instagram @hinnazeejah).
