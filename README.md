# A3 Stitcher

Join two overlapping A4 scans into one true-size A3 page, for when the document
is A3 and the scanner is not.

**Prefer not to install anything?** Use the
[web version](https://kockot.github.io/a3-stitcher-web/)
([its project](https://github.com/kockot/a3-stitcher-web)): the same tool as a
single page in your browser.

![Two scans with their matching areas](docs/scans.png)
![The stitched A3 page](docs/result.png)

## Features

- **Matching areas**: drag a box around content that appears on both scans. One
  box is enough, and with none the whole pages are searched.
- **Works on difficult scans**: narrow, blurred or shadowed overlaps, slight
  tilts, a second page scanned upside down.
- **Stretching**: lines that miss each other because the paper was not flat on
  the glass are brought together along the join.
- **Manual control**: shift, turn and stretch the second scan by hand.
- **Clean-up**: even out brightness, remove shadows.
- **Input**: JPEG, PNG, TIFF, BMP and PDF, including two-page files.
- **Output**: PDF, PNG, TIFF or JPEG at 200 to 600 dpi.

Everything runs on your computer; no scan is sent anywhere.

## Download for Windows

Get `A3Stitcher.exe` from the
[latest release](https://github.com/kockot/a3-stitcher/releases/latest). It
needs no installation. It is not signed, so Windows may ask for confirmation
the first time; start-up takes a few seconds.

## Run from source

Python 3.11 or later; 3.14 is recommended. A virtual environment avoids version
conflicts with other projects.

Windows:

```
py -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python a3_stitcher.py
```

Linux and macOS:

```
python3 -m venv venv
venv/bin/python -m pip install -r requirements.txt
venv/bin/python a3_stitcher.py
```

On Debian or Ubuntu, Tk is a separate package: `sudo apt install python3-tk`.

Scans can also be given on the command line:
`python a3_stitcher.py left.jpg right.jpg`

## Use

1. **Open scans…** and choose two files, or one file with two pages. To try it,
   use the two images in [`examples/`](examples).
2. Drag a box around the same content on each scan. The boxes are optional.
3. Click **Stitch**, then check the join in the result tab.
4. Save the A3 page.

Wheel: zoom. Right-drag: move. Double-click: fit.

### Result options

| Option | Effect |
| --- | --- |
| right, down, turn | Move the second scan by hand |
| stretch | Lengthen (or shorten) the second scan at the join, in mm |
| Stretch to join lines | Automatic stretch measured along the join (on by default) |
| Fill A3 | Enlarge the result to fill the page |
| Even brightness | Match the paper tone of the two scans |
| Remove shadows | Whiten the paper; avoid it on photos and large solid colours |

### Good to know

- Two A4 pages side by side are exactly as wide as an A3 page, so the overlap
  is missing from the outer edges and shows as a white margin, unless the scans
  cover more than the sheet.
- The page keeps its true size. An overhang of a few millimetres is trimmed; a
  larger one shrinks the page, and the status bar says so.
- When printing, choose "Actual size" to keep the scale of a plan. Do not
  measure near the join: stretching corrects the look, not the survey.

### If the join is wrong

- Draw the boxes on text or drawing, not on blank paper or a single long line.
- Leave a wider overlap when scanning, 15 mm or more, and press the sheet flat.
- If nothing matches, accept the offer to position the second scan by hand, then
  use **right**, **down** and **turn**.

## How it works

1. SIFT feature points give a first alignment, checked by comparing the ink of
   both scans over their whole overlap.
2. If that fails, the ink maps (paper shade removed) are correlated at every
   offset, for several tilts, and the best candidates are refined with ECC.
   Positions held only by a single line are ranked down, since the pages could
   slide along it.
3. The offset that remains along the join is measured and spread over the page
   that shrank, fading to zero at its far edge.
4. The scans meet at a straight seam in the middle of the overlap, blended over
   2 mm.

## Development

```
python -m pip install -e ".[test]"
python -m pytest
```

To publish a new version, change `__version__` in `a3_stitcher.py`, commit, then
push a matching tag. GitHub builds `A3Stitcher.exe`, tests it and attaches it to
a new release:

```
git tag v1.0.1
git push origin v1.0.1
```

The example scans are an invented drawing made by `examples/make_example.py`.

## License

[MIT](LICENSE)
