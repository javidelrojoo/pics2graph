# pics2graph

Converts photomicrographs of self-assemblies (nanowire networks) into **connection graphs** (`.graphml`).

Extracted from the thesis repository *"Obtaining connection graphs of neuromorphic self-assemblies from their photomicrographs"* (Javier Tau Anzoátegui, LINE, ECyT-UNSAM). It contains only what is needed to go from **image → graph**; network metrics, robustness experiments and the memristor simulation remain in the thesis repository.

## Pipeline

Two methods turn the image into a graph:

```
                                     ┌──(WireTracing, default)──────────────────────────────────────► wires ──► L: node = whole wire ──► .graphml
tiles ──(stitching, Fiji)──► raw image
                                     └──(preprocessing)──► binary image ──(SkeletonAnalysis)──► skeleton ──► G ──► L: node = wire segment ──► .graphml
                                                                    ▲
                                                electrode masks (optional, Vin / Vout), for both methods
```

* **Wire tracing** (`WireTracing.py`, default) works directly on the grayscale micrograph: no binarization and no skeleton. It follows each wire through the crossings, so **each node of the graph is a whole wire** and each edge is a contact between two wires. See *Wire tracing* below.
* **Skeleton** (`SkeletonAnalysis.py`, `--method skeleton`) is the method of the thesis: binarize, skeletonize, and take the line graph of the skeleton. A node is a **segment** of wire between two junctions, so a wire crossed by others is split into several nodes, and the junction where several segments meet becomes a clique.

| File | Role |
| --- | --- |
| `electrode_registration.py` | Finds the electrodes of a later photo (other magnification/rotation) on the existing image and turns them into electrode masks. |
| `stitching.py` | Stitches overlapping tiles into one mosaic by running Fiji's *Grid/Collection stitching* plugin headless. |
| `preprocessing.py` | Adaptive binarization of the photomicrograph. |
| `WireTracing.py` | Graph of whole wires traced on the grayscale micrograph (default method). |
| `_trace_numba.py` | Numba-compiled step loop of the wire tracer: same traces as the Python loop, ~10x faster. Used automatically when numba is installed. |
| `_wire_workers.py` | Work done wire by wire (gap cutting, end trimming, visible lengths, graph segments), in a light module so the worker processes start quickly. |
| `SkeletonAnalysis.py` | Morphological cleaning, skeletonization, graph extraction and pruning, line graph and export (skeleton method). |
| `scalebar.py` | Image scale (µm/px): from a picture with the microscope's scale bar or from a calibrated TIFF. |
| `visualization.py` | Plots the graph (or the line graph) overlaid on the image. |
| `main.py` | Command-line entry point. |
| `gui.py` | Graphical interface (napari) covering the whole pipeline. |
| `benchmarks/` | Synthetic micrographs with known wires, to measure how faithful each method is. |
| `example/M4/` | Example sample: binary image and the masks of the two electrodes. |

## Installation

```bash
pip install -r requirements.txt
```

`numba` makes wire tracing about 10 times faster (the first run takes a few extra seconds to compile it; the result is cached). Without it the tracer runs in plain Python and gives exactly the same wires. Set `WireAnalysis.use_numba = False` to force the Python loop.

On large images (at least `WireAnalysis.parallel_min_wires` wires, 10000 by default) the work done wire by wire after tracing runs in parallel worker processes, up to 8 (`WireAnalysis.n_jobs`; `n_jobs = 1` keeps everything in one process). The result is the same either way. Tracing itself stays in one process, as each traced wire blocks the starting points of the next ones.

Stitching additionally needs a local [Fiji](https://fiji.sc) installation (the Stitching plugin is included by default). It is found automatically in common locations (e.g. `C:/fiji-*/Fiji.app`, `~/Fiji.app`, `/Applications/Fiji.app`); otherwise pass `--fiji path/to/Fiji.app` or set the `FIJI_PATH` environment variable once:

```bash
setx FIJI_PATH "C:\fiji-stable-win64-jdk\Fiji.app"     # Windows (open a new terminal afterwards)
export FIJI_PATH=/path/to/Fiji.app                     # Linux / macOS
```

## Graphical interface

```bash
python gui.py                     # empty viewer
python gui.py path/to/M5.tif      # open a micrograph directly
```

On Windows you can also **double-click `pics2graph.bat`** (no need to open a terminal first), or drag an image onto it to open that image. It opens a terminal window that shows the loading progress and any error messages; if the program ends with an error, that window stays open until you press a key. To launch it from the Desktop, right-click `pics2graph.bat` › *Send to* › *Desktop (create shortcut)*.

It opens a [napari](https://napari.org) viewer with a *pics2graph* panel on the right, with one tab per step. The method is chosen first, at the top of the *Image* tab, and only the steps of that method are shown, numbered in the order to follow; a *Next* button at the bottom of each tab moves on to the following one.

| Wire tracing (default) | Skeleton |
|---|---|
| 1. Image | 1. Image |
| 2. Electrodes (optional) | 2. Binarize |
| 3. Trace wires | 3. Electrodes (optional) |
| 4. Results | 4. Skeleton |
| | 5. Results |

* **Image**: choose the method (*Trace wires on the micrograph*, the default, or *Skeleton of the binary image*); open a micrograph (or, with the skeleton method, an already binarized image), or stitch a folder of tiles with Fiji (all the plugin parameters of `stitching.py` are available; Fiji's progress is printed in the terminal). *Scale*: the pixel size in µm/px, read from the TIFF when it has a calibration, typed, or taken from a picture with the microscope's scale bar (see *Scale* below).
* **Binarize** (skeleton method only): adaptive binarization with live preview while you move *block size*, *C* and the intensity threshold. The result is an editable `binary` layer: select it and use napari's brush (label 1) to add wire pixels or the eraser to remove them. *Save binary image...* exports it.
* **Electrodes** (optional): paint the input electrode (Vin, red) and the output electrode (Vout, blue) with the brush, polygon or fill tools, load existing masks, or get them **from a later photo** (see *Electrodes from a later photo*). *Save masks...* writes `<name>_electrode_mask1.tif` / `_electrode_mask2.tif`, compatible with the command line.
* **Trace wires** (wire-tracing method): the tracing parameters (wire width, start/end contrast, gap, join and contact distances; all default to *auto*), the areas to ignore (*Paint areas to ignore*, *Draw rectangles to ignore*), cleaning and electrodes, and the *Trace wires* button. When it finishes, the panel moves to *Results*.
* **Skeleton** (skeleton method): the cleaning before skeletonizing (closing, opening, specks), cleaning and electrodes, and *Extract graph*.
* **Results**: a summary of the graph and, with wire tracing, the median length and width of the wires (in µm too when the scale is set) and a **histogram of the wire lengths** of the final graph (complete wires; *Include truncated wires* stacks the truncated ones, whose length is only a lower bound, in gray; *Save histogram...* exports it as PNG, PDF or SVG). View the graph over the image with zoom: with wire tracing the *Wires* view draws each wire in its own color (hover over one to see its node id + 1), which is the quickest way to check that every node is one whole wire. False detections can be removed by hand: press *Delete wires by clicking* and click on them; each one leaves the graph with its contacts, the graph is rebuilt at once (wires left with fewer than two contacts turn gray) and *Undo* / *Restore all* bring them back; the summary and the histogram follow. Export the `.graphml`, the wire measurements (*Save wire measurements (.csv)*, one row per wire), a figure or a screenshot; all of them reflect the deletions. To change the parameters, go back to the previous tab and extract the graph again. *Electrodes (without tracing again)* and *Save traced wires (.npz)* are described in *Adding the electrodes after tracing*.

### Adding the electrodes after tracing

Tracing is the slow step (minutes on a large mosaic); the electrodes only matter afterwards. So the image can be traced once without electrodes and the electrodes added later, **without tracing again**: the traced wires are cut where they enter an electrode mask (the parts inside are dropped and a wire that crosses an electrode becomes two), and only the contacts, the measurements and the graph are rebuilt, which takes seconds. On a 700 × 1400 px crop of M4 this took 4 s instead of 40 s, and gave the same graph as tracing with the electrodes from the start up to the edge of the electrodes (1192 vs 1194 wires, 3096 vs 3097 edges, 99 % of the traced points within 2 px). Wires deleted by hand stay deleted.

* **Same session**: trace without electrodes, paint or load them in the *Electrodes* tab and press *Apply electrodes to the traced graph* there, or *Apply electrodes of the Electrodes tab* in *Results*. Press it again after changing the masks; *Remove electrodes* goes back to the graph as traced.
* **Later**: *Save traced wires (.npz)...* in *Results* keeps the wires; another day, open the same micrograph, set the electrodes and press *Load traced wires (.npz)...* in the *Trace wires* tab (with *Use electrodes* checked).
* **Command line**: `--save-wires` and `--load-wires` (see below).

If the wires were traced *with* electrodes, what lay under them was never traced: other masks can only take wires away. This is for wire tracing only; the skeleton method is fast enough to run again.

Startup can take a while, especially the first time after installing or rebooting (Python compiles and caches napari and Qt, and on Windows the antivirus scans those files); later starts take a few seconds. A small loading window and messages in the terminal show each step meanwhile.

Every layer can be hidden, made more transparent or edited with napari's own tools (left panel). Long tasks (stitching, graph extraction) run in the background, so the window stays responsive. Wire tracing shows a progress bar with the current stage (filtering, tracing, joining, contacts, measurements), how many wires it has found so far and an estimate of the time left; the command line prints the same every 5 %.

## Quick start (command line)

```bash
# Raw micrograph -> graph of whole wires (saves path/M5_wires.graphml)
python main.py --image path/M5.tif

# With electrodes, also saving the figure of the wires over the image
python main.py --image path/M5.tif \
    --electrodes path/M5_electrode_mask1.tif path/M5_electrode_mask2.tif \
    --save-plot M5_wires.png

# Folder of tiles: stitch with Fiji -> graph of wires
# (saves path/M5_tiles/Fused.tif and Fused_wires.graphml)
python main.py --stitch path/M5_tiles

# Skeleton method on the example sample (M4 with electrodes);
# reproduces the thesis' example/M4/M4_effective.graphml
python main.py --method skeleton

# Trace once without electrodes and keep the wires...
python main.py --image path/M5.tif --save-wires path/M5_traced.npz
# ...and add the electrodes later without tracing again (seconds)
python main.py --image path/M5.tif --load-wires path/M5_traced.npz \
    --electrodes path/M5_electrode_mask1.tif path/M5_electrode_mask2.tif

# Skeleton method on a raw image: binarized first (saved as path/M5_binary.tif)
python main.py --method skeleton --image path/M5.tif --binarize \
    --block-size 151 --C 15 --threshold 55
```

Main options (`python main.py -h` lists them all):

| Option | Description |
| --- | --- |
| `--method {wires,skeleton}` | Wire tracing on the micrograph (default; nodes = whole wires) or the skeleton pipeline (nodes = wire segments). |
| `--image` | Input image: the micrograph for `wires`; binary, or raw with `--binarize`, for `skeleton`. |
| `--electrodes VIN VOUT` | Masks of the input and output electrodes. |
| `--no-electrodes` | Ignore electrodes. |
| `--output` | Path of the `.graphml` (defaults to next to the image). |
| `--graph {line,spatial}` | Graph to save: line graph (nodes = wires, default) or spatial graph (nodes = junctions / contacts). |
| `--save-wires NPZ`, `--load-wires NPZ` | Save the traced wires / rebuild the graph from them on the same `--image` without tracing again, applying `--electrodes` (see *Adding the electrodes after tracing*). |
| `--clean` | With electrodes, keep only the paths that connect Vin with Vout: wires (`wires`) or segments (`skeleton`) not on any Vin–Vout path are removed, including dead ends that start at an electrode. Off by default; does nothing without electrodes. |
| `--wire-width`, `--seed-contrast`, `--min-contrast`, `--max-gap`, `--join-distance`, `--contact-distance`, `--orientations`, `--invert`, `--exclude`, `--pixel-size`, `--scale-bar`, `--scale-bar-um`, `--measurements` | Wire tracing parameters (see *Wire tracing*); all have automatic defaults. |
| `--opening-radius`, `--closing-radius`, `--min-object-size` | Cleaning before skeletonizing (see *Binarization and cleaning parameters*). |
| `--stitch TILES_DIR` | Stitch the tiles in that folder with Fiji first (with `--method skeleton` it implies `--binarize`). |
| `--fiji`, `--stitch-mode {unknown,positions}`, `--fiji-memory` | Fiji location, stitching mode and Java memory. |
| `--stitch-downsample N`, `--stitch-gray` | Reduce the tiles N times / convert them to 8-bit gray before stitching (large sets). |
| `--binarize`, `--block-size`, `--C`, `--threshold` | Prior adaptive binarization and its parameters (skeleton method). |
| `--plot`, `--save-plot` | Show / save the graph over the image. |

## Wire tracing (graph of whole wires)

`WireTracing.WireAnalysis` builds the graph straight from the grayscale micrograph. Binarizing throws away the information that tells two crossing wires apart (after thresholding, a crossing is just a blob), and the skeleton then cuts every wire at every crossing, so the old graph has one node per *segment*. Instead:

1. **Orientation scores.** The image is filtered with a bank of elongated ridge filters (second derivative of an anisotropic Gaussian) at 16 orientations. For every pixel this gives how strongly a wire runs through it *in each direction*, in gray levels of contrast above the local background (a smooth background gives no response, so uneven illumination does not matter). Where two wires cross, each one keeps responding in its own orientation.
2. **Tracing.** Starting from the strongest ridge points, each wire is followed in both directions in steps of 1.5 px, re-centered on its ridge, looking only at orientations close to its current heading and with a limited curvature. At a crossing the other wire is in a different orientation, so the tracer goes straight through. Short dim stretches are bridged (`max_gap`), sharper bends are tried when the ridge is lost straight ahead, and a wire already traced in the same direction is not traced again.
   The ridge response alone would carry a trace too far: the elongated filters leak past a tip, across dark gaps and through tangles. So the tracer also checks the image (gray level above the dark background) as it goes, and stops — dropping the doubtful stretch — at:
   * a *dark gap* of ≥ max(1.5 px, width / 2) below 40 % of the wire's own contrast (measured every 0.5 px, so a gap narrower than a step is not skipped over);
   * a *dimmer wire*: more than 5 × width below 65 % of its contrast (the wire ended on a dimmer one that goes on in the same direction);
   * an *unresolved stretch*: more than 2 × width with no dark background on either side (within 1–3 widths), or with a response across the heading at least half of the best one;
   * a *clump*: more than 5 × width where over 60 % of the disk of radius 3 widths around the trace is covered by wires. In a tangle the image does not show which wire goes where, and a long wire through it is much less likely than several that end in it.
   Bright structure that is not a wire is ignored. Round spots (dust, particles, blurred dots) respond as much across as along any direction, so they cannot start a wire. Rows of spots can look like a line, but they are not *continuous*: a grayscale opening of the image with straight segments of 5 × width, in every orientation, keeps the contrast of wires and erases spots and rows of spots with darker gaps; seeds and traces must keep at least 60 % of their contrast after it. Last, the empty margins of a stitched mosaic (regions that are exactly 0 and touch the border), whose straight edges would otherwise be traced as wires.
3. **Joining.** Pieces of the same wire that could not be followed in one go (shallow crossings, dim spots) are joined when their ends are close (3 × width) and their directions continue smoothly (within 15°), unless the image shows a dark gap between them (same rule as the tracer) or one is much dimmer than the other (below 60 %).
4. **Gaps.** A trace is cut wherever the image shows no wire under it: a stretch of at least max(1.5 px, width / 2) whose gray level is less than 40 % of the wire's own contrast above the dark background (the darkest level within ~5 widths, which stays dark inside bundles). The elongated filters, the bridging of dim stretches and the joining of aligned pieces can otherwise carry a trace from one wire to another across a dark gap. On the synthetic images this raises contact precision to 91–98 % and recall by 1–5 points.
5. **Ends**, checked against the image itself (gray level above the dark background), not against the ridge response: the elongated filters keep responding a few px past a real tip and across short dark gaps, so the traces tend to overshoot.
   * *Trim*: near each end (up to max(6 px, 3 × width)), the wire is cut where the image goes dark — a run of ≥ 1.5 px below half of the wire's own contrast. Ends near an electrode, an excluded area or a mosaic margin are left alone.
   * *Extend*: the tracer also stops a few px short of a junction, where the other wire distorts the ridge. Each end that does not touch anything is extended straight ahead, up to 3 × width, only while the image stays at least half as bright as the wire (gaps < 1.5 px allowed); if it reaches another wire, the gap is closed.
6. **Contacts.** Two wires touch when their center lines come within `contact_distance` (crossings, side contacts) or an end of one is within `end_tolerance` of the other (a wire ending on another). Wires touching an electrode mask get `Vin_i` / `Vout_i` neighbors, named as before, so the downstream code that looks for `"Vin"` / `"Vout"` in the node names keeps working.
7. **Cleaning** (optional, off by default: `--clean` or *Clean network*). With electrodes, only the paths between Vin and Vout are kept: a wire stays only if it lies on some path from a `Vin_i` to a `Vout_i` node, so dead ends (also those starting at an electrode), loops hanging by a single contact and groups not connected to both electrodes are removed. In `G` and `S` the same is done piece by piece, so the ends of a kept wire beyond its contacts are dropped too. Without electrodes nothing is removed. The wires left out are still drawn, in gray, in the *Wires* view and in `plot_wires_on_image`, so a wire left out of the graph can be told apart from one that was not detected.

Each node of `L` stores the wire's centroid (`x`, `y`), `length` and `width` in px (and `length_um`, `width_um` when the scale is known, see *Scale* below), whether it is `truncated`, endpoints (`x0`, `y0`, `x1`, `y1`) and the whole center line as `path` (`"x,y;x,y;..."`, every 3 px); each edge stores the contact position (`x`, `y`). `G` (`--graph spatial`) has the contacts as nodes and the pieces of wire between consecutive contacts as edges.

**Parameters.** All have automatic defaults; these are the ones worth adjusting while looking at the *Wires* view:

| Parameter (Python / CLI) | Default | When to change it |
| --- | --- | --- |
| `wire_width` / `--wire-width` | measured on the image | If the estimate printed is clearly off. Too large merges close wires; too small splits wires. |
| `seed_threshold` / `--seed-contrast` | max(10, 6 × noise) | Raise it if dust or noise is traced as short wires. |
| `low_threshold` / `--min-contrast` | max(5, 3 × noise) | Lower it if dim wires are cut short; raise it if traces run off the end of wires. |
| `max_gap` / `--max-gap` | 1 step (1.5 px) | Raise it for wires with dim spots. |
| `short_wires` / `--short-wires` (GUI: *Short or beaded wires*) | off | Samples of short rods (a few widths long) or of beaded wires (rows of bright dots with dimmer gaps between them), which are otherwise not traced: with the defaults the continuity check (an opening with segments of 5 × width) erases rods shorter than that and keeps only the level of the gaps on a beaded wire, and wires shorter than 4 × width are dropped. It judges continuity over 3 × width and keeps wires from 2.5 × width (`continuity_length`, `min_length` in px override it). On the D6 sample it raises the isolated rods traced from 34 % to 89 % and recovers the long beaded wires; it also touches somewhat more dust (10 % → 15 % of the round spots), so leave it off for long continuous wires (on M4 it adds ~19 % of nodes, mostly short pieces). |
| `join_distance` / `--join-distance` | 3 × width | Raise it if wires stay split at crossings; lower it if different wires get chained. |
| `contact_distance` / `--contact-distance` | 0.8 × width | Distance between center lines counted as contact. |
| `invert` / `--invert` | off | Wires darker than the background (bright field). |
| `exclude_mask` / `--exclude` | none | Mask (white = ignore) of areas that are still traced but are not part of the network, such as dust or substrate around it. In the GUI (*Trace wires* tab): *Paint areas to ignore* with a brush, or *Draw rectangles to ignore* (the shapes layer also takes ellipses and polygons). |

Wires must be brighter than the background (optical dark field, SEM), otherwise use `invert`. It also accepts a binary image (it is blurred first), but it is more faithful on the original micrograph, where crossing wires can still be told apart. The orientation scores are computed by tiles and cached, so memory stays at a few bytes per pixel even for very large mosaics; the M4 sample (2767 × 2424 px) takes about 30 s.

**Measurements.** Each wire node of `L` also has `width` and `truncated` (and `length_um`, `width_um` when the scale is known). `--measurements wires.csv` saves one row per wire (id, degree, length, width, truncated) and the command line prints the medians.

* `length` (px) is measured along the center line, without the bridges added at the ends and cutting each tip where the brightness falls below half of the wire's contrast. On the synthetic images it is within 2–3 % of the true length (median) for wires recovered whole. A wire split in pieces by the tracer gives two shorter lengths, so in very dense areas the distribution is biased towards short wires.
* `truncated` marks wires with an end at the image border, an electrode, an excluded area or an empty mosaic margin: they may continue beyond what is seen, so their length is a lower bound. The printed length statistics leave them out.
* **Scale.** The tiles of a mosaic are saved without the microscope's overlay, so the scale comes from another picture taken with the same camera and objective that has it (e.g. a single frame with the scale bar). `scalebar.py` finds the bar by itself (the longest thin straight run of one flat saturated color, or of pure white) and gives µm/px = bar length / bar px; the length written on the bar has to be typed. In the GUI: *Image* tab, *Picture with scale bar...* (the bar found is marked with a cyan line; if it is wrong, draw a line along the bar and press *Use drawn line*). On the command line: `--scale-bar picture.jpg --scale-bar-um 100`, or `--pixel-size` directly. A TIFF calibrated in ImageJ / Fiji (*Set Scale*) is read by itself. If the tiles were reduced before stitching (*Downsample tiles*), the mosaic's pixels are that many times larger: set *Mosaic downsample* (the GUI does it after stitching). The bar is located to ±1 px, i.e. ±0.7 % for a 150 px bar.
* `width` (px) is the full width at half maximum of the intensity profile across the wire (median along it), measured only where no other wire is closer than 2 widths, so dense networks give it for a fraction of the wires. **In optical images of nanowires thinner than the resolution it is the width of the blurred image, not the diameter**: it tells the resolution and the focus, not the wire. It is meaningful as a diameter in SEM images where wires are many pixels wide.

**How faithful is it?** `benchmarks/` generates synthetic dark-field micrographs of curved wires with known positions (`synthetic.py`) and scores each method against them (`evaluate.py`). *Whole wires* is the fraction of the true wires that are recovered as a single node covering at least 80 % of their length; *nodes / wire* is the mean number of nodes on each recovered wire (1 is ideal); *spurious* are nodes that do not lie on a single wire (for wire tracing, mostly two wires chained together where one ends next to the other).

| 1024 × 1024 px, wires 3.2 px wide | Whole wires | Nodes / wire | Spurious nodes | Contacts precision / recall |
| --- | --- | --- | --- | --- |
| 150 wires, skeleton | 0–1 % | 1.8–1.9 | 9–15 % | 97–98 % / 28–49 %\* |
| 150 wires, wire tracing | 84 % | 1.05–1.08 | 3–6 % | 92–98 % / 74–82 % |
| 350 wires, skeleton | 0–1 % | 2.3–2.5 | 6–7 % | 96–97 % / 65–68 %\* |
| 350 wires, wire tracing | 70–72 % | 1.10–1.13 | 7–10 % | 92–93 % / 66–72 % |

\* For the skeleton method the contacts are counted after grouping its segments into wires *using the ground truth*, which the method itself cannot do; they are an upper bound. Its low recall in the sparse images came from the cleaning used then, which pruned wires touching a single other wire.

```bash
python benchmarks/synthetic.py --out bench_data --n-wires 150 350 --seeds 0 1
python benchmarks/evaluate.py bench_data/*.png
```

Limitations: two wires crossing at a very shallow angle, or lying side by side over a long stretch, can still be swapped or chained into one node; bright clumps of many overlapping wires cannot be resolved at any method's resolution. Check the *Wires* view (or `plot_wires_on_image`) before trusting the numbers.

### Segment graph: same wire vs. junction

Besides `L` (node = whole wire) and `G` (node = contact), wire tracing also builds `S` (`WA.S`, `--graph segments`, or *segment graph S* in *Results › Export*): **a node is a segment of wire between two consecutive contacts**, as in the skeleton's line graph, but every edge says how the two segments touch, in its `kind` attribute:

* `wire`: two consecutive segments of the **same wire** (the wire goes on through the contact).
* `junction`: segments of **two different wires** in contact.
* `electrode`: a segment touching an electrode node (`Vin_k` / `Vout_k`).

**Edges born from the same junction share its id in `contact`**; each edge also has `wires` (the two wires of that junction) and `junction_type`: `cross` (two wires crossing: 4 `junction` + 2 `wire` edges), `T` (a wire ending on another: 2 + 1) or `ends` (two wire ends touching: 1 + 0).

Each node carries `wire` (its node id in `L`), `length` (px; `length_um` with the scale), `x`/`y`, `contact0`/`contact1` and `path`; each edge also carries the position `x`/`y` of its junction. At a crossing of wires A and B the four segments form the same clique as in the skeleton's line graph, but only A1–A2 and B1–B2 are `wire` edges; the other four are `junctions`. Contracting the `wire` edges gives back `L` exactly, so a simulation can give the two kinds different conductances (wire resistance vs. memristive junction). The skeleton method cannot build `S`: it does not know which segments belong to the same wire.

By default `S` holds every wire of `L`, including the end pieces beyond its first and last contact (`contact0`/`contact1` = `"tip"`, degree-1 nodes joined to the rest of their wire by a `wire` edge) and wires with no contact at all (one isolated segment). Only tips shorter than the end tolerance (≈ 1.5 wire widths) are left out, as they are just the stub of a wire ending on another one. With `--clean` (or *Clean network*) and electrodes, only the segments on a Vin–Vout path are kept, so the tips and dead ends go.

## Binarization and cleaning parameters

The defaults (`block_size=151, C=15, intensity_thresh=55`, opening of radius 1) were made for **optical dark-field** micrographs, where the background is close to black. They do **not** work for SEM images: the background is mid-gray, so `C=15` (threshold *below* the local mean) marks most of it as wire (in tests only 24 % of the detected "wire" pixels were real).

Starting points for SEM images of AgNW networks (Zeiss, 8192 × 6144 px tiles, wires 4–6 px wide at full resolution), available as presets in the GUI (*Binarize* tab):

| Preset | block size | C | intensity threshold | closing radius | opening radius | remove specks (px) |
| --- | --- | --- | --- | --- | --- | --- |
| Optical dark-field (default) | 151 | 15 | 55 | 0 | 1 | 0 |
| Optical dark-field, dense / thin wires | 31 | −8 | 0 | 1 | 0 | 10 |
| SEM, tiles downsampled 4× | 21 | −11 | 0 | 1 | 0 | 10 |
| SEM, tiles downsampled 2× | 61 | −23 | 0 | 2 | 0 | 10 |

From the command line: `--block-size 61 --C -23 --threshold 0 --closing-radius 2 --opening-radius 0 --min-object-size 10`.

How they were chosen and what to keep in mind:

* **Dense dark-field networks** (wires 1–2 px wide, bright clumps): the default preset also marks the halo around wires and crossings, merging neighboring wires into blobs, and its opening cuts the network apart. The *dense / thin wires* preset was chosen by visually comparing the skeleton with the image and by the connectivity of the cleaned network; adjust C between −6 (more continuous, more false contacts) and −10 (better separated, more fragmented). Bright clumps of overlapping wires cannot be resolved at this resolution.
* **Negative C** keeps only pixels clearly brighter than their surroundings.
* **No opening for thin wires.** The opening (radius 1) removes structures thinner than 3 px: on SEM mosaics downsampled 4× (wires 1–2 px) it erased 85–90 % of the wires, and 25–30 % at 2×.
* **A closing is needed.** In some regions the SEM shows the wires with bright edges and a darker core; the threshold then breaks them into fragments, and the graph falls apart (a binarization with 98 % pixel agreement gave 6 nodes instead of ~4000). A closing of radius 1–2 bridges those gaps.
* The values were chosen by comparing the resulting **graph** (number of nodes after cleaning) with the graph of a reference segmentation made at full resolution and reduced to the same scale, on tiles from a dark and a bright region: 0.76–0.99 of the reference nodes at 4×, 0.98–1.03 at 2×.
* **Resolution changes the topology in dense regions.** Compared with the full-resolution reference, the graph at 4× had about the same number of nodes in a sparse region but ~3× more in a dense region with many nearly parallel wires (they touch at low resolution and create spurious junctions); at 2× it was 1.2–1.9×. For quantitative results in dense areas, analyze at the highest resolution you can, e.g. by regions.
* The graph is very sensitive to these settings: always check the binary layer and the graph visually before trusting the numbers.

## Electrodes from a later photo (`electrode_registration.py`)

Typical case: the network is mapped first (e.g. a 10× mosaic) and the electrodes are deposited afterwards; a new photo shows them, usually at another magnification (e.g. 5×), slightly rotated and shifted. This module transfers them to the mosaic:

1. **Registration**: the same features of the wire network are found in both images (SIFT) and the similarity transform (scale + rotation + translation) from the photo to the image is fitted with RANSAC. The scale can be given or searched automatically.
2. **Detection** (optional): the two electrodes are found in the photo by a smoothed feature (`warm` = red minus blue, `bright`, `dark`, or `auto`, which keeps the best-separating feature among those that give two large regions; `none` skips the detection). If it fails, the alignment is still returned and the electrodes can be painted by hand over the aligned photo.
3. **Transfer**: both masks are warped to the image coordinates and ordered left→right (or top→bottom) there, so a rotated photo does not swap them: the first is Vin, the second Vout.

```bash
# writes JTA_Ag_O3_photo_aligned.tif, _electrode_mask1.tif (Vin), _mask2.tif (Vout) and _electrode_check.jpg next to the image
python electrode_registration.py JTA_Ag_O3.tif JTA_Ag_O3_electrodes.JPG --scale 2
# only align the photo (to paint the electrodes by hand)
python electrode_registration.py JTA_Ag_I2.tif JTA_Ag_I2_electrodes.tif --scale 2 --feature none
python electrode_registration.py -h
```

In the GUI (*Electrodes* tab, *From a later photo*): choose the photo, the scale (image px per photo px, e.g. 2 for a 5× photo on a 10× mosaic, or *auto*) and how the electrodes look (*none* to only align), then *Align photo (& detect electrodes)*. The aligned photo is always added as a semi-transparent layer; if the electrodes were detected the electrodes layer is filled, otherwise paint them over the photo. Touch them up with the drawing tools and *Save masks...*.

From Python: `electrodes_from_photo(image, photo, scale=None, feature="auto", sigma=15)` returns `(mask1, mask2, info)` (both masks `None` with `feature="none"` or if the detection fails); `info` holds the transform `M`, `scale`, `rotation_deg`, the number of consistent matches, the residual and warnings. Lower-level pieces: `register`, `detect_electrodes`, `warp_mask`, `warp_photo`, `check_image`.

Notes:

* The registration needs the photo to show the same network (a few hundred consistent matches are typical; at least 25 are required). On JTA_Ag_O3 (5× photo on a 10× mosaic) it found scale 1.987 and rotation −2.37° from ~2500 matches, with a median residual of 0.56 px. On JTA_Ag_I2 (gray, upside-down photo) it found scale 1.987 and rotation 179.0° from ~2500 matches, residual 0.63 px; in synthetic tests it recovered any rotation and magnification ratios up to 5× within ~1 px.
* The detection is a starting point. If an electrode touches the border of the photo you get a warning: it may continue outside the photo, or the detection may include some bare network there. Always check the edges facing the gap, which define the contacts.
* Under dark field the same wire can look brighter or dimmer depending on its orientation and the illumination, so the photo and the mosaic do not show exactly the same wires; this does not affect the registration.

## Stitching (`stitching.py`)

The stitching is done by Fiji itself: Python writes an ImageJ macro with the chosen parameters, runs Fiji headless (no window), waits for it and collects the fused image. The result is the same as running *Plugins › Stitching › Grid/Collection stitching* by hand. The tiles are copied to a temporary folder first, so your folder is not modified (apart from the output) and non-image files are ignored. Files named `Fused*`/`stitched*` and images with a different size than the tiles (e.g. a mosaic from a previous run) are skipped automatically.

```bash
# Default: "Unknown position" (the plugin works out the arrangement by itself)
python stitching.py path/M5_tiles -o path/M5.tif

# Regular grid acquisition, e.g. snake by rows, 2 columns x 3 rows, ~30 % overlap
python stitching.py path/M5_tiles --mode grid --grid-type snake-by-rows --order right-down \
    --grid-size 2 3 --overlap 30 --file-names "Image_{iiiii}.tif" --first-index 30938

# Approximate positions from a TileConfiguration file
python stitching.py path/M5_tiles --mode positions --layout-file path/M5_tiles/TileConfiguration.txt

# Large sets (e.g. 180 SEM tiles of 8192 x 6144 px): reduce 4x and convert to 8-bit gray
python stitching.py path/SEM_tiles --downsample 4 --tiles-to-gray

python stitching.py -h      # all options
```

**Large tile sets.** ImageJ cannot hold an image larger than 2^31 − 1 pixels (~2150 Mpx), and the fusion needs the whole mosaic in memory, so very large sets fail with *Out of memory* no matter how much RAM is available. `stitch` estimates the mosaic size before running Fiji and stops with a suggested factor if it cannot fit. Use:

* `downsample=n`: each tile is reduced n times (each n × n block of pixels is averaged) before stitching, so the mosaic has n² times fewer pixels. Check that the wires stay visible: in SEM images with 4–6 px wide wires, `downsample=4` still resolves them (1–2 px).
* `tiles_to_gray=True`: 8-bit grayscale tiles (3× less memory than color, 2× less than 16-bit). Palette images whose used colors are all gray (typical of SEM, e.g. Zeiss) are always converted to gray.
* `computation="auto"` (default): switches to Fiji's low-memory mode when the tiles add up to more than 2 GB.

As a reference, for 180 tiles of 8192 × 6144 px: full resolution ~7250 Mpx (does not fit), `downsample=2` ~1800 Mpx (fits, but the later binarization and graph extraction are heavy), `downsample=4` ~450 Mpx (comfortable on 16 GB of RAM). In the GUI, the *Check size* button gives this estimate for the current settings.

When the tiles need no changes they are hard-linked instead of copied (no extra disk space); working folders left by interrupted runs are removed automatically after a few hours.

From Python:

```python
from stitching import stitch

mosaic = stitch("path/M5_tiles", output_path="path/M5.tif",
                fusion_method="Linear Blending", regression_threshold=0.30,
                max_avg_displacement_threshold=2.50, absolute_displacement_threshold=3.50)
```

* **`stitch(tiles_dir, output_path=None, mode="unknown", ...)`**: runs the plugin and saves the mosaic (default `<tiles_dir>/Fused.tif`) plus the registered positions (`<name>_TileConfiguration.registered.txt`). Returns the mosaic path.
  * `mode`: `"unknown"` (*Unknown position*), `"grid"` (*Grid: row-by-row / column-by-column / snake by rows / snake by columns*, with `grid_type`, `order`, `grid_size`, `tile_overlap`, `file_names`, `first_index`) or `"positions"` (*Positions from file*, with `layout_file`).
  * Plugin parameters: `fusion_method`, `regression_threshold`, `max_avg_displacement_threshold`, `absolute_displacement_threshold`, `compute_overlap`, `subpixel_accuracy`, `computation` (`"time"` / `"memory"`). Anything else can be passed verbatim with `extra_options` (copy it from Fiji's macro recorder).
  * Large sets: `downsample`, `tiles_to_gray`, `check_size` (see above).
  * Other: `pattern` / `tiles` to choose the tiles, `grayscale`, `fiji_path`, `memory` (Java heap, e.g. `"8g"`), `timeout`, `keep_temp`, `verbose`.
* **`estimate_mosaic(tiles, downsample=1, tiles_to_gray=False)`**: estimated mosaic size and the smallest/suggested `downsample`, without running Fiji.
* **`find_fiji(fiji_path=None)`**: locates the Fiji launcher.
* **`build_options(...)` / `build_macro(...)`**: the option string and macro passed to Fiji (useful to inspect what will be run).

> Since the right parameters depend on each set of images, start with the defaults and, if a mosaic looks wrong, adjust the thresholds or switch to `grid`/`positions` mode. With `verbose=True` Fiji's log (correlations of each pair of tiles, discarded links, final displacements) is printed to the console.

## Usage from Python

Wire tracing (nodes = whole wires):

```python
from WireTracing import WireAnalysis
from visualization import plot_wires_on_image

WA = WireAnalysis("path/M4.tif")          # wire width estimated; or wire_width=3.5
WA.complete_analysis(
    electrodes_path=("example/M4/M4_electrode_mask1.tif", "example/M4/M4_electrode_mask2.tif"),
    save_graph_path="M4_wires.graphml",
    verbose=True,
)
WA.wires   # list of (n, 2) arrays: the center line (x, y) of every wire found
WA.L       # nodes = wires (index into WA.wires) and Vin_i / Vout_i; edges = contacts
WA.G       # spatial graph: nodes = contacts, edges = pieces of wire between them

plot_wires_on_image(WA, xlim=(1000, 1500), ylim=(1500, 1000))
```

Step by step, instead of `complete_analysis`:

```python
WA.load_electrodes(path_vin, path_vout)   # optional, first
WA.orientation_scores()
WA.trace()
WA.join()
WA.extend_ends()
WA.find_contacts()
WA.build_graphs()                         # drop_dangling=True keeps only the Vin-Vout paths
WA.save_graph("output.graphml", save_line_graph=True)
```

Skeleton method:

```python
import preprocessing as pre
from SkeletonAnalysis import SkeletonAnalysis
from visualization import plot_network_on_image

# (optional) binarize a raw image
img = pre.load_gray("M5.tif")
mask = pre.adaptive_binarize(img, block_size=151, C=15, intensity_thresh=55)
overlay = pre.overlay_mask(img, mask)   # to check the binarization

# extract the graph
SA = SkeletonAnalysis("example/M4/M4_binary.tif")
SA.complete_analysis(
    electrodes_path=("example/M4/M4_electrode_mask1.tif", "example/M4/M4_electrode_mask2.tif"),
    save_graph_path="M4.graphml",
    verbose=True,
)
SA.G   # spatial graph (networkx): nodes = junctions, edges = wire segments
SA.L   # line graph: nodes = wires, edges = contacts between wires

plot_network_on_image(SA, background="skeleton")
```

Step by step, instead of `complete_analysis`:

```python
SA.img_cleaning()
SA.load_electrodes(path_vin, path_vout)   # optional, before skeletonize
SA.skeletonize()
SA.get_network()
SA.clean_network()
SA.convert_to_line_graph()
SA.save_graph("output.graphml", save_line_graph=True)
```

## Reference

### `preprocessing.py`

* **`load_gray(path)`**: loads an image in grayscale.
* **`adaptive_binarize(img, block_size=151, C=15, intensity_thresh=55)`**: Gaussian adaptive threshold (with replicated padding) that also forces pixels below `intensity_thresh` to background. Returns the mask (`0`/`255`).
* **`overlay_mask(base_gray, binary_mask, color_rgb=(220, 20, 60))`**: overlays the mask in color on the image for inspection.

### `SkeletonAnalysis`

* **`__init__(img_path)`**: loads the binarized image.
* **`load_electrodes(path1, path2)`**: loads the Vin and Vout masks (fills holes and removes small objects).
* **`img_cleaning(hole_size=2, opening_radius=1, min_object_size=0, closing_radius=0)`**: optional closing (bridges small gaps), fills small holes, applies an opening with a disk of `opening_radius` (0 = none) and removes objects of up to `min_object_size` px. The defaults reproduce the original behavior (holes + opening of radius 1).
* **`skeletonize()`**: reduces structures to 1-pixel width; if there are electrodes, removes them from the skeleton and keeps dilated masks to connect them.
* **`get_network()`**: converts the skeleton into a graph (`skan` → networkx) and adds `Vin_i` / `Vout_i` nodes where the skeleton touches the electrodes.
* **`clean_network()`**: with electrodes, keeps only the nodes and edges on some path from a `Vin_i` to a `Vout_i` node (dead ends, loops hanging by one node and parts not connected to both electrodes are removed); without electrodes it does nothing.
* **`convert_to_line_graph()`**: builds `SA.L`, the line graph of `SA.G`.
* **`save_graph(path, save_line_graph=True)`**: exports to `.graphml`. When saving the spatial graph `G`, the non-scalar attributes added by skan (pixel path of each branch, image shape) are dropped, since GraphML cannot store them, and each node gets its pixel coordinates as `x` / `y` attributes (electrode nodes: their contact point); the image size is stored as `image_height` / `image_width`.
* **`plot_graph(save_path=None)`**: quick plot of the graph over the image.
* **`complete_analysis(clean_network=False, electrodes_path=None, save_graph_path=None, plot=False, save_plot_path=None, verbose=False, opening_radius=1, min_object_size=0, closing_radius=0)`**: runs the whole pipeline.

### `WireTracing`

* **`WireAnalysis(img_path=None, img=None, wire_width=None, invert=False)`**: loads the micrograph (path or array, gray or color). `wire_width=None` measures it with `estimate_wire_width`.
* **`load_electrodes(path1, path2)`**: Vin and Vout masks (paths or arrays); no wire is traced inside them.
* **`load_exclusion(mask)`**: areas to ignore (path or array, nonzero = ignore).
* **`orientation_scores(n_orientations=16, sigma_across=None, sigma_along=None, tile_size=256, max_cache_mb=1024)`**: sets up the ridge responses per orientation (computed by tiles on demand) and the best response per pixel (`R_max`, `R_arg`).
* **`trace(seed_threshold=None, low_threshold=None, step=1.5, max_turn_deg=4, max_gap=1, ..., dark_contrast=0.4, max_dark=None, max_unresolved=None, side_contrast=0.5, dim_contrast=0.65, max_dim=None, clump_density=0.6, max_clump=None)`**: follows every wire; `raw_wires` holds the traced pieces. The last parameters are the image checks that stop a trace (see *Tracing*); `dark_contrast=0`, `max_unresolved=0`, `dim_contrast=0` or `clump_density=0` turn each one off, and raising `clump_density` or `max_clump` lets traces run on through tangles.
* **`join(max_distance=None, max_angle_deg=15, dark_contrast=0.4, max_dark=None, min_brightness_ratio=0.6)`**: joins pieces of the same wire, not across a dark gap nor between wires of different brightness; result in `wires`.
* **`split_at_gaps(min_contrast=0.4, gap=None)`**: cuts the wires where the trace crosses a dark gap (`n_split`).
* **`extend_ends(max_extension=None, min_contrast=0.5, max_trim=None, gap=1.5)`**: trims the ends that overshoot the visible tip of the wire and closes the small gap between a wire's end and the wire it runs into (`n_trimmed`, `n_extended`).
* **`find_contacts(contact_distance=None, end_tolerance=None)`**: `contacts` (i, j, x, y) and `electrode_contacts`.
* **`measure_wires(step=2.0, pixel_size=None)`**: `measurements`, one dict per wire with `length`, `width`, `truncated`; `measurement_table(path)` writes them as CSV and `measurement_summary()` gives medians and quartiles. `set_pixel_size(um_per_px)` sets or changes the scale afterwards.
* **`build_graphs(drop_dangling=False)`**: builds `L` (and `L_full` before cleaning) and `G`; with `drop_dangling` and electrodes, only the Vin–Vout paths are kept.
* **`save_graph(path, save_line_graph=True)`**: exports `L` or `G` to `.graphml` (with `x`/`y` on every node).
* **`complete_analysis(electrodes_path=None, clean_network=False, save_graph_path=None, ...)`**: runs everything.
* **`apply_electrodes(path1=None, path2=None, clean_network=None)`**: adds or changes the electrodes of an already traced image without tracing again (cuts the wires at the masks and rebuilds contacts, measurements and graphs); with no masks it goes back to the wires as traced.
* **`save_wires(path)`** / **`WireAnalysis.load_wires(path, img_path=None, img=None, electrodes=None, ...)`**: save the traced wires (`.npz`, with the tracing parameters, the areas to ignore and the wires deleted by hand) and rebuild the analysis from them and the same micrograph, optionally with electrodes.
* **`remove_wires(ids)`** / **`restore_wires(ids=None)`**: delete wires by hand (false detections) and rebuild the graph; `wire_at(x, y)` gives the wire under a point. Deleted wires are kept in `removed_wires`.
* **`wire_label_image(thickness=None, wires=None)`**: image with each wire drawn as its index + 1.
* **`estimate_wire_width(img)`**: typical wire width in px (FWHM of the profile across the strongest ridges; distance transform for binary images).

### `scalebar.py`

* **`find_scale_bar(img)`**: the scale bar of a microscope overlay, `(x0, y0, x1, y1, length_px)`, or None.
* **`pixel_size_from_scale_bar(img_or_path, bar_um, downsample=1)`**: `(um_per_px, bar)`.
* **`read_pixel_size(path)`**: µm/px stored in a TIFF (ImageJ calibration or resolution in cm), or None.

### `visualization.py`

* **`plot_network_on_image(SA, xlim=None, ylim=None, background="skeleton", ...)`**: draws `SA.G` over the image (Vin in red, Vout in blue). `background` can be `"skeleton"`, `"img"`, `"raw"`, `"original"`, a path or an array. `xlim`/`ylim` zoom in and scale nodes and edges accordingly.
* **`plot_line_graph_on_image(SA, ...)`**: same, for the line graph (each node at the centroid of its wire).
* **`get_node_positions(SA)`** / **`get_line_graph_positions(SA)`**: `(x, y)` node positions for plotting with networkx.
* **`plot_wires_on_image(WA, ...)`**: each wire of a `WireAnalysis` in its own color over the micrograph, with contacts (white) and electrode contacts (red / blue).
* **`plot_wire_length_histogram(WA, include_truncated=False, bins="auto", ax=None, save_path=None)`**: histogram of the lengths of the wires of the graph (after `measure_wires`, which `complete_analysis` runs), in µm when the scale is set and in px otherwise, with the median of the complete wires; with `include_truncated` the truncated wires are stacked in gray. **`wire_lengths(WA)`** returns the lengths themselves: `(complete, truncated, unit)`.

All plotting functions except the histogram accept either a `SkeletonAnalysis` or a `WireAnalysis`.

## Notes

* The stitching was checked against a mosaic made by hand in Fiji (sample M4, 6 tiles): `stitch(...)` with default parameters gives the same 2767 × 2424 image (mean difference 0.3 gray levels out of 255).
* `SkeletonAnalysis` accepts the binary image and the electrode masks either as file paths or as arrays (`SkeletonAnalysis(img=mask)`, `load_electrodes(mask1, mask2)`).
* The project uses `opencv-python-headless` (OpenCV without its own windows), which avoids Qt conflicts with napari. If you already had `opencv-python` installed, uninstall it first: `pip uninstall opencv-python`.
* The input image to `SkeletonAnalysis` must be binarized (wires in white), preferably as `.tif`.
* Compatible with scikit-image both before and after 0.26 (change from `min_size`/`area_threshold` to `max_size`).
* With the example sample, `python main.py --method skeleton` reproduces the thesis' `M4_effective.graphml` (6703 nodes and 13242 edges in the line graph). On the original M4 micrograph (`muestras/M4/M4.tif` in the thesis repository) with the same electrodes, wire tracing gives about 4900 wires and 16900 contacts; most of the difference with earlier versions are false traces over the fields of dust outside the sample, now discarded.
