"""
main
====

Entry point of the image -> graph pipeline.

Takes a photomicrograph, or a folder of tiles to stitch first with Fiji
(``--stitch``), and optionally the electrode masks, and saves the graph as
.graphml. Two methods:

* ``--method wires`` (default): ``WireTracing`` follows each wire directly on
  the grayscale micrograph (no binarization, no skeleton). Nodes = whole
  wires, edges = contacts.
* ``--method skeleton``: the original pipeline, ``SkeletonAnalysis`` on a
  binary image (or a raw one with ``--binarize``). Nodes of the line graph =
  wire segments between junctions.

Examples
--------
    # Raw micrograph -> graph of whole wires
    python main.py --image path/M4.tif \
        --electrodes path/M4_electrode_mask1.tif path/M4_electrode_mask2.tif

    # Example sample included in the repo with the original pipeline
    # (reproduces the thesis' M4_effective.graphml)
    python main.py --method skeleton

    # Your own binary image, without electrodes
    python main.py --image path/M5_binary.tif --output M5.graphml

    # Raw image, original pipeline: binarize first, then extract the graph
    python main.py --method skeleton --image path/M5.tif --binarize \
        --block-size 151 --C 15 --threshold 55

    # Folder of tiles: stitch with Fiji, then extract the graph of wires
    python main.py --stitch path/M5_tiles --fiji C:/fiji-stable-win64-jdk/Fiji.app

    # With electrodes, also saving the figure of the graph over the image
    python main.py --image path/M5_binary.tif \
        --electrodes path/M5_electrode_mask1.tif path/M5_electrode_mask2.tif \
        --save-plot M5_graph.png
"""

import argparse
import os
import sys

import cv2

import preprocessing as pre
from SkeletonAnalysis import SkeletonAnalysis
from WireTracing import WireAnalysis
from stitching import stitch

# Defaults: the example sample included in ./example/M4
SAMPLE = "M4"
DIR_PATH = os.path.join("example", SAMPLE)
IMG_PATH = os.path.join(DIR_PATH, f"{SAMPLE}_binary.tif")
ELECTRODES_PATH = (
    os.path.join(DIR_PATH, f"{SAMPLE}_electrode_mask1.tif"),
    os.path.join(DIR_PATH, f"{SAMPLE}_electrode_mask2.tif"),
)
SAVE_GRAPH_PATH = os.path.join(DIR_PATH, f"{SAMPLE}_effective.graphml")


def parse_args():
    p = argparse.ArgumentParser(description="Convert a photomicrograph into a graph (.graphml).")
    p.add_argument("--image", default=IMG_PATH,
                   help="Input image (binary, or raw when using --binarize).")
    p.add_argument("--electrodes", nargs=2, metavar=("VIN", "VOUT"), default=None,
                   help="Masks of the input and output electrodes.")
    p.add_argument("--no-electrodes", action="store_true",
                   help="Do not use electrodes (even if there are defaults).")
    p.add_argument("--output", default=None, help="Path of the output .graphml.")
    p.add_argument("--graph", choices=("line", "spatial", "segments"), default="line",
                   help="Which graph to save: the line graph (nodes = wires, default), "
                        "the spatial graph (nodes = junctions) or, with wire tracing, the "
                        "segment graph (nodes = wire segments; edges of kind 'wire' join "
                        "consecutive segments of the same wire, 'junction' segments of "
                        "different wires in contact).")
    p.add_argument("--method", choices=("wires", "skeleton"), default="wires",
                   help="'wires' (default): trace each wire on the grayscale micrograph, "
                        "nodes = whole wires. 'skeleton': original binarize + skeletonize "
                        "pipeline, nodes = wire segments.")
    p.add_argument("--clean", action="store_true",
                   help="With electrodes, keep only the paths that connect Vin with Vout "
                        "(drop dead ends, also those starting at an electrode, and anything "
                        "not between the two). Off by default; does nothing without electrodes.")
    p.add_argument("--no-clean", action="store_true", help=argparse.SUPPRESS)  # old flag, now the default
    p.add_argument("--opening-radius", type=int, default=1,
                   help="Radius of the morphological opening before skeletonizing "
                        "(default 1; use 0 when the wires are 1-2 px wide, e.g. SEM "
                        "stitched with --stitch-downsample 2 or more).")
    p.add_argument("--min-object-size", type=int, default=0,
                   help="Remove objects of up to this many pixels before skeletonizing.")
    p.add_argument("--closing-radius", type=int, default=0,
                   help="Radius of a morphological closing before skeletonizing, to keep "
                        "thin noisy wires continuous (SEM: 1 at downsample 4, 2 at downsample 2).")

    w = p.add_argument_group("wire tracing (only with --method wires)")
    w.add_argument("--wire-width", type=float, default=None,
                   help="Wire width in px (default: estimated from the image).")
    w.add_argument("--invert", action="store_true",
                   help="Wires darker than the background (bright field).")
    w.add_argument("--seed-contrast", type=float, default=None,
                   help="Minimum contrast (gray levels) to start a wire "
                        "(default: max(10, 6 x noise)).")
    w.add_argument("--min-contrast", type=float, default=None,
                   help="Contrast below which a wire ends (default: max(5, 3 x noise)).")
    w.add_argument("--short-wires", action="store_true",
                   help="Sample of short rods or beaded wires (rows of bright dots): "
                        "also trace wires from 2.5 widths long and judge continuity "
                        "over 3 widths instead of 5.")
    w.add_argument("--max-gap", type=int, default=1,
                   help="Dim stretches bridged while tracing, in steps of 1.5 px.")
    w.add_argument("--join-distance", type=float, default=None,
                   help="Join pieces of a wire whose ends are this close and aligned "
                        "(default: 3 x wire width).")
    w.add_argument("--contact-distance", type=float, default=None,
                   help="Center lines closer than this are in contact "
                        "(default: 0.8 x wire width).")
    w.add_argument("--exclude", metavar="MASK", default=None,
                   help="Mask of areas to ignore (white = ignore), e.g. dust or substrate "
                        "outside the network.")
    w.add_argument("--pixel-size", type=float, default=None,
                   help="Micrometers per pixel, to also give lengths and widths in um "
                        "(default: the calibration stored in the TIFF, if any).")
    w.add_argument("--scale-bar", metavar="IMAGE", default=None,
                   help="Picture with the microscope's scale bar (same camera and objective): "
                        "the pixel size is taken from its bar; give its length with "
                        "--scale-bar-um.")
    w.add_argument("--scale-bar-um", type=float, default=100.0,
                   help="Length written on the scale bar, in um (default 100).")
    w.add_argument("--measurements", metavar="CSV", default=None,
                   help="Save one row per wire of the graph: length, width, whether it is "
                        "truncated (reaches the border, an electrode or an excluded area), "
                        "degree.")
    w.add_argument("--orientations", type=int, default=16,
                   help="Number of orientation layers (default 16).")
    w.add_argument("--save-wires", metavar="NPZ", default=None,
                   help="Also save the traced wires, to rebuild the graph later (e.g. with "
                        "electrodes) with --load-wires, without tracing again.")
    w.add_argument("--load-wires", metavar="NPZ", default=None,
                   help="Do not trace: rebuild the graph from wires saved with --save-wires "
                        "(or from the GUI) on the same --image, applying --electrodes if "
                        "given. Takes seconds instead of minutes.")

    s = p.add_argument_group("stitching (Fiji, see stitching.py for all options)")
    s.add_argument("--stitch", metavar="TILES_DIR", default=None,
                   help="Folder of tiles: stitch them with Fiji first (with --method "
                        "skeleton it implies --binarize). "
                        "The mosaic is saved as <TILES_DIR>/Fused.tif unless --image is given.")
    s.add_argument("--fiji", default=None, help="Fiji.app folder or launcher (or set FIJI_PATH).")
    s.add_argument("--stitch-mode", choices=("unknown", "positions"), default="unknown",
                   help="'unknown': the plugin finds the arrangement (default); "
                        "'positions': use <TILES_DIR>/TileConfiguration.txt.")
    s.add_argument("--fiji-memory", default=None, help="Java heap for Fiji, e.g. 8g.")
    s.add_argument("--stitch-downsample", type=int, default=1,
                   help="Reduce each tile by this factor before stitching (large sets, e.g. SEM).")
    s.add_argument("--stitch-gray", action="store_true",
                   help="Convert the tiles to 8-bit gray before stitching.")

    b = p.add_argument_group("binarization (only with --method skeleton --binarize)")
    b.add_argument("--binarize", action="store_true",
                   help="The image is raw: binarize it before extracting the graph.")
    b.add_argument("--block-size", type=int, default=151)
    b.add_argument("--C", type=int, default=15)
    b.add_argument("--threshold", type=int, default=55, help="intensity_thresh")

    v = p.add_argument_group("visualization")
    v.add_argument("--plot", action="store_true", help="Show the graph over the image.")
    v.add_argument("--save-plot", default=None, help="Save the figure to this path.")
    p.add_argument("-q", "--quiet", action="store_true")
    return p.parse_args()


def _console_progress():
    """progress(stage, fraction, detail) that prints a line every 5 % or so."""
    import sys
    import time
    t0 = time.time()
    last = {"step": -1}
    tty = sys.stdout.isatty()

    def cb(stage, frac, detail=""):
        step = int(frac * 20)
        if step == last["step"] and frac < 1:
            return
        last["step"] = step
        line = f"  {100 * frac:3.0f} %  {time.time() - t0:5.0f} s  {stage}" + (f": {detail}" if detail else "")
        if tty:
            print("\r" + line[:110].ljust(110), end="" if frac < 1 else "\n", flush=True)
        else:
            print(line, flush=True)
    return cb


def main():
    args = parse_args()
    verbose = not args.quiet
    using_default = args.image == IMG_PATH

    img_path = args.image
    if args.stitch:
        using_default = False
        mosaic = None if args.image == IMG_PATH else args.image
        img_path = stitch(args.stitch, output_path=mosaic, mode=args.stitch_mode,
                          fiji_path=args.fiji, memory=args.fiji_memory,
                          downsample=args.stitch_downsample, tiles_to_gray=args.stitch_gray,
                          verbose=verbose)
        args.binarize = args.method == "skeleton"

    if args.binarize and args.method == "wires":
        print("Note: --binarize is ignored with --method wires (it works on the "
              "grayscale micrograph).")
        args.binarize = False

    if args.binarize:
        img = pre.load_gray(img_path)
        if img is None:
            raise FileNotFoundError(f"Could not read the image: {img_path}")
        mask = pre.adaptive_binarize(img, block_size=args.block_size, C=args.C,
                                     intensity_thresh=args.threshold)
        base, _ = os.path.splitext(img_path)
        img_path = f"{base}_binary.tif"
        cv2.imwrite(img_path, mask)
        if verbose:
            print(f"Binarized image saved to {img_path}.")

    electrodes = args.electrodes
    if electrodes is None and using_default:
        electrodes = ELECTRODES_PATH
    if args.no_electrodes:
        electrodes = None

    output = args.output
    if output is None:
        if using_default and args.method == "skeleton":
            output = SAVE_GRAPH_PATH
        else:
            suffix = "_wires" if args.method == "wires" else ""
            output = os.path.splitext(img_path)[0] + suffix + ".graphml"

    SA = None
    if args.method == "wires":
        if using_default:
            print("Note: the example in the repo is a binary image; the wire tracing "
                  "is more faithful on the original micrograph (--image path/M4.tif).")
        progress = _console_progress() if verbose else None
        pixel_size = args.pixel_size
        if pixel_size is None and args.scale_bar:
            from scalebar import pixel_size_from_scale_bar
            pixel_size, bar = pixel_size_from_scale_bar(
                args.scale_bar, args.scale_bar_um, downsample=args.stitch_downsample)
            if verbose:
                print(f"Scale bar: {bar[4]:.0f} px = {args.scale_bar_um:g} um -> "
                      f"{pixel_size:.4f} um/px.")
        if pixel_size is None:
            from scalebar import read_pixel_size
            pixel_size = read_pixel_size(img_path)
            if pixel_size and verbose:
                print(f"Scale read from the image: {pixel_size:.4f} um/px.")
        if args.load_wires:
            SA = WireAnalysis.load_wires(
                args.load_wires, img_path,
                electrodes=tuple(electrodes) if electrodes else None,
                clean_network=args.clean,
                pixel_size=pixel_size, progress=progress)
            if verbose:
                print(f"Graph rebuilt from the wires in {args.load_wires} (not traced again)"
                      + (", with the electrodes given." if electrodes else "."))
    if args.method == "wires" and SA is None:
        SA = WireAnalysis(img_path, wire_width=args.wire_width, invert=args.invert)
        if verbose:
            print(f"Wire width: {SA.wire_width:.1f} px.")
        SA.complete_analysis(
            electrodes_path=tuple(electrodes) if electrodes else None,
            clean_network=args.clean,
            n_orientations=args.orientations,
            seed_threshold=args.seed_contrast,
            low_threshold=args.min_contrast,
            max_gap=args.max_gap,
            short_wires=args.short_wires,
            join_distance=args.join_distance,
            contact_distance=args.contact_distance,
            exclude_mask=args.exclude,
            pixel_size=pixel_size,
            verbose=verbose,
            progress=progress,
        )
    elif args.method == "skeleton":
        SA = SkeletonAnalysis(img_path)
        if SA.img is None:
            raise FileNotFoundError(f"Could not read the image: {img_path}")
        SA.complete_analysis(
            clean_network=args.clean,
            electrodes_path=tuple(electrodes) if electrodes else None,
            save_graph_path=None,
            plot=False,
            verbose=verbose,
            opening_radius=args.opening_radius,
            min_object_size=args.min_object_size,
            closing_radius=args.closing_radius,
        )
    if args.graph == "segments":
        if args.method != "wires":
            sys.exit("--graph segments needs --method wires (the skeleton does not know "
                     "which segments belong to the same wire).")
        SA.save_graph(output, segments=True)
    else:
        SA.save_graph(output, save_line_graph=(args.graph == "line"))
    if args.method == "wires" and args.save_wires:
        SA.save_wires(args.save_wires)
        if verbose:
            print(f"Traced wires saved to {args.save_wires} (reuse them with --load-wires).")
    if args.method == "wires":
        if args.measurements:
            SA.measurement_table(args.measurements)
        if verbose:
            st = SA.measurement_summary()
            u = SA.pixel_size
            unit = lambda q: (f"{q[1]:.0f} px [{q[0]:.0f}-{q[2]:.0f}]" +  # noqa: E731
                              (f" = {q[1] * u:.1f} um" if u else ""))
            print(f"Wires in the graph: {st['n']} ({st['n_truncated']} truncated at the border, "
                  f"an electrode or an excluded area).")
            print(f"Length, complete wires, median [quartiles]: {unit(st['length_q'])}.")
            wq = st["width_q"]
            print(f"Width (FWHM of the profile), median [quartiles]: {wq[1]:.2f} px "
                  f"[{wq[0]:.2f}-{wq[2]:.2f}]" + (f" = {wq[1] * u:.2f} um" if u else "") +
                  f", measured on {st['n_width']} wires.")
            if args.measurements:
                print(f"Measurements per wire saved to {args.measurements}.")
    if verbose:
        G, L = SA.G, SA.L
        print(f"Spatial graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
        what = "wires" if args.method == "wires" else "wire segments"
        print(f"Line graph: {L.number_of_nodes()} nodes ({what}), {L.number_of_edges()} edges.")
        print(f"Graph ({args.graph}) saved to {output}.")

    if args.plot or args.save_plot:
        import matplotlib.pyplot as plt
        if args.method == "wires":
            from visualization import plot_wires_on_image
            plot_wires_on_image(SA, save_path=args.save_plot, dpi=400)
        else:
            from visualization import plot_network_on_image
            plot_network_on_image(SA, save_path=args.save_plot, dpi=400)
        if args.plot:
            plt.show()

    return SA


if __name__ == "__main__":
    main()
