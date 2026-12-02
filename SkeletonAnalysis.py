"""
SkeletonAnalysis
================

Extraction of the connection graph of a nanowire network from its binarized
photomicrography: morphological cleaning, skeletonization, graph extraction
(``skan`` -> networkx), pruning, line graph and export to .graphml.
"""

import cv2
import numpy as np
from skimage.morphology import opening, disk, skeletonize, dilation
from skimage.morphology import remove_small_holes as _remove_small_holes
from skimage.morphology import remove_small_objects as _remove_small_objects
from scipy.ndimage import binary_fill_holes
from skan import Skeleton
from skan.csr import skeleton_to_nx
import networkx as nx
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# scikit-image compatibility: since 0.26 these functions take ``max_size``
# (regions of size <= max_size are removed). Earlier versions took
# ``min_size`` / ``area_threshold`` (regions of size < threshold are removed),
# so the equivalent value is ``max_size + 1``.
# -----------------------------------------------------------------------------
def remove_small_holes(ar, max_size):
    try:
        return _remove_small_holes(ar, max_size=max_size)
    except TypeError:
        return _remove_small_holes(ar, area_threshold=max_size + 1)


def remove_small_objects(ar, max_size):
    try:
        return _remove_small_objects(ar, max_size=max_size)
    except TypeError:
        return _remove_small_objects(ar, min_size=max_size + 1)


def _as_gray_uint8(img):
    """Convert an array (bool, gray, RGB/RGBA, any dtype) to a uint8 grayscale image."""
    img = np.asarray(img)
    if img.dtype == bool:
        return img.astype(np.uint8) * 255
    if img.ndim == 3:
        img = img[..., :3]
        if img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def _load_mask(mask):
    """A mask given as a path or as an array, returned as a uint8 grayscale image."""
    if isinstance(mask, (str, bytes)) or hasattr(mask, "__fspath__"):
        return cv2.imread(mask, cv2.IMREAD_GRAYSCALE)
    return _as_gray_uint8(mask)


def _graphml_value(v):
    """A value GraphML can store (bool/int/float/str), or None to drop it."""
    if isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, np.generic):          # numpy scalar -> Python scalar
        return v.item()
    return None                            # arrays, tuples, lists, dtypes...


def is_electrode_node(n):
    """True for the electrode nodes of a graph (``Vin_i`` / ``Vout_i``)."""
    return isinstance(n, str) and (n.startswith("Vin_") or n.startswith("Vout_"))


def keep_electrode_paths(G):
    """
    Keep in ``G`` (in place) only the nodes and edges that lie on some path
    from a Vin node to a Vout node, i.e. the part of the network that can
    carry current between the electrodes. Everything else is removed: groups
    not connected to the electrodes, dead-end branches (also those that
    start at an electrode and lead nowhere) and loops hanging from the rest
    by a single node.

    A source joined to every ``Vin_i``, a sink joined to every ``Vout_i`` and
    an edge source-sink are added: an edge lies on a simple Vin-Vout path
    exactly when it is in the same biconnected component as that edge.

    A graph without electrode nodes is left as it is (the filter only makes
    sense with electrodes); with only one of the two electrodes, or with no
    path between them, everything is removed. Returns the number of nodes
    removed.
    """
    vin = [n for n in G.nodes if isinstance(n, str) and n.startswith("Vin_")]
    vout = [n for n in G.nodes if isinstance(n, str) and n.startswith("Vout_")]
    if not vin and not vout:
        return 0
    s, t = ("__source__",), ("__sink__",)
    H = nx.Graph()
    H.add_edges_from(G.edges())
    H.add_edges_from((s, n) for n in vin)
    H.add_edges_from((t, n) for n in vout)
    H.add_edge(s, t)
    keep = set()
    for block in nx.biconnected_components(H):
        if s in block and t in block:
            keep = block - {s, t}
            break
    drop = [n for n in G.nodes if n not in keep]
    G.remove_nodes_from(drop)
    return len(drop)


def graphml_safe(G):
    """
    Copy of ``G`` keeping only attributes GraphML can store.

    skan stores, for each skeleton branch, the pixel path as numpy arrays
    (``path``, ``indices``, ``values``) and the image ``shape``/``dtype`` as
    graph attributes; ``nx.write_graphml`` cannot write those, so they are
    dropped. Scalar attributes are kept.
    """
    H = nx.Graph() if not G.is_directed() else nx.DiGraph()
    H.graph.update({k: v for k, v in ((k, _graphml_value(v)) for k, v in G.graph.items())
                    if v is not None})
    for n, d in G.nodes(data=True):
        H.add_node(n, **{k: v for k, v in ((k, _graphml_value(v)) for k, v in d.items())
                         if v is not None})
    for u, v, d in G.edges(data=True):
        H.add_edge(u, v, **{k: x for k, x in ((k, _graphml_value(x)) for k, x in d.items())
                            if x is not None})
    return H


class SkeletonAnalysis:
    def __init__(self, img_path=None, img=None):
        """
        Load the binarized image, either from ``img_path`` or directly as an
        array with ``img`` (e.g. ``SkeletonAnalysis(img=binary_mask)``).
        """
        if img_path is None and img is None:
            raise ValueError("Pass img_path or img.")
        self.img_path = img_path
        if img is not None:
            self.img = _as_gray_uint8(img)
        else:
            self.img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        self.img_original = self.img.copy() if self.img is not None else None  # before img_cleaning, for plots
        self.original_img_path = None         # optional: path to the original micrograph
        self.has_electrodes = False

    def load_electrodes(self, path1, path2):
        """Load the Vin and Vout masks, given as paths or as arrays."""
        self.electrode_mask1 = _load_mask(path1)
        self.electrode_mask2 = _load_mask(path2)

        self.electrode_mask1 = binary_fill_holes(self.electrode_mask1)
        self.electrode_mask2 = binary_fill_holes(self.electrode_mask2)

        self.electrode_mask1 = remove_small_objects(self.electrode_mask1, max_size=500)
        self.electrode_mask2 = remove_small_objects(self.electrode_mask2, max_size=500)

        self.has_electrodes = True

    def img_cleaning(self, hole_size=2, opening_radius=1, min_object_size=0, closing_radius=0):
        """
        Morphological cleaning before skeletonization.

        hole_size : fill holes of up to this many pixels inside the wires.
        opening_radius : radius of the disk used for a morphological opening
            (removes structures thinner than ~2 * radius + 1 px). Use 0 to skip
            it when the wires are only 1-2 px wide (e.g. downsampled SEM
            mosaics), otherwise it erases them.
        min_object_size : remove connected objects of up to this many pixels
            (an alternative way to remove noise that keeps thin wires).
        closing_radius : radius of an elliptical morphological closing applied
            first (0 = none). Bridges 1-2 px gaps so thin, noisy wires (e.g.
            SEM) stay continuous; otherwise the skeleton breaks into fragments
            and few pieces stay connected to the electrodes.
        """
        img = self.img.astype(bool)
        if closing_radius:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * closing_radius + 1,) * 2)
            img = cv2.morphologyEx(img.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
        if hole_size:
            img = remove_small_holes(img, max_size=hole_size)
        if opening_radius:
            img = opening(img, footprint=disk(opening_radius))
        if min_object_size:
            img = remove_small_objects(img, max_size=min_object_size)
        self.img = img

    def skeletonize(self):
        self.skeleton_img = skeletonize(self.img)
        if self.has_electrodes:
            # Only remove the electrodes, without adding contact points to the skeleton
            self.skeleton_img = self.skeleton_img & ~self.electrode_mask1 & ~self.electrode_mask2

            # Keep the dilated masks to use them in get_network
            self.electrode_dil1 = dilation(self.electrode_mask1, disk(5))
            self.electrode_dil2 = dilation(self.electrode_mask2, disk(5))

    def get_network(self):
        skeleton = Skeleton(self.skeleton_img)
        self.G = nx.Graph(skeleton_to_nx(skeleton))
        self.node_coords = np.array(skeleton.coordinates)

        if self.has_electrodes:
            electrode_nodes1 = []
            electrode_nodes2 = []

            # only nodes of the graph (ends and junctions of the skeleton): an
            # inner pixel of a branch would become a new node with no wire
            for node_id in list(self.G.nodes):
                y, x = self.node_coords[node_id]
                yi, xi = int(y), int(x)
                if self.electrode_dil1[yi, xi] and not self.electrode_mask1[yi, xi] and not self.electrode_mask2[yi, xi]:
                    electrode_nodes1.append(node_id)
                if self.electrode_dil2[yi, xi] and not self.electrode_mask2[yi, xi] and not self.electrode_mask1[yi, xi]:
                    electrode_nodes2.append(node_id)

            self.electrode_pos = {}

            for i, n in enumerate(electrode_nodes1):
                node_name = f"Vin_{i}"
                y, x = self.node_coords[n]
                self.G.add_node(node_name)
                self.G.add_edge(node_name, n)
                self.electrode_pos[node_name] = (x, y)

            for i, n in enumerate(electrode_nodes2):
                node_name = f"Vout_{i}"
                y, x = self.node_coords[n]
                self.G.add_node(node_name)
                self.G.add_edge(node_name, n)
                self.electrode_pos[node_name] = (x, y)

        self.G.remove_edges_from(list(nx.selfloop_edges(self.G)))

    def clean_network(self):
        """
        Keep only the paths that connect the Vin and Vout electrodes (see
        ``keep_electrode_paths``): dead ends, loops hanging by one node and
        groups not connected to both electrodes are removed. Does nothing
        when the graph has no electrodes.
        """
        keep_electrode_paths(self.G)

    def convert_to_line_graph(self):
        self.L = nx.line_graph(self.G)
        self.L = nx.Graph(self.L)

    def save_graph(self, path, save_line_graph=True):
        """
        Export to .graphml: the line graph ``L`` (default) or the spatial graph
        ``G``. For ``G``, non-scalar attributes from skan (branch pixel paths,
        image shape) are dropped, and each node gets its pixel coordinates as
        ``x`` and ``y`` attributes (electrode nodes: their contact point).
        """
        if save_line_graph:
            nx.write_graphml(self.L, path)
            return
        H = graphml_safe(self.G)
        if hasattr(self, "img") and self.img is not None:
            H.graph["image_height"], H.graph["image_width"] = map(int, self.img.shape[:2])
        electrode_pos = getattr(self, "electrode_pos", {})
        for n in H.nodes:
            if n in electrode_pos:
                x, y = electrode_pos[n]
            elif isinstance(n, (int, np.integer)) and 0 <= n < len(self.node_coords):
                y, x = self.node_coords[n]
            else:
                continue
            H.nodes[n]["x"], H.nodes[n]["y"] = float(x), float(y)
        nx.write_graphml(H, path)

    def plot_graph(self, save_path=None):
        pos = {}

        for n in self.G.nodes:
            if isinstance(n, str) and (n.startswith("Vin_") or n.startswith("Vout_")):
                pos[n] = self.electrode_pos[n]
            else:
                y, x = self.node_coords[n]
                pos[n] = (x, y)

        plt.figure(figsize=(8, 8))
        plt.imshow(self.img, cmap='gray')

        vin_nodes = [n for n in self.G.nodes if isinstance(n, str) and n.startswith("Vin_")]
        vout_nodes = [n for n in self.G.nodes if isinstance(n, str) and n.startswith("Vout_")]
        network_nodes = [n for n in self.G.nodes if not (isinstance(n, str) and (n.startswith("Vin_") or n.startswith("Vout_")))]

        nx.draw_networkx_edges(self.G, pos, width=1.5, edge_color='green', node_size=25)
        nx.draw_networkx_nodes(self.G, pos, nodelist=network_nodes, node_size=25)
        nx.draw_networkx_nodes(self.G, pos, nodelist=vin_nodes, node_size=150, node_color='red')
        nx.draw_networkx_nodes(self.G, pos, nodelist=vout_nodes, node_size=150, node_color='blue')
        plt.axis('off')
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', pad_inches=0, dpi=400)
        plt.show()

    def complete_analysis(self, clean_network=False, electrodes_path=None, save_graph_path=None, plot=False, save_plot_path=None, verbose=False,
                          opening_radius=1, min_object_size=0, closing_radius=0):
        if verbose:
            print("Starting complete analysis...")

        self.img_cleaning(opening_radius=opening_radius, min_object_size=min_object_size,
                          closing_radius=closing_radius)
        if verbose:
            print("Image cleaned.")

        if electrodes_path:
            self.load_electrodes(*electrodes_path)
            if verbose:
                print("Electrode masks loaded.")

        self.skeletonize()
        if verbose:
            print("Skeleton generated.")

        self.get_network()
        if verbose:
            print("Network extracted from skeleton.")

        if clean_network:
            self.clean_network()
            if verbose:
                print("Network cleaned.")

        self.convert_to_line_graph()
        if verbose:
            print("Converted to line graph.")

        if save_graph_path:
            self.save_graph(save_graph_path)
            if verbose:
                print(f"Graph saved to {save_graph_path}.")

        if plot:
            self.plot_graph(save_plot_path)
            if verbose:
                print("Plot generated.")

        return
