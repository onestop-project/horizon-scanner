"""Shared code of the IAS horizon scanner.

Imported by ``05_model_training.ipynb`` (training and the first export)
and ``06_static_scanner.ipynb`` (lists from the saved checkpoint, without
training), so the model classes, the scanner and the export code exist
once. Keep this file in the same folder as the notebooks.

Contents
--------
1. Model architecture: ``CountryAutoencoder``, ``RelationalEcologicalGNN``,
   ``TradePathwayEncoder``, ``InvasionRiskModel``, ``PairFeatureBuilder``,
   the scoring helpers, the positive-unlabeled loss (``pu_risk``) and the
   self-supervised pre-training of the graph encoder
   (``pretrain_on_links``).
2. ``Scanner``: ranking, uncertainty, feature contributions and GNN
   saliency maps for one location. Lists are ranked on the ensemble
   logit; the 0-1 score shown next to it is that logit after the score
   calibration (``fit_score_calibration``, ``calibrated_probability``).
3. Impact data: kept out of the lists. Notebook 07 writes
   ``species_impacts_master.csv``; the viewer joins it on ``gbif_id``.
4. ``ChecklistChecks``: native-range and GRIIS checklist checks that are
   applied to a ranked list before it is exported, and the "native
   nearby" columns that say how far the nearest native and alien
   populations are.
5. ``load_static_scanner`` and ``export_scans``: re-load a checkpoint and
   write the files the viewer reads.

Checkpoint format 8 (notebook 05 from 23 Nov 2026) adds the land-cover
inputs: the ``landcover`` leaf (habitat match between a species' range
and the target, from the 2015 land-cover shares of notebook 01) and the
target's land-cover shares in the location context. Formats 4-7 load
without them. ``model_dims["relational_stream"]`` (notebook 05 from
3 Dec 2026, the stream A ablation) is optional; checkpoints without it
load with stream A on, as they were trained.

Requires: torch, torch_geometric, numpy, pandas, tqdm (matplotlib only for
``plot_saliency_map``; pygbif only for the live GBIF check;
country_converter only when the GRIIS file has no ISO3 column).
"""
import json
import math
import re
import time
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, HeteroConv, SAGEConv
from tqdm.auto import tqdm

# Checkpoint formats this file can read (written by notebook 05).
SUPPORTED_CHECKPOINT_FORMATS = (4, 5, 6, 7, 8)


# ======================================================================
# 0. Small helpers
# ======================================================================
def check(condition, message):
    """Raise a ValueError with ``message`` when ``condition`` is false."""
    if not condition:
        raise ValueError(message)


def slugify(text):
    """Lower-case, underscore-separated version of ``text``."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(text)).strip("_").lower()


def pretty_feature(column):
    """Readable label for a feature column (used in the viewer).

    ``lc_cropland`` becomes "land cover: cropland" (share of the
    location's land area, notebook 01).
    """
    label = re.sub(r"^log1p_", "", column)
    if label.startswith("lc_"):
        return "land cover: " + label[3:].replace("_", " ")
    label = re.sub(r"^wc_bio\d\d_", "", label)
    label = re.sub(r"^wc_", "", label)
    return label.replace("_", " ")


# ----------------------------------------------------------------------
# Score calibration
# ----------------------------------------------------------------------
# A list is ranked on the ensemble logit. The logit has no fixed scale:
# a model trained with the positive-unlabeled loss returns logits far
# above 17, where a 32-bit sigmoid is exactly 1.0 for every species. The
# calibration maps the logit to a 0-1 score that keeps the order:
#     probability = sigmoid(slope * logit + intercept)
# Without a fitted calibration slope = 1 and intercept = 0.
# Classes of the GBIF Backbone per front-end group. The Backbone gives
# ray-finned fishes (about 95 % of all fish species) no class at all:
# their orders hang directly under the phylum Chordata.
FISH_CLASSES = {"Actinopterygii", "Chondrichthyes", "Elasmobranchii",
                "Holocephali", "Cephalaspidomorphi", "Petromyzonti",
                "Myxini", "Sarcopterygii", "Dipneusti", "Coelacanthi",
                "Teleostei", "Chondrostei", "Holostei", "Cladistii"}
HERP_CLASSES = {"Amphibia", "Reptilia", "Squamata", "Testudines",
                "Crocodylia", "Sphenodontia"}


def _missing(value):
    """True for None, NaN and empty strings."""
    return (value is None or (isinstance(value, float) and math.isnan(value))
            or (isinstance(value, str) and not value.strip()))


def frontend_group(kingdom_name, class_name, phylum_name=None):
    """Map GBIF Backbone taxonomy to the group keys of the viewer.

    Parameters
    ----------
    kingdom_name, class_name : str or None
    phylum_name : str or None, optional
        Needed to recognise ray-finned fishes: the Backbone gives them
        no class, so a chordate without a class is a fish. Without the
        phylum such a species falls back to ``"invertebrate"``.

    Returns
    -------
    str
        ``"plant"``, ``"fungi"`` (fungi and microbes, incl. Chromista,
        Bacteria and viruses), ``"fish"``, ``"herp"``, ``"bird"``,
        ``"mammal"`` or ``"invertebrate"``.
    """
    if kingdom_name == "Plantae":
        return "plant"
    if kingdom_name != "Animalia":
        return "fungi"
    if _missing(class_name):
        return "fish" if phylum_name == "Chordata" else "invertebrate"
    if class_name in FISH_CLASSES:
        return "fish"
    if class_name in HERP_CLASSES:
        return "herp"
    if class_name == "Aves":
        return "bird"
    if class_name == "Mammalia":
        return "mammal"
    return "invertebrate"


def relabel_groups(info):
    """Recompute the ``group`` column of a species table.

    Checkpoints written before the fish fix label ray-finned fishes
    "invertebrate". The scanner calls this on its species table, so old
    checkpoints give correct labels without retraining.

    Parameters
    ----------
    info : pandas.DataFrame
        Needs ``kingdom``, ``phylum`` and ``class``; returned unchanged
        if one of them is missing.

    Returns
    -------
    pandas.DataFrame
        A copy with ``group`` recomputed; ``.attrs["groups_relabelled"]``
        holds the number of species whose label changed.
    """
    if not {"kingdom", "phylum", "class"} <= set(info.columns):
        return info
    out = info.copy()
    new = [frontend_group(k, c, p) for k, c, p in
           zip(out["kingdom"], out["class"], out["phylum"])]
    old = out["group"] if "group" in out.columns else None
    out["group"] = new
    out.attrs["groups_relabelled"] = (
        int((old.to_numpy() != np.asarray(new, dtype=object)).sum())
        if old is not None else len(out))
    return out


# ----------------------------------------------------------------------
# Taxonomy tree: gaps in the ranks
# ----------------------------------------------------------------------
# The Backbone leaves ranks out for some groups (ray-finned fishes have
# no class: their orders hang directly under Chordata). A tree built rank
# by rank then cuts such a group off above the gap. ``fill_rank_gaps``
# puts a placeholder node in every gap, named after the nearest ancestor
# that exists, so each taxon still reaches its kingdom and taxa sharing a
# gap share the placeholder (all classless chordates share one "class").
def placeholder_id(ancestor_id):
    """ID of the placeholder node under ``ancestor_id`` (a negative int).

    GBIF keys are positive and unique across ranks, so ``-ancestor_id``
    is unique within every rank.
    """
    return -int(ancestor_id)


def fill_rank_gaps(frame, ranks, name_columns=None):
    """Fill missing rank IDs with placeholders of the nearest ancestor.

    Parameters
    ----------
    frame : pandas.DataFrame
        One row per taxon with ``<rank>_id`` columns (nullable ints).
    ranks : list of str
        Ranks from low to high, e.g. ``["genus", ..., "kingdom"]``.
    name_columns : dict, optional
        ``{rank: name column}`` used to name the placeholders.

    Returns
    -------
    (pandas.DataFrame, dict)
        A copy with the gaps filled (a gap above the highest known rank
        stays empty), and ``{(rank, placeholder id): name}``; the name is
        "<nearest ancestor> (unassigned)".
        ``.attrs["gaps_filled"]`` counts the filled cells per rank.
    """
    out = frame.copy()
    names, filled = {}, {}
    name_columns = name_columns or {}
    ids = {r: pd.to_numeric(out[f"{r}_id"], errors="coerce")
           for r in ranks}
    for i, rank in enumerate(ranks[:-1]):
        missing = ids[rank].isna()
        if not missing.any():
            continue
        # nearest higher rank that is known, per row
        anc_id = pd.Series(np.nan, index=out.index)
        anc_rank = pd.Series(None, index=out.index, dtype=object)
        for higher in reversed(ranks[i + 1:]):
            known = ids[higher].notna()
            anc_id = anc_id.where(~known, ids[higher])
            anc_rank = anc_rank.where(~known, higher)
        fill = missing & anc_id.notna()
        if not fill.any():
            continue
        ids[rank] = ids[rank].where(~fill, -anc_id)
        filled[rank] = int(fill.sum())
        for aid, arank, row in zip(anc_id[fill], anc_rank[fill],
                                   out.index[fill]):
            key = (rank, placeholder_id(aid))
            if key not in names:
                col = name_columns.get(arank)
                aname = (out.at[row, col] if col and col in out.columns
                         else None)
                aname = aname if isinstance(aname, str) and aname else (
                    f"{arank} {int(aid)}")
                names[key] = f"{aname} (unassigned)"
    for rank in ranks:
        out[f"{rank}_id"] = ids[rank].astype("Int64")
    out.attrs["gaps_filled"] = filled
    return out, names


def majority_parent(links):
    """One parent per child: the most frequent, ties to the lowest ID.

    Parameters
    ----------
    links : pandas.DataFrame
        ``child`` and ``parent`` columns, one row per observation.

    Returns
    -------
    (pandas.DataFrame, int)
        Unique ``child`` -> ``parent`` rows and the number of children
        that had more than one parent.
    """
    counts = (links.groupby(["child", "parent"]).size()
              .rename("n").reset_index())
    n_conflicts = int((counts.groupby("child").size() > 1).sum())
    best = (counts.sort_values(["child", "n", "parent"],
                               ascending=[True, False, True])
            .drop_duplicates("child")[["child", "parent"]]
            .reset_index(drop=True))
    return best, n_conflicts


# ----------------------------------------------------------------------
# Pathway prior: which trade channels can carry which kind of organism
# ----------------------------------------------------------------------
# A soft, documented assumption (see model_training_metadata.md). Each
# species gets a pathway *profile* from its taxonomy; each profile lists
# the channels (notebook 02) that can plausibly carry it. Other channels
# get the weight PATHWAY_PRIOR_FLOOR in the species gate of the trade
# stream (sigmoid(learned + log prior)), so they start damped but the
# data can still open them. Main sources: Hulme et al. 2008, J Appl Ecol
# 45: 403-414 (pathway categories); Liebhold et al. 2012, Front Ecol
# Environ 10: 135-143 (live plants); Meurisse et al. 2019, J Pest Sci
# 92: 13-27 (wood and wood packaging); Medlock et al. 2012, Vector-Borne
# Zoonotic Dis 12: 435-447 (container mosquitoes and used tyres).
ALL_PATHWAY_CHANNELS = (
    "plants_for_planting", "cut_flowers_foliage", "live_terrestrial_animals",
    "live_aquatic_animals", "fresh_fruit_vegetables", "grain_seeds_legumes",
    "roundwood_sawnwood", "wood_packaging", "containerised_goods",
    "used_tyres", "growing_media")
PATHWAY_PROFILES = {
    # seeds and propagules: planting material, contaminated produce,
    # grain and soil, and stowaways on vehicles / containers
    "plant": {"plants_for_planting", "cut_flowers_foliage",
              "fresh_fruit_vegetables", "grain_seeds_legumes",
              "growing_media", "containerised_goods"},
    # fungi, oomycetes, bacteria, viruses: on almost any living or wooden
    # commodity and on animals
    "microbe": set(ALL_PATHWAY_CHANNELS) - {"used_tyres"},
    # bark and wood borers (and the pine wood nematode)
    "wood_borer": {"roundwood_sawnwood", "wood_packaging",
                   "plants_for_planting", "containerised_goods"},
    # container-breeding mosquitoes
    "mosquito": {"used_tyres", "plants_for_planting", "cut_flowers_foliage",
                 "containerised_goods"},
    # other insects, mites, spiders: plant pests, produce and soil
    # contaminants, hitchhikers
    "arthropod": {"plants_for_planting", "cut_flowers_foliage",
                  "fresh_fruit_vegetables", "grain_seeds_legumes",
                  "growing_media", "containerised_goods"},
    # earthworms, springtails, centipedes, millipedes, woodlice,
    # terrestrial flatworms, nematodes: soil of potted plants
    "soil_invertebrate": {"plants_for_planting", "growing_media",
                          "cut_flowers_foliage", "fresh_fruit_vegetables",
                          "containerised_goods"},
    # snails and slugs: land and water
    "gastropod": {"plants_for_planting", "growing_media",
                  "cut_flowers_foliage", "fresh_fruit_vegetables",
                  "containerised_goods", "live_aquatic_animals"},
    # aquatic invertebrates: aquaculture and aquarium trade, and shipping
    # (containerised goods stand in for shipping volume)
    "aquatic_invertebrate": {"live_aquatic_animals", "containerised_goods",
                             "plants_for_planting"},
    "fish": {"live_aquatic_animals", "containerised_goods"},
    "herp": {"live_terrestrial_animals", "plants_for_planting",
             "fresh_fruit_vegetables", "containerised_goods"},
    "bird": {"live_terrestrial_animals", "containerised_goods"},
    "mammal": {"live_terrestrial_animals", "containerised_goods",
               "grain_seeds_legumes", "fresh_fruit_vegetables"},
    # taxonomy unknown: no assumption
    "unknown": set(ALL_PATHWAY_CHANNELS),
}
WOOD_BORER_FAMILIES = {
    "Cerambycidae", "Buprestidae", "Bostrichidae", "Ptinidae",
    "Anobiidae", "Lyctidae", "Siricidae", "Xiphydriidae", "Platypodidae",
    "Scolytidae", "Kalotermitidae", "Rhinotermitidae", "Termitidae",
    "Aphelenchoididae"}
SOIL_TAXA = {  # class or order names
    "Clitellata", "Oligochaeta", "Collembola", "Entognatha", "Chilopoda",
    "Diplopoda", "Symphyla", "Pauropoda", "Protura", "Diplura",
    "Isopoda", "Tricladida", "Nematoda", "Chromadorea", "Secernentea",
    "Enoplea"}
AQUATIC_PHYLA = {"Cnidaria", "Porifera", "Bryozoa", "Ctenophora",
                 "Echinodermata", "Brachiopoda", "Entoprocta"}
AQUATIC_CLASSES = {"Bivalvia", "Polychaeta", "Ascidiacea", "Thecostraca",
                   "Hexanauplia", "Copepoda", "Branchiopoda", "Ostracoda",
                   "Maxillopoda", "Cephalopoda"}


def _text(value):
    """String value, '' for missing."""
    return "" if _missing(value) else str(value)


def pathway_profile(kingdom, phylum=None, class_name=None, order=None,
                    family=None, genus=None):
    """Pathway profile of a taxon (a key of PATHWAY_PROFILES).

    Parameters
    ----------
    kingdom, phylum, class_name, order, family, genus : str or None
        GBIF Backbone names.

    Returns
    -------
    str
    """
    k, p, c = _text(kingdom), _text(phylum), _text(class_name)
    o, f, g = _text(order), _text(family), _text(genus)
    if not k:
        return "unknown"
    if k == "Plantae":
        return "plant"
    if k != "Animalia":
        return "microbe"
    if f in WOOD_BORER_FAMILIES or g == "Bursaphelenchus":
        return "wood_borer"
    if f == "Culicidae":
        return "mosquito"
    if (c in SOIL_TAXA or o in SOIL_TAXA
            or (p in {"Nematoda", "Annelida"} and c != "Polychaeta")):
        return "soil_invertebrate"
    if p == "Platyhelminthes":
        return "soil_invertebrate" if o == "Tricladida" else "unknown"
    if c == "Gastropoda":
        return "gastropod"
    if p in AQUATIC_PHYLA or c in AQUATIC_CLASSES:
        return "aquatic_invertebrate"
    if c == "Malacostraca":  # crayfish, crabs, amphipods (not woodlice)
        return "aquatic_invertebrate"
    group = frontend_group(k, c, p)
    if group in ("fish", "herp", "bird", "mammal"):
        return group
    if p == "Arthropoda":
        return "arthropod"
    return "unknown"


def pathway_prior_matrix(info, channel_names, floor=0.1):
    """Species x channel prior weights for the trade stream's gate.

    Parameters
    ----------
    info : pandas.DataFrame
        Species table with ``kingdom``, ``phylum``, ``class``, ``order``,
        ``family`` (and optionally ``genus``).
    channel_names : list of str
        Model channels, ``<base>__<window>`` (notebook 05, Step 4).
    floor : float
        Weight of a channel the profile does not list, in (0, 1].

    Returns
    -------
    (numpy.ndarray, list of str)
        Weights (float32, 1 = plausible, ``floor`` = implausible) and the
        profile of every species. A base channel that no profile knows
        (a renamed channel) gets 1 for every species.
    """
    check(0.0 < floor <= 1.0, "The pathway-prior floor must be in (0, 1].")
    col = {r: (info[r] if r in info.columns
               else pd.Series(None, index=info.index))
           for r in ("kingdom", "phylum", "class", "order", "family",
                     "genus")}
    profiles = [pathway_profile(*vals) for vals in zip(
        col["kingdom"], col["phylum"], col["class"], col["order"],
        col["family"], col["genus"])]
    bases = [name.split("__")[0] for name in channel_names]
    known = set(ALL_PATHWAY_CHANNELS)
    lookup = {prof: np.array([1.0 if (b not in known or b in chans)
                              else floor for b in bases], dtype=np.float32)
              for prof, chans in PATHWAY_PROFILES.items()}
    return np.stack([lookup[p] for p in profiles]), profiles


IDENTITY_CALIBRATION = {"slope": 1.0, "intercept": 0.0, "fitted": False}


def calibrated_probability(logit, calibration=None):
    """0-1 score of a logit: sigmoid(slope * logit + intercept).

    Computed in 64-bit, so scores that differ in the logit stay
    different (a 32-bit sigmoid returns exactly 1.0 above about 16.6).

    Parameters
    ----------
    logit : float or array-like
    calibration : dict, optional
        ``slope`` and ``intercept`` (default: the identity).

    Returns
    -------
    numpy.ndarray
        Same shape as ``logit``, dtype float64.
    """
    cal = calibration or IDENTITY_CALIBRATION
    t = (float(cal.get("slope", 1.0)) * np.asarray(logit, dtype=np.float64)
         + float(cal.get("intercept", 0.0)))
    return np.exp(-np.logaddexp(0.0, -t))


def fit_score_calibration(logits, is_positive, weight=None, n_iter=100):
    """Fit ``sigmoid(slope * logit + intercept)`` to held-out pairs.

    Platt scaling (Platt 1999): a logistic regression with the logit as
    its only input, fitted by Newton steps. The order of the scores does
    not change (the slope is positive), so a list ranks the same before
    and after; only the 0-1 scale changes.

    The fitted score is the share of recorded invasions among pairs with
    that logit **in the mix of pairs passed in** (notebook 05: held-out
    invasions and matched unrecorded pairs, 1 : ``VAL_NEG_RATIO``). It is
    not a probability of establishment.

    Parameters
    ----------
    logits : array-like, shape (n,)
        Model logits of held-out pairs.
    is_positive : array-like of bool, shape (n,)
        True for held-out invasions, False for unrecorded pairs.
    weight : array-like, shape (n,), optional
        Pair weights (default 1).
    n_iter : int
        Maximum number of Newton steps.

    Returns
    -------
    dict
        ``slope``, ``intercept``, ``fitted``, ``n_positives``,
        ``n_unlabeled``, ``log_loss_uncalibrated`` and
        ``log_loss_calibrated`` (weighted mean log loss before / after).
        If the fit fails, the identity with ``fitted`` False.
    """
    z = np.asarray(logits, dtype=np.float64).ravel()
    y = np.asarray(is_positive, dtype=np.float64).ravel()
    w = (np.ones_like(z) if weight is None
         else np.asarray(weight, dtype=np.float64).ravel())
    check(len(z) == len(y) == len(w), "logits, labels and weights differ "
                                      "in length.")
    check(0 < y.sum() < len(y), "The calibration needs positives and "
                                "unlabeled pairs.")
    mu, sd = float(z.mean()), max(float(z.std()), 1e-12)
    x = (z - mu) / sd  # standardised input keeps the Newton steps stable
    w_sum = w.sum()

    def log_loss(a, b):
        t = a * x + b
        return float((w * (np.logaddexp(0.0, t) - y * t)).sum() / w_sum)

    base = float((w * y).sum() / w_sum)
    a, b = 0.0, math.log(base / (1.0 - base))
    loss = log_loss(a, b)
    for _ in range(n_iter):
        p = np.exp(-np.logaddexp(0.0, -(a * x + b)))
        g, h = w * (p - y), w * p * (1.0 - p)
        ga, gb = float((g * x).sum()), float(g.sum())
        haa = float((h * x * x).sum()) + 1e-9
        hab, hbb = float((h * x).sum()), float(h.sum()) + 1e-9
        det = haa * hbb - hab * hab
        if det <= 0:
            break
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        step, accepted = 1.0, False
        while step > 1e-6:  # halve the step until the loss does not rise
            new_a, new_b = a - step * da, b - step * db
            new_loss = log_loss(new_a, new_b)
            if new_loss <= loss:
                accepted = True
                break
            step /= 2.0
        if not accepted:
            break
        gain = loss - new_loss
        a, b, loss = new_a, new_b, new_loss
        if gain < 1e-12:
            break
    slope, intercept = a / sd, b - a * mu / sd
    if not (math.isfinite(slope) and math.isfinite(intercept)
            and slope > 0):
        warnings.warn("The score calibration could not be fitted; scores "
                      "stay uncalibrated.")
        return dict(IDENTITY_CALIBRATION)
    return {"slope": float(slope), "intercept": float(intercept),
            "fitted": True, "n_positives": int(y.sum()),
            "n_unlabeled": int(len(y) - y.sum()),
            "log_loss_uncalibrated": log_loss(sd, mu),
            "log_loss_calibrated": loss}


# ======================================================================
# 1. Model architecture
# ======================================================================
LEAF_NAMES = ["sp_emb", "co_latent", "co_graph", "niche_mean", "niche_std",
              "target_climate", "koppen", "landcover", "proximity", "context",
              "trade_import", "trade_export", "trade_source", "biotic"]
PAIR_LEAVES = [n for n in LEAF_NAMES if n != "sp_emb"]
TAXONOMY_PREFIXES = ("belongs_to_", "has_")  # edges kept by DropEdge
GNN_CONVS = ("sage", "gatv2")


class CountryAutoencoder(nn.Module):
    """Compress the full location feature vector into a latent code."""

    def __init__(self, n_features, latent_dim, hidden_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden_dim), nn.GELU(),
            nn.LayerNorm(hidden_dim), nn.Dropout(0.1),
            nn.Linear(hidden_dim, latent_dim), nn.GELU(),
            nn.LayerNorm(latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, n_features),
        )

    def forward(self, x):
        """Return (latent code, reconstruction)."""
        z = self.encoder(x)
        return z, self.decoder(z)

    def encode(self, x):
        """Latent code only."""
        return self.encoder(x)


class RelationalEcologicalGNN(nn.Module):
    """Two-layer heterogeneous graph encoder over species and taxonomy.

    Layer 1 aggregates direct neighbours, layer 2 two-hop structure. Each
    layer has its own convolution per edge type (relation). Node types
    without incoming messages keep their previous state.

    ``conv``
        ``"gatv2"``: attention per relation (GATv2; Brody, Alon & Yahav
        2022). Each node weighs its neighbours, and the edge weight
        (scaled log number of GloBI records behind the edge) enters the
        attention as an edge feature, so well-supported interactions can
        count for more than single records.
        ``"sage"``: unweighted mean over the neighbours (GraphSAGE).
    ``in_dims`` / ``num_nodes``
        Given for taxonomy node types (genus ... kingdom), they switch on
        a *learned* input for those nodes: a linear projection of the
        node's input features plus one learned vector per node (zero at
        the start). Without them, taxonomy inputs must already have
        ``dim`` columns and are used as they are.
    ``edge_dropout``
        In training mode, the share of interaction edges removed per
        forward pass (DropEdge); taxonomy edges are always kept. The same
        reduced graph is used by both layers.

    Edge weights are not part of the saved weights: set
    ``encoder.edge_weight = {edge_type: tensor}`` after construction (or
    pass ``edge_weight_dict`` to ``forward``). Edge types without a
    weight get 1.
    """

    def __init__(self, dim, edge_types, node_types, n_sp_features,
                 dropout=0.4, feature_dropout=0.35, edge_dropout=0.0,
                 conv="sage", heads=2, in_dims=None, num_nodes=None):
        super().__init__()
        check(conv in GNN_CONVS, f"conv must be one of {GNN_CONVS}")
        check(conv != "gatv2" or dim % heads == 0,
              "The embedding size must be divisible by the number of "
              "attention heads.")
        self.conv_type = conv
        self.sp_projector = nn.Linear(n_sp_features, dim)
        in_dims, num_nodes = in_dims or {}, num_nodes or {}
        taxa = [nt for nt in node_types if nt != "species"]
        self.tax_projector = nn.ModuleDict(
            {nt: nn.Linear(in_dims[nt], dim) for nt in taxa
             if nt in in_dims})
        self.node_embedding = nn.ParameterDict(
            {nt: nn.Parameter(torch.zeros(num_nodes[nt], dim))
             for nt in taxa if nt in num_nodes})
        self.feature_dropout = nn.Dropout(feature_dropout)
        self.dropout = nn.Dropout(dropout)
        self.edge_dropout = float(edge_dropout)
        self.droppable = [et for et in edge_types
                          if not et[1].startswith(TAXONOMY_PREFIXES)]
        self.edge_weight = {}

        def layer(et):
            if conv == "gatv2":
                return GATv2Conv((dim, dim), dim // heads, heads=heads,
                                 edge_dim=1, add_self_loops=False)
            return (SAGEConv(dim, dim) if et[0] == et[2]
                    else SAGEConv((dim, dim), dim))

        def schema():
            return {et: layer(et) for et in edge_types}

        self.conv1 = HeteroConv(schema(), aggr="mean")
        self.conv2 = HeteroConv(schema(), aggr="mean")
        self.norm1 = nn.ModuleDict({n: nn.LayerNorm(dim) for n in node_types})
        self.norm2 = nn.ModuleDict({n: nn.LayerNorm(dim) for n in node_types})
        # GATv2 without self-loops has no term for the node itself, so a
        # node would lose its own features; GraphSAGE has one built in.
        self.self1 = nn.ModuleDict()
        self.self2 = nn.ModuleDict()
        if conv == "gatv2":
            self.self1.update({n: nn.Linear(dim, dim) for n in node_types})
            self.self2.update({n: nn.Linear(dim, dim) for n in node_types})

    def drop_edges(self, edge_index_dict, weights):
        """Random subset of the interaction edges (training mode only).

        Returns the reduced edge dict and the matching edge weights.
        """
        if not (self.training and self.edge_dropout > 0):
            return edge_index_dict, weights
        edges, kept = dict(edge_index_dict), dict(weights)
        for et in self.droppable:
            if et in edges:
                ei = edges[et]
                keep = (torch.rand(ei.shape[1], device=ei.device)
                        >= self.edge_dropout)
                edges[et] = ei[:, keep]
                w = kept.get(et)
                if w is not None and len(w) == len(keep):
                    kept[et] = w[keep]
        return edges, kept

    def edge_attributes(self, edges, weights):
        """(E, 1) edge feature per edge type; 1 where no weight is known."""
        out = {}
        for et, ei in edges.items():
            w = weights.get(et)
            if w is None or len(w) != ei.shape[1]:
                w = torch.ones(ei.shape[1], device=ei.device)
            out[et] = w.to(ei.device).float().view(-1, 1)
        return out

    def inputs(self, x_dict, node_ids=None):
        """Project the node features of every type to the embedding size.

        ``node_ids`` ({node type: LongTensor}) gives the graph row of
        every node passed in, when ``x_dict`` holds only part of the
        nodes (a subgraph); the learned per-node vectors are then taken
        from those rows. Default: all nodes, in graph order.
        """
        x = {}
        for nt, feats in x_dict.items():
            if nt == "species":
                h = self.sp_projector(feats)
            elif nt in self.tax_projector:
                h = self.tax_projector[nt](feats)
            else:
                h = feats
            if nt in self.node_embedding:
                vec = self.node_embedding[nt]
                if node_ids is not None and nt in node_ids:
                    vec = vec[node_ids[nt]]
                h = h + vec
            x[nt] = h
        return x

    def propagate(self, conv, own, x, edges, weights):
        """One round of message passing with the configured convolution.

        ``own`` holds the per-type layers that add a node's own state to
        the messages it receives (attention only).
        """
        if self.conv_type != "gatv2":
            return conv(x, edges)
        out = conv(x, edges,
                   edge_attr_dict=self.edge_attributes(edges, weights))
        return {k: v + own[k](x[k]) for k, v in out.items()}

    def forward(self, x_dict, edge_index_dict, edge_weight_dict=None,
                node_ids=None):
        """Return a dict of node embeddings per node type.

        ``edge_weight_dict`` replaces the stored ``edge_weight`` for this
        call (used when only part of the edges is passed in).
        ``node_ids``: graph rows of the nodes in ``x_dict`` when it is a
        subgraph (see :meth:`inputs`).
        """
        weights = (self.edge_weight if edge_weight_dict is None
                   else edge_weight_dict)
        edges, weights = self.drop_edges(edge_index_dict, weights or {})
        x = self.inputs(x_dict, node_ids)
        if self.training:
            x = {k: self.feature_dropout(v) for k, v in x.items()}
        h = self.propagate(self.conv1, self.self1, x, edges, weights)
        h = {k: (self.norm1[k](self.dropout(F.gelu(h[k]))) if k in h
                 else x[k]) for k in x}
        h2 = self.propagate(self.conv2, self.self2, h, edges, weights)
        return {k: (self.norm2[k](F.gelu(h2[k])) if k in h2 else h[k])
                for k in h}


TRADE_GATINGS = ("product", "all")


class TradePathwayEncoder(nn.Module):
    """Fuse import, routed export and source exporter strength.

    Channel attention weights the import x export interaction per
    channel. With ``sp_dim > 0`` the attention also sees a compressed
    species embedding. ``src_dim = 0`` drops the exporter-strength input.

    ``gating`` decides which inputs a species can switch off:

    ``"product"`` (checkpoints up to format 6)
        Only the import x export product is weighted. Import strength,
        trade routed from the range and exporter strength enter the
        encoder unweighted, for every species alike, so a channel such
        as wood packaging can drive the score of an earthworm.
    ``"all"``
        A **species gate** (one weight in (0, 1) per channel, from the
        species embedding only) multiplies every channel-specific input:
        import strength, routed trade, their product and the exporter
        strength. A pathway that cannot carry a species is switched off
        for it everywhere in the stream. With ``prior`` (see
        :func:`pathway_prior_matrix`) the gate is
        ``sigmoid(learned + log(prior))``: a channel the taxonomy marks
        as implausible starts strongly damped, but the data can still
        open it (the prior is soft, not a mask).
    """

    def __init__(self, num_channels, latent_dim, hidden_dim=32, src_dim=0,
                 sp_dim=0, sp_hidden=16, gating="product"):
        super().__init__()
        check(gating in TRADE_GATINGS,
              f"trade gating must be one of {TRADE_GATINGS}")
        check(src_dim % num_channels == 0,
              "src_dim must be a multiple of the number of channels")
        self.src_dim = src_dim
        self.sp_dim = sp_dim
        self.gating = gating
        self.num_channels = num_channels
        self.encoder = nn.Sequential(
            nn.Linear(num_channels * 3 + src_dim, hidden_dim), nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim), nn.GELU(),
            nn.LayerNorm(latent_dim),
        )
        if sp_dim > 0:
            self.species_context = nn.Sequential(
                nn.Linear(sp_dim, sp_hidden), nn.GELU())
        self.channel_attn = nn.Sequential(
            nn.Linear(num_channels * 2 + (sp_hidden if sp_dim > 0 else 0),
                      num_channels), nn.Sigmoid())
        if gating == "all":
            # species gate: logits from the species alone (a bias only
            # when the stream has no species input)
            self.species_gate = (nn.Linear(sp_hidden, num_channels)
                                 if sp_dim > 0 else None)
            self.gate_bias = nn.Parameter(torch.zeros(num_channels))

    def species_weights(self, sp_emb=None, prior=None, batch=None):
        """Species gate per channel, shape (b, C); None for "product".

        Parameters
        ----------
        sp_emb : torch.Tensor, shape (b, sp_dim), optional
        prior : torch.Tensor, shape (b, C), optional
            Pathway prior in (0, 1]; 1 = no damping.
        batch : int, optional
            Batch size, needed when neither input is given.
        """
        if self.gating != "all":
            return None
        logit = self.gate_bias
        if self.species_gate is not None and sp_emb is not None:
            logit = logit + self.species_gate(self.species_context(sp_emb))
        if prior is not None:
            logit = logit + torch.log(prior.clamp(min=1e-4))
        if logit.dim() == 1:
            logit = logit.expand(batch, -1)
        return torch.sigmoid(logit)

    def forward(self, import_vec, export_vec, src_vec, sp_emb=None,
                prior=None):
        """Return the trade latent vector per pair.

        ``prior`` (b, C) is only used with ``gating="all"``.
        """
        gate = self.species_weights(sp_emb, prior, len(import_vec))
        if gate is not None:
            import_vec, export_vec = import_vec * gate, export_vec * gate
            if self.src_dim > 0:
                src_vec = src_vec * gate.repeat(
                    1, self.src_dim // self.num_channels)
        attn_in = [import_vec, export_vec]
        if self.sp_dim > 0:
            attn_in.append(self.species_context(sp_emb))
        attn = self.channel_attn(torch.cat(attn_in, dim=-1))
        parts = [import_vec, export_vec, import_vec * export_vec * attn]
        if self.src_dim > 0:
            parts.append(src_vec)
        return self.encoder(torch.cat(parts, dim=-1))


class InvasionRiskModel(nn.Module):
    """Seven-stream classifier over the per-pair leaves.

    ``dims`` keys: sp_dim, co_latent_dim, n_niche, n_koppen, n_proximity,
    n_context, n_biotic, n_channels, src_dim, trade_latent_dim,
    topo_dropout, climate_gate ("none", "soft" or "learned"),
    gate_floor; optional: n_co_graph (size of the location-graph leaf,
    0 = none), n_landcover (size of the land-cover leaf, 0 = none; it
    joins the climate-niche stream, which then also describes the
    habitat match), trade_species_attention (channel weights of the trade
    stream depend on the species embedding), trade_gating ("product",
    the default of older checkpoints, or "all": see
    :class:`TradePathwayEncoder`), pathway_prior (the ``trade_prior``
    leaf enters the species gate) and relational_stream (default True;
    False removes stream A, the species embedding x location profile, from
    the classifier: the ablation of notebook 05, Step 10c). Stored in the
    checkpoint to rebuild the model.

    Without the relational stream the ``co_latent`` and ``co_graph`` leaves
    are not used. The species embedding still reaches the trade stream
    when ``trade_species_attention`` is on (channel weights and the
    species gate), so the graph encoder is still trained.
    """

    def __init__(self, dims):
        super().__init__()
        self.dims = dict(dims)
        d = self.dims
        sp, nn_ = d["sp_dim"], d["n_niche"]
        self.topo_dropout = d.get("topo_dropout", 0.0)
        self.n_co_graph = int(d.get("n_co_graph", 0))
        self.n_landcover = int(d.get("n_landcover", 0))
        self.trade_by_species = bool(d.get("trade_species_attention", False))
        self.trade_gating = d.get("trade_gating", "product")
        self.use_pathway_prior = bool(d.get("pathway_prior", False))
        self.use_relational = bool(d.get("relational_stream", True))
        check(not self.use_pathway_prior or self.trade_gating == "all",
              "pathway_prior needs trade_gating='all'")
        self.trade_encoder = TradePathwayEncoder(
            d["n_channels"], d["trade_latent_dim"], 32, d["src_dim"],
            sp_dim=sp if self.trade_by_species else 0,
            gating=self.trade_gating)
        # stream A (left out entirely when relational_stream is False, so
        # the classifier has no input it could fill with a constant)
        self.topo_stream = (nn.Sequential(
            nn.Linear(sp + d["co_latent_dim"] + self.n_co_graph, sp // 2),
            nn.GELU(),
            nn.Dropout(0.4), nn.Linear(sp // 2, sp // 4), nn.GELU())
            if self.use_relational else None)
        self.niche_stream = nn.Sequential(
            nn.Linear(nn_ * 3 + d["n_koppen"] + self.n_landcover, sp),
            nn.GELU(),
            nn.Dropout(0.3), nn.Linear(sp, sp // 2), nn.GELU())
        self.suitability_stream = nn.Sequential(
            nn.Linear(nn_ * 2, nn_ * 4), nn.GELU(),
            nn.Linear(nn_ * 4, nn_), nn.Sigmoid())
        self.trade_proj = nn.Sequential(
            nn.Linear(d["trade_latent_dim"], sp // 4), nn.GELU())
        self.bio_proj = nn.Sequential(
            nn.Linear(d["n_biotic"], 16), nn.GELU(),
            nn.Linear(16, 8), nn.GELU())
        self.context_proj = nn.Sequential(
            nn.Linear(d["n_context"], 32), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(32, 8), nn.GELU())
        self.proximity_proj = nn.Sequential(
            nn.Linear(d["n_proximity"], 8), nn.GELU(),
            nn.Linear(8, 8), nn.GELU())
        self.gate_mode = d.get("climate_gate", "none")
        self.gate_floor = float(d.get("gate_floor", 0.25))
        # sigma of the Gaussian suitability; set per training (Step 10)
        self.register_buffer("gate_sigma", torch.tensor(1.0))
        if self.gate_mode == "learned":
            self.climate_gate = nn.Sequential(
                nn.Linear(1 + nn_, nn_ * 2), nn.GELU(),
                nn.Linear(nn_ * 2, 1), nn.Sigmoid())
        combined = ((sp // 4 if self.use_relational else 0)
                    + sp // 2 + nn_ + sp // 4 + 8 + 8 + 8)
        self.classifier = nn.Sequential(
            nn.Linear(combined, combined // 2), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(combined // 2, 1))

    @staticmethod
    def niche_distance(niche_mean, niche_std, target):
        """Per-axis z-difference and Mahalanobis (diagonal) distance."""
        z = (niche_mean - target) / niche_std
        return z, z.pow(2).sum(dim=-1, keepdim=True).sqrt()

    def gate(self, niche_mean, niche_std, target):
        """Climate suitability in [0, 1] from the niche distance.

        "learned": the gate network. "none" and "soft": the closed
        form exp(-d^2 / 2 sigma^2) ("none": a diagnostic only).
        """
        z, m = self.niche_distance(niche_mean, niche_std, target)
        if self.gate_mode == "learned":
            return self.climate_gate(torch.cat([m, z.pow(2)], dim=-1))
        return torch.exp(-m.pow(2) / (2 * self.gate_sigma.pow(2)))

    def forward(self, x, detach_gate=True):
        """Return (logits, climate suitability) for a dict of leaves.

        Leaves: see LEAF_NAMES. With a learned gate,
        ``detach_gate=False`` lets gradients flow through it; used only
        by the explanations. The soft gate is a fixed function of the
        climate inputs and is never detached. Without a gate the
        suitability is returned for diagnostics only.
        """
        z, _ = self.niche_distance(x["niche_mean"], x["niche_std"],
                                   x["target_climate"])
        gate = self.gate(x["niche_mean"], x["niche_std"],
                         x["target_climate"])
        scale = None  # soft gate: applied to A, D, E and G
        if self.gate_mode == "soft":
            scale = self.gate_floor + (1.0 - self.gate_floor) * gate
        streams = []
        if self.use_relational:
            topo_in = [x["sp_emb"], x["co_latent"]]
            if self.n_co_graph:
                topo_in.append(x["co_graph"])
            topo = self.topo_stream(torch.cat(topo_in, dim=-1))
            if self.gate_mode == "learned":
                topo = topo * (gate.detach() if detach_gate else gate)
            elif scale is not None:
                topo = topo * scale
            if self.training and self.topo_dropout > 0:
                keep = (torch.rand(topo.shape[0], 1, device=topo.device)
                        > self.topo_dropout).float()
                topo = topo * keep
            streams.append(topo)
        niche_in = [x["niche_mean"], x["target_climate"], z.abs(),
                    x["koppen"]]
        if self.n_landcover:
            niche_in.append(x["landcover"])
        niche = self.niche_stream(torch.cat(niche_in, dim=-1))
        suit = self.suitability_stream(torch.cat(
            [x["niche_mean"], x["target_climate"]], dim=-1))
        trade = self.trade_proj(self.trade_encoder(
            x["trade_import"], x["trade_export"], x["trade_source"],
            x["sp_emb"] if self.trade_by_species else None,
            prior=x.get("trade_prior") if self.use_pathway_prior else None))
        bio = self.bio_proj(x["biotic"])
        ctx = self.context_proj(x["context"])
        prox = self.proximity_proj(x["proximity"])
        if scale is not None:
            trade, bio, prox = trade * scale, bio * scale, prox * scale
        streams += [niche, suit, trade, bio, ctx, prox]
        logits = self.classifier(torch.cat(streams, dim=-1)).squeeze(-1)
        return logits, gate.squeeze(-1)


class PairFeatureBuilder:
    """Build the per-pair leaves from static tensors and a range matrix.

    ``static`` keys: co_niche, co_koppen, co_koppen_available, co_context,
    co_latent, dist_km, same_region, trade, co_import, co_export, pos_opp,
    neg_opp, pos_prior, neg_prior, n_pos, n_neg, sp_bio_static,
    n_locations, proximity_scale_km, neighbour_radius_km, niche_std_floor,
    niche_prior_strength, niche_prior_min_locations,
    biotic_prior_strength, thin_prob, thin_keep_min. Optional (location
    graph): co_graph (N x k, neighbourhood profile of every location) and
    biota_sim (N x N, similarity of the native biota of two locations).
    Optional (land cover, format 8): co_landcover (N x K land-area share
    per land-cover class), co_landcover_available (N, bool) and
    co_landcover_human (K, 1 for the human-modified classes cropland and
    urban); with them ``build`` adds the ``landcover`` leaf.

    ``range_mat`` (S x N) marks each species' known range for this split.
    ``bio_neutral`` (S x 4) is the effort-neutral species part of the
    biotic leaf, used by ``build(..., neutral=True)``.
    """

    def __init__(self, static, range_mat, src_aggs=("mean", "max"),
                 chunk=4096, bio_neutral=None):
        self.s = static
        self.src_aggs = tuple(src_aggs)
        self.chunk = chunk
        self.P = range_mat.float()
        self.bio_neutral = (static["sp_bio_static"] if bio_neutral is None
                            else bio_neutral)
        clim = static["co_niche"]
        self.g_mean = clim.mean(dim=0, keepdim=True)
        self.g_var = clim.var(dim=0, unbiased=False,
                              keepdim=True).clamp(min=1e-8)
        self.prior_var = self._typical_niche_variance(clim)

    def _typical_niche_variance(self, clim):
        """Median per-axis niche variance of species with a large range."""
        n = self.P.sum(dim=1)
        big = n >= self.s["niche_prior_min_locations"]
        if int(big.sum()) < 10:  # tiny data sets: relax the threshold
            big = n >= 3
        if int(big.sum()) == 0:
            return self.g_var.clone()
        rows, nb = self.P[big], n[big].unsqueeze(1)
        mean = (rows @ clim) / nb
        var = ((rows @ clim.pow(2)) / nb - mean.pow(2)).clamp(min=0)
        return var.median(dim=0, keepdim=True).values.clamp(min=1e-6)

    def range_mask(self, sp, co, loo=True):
        """(b, N) copy of the range rows, target left out if ``loo``."""
        mask = self.P[sp].clone()
        if loo:
            mask[torch.arange(len(co), device=mask.device), co] = 0.0
        return mask

    def thin(self, mask):
        """Drop a random share of range locations (training augmentation).

        A share ``thin_prob`` of the rows keeps each location with a
        probability drawn from [thin_keep_min, 1]; a non-empty range keeps
        at least one location.
        """
        prob, keep_min = self.s["thin_prob"], self.s["thin_keep_min"]
        if prob <= 0:
            return mask
        b, dev = mask.shape[0], mask.device
        applied = torch.rand(b, 1, device=dev) < prob
        frac = keep_min + (1.0 - keep_min) * torch.rand(b, 1, device=dev)
        r = torch.rand_like(mask)
        out = mask * ((r < frac) | ~applied).float()
        lost = (out.sum(dim=1) == 0) & (mask.sum(dim=1) > 0)
        if bool(lost.any()):
            rows = lost.nonzero(as_tuple=True)[0]
            cols = ((r[rows] + 1e-6) * mask[rows]).argmax(dim=1)
            out[rows, cols] = 1.0
        return out

    def niche(self, sp, co, loo=True, mask=None):
        """Realised climate niche (mean, SD) over the range, shrunk.

        SD^2 = (SS + k * typical variance) / (n - 1 + k); an empty range
        gets the global mean and spread (see the markdown above).
        """
        if mask is None:
            mask = self.range_mask(sp, co, loo)
        clim = self.s["co_niche"]
        n = mask.sum(dim=1, keepdim=True)
        s, q = mask @ clim, mask @ clim.pow(2)
        has = n > 0.5
        mean = torch.where(has, s / n.clamp(min=1), self.g_mean)
        ss = (q - n * mean.pow(2)).clamp(min=0)
        k = self.s["niche_prior_strength"]
        var = torch.where(has, (ss + k * self.prior_var)
                          / ((n - 1).clamp(min=0) + k), self.g_var)
        return mean, var.sqrt().clamp(min=self.s["niche_std_floor"])

    def koppen(self, sp, co, loo=True, mask=None):
        """[profile overlap, class coverage, data available], (b, 3).

        overlap  = sum over classes of min(range profile, target share)
        coverage = target area share in classes seen anywhere in the range
        Range locations without Koppen-Geiger data are left out of the
        profile; without data on either side all three are 0.
        """
        if mask is None:
            mask = self.range_mask(sp, co, loo)
        kg = self.s["co_koppen"]
        avail = self.s["co_koppen_available"].float()
        tgt = kg[co]
        n_kg = mask @ avail
        profile = (mask @ kg) / n_kg.clamp(min=1).unsqueeze(1)
        seen = ((mask @ (kg > 0).float()) > 0.5).float()
        has = ((n_kg > 0.5) & (avail[co] > 0.5)).float()
        overlap = torch.minimum(profile, tgt).sum(dim=1) * has
        coverage = (tgt * seen).sum(dim=1) * has
        return torch.stack([overlap, coverage, has], dim=1)

    def landcover(self, sp, co, loo=True, mask=None):
        """[profile overlap, human-modified difference, data available],
        (b, 3).

        The land-cover profile of a species is the mean land-cover share
        over its range locations (target left out, locations without
        land-cover data left out), built like the Koppen-Geiger profile.

        overlap     = sum over classes of min(range profile, target share)
        human diff  = (cropland + urban share of the target)
                      - (cropland + urban share of the range profile),
                      in [-1, 1]: > 0 when the target is more
                      human-modified than where the species is known
        available   = 1 when both sides have land-cover data
        Without data on either side all three are 0.
        """
        if mask is None:
            mask = self.range_mask(sp, co, loo)
        lc = self.s["co_landcover"]
        avail = self.s["co_landcover_available"].float()
        human = self.s["co_landcover_human"].float()
        tgt = lc[co]
        n_lc = mask @ avail
        profile = (mask @ lc) / n_lc.clamp(min=1).unsqueeze(1)
        has = ((n_lc > 0.5) & (avail[co] > 0.5)).float()
        overlap = torch.minimum(profile, tgt).sum(dim=1) * has
        human_diff = (tgt @ human - profile @ human) * has
        return torch.stack([overlap, human_diff, has], dim=1)

    def proximity(self, sp, co, loo=True, mask=None):
        """[closeness of nearest range location, log #range locations
        within the radius (scaled), share of range in the same region,
        log range size (scaled)], (b, 4).

        With ``biota_sim`` in the static inputs two more columns follow:
        the mean and the largest similarity between the native biota of
        the target and that of the range locations (b, 6). The range has
        the target left out, like every other range feature.
        """
        if mask is None:
            mask = self.range_mask(sp, co, loo)
        d = self.s["dist_km"][co]
        nearest = torch.where(mask > 0, d, torch.full_like(d, float("inf")))
        closeness = torch.exp(-nearest.amin(dim=1)
                              / self.s["proximity_scale_km"])
        near = (mask * (d <= self.s["neighbour_radius_km"]).float()).sum(1)
        size = mask.sum(dim=1)
        same = ((mask * self.s["same_region"][co].float()).sum(1)
                / size.clamp(min=1))
        scale = math.log1p(self.s["n_locations"])
        cols = [closeness, torch.log1p(near) / scale, same,
                torch.log1p(size) / scale]
        if "biota_sim" in self.s:
            sim = mask * self.s["biota_sim"][co]
            cols += [sim.sum(dim=1) / size.clamp(min=1), sim.amax(dim=1)]
        return torch.stack(cols, dim=1)

    def trade(self, sp, co, loo=True, mask=None):
        """Import strength of the target, trade routed into the target from
        the range, and exporter strength of the range per aggregation."""
        if mask is None:
            mask = self.range_mask(sp, co, loo)
        n_src = mask.sum(dim=1, keepdim=True).clamp(min=1)
        to_dest = self.s["trade"][:, :, co].permute(2, 0, 1)  # (b, C, N)
        export = (to_dest * mask.unsqueeze(1)).sum(dim=2) / n_src
        exporter = self.s["co_export"]
        cols = []
        for agg in self.src_aggs:
            if agg == "mean":
                cols.append((mask @ exporter) / n_src)
            elif agg == "max":
                cols.append((mask.unsqueeze(2) * exporter.unsqueeze(0))
                            .amax(dim=1))
            else:
                raise ValueError(f"Unknown exporter-strength agg: {agg}")
        src = (torch.cat(cols, dim=1) if cols
               else mask.new_zeros(len(sp), 0))
        return self.s["co_import"][co], export, src

    def biotic(self, sp, co, neutral=False):
        """[pos. opportunity, neg. opportunity, has pos, has neg,
        log #pos, log #neg], (b, 6). Opportunities are shrunk (Step 5)."""
        opp = torch.stack([self.s["pos_opp"][sp, co],
                           self.s["neg_opp"][sp, co]], dim=1)
        species_part = (self.bio_neutral if neutral
                        else self.s["sp_bio_static"])[sp]
        return torch.cat([opp, species_part], dim=1)

    def raw_opportunity(self, sign, sp, co):
        """Observed (unshrunk) partner share, for the exports."""
        shrunk = self.s[f"{sign}_opp"][sp, co]
        n = self.s[f"n_{sign}"][sp]
        k = self.s["biotic_prior_strength"]
        prior = self.s[f"{sign}_prior"][co]
        raw = ((n + k) * shrunk - k * prior) / n.clamp(min=1)
        return torch.where(n > 0, raw, torch.zeros_like(raw)).clamp(0, 1)

    @torch.no_grad()
    def build(self, sp, co, loo=True, neutral=False, thin=False):
        """All leaves except ``sp_emb`` for index tensors ``sp``, ``co``.

        ``neutral``: effort-neutral species part of the biotic leaf.
        ``thin``: range-thinning augmentation (training pairs only).
        """
        if len(sp) == 0:
            raise ValueError("build() called with no pairs")
        parts = defaultdict(list)
        for i in range(0, len(sp), self.chunk):
            s, c = sp[i:i + self.chunk], co[i:i + self.chunk]
            mask = self.range_mask(s, c, loo)
            if thin:
                mask = self.thin(mask)
            mean, std = self.niche(s, c, mask=mask)
            imp, exp, src = self.trade(s, c, mask=mask)
            values = {
                "co_latent": self.s["co_latent"][c],
                "niche_mean": mean, "niche_std": std,
                "target_climate": self.s["co_niche"][c],
                "koppen": self.koppen(s, c, mask=mask),
                "proximity": self.proximity(s, c, mask=mask),
                "context": self.s["co_context"][c],
                "trade_import": imp, "trade_export": exp,
                "trade_source": src,
                "biotic": self.biotic(s, c, neutral),
            }
            if "co_graph" in self.s:
                values["co_graph"] = self.s["co_graph"][c]
            if "co_landcover" in self.s:
                values["landcover"] = self.landcover(s, c, mask=mask)
            if "sp_pathway_prior" in self.s:  # fixed, never explained
                values["trade_prior"] = self.s["sp_pathway_prior"][s]
            for key, value in values.items():
                parts[key].append(value)
        return {k: torch.cat(v) for k, v in parts.items()}

    @torch.no_grad()
    def describe(self, sp, co):
        """Readable raw values per pair (for the export, not the model)."""
        mask = self.range_mask(sp, co, loo=True)
        mean, std = self.niche(sp, co, mask=mask)
        _, mdist = InvasionRiskModel.niche_distance(
            mean, std, self.s["co_niche"][co])
        d = self.s["dist_km"][co]
        nearest = torch.where(mask > 0, d, torch.full_like(d, float("inf")))
        nearest_km, nearest_idx = nearest.min(dim=1)
        # row of the nearest range location; -1 for an empty range
        nearest_idx = torch.where(torch.isinf(nearest_km),
                                  torch.full_like(nearest_idx, -1),
                                  nearest_idx)
        out = {
            "feat_mahalanobis_distance": mdist.squeeze(1),
            "feat_koppen_overlap": self.koppen(sp, co, mask=mask)[:, 0],
            "feat_nearest_range_km": nearest_km,
            "feat_nearest_range_idx": nearest_idx,
            "feat_n_range_locations": mask.sum(dim=1),
            "feat_biotic_opp_positive": self.raw_opportunity("pos", sp, co),
            "feat_biotic_opp_negative": self.raw_opportunity("neg", sp, co),
        }
        if "co_landcover" in self.s:
            lc = self.landcover(sp, co, mask=mask)
            has = lc[:, 2] > 0.5
            nan = torch.full_like(lc[:, 0], float("nan"))
            out["feat_landcover_overlap"] = torch.where(has, lc[:, 0], nan)
            out["feat_landcover_human_diff"] = torch.where(has, lc[:, 1],
                                                           nan)
        return out


def with_embedding(x, sp, sp_emb):
    """Add the species embedding rows of ``sp`` to a dict of leaves."""
    return {**x, "sp_emb": sp_emb[sp]}


def take(x, idx):
    """Index every leaf of a dict with the same row index."""
    return {k: v[idx] for k, v in x.items()}


@torch.no_grad()
def score_pairs(model, builder, sp, co, sp_emb, neutral=True, chunk=16384):
    """Logits and climate suitability for many pairs, chunked, eval mode.

    ``neutral=True`` is the scan mode (effort-neutral biotic part); use
    the matching ``sp_emb`` (from the effort-neutral node features).
    """
    model.eval()
    logits, gates = [], []
    for i in range(0, len(sp), chunk):
        s, c = sp[i:i + chunk], co[i:i + chunk]
        lg, g = model(with_embedding(builder.build(s, c, neutral=neutral),
                                     s, sp_emb))
        logits.append(lg)
        gates.append(g)
    return torch.cat(logits), torch.cat(gates)


@torch.no_grad()
def ensemble_logits(members, builder, sp, co, raw=False, chunk=16384):
    """Mean logit over the ensemble members, chunked, eval mode.

    Each member is a dict with ``model``, ``sp_emb`` (scan mode) and
    ``sp_emb_raw`` (actual effort features). ``raw=True`` scores with the
    actual effort features (only meaningful with "neutralize").
    """
    key = "sp_emb_raw" if raw else "sp_emb"
    out = []
    for i in range(0, len(sp), chunk):
        s, c = sp[i:i + chunk], co[i:i + chunk]
        leaves = builder.build(s, c, neutral=not raw)
        total = 0.0
        for m in members:
            m["model"].eval()
            total = total + m["model"](with_embedding(leaves, s,
                                                      m[key]))[0]
        out.append(total / len(members))
    return torch.cat(out)


# ======================================================================
# 1b. Positive-unlabeled loss and self-supervised pre-training
# ======================================================================
def pu_risk(logits, is_pos, weight, prior, region, neg_ratio=1.0):
    """Non-negative positive-unlabeled risk with a class prior per region.

    The pairs sampled as "negatives" are unlabeled: a share ``prior`` of
    them are invasions that have not happened or not been recorded yet.
    Treating them all as negatives teaches the model to score such pairs
    low. The PU risk (du Plessis et al. 2015; non-negative form of Kiryo
    et al. 2017) removes the expected contribution of those hidden
    positives from the loss of the unlabeled pairs, per region::

        negatives_r = max(0, (mean_u[l-] - prior_r * mean_p[l-])
                             / (1 - prior_r))
        risk = (mean_p[l+] + neg_ratio * sum_r share_r * negatives_r)
               / (1 + neg_ratio)

    with l+ / l- the logistic loss of calling a pair positive / negative,
    mean_p over the (weighted) positives of the region, mean_u over its
    unlabeled pairs and share_r the region's share of the unlabeled
    pairs. Positives keep their full weight, so with ``prior`` = 0 this
    is the usual weighted cross-entropy without label smoothing. A
    region without positives in the batch uses the batch-wide mean_p.

    .. warning:: With the logistic loss this risk has no upper limit on
       the logits. The term ``- prior_r * mean_p[l-]`` grows with the
       logits of the positives, so the optimiser keeps raising them, and
       where the floor at zero is reached the unlabeled pairs of that
       region get no gradient at all. The ranking metrics do not show
       it, but the sigmoid of the logits ends up at 1.0 for the whole
       top of a list. ``LOSS = "bce"`` in notebook 05 (label smoothing
       bounds the logits) does not have this problem and is the
       recommended setting. Lists of a model trained with this loss are
       ranked on the logit and need the score calibration.

    Parameters
    ----------
    logits : torch.Tensor, shape (b,)
    is_pos : torch.BoolTensor, shape (b,)
        True for labelled positives, False for unlabeled pairs.
    weight : torch.Tensor, shape (b,)
        Pair weights (used for the positives).
    prior : torch.Tensor, shape (n_regions,)
        Assumed share of hidden positives among the unlabeled pairs of
        each region, in [0, 1).
    region : torch.LongTensor, shape (b,)
        Region index of each pair's location.
    neg_ratio : float
        Weight of the negative part relative to the positive part
        (the number of unlabeled pairs per positive).
    """
    loss_pos = F.softplus(-logits)
    loss_neg = F.softplus(logits)
    unl = ~is_pos
    if not bool(is_pos.any()) or not bool(unl.any()):
        loss = torch.where(is_pos, loss_pos, loss_neg)
        return (loss * weight).sum() / weight.sum()
    w_pos = weight[is_pos]
    pos_term = (w_pos * loss_pos[is_pos]).sum() / w_pos.sum()
    zeros = logits.new_zeros(len(prior))
    w_region = zeros.index_add(0, region[is_pos], w_pos)
    pos_as_neg = zeros.index_add(0, region[is_pos],
                                 w_pos * loss_neg[is_pos])
    batch_mean = (w_pos * loss_neg[is_pos]).sum() / w_pos.sum()
    pos_as_neg = torch.where(w_region > 0,
                             pos_as_neg / w_region.clamp(min=1e-12),
                             batch_mean)
    n_unl = zeros.index_add(0, region[unl], torch.ones_like(loss_neg[unl]))
    unl_mean = (zeros.index_add(0, region[unl], loss_neg[unl])
                / n_unl.clamp(min=1))
    negatives = ((unl_mean - prior * pos_as_neg) / (1 - prior)).clamp(min=0)
    neg_term = (n_unl / n_unl.sum() * negatives).sum()
    return (pos_term + neg_ratio * neg_term) / (1 + neg_ratio)


def pretrain_on_links(encoder, x_dict, edge_index_dict, edge_weight_dict=None,
                      epochs=30, lr=1e-3, holdout=0.15, max_edges=200_000,
                      seed=0, verbose=True):
    """Self-supervised pre-training of the graph encoder on GloBI links.

    Each epoch a share ``holdout`` of the species-species interactions is
    hidden from the graph, and the encoder is trained to tell the hidden
    interactions from false ones (a relation-specific product of the two
    species embeddings). The encoder thus learns which kinds of species
    interact before it sees a single invasion record. No invasion label
    is used, so nothing leaks into the later cross-validation.

    Two details keep the task honest:

    * An interaction is hidden in **both directions and in every
      relation** at once (the graph stores reversed copies, e.g. a
      resource edge also as an enemy edge), otherwise the copy would give
      the answer away.
    * False partners are the true partners of other hidden interactions,
      shuffled, so a species cannot be recognised as a partner merely
      because it has many records (which is documentation effort).

    Parameters
    ----------
    encoder : RelationalEcologicalGNN
        Trained in place.
    x_dict, edge_index_dict : dict
        Node features and edges, on the encoder's device.
    edge_weight_dict : dict, optional
        Edge weights per edge type.
    epochs, lr : int, float
    holdout : float
        Share of interactions hidden per epoch.
    max_edges : int
        Hidden edges scored per relation and epoch (memory bound).
    seed : int
    verbose : bool

    Returns
    -------
    list of dict
        ``epoch`` and ``loss`` per epoch (empty if there is nothing to
        pre-train on).
    """
    relations = [et for et in edge_index_dict
                 if et[0] == "species" and et[2] == "species"
                 and not et[1].startswith(TAXONOMY_PREFIXES)]
    if epochs <= 0 or not relations:
        return []
    weights = edge_weight_dict or {}
    device = next(encoder.parameters()).device
    n_species = x_dict["species"].shape[0]
    dim = encoder.sp_projector.out_features
    relation_vec = nn.Parameter(torch.ones(len(relations), dim,
                                           device=device))
    optimizer = torch.optim.Adam(list(encoder.parameters()) + [relation_vec],
                                 lr=lr)
    gen = torch.Generator().manual_seed(seed)
    prime = 2147483647
    history = []
    for epoch in range(1, epochs + 1):
        encoder.train()
        # one random number per unordered species pair, shared by all
        # relations and both directions
        a, b = (int(v) for v in torch.randint(1, prime, (2,), generator=gen))
        message_edges, message_weights, hidden = {}, {}, []
        for et, ei in edge_index_dict.items():
            w = weights.get(et)
            if et not in relations:
                message_edges[et] = ei
                if w is not None:
                    message_weights[et] = w
                continue
            lo, hi = torch.minimum(ei[0], ei[1]), torch.maximum(ei[0], ei[1])
            pair = (lo * n_species + hi) % prime
            hide = ((pair * a + b) % prime).float() / prime < holdout
            message_edges[et] = ei[:, ~hide]
            if w is not None:
                message_weights[et] = w[~hide]
            held = ei[:, hide]
            if held.shape[1] > max_edges:
                pick = torch.randperm(held.shape[1], generator=gen)[:max_edges]
                held = held[:, pick.to(device)]
            hidden.append((relations.index(et), held))
        optimizer.zero_grad()
        emb = encoder(x_dict, message_edges, message_weights)["species"]
        loss, n_terms = 0.0, 0
        for rel, held in hidden:
            if held.shape[1] < 2:
                continue
            src, dst = held[0], held[1]
            fake = dst[torch.randperm(len(dst), generator=gen).to(device)]
            left = emb[src] * relation_vec[rel]
            loss = (loss + F.softplus(-(left * emb[dst]).sum(dim=-1)).mean()
                    + F.softplus((left * emb[fake]).sum(dim=-1)).mean())
            n_terms += 1
        if n_terms == 0:
            break
        loss = loss / n_terms
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=5.0)
        optimizer.step()
        history.append({"epoch": epoch, "loss": float(loss)})
        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            print(f"   pre-training epoch {epoch:3d} | link loss "
                  f"{float(loss):.4f} (chance = {2 * math.log(2):.3f})")
    encoder.eval()
    return history


# ======================================================================
# 2. Scanner: ranking, uncertainty, contributions, GNN saliency
# ======================================================================
WINDOW_LABELS = {"full": "1995-2024", "recent": "2015-2024"}
AGG_LABELS = {"mean": "mean", "max": "strongest"}
SCAN_INFO_COLUMNS = ["gbif_id", "taxon_name", "group", "pathway_profile",
                     "kingdom", "phylum",
                     "class", "order", "family",
                     "n_alien_locations", "n_native_locations",
                     "data_support", "data_support_class",
                     "n_range_locations", "n_partners", "n_pos_partners",
                     "n_neg_partners", "native_range_known",
                     "gbif_fetch_failed"]


def channel_label(name):
    """'plants_for_planting__recent' -> 'plants for planting (2015-2024)'."""
    base, _, window = name.partition("__")
    return f"{base.replace('_', ' ')} ({WINDOW_LABELS.get(window, window)})"


def leaf_feature_table(meta):
    """One row per explained input element: leaf, index, block, label, key.

    A missing ``index`` (NaN) means the leaf is summed into one
    contribution.
    """
    rows = []

    def add(leaf, items, block):
        for i, (name, key) in enumerate(items):
            rows.append((leaf, i, block, name, key))

    niche = meta["niche_cols"]
    add("target_climate", [(f"target: {pretty_feature(c)}",
                            f"attr_climate_target_{c}") for c in niche],
        "climate")
    add("niche_mean", [(f"species niche (mean): {pretty_feature(c)}",
                        f"attr_climate_niche_mean_{c}") for c in niche],
        "climate")
    add("niche_std", [(f"species niche (spread): {pretty_feature(c)}",
                       f"attr_climate_niche_std_{c}") for c in niche],
        "climate")
    add("koppen", [("Koppen-Geiger profile overlap", "attr_koppen_overlap"),
                   ("Koppen-Geiger class coverage", "attr_koppen_coverage"),
                   ("Koppen-Geiger data available",
                    "attr_koppen_available")], "climate")
    if meta.get("landcover"):
        add("landcover", [
            ("land-cover profile overlap (range vs target)",
             "attr_landcover_overlap"),
            ("target more human-modified than range (cropland + urban)",
             "attr_landcover_human_diff"),
            ("land-cover data available", "attr_landcover_available")],
            "habitat")
    radius = int(meta.get("neighbour_radius_km", 1000))
    add("proximity", [
        ("closeness of nearest established range",
         "attr_proximity_nearest_range"),
        (f"range locations within {radius} km",
         "attr_proximity_n_range_neighbours"),
        ("share of range in the same region",
         "attr_proximity_same_region_share"),
        ("size of the known range", "attr_proximity_range_size")]
        + ([("native biota of the range resembles the target (mean)",
             "attr_proximity_biota_similarity_mean"),
            ("native biota of the range resembles the target (closest)",
             "attr_proximity_biota_similarity_max")]
           if meta.get("location_graph") else []),
        "spread")
    add("context", [(pretty_feature(c), f"attr_context_{c}")
                    for c in meta["context_cols"]], "location")
    chans = meta["trade_channel_names"]
    add("trade_import", [(f"import: {channel_label(c)}",
                          f"attr_trade_import_{c}") for c in chans], "trade")
    add("trade_export", [(f"routed from range: {channel_label(c)}",
                          f"attr_trade_export_{c}") for c in chans], "trade")
    add("trade_source", [
        (f"range exporter strength ({AGG_LABELS.get(a, a)}): "
         f"{channel_label(c)}", f"attr_trade_source_{a}_{c}")
        for a in meta["src_aggs"] for c in chans], "trade")
    add("biotic", [
        ("helpful partners present", "attr_biotic_opp_positive"),
        ("harmful partners present", "attr_biotic_opp_negative"),
        ("has known helpful partners", "attr_biotic_has_positive_partners"),
        ("has known harmful partners", "attr_biotic_has_negative_partners"),
        ("number of helpful partners", "attr_biotic_n_positive_partners"),
        ("number of harmful partners", "attr_biotic_n_negative_partners")],
        "biotic")
    rows.append(("sp_emb", None, "relational", "species graph embedding",
                 "attr_relational_ecology_species_gnn"))
    rows.append(("co_latent", None, "relational",
                 "location latent profile",
                 "attr_relational_ecology_country_latent"))
    if meta.get("location_graph"):
        rows.append(("co_graph", None, "relational",
                     "profile of connected locations (trade, distance, "
                     "native biota)",
                     "attr_relational_ecology_location_graph"))
    return pd.DataFrame(rows, columns=["leaf", "index", "block", "name",
                                       "feature_key"])


class Scanner:
    """Score, explain and map an ensemble (live or re-loaded).

    ``members``: list of dicts with ``model``, ``encoder``, ``sp_emb``
    (scan mode), ``sp_emb_raw`` (actual effort features) and
    ``baseline`` (Integrated-Gradients baseline leaves).

    ``score_calibration`` (``slope``, ``intercept``; see
    :func:`fit_score_calibration`) turns logits into the 0-1 scores of
    the exports. Default: ``meta["score_calibration"]`` if the
    checkpoint has one, else the identity. Ranking always uses the
    logit, so the calibration never changes the order of a list.
    """

    def __init__(self, members, builder, exclude_mask, eligible_mask,
                 meta, x_dict=None, edge_index_dict=None, n_mc_samples=30,
                 n_ig_steps=50, saliency_top_k=15, gbif_sleep_s=0.2,
                 score_calibration=None):
        self.n_mc_samples = int(n_mc_samples)
        self.n_ig_steps = int(n_ig_steps)
        self.saliency_top_k = int(saliency_top_k)
        self.gbif_sleep_s = float(gbif_sleep_s)
        self.members = members
        for m in members:
            m["model"].eval()
            if m.get("encoder") is not None:
                m["encoder"].eval()
        self.builder = builder
        self.exclude = exclude_mask
        self.eligible = eligible_mask
        self.meta = meta
        self.x_dict = x_dict
        self.edges = edge_index_dict
        self.device = members[0]["sp_emb"].device
        self.co_to_idx = {c: i for i, c in
                          enumerate(meta["all_country_names"])}
        # group labels recomputed: older checkpoints call fishes
        # "invertebrate" (see frontend_group)
        self.info = relabel_groups(
            meta["species_info"].reset_index(drop=True))
        self.features = leaf_feature_table(meta)
        self.correct_effort = meta.get("effort_correction") == "neutralize"
        self.calibration = dict(score_calibration
                                or meta.get("score_calibration")
                                or IDENTITY_CALIBRATION)
        self._in_csr = None
        # None: subgraph saliency not yet checked against the full graph
        self._subgraph_ok = None

    # ------------------------------------------------------------ scoring
    def location_index(self, location):
        """Row number of a SInAS location name."""
        if location not in self.co_to_idx:
            raise ValueError(f"Unknown location: {location!r}")
        return self.co_to_idx[location]

    def rank(self, location):
        """All candidates of a location, sorted by the ensemble logit.

        Returns
        -------
        pandas.DataFrame
            One row per candidate, best first: ``sp_idx``;
            ``score_logit`` (mean logit of the members, scan mode; the
            ranking key); ``score_logit_effort_raw`` (the same with the
            actual effort features); ``score_deterministic`` and
            ``score_effort_raw`` (their calibrated 0-1 scores);
            ``rank_all_candidates`` and ``rank_effort_raw`` (position
            among all candidates in scan mode / with the actual effort
            features).
        """
        c = self.location_index(location)
        cand = (self.eligible & ~self.exclude[:, c]).nonzero(as_tuple=True)[0]
        if len(cand) == 0:
            raise ValueError(f"No candidates for {location}.")
        co = torch.full_like(cand, c)
        logits = ensemble_logits(self.members, self.builder, cand,
                                 co).double().cpu().numpy()
        raw = (ensemble_logits(self.members, self.builder, cand, co,
                               raw=True).double().cpu().numpy()
               if self.correct_effort else logits)
        n = len(logits)
        rank_raw = np.empty(n, dtype=np.int64)
        rank_raw[np.argsort(-raw, kind="stable")] = np.arange(1, n + 1)
        out = pd.DataFrame({
            "sp_idx": cand.cpu().numpy(),
            "score_logit": logits,
            "score_logit_effort_raw": raw,
            "score_deterministic": calibrated_probability(
                logits, self.calibration),
            "score_effort_raw": calibrated_probability(raw,
                                                       self.calibration),
            "rank_effort_raw": rank_raw})
        # Sorted on the logit, not on the 0-1 score: scores can be equal
        # where logits still differ.
        out = out.sort_values("score_logit", ascending=False, kind="stable",
                              ignore_index=True)
        out["rank_all_candidates"] = np.arange(1, n + 1)
        return out

    @torch.no_grad()
    def mc_dropout_logits(self, sp, co, n_samples=None):
        """Logits of MC-dropout passes in every member.

        Returns a float64 numpy array of shape (members, passes, pairs).
        ``n_samples`` defaults to the scanner's ``n_mc_samples``.
        """
        n_samples = n_samples or self.n_mc_samples
        leaves = self.builder.build(sp, co, neutral=True)
        per_member = []
        for m in self.members:
            model = m["model"]
            model.eval()
            dropouts = [d for d in model.modules()
                        if isinstance(d, nn.Dropout)]
            for d in dropouts:
                d.train()
            x = with_embedding(leaves, sp, m["sp_emb"])
            per_member.append(torch.stack(
                [model(x)[0] for _ in range(n_samples)]))
            for d in dropouts:
                d.eval()
        return torch.stack(per_member).double().cpu().numpy()

    @staticmethod
    def _spread(values):
        """(total SD, SD between member means) of (members, passes, pairs)."""
        flat = values.reshape(-1, values.shape[-1])
        sd = (flat.std(axis=0, ddof=1) if flat.shape[0] > 1
              else np.zeros(flat.shape[1]))
        between = (values.mean(axis=1).std(axis=0, ddof=1)
                   if values.shape[0] > 1 else np.zeros(flat.shape[1]))
        return sd, between

    def mc_dropout(self, sp, co, n_samples=None):
        """MC dropout in every member, on the calibrated 0-1 score.

        Returns (mean, total SD, SE, SD between member means) as numpy
        arrays. ``n_samples`` defaults to the scanner's ``n_mc_samples``.
        """
        probs = calibrated_probability(
            self.mc_dropout_logits(sp, co, n_samples), self.calibration)
        sd, between = self._spread(probs)
        n_passes = probs.shape[0] * probs.shape[1]
        return (probs.reshape(n_passes, -1).mean(axis=0), sd,
                sd / math.sqrt(n_passes), between)

    # ------------------------------------------------- feature contributions
    def explain(self, sp_i, co_i, n_steps=None):
        """Integrated Gradients averaged over the members.

        Returns (DataFrame, summary dict). The averaged contributions add
        up to mean logit(pair) - mean logit(baseline) over the members.
        ``n_steps`` defaults to the scanner's ``n_ig_steps``.
        """
        n_steps = n_steps or self.n_ig_steps
        sp = torch.tensor([sp_i], device=self.device)
        co = torch.tensor([co_i], device=self.device)
        leaves = self.builder.build(sp, co, neutral=True)
        alphas = torch.linspace(1.0 / n_steps, 1.0, n_steps,
                                device=self.device).unsqueeze(1)
        names = [k for k in LEAF_NAMES if k in self.members[0]["baseline"]]
        attr = {k: 0.0 for k in names}
        logit_sum, base_sum = 0.0, 0.0
        for m in self.members:
            model, base = m["model"], m["baseline"]
            model.eval()
            actual = with_embedding(leaves, sp, m["sp_emb"])
            # leaves that are not explained (the pathway prior) stay at
            # the pair's own value along the whole path and in the
            # baseline, so they carry no contribution
            fixed = {k: v for k, v in actual.items() if k not in names}
            base = {**base, **fixed}
            path = {k: (base[k] + alphas * (actual[k] - base[k])
                        ).requires_grad_(True) for k in names}
            path.update({k: v.expand(n_steps, -1) for k, v in fixed.items()})
            logits, _ = model(path, detach_gate=False)
            grads = torch.autograd.grad(logits.sum(),
                                        [path[k] for k in names],
                                        allow_unused=True)
            for k, g in zip(names, grads):
                g = torch.zeros_like(path[k]) if g is None else g
                attr[k] = attr[k] + (g.mean(dim=0)
                                     * (actual[k][0] - base[k][0])).detach()
            with torch.no_grad():
                logit_sum += float(model(actual, detach_gate=False)[0])
                base_sum += float(model(base, detach_gate=False)[0])
        n = len(self.members)
        attr = {k: (v / n).cpu().numpy() for k, v in attr.items()}
        logit, base_logit = logit_sum / n, base_sum / n
        values = [0.0 if leaf not in attr
                  else float(attr[leaf].sum()) if pd.isna(idx)
                  else float(attr[leaf][int(idx)])
                  for leaf, idx in zip(self.features["leaf"],
                                       self.features["index"])]
        table = self.features.assign(value=values)
        summary = {"probability": float(calibrated_probability(
                       logit, self.calibration)),
                   "baseline_probability": float(calibrated_probability(
                       base_logit, self.calibration)),
                   "ig_completeness_gap": (logit - base_logit) - sum(values)}
        return table, summary

    # ------------------------------------------------------- GNN saliency
    def _edge_csr(self):
        """Edges of every type sorted by destination node (built once).

        Returns ``{edge type: (dst, src, edge position)}``, numpy arrays
        sorted by ``dst``; ``edge position`` is the column of the edge in
        ``self.edges[edge type]``.
        """
        if self._in_csr is None:
            self._in_csr = {}
            for et, ei in self.edges.items():
                dst = ei[1].cpu().numpy()
                order = np.argsort(dst, kind="stable")
                self._in_csr[et] = (dst[order], ei[0].cpu().numpy()[order],
                                    order)
        return self._in_csr

    def _in_neighbours(self, node_type, idx):
        """[(src_type, src_idx, relation)] of edges ending in a node."""
        out = []
        for (st, rel, dt), (dst, src, _) in self._edge_csr().items():
            if dt != node_type:
                continue
            lo, hi = np.searchsorted(dst, [idx, idx + 1])
            out += [(st, int(s), rel) for s in src[lo:hi]]
        return out

    def node_name(self, node_type, idx):
        """Readable name of a graph node."""
        gid = int(self.meta["graph_ids"][node_type][idx])
        if node_type == "species":
            return str(self.info.at[idx, "taxon_name"])
        name = self.meta["taxon_node_names"].get(gid)
        return f"{node_type} {name}" if name else f"{node_type} {gid}"

    @staticmethod
    def _ranges(lo, hi):
        """Concatenation of ``arange(lo[k], hi[k])`` over all k."""
        lens = hi - lo
        total = int(lens.sum())
        if total == 0:
            return np.empty(0, dtype=np.int64)
        offsets = np.cumsum(lens) - lens
        return np.repeat(lo - offsets, lens) + np.arange(total)

    def _edges_into(self, nodes):
        """Sorted-array positions of every edge that ends in ``nodes``.

        ``nodes``: {node type: sorted unique graph rows}. Returns
        {edge type: positions into the arrays of :meth:`_edge_csr`}, with
        an entry (possibly empty) for every edge type.
        """
        out = {}
        for et, (dst, _, _) in self._edge_csr().items():
            targets = nodes.get(et[2])
            if targets is None or not len(targets):
                out[et] = np.empty(0, dtype=np.int64)
                continue
            out[et] = self._ranges(np.searchsorted(dst, targets, "left"),
                                   np.searchsorted(dst, targets, "right"))
        return out

    def _subgraph(self, focal):
        """The part of the graph that the embeddings of ``focal`` use.

        The encoder has two message-passing layers, so the embedding of a
        species depends only on (a) its own input, (b) the layer-1 states
        of its in-neighbours, and (c) through those, the inputs of the
        in-neighbours of its in-neighbours. The subgraph therefore holds

        * the nodes N1 = focal species + their in-neighbours (all edge
          types, taxonomy included), and their in-neighbours (N2), and
        * **every** edge that ends in a node of N1.

        Every node of N1 then receives exactly the messages it receives
        in the full graph (attention softmax and means included), so its
        layer-1 state is exact, and so is the layer-2 state of each focal
        species. Nodes of N2 outside N1 get wrong layer-1 states, but
        these only reach nodes that are not focal. Every edge type is
        kept (empty if need be), because the encoder averages over all
        edge types that end in a node type, with or without edges at
        that node; every node type keeps at least one node.

        Returns
        -------
        (dict, dict, dict)
            ``nodes`` {type: sorted graph rows}, ``edges`` {edge type:
            LongTensor (2, E) in subgraph rows} and ``edge_pos`` {edge
            type: columns of these edges in ``self.edges``}.
        """
        csr = self._edge_csr()
        types = list(self.x_dict)
        focal = np.unique(np.asarray(focal, dtype=np.int64))
        hop1 = {t: [] for t in types}
        hop1["species"].append(focal)
        for et, sel in self._edges_into({"species": focal}).items():
            hop1[et[0]].append(csr[et][1][sel])
        n1 = {t: (np.unique(np.concatenate(v)) if v
                  else np.empty(0, dtype=np.int64))
              for t, v in hop1.items()}
        selected = self._edges_into(n1)
        hop2 = {t: [n1[t]] for t in types}
        for et, sel in selected.items():
            hop2[et[0]].append(csr[et][1][sel])
        nodes = {}
        for t in types:
            ids = np.unique(np.concatenate(hop2[t])).astype(np.int64)
            # a node type without nodes is padded with one unconnected
            # node: it changes no other node and keeps every layer working
            nodes[t] = ids if len(ids) else np.zeros(1, dtype=np.int64)
        edges, edge_pos = {}, {}
        for et, sel in selected.items():
            st, _, dt = et
            dst, src, pos = csr[et]
            local = np.stack([np.searchsorted(nodes[st], src[sel]),
                              np.searchsorted(nodes[dt], dst[sel])])
            edges[et] = torch.as_tensor(local, dtype=torch.long,
                                        device=self.device)
            edge_pos[et] = pos[sel]
        return nodes, edges, edge_pos

    def _subgraph_weights(self, encoder, edge_pos):
        """Edge weights of the subgraph edges, as the encoder would use.

        A weight vector that does not match its edge type in the full
        graph is ignored by the encoder (weight 1), so it is left out
        here too.
        """
        out = {}
        for et, pos in edge_pos.items():
            w = (encoder.edge_weight or {}).get(et)
            if w is not None and len(w) == self.edges[et].shape[1]:
                out[et] = w[torch.as_tensor(pos, dtype=torch.long,
                                            device=w.device)]
        return out

    def _subgraph_inputs(self, nodes):
        """(node features, node rows as tensors) of a subgraph."""
        ids = {t: torch.as_tensor(v, dtype=torch.long, device=self.device)
               for t, v in nodes.items()}
        return {t: self.x_dict[t][ids[t]] for t in nodes}, ids

    @torch.no_grad()
    def check_saliency_subgraph(self, sp_list):
        """Largest difference between subgraph and full-graph embeddings.

        Runs every member's encoder once on the full graph and once on
        the subgraph of ``sp_list`` (see :meth:`_subgraph`) and compares
        the embeddings of these species. Should be at the level of
        float rounding (about 1e-6).

        Returns
        -------
        float
            Largest absolute difference over members, species and
            embedding dimensions.
        """
        sp = torch.as_tensor(list(sp_list), dtype=torch.long,
                             device=self.device)
        nodes, edges, edge_pos = self._subgraph(sp_list)
        x_sub, ids = self._subgraph_inputs(nodes)
        local = torch.as_tensor(
            np.searchsorted(nodes["species"], np.asarray(sp_list)),
            dtype=torch.long, device=self.device)
        worst = 0.0
        no_edges = {et: e[:, :0] for et, e in edges.items()}
        for m in self.members:
            enc = m["encoder"]
            full = enc(self.x_dict, self.edges)["species"][sp]
            sub = enc(x_sub, edges, self._subgraph_weights(enc, edge_pos),
                      node_ids=ids)["species"][local]
            worst = max(worst, float((full - sub).abs().max()))
            # small subgraphs often have edge types without edges: make
            # sure the graph layers accept that (raises if not)
            enc(x_sub, no_edges, {}, node_ids=ids)
        return worst

    def gnn_saliency(self, location, sp_list, top_k=None, chunk=None,
                     progress=True, subgraph=True, subgraph_tol=1e-4):
        """Node saliency maps for several focal species of one location.

        Gradient x input through each member's GNN, averaged over the
        members. Returns (nodes DataFrame, edges DataFrame).

        By default each map is computed on the subgraph that the focal
        species' embedding depends on (:meth:`_subgraph`) instead of the
        whole graph: the result is the same, at a fraction of the cost.
        Before the first use the subgraph embeddings are compared once
        with the full-graph ones (:meth:`check_saliency_subgraph`); if
        they differ by more than ``subgraph_tol`` or the check fails,
        the full graph is used, with a warning.

        Parameters
        ----------
        location : str
            SInAS location name.
        sp_list : list of int
            Species rows of the focal species.
        top_k : int, optional
            Graph nodes kept per map (default: the scanner's
            ``saliency_top_k``).
        chunk : int, optional
            Focal species per forward pass. Default: 1 on subgraphs
            (each species gets its own, smallest subgraph), 5 on the full
            graph (one forward pass over the whole graph is shared).
        progress : bool
            Show a progress bar with one step per finished species (a
            species is finished when every ensemble member has been
            through it). The ETA uses the average rate since the start.
        subgraph : bool
            False: always use the full graph (the old, slow way).
        subgraph_tol : float
            Largest accepted difference in the check.
        """
        top_k = top_k or self.saliency_top_k
        if self.x_dict is None or any(m.get("encoder") is None
                                      for m in self.members):
            raise RuntimeError("This scanner has no GNN (graph not saved).")
        c = self.location_index(location)
        types = list(self.x_dict)
        focal_all = [int(s) for s in sp_list]
        n_mem = len(self.members)
        if subgraph and self._subgraph_ok is None and focal_all:
            try:
                diff = self.check_saliency_subgraph(focal_all[:5])
                self._subgraph_ok = diff <= subgraph_tol
                if self._subgraph_ok:
                    print(f"   GNN saliency on subgraphs: embeddings match "
                          f"the full graph (largest difference {diff:.1e})")
                else:
                    warnings.warn(
                        f"Subgraph embeddings differ from the full graph "
                        f"by {diff:.1e} (> {subgraph_tol:.0e}); the "
                        "saliency maps use the full graph (slow).")
            except Exception as err:  # e.g. an older torch_geometric
                self._subgraph_ok = False
                warnings.warn(f"Subgraph saliency failed ({err!r}); the "
                              "saliency maps use the full graph (slow).")
        use_sub = bool(subgraph and self._subgraph_ok)
        chunk = max(int(chunk or (1 if use_sub else 5)), 1)
        full_leaves = (None if use_sub else
                       {k: v.detach().clone().requires_grad_(True)
                        for k, v in self.x_dict.items()})
        acc = [dict() for _ in focal_all]  # per focal: (type, idx) -> sums
        bar = tqdm(total=len(focal_all), desc=f"GNN saliency {location}",
                   unit="species", leave=False, smoothing=0,
                   disable=not progress)
        for start in range(0, len(focal_all), chunk):
            part = focal_all[start:start + chunk]
            sp = torch.as_tensor(part, device=self.device)
            co = torch.full_like(sp, c)
            pair_leaves = self.builder.build(sp, co, neutral=True)
            if use_sub:
                nodes, sub_edges, edge_pos = self._subgraph(part)
                x_sub, ids = self._subgraph_inputs(nodes)
                leaves = {t: v.detach().clone().requires_grad_(True)
                          for t, v in x_sub.items()}
                local = torch.as_tensor(
                    np.searchsorted(nodes["species"], np.asarray(part)),
                    dtype=torch.long, device=self.device)
            else:
                nodes, leaves, local = None, full_leaves, sp
            size = (f"subgraph {len(nodes['species']):,} species"
                    if use_sub else "full graph")
            for m_i, m in enumerate(self.members):
                bar.set_postfix_str((f"model {m_i + 1}/{n_mem} | "
                                     if n_mem > 1 else "") + size,
                                    refresh=False)
                enc = m["encoder"]
                if use_sub:
                    emb = enc(leaves, sub_edges,
                              self._subgraph_weights(enc, edge_pos),
                              node_ids=ids)["species"]
                else:
                    emb = enc(leaves, self.edges)["species"]
                logits, _ = m["model"](with_embedding(pair_leaves, local,
                                                      emb))
                for j in range(len(part)):
                    # keep the graph until the last focal of the chunk
                    grads = torch.autograd.grad(
                        logits[j], [leaves[t] for t in types],
                        retain_graph=j < len(part) - 1, allow_unused=True)
                    for t, g in zip(types, grads):
                        if g is None:
                            continue
                        l2 = g.norm(dim=1)
                        contrib = (g * leaves[t]).sum(dim=1)
                        nz = (l2 > 0).nonzero(as_tuple=True)[0]
                        rows = (nz.tolist() if nodes is None else
                                nodes[t][nz.cpu().numpy()].tolist())
                        for i, cv, lv in zip(rows, contrib[nz].tolist(),
                                             l2[nz].tolist()):
                            entry = acc[start + j].setdefault((t, int(i)),
                                                              [0.0, 0.0])
                            entry[0] += cv
                            entry[1] += lv
                    if m_i == n_mem - 1:  # species done in every member
                        bar.update(1)
                del emb, logits
        bar.close()
        node_rows, edge_rows = [], []
        for j, focal in enumerate(focal_all):
            cands = [(t, i, v[0] / n_mem, v[1] / n_mem)
                     for (t, i), v in acc[j].items()]
            paths = self._paths(focal)
            total = sum(abs(cv) for _, _, cv, _ in cands) or 1.0
            cands.sort(key=lambda r: -abs(r[2]))
            keep = {("species", focal)}
            keep.update((t, i) for t, i, _, _ in cands[:top_k])
            for t, i, _, _ in cands[:top_k]:  # keep connectors of hop 2
                via = paths.get((t, i), {}).get("via")
                if via is not None:
                    keep.add(via)
            focal_id = int(self.meta["graph_ids"]["species"][focal])
            for rank_i, (t, i, cv, l2) in enumerate(cands, start=1):
                if (t, i) not in keep:
                    continue
                p = paths.get((t, i), {"hop": None, "path": ""})
                if (t, i) == ("species", focal):
                    p = {"hop": 0, "path": "focal species (own traits)"}
                node_rows.append({
                    "target_country": location, "gbif_id": focal_id,
                    "taxon_name": self.node_name("species", focal),
                    "node_type": t,
                    "node_gbif_id": int(self.meta["graph_ids"][t][i]),
                    "node_name": self.node_name(t, i),
                    "hop": p["hop"], "relation_path": p["path"],
                    "saliency_l2": l2, "contribution": cv,
                    "contribution_share": cv / total,
                    "saliency_rank": rank_i,
                    "in_top_k": rank_i <= top_k})
            for (t, i), p in paths.items():
                if (t, i) in keep and p.get("edge"):
                    (dt, di), rel = p["edge"]
                    if (dt, di) in keep:
                        edge_rows.append({
                            "target_country": location, "gbif_id": focal_id,
                            "src_type": t,
                            "src_gbif_id": int(self.meta["graph_ids"][t][i]),
                            "dst_type": dt,
                            "dst_gbif_id": int(self.meta["graph_ids"][dt][di]),
                            "relation": rel})
        return pd.DataFrame(node_rows), pd.DataFrame(edge_rows)

    def _paths(self, focal):
        """Shortest incoming path (<= 2 hops) from every node to ``focal``."""
        target = ("species", focal)
        name = self.node_name
        paths = {}
        for st, si, rel in self._in_neighbours("species", focal):
            if (st, si) != target and (st, si) not in paths:
                paths[(st, si)] = {
                    "hop": 1, "via": None, "edge": (target, rel),
                    "path": f"{name(st, si)} -{rel}-> focal"}
        for (mt, mi), p1 in list(paths.items()):
            rel1 = p1["edge"][1]
            for st, si, rel2 in self._in_neighbours(mt, mi):
                if (st, si) == target or (st, si) in paths:
                    continue
                paths[(st, si)] = {
                    "hop": 2, "via": (mt, mi), "edge": ((mt, mi), rel2),
                    "path": (f"{name(st, si)} -{rel2}-> {name(mt, mi)} "
                             f"-{rel1}-> focal")}
        return paths

    # ----------------------------------------------------------- full scan
    def scan(self, location, top_n=500, explain_n=100, saliency_n=25,
             gbif_code=None, checks=None):
        """Ranked list, contributions and saliency maps for one location.

        ``checks`` (a :class:`ChecklistChecks`) flags or drops candidates
        that are native or already on the GRIIS checklist *before* the
        list is cut to ``top_n``, so dropped species do not leave gaps.
        ``gbif_code`` (ISO-2) additionally drops candidates with live
        GBIF records in that country.

        The list is ordered by ``score_logit`` (the ensemble logit).
        ``probability`` is that logit after the score calibration;
        MC dropout only supplies the uncertainty columns.

        Returns a dict of DataFrames: scan, contributions, saliency_nodes,
        saliency_edges, and checks_dropped (candidates removed by the
        checks, with the reason).
        """
        c = self.location_index(location)
        ranked = self.rank(location)
        dropped = pd.DataFrame()
        if checks is not None:
            # distances for the "native nearby" columns, unless the
            # checks were given their own
            checks.attach_geography(
                self.builder.s["dist_km"],
                self.meta.get("neighbour_radius_km", 1000.0),
                self.builder.P)
            ranked, dropped = checks.apply(ranked, location, self.info,
                                           top_n)
        if gbif_code:
            ranked = verify_absent_in_gbif(ranked.head(top_n * 5), self.info,
                                           gbif_code, top_n,
                                           self.gbif_sleep_s)
            gone = ranked.attrs.get("removed")
            if gone is not None and len(gone):
                # listed with the other removed candidates, so the viewer
                # and checks_dropped_<loc>.csv show them
                gone = gone.assign(
                    target_country=location,
                    reason=np.where(gone["gbif_count_by_key"] > 0,
                                    f"GBIF records in {gbif_code}",
                                    f"GBIF records in {gbif_code} (found "
                                    "by name, not by the model's key)"))
                dropped = pd.concat([dropped, gone], ignore_index=True)
        check(len(ranked) > 0, f"No candidates left for {location} after "
                               "the checks.")
        ranked = ranked.head(top_n).reset_index(drop=True)
        check_cols = [col for col in ranked.columns if col in CHECK_COLUMNS]
        sp = torch.as_tensor(ranked["sp_idx"].values, device=self.device)
        co = torch.full_like(sp, c)
        mc_logits = self.mc_dropout_logits(sp, co)
        sd, between = self._spread(calibrated_probability(mc_logits,
                                                          self.calibration))
        sd_logit, _ = self._spread(mc_logits)
        n_passes = mc_logits.shape[0] * mc_logits.shape[1]
        described = {k: v.cpu().numpy() for k, v in
                     self.builder.describe(sp, co).items()}
        nearest_idx = described.pop("feat_nearest_range_idx").astype(np.int64)
        scan = pd.DataFrame({
            "sp_idx": ranked["sp_idx"].values,
            "probability": ranked["score_deterministic"].values,
            "uncertainty": sd, "uncertainty_se": sd / math.sqrt(n_passes),
            "uncertainty_ensemble": between,
            "score_logit": ranked["score_logit"].values,
            "uncertainty_logit": sd_logit,
            "score_deterministic": ranked["score_deterministic"].values,
            "score_effort_raw": ranked["score_effort_raw"].values,
            **described})
        scan["effort_shift"] = (scan["score_deterministic"]
                                - scan["score_effort_raw"])
        scan["effort_shift_logit"] = (
            ranked["score_logit"].values
            - ranked["score_logit_effort_raw"].values)
        # places gained by the effort correction among all candidates
        # (negative: documentation alone had ranked the species higher)
        scan["effort_rank_shift"] = (
            ranked["rank_effort_raw"].values
            - ranked["rank_all_candidates"].values)
        scan["rank_all_candidates"] = ranked["rank_all_candidates"].values
        # nearest range location: its name and what kind of record it is
        loc_names = np.asarray(list(self.meta["all_country_names"]) + [""],
                               dtype=object)
        scan["feat_nearest_range_location"] = loc_names[nearest_idx]
        if checks is not None:
            scan["feat_nearest_range_status"] = checks.record_status(
                ranked["sp_idx"].to_numpy(), nearest_idx)
        for col in ("gbif_occurrence_count", "gbif_count_by_key",
                    "gbif_count_by_name", "gbif_check_failed"):
            if col in ranked.columns:
                scan[col] = ranked[col].values
        for col in check_cols:
            scan[col] = ranked[col].values
        # already in ranking order (by score_logit); no re-sorting
        scan.insert(0, "rank", np.arange(1, len(scan) + 1))
        info_cols = [col for col in SCAN_INFO_COLUMNS
                     if col in self.info.columns]
        scan = pd.concat([scan[["rank"]],
                          self.info.loc[scan["sp_idx"], info_cols]
                          .reset_index(drop=True),
                          scan.drop(columns="rank")], axis=1)
        scan.insert(3, "target_country", location)

        contrib_frames, extra = [], []
        for sp_i in tqdm(scan["sp_idx"].head(explain_n), desc=f"IG {location}",
                         leave=False):
            table, summary = self.explain(int(sp_i), c)
            gid = int(self.meta["graph_ids"]["species"][sp_i])
            contrib_frames.append(table.drop(columns=["leaf", "index"])
                                  .assign(gbif_id=gid, **summary))
            block_sum = table.groupby("block")["value"].sum()
            top = table.loc[table["value"].abs().nlargest(len(table)).index]
            extra.append({
                "sp_idx": sp_i,
                "top_driver": next((n for n, v in zip(top["name"],
                                                      top["value"]) if v > 0),
                                   ""),
                "top_suppressor": next((n for n, v in zip(top["name"],
                                                          top["value"])
                                        if v < 0), ""),
                "baseline_probability": summary["baseline_probability"],
                "ig_completeness_gap": summary["ig_completeness_gap"],
                **{f"block_contribution_{b}": v
                   for b, v in block_sum.items()}})
        if extra:
            scan = scan.merge(pd.DataFrame(extra), on="sp_idx", how="left")
        scan["has_contributions"] = scan.index < explain_n
        contributions = (pd.concat(contrib_frames, ignore_index=True)
                         if contrib_frames else pd.DataFrame())
        if len(contributions):
            contributions.insert(0, "target_country", location)
            contributions = contributions[
                ["target_country", "gbif_id", "block", "name", "value",
                 "feature_key", "probability", "baseline_probability",
                 "ig_completeness_gap"]]

        nodes, edges = pd.DataFrame(), pd.DataFrame()
        has_gnn = self.x_dict is not None and all(
            m.get("encoder") is not None for m in self.members)
        focal = (scan["sp_idx"].head(saliency_n).astype(int).tolist()
                 if has_gnn else [])
        if focal:
            nodes, edges = self.gnn_saliency(location, focal)
        scan["has_saliency_map"] = scan.index < len(focal)
        return {"scan": scan.drop(columns="sp_idx"),
                "contributions": contributions,
                "saliency_nodes": nodes, "saliency_edges": edges,
                "checks_dropped": dropped}


def _gbif_count(search, country, **query):
    """Occurrence count for one query; -1 when the request fails."""
    try:
        return int(search(country=country, limit=0, **query).get("count",
                                                                   0))
    except Exception:  # network error or API change: flagged, not fatal
        return -1


def verify_absent_in_gbif(ranked, info, gbif_code, top_n, sleep_s=0.2,
                          by_name=True, search=None):
    """Keep the first ``top_n`` candidates with no live GBIF records.

    Two lookups per candidate in the country ``gbif_code`` (needs
    ``pygbif`` and internet):

    * ``taxonKey`` = the model's species key. GBIF includes the
      synonyms and subspecies of that key.
    * ``scientificName`` = the accepted name (``by_name``). GBIF matches
      the name against its *current* taxonomy, so records filed under a
      key that has changed since notebook 03 matched the name are found
      too.

    A candidate is dropped when either lookup finds a record. A failed
    lookup (count -1) keeps the row; ``gbif_check_failed`` marks it.

    Parameters
    ----------
    ranked : pandas.DataFrame
        Ranked candidates with ``sp_idx``.
    info : pandas.DataFrame
        Species table (``gbif_id``, ``taxon_name``).
    gbif_code : str
        ISO-2 country code.
    top_n : int
        Stop once this many candidates are kept.
    sleep_s : float
        Pause between candidates (GBIF rate limits).
    by_name : bool
        Also look the name up.
    search : callable, optional
        Stand-in for ``pygbif.occurrences.search`` (tests).

    Returns
    -------
    pandas.DataFrame
        The kept rows with ``gbif_occurrence_count`` (the larger of the
        two counts), ``gbif_count_by_key``, ``gbif_count_by_name`` and
        ``gbif_check_failed``. ``.attrs["removed"]`` lists the dropped
        candidates with both counts.
    """
    if search is None:
        from pygbif import occurrences  # optional dependency
        search = occurrences.search
    kept, removed, errors = [], [], 0
    for row in tqdm(ranked.itertuples(index=False), total=len(ranked),
                    desc=f"GBIF {gbif_code}", leave=False):
        if len(kept) >= top_n:
            break
        sp = int(row.sp_idx)
        gid = int(info.at[sp, "gbif_id"])
        by_key = _gbif_count(search, gbif_code, taxonKey=gid)
        name = info.at[sp, "taxon_name"]
        by_nm = (_gbif_count(search, gbif_code, scientificName=name)
                 if by_name and isinstance(name, str) and by_key <= 0
                 else 0)
        failed = by_key < 0 or by_nm < 0
        errors += failed
        counts = {"gbif_count_by_key": by_key, "gbif_count_by_name": by_nm,
                  "gbif_occurrence_count": max(by_key, by_nm),
                  "gbif_check_failed": failed}
        if max(by_key, by_nm) > 0:
            removed.append({"gbif_id": gid, "taxon_name": name, **counts})
        else:
            kept.append({**row._asdict(), **counts})
        time.sleep(sleep_s)
    n_name_only = sum(r["gbif_count_by_key"] <= 0 for r in removed)
    print(f"   GBIF {gbif_code}: kept {len(kept)}, already present "
          f"{len(removed)} ({n_name_only} found by name only), failed "
          f"lookups {errors}")
    out = pd.DataFrame(kept, columns=list(ranked.columns)
                       + ["gbif_count_by_key", "gbif_count_by_name",
                          "gbif_occurrence_count", "gbif_check_failed"])
    out.attrs["removed"] = pd.DataFrame(removed)
    return out


def plot_saliency_map(nodes, edges, gbif_id, ax=None):
    """Radial saliency map: focal centre, hop 1 inner ring, hop 2 outer."""
    sub = nodes[nodes["gbif_id"] == gbif_id]
    e = edges[edges["gbif_id"] == gbif_id] if len(edges) else edges
    if sub.empty:
        print("No saliency map for this species.")
        return
    import matplotlib.pyplot as plt  # only needed for this plot

    ax = ax or plt.subplots(figsize=(9, 8))[1]
    pos = {}
    for hop, radius in ((1, 1.0), (2, 2.0)):
        ring = sub[sub["hop"] == hop]
        for k, row in enumerate(ring.itertuples()):
            angle = 2 * math.pi * k / max(len(ring), 1)
            pos[(row.node_type, row.node_gbif_id)] = (radius * math.cos(angle),
                                                      radius * math.sin(angle))
    focal = sub[sub["hop"] == 0]
    for row in focal.itertuples():
        pos[(row.node_type, row.node_gbif_id)] = (0.0, 0.0)
    for row in e.itertuples():
        a = pos.get((row.src_type, row.src_gbif_id))
        b = pos.get((row.dst_type, row.dst_gbif_id))
        if a and b:
            ax.plot([a[0], b[0]], [a[1], b[1]], color="grey", alpha=0.4,
                    lw=1)
    vmax = max(sub["contribution"].abs().max(), 1e-12)
    for row in sub.itertuples():
        xy = pos.get((row.node_type, row.node_gbif_id))
        if xy is None:
            continue
        ax.scatter(*xy, s=200 + 1600 * abs(row.contribution) / vmax,
                   c=[row.contribution], cmap="RdBu_r", vmin=-vmax,
                   vmax=vmax, edgecolors="black",
                   linewidths=3 if row.hop == 0 else 1, zorder=3)
        ax.annotate(row.node_name, xy, fontsize=8, ha="center",
                    va="bottom", xytext=(0, 12), textcoords="offset points")
    ax.set_title(f"GNN saliency: {sub['taxon_name'].iloc[0]} -> "
                 f"{sub['target_country'].iloc[0]}\nred raises, blue lowers "
                 "the risk (gradient x input); size = |contribution|")
    ax.axis("off")
    ax.set_aspect("equal")
    plt.show()


# ======================================================================
# 3. Impact data (kept out of the lists)
# ======================================================================
# Documented impact (EICAT, SEICAT and context) is information for the
# people who assess a list. It is neither an input nor an output of the
# risk model, so the lists do not carry it: notebook 07 writes one file,
# IMPACT_MASTER_NAME, next to the lists, and the viewer joins it to them
# on ``gbif_id``.
IMPACT_MASTER_NAME = "species_impacts_master.csv"
# Columns that lists and checkpoints written before this change carried.
EICAT_COLUMNS = ["eicat", "eicat_source", "eicat_confidence",
                 "eicat_mechanism", "eicat_model", "eicat_justification"]


def drop_impact_columns(info):
    """Species table without the EICAT columns of older checkpoints."""
    return info.drop(columns=[c for c in EICAT_COLUMNS
                              if c in info.columns])


def attach_eicat(info, path=None):
    """Former EICAT join; now only removes old EICAT columns.

    Kept so that notebooks 05 and 06 written before notebook 07 took
    over the impact data keep running. ``path`` is ignored. Remove the
    call when you next edit those notebooks.

    Parameters
    ----------
    info : pandas.DataFrame
        One row per species (row order and index kept).
    path : str or Path, optional
        Ignored.
    """
    warnings.warn("Impact data is no longer written into the lists; the "
                  f"viewer reads {IMPACT_MASTER_NAME} from notebook 07. "
                  "attach_eicat() can be removed.", FutureWarning,
                  stacklevel=2)
    return drop_impact_columns(info)


# ======================================================================
# 4. Checklist checks: native range and GRIIS
# ======================================================================
CHECK_COLUMNS = ["check_flags", "check_native_target",
                 "check_native_same_country", "check_native_extra",
                 "check_native_nearby", "check_possible_regional_native",
                 "check_native_region", "native_region_countries",
                 "native_nearest_km",
                 "native_nearest_location", "alien_nearest_km",
                 "alien_nearest_location",
                 "griis_listed", "griis_invasive", "griis_scope"]
CHECK_ACTIONS = ("drop", "flag", "off")
# Column names tried (case-insensitive, in this order) in the GRIIS file.
GRIIS_COLUMN_CANDIDATES = {
    "name": ["acceptedNameUsage", "species", "scientificName",
             "canonicalName", "taxon"],
    "iso3": ["countryCode_alpha3", "countryCodeAlpha3", "ISO3", "alpha3"],
    "iso2": ["countryCode_alpha2", "countryCodeAlpha2", "countryCode",
             "ISO2", "alpha2"],
    "country": ["country", "countryName", "location"],
    "invasive": ["isInvasive", "is_invasive", "invasive"],
    "kingdom": ["kingdom"],
}
_TRUE_WORDS = {"invasive", "yes", "true", "1", "y", "t"}


def canonical_binomial(name):
    """'Acer negundo L.' -> 'acer negundo'; None if not a species name.

    Authorship, infraspecific parts and hybrid signs are dropped, so
    subspecies and varieties fall on their species (as in notebook 03).
    """
    if not isinstance(name, str):
        return None
    words = name.replace("×", " ").split()
    if len(words) < 2:
        return None
    genus, epithet = words[0], words[1]
    if not (genus[:1].isupper() and genus.isalpha()):
        return None
    if not (epithet.replace("-", "").isalpha() and epithet.islower()
            and len(epithet) > 1):
        return None
    return f"{genus.lower()} {epithet}"


def build_name_index(info, audit_csv=None):
    """{canonical binomial: sorted species rows} for name-based matching.

    Names come from the accepted Backbone names in ``info`` and, if the
    name-matching audit of notebook 03 is given, from every SInAS / GloBI
    name that was matched to one of these species (synonyms).
    """
    index = defaultdict(set)
    for i, name in enumerate(info["taxon_name"]):
        key = canonical_binomial(name)
        if key:
            index[key].add(i)
    if audit_csv is not None and Path(audit_csv).exists():
        row_of = {int(g): i for i, g in enumerate(info["gbif_id"])}
        cols = pd.read_csv(audit_csv, nrows=0).columns
        use = [c for c in ("name", "canonicalName", "species_key")
               if c in cols]
        if "species_key" in use:
            audit = pd.read_csv(audit_csv, usecols=use, low_memory=False)
            audit = audit.dropna(subset=["species_key"])
            rows = audit["species_key"].astype(np.int64).map(row_of)
            for col in use[:-1]:
                for name, i in zip(audit[col], rows):
                    key = canonical_binomial(name)
                    if key and pd.notna(i):
                        index[key].add(int(i))
    return {k: sorted(v) for k, v in index.items()}


def _find_column(columns, candidates):
    """First of ``candidates`` present in ``columns`` (case-insensitive)."""
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def _read_text_table(path):
    """Read a delimited file with an unknown delimiter and encoding."""
    last = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, sep=None, engine="python", dtype=str,
                               encoding=enc)
        except UnicodeDecodeError as err:
            last = err
    raise ValueError(f"Could not decode {path}: {last}")


def load_griis(path, info, audit_csv=None, columns=None):
    """Read the GRIIS Country Compendium and match it to the species list.

    GRIIS lists, per country, the species recorded as introduced there and
    flags those with evidence of impact (``isInvasive``). Species are
    matched to the scanner's species by canonical name (accepted names
    plus the synonyms of notebook 03); the kingdom settles names that
    exist in two kingdoms.

    Parameters
    ----------
    path : str or Path
        The compendium CSV (see ``06_static_scanner.ipynb``, Step 0).
    info : pandas.DataFrame
        Species table of the scanner (``gbif_id``, ``taxon_name``,
        ``kingdom``).
    audit_csv : str or Path, optional
        ``name_matching_audit.csv`` of notebook 03, for synonyms.
    columns : dict, optional
        Column names to use instead of the detected ones, with any of the
        keys of GRIIS_COLUMN_CANDIDATES, e.g. ``{"iso3": "ISO3"}``.

    Returns
    -------
    pandas.DataFrame
        ``sp_idx``, ``gbif_id``, ``iso3``, ``griis_invasive``,
        ``griis_name``; one row per species x country. ``.attrs["report"]``
        holds the match statistics.
    """
    raw = _read_text_table(path)
    found = {key: (columns or {}).get(key)
             or _find_column(raw.columns, cands)
             for key, cands in GRIIS_COLUMN_CANDIDATES.items()}
    name_cols = [c for c in ([(columns or {}).get("name")]
                             + [_find_column(raw.columns, [cand]) for cand
                                in GRIIS_COLUMN_CANDIDATES["name"]])
                 if c]
    name_cols = list(dict.fromkeys(name_cols))
    check(name_cols, f"{Path(path).name}: no species-name column found "
                     f"among {list(raw.columns)}; set GRIIS_COLUMNS.")
    check(found["iso3"] or found["iso2"] or found["country"],
          f"{Path(path).name}: no country column found among "
          f"{list(raw.columns)}; set GRIIS_COLUMNS.")
    if found["iso3"]:
        iso3 = raw[found["iso3"]].str.strip().str.upper()
    else:
        import country_converter as coco  # only needed for this case

        source = raw[found["iso2"] or found["country"]].str.strip()
        codes = {v: coco.convert(names=v, to="ISO3", not_found=None)
                 for v in source.dropna().unique()}
        iso3 = source.map(codes)
    iso3 = iso3.where(iso3.astype(str).str.len() == 3)
    invasive = (raw[found["invasive"]].fillna("").astype(str).str.strip()
                .str.lower().isin(_TRUE_WORDS) if found["invasive"]
                else pd.Series(False, index=raw.index))

    index = build_name_index(info, audit_csv)
    kingdoms = info["kingdom"].fillna("").astype(str).str.lower().to_numpy()
    kingdom = (raw[found["kingdom"]].fillna("").astype(str).str.strip()
               .str.lower() if found["kingdom"] else None)
    rows, names_out = [], []
    for pos in range(len(raw)):
        hit = None
        for col in name_cols:
            hit = index.get(canonical_binomial(raw[col].iat[pos]))
            if hit:
                names_out.append(raw[col].iat[pos])
                break
        if not hit:
            rows.append(None)
            continue
        if len(hit) > 1 and kingdom is not None:
            same = [i for i in hit if kingdoms[i] == kingdom.iat[pos]]
            hit = same or hit
        rows.append(hit)
    matched = pd.Series([r is not None for r in rows], index=raw.index)
    ok = matched & iso3.notna()
    out = pd.DataFrame({
        "sp_idx": [r for r, keep in zip(rows, ok) if keep],
        "iso3": iso3[ok].to_numpy(),
        "griis_invasive": invasive[ok].to_numpy(),
        "griis_name": [n for n, keep in zip(names_out, ok[matched])
                       if keep],
    }).explode("sp_idx", ignore_index=True)
    out["sp_idx"] = out["sp_idx"].astype(np.int64)
    out = (out.sort_values("griis_invasive", ascending=False)
           .drop_duplicates(["sp_idx", "iso3"]).reset_index(drop=True))
    out.insert(1, "gbif_id", info["gbif_id"].to_numpy()[out["sp_idx"]])
    out.attrs["report"] = {
        "file": Path(path).name, "rows": int(len(raw)),
        "rows_with_country_code": int(iso3.notna().sum()),
        "rows_matched_to_a_species": int(ok.sum()),
        "share_matched": float(ok.mean()) if len(raw) else 0.0,
        "countries": int(out["iso3"].nunique()),
        "species": int(out["sp_idx"].nunique()),
        "columns_used": {**found, "name": name_cols},
    }
    return out


class ChecklistChecks:
    """Native-range and GRIIS checks for the candidates of a location.

    A horizon list should hold species that are *not yet* in the
    location. The model already leaves out every species with a SInAS
    record (any status) or a GBIF presence there; these checks catch what
    that misses:

    =========================== =========================================
    Flag                        Meaning
    =========================== =========================================
    ``native_target``           SInAS lists the species as native in the
                                location itself (should not happen: it
                                means the checkpoint and the SInAS file
                                disagree)
    ``native_same_country``     native in another SInAS location with the
                                same ISO3 code (e.g. the mainland when an
                                island group is scanned)
    ``native_extra``            in the location according to an extra
                                checklist (your own native checklist,
                                or PESI presence of any status from
                                notebook 08)
    ``native_nearby``           native (SInAS) in another location whose
                                centroid lies within ``nearby_km``: the
                                species may arrive by natural spread, or
                                already be there unrecorded
    ``possible_regional_native`` no native record anywhere in SInAS,
                                in the range within ``nearby_km`` (a
                                GBIF presence), and no alien record
                                within ``nearby_km``: the pattern of a
                                species that is native to the region
                                but whose native range SInAS lacks
    ``native_region``           native in at least ``region_min``
                                countries of a region (e.g. the EU),
                                for a target inside that region
                                (SInAS native records and the PESI
                                checklist of notebook 08, combined)
    ``griis_listed``            on the GRIIS checklist of the location's
                                country: already introduced there
    ``griis_invasive``          GRIIS records evidence of impact there
    =========================== =========================================

    Each group has an action: ``"drop"`` (remove the candidate),
    ``"flag"`` (keep it, with the flag in ``check_flags``) or ``"off"``.
    GRIIS works per country. For a location that shares its ISO3 code
    with other SInAS locations (a sub-national unit or its mainland) a
    GRIIS record cannot be assigned to one of them, so it is only ever
    flagged there (``griis_scope = "country"``), never dropped.

    **Native nearby.** The model's range features use every known
    location of a species, native ones included, because a native range
    next door is real evidence that the species can reach and survive in
    the target. The list alone does not show whether a high score comes
    from a native range nearby (range expansion) or from alien
    populations nearby (spread of an introduction). The checks therefore
    add, per candidate, the distance to and the name of the nearest
    native location (``native_nearest_km``, ``native_nearest_location``)
    and, if the alien records are given, of the nearest alien location
    (``alien_nearest_km``, ``alien_nearest_location``). Distances are
    between location centroids and need :meth:`attach_geography` (the
    scanner calls it). ``nearby_action`` decides what happens to
    candidates that are native within ``nearby_km``: ``"flag"``
    (default), ``"drop"`` or ``"off"``.

    **Possible regional native.** SInAS records native ranges for only
    part of its species. A species without any native record that GBIF
    reports from the surrounding locations, where no checklist calls it
    alien, is most often simply native to the region (and, with few
    GBIF records in the target, wrongly a candidate). The model cannot
    tell: it sees a range next door and scores the species very high.
    ``regional_native_action`` flags (default) or drops these. The rule
    needs the alien records, the distances and the model's range matrix
    (``range_mat``, supplied by the scanner); without them it finds
    nothing. It is a heuristic: a real invader whose alien status is
    not yet in SInAS for the neighbouring locations is flagged too, so
    read the flagged species before dropping them.

    **Widespread natives of a region.** A species native in many
    countries of a region is not an alien species for a horizon scan of
    that region (EU Regulation 1143/2014 covers species introduced
    outside their natural range), even where it has not been recorded in
    the target yet. A species counts as native in a region country when
    the checklist ``region_native`` says so (notebook 08 writes it from
    PESI) **or**, with ``region_sinas_native`` (default), when SInAS has
    a native record in a location of that country. The two sources are
    combined per country (a union), so a species that PESI misses (name
    not found, or a lumped taxon left out) is still counted from SInAS,
    and SInAS gaps are filled by PESI. A SInAS native record is never
    also an alien record in the same location (``native_pairs`` excludes
    those), and notebook 08 already removes PESI native records where
    SInAS lists the species as alien. A candidate of a target whose ISO3
    code is in ``region_iso3`` gets ``native_region`` when it is native in
    at least ``region_min`` of the region's countries
    (``native_region_countries`` holds the count, for every target in
    the region). ``region_action``: ``"drop"``, ``"flag"`` or ``"off"``
    (default; nothing happens without ``region_iso3``).

    Parameters
    ----------
    info : pandas.DataFrame
        Species table of the scanner (row = species index).
    location_names : list of str
        SInAS location names in model order.
    location_iso3 : list of str or None, optional
        ISO3 code per location (None where unknown).
    native_pairs : tuple of arrays, optional
        ``(species rows, location rows)`` of the SInAS native records.
    griis : pandas.DataFrame, optional
        Output of :func:`load_griis`.
    extra_native : pandas.DataFrame, optional
        Extra checklist of species already in a location (native, or
        present in any status): ``gbif_id`` plus ``location`` (SInAS
        name) or ``iso3``.
    native_action, same_country_action, griis_action : str
        One of CHECK_ACTIONS.
    alien_pairs : tuple of arrays, optional
        ``(species rows, location rows)`` of the SInAS alien records
        (the positives), for the nearest alien location.
    dist_km : array-like, shape (N, N), optional
        Distances between the location centroids. Usually left out: the
        scanner supplies the model's own matrix.
    nearby_km : float, optional
        Radius of the "native nearby" finding (default: the model's
        ``NEIGHBOUR_RADIUS_KM``, supplied by the scanner).
    nearby_action : str
        One of CHECK_ACTIONS.
    regional_native_action : str
        One of CHECK_ACTIONS, for ``possible_regional_native``.
    range_mat : array-like or torch.Tensor, shape (S, N), optional
        The model's range matrix (> 0 where a species is known from a
        location, GBIF presences included). Usually left out: the
        scanner supplies it.
    region_native : pandas.DataFrame, optional
        Native records of a checklist (PESI, notebook 08) with ``gbif_id``
        and ``iso3`` (one row per species and country is enough;
        duplicates are fine).
    region_sinas_native : bool
        Also count the countries of the SInAS native records
        (``native_pairs`` and ``location_iso3``). Default True.
    region_iso3 : iterable of str, optional
        ISO3 codes of the region's countries.
    region_min : int
        Number of region countries a species must be native in.
    region_action : str
        One of CHECK_ACTIONS, for ``native_region``.
    region_label : str
        Name of the region in the reasons and the report (e.g. "EU").
    """

    def __init__(self, info, location_names, location_iso3=None,
                 native_pairs=None, griis=None, extra_native=None,
                 native_action="drop", same_country_action="flag",
                 griis_action="drop", alien_pairs=None, dist_km=None,
                 nearby_km=None, nearby_action="flag",
                 regional_native_action="flag", range_mat=None,
                 region_native=None, region_iso3=None, region_min=1,
                 region_action="off", region_label="region",
                 region_sinas_native=True):
        for action in (native_action, same_country_action, griis_action,
                       nearby_action, regional_native_action,
                       region_action):
            check(action in CHECK_ACTIONS,
                  f"Check actions must be one of {CHECK_ACTIONS}.")
        self.actions = {"native": native_action,
                        "same_country": same_country_action,
                        "griis": griis_action,
                        "nearby": nearby_action,
                        "regional_native": regional_native_action,
                        "region": region_action}
        self.names = list(location_names)
        self.n_loc = len(self.names)
        self.loc_index = {name: i for i, name in enumerate(self.names)}
        iso = list(location_iso3) if location_iso3 is not None else []
        iso += [None] * (self.n_loc - len(iso))
        self.iso3 = [(str(v).strip().upper() if isinstance(v, str)
                      and len(v.strip()) == 3 else None) for v in iso]
        by_iso = defaultdict(list)
        for i, code in enumerate(self.iso3):
            if code:
                by_iso[code].append(i)
        self.siblings = {i: [j for j in by_iso.get(code, []) if j != i]
                         for i, code in enumerate(self.iso3)}
        self.native_codes = self._codes(native_pairs)
        self.extra_codes = self._codes(self._extra_pairs(info, extra_native,
                                                         by_iso))
        self.alien_codes = self._codes(alien_pairs)
        self.has_alien = alien_pairs is not None
        # species with at least one SInAS native record
        self.native_species = np.unique(self.native_codes // self.n_loc)
        self.dist_km, self.nearby_km, self.range_mat = None, None, None
        self.attach_geography(dist_km, nearby_km, range_mat)
        self.griis_listed, self.griis_invasive = {}, {}
        if griis is not None and len(griis):
            for code, grp in griis.groupby("iso3"):
                self.griis_listed[code] = np.unique(grp["sp_idx"])
                self.griis_invasive[code] = np.unique(
                    grp.loc[grp["griis_invasive"], "sp_idx"])
        self.has_griis = bool(self.griis_listed)
        self.region_label = str(region_label)
        self.region_min = max(int(region_min), 1)
        self.region_iso3 = {str(c).strip().upper()
                            for c in (region_iso3 or []) if isinstance(c, str)}
        # number of region countries each species (row) is native in,
        # from the checklist and from SInAS (union per country)
        self.region_n = np.zeros(len(info), dtype=np.int32)
        self.region_sources = []
        region_parts = {}
        if self.region_iso3:
            if region_native is not None and len(region_native):
                check({"gbif_id", "iso3"} <= set(region_native.columns),
                      "region_native needs the columns gbif_id and iso3.")
                rn = region_native.dropna(subset=["gbif_id", "iso3"])
                row_of = {int(g): i for i, g in enumerate(info["gbif_id"])}
                region_parts["checklist"] = pd.DataFrame({
                    "row": rn["gbif_id"].astype(np.int64).map(row_of),
                    "iso3": rn["iso3"].astype(str).str.strip().str.upper()})
            if region_sinas_native and len(self.native_codes):
                iso_arr = np.asarray(self.iso3 + [None], dtype=object)
                region_parts["SInAS"] = pd.DataFrame({
                    "row": self.native_codes // self.n_loc,
                    "iso3": iso_arr[self.native_codes % self.n_loc]})
        per_source = {}
        for name, part in region_parts.items():
            part = part.dropna(subset=["row", "iso3"])
            part = part[part["iso3"].isin(self.region_iso3)]
            region_parts[name] = part.assign(row=part["row"].astype(np.int64))
            per_source[name] = region_parts[name].groupby("row")[
                "iso3"].nunique()
        if region_parts:
            self.region_sources = list(region_parts)
            both = pd.concat(region_parts.values(), ignore_index=True)
            per_sp = both.groupby("row")["iso3"].nunique()
            self.region_n[per_sp.index.to_numpy()] = per_sp.to_numpy()
        reach = {name: int((counts >= max(int(region_min), 1)).sum())
                 for name, counts in per_source.items()}
        self.report = {
            "actions": dict(self.actions),
            "native_records": int(len(self.native_codes)),
            "extra_native_records": int(len(self.extra_codes)),
            "alien_records": (int(len(self.alien_codes))
                              if self.has_alien else None),
            "native_nearby_km": self.nearby_km,
            "region": {"label": self.region_label,
                       "countries": sorted(self.region_iso3),
                       "min_countries": self.region_min,
                       "sources": list(self.region_sources),
                       # species reaching the threshold with one source
                       # alone, and with both combined
                       "species_reaching_min_by_source": reach,
                       "species_reaching_min": int(
                           (self.region_n >= self.region_min).sum())},
            "griis": (dict(griis.attrs.get("report", {}))
                      if griis is not None else None),
            "locations_without_iso3": [n for n, c in zip(self.names,
                                                         self.iso3)
                                       if c is None],
        }
        self.log = []

    def _codes(self, pairs):
        """Sorted array of ``species * n_locations + location`` codes."""
        if pairs is None:
            return np.empty(0, dtype=np.int64)
        sp = np.asarray(pairs[0], dtype=np.int64)
        co = np.asarray(pairs[1], dtype=np.int64)
        return np.unique(sp * self.n_loc + co)

    def _extra_pairs(self, info, extra, by_iso):
        """(species rows, location rows) of the extra native checklist."""
        if extra is None or not len(extra):
            return None
        check("gbif_id" in extra.columns
              and ({"location", "iso3"} & set(extra.columns)),
              "The extra native checklist needs gbif_id and location or "
              "iso3.")
        row_of = {int(g): i for i, g in enumerate(info["gbif_id"])}
        sp_rows, co_rows = [], []
        for rec in extra.to_dict("records"):
            sp = row_of.get(int(rec["gbif_id"])) if pd.notna(
                rec["gbif_id"]) else None
            if sp is None:
                continue
            loc = rec.get("location")
            targets = ([self.loc_index[loc]] if loc in self.loc_index
                       else by_iso.get(str(rec.get("iso3", "")).upper(),
                                       []))
            sp_rows += [sp] * len(targets)
            co_rows += targets
        return np.asarray(sp_rows), np.asarray(co_rows)

    def attach_geography(self, dist_km=None, nearby_km=None,
                         range_mat=None):
        """Set distances, "nearby" radius and range matrix if still unset.

        Values given to the constructor are kept, so the scanner can call
        this with the model's own inputs as defaults.

        Parameters
        ----------
        dist_km : array-like or torch.Tensor, shape (N, N), optional
        nearby_km : float, optional
        range_mat : array-like or torch.Tensor, shape (S, N), optional
        """
        if self.range_mat is None and range_mat is not None:
            check(range_mat.shape[1] == self.n_loc,
                  "range_mat must have one column per location.")
            self.range_mat = range_mat
        if self.dist_km is None and dist_km is not None:
            if hasattr(dist_km, "detach"):  # a torch tensor
                dist_km = dist_km.detach().cpu().numpy()
            dist_km = np.asarray(dist_km, dtype=np.float64)
            check(dist_km.shape == (self.n_loc, self.n_loc),
                  "dist_km must be a locations x locations matrix.")
            self.dist_km = dist_km
        if self.nearby_km is None and nearby_km is not None:
            self.nearby_km = float(nearby_km)
            if hasattr(self, "report"):
                self.report["native_nearby_km"] = self.nearby_km

    def _nearest(self, codes, sp, c):
        """Nearest location with a record of each species, target left out.

        Parameters
        ----------
        codes : numpy.ndarray
            Sorted ``species * n_locations + location`` codes.
        sp : numpy.ndarray
            Species rows.
        c : int
            Target location row.

        Returns
        -------
        (numpy.ndarray, numpy.ndarray)
            Distance in km (inf where the species has no such record or
            no distance matrix is attached) and the location row (-1).
        """
        km = np.full(len(sp), np.inf)
        loc = np.full(len(sp), -1, dtype=np.int64)
        if self.dist_km is None or not len(codes) or not len(sp):
            return km, loc
        rec_sp, rec_co = codes // self.n_loc, codes % self.n_loc
        keep = rec_co != c
        rec_sp, rec_co = rec_sp[keep], rec_co[keep]
        if not len(rec_sp):
            return km, loc
        d = self.dist_km[c, rec_co]
        order = np.lexsort((d, rec_sp))  # per species, nearest first
        rec_sp, rec_co, d = rec_sp[order], rec_co[order], d[order]
        first = np.r_[True, rec_sp[1:] != rec_sp[:-1]]
        u_sp, u_co, u_d = rec_sp[first], rec_co[first], d[first]
        pos = np.minimum(np.searchsorted(u_sp, sp), len(u_sp) - 1)
        hit = u_sp[pos] == sp
        km[hit], loc[hit] = u_d[pos[hit]], u_co[pos[hit]]
        return km, loc

    def _range_nearby(self, sp, c):
        """True where a species is known from a location near ``c``.

        "Known" is the model's range (SInAS records and GBIF presences);
        "near" is within ``nearby_km`` of the target, the target itself
        left out. All False without a range matrix, distances or radius.
        """
        out = np.zeros(len(sp), dtype=bool)
        if (self.range_mat is None or self.dist_km is None
                or self.nearby_km is None or not len(sp)):
            return out
        near = np.flatnonzero(self.dist_km[c] <= self.nearby_km)
        near = near[near != c]
        if not len(near):
            return out
        rm = self.range_mat
        if hasattr(rm, "detach"):  # a torch tensor (possibly on the GPU)
            rows = torch.as_tensor(sp, dtype=torch.long, device=rm.device)
            cols = torch.as_tensor(near, dtype=torch.long, device=rm.device)
            for start in range(0, len(sp), 8192):  # bounded memory
                part = rm[rows[start:start + 8192]][:, cols]
                out[start:start + 8192] = (part > 0).any(dim=1).cpu().numpy()
            return out
        return (np.asarray(rm)[np.ix_(sp, near)] > 0).any(axis=1)

    def record_status(self, sp, locations):
        """Kind of record a species has in a location, per pair.

        Parameters
        ----------
        sp, locations : array-like of int
            Species rows and location rows (-1 = no location).

        Returns
        -------
        numpy.ndarray of str
            ``"native"`` (SInAS native record), ``"alien"`` (SInAS alien
            record), ``"gbif_only"`` (in the range through a GBIF
            occurrence only) or ``""`` (no location). Without the alien
            records every non-native pair is ``"alien_or_gbif"``.
        """
        sp = np.asarray(sp, dtype=np.int64)
        loc = np.asarray(locations, dtype=np.int64)
        codes = sp * self.n_loc + np.maximum(loc, 0)
        other = "gbif_only" if self.has_alien else "alien_or_gbif"
        out = np.where(np.isin(codes, self.alien_codes), "alien", other)
        out = np.where(np.isin(codes, self.native_codes), "native", out)
        return np.where(loc < 0, "", out).astype(object)

    def _has(self, codes, sp, locations):
        """True where a species has a record in any of ``locations``."""
        out = np.zeros(len(sp), dtype=bool)
        if len(codes):
            for loc in locations:
                out |= np.isin(sp * self.n_loc + loc, codes)
        return out

    def flags(self, sp, location):
        """Check columns for species rows ``sp`` in one location.

        Returns
        -------
        pandas.DataFrame
            CHECK_COLUMNS, one row per entry of ``sp``.
        """
        c = self.loc_index[location]
        sp = np.asarray(sp, dtype=np.int64)
        code = self.iso3[c]
        siblings = self.siblings.get(c, [])
        empty = np.empty(0, dtype=np.int64)
        listed = np.isin(sp, self.griis_listed.get(code, empty))
        names = np.asarray(self.names + [""], dtype=object)
        native_km, native_loc = self._nearest(self.native_codes, sp, c)
        alien_km, alien_loc = self._nearest(self.alien_codes, sp, c)
        nearby = (native_km <= self.nearby_km if self.nearby_km is not None
                  else np.zeros(len(sp), dtype=bool))
        # no native record anywhere, known from nearby, not alien nearby
        regional = np.zeros(len(sp), dtype=bool)
        if (self.has_alien and len(self.native_species)
                and self.nearby_km is not None):
            regional = (~np.isin(sp, self.native_species)
                        & self._range_nearby(sp, c)
                        & ~(alien_km <= self.nearby_km))
        in_region = code in self.region_iso3 if code else False
        n_region = (self.region_n[sp] if in_region
                    else np.zeros(len(sp), dtype=np.int32))
        out = pd.DataFrame({
            "check_native_target": self._has(self.native_codes, sp, [c]),
            "check_native_same_country": self._has(self.native_codes, sp,
                                                   siblings),
            "check_native_extra": self._has(self.extra_codes, sp, [c]),
            "check_native_nearby": nearby,
            "check_possible_regional_native": regional,
            "check_native_region": n_region >= self.region_min,
            "native_region_countries": n_region,
            "native_nearest_km": native_km,
            "native_nearest_location": names[native_loc],
            "alien_nearest_km": alien_km,
            "alien_nearest_location": names[alien_loc],
            "griis_listed": listed,
            "griis_invasive": np.isin(sp, self.griis_invasive.get(code,
                                                                  empty)),
        })
        out["griis_scope"] = ("" if not (self.has_griis and code)
                              else "country" if siblings else "location")
        labels = pd.Series("", index=out.index)
        for name, col, on in (
                ("native_target", "check_native_target",
                 self.actions["native"]),
                ("native_extra", "check_native_extra",
                 self.actions["native"]),
                ("native_same_country", "check_native_same_country",
                 self.actions["same_country"]),
                ("native_nearby", "check_native_nearby",
                 self.actions["nearby"]),
                ("possible_regional_native",
                 "check_possible_regional_native",
                 self.actions["regional_native"]),
                ("native_region", "check_native_region",
                 self.actions["region"]),
                ("griis_listed", "griis_listed", self.actions["griis"]),
                ("griis_invasive", "griis_invasive",
                 self.actions["griis"])):
            if on != "off":
                labels = labels.where(~out[col], labels + name + ";")
        out["check_flags"] = labels.str.rstrip(";")
        return out[CHECK_COLUMNS]

    def apply(self, ranked, location, info, top_n):
        """Flag and drop candidates of a ranked list.

        Parameters
        ----------
        ranked : pandas.DataFrame
            Output of ``Scanner.rank`` (sorted, with ``sp_idx``).
        location : str
        info : pandas.DataFrame
            Species table (for the names in the dropped list).
        top_n : int
            List length; the summary counts what the checks removed from
            the first ``top_n`` places.

        Returns
        -------
        (pandas.DataFrame, pandas.DataFrame)
            The kept rows with the check columns, and the dropped
            candidates that would have been in the top ``top_n``.
        """
        flags = self.flags(ranked["sp_idx"].to_numpy(), location)
        flags.index = ranked.index
        act = self.actions
        scope = flags["griis_scope"].iat[0] if len(flags) else ""
        reasons = pd.Series("", index=ranked.index)
        if act["native"] == "drop":
            reasons = reasons.where(~flags["check_native_target"],
                                    "native in the location (SInAS)")
            reasons = reasons.where(
                ~(flags["check_native_extra"] & (reasons == "")),
                "in the location according to an extra checklist")
        if act["same_country"] == "drop":
            reasons = reasons.where(
                ~(flags["check_native_same_country"] & (reasons == "")),
                "native elsewhere in the same country (SInAS)")
        if act["nearby"] == "drop" and self.nearby_km is not None:
            reasons = reasons.where(
                ~(flags["check_native_nearby"] & (reasons == "")),
                f"native within {self.nearby_km:.0f} km (SInAS)")
        if act["regional_native"] == "drop" and self.nearby_km is not None:
            reasons = reasons.where(
                ~(flags["check_possible_regional_native"] & (reasons == "")),
                "possible regional native: no native range on record, "
                f"present within {self.nearby_km:.0f} km (GBIF) without an "
                "alien record there")
        if act["region"] == "drop":
            reasons = reasons.where(
                ~(flags["check_native_region"] & (reasons == "")),
                f"widespread native: native in >= {self.region_min} "
                f"{self.region_label} countries "
                f"({' + '.join(self.region_sources) or 'no source'})")
        if act["griis"] == "drop" and scope == "location":
            reasons = reasons.where(
                ~(flags["griis_listed"] & (reasons == "")),
                "on the GRIIS checklist of the location")
        drop = reasons != ""
        position = np.arange(1, len(ranked) + 1)
        kept_pos = position[~drop.to_numpy()]
        cutoff = (kept_pos[min(top_n, len(kept_pos)) - 1]
                  if len(kept_pos) else len(ranked))
        in_top = drop.to_numpy() & (position <= cutoff)
        sp_top = ranked["sp_idx"].to_numpy()[in_top]
        dropped = pd.DataFrame({
            "target_country": location,
            "gbif_id": info["gbif_id"].to_numpy()[sp_top],
            "taxon_name": info["taxon_name"].to_numpy()[sp_top],
            "rank_before_checks": position[in_top],
            "score_deterministic":
                ranked["score_deterministic"].to_numpy()[in_top],
            "reason": reasons.to_numpy()[in_top],
            "griis_invasive": flags["griis_invasive"].to_numpy()[in_top],
        })
        kept = pd.concat([ranked, flags], axis=1)[~drop]
        head = kept.head(top_n)
        self.log.append({
            "target_country": location,
            "iso3": self.iso3[self.loc_index[location]],
            "griis_scope": scope,
            "candidates": int(len(ranked)),
            "dropped_all": int(drop.sum()),
            "dropped_from_top": int(in_top.sum()),
            "dropped_native": int(dropped["reason"].str.startswith(
                ("native", "in the location")).sum()),
            "dropped_regional_native": int(dropped["reason"].str.startswith(
                "possible regional native").sum()),
            "dropped_griis": int(dropped["reason"].str.contains(
                "GRIIS").sum()),
            "dropped_region_native": int(dropped["reason"].str.startswith(
                "widespread native").sum()),
            "flagged_in_list": int((head["check_flags"] != "").sum()),
            "flagged_native_same_country": int(
                head["check_native_same_country"].sum()),
            "flagged_native_nearby": int(head["check_native_nearby"].sum()),
            "flagged_possible_regional_native": int(
                head["check_possible_regional_native"].sum()),
            "flagged_griis": int(head["griis_listed"].sum()),
            "flagged_native_region": int(
                head["check_native_region"].sum()),
        })
        return kept, dropped

    def summary(self):
        """One row per scanned location: what the checks did."""
        return pd.DataFrame(self.log)


# ======================================================================
# 5. Static checkpoint loader and export writer
# ======================================================================
EXPORT_NAMES = {"scan": "scan", "contributions": "contributions",
                "saliency_nodes": "gnn_saliency_nodes",
                "saliency_edges": "gnn_saliency_edges",
                "checks_dropped": "checks_dropped"}


def load_static_scanner(path, device=None, feature_chunk=4096,
                        n_mc_samples=None, n_ig_steps=None,
                        saliency_top_k=None, score_calibration=None):
    """Rebuild a :class:`Scanner` from ``horizon_scan_static.pt``.

    The checkpoint holds the ensemble weights, the species embeddings and
    every static input, so no data file and no training is needed.

    .. warning:: The file is a Python pickle. Only load checkpoints you
       wrote yourself with notebook 05.

    Parameters
    ----------
    path : str or Path
    device : torch.device, optional
        Default: the GPU if there is one, else the CPU.
    feature_chunk : int
        Pairs per feature-building chunk (lower it to save memory).
    n_mc_samples, n_ig_steps, saliency_top_k : int, optional
        Default: the values the checkpoint was exported with.
    score_calibration : dict, optional
        ``slope`` and ``intercept`` of the score calibration. Default:
        the one stored in the checkpoint; a checkpoint without one gives
        uncalibrated scores (the ranking is the same either way).

    Returns
    -------
    (Scanner, dict)
        The scanner, and the other checkpoint contents: ``format_version``,
        ``meta``, ``config``, ``metrics``, ``model_card``, ``model_dims``
        (the architecture the ensemble was rebuilt with), ``native_pairs``
        and ``location_iso3`` (the last three are None for format 4), and
        ``alien_pairs`` (None for checkpoints written before the "native
        nearby" columns; pass it to :class:`ChecklistChecks`).
        Formats 4 and 5 (GraphSAGE encoder, no location graph) load with
        the settings they were trained with.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available()
                              else "cpu")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    version = ckpt.get("format_version")
    check(version in SUPPORTED_CHECKPOINT_FORMATS,
          f"Checkpoint format {version} is not supported (supported: "
          f"{SUPPORTED_CHECKPOINT_FORMATS}); retrain with notebook 05.")
    meta = ckpt["meta"]
    config = meta.get("config", {})
    static = {k: (v.to(device) if torch.is_tensor(v) else v)
              for k, v in ckpt["static"].items()}
    builder = PairFeatureBuilder(
        static, ckpt["range_mat"].float().to(device), meta["src_aggs"],
        feature_chunk, bio_neutral=ckpt["bio_neutral"].to(device))
    # n_records edge weights (format 6; older checkpoints have none)
    edge_weight = {k: v.to(device)
                   for k, v in (ckpt.get("edge_weight_dict") or {}).items()}
    members = []
    for mem in ckpt["members"]:
        model = InvasionRiskModel(ckpt["model_dims"])
        model.load_state_dict(mem["model_state"])
        encoder = RelationalEcologicalGNN(
            meta["emb_dim"], meta["edge_types"], meta["node_types"],
            meta["n_sp_features"], **meta.get("gnn", {}))
        encoder.load_state_dict(mem["encoder_state"])
        encoder.edge_weight = edge_weight
        members.append({
            "model": model.to(device), "encoder": encoder.to(device),
            "sp_emb": mem["sp_emb"].to(device),
            "sp_emb_raw": mem["sp_emb_raw"].to(device),
            "baseline": {k: v.to(device)
                         for k, v in mem["ig_baseline"].items()}})
    scanner = Scanner(
        members, builder, ckpt["exclude_mask"].to(device),
        ckpt["eligible_mask"].to(device), meta,
        x_dict={k: v.to(device) for k, v in ckpt["x_dict"].items()},
        edge_index_dict={k: v.to(device)
                         for k, v in ckpt["edge_index_dict"].items()},
        n_mc_samples=n_mc_samples or config.get("N_MC_SAMPLES", 30),
        n_ig_steps=n_ig_steps or config.get("N_IG_STEPS", 50),
        saliency_top_k=saliency_top_k or config.get("SALIENCY_TOP_K", 15),
        gbif_sleep_s=config.get("GBIF_SLEEP_S", 0.2),
        score_calibration=score_calibration)
    if not scanner.calibration.get("fitted"):
        warnings.warn("This checkpoint has no score calibration: the "
                      "lists are ranked correctly (on score_logit), but "
                      "the 0-1 scores may all be close to 1. Re-run "
                      "notebook 05 (it reloads the saved trainings) to "
                      "add the calibration.")
    native = ckpt.get("native_pairs")
    alien = ckpt.get("alien_pairs")
    extras = {
        "format_version": version, "meta": meta, "config": config,
        "metrics": ckpt.get("metrics", {}),
        "model_card": ckpt.get("model_card"),
        # architecture of the ensemble (land cover, trade gating, ...)
        "model_dims": dict(ckpt.get("model_dims") or {}),
        "native_pairs": (None if native is None
                         else (np.asarray(native[0]), np.asarray(native[1]))),
        "location_iso3": ckpt.get("location_iso3"),
        "alien_pairs": (None if alien is None
                        else (np.asarray(alien[0]), np.asarray(alien[1]))),
    }
    return scanner, extras


def export_scans(scanner, locations, export_dir, top_n=500, explain_n=100,
                 saliency_n=25, checks=None, gbif_codes=None,
                 write_combined=True):
    """Write the viewer files of every location to ``export_dir``.

    Per location: ``scan_<loc>.csv``, ``contributions_<loc>.csv``,
    ``gnn_saliency_nodes_<loc>.csv``, ``gnn_saliency_edges_<loc>.csv``
    and, if the checks removed candidates, ``checks_dropped_<loc>.csv``.
    A table without rows (e.g. no saliency maps asked for) is not written.
    Once: ``feature_dictionary.csv``, ``checks_summary.csv`` (with
    checks) and, for several locations, ``*_all_locations.csv``.

    Parameters
    ----------
    scanner : Scanner
    locations : list of str
        SInAS location names.
    export_dir : str or Path
    top_n, explain_n, saliency_n : int
        List length; how many of the list get contributions; how many
        get a saliency map.
    checks : ChecklistChecks, optional
    gbif_codes : dict, optional
        ``{location: ISO-2 code}`` for the live GBIF check.
    write_combined : bool
        Also write the ``*_all_locations.csv`` files (large for many
        locations).

    Returns
    -------
    dict
        ``last``: the DataFrames of the last location; ``summary``: the
        checks summary (empty without checks).
    """
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    gbif_codes = gbif_codes or {}
    combined = defaultdict(list)
    out = {}
    for loc in tqdm(list(locations), desc="Locations"):
        out = scanner.scan(loc, top_n=top_n, explain_n=explain_n,
                           saliency_n=saliency_n,
                           gbif_code=gbif_codes.get(loc), checks=checks)
        for kind, frame in out.items():
            name = EXPORT_NAMES[kind]
            target = export_dir / f"{name}_{slugify(loc)}.csv"
            if frame.empty:  # nothing to write; leave no stale file
                target.unlink(missing_ok=True)
                continue
            frame.to_csv(target, index=False)
            if write_combined:
                combined[name].append(frame)
    if write_combined and len(locations) > 1:
        for name, frames in combined.items():
            pd.concat(frames, ignore_index=True).to_csv(
                export_dir / f"{name}_all_locations.csv", index=False)
    scanner.features.drop(columns="index").to_csv(
        export_dir / "feature_dictionary.csv", index=False)
    summary = checks.summary() if checks is not None else pd.DataFrame()
    if len(summary):
        summary.to_csv(export_dir / "checks_summary.csv", index=False)
    return {"last": out, "summary": summary}


def write_model_card(card, export_dir, **extra):
    """Write ``model_card.json`` (the viewer's "About the model" tab).

    ``extra`` entries (e.g. ``scan`` and ``checks``) are added to a copy
    of ``card``.
    """
    card = {**(card or {}), **extra,
            "exported_at": datetime.now(timezone.utc).isoformat(
                timespec="seconds")}
    path = Path(export_dir) / "model_card.json"
    with open(path, "w") as fh:
        json.dump(card, fh, indent=2, default=str)
    return path
