"""Pipeline wrapper around Ejdrup relative enrichment ('RE_function').

Core code: https://github.com/Ejdrup/relative-enrichment (MIT, Copyright (c)
2022 Aske Lykke Ejdrup); method: Ejdrup et al., Nat Commun 2022
(doi:10.1038/s41467-022-32064-y).
"""

import os
import re
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dSTORMQuant.analysis.colocalization.RE_function import (
    bin_relative_enrichment,
    relative_enrichment,
)
from dSTORMQuant.utils.utils import filter_by_channel, get_logger

logger = get_logger()


def process_direction(
    primary_idx: int,
    reference_idx: int,
    coords: Dict[int, np.ndarray],
    labels: Dict[int, str],
    save_dir: str,
    size_threshold: float = 99.5,
    max_dist_log10: float = 3.0,
    step_size_log10: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute relative enrichment of a primary species in reference Voronoi regions.

    Args:
        primary_idx: 'channelIndex' of the primary (counted) species.
        reference_idx: 'channelIndex' of the reference (tessellated) species.
        coords: Pre-extracted '(N, 2)' coordinate arrays per channel index.
        labels: Human-readable channel labels per channel index.
        save_dir: Directory for RE plot and CSV exports.
        size_threshold: Percentile of reference region areas; regions below it
            define the total area used for the expected density (upstream default 99.5).
        max_dist_log10: Upper log10 edge (nm) of first-order-distance bins.
        step_size_log10: Log10 bin width for first-order-distance bins.

    Returns:
        Tuple '(per_region_df, binned_df)'. 'per_region_df' has columns
        'Channel' (primary), 'Reference_Channel', 'RE_per_region' (observed /
        expected primary count in each finite reference region).
        'binned_df' holds the upstream 'bin_RE' output per distance bin.
    """
    coords_primary = coords[primary_idx]
    coords_reference = coords[reference_idx]
    primary_label = labels[primary_idx]
    reference_label = labels[reference_idx]

    n_points, area_vals, first_ord_dist, bool_index = relative_enrichment(
        coords_reference, coords_primary
    )

    area_cutoff = np.percentile(area_vals, size_threshold)
    total_area = np.sum(area_vals[area_vals < area_cutoff])
    n_total = np.sum(n_points)
    if n_total == 0 or total_area <= 0:
        raise ValueError(
            f"Relative enrichment {primary_label} in {reference_label} regions: "
            f"no {primary_label} localizations fall inside finite reference regions."
        )
    density = n_total / total_area
    re_per_region = n_points / (area_vals * density)

    re_binned, n_regions, n_locs, area_bins = bin_relative_enrichment(
        n_points,
        area_vals,
        first_ord_dist,
        max_dist=max_dist_log10,
        step_size=step_size_log10,
        total_volume=total_area,
    )
    bin_start = np.arange(len(re_binned)) * step_size_log10
    binned_df = pd.DataFrame({
        "Channel": primary_label,
        "Reference_Channel": reference_label,
        "log10_first_order_distance_bin_start": bin_start,
        "log10_first_order_distance_bin_end": bin_start + step_size_log10,
        "RE": re_binned.ravel(),
        "n_regions": n_regions.ravel().astype(int),
        "n_localizations": n_locs.ravel().astype(int),
        "area": area_bins.ravel(),
    })
    direction = re.sub(r"[^A-Za-z0-9_.]+", "_", f"{primary_label}_in_{reference_label}_regions")
    binned_path = os.path.join(save_dir, f"RE_binned_{direction}.csv")
    binned_df.to_csv(binned_path, index=False)
    logger.info(f"✅ Saved: {binned_path}")

    fig, ax = plt.subplots(figsize=(5, 6), dpi=300)
    sc = ax.scatter(coords_reference[bool_index, 0], coords_reference[bool_index, 1],
                    c=re_per_region, marker='o', s=3, lw=0, alpha=1,
                    cmap='viridis', vmin=0, vmax=10)
    ax.set_title(
        f"Relative enrichment of {primary_label} in {reference_label} regions",
        fontsize=10,
    )
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.invert_yaxis()
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_ticks([0, 5, 10])
    cbar.set_label("Relative enrichment", rotation=90, labelpad=10, fontsize=10)
    scatter_base = os.path.join(save_dir, f"RE_scatter_{direction}")
    plt.savefig(scatter_base + ".png", dpi=300, bbox_inches="tight")
    plt.savefig(scatter_base + ".svg", bbox_inches="tight")
    plt.close(fig)
    logger.info(f"✅ Saved: {scatter_base}.png, {scatter_base}.svg")

    per_region_df = pd.DataFrame({
        "Channel": primary_label,
        "Reference_Channel": reference_label,
        "RE_per_region": re_per_region,
    })
    return per_region_df, binned_df


def compute_relative_enrichment(
    df: pd.DataFrame,
    channels_to_analyze: List[int],
    channel_labels: Optional[Dict[int, str]] = None,
    save_dir: str = ".",
    size_threshold: float = 99.5,
    max_dist_log10: float = 3.0,
    step_size_log10: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute relative enrichment in both channel directions.

    Args:
        df: Localization dataframe with 'x', 'y', and 'channelIndex'.
        channels_to_analyze: Two channel indices '[ch1_idx, ch2_idx]'.
        channel_labels: Optional map 'channel_index -> label' for plots and output.
        save_dir: Output directory for RE figures and binned CSVs.
        size_threshold: See 'process_direction'.
        max_dist_log10: See 'process_direction'.
        step_size_log10: See 'process_direction'.

    Returns:
        Tuple '(per_region_df, binned_df)' concatenated over both directions.
    """
    ch1_idx, ch2_idx = channels_to_analyze

    coords: Dict[int, np.ndarray] = {
        ch1_idx: filter_by_channel(df, ch1_idx, columns=['x', 'y']).to_numpy(),
        ch2_idx: filter_by_channel(df, ch2_idx, columns=['x', 'y']).to_numpy()
    }

    labels: Dict[int, str] = {
        ch1_idx: channel_labels[ch1_idx] if channel_labels and ch1_idx in channel_labels else f"Channel {ch1_idx}",
        ch2_idx: channel_labels[ch2_idx] if channel_labels and ch2_idx in channel_labels else f"Channel {ch2_idx}"
    }

    params = dict(
        coords=coords,
        labels=labels,
        save_dir=save_dir,
        size_threshold=size_threshold,
        max_dist_log10=max_dist_log10,
        step_size_log10=step_size_log10,
    )
    region1, binned1 = process_direction(primary_idx=ch1_idx, reference_idx=ch2_idx, **params)
    region2, binned2 = process_direction(primary_idx=ch2_idx, reference_idx=ch1_idx, **params)

    return (
        pd.concat([region1, region2], ignore_index=True),
        pd.concat([binned1, binned2], ignore_index=True),
    )
