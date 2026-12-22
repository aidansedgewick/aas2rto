from __future__ import annotations

import copy
import time
import traceback
import warnings
from collections import defaultdict
from logging import getLogger
from pathlib import Path
from typing import Any, Callable

import numpy as np

import pandas as pd

import matplotlib
import matplotlib.pyplot as plt

from astropy import units as u
from astropy.coordinates import AltAz, SkyCoord
from astropy.table import Table, vstack
from astropy.table import unique as unique_table
from astropy.time import Time
from astropy.visualization import ZScaleInterval

from astroplan import FixedTarget, Observer
from astroplan.plots import plot_altitude

from aas2rto.exc import MissingDateError, UnknownObservatoryWarning
from aas2rto.target_data import TargetData
from aas2rto.observatory.ephem_info import EphemInfo
from aas2rto.utils.common import get_observatory_name

logger = getLogger(__name__.split(".")[-1])

matplotlib.use("Agg")


class Target:
    """
    The main class which holds information about a single (transient)
    target/object/candidate.

    Parameters
    ----------
    target_id: str
        the main name your target should be called by.
    coord: astropy.coordinates.SkyCoord
        the (latest) coordinate of the target.
    target_data: dict[str, aas2rto.target_data.TargetData]
        A lookup of data from various sources.
        An entry for `fink` data, one for `atlas` data, one for `tns` data, etc...
    alt_ids: dict [str, str]
        Lookup to keep track of other names for this target.
        eg. ZTF24abcdef might also be called SN 24abc.
        So alt_ids might be: `{'tns': 'SN 24abc'}`
        It's useful to keep track of these to keep updating data from other surveys.
    source:
        Which data created this target? It will be added into alt_ids. eg.
        Often it's easier to just track which data.
        >>> t = Target("T101", 30.0, 30.0, source="src01")
        >>> "src01" in t.alt_ids # True
    base_score: float, default=1.0
        The 'unmodified score'.
    target_of_opportunity: bool, default=False
        If target_of_opportunity, this target will never be rejected/removed from set of
        unranked targets.
        But - it might not appear in all ranked lists (due to eg. visibility criteria).
    t_ref: astropy.time.Time, default=Time.now()
        Recorded in target.creation_time.
    """

    default_base_score = 1.0

    def __init__(
        self,
        target_id: str,
        coord: SkyCoord,
        target_data: dict[str, TargetData] = None,
        source: str = None,
        alt_ids: dict[str, str] = None,
        base_score: float = None,
        target_of_opportunity: bool = False,
        t_ref: Time = None,
    ):
        t_ref = t_ref or Time.now()

        # Basics
        self.target_id = str(target_id)

        self.update_coordinates(coord)
        self.base_score = base_score or self.default_base_score
        self.compiled_lightcurve = None

        # Target data
        self.target_data: dict[str, TargetData] = target_data or {}

        # Observatory data
        self.ephem_info = {}  # {"no_observatory": None}

        # Models
        self.models: dict[str, Any] = {}
        self.models_t_ref: dict[str, float] = {}

        # Scoring data
        # self.score_history = {"no_observatory": []}
        self.science_score_history: list[float] = []
        self.obs_score_history: dict[str, list[float]] = {}

        # self.score_comments = {"no_observatory": []}
        self.science_comments: list[str] = []
        self.obs_comments: dict[str, str] = {}
        self.flags: dict[str, bool] = {}

        # self.rank_history = {"no_observatory": []}
        self.science_rank_history = []
        self.obs_rank_history = {}

        # Paths to scratch figures
        self.lc_fig_path: Path = None
        self.vis_fig_paths: dict[str, Path] = {}
        self.additional_fig_paths: dict[str, Path] = {}

        # Is this target known by any other names?
        self.alt_ids: dict[str, str] = alt_ids or {}
        if source is not None:
            self.alt_ids[source] = str(target_id)
        else:
            if target_id not in self.alt_ids.values():
                self.alt_ids["[unknown]"] = target_id

        # Keep track of what's going on
        self.creation_time: Time = t_ref
        self.target_of_opportunity: bool = target_of_opportunity
        self.updated: bool = False
        self.to_reject: bool = False
        self.send_updates: bool = False
        self.info_messages: list[str] = []
        self.sudo_messages: list[str] = []
        self.last_message_time = None

    # def update_coordinates(self, ra: float, dec: float):
    #     self.ra = ra
    #     self.dec = dec
    #     self.coord = None
    #     self.astroplan_target = None
    #     if ra is not None and dec is not None:
    #         self.coord = SkyCoord(ra=ra, dec=dec, unit="deg")
    #         self.astroplan_target = FixedTarget(
    #             self.coord, self.target_id
    #         )  # for plots?
    #     else:
    #         logger.warning(f"{self.target_id}: ra={ra} or dec={dec} is None!")

    def update_coordinates(self, coord: SkyCoord):
        self.coord = coord
        # self.astroplan_target = FixedTarget(self.coord, self.target_id)

    def get_target_data(self, source: str):
        """
        Return the TargetData associated with a certain source.
        If the target_data does not exist, create a new one, and return that.

        Parameters
        ----------
        source [str]:
            the name of the data source to get.

        eg. with an existing TargetData
        >>> t1 = Target("target_01", ra=45., dec=60.)
        >>> cool_parameters = dict(a=10, b=20)
        >>> t1.target_data["cool_source"] = TargetData(parameters=cool_parameters)
        >>> "cool_source" in t1.target_data
        True
        >>> cool_data = t1.get_target_data("cool_source")
        >>> cool_data.parameters["a"] == 10
        True

        eg. without target data
        >>> t2 = Target("target_02", ta=60., dec=30.)
        >>> "other_source" in t.target_data
        False
        >>> other_data = t2.get_target_data("other_source")
        >>> isinstance(other_data, TargetData)
        True
        >>> "other_source" in t2.target_data
        True
        """

        source_data = self.target_data.get(source, None)
        if source_data is None:
            source_data = TargetData()
            self.target_data[source] = source_data
        return source_data

    def update_science_score_history(self, score_value: float, t_ref: Time = None):
        t_ref = t_ref or Time.now()
        score_tuple = (score_value, t_ref.mjd)
        self.science_score_history.append(score_tuple)

    def update_obs_score_history(
        self, score_value: float, observatory: Observer, t_ref: Time = None
    ):
        t_ref = t_ref or Time.now()

        obs_name = get_observatory_name(observatory)
        if obs_name not in self.obs_score_history:
            # Make sure we can append the score
            self.obs_score_history[obs_name] = []

        score_tuple = (score_value, t_ref.mjd)
        self.obs_score_history[obs_name].append(score_tuple)
        return

    def get_science_score_history(self, t_ref: Time = None):

        if len(self.science_score_history) == 0:
            return pd.DataFrame(columns=["score", "mjd"])

        score_history_df = pd.DataFrame(
            self.science_score_history, columns=["score", "mjd"]
        )
        score_history_df.sort_values("mjd", inplace=True, ignore_index=True)
        if t_ref is not None:
            score_history_df = score_history_df[score_history_df["mjd"] < t_ref.mjd]
        return score_history_df

    def get_obs_score_history(self, observatory: Observer, t_ref: Time = None):
        """
        Returns df with three columns: 'observatory', 'mjd', 'score'
        """

        obs_name = get_observatory_name(observatory)
        obs_score_history = self.obs_score_history.get(obs_name, None)
        if obs_score_history is None:
            msg = f"{self.target_id} has no score_history for {obs_name}"
            logger.warning(msg)
            warnings.warn(UnknownObservatoryWarning(msg))
            return pd.DataFrame(columns=["score", "mjd"])

        if len(obs_score_history) == 0:
            return pd.DataFrame(columns=["score", "mjd"])

        score_history_df = pd.DataFrame(obs_score_history, columns=["score", "mjd"])
        score_history_df.sort_values("mjd", inplace=True, ignore_index=True)
        if t_ref is not None:
            score_history_df = score_history_df[score_history_df["mjd"] < t_ref.mjd]
        return score_history_df

    def update_science_rank_history(self, rank: int, t_ref: Time = None):
        t_ref = t_ref or Time.now()
        rank_tuple = (rank, t_ref.mjd)
        self.science_rank_history.append(rank_tuple)
        return

    def update_obs_rank_history(
        self, rank: int, observatory: Observer, t_ref: Time = None
    ):
        t_ref = t_ref or Time.now()

        obs_name = get_observatory_name(observatory)
        if obs_name not in self.obs_rank_history:
            # Make sure we can append the rank
            self.obs_rank_history[obs_name] = []

        rank_tuple = (rank, t_ref.mjd)
        self.obs_rank_history[obs_name].append(rank_tuple)
        return

    def get_science_rank_history(self, t_ref: Time = None):
        if len(self.science_rank_history) == 0:
            return pd.DataFrame(columns=["ranking", "mjd"])

        score_history_df = pd.DataFrame(
            self.science_rank_history, columns=["ranking", "mjd"]
        )
        score_history_df.sort_values("mjd", inplace=True, ignore_index=True)
        if t_ref is not None:
            score_history_df = score_history_df[score_history_df["mjd"] < t_ref.mjd]
        return score_history_df

    def get_obs_rank_history(self, observatory: Observer, t_ref: Time = None):
        """
        Returns df with three columns: 'observatory', 'mjd', 'ranking'
            (avoid column name 'rank' as clash with pd keywords...)
        """
        obs_name = get_observatory_name(observatory)
        obs_data = self.obs_rank_history.get(obs_name, None)
        if obs_data is None:
            msg = f"{self.target_id} has no rank history for '{obs_name}'"
            logger.warning(msg)
            warnings.warn(UnknownObservatoryWarning(msg))
            return pd.DataFrame(columns=["ranking", "mjd"])
        rank_history_df = pd.DataFrame(obs_data, columns=["ranking", "mjd"])

        rank_history_df.sort_values("mjd", inplace=True, ignore_index=True)
        if t_ref is not None:
            rank_history_df = rank_history_df[rank_history_df["mjd"] < t_ref.mjd]
        return rank_history_df

    def get_latest_science_score(self, return_time: bool = False):
        if len(self.science_score_history) == 0:
            result = (None, None)
        else:
            result = self.science_score_history[-1]

        if return_time:
            return result
        return result[0]  # Otherwise just return the score.

    def get_latest_obs_score(
        self, observatory: Observer | str, return_time: bool = False
    ):
        """
        Provide a string (observatory name) and return.

        Parameters
        ----------
        observatory: `astroplan.Observer` | `str` [optional]
            an observatory (or the name of obs) that the system knows about.
        return_time: `bool`
            optional, defaults to `False`. If `False` return only the score
            (either a float or `None`).
            If `True`, return a tuple (score, astropy.time.Time), the time is
            the t_ref when the score was computed.
        """

        obs_name = get_observatory_name(observatory)  # Returns "no_observatory" if None

        obs_history = self.obs_score_history.get(obs_name, [])
        if len(obs_history) == 0:
            result = (None, None)
        else:
            result = obs_history[-1]

        if return_time:
            return result
        return result[0]  # Otherwise just return the score.

    def get_latest_science_rank(self, return_time: bool = False):
        if len(self.science_rank_history) == 0:
            result = (None, None)
        else:
            result = self.science_rank_history[-1]

        if return_time:
            return result
        return result[0]  # Otherwise just return the score.

    def get_latest_obs_rank(
        self, observatory: Observer | str, return_time: bool = False
    ):
        """
        Provide a string (observatory name) and return.

        Parameters
        ----------
        observatory: `astroplan.Observer` | `str` [optional]
            an observatory that the system knows about.
        return_time: `bool`
            optional, defaults to `False`. If `False` return only the score
            (either a float or `None`).
            If `True`, return a tuple (score, astropy.time.Time), the time is
            the t_ref when the score was computed.
        """
        obs_name = get_observatory_name(observatory)  # Returns "no_observatory" if None

        rank_history = self.obs_rank_history.get(obs_name, [])
        if len(rank_history) == 0:
            result = (None, None)
        else:
            result = rank_history[-1]

        if return_time:
            return result
        return result[0]  # Otherwise just return the score.

    def get_info_string(
        self,
        header_formatter: Callable = None,
        link_formatter: Callable = None,
        text_formatter: Callable = None,
        t_ref: Time = None,
    ):
        """The same as target.get_info_lines(), just joined with newline `\\n`"""
        info_lines = self.get_info_lines(
            header_formatter=header_formatter,
            link_formatter=link_formatter,
            text_formatter=text_formatter,
            t_ref=t_ref,
        )
        return "\n".join(info_lines)

    def get_info_lines(
        self,
        header_formatter: Callable = None,
        link_formatter: Callable = None,
        text_formatter: Callable = None,
        t_ref: Time = None,
    ):
        """
        text_formatter is applied to text which is not a link or a header, eg. to
        escape it for HTML. Links are left to link_formatter.
        """
        t_ref = t_ref or Time.now()
        t_ref_str = t_ref.strftime("%Y-%m-%d %H:%M")

        header_formatter = header_formatter or no_format
        text_formatter = text_formatter or no_format

        info_lines = [text_formatter(f"Target {self.target_id} at {t_ref_str}")]

        target_id_lines = self.get_target_id_info_lines(
            link_formatter=link_formatter, text_formatter=text_formatter
        )
        coordinate_lines = self.get_coordinate_info_lines()
        flag_lines = [text_formatter(line) for line in self.get_flag_lines()]
        photometry_lines = [
            text_formatter(line) for line in self.get_photometry_info_lines()
        ]

        info_lines.append(header_formatter("Aliases and brokers:"))
        info_lines.extend(target_id_lines)
        info_lines.append(header_formatter("Coordinates:"))
        info_lines.extend(coordinate_lines)
        info_lines.append(header_formatter("Flags:"))
        info_lines.extend(flag_lines)
        info_lines.append(header_formatter("Photometry:"))
        info_lines.extend(photometry_lines)
        return info_lines

    def get_target_id_info_lines(
        self, link_formatter: Callable = None, text_formatter: Callable = None
    ):
        info_lines = []

        link_formatter = link_formatter or no_format
        text_formatter = text_formatter or no_format

        source_links = {}
        lsst_id = self.alt_ids.get("broker_lsst", None)
        if lsst_id is not None:
            links = {
                "FINK-LSST": f"lsst.fink-portal.org/{lsst_id}",
                "Lasair-LSST": f"lasair.lsst.ac.uk/objects/{lsst_id}",
                "ALeRCE-LSST": f"lsst.alerce.online/object/{lsst_id}?survey=lsst",
            }
            source_links.update(links)

        ztf_id = self.alt_ids.get("ztf", None)
        if ztf_id is not None:
            links = {
                "FINK-ZTF": f"ztf.fink-portal.org/{ztf_id}",
                "Lasair-ZTF": f"lasair-ztf.lsst.ac.uk/objects/{ztf_id}",
                "ALeRCE-ZTF": f"alerce.online/object/{ztf_id}",
            }
            source_links.update(links)

        yse_name = self.alt_ids.get("yse", None)
        if yse_name is not None:
            yse_pz_link = f"ziggy.ucolick.org/yse/transient_detail/{yse_name}"
            source_links["YSE-PZ"] = yse_pz_link

        tns_name = self.alt_ids.get("tns", None)
        if tns_name is not None:
            source_links["TNS name"] = f"wis-tns.org/object/{tns_name}"

        for source_name, link in source_links.items():
            formatted_link = link_formatter(link, text=link, prefix="https://")
            info_lines.append(f"    {source_name}: {formatted_link}")

        tns_direct_query = self.get_tns_coord_query_link()
        formatted_link = link_formatter(
            tns_direct_query, text="direct search"
        )  # Link is long...
        info_lines.append(f"    Direct TNS query: {formatted_link}")

        alt_rev = defaultdict(list)
        for source, alt_name in self.alt_ids.items():
            alt_rev[alt_name].append(source)

        info_lines.append("alt names")
        for name, source_list in alt_rev.items():
            l = f"    {name} (" + ",".join(source_list) + ")"
            info_lines.append(text_formatter(l))

        return info_lines

    def get_tns_coord_query_link(self):
        if self.coord is None:
            return ""
        sep = ":"  # ("%3A", "%3A") # actually colon separator is ok for links...
        ra_str = self.coord.ra.to_string(
            unit=u.hourangle, decimal=False, pad=True, sep=sep, precision=2
        )
        dec_str = self.coord.dec.to_string(
            unit=u.deg, decimal=False, pad=True, sep=sep, precision=2
        )

        q_str = f"ra={ra_str}&decl={dec_str}&radius=10&coords_unit=arcsec&include_frb=1"
        return f"wis-tns.org/search?{q_str}"

    def get_flag_lines(self):
        formatted_flags = []
        for name, flag in self.flags.items():
            if flag:
                flag_str = f"    {name.replace('_', ' ')}: {flag}"
                formatted_flags.append(flag_str)
        return formatted_flags

    def get_coordinate_info_lines(self):
        info_lines = []
        if self.coord is not None:
            ra = self.coord.ra
            dec = self.coord.dec
            eq_line = f"    equatorial (ra, dec) = {ra.deg:.4f},{dec.deg:+.5f}"
            info_lines.append(eq_line)
            ra_hms = ra.to_string(unit=u.hourangle, sep=":", precision=2, pad=True)
            dec_dms = dec.to_string(
                unit=u.deg, sep=":", precision=2, alwayssign=True, pad=True
            )
            hms_dms_line = f"    equatorial (HMS+DMS) = {ra_hms},{dec_dms}"
            info_lines.append(hms_dms_line)
        if self.coord is not None:
            gal = self.coord.galactic
            gal_line = f"    galactic (l, b) = ({gal.l.deg:.4f},{gal.b.deg:+.5f})"
            info_lines.append(gal_line)
        return info_lines

    def get_photometry_info_lines(self):
        info_lines = []
        if self.compiled_lightcurve is not None:
            ndet = {}
            last_mag = {}
            if "band" in self.compiled_lightcurve.columns:
                for band, band_history in self.compiled_lightcurve.groupby("band"):
                    if "tag" in band_history.columns:
                        detections = band_history[band_history["tag"] == "valid"]
                    else:
                        detections = band_history
                    if len(detections) > 0:
                        ndet[band] = len(detections)
                        last_mag[band] = detections["mag"].iloc[-1]
            if len(last_mag) > 0:
                magvals_str = ", ".join(f"{k}={v:.2f}" for k, v in last_mag.items())
                mag_line = "    last " + magvals_str
                info_lines.append(mag_line)
            if len(ndet) > 0:
                l = (
                    "    "
                    + ", ".join(f"{v} {k}" for k, v in ndet.items())
                    + " detections"
                )
                info_lines.append(l)
        else:
            info_lines.append("    no photometry available")
        return info_lines

    def write_comments(self, outdir: Path, t_ref: Time = None):
        t_ref = t_ref or Time.now()

        logger.debug(f"{self.target_id}: writing comments")

        outdir = Path(outdir)
        outdir.mkdir(exist_ok=True, parents=True)

        missing_score_comments = ["no score_comments provided"]

        lines = self.get_info_string(t_ref=t_ref).split("\n")
        last_score = self.get_latest_science_score()
        if last_score is None:
            score_str = "no_score"
        else:
            score_str = f"{last_score:.3f}"
        lines.append(f"score = {score_str} for no_observatory")

        score_comments = self.science_comments
        score_comments = score_comments or missing_score_comments
        for comm in score_comments:
            lines.append(f"    {comm}")

        for obs_name, comments in self.obs_comments.items():
            if comments is None:
                continue
            if len(comments) == 0:
                continue
            obs_score = self.get_latest_obs_score(obs_name)
            if obs_score is None:
                continue
            lines.append(f"score = {obs_score:.3f} for {obs_name}")
            for comm in comments:
                lines.append(f"    {comm}")

        if last_score is not None:
            if self.to_reject or not np.isfinite(last_score):
                lines.append(f"{self.target_id} rejected at {t_ref.iso}")

        comments_file = outdir / f"{self.target_id}_comments.txt"
        with open(comments_file, "w+") as f:
            f.writelines([line + "\n" for line in lines])
        return lines


def no_format(link: str, *args, **kwargs):
    """Returns only the first arg, ignorre all other args/kwargs"""
    return link
