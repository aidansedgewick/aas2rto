import json
import os
import time
import warnings
from logging import getLogger
from pathlib import Path

import numpy as np

import pandas as pd

from astropy.coordinates import SkyCoord
from astropy.time import Time

from aas2rto.exc import MissingFileWarning, RecoveryFileError
from aas2rto.path_manager import PathManager
from aas2rto.target import Target
from aas2rto.target_lookup import TargetLookup
from aas2rto.utils.config import merge_config
from aas2rto.utils.files import atomic_write, calc_file_age

logger = getLogger(__name__.split(".")[-1])


class RecoveryManager:

    default_config = {
        "retained_recovery_files": 5,
        "load_rank_history": True,
    }

    SCIENCE_TAG = "science"
    OBS_TAG = "observatory"

    def __init__(
        self,
        recovery_config: dict,
        target_lookup: TargetLookup,
        path_manager: PathManager,
    ):
        self.config = merge_config(
            self.default_config, recovery_config, name="recovery"
        )

        self.target_lookup = target_lookup
        self.path_manager = path_manager

    def write_recovery_file(self, t_ref: Time = None, fmt="json"):
        t_ref = t_ref or Time.now()

        if len(self.target_lookup) == 0:
            logger.info("no existing targets to write...")
            return

        data = {}
        for target_id, target in self.target_lookup.items():
            target_info = dict(
                target_id=target_id,
                ra=target.coord.ra.deg,
                dec=target.coord.dec.deg,
                base_score=target.base_score,
                alt_ids=target.alt_ids,
                creation_time=target.creation_time.iso,
                last_message_time=getattr(target.last_message_time, "iso", "None"),
            )

            data[target_id] = target_info

        recovery_file = self.path_manager.get_current_recovery_file(t_ref=t_ref)
        with atomic_write(recovery_file) as f:
            json.dump(data, f, indent=2)
        try:
            print_path = recovery_file.relative_to(
                self.path_manager.project_path.parent
            )
        except Exception as e:
            print_path = recovery_file
        logger.info(f"write existing targets to:\n    {print_path}")

        existing_recovery_files = self.path_manager.get_existing_recovery_files(fmt=fmt)
        N = self.config["retained_recovery_files"]
        targets_files_to_remove = existing_recovery_files[:-N]
        for filepath in targets_files_to_remove:
            os.remove(filepath)
        self.remove_stale_temp_files()
        return recovery_file

    def remove_stale_temp_files(self, max_age_days: float = 1.0):
        """Remove '*.json.tmp' files (left by a crash mid-write) older than max_age_days."""
        t_now = Time.now()  # wall clock, not t_ref: mtimes are real times
        for temp_filepath in self.path_manager.recovery_path.glob("*.json.tmp"):
            if calc_file_age(temp_filepath, t_ref=t_now) > max_age_days:
                logger.info(f"remove stale temp file {temp_filepath.name}")
                temp_filepath.unlink(missing_ok=True)

    def write_rank_histories(self, observatories=False, t_ref: Time = None):
        t_ref = t_ref or Time.now()

        data = {}
        for target_id, target in self.target_lookup.items():
            sci_rank_hist = target.science_rank_history
            if not sci_rank_hist:
                continue
            data[target_id] = {}
            data[target_id][self.SCIENCE_TAG] = sci_rank_hist
            if observatories:
                data[target_id][self.OBS_TAG] = {}
                for obs_name, obs_rank_hist in target.obs_rank_history.items():
                    if not obs_rank_hist:
                        continue  # 'not' catches 'None' and empty list.
                    data[target_id][self.OBS_TAG][obs_name] = obs_rank_hist

        rank_history_file = self.path_manager.get_current_rank_history_file(t_ref=t_ref)
        with atomic_write(rank_history_file) as f:
            json.dump(data, f)

        existing_rank_history_files = (
            self.path_manager.get_existing_rank_history_files()
        )

        N = self.config["retained_recovery_files"]
        files_to_remove = existing_rank_history_files[:-N]
        for filepath in files_to_remove:
            os.remove(filepath)

    def recover_targets_from_file(self, recovery_file="last", fmt="json"):
        """
        During each iteration of the selector, the names of all of the existing targets
        are dumped into a file (written atomically: temp file + rename).
        These can be reloaded in the event of the program stopping.

        recovery_file="last" (`-x`): try the recovery files newest first, skipping
            (with a warning) any that can't be read; raise RecoveryFileError if
            there are none, or none can be read.
        recovery_file=<path> (`-x <path>`): read only that file; raise
            FileNotFoundError if missing, RecoveryFileError if unreadable.

        If config `load_rank_history`, also load the rank history file with the
        same timestamp as the recovery file used; if it's missing or unreadable,
        warn and recover without rank history.
        """

        ##=== Decide which file to load from
        if recovery_file == "last":
            existing_recovery_files = self.path_manager.get_existing_recovery_files(
                fmt=fmt
            )
            if len(existing_recovery_files) == 0:
                msg = f"no recovery files in {self.path_manager.recovery_path}"
                logger.error(msg)
                raise RecoveryFileError(msg)
            candidate_files = existing_recovery_files[::-1]  # newest first
        else:
            recovery_file = Path(recovery_file)
            if not recovery_file.exists():
                msg = f"recovery file {recovery_file} not found"
                logger.error(msg)
                raise FileNotFoundError(msg)
            candidate_files = [recovery_file]  # named: no fallback

        ##=== Load the data about the targets
        known_targets = None
        for candidate_file in candidate_files:
            try:
                known_targets = self.read_recovery_file(candidate_file)
            except RecoveryFileError as e:
                logger.warning(f"skip recovery file {candidate_file.name}: {e}")
                continue
            recovery_file = candidate_file
            break
        if known_targets is None:
            tried = "\n".join(f"    {f.name}" for f in candidate_files)
            msg = f"no readable recovery file, tried:\n{tried}"
            logger.error(msg)
            raise RecoveryFileError(msg)

        ##=== Actually create the Target objects
        recovered_targets = []
        missing_rank_history = []
        for target_id, target_info in known_targets.items():
            target_config = target_info.copy()
            ra = target_config.pop("ra")
            dec = target_config.pop("dec")
            target_config["target_id"] = str(target_config["target_id"])  # FORCE str.
            target_config["coord"] = SkyCoord(ra=ra, dec=dec, unit="deg")
            creation_time = target_config.pop("creation_time", None)
            last_message_time = target_config.pop("last_message_time", None)

            target = Target(**target_config)

            if creation_time and creation_time != "None":
                target.creation_time = Time(creation_time, format="iso")
            if last_message_time and last_message_time != "None":
                target.last_message_time = Time(last_message_time, format="iso")

            recovered_targets.append(target)
            self.target_lookup.add_target(target)

        ##=== If we're loading rank histories too, do that now.
        load_rank_history = self.config["load_rank_history"]
        if load_rank_history:
            rank_history_file = self.get_matching_rank_history_file(recovery_file)
            if rank_history_file is None or not rank_history_file.exists():
                msg = f"no rank history matching {recovery_file.name}: skip"
                logger.warning(msg)
                warnings.warn(MissingFileWarning(msg))
            else:
                self.recover_rank_histories(rank_history_file=rank_history_file)

        logger.info(f"recovered {len(recovered_targets)} targets from file")
        return recovered_targets

    def read_recovery_file(self, recovery_file: Path) -> dict:
        """Read one recovery file. Raise RecoveryFileError if it's unusable."""
        if recovery_file.stat().st_size < 2:
            raise RecoveryFileError(f"{recovery_file.name} is too small")
        logger.info(f"recover targets from\n    {recovery_file}")
        t_start = time.perf_counter()
        try:
            with open(recovery_file) as f:
                known_targets = json.load(f)
        except json.JSONDecodeError as e:
            raise RecoveryFileError(f"{recovery_file.name} is not valid JSON: {e}")
        if not isinstance(known_targets, dict):
            raise RecoveryFileError(f"{recovery_file.name} does not hold a dict")
        t_end = time.perf_counter()
        logger.info(f"...load data from file in {t_end-t_start:.2f}sec")
        return known_targets

    def get_matching_rank_history_file(
        self,
        recovery_file: Path,
        recovery_stem: str = "recover",
        rank_history_stem: str = "rank_history",
    ) -> Path:
        """
        The rank history file written with the same t_ref as `recovery_file`
        (same timestamp, same directory). None if the recovery file's name has
        no '<recovery_stem>_' prefix.
        """
        prefix = f"{recovery_stem}_"
        if not recovery_file.stem.startswith(prefix):
            return None
        timestamp = recovery_file.stem[len(prefix) :]
        rank_history_name = f"{rank_history_stem}_{timestamp}{recovery_file.suffix}"
        return recovery_file.parent / rank_history_name

    def recover_rank_histories(self, rank_history_file: Path = None):
        """Load rank histories from `rank_history_file` (default: the newest)."""
        if rank_history_file is None:
            rank_history_files = self.path_manager.get_existing_rank_history_files()
            if len(rank_history_files) == 0:
                logger.info("no files to recover rank history")
                return
            rank_history_file = rank_history_files[-1]
        logger.info(f"also load rank history from {rank_history_file.name}")
        t_start = time.perf_counter()
        try:
            with open(rank_history_file) as f:
                recovered_rank_history = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            msg = f"can't read {rank_history_file.name} ({e}): skip rank history"
            logger.warning(msg)
            warnings.warn(MissingFileWarning(msg))
            return
        t_end = time.perf_counter()
        logger.info(f"...load data from file in {t_end-t_start:.2f}sec")

        missing_history = []
        recovered_history = []
        t_start = time.perf_counter()
        for target_id, target in self.target_lookup.items():
            target_rank_history = recovered_rank_history.get(target_id, {})
            if len(target_rank_history) == 0:
                missing_history.append(target_id)
                continue

            science_rank_history = target_rank_history.get(self.SCIENCE_TAG, [])
            target.science_rank_history = science_rank_history

            obs_rank_history = target_rank_history.get(self.OBS_TAG, {})
            for obs_name, obs_hist_ii in target_rank_history.items():
                target.obs_rank_history[obs_name] = obs_hist_ii
            recovered_history.append(target_id)

        t_end = time.perf_counter()
        msg = f"load history for {len(recovered_history)} in {t_end-t_start:.2f}sec"
        logger.info(msg)

        if len(missing_history) > 0:
            logger.info(f"missing history for {len(missing_history)} targets")

    # def recover_score_history(self, target: Target):
    #     score_history_file = self.path_manager.get_score_history_file(target.target_id)
    #     if not score_history_file.exists():
    #         return
    #     score_history = pd.read_csv(score_history_file)
    #     for obs_name, history in score_history.groupby("observatory"):
    #         for ii, row in history.iterrows():
    #             score_t_ref = Time(row.mjd, format="mjd")
    #             target.update_score_history(row.score, obs_name, t_ref=score_t_ref)

    # def recover_rank_history(self, target: Target):
    #     rank_history_file = self.path_manager.get_rank_history_file(target.target_id)
    #     if not rank_history_file.exists():
    #         return
    #     rank_history = pd.read_csv(rank_history_file)
    #     for obs_name, history in rank_history.groupby("observatory"):
    #         for ii, row in history.iterrows():
    #             rank_t_ref = Time(row.mjd, format="mjd")
    #             target.update_rank_history(row["ranking"], obs_name, t_ref=rank_t_ref)
