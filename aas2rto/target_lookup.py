import warnings
import yaml
from collections import defaultdict
from logging import getLogger
from pathlib import Path

import numpy as np

from astropy import units as u
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.time import Time

from aas2rto.exc import NotATargetError, DuplicateDataWarning
from aas2rto.target import Target
from aas2rto.target_data import TargetData
from aas2rto.utils.config import check_missing_config_keys, check_unexpected_config_keys

logger = getLogger("target_lookup")


class TargetLookup:

    EXPECTED_TARGET_CONFIG_KEYS = (
        "target_id",
        "ra",
        "dec",
        "base_score",
        "alt_ids",
        "source",
        "target_of_opportunity",
    )
    REQUIRED_TARGET_CONFIG_KEYS = ("target_id", "ra", "dec")

    def __init__(self):

        self.lookup: dict[str, Target] = {}
        self.id_mapping: dict[str, str] = {}

    def __len__(self):
        return len(self.lookup)

    def __contains__(self, target_id: str):
        # Check id_mapping NOT lookup, so any alt_id also returns true.
        return self._resolve_base_id(target_id) is not None

    def _resolve_base_id(self, key: str) -> str:
        """Base id for `key`, or None if unknown or dangling (not in lookup)."""
        base_id = self.id_mapping.get(key, None)
        if base_id is None or base_id not in self.lookup:
            return None
        return base_id

    def rebuild_id_mapping(self):
        """
        Rebuild id_mapping from every target's alt_ids and target_id, so ids no
        target holds any more are dropped. A target's own target_id wins over
        another target's alt_id; other conflicts are logged.
        """
        new_mapping = {}
        for target_id, target in self.lookup.items():
            for alt_id in target.alt_ids.values():
                existing_id = new_mapping.get(alt_id)
                if existing_id is not None and existing_id != target_id:
                    msg = f"id '{alt_id}' claimed by {existing_id} and {target_id}"
                    logger.warning(msg)
                new_mapping[alt_id] = target_id
        for target_id in self.lookup.keys():
            new_mapping[target_id] = target_id  # own id wins
        self.id_mapping.clear()  # in place: keep the same dict object
        self.id_mapping.update(new_mapping)

    def update_id_mapping_single_target(self, target: Target):
        """
        All values from target.alt_ids as keys in self.id_mapping with value target.target_id
        """

        # Don't use str target_id as argument, to avoid cra
        # >>> print(tlookup.lookup)
        # {"T00": <Target t1>}
        # >>> t1.target_id = "TARGET00"
        # >>> tlookup.update_id_single_mapping(t1.target_id)
        # KeyError()

        target_id = target.target_id
        for alt_key, alt_id in target.alt_ids.items():
            self.id_mapping[alt_id] = target_id
        self.id_mapping[target_id] = target_id  # name should also refer to itself!

    def __setitem__(self, key: str, target: Target) -> None:
        if not isinstance(key, str):
            logger.warning(f"key '{key}' should be 'str', not type={type(key)}")
        if not isinstance(target, Target):
            msg = f"new target {key} is type `{type(target)}`, not `aas2rto.target.Target`"
            raise NotATargetError(msg)

        target_id = target.target_id
        if key != target_id:
            msg = f"__setitem__ key={key} should match target.target_id={target_id}"
            warnings.warn(UserWarning(msg))
        self.lookup[key] = target

        self.update_id_mapping_single_target(target)

    def __getitem__(self, key: str) -> Target:
        if not isinstance(key, str):
            logger.warning(f"key '{key}' should be 'str', not type='{type(key)}'")
        base_id = self._resolve_base_id(key)
        if base_id is None:
            raise KeyError(f"No target with name {key}")
        return self.lookup[base_id]

    def get(self, target_id: str, default=None):
        """
        Behaves the same as get() method on dict.
        Return the correct target if it's a known target_id/alt_id,
        else return the default value, which default=None.

        """
        if not isinstance(target_id, str):
            msg = f"key '{target_id}' should be 'str', not type='{type(target_id)}'"
            logger.warning(msg)
        base_id = self._resolve_base_id(target_id)
        if base_id is None:
            return default
        return self.lookup[base_id]

    def pop(self, target_id: str, default=None) -> Target:
        """
        Behaves the same as pop() method on dict.
        Return the correct target if it's a know target/alt_id,
        else return default value, which is None.
        (The target will no longer be in the target lookup!)

        All alt_ids are also removed from id_mapping.
        """

        base_id = self._resolve_base_id(target_id)
        if base_id is None:
            return default
        target = self.lookup.pop(base_id)

        self.id_mapping.pop(base_id)  # also remove the base id.
        removed_ids = []
        for source_key, alt_id in target.alt_ids.items():
            removed_ids.append(alt_id)
            if alt_id == base_id:
                continue  # we have already removed it.
            base_id_from_alt = self.id_mapping.pop(alt_id, None)
            if base_id_from_alt is None and alt_id not in removed_ids:
                msg = f"alt_id '{alt_id}' for base_id={base_id} not in id_mapping"
                logger.warning(msg)
        return target

    def keys(self):
        return self.lookup.keys()

    def values(self):
        return self.lookup.values()

    def items(self):
        return self.lookup.items()

    def add_target(self, target: Target):
        for src, alt_id in target.alt_ids.items():
            if alt_id in self.id_mapping:
                existing = self[alt_id]
                msg = (
                    f"target already exists with target_id={target.target_id}\n"
                    f"with alt_ids={existing.alt_ids}"
                )
                raise ValueError(msg)
        self[target.target_id] = target

    def add_target_list(self, target_list: list[Target]):
        for target in target_list:
            self.add_target(target)

    def _warn_repeat_targets_in_lookup(self):
        mem_id_values = [id(t) for t in self.lookup.values()]
        if not len(set(mem_id_values)) == len(mem_id_values):
            msg = "There are multiple references to targets in TargetLookup"
            warnings.warn(UserWarning(msg))

    def update_target_id_mappings(
        self, survivor: str = "oldest", merge_histories: bool = False
    ):
        """
        Re-key `lookup` by each target's current target_id. Targets that now
        share a target_id (eg. two renamed to the same TNS name) are merged with
        `merge_targets(survivor=..., merge_histories=...)`, not overwritten.
        """
        n_renamed = sum(key != target.target_id for key, target in self.lookup.items())
        if n_renamed > 0:
            logger.info(f"update target_id for {n_renamed} targets")

        targets_by_id: dict[str, list[Target]] = {}
        for target in self.lookup.values():
            targets_by_id.setdefault(target.target_id, []).append(target)

        new_lookup = {}
        for target_id, target_group in targets_by_id.items():
            if len(target_group) > 1:
                msg = f"{len(target_group)} targets share target_id={target_id}: merge"
                logger.warning(msg)
                new_lookup[target_id] = merge_targets(
                    target_group, survivor=survivor, merge_histories=merge_histories
                )
            else:
                new_lookup[target_id] = target_group[0]
        self.lookup.clear()  # in place: keep the same dict object
        self.lookup.update(new_lookup)

        self.rebuild_id_mapping()

        self._warn_repeat_targets_in_lookup()

    def update_to_preferred_target_id(
        self,
        preferred_alt="tns",
        survivor: str = "oldest",
        merge_histories: bool = False,
    ):
        to_modify = {}
        for target_id, target in self.lookup.items():
            new_id = target.alt_ids.get(preferred_alt, None)
            if new_id is None or target_id == new_id:
                continue
            target.target_id = new_id

        self.update_target_id_mappings(
            survivor=survivor, merge_histories=merge_histories
        )

    def reset_updated_targets(self, t_ref: Time = None):
        for target_id, target in self.lookup.items():
            target.updated = False
            target.send_updates = False
            target.info_messages = []

    def add_target_from_file(
        self,
        target_filepath: Path,
        t_ref: Time = None,
    ):
        """
        Load a target from yaml file, with structure:
        ```
        target_id: <str>
        ra: <float>
        dec: <float>
        base_score: <float>
        alt_ids: <dict>
        target_of_opportunity: <bool>
        """

        t_ref = t_ref or Time.now()

        target_filepath = Path(target_filepath)
        with open(target_filepath, "r") as f:
            target_config = yaml.load(f, Loader=yaml.FullLoader)
        check_missing_config_keys(
            target_config,
            self.REQUIRED_TARGET_CONFIG_KEYS,
            name=target_filepath.stem,
            raise_exc=True,
        )

        check_unexpected_config_keys(
            target_config,
            self.EXPECTED_TARGET_CONFIG_KEYS,
            name=target_filepath.stem,
            raise_exc=True,
        )

        target_id = target_config["target_id"]

        # Process coord properly.
        ra = target_config.pop("ra", None)  # so we can replace with 'coord'
        dec = target_config.pop("dec", None)  # so we can replace with 'coord'
        if len(str(ra).split(":")) == 3 and len(str(dec).split(":")) == 3:
            logger.info(f"interpret ({ra}, {dec}) as HH:MM:SS.ss and +DD:MM:SS.ss")
            coord = SkyCoord(ra=ra, dec=dec, unit=(u.hourangle, u.deg))
        else:
            coord = SkyCoord(ra=ra, dec=dec, unit="deg")
        target_config["coord"] = coord

        # Now do the creating/updating
        target = self.get(target_id)
        if target is not None:
            logger.info(f"{target_id} already in target list!")
            base_score = target_config.get("base_score", None)
            if base_score is not None:
                logger.info(f"updating base_score of {target_id} to {base_score}")
                target.base_score = base_score
            target.update_coordinates(coord)
            alt_ids = target_config.get("alt_ids", {})
            target.alt_ids.update(alt_ids)
            opp_target = target_config.get("target_of_opportunity", True)
            target.target_of_opportunity = opp_target
        else:
            target = Target(**target_config)
            self.add_target(target)
        return target

    def remove_rejected_targets(
        self,
        target_id_list=None,
        t_ref=None,
    ) -> list[Target]:
        t_ref = t_ref or Time.now()

        if target_id_list is None:
            target_id_list = list(self.lookup.keys())

        removed_targets = []
        for target_id in target_id_list:
            target = self.get(target_id, None)
            if target is None:
                msg = f"can't remove non-existent target '{target_id}'"
                logger.warning(msg)
                warnings.warn(msg)
                continue
            last_score = target.get_latest_science_score()  # at no_observatory.
            if last_score is None:
                msg = f"in remove_rejected: {target_id} has no score"
                logger.warning(msg)
                warnings.warn(UserWarning(msg))
                continue
            if np.isfinite(last_score):
                continue  # it can stay...
            target = self.pop(target_id)
            removed_targets.append(target)
            assert target_id not in self.id_mapping
            assert target_id not in self.lookup
        return removed_targets

    def consolidate_targets(
        self,
        seplimit=5 * u.arcsec,
        survivor: str = "oldest",
        merge_histories: bool = False,
        warn_overwrite: bool = True,
        sort: bool = None,
    ):
        """
        Merge targets within `seplimit` of each other. See `merge_targets` for
        `survivor`, `merge_histories`, `warn_overwrite` and (deprecated) `sort`.
        """
        logger.info("find duplicated targets and merge...")
        survivor = survivor_from_deprecated_sort(survivor, sort)
        if survivor is not None and survivor not in SURVIVOR_CHOICES:
            msg = f"survivor={survivor!r}: use one of {SURVIVOR_CHOICES} or None"
            raise ValueError(msg)

        target_ids = []
        coord_list = []
        for target_id, target in self.lookup.items():
            target_ids.append(target_id)
            if target.coord is None:
                continue
            coord_list.append(target.coord)

        if len(coord_list) == 0:
            logger.info("no targets in target_lookup to consolidate")
            return

        coords = SkyCoord(coord_list)
        grouped_indices = group_nearby_coordinates(coords, seplimit=seplimit)

        target_groups = [[target_ids[ii] for ii in group] for group in grouped_indices]

        N_matches = sum(len(g) > 1 for g in target_groups)
        logger.info(f"merge {N_matches} groups of targets")
        for group in target_groups:
            if len(group) == 1:
                # don't bother with merge of one target alone.
                continue
            targets_to_merge = []
            ids_to_merge = []
            for target_id in group:
                if target_id in ids_to_merge:
                    logger.warning(f"have already prepared {target_id} for merge!")
                    continue
                target_ii = self.pop(target_id)
                if target_ii is None:
                    logger.warning(f"{target_id} popped target is None!")
                    continue
                targets_to_merge.append(target_ii)
                ids_to_merge.append(target_id)
            merged = merge_targets(
                targets_to_merge,
                survivor=survivor,
                merge_histories=merge_histories,
                warn_overwrite=warn_overwrite,
            )
            self.add_target(merged)

        self.update_target_id_mappings(
            survivor=survivor, merge_histories=merge_histories
        )


def group_nearby_coordinates(coords: SkyCoord, seplimit=5 * u.arcsec) -> list:
    """Given a SkyCoord object (array-like), return lists of target groups that
    are "connected" (within seplim).

    Not suitable for large groups >~100, as it uses recursive search, can possibly
    raise RecursionError

    Parameters
    ----------
    coords : `astropy.coordinates.SkyCoord`
        array-like coords of all of coords to be sorted into groups.
    seplimit : `astropy.units.Quantity`, default=<Quantity 5. arcsec>

    Returns
    -------
    components : `list[list[int]]`
        list of lists: each sublist contains the indexes into `coords` which make
        up one connected group.
        Every index is included exactly once (ie. there are some sublists which
        contain a single index, meaning that they are not grouped with any other
        targets)

    Example
    -------
    targets which are close on sky T1-T2-T3 /// T4-T5 /// T6,\n
    returns [[0,1,2], [3,4], [5]]
    """

    if not isinstance(coords, SkyCoord):
        raise TypeError(f"coords should be (array-like) SkyCoord, not {type(coords)}")

    t1, t2, sep, _ = search_around_sky(coords, coords, seplimit=seplimit)
    # second return (idx2) should be identical, last return is sep3d (irrel)

    edges = defaultdict(set)
    for ii, (e1, e2) in enumerate(zip(t1, t2)):
        edges[e1].add(e2)
        edges[e2].add(e1)

    visited = {vert: False for vert in set(edges.keys())}

    components = []
    for vert in visited.keys():
        if visited[vert] is False:
            connected = []  # connected component
            connected = dfs_util(connected, vert, edges, visited)
            components.append(connected)
    return components


def dfs_util(connected: list, vert: int, edges: dict, visited: dict, depth=0):
    """Depth First Search recursion to find
    connected components in undirected graph"""
    visited[vert] = True
    connected.append(vert)

    for next_vert in edges[vert]:
        if visited[next_vert] is False:
            connected = dfs_util(connected, next_vert, edges, visited, depth=depth + 1)
    return connected


def merge_target_histories(survivor_target: Target, other_target: Target):
    """Add other_target's score/rank history entries into survivor_target's."""
    survivor_target.science_score_history = merge_history_entries(
        survivor_target.science_score_history, other_target.science_score_history
    )
    survivor_target.science_rank_history = merge_history_entries(
        survivor_target.science_rank_history, other_target.science_rank_history
    )
    for obs_name, history in other_target.obs_score_history.items():
        survivor_target.obs_score_history[obs_name] = merge_history_entries(
            survivor_target.obs_score_history.get(obs_name, []), history
        )
    for obs_name, history in other_target.obs_rank_history.items():
        survivor_target.obs_rank_history[obs_name] = merge_history_entries(
            survivor_target.obs_rank_history.get(obs_name, []), history
        )


def merge_history_entries(survivor_history: list, other_history: list) -> list:
    """
    Combine two histories of (value, mjd) tuples. Keep every survivor entry;
    add other entries only at mjds the survivor has no entry for.
    Returns a new list, sorted by mjd.
    """
    survivor_mjds = set(mjd for value, mjd in survivor_history)
    extra_entries = [entry for entry in other_history if entry[1] not in survivor_mjds]
    return sorted(list(survivor_history) + extra_entries, key=lambda entry: entry[1])


SURVIVOR_CHOICES = ("oldest", "highest_score")


def survivor_from_deprecated_sort(survivor: str, sort: bool = None) -> str:
    """Map the deprecated `sort` argument onto `survivor`."""
    if sort is None:
        return survivor
    msg = (
        "'sort' is deprecated: use survivor='oldest' (sort=True) "
        "or survivor=None (sort=False)"
    )
    warnings.warn(DeprecationWarning(msg), stacklevel=3)
    return "oldest" if sort else None


def latest_finite_science_score(target: Target) -> float:
    """Latest science score, or None if the target is unscored or non-finite."""
    score = target.get_latest_science_score()
    if score is None or not np.isfinite(score):
        return None
    return score


def order_targets_for_merge(targets: list[Target], survivor: str = "oldest"):
    """
    Return `targets` ordered so that the survivor is first.

    survivor="oldest": by creation_time.
    survivor="highest_score": highest finite latest science score first, then
        oldest. Unscored and non-finite (eg. rejected) targets come last.
    survivor=None: keep the order given.
    """
    if survivor is None:
        return list(targets)
    if survivor == "oldest":
        return sorted(targets, key=lambda target: target.creation_time.mjd)
    if survivor == "highest_score":

        def sort_key(target: Target):
            score = latest_finite_science_score(target)
            has_score = score is not None
            return (not has_score, -(score or 0.0), target.creation_time.mjd)

        return sorted(targets, key=sort_key)
    msg = f"survivor={survivor!r}: use one of {SURVIVOR_CHOICES} or None"
    raise ValueError(msg)


def merge_targets(
    targets: list[Target],
    survivor: str = "oldest",
    merge_histories: bool = False,
    warn_overwrite: bool = True,
    sort: bool = None,
):
    """
    Merge all target data into a single target.
    The survivor (see `survivor`) keeps its target_id, coord, creation_time and,
    by default, its own score/rank histories. target_data and alt_ids from the
    others are added sequentially (overwriting, with a warning). models and
    compiled_lightcurve from the others only fill gaps.

    Parameters
    ----------
    targets: list or tuple
        a list or tuple of any number of targets, with N>0.
        target_data from each will be combined into a single `Target`.
    survivor: str or None, default "oldest"
        which target survives: "oldest" (by creation_time), "highest_score"
        (latest finite science score; unscored targets last, ties to the oldest),
        or None to keep the first target in the list as given.
    merge_histories: bool, default False
        if True, add the others' score/rank history entries at mjds where the
        survivor has none. If False, the survivor keeps only its own histories.
    warn_overwrite: bool, default True
        warn when target_data from a later target overwrites an earlier one.
    sort: bool, deprecated
        use survivor="oldest" (sort=True) or survivor=None (sort=False).

    """

    if len(targets) == 0:
        raise ValueError("len of 'targets' must be >0")
    if any([not isinstance(t, Target) for t in targets]):
        raise NotATargetError(f"Some targets are not Targets!\n{targets}")

    survivor = survivor_from_deprecated_sort(survivor, sort)
    targets = order_targets_for_merge(targets, survivor=survivor)

    merged_target = targets[0]
    for target in targets[1:]:
        for key, target_data in target.target_data.items():
            if key in merged_target.target_data:
                msg = (
                    f"In {merged_target.target_id}/{target.target_id} merge:"
                    f"overwriting existing {key} target_data "
                )
                if warn_overwrite:
                    warnings.warn(DuplicateDataWarning(msg))
            merged_target.target_data[key] = target_data
        if target.target_of_opportunity:
            merged_target.target_of_opportunity = True
        merged_target.base_score = max(merged_target.base_score, target.base_score)

        for alt_key, alt_id in target.alt_ids.items():
            existing_alt_id = merged_target.alt_ids.get(alt_key, None)
            if existing_alt_id is not None and alt_id != existing_alt_id:
                msg = (
                    f"In {merged_target.target_id}/{target.target_id} merge: "
                    f"overwrite alt_id={existing_alt_id} with key={alt_key}"
                )
                logger.warning(msg)
                warnings.warn(DuplicateDataWarning(msg))
            merged_target.alt_ids[alt_key] = alt_id

        merged_target.info_messages.extend(target.info_messages)
        merged_target.sudo_messages.extend(target.sudo_messages)

        if merge_histories:
            merge_target_histories(merged_target, target)

        for model_key, model in target.models.items():
            if model_key in merged_target.models:
                continue
            merged_target.models[model_key] = model
            if model_key in target.models_t_ref:
                merged_target.models_t_ref[model_key] = target.models_t_ref[model_key]
        if merged_target.compiled_lightcurve is None:
            merged_target.compiled_lightcurve = target.compiled_lightcurve

        if target.last_message_time is not None:
            if (
                merged_target.last_message_time is None
                or target.last_message_time > merged_target.last_message_time
            ):
                merged_target.last_message_time = target.last_message_time
        merged_target.updated = merged_target.updated or target.updated
        merged_target.send_updates = merged_target.send_updates or target.send_updates
    target_ids = [t.target_id for t in targets]
    target_ids_str = ", ".join(target_ids)
    merged_target.info_messages.append(f"merged targets: {target_ids_str}")

    return merged_target
