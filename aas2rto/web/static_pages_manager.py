from __future__ import annotations

import hashlib
import json
import os
import requests
import shutil
import subprocess
import time
from logging import getLogger
from pathlib import Path

import tqdm

import pandas as pd

from jinja2 import Environment, FileSystemLoader

from astropy.time import Time

from aas2rto.outputs.outputs_manager import OutputsManager
from aas2rto.path_manager import PathManager
from aas2rto.target import Target
from aas2rto.exc import UnexpectedKeysError, UnknownPublisherError
from aas2rto.web.publishers import BasePublisher, PublisherResult, publisher_registry
from aas2rto.utils.config import check_unexpected_config_keys
from aas2rto.utils.common import format_link_as_html
from aas2rto.utils.files import calc_file_age

logger = getLogger(__name__.split(".")[-1])


def h2_header_formatter(text: str):
    return f"<h2>{text}</h2>"


class StaticPagesManager:

    default_config = {
        "publish_interval": 1800.0,
        "minimum_score": 0.0,
        "redirects": True,
        "publishers": None,  # One (optional) section per registered publisher
    }
    config_comments = {
        "publish_interval": "Unused, for now",
        "minimum_score": "Skip pages for targets with a science score below this",
        "redirects": "Also write a page for each alt. ID, redirecting to the target",
    }

    def __init__(
        self, config: dict, outputs_manager: OutputsManager, path_manager: PathManager
    ):
        self.config = self.default_config.copy()
        self.config.update(config)
        self.check_for_misplaced_publisher_configs()  # Before generic check: clearer.
        check_unexpected_config_keys(
            self.config, self.default_config, name="web.static_pages", raise_exc=True
        )

        self.outputs_manager = outputs_manager
        self.path_manager = path_manager

        self.web_base_path = self.path_manager.web_path / "static"
        self.index_path = self.web_base_path / "index.html"
        self.web_im_path = self.web_base_path / "im"
        self.web_lists_path = self.web_base_path / "lists"
        self.web_target_path = self.web_base_path / "target"

        self.logger = getLogger("static_pages")
        self.logger.info("init static pages manager")

        self.initialize_publishers()

        self.create_web_directories()  # Do this last - allow for possible clone.

        self.web_environment = Environment(
            loader=FileSystemLoader(self.path_manager.web_templates_path)
        )  # jinja2 setup.

        self.last_git_publish = 0.0
        self.last_vercel_publish = 0.0

    def create_web_directories(self):
        self.web_base_path.mkdir(exist_ok=True, parents=True)
        self.web_im_path.mkdir(exist_ok=True, parents=True)

        self.web_lists_path.mkdir(exist_ok=True, parents=True)

        self.web_target_path = self.web_base_path / "target"
        self.web_target_path.mkdir(exist_ok=True, parents=True)

    def check_for_misplaced_publisher_configs(self):
        # Publisher configs used to live directly in web.static_pages
        misplaced = [
            key
            for key in self.config
            if key in publisher_registry and key not in self.default_config
        ]
        if misplaced:
            misplaced_str = ", ".join(f"'{key}'" for key in misplaced)
            msg = (
                f"\033[31;1m{misplaced_str} in web.static_pages\033[0m: "
                f"publisher configs should be in web.static_pages.publishers"
            )
            logger.error(msg)  # module logger: self.logger is not set up yet.
            raise UnexpectedKeysError(msg)

    def check_for_unknown_publisher_configs(self, publisher_configs: dict):
        unknown_publisher_configs = check_unexpected_config_keys(
            publisher_configs.keys(),
            publisher_registry.all(),
            warn=False,
            name="web.static_pages.publishers",
        )
        if len(unknown_publisher_configs):
            unknown_str = ", ".join(f"'{x}'" for x in unknown_publisher_configs)
            registered_str = (
                ", ".join(f"'{x}'" for x in publisher_registry.all()) or "--empty--"
            )
            msg = (
                f"\033[31;1mUnknown publisher config(s)\033[0m:\n    {unknown_str}\n"
                f"Currently in registry:\n    {registered_str}\n"
                f"Did you remember to register your publisher "
                f"(and import it in aas2rto/web/publishers/__init__.py)?"
            )
            self.logger.error(msg)
            raise UnknownPublisherError(msg)

    def initialize_publishers(self):
        self.publishers: dict[str, BasePublisher] = {}
        self.last_publisher_results: dict[str, PublisherResult] = {}

        # .get(name, {}) gives None for "name: " with no value in yaml, so 'or'
        publisher_configs: dict = self.config["publishers"] or {}
        self.check_for_unknown_publisher_configs(publisher_configs)

        for publisher_name, PublisherClass in publisher_registry.all().items():
            publisher_config: dict = publisher_configs.get(publisher_name) or {}
            use_publisher = publisher_config.pop("use", True)
            if publisher_config and use_publisher:
                publisher = PublisherClass(publisher_config, self.web_base_path)
                self.publishers[publisher_name] = publisher
            else:
                self.logger.info(f"not using {publisher_name} publisher")

        git_publisher = self.publishers.get("git")
        vercel_publisher = self.publishers.get("vercel")
        if git_publisher and vercel_publisher:
            if vercel_publisher.config.get("use_direct_deployment", False):
                msg = (
                    "Static pages config:\n"
                    "    - \033[33;1mgit_publisher\033[0m\n"
                    "           AND\n"
                    "    - \033[33;1mdirect_deployments with vercel_publisher\033[0m\n"
                    "Is this correct?"
                )
                self.logger.error(msg)

    def _get_sci_ranked_page_path(self):
        return self.web_lists_path / "sci_ranked.html"

    def _get_sci_ranked_list_url(self):
        return self._get_sci_ranked_page_path().relative_to(self.web_base_path)

    def _get_obs_ranked_page_path(self, obs_name: str):
        return self.web_lists_path / f"{obs_name}_ranked.html"

    def _get_obs_ranked_list_url(self, obs_name: str):
        return self._get_obs_ranked_page_path(obs_name).relative_to(self.web_base_path)

    def _get_obs_visible_page_path(self, obs_name: str):
        return self.web_lists_path / f"{obs_name}_visible.html"

    def _get_obs_visible_list_url(self, obs_name: str):
        return self._get_obs_visible_page_path(obs_name).relative_to(self.web_base_path)

    def _get_target_page_path(self, target_id: str):
        return self.web_target_path / f"{target_id}.html"

    def _get_target_page_url(self, target_id: str):
        return self._get_target_page_path(target_id).relative_to(self.web_base_path)

    def build_webpages(self, t_ref: Time = None):
        t_ref = t_ref or Time.now()

        self.build_index_page(t_ref=t_ref)

        self.build_science_ranked_page(t_ref=t_ref)
        self.build_obs_ranked_pages(t_ref=t_ref)
        self.build_obs_visible_pages(t_ref=t_ref)

        targets_skipped = []
        target_pages_built = 0
        for target_id, target in self.outputs_manager.target_lookup.items():

            last_science_score = target.get_latest_science_score()
            if last_science_score < self.config["minimum_score"]:
                targets_skipped.append(target_id)
                continue

            target_page_path = self._get_target_page_path(target_id)

            page_age = calc_file_age(target_page_path, t_ref=t_ref)  # in DAYS
            page_old = page_age > 1.0

            if not target_page_path.exists() or target.updated or page_old:
                self.build_webpage_for_target(target, t_ref=t_ref)

                if self.config["redirects"]:
                    self.build_redirect_pages_for_target(target)
                target_pages_built = target_pages_built + 1

        self.logger.info(
            f"skip web pages for {len(targets_skipped)} targets with low score"
        )

        if target_pages_built > 0:
            self.logger.info(f"built target pages for {target_pages_built}")

    def build_index_page(self, t_ref: Time = None):
        t_ref = t_ref or Time.now()
        t_str = t_ref.strftime("%H:%M %a, %d %b %Y")

        rank_history_fig_path = self.path_manager.outputs_path / "rank_histories.png"
        web_fig_path = self.web_im_path / f"{rank_history_fig_path.name}"
        if rank_history_fig_path.exists():
            shutil.copy2(rank_history_fig_path, web_fig_path)
            im_path = f"../{web_fig_path.relative_to(self.web_base_path)}"
        else:
            im_path = None

        page_data = dict(
            science_ranked_url=self._get_sci_ranked_list_url(),
            rank_history_fig_path=im_path,
            obs_ranked_url_lookup={},
            obs_visible_url_lookup={},
            update_time_str=t_str,
        )
        for obs_name in self.outputs_manager.obs_ranked_lists.keys():
            page_data["obs_ranked_url_lookup"][obs_name] = (
                self._get_obs_ranked_list_url(obs_name)
            )
        for obs_name in self.outputs_manager.obs_ranked_lists.keys():
            page_data["obs_visible_url_lookup"][obs_name] = (
                self._get_obs_visible_list_url(obs_name)
            )

        template = self.web_environment.get_template("index.html")
        rendered_page = template.render(page_data)

        with open(self.index_path, "w+") as f:
            f.writelines(rendered_page)

    def row_data_from_df(self, df: pd.DataFrame):
        row_data = []
        for idx, row in df.iterrows():
            target_id = row["target_id"]

            data = []
            for key, val in row.items():
                if key == "target_id":
                    continue
                if isinstance(val, bool):
                    row_val = "\u2713" if val else ""
                if isinstance(val, float):
                    row_val = f"{val:.2e}"
                else:
                    row_val = val

                data.append(row_val)

            target_page_url = f"../{self._get_target_page_url(target_id)}"
            row = {
                "idx": idx,
                "target_id": target_id,
                "target_page_url": target_page_url,
                "data": data,
            }
            row_data.append(row)
        return row_data

    def build_science_ranked_page(self, t_ref: Time = None):
        t_ref = t_ref or Time.now()
        t_str = t_ref.strftime("%H:%M %a, %d %b %Y")

        df = self.outputs_manager.science_ranked_list
        page_data = dict(
            title="Science ranked",
            page_header=f"Targets ranked by science score",
            column_names=list(df.columns),
            row_data=self.row_data_from_df(df),
            index_url="../index.html",
            update_time_str=t_str,
        )

        template = self.web_environment.get_template("list.html")
        rendered_page = template.render(page_data)

        list_page_path = self._get_sci_ranked_page_path()
        with open(list_page_path, "w+") as f:
            f.writelines(rendered_page)

    def build_obs_ranked_pages(self, t_ref: Time = None):
        t_ref = t_ref or Time.now()
        t_str = t_ref.strftime("%H:%M %a, %d %b %Y")

        for obs_name, df in self.outputs_manager.obs_ranked_lists.items():

            page_data = dict(
                title=f"{obs_name} ranked",
                page_header=f"Ranked targets at {obs_name}",
                column_names=list(df.columns),
                row_data=self.row_data_from_df(df),
                index_url="../index.html",
                update_time_str=t_str,
            )

            template = self.web_environment.get_template("list.html")
            rendered_page = template.render(page_data)

            list_page_path = self._get_obs_ranked_page_path(obs_name)
            with open(list_page_path, "w+") as f:
                f.writelines(rendered_page)

    def build_obs_visible_pages(self, t_ref: Time = None):
        t_ref = t_ref or Time.now()
        t_str = t_ref.strftime("%H:%M %a, %d %b %Y")

        for obs_name, df in self.outputs_manager.obs_visible_lists.items():
            page_data = dict(
                title=f"{obs_name} visible",
                page_header=f"Visible targets at {obs_name}",
                column_names=list(df.columns),
                row_data=self.row_data_from_df(df),
                index_url="../index.html",
                update_time_str=t_str,
            )
            template = self.web_environment.get_template("list.html")
            rendered_page = template.render(page_data)

            list_page_path = self._get_obs_visible_page_path(obs_name)
            with open(list_page_path, "w+") as f:
                f.writelines(rendered_page)

    def build_webpage_for_target(self, target: Target, t_ref: Time = None):
        t_ref = t_ref or Time.now()
        t_str = t_ref.strftime("%H:%M %a, %d %b %Y")

        if target.lc_fig_path is not None:
            lc_name = target.lc_fig_path.name
            web_lc_fig_path = self.web_im_path / f"{lc_name}"
            if target.lc_fig_path.exists():
                shutil.copy2(target.lc_fig_path, web_lc_fig_path)
            im_path = f"../{web_lc_fig_path.relative_to(self.web_base_path)}"
            rel_lc_path = im_path
        else:
            rel_lc_path = ""

        rel_vis_paths = []
        for obs, vis_path in target.vis_fig_paths.items():
            web_vis_path = self.web_im_path / f"{vis_path.name}"
            if vis_path.exists():
                shutil.copy2(vis_path, web_vis_path)

            im_path = f"../{web_vis_path.relative_to(self.web_base_path)}"
            rel_vis_paths.append(im_path)

        additional_path_list = []
        for fig_name, additional_fig_path in target.additional_fig_paths.items():
            web_fig_path = self.web_im_path / f"{additional_fig_path.name}"
            if additional_fig_path.exists():
                shutil.copy2(additional_fig_path, web_fig_path)
            im_path = f"../{web_fig_path.relative_to(self.web_base_path)}"
            additional_path_list.append(im_path)

        target_info_lines = target.get_info_lines(
            header_formatter=h2_header_formatter,
            link_formatter=format_link_as_html,
        )

        page_data = dict(
            target_id=target.target_id,
            target_info_lines=target_info_lines,
            lc_fig_path=rel_lc_path,
            vis_fig_path_list=rel_vis_paths,
            additional_fig_path_list=additional_path_list,
            index_url="../index.html",  # need relative link....
            update_time_str=t_str,
        )

        template = self.web_environment.get_template("target.html")
        rendered_page = template.render(page_data)

        target_page_path = self._get_target_page_path(target.target_id)

        with open(target_page_path, "w+") as f:
            f.writelines(rendered_page)

    def build_redirect_pages_for_target(self, target: Target):

        for alt_key, alt_id in target.alt_ids.items():
            if alt_id == target.target_id:
                continue  # DON'T rewrite real page data with redirect - endless loop!
            template = self.web_environment.get_template("target_redirect.html")
            redirect_url = f"../{self._get_target_page_url(target.target_id)}"  # REL!
            page_data = dict(
                redirect_url=redirect_url,
                target_id=target.target_id,
            )
            rendered_page = template.render(page_data)
            redirect_page_path = self._get_target_page_path(alt_id)
            with open(redirect_page_path, "w+") as f:
                f.writelines(rendered_page)

    # def publish(self):
    #     for publisher_name, publisher in self.publishers.items():
    #         publisher.publish()

    def perform_all_tasks(self, t_ref: Time = None):
        t_ref = t_ref or Time.now()
        self.build_webpages(t_ref=t_ref)
        # self.publish()

        for publisher_name, publisher in self.publishers.items():
            result = publisher.perform_all_publisher_tasks()
            self.last_publisher_results[publisher_name] = result
            if not result.success:
                msg = f"publisher '{publisher_name}' failed:\n    {result.detail}"
                self.logger.warning(msg)
