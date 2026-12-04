import json
from pathlib import Path
from typing import Callable

import polars as pl

from ..core.artefact import DataFrameLoadTask

type SectionExtractInfo = tuple[Callable[[dict], list[dict] | None], str]


def _normalise_metric(metric: str) -> str:
    """
    Normalise a raw libxo metric name for the `vmstat_metric` column.

    Names are lowercased and spaces/dashes are replaced by underscores, so that
    configuration filters and derived metric expressions reference stable names.

    :param metric: Metric name as found in the libxo record.
    :return: The normalised metric name.
    """
    return metric.lower().replace(" ", "_").replace("-", "_")


def _section_records(
    data: dict, report_key: str, records_key: str
) -> list[dict] | None:
    """
    Look up a vmstat report record list in a parsed snapshot document.

    :param data: Parsed libxo document.
    :param report_key: Key of the report within the "vmstat" wrapper, e.g.
        "malloc-statistics".
    :param records_key: Key of the record list within the report, e.g. "memory".
    :return:
        The record objects, an empty list if the report is present without a
        record list, or None if the report is absent: a snapshot only contains
        the reports that were requested on the command line.
    """
    wrapper = data["vmstat"]
    if report_key not in wrapper:
        return None
    report = wrapper[report_key]
    records = report.get(records_key) if isinstance(report, dict) else None
    if not isinstance(records, list):
        return []
    return [record for record in records if isinstance(record, dict)]


def _malloc_records(data: dict) -> list[dict] | None:
    """
    Extract the kmalloc type records (`vmstat -m`) from a parsed snapshot.

    :param data: Parsed libxo document.
    :return: The malloc type records, see `_section_records`.
    """
    return _section_records(data, "malloc-statistics", "memory")


def _uma_records(data: dict) -> list[dict] | None:
    """
    Extract the UMA zone records (`vmstat -z`) from a parsed snapshot.

    :param data: Parsed libxo document.
    :return: The UMA zone records, see `_section_records`.
    """
    return _section_records(data, "memory-zone-statistics", "zone")


class IngestVMStat(DataFrameLoadTask):
    """
    Load libxo JSON vmstat snapshots into a long-form dataframe.

    One row is produced per (snapshot file, section, entry, metric), with columns:
     - `vmstat_section`: vmstat report the entry belongs to, e.g. "malloc", "uma".
     - `vmstat_name`: entry identifier within the section, i.e. malloc type name
       or UMA zone name, kept verbatim.
     - `vmstat_metric`: normalised metric name, see `_normalise_metric`.
     - `value`: numeric metric value.
    The `dataset_id`, parameterization and `iteration` index columns are added by
    the inherited loader machinery.
    """

    task_namespace = "vmstat"
    task_name = "ingest"

    #: Columns identifying a vmstat entry within one snapshot, i.e. the key of
    #: the long-form data. This is the single definition of the entry key, shared
    #: by the loader duplicate aggregation, the delta join and the plot task.
    VMSTAT_KEY_COLUMNS = ["vmstat_section", "vmstat_name", "vmstat_metric"]

    #: Schema of the loaded data, before the inherited index columns are added.
    VMSTAT_SCHEMA = {
        **{column: pl.String for column in VMSTAT_KEY_COLUMNS},
        "value": pl.Float64,
    }

    #: Known vmstat report sections, mapping the `vmstat_section` value to the
    #: function extracting the section record list from the parsed document and to
    #: the record field holding the entry identifier (`vmstat_name` value).
    VMSTAT_SECTIONS: dict[str, SectionExtractInfo] = {
        "malloc": (_malloc_records, "type"),
        "uma": (_uma_records, "name"),
    }

    #: Non-additive metrics: repeated entry instances keep the first value instead
    #: of being summed.
    VMSTAT_FIRST_FIELDS = {"size", "limit"}

    @property
    def data_columns(self) -> list[str]:
        return ["value"]

    def _load_one(self, path: Path) -> pl.DataFrame:
        """
        Load a single vmstat snapshot into a long-form dataframe.

        :param path: Path of the libxo JSON snapshot.
        :return: A dataframe with the schema of `VMSTAT_SCHEMA`.
        """
        try:
            with open(path, "r") as snapshot_file:
                snapshot = json.load(snapshot_file)
        except json.JSONDecodeError:
            self.logger.error("Failed to parse vmstat snapshot %s: invalid JSON", path)
            raise RuntimeError("Invalid vmstat snapshot")

        if not isinstance(snapshot, dict):
            self.logger.error(
                "Unexpected vmstat snapshot structure in %s: root is not an object",
                path,
            )
            raise RuntimeError("Invalid vmstat snapshot")
        wrapper = snapshot.get("vmstat")
        if not isinstance(wrapper, dict):
            self.logger.error(
                "Unexpected vmstat snapshot structure in %s: 'vmstat' is %s,"
                " expected an object",
                path,
                type(wrapper).__name__,
            )
            raise RuntimeError("Invalid vmstat snapshot")
        self.logger.debug(
            "vmstat snapshot %s was recorded by libxo version %s",
            path,
            snapshot.get("__version"),
        )

        rows = self._parse_sections(snapshot, path)
        df = pl.DataFrame(rows, schema=self.VMSTAT_SCHEMA)
        return self._aggregate_duplicates(df)

    def _parse_sections(self, snapshot: dict, path: Path) -> list[dict]:
        """
        Parse every known vmstat report section present in a snapshot.

        Reports missing from the snapshot are skipped: they were not requested on
        the command line. Report keys unknown to this loader are ignored with a
        debug log: the set of reports a kernel emits grows over time.

        :param snapshot: Parsed libxo document.
        :param path: Snapshot path, used for log context.
        :return: A list of row dictionaries.
        """
        wrapper = snapshot["vmstat"]
        for report in wrapper:
            if report not in self.VMSTAT_SECTIONS:
                self.logger.debug(
                    "Ignoring unknown vmstat report '%s' in %s", report, path
                )

        rows = []
        found_section = False
        for section, (extract_records, id_key) in self.VMSTAT_SECTIONS.items():
            records = extract_records(snapshot)
            if records is None:
                continue
            found_section = True
            rows.extend(self._parse_section(section, id_key, records))
        if not found_section:
            self.logger.error("No known vmstat report found in %s", path)
            raise RuntimeError("Invalid vmstat snapshot")
        return rows

    def _parse_section(
        self, section: str, id_key: str, records: list[dict]
    ) -> list[dict]:
        """
        Parse the records of a single vmstat report section.

        :param section: Section name, as used in the `vmstat_section` column.
        :param id_key: Record field holding the entry identifier.
        :param records: Raw libxo records of the section.
        :return: A list of row dictionaries.
        """
        rows = []
        for record in records:
            name = record.get(id_key)
            if name is None:
                self.logger.warning(
                    "Skipping vmstat %s record without a '%s' identifier: %s",
                    section,
                    id_key,
                    record,
                )
                continue
            rows.extend(self._parse_record(section, name, id_key, record))
        return rows

    def _parse_record(
        self, section: str, name: str, id_key: str, record: dict
    ) -> list[dict]:
        """
        Parse the metrics of a single vmstat section record.

        Non-numeric metrics are skipped: malloc records carry their bucket sizes
        as a list, which has no meaningful scalar delta representation.

        :param section: Section name, as used in the `vmstat_section` column.
        :param name: Entry identifier, as used in the `vmstat_name` column.
        :param id_key: Record field holding the entry identifier, not a metric.
        :param record: Raw libxo record.
        :return: A list of row dictionaries.
        """
        rows = []
        for metric, raw_value in record.items():
            if metric == id_key:
                continue
            if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                self.logger.debug(
                    "Skipping non-numeric vmstat %s.%s.%s value %s",
                    section,
                    name,
                    metric,
                    raw_value,
                )
                continue
            rows.append(
                {
                    "vmstat_section": section,
                    "vmstat_name": name,
                    "vmstat_metric": _normalise_metric(metric),
                    "value": float(raw_value),
                }
            )
        return rows

    def _aggregate_duplicates(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Collapse the records of repeated entry instances into single rows.

        Repeated entry identifiers are real: the kernel reports one record per
        allocator or pool instance, e.g. `vm pgcache` three times. Additive
        metrics are summed across instances; the non-additive metrics listed in
        `VMSTAT_FIRST_FIELDS` keep the first instance value, and instances that
        disagree are reported at debug level.

        :param df: Parsed rows, in snapshot order.
        :return: A dataframe with unique (section, name, metric) keys.
        """
        key = self.VMSTAT_KEY_COLUMNS
        duplicated = df.group_by(key).len().filter(pl.col("len") > 1)
        if duplicated.is_empty():
            return df
        self.logger.debug(
            "Aggregating duplicate vmstat entries: %s",
            duplicated.select("vmstat_section", "vmstat_name").unique().to_dicts(),
        )

        first_field = pl.col("vmstat_metric").is_in(self.VMSTAT_FIRST_FIELDS)
        disagreeing = (
            df.filter(first_field)
            .group_by(key)
            .agg(pl.col("value").n_unique().alias("_distinct_values"))
            .filter(pl.col("_distinct_values") > 1)
            .drop("_distinct_values")
        )
        if not disagreeing.is_empty():
            self.logger.debug(
                "Instance values disagree for non-additive vmstat metrics: %s",
                disagreeing.to_dicts(),
            )

        return df.with_columns(
            pl.when(first_field)
            .then(pl.col("value").first().over(key))
            .otherwise(pl.col("value").sum().over(key))
            .alias("value")
        ).unique(subset=key, keep="first", maintain_order=True)
