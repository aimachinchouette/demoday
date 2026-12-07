"""Read original inputs from the migrated MLflow experiment without changing original IDs."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256

from mlflow.tracking import MlflowClient

PARTITION_ID = "4b5625fa6e89498b9925ab12ebdd30a2"
CLEANING_ID = "41f7e750d01e44a2b0048cc696eca679"
MEMBERSHIP_HASH = "1f412904625a61a34da8109a96ebe9289b8ef6effe3ee47477313a831f53a643"
_MAPPING = {}


def resolved_sources():
    return dict(_MAPPING)


class SourceClient:
    """Only expose read operations; keep historical parent IDs in the code."""
    def __init__(self, client, experiment_id):
        self.client = client
        self.experiment_id = str(experiment_id)
        self.cache = {}

    def _candidates(self, original_id):
        if original_id == PARTITION_ID:
            predicate = "tags.partition_status = 'frozen'"
            override = os.getenv("LINGORANK_PARTITION_RUN_ID")
        elif original_id == CLEANING_ID:
            predicate = "tags.`research.experiment` = 'D03'"
            override = os.getenv("LINGORANK_CLEANING_RUN_ID")
        else:
            raise ValueError(f"Unsupported original parent run: {original_id}")
        if override:
            return [self.client.get_run(override)]
        result = []
        token = None
        while True:
            page = self.client.search_runs([self.experiment_id], filter_string=predicate, max_results=100, page_token=token)
            result.extend(page)
            token = getattr(page, "token", None)
            if not token:
                return result

    def _resolve(self, original_id):
        if original_id in self.cache:
            return self.cache[original_id]
        candidates = []
        for run in self._candidates(original_id):
            if (str(run.info.experiment_id) != self.experiment_id or run.info.status != "FINISHED"
                    or run.data.tags.get("execution.complete") != "true"):
                continue
            if original_id == PARTITION_ID:
                if run.data.tags.get("partition_status") != "frozen":
                    continue
                with TemporaryDirectory() as temp:
                    p = Path(self.client.download_artifacts(run.info.run_id, "partition_audit/membership.json", temp))
                    if sha256(p.read_bytes()).hexdigest() != MEMBERSHIP_HASH:
                        continue
            else:
                if (run.data.tags.get("research.experiment") != "D03" or
                        run.data.params.get("partition_run_id") != PARTITION_ID):
                    continue
            candidates.append(run)
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one matching source for {original_id}; found {[r.info.run_id for r in candidates]}. Set the appropriate source run ID explicitly; do not generate a different split.")
        run = candidates[0]
        self.cache[original_id] = run
        _MAPPING[original_id] = run.info.run_id
        print(f"Source {original_id} -> {run.info.run_id}")
        return run

    def get_run(self, run_id):
        return self._resolve(run_id)

    def download_artifacts(self, run_id, path, dst_path=None):
        return self.client.download_artifacts(self._resolve(run_id).info.run_id, path, dst_path)


def source_client():
    uri = os.environ.get("LINGORANK_SOURCE_TRACKING_URI")
    if not uri:
        raise RuntimeError("Set LINGORANK_SOURCE_TRACKING_URI to the shared research MLflow address.")
    experiment = os.environ.get("LINGORANK_SOURCE_EXPERIMENT_ID", "5")
    return SourceClient(MlflowClient(tracking_uri=uri), experiment)


def main():
    client = source_client()
    for original in (PARTITION_ID, CLEANING_ID):
        client.get_run(original)
    print("Both original input runs located.")


if __name__ == "__main__":
    main()
