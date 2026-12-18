import json
from pathlib import Path


class ExperimentLogger:
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.config_path = self.output_dir / "config.json"

    def save_config(self, config: dict) -> None:
        with self.config_path.open("w") as f:
            json.dump(config, f, indent=2, default=str)

    def log(self, metrics: dict) -> None:
        with self.metrics_path.open("a") as f:
            f.write(json.dumps(metrics) + "\n")

        print(json.dumps(metrics), flush=True)
