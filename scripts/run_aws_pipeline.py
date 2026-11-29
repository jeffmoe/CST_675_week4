"""Run the whole SageMaker pipeline from a local machine and save every result under results/aws_run/.

Stages (resumable; finished stages are recorded in results/aws_run/state.json):
    smoke   4,096-step training job to check the image, requirements, data channel and metrics
    train   full 300,000-step training job
    tune    HyperparameterTuner: 6 jobs, 2 in parallel, maximizing val:reward
    eval    500 held-out shifts for the full job and the best tuning trial (runs locally)
    metrics CloudWatch metrics, tuning trials, billable time, and S3 artifacts -> results/aws_run/
    deploy  real-time endpoint with data capture, 5 test requests, latency, captured records,
            serverless endpoint test; both endpoints are deleted at the end of the stage

Usage:
    python scripts/run_aws_pipeline.py --profile cst675 --bucket sagemaker-surge-pricing-<account> \
        --role arn:aws:iam::<account>:role/SageMakerSurgePricingExecutionRole [--stages smoke,train,...]

Delete everything afterwards with scripts/cleanup_aws.py.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

os.environ.setdefault("SAGEMAKER_SUPPRESS_V2_WARNING", "1")

import boto3  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sagemaker  # noqa: E402
from sagemaker import image_uris  # noqa: E402
from sagemaker.analytics import HyperparameterTuningJobAnalytics, TrainingJobAnalytics  # noqa: E402
from sagemaker.deserializers import JSONDeserializer  # noqa: E402
from sagemaker.model_monitor import DataCaptureConfig  # noqa: E402
from sagemaker.pytorch import PyTorch, PyTorchModel  # noqa: E402
from sagemaker.serializers import JSONSerializer  # noqa: E402
from sagemaker.serverless import ServerlessInferenceConfig  # noqa: E402
from sagemaker.tuner import ContinuousParameter, HyperparameterTuner  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "aws_run"
PREFIX = "surge-pricing"
STAGES = ["smoke", "train", "tune", "eval", "metrics", "deploy"]
IMAGE_TAGS = ["2.14-cpu-amzn2023-sagemaker", "2.14.0-cpu-amzn2023-sagemaker"]
FIELDS = ["Expected_Ride_Duration", "Vehicle_Type", "Customer_Loyalty_Status", "Location_Category", "Time_of_Booking"]
METRICS = [
    {"Name": "train:episode_reward", "Regex": r"episode_reward=([-0-9.eE+]+)"},
    *[{"Name": f"{split}:{name}", "Regex": rf"{split}_{name}=([-0-9.eE+]+)"}
      for split in ("val", "test") for name in ("reward", "revenue", "service_rate", "fairness_gap", "cap_share")],
]
TAGS = [{"Key": "project", "Value": "cst675-surge-pricing"}]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.boto = boto3.Session(profile_name=args.profile, region_name=args.region)
        self.sess = sagemaker.Session(boto_session=self.boto, default_bucket=args.bucket)
        self.sm = self.boto.client("sagemaker")
        self.s3 = self.boto.client("s3")
        self.train_s3 = f"s3://{args.bucket}/{PREFIX}/data/dynamic_pricing.csv"
        OUT.mkdir(parents=True, exist_ok=True)
        self.state_path = OUT / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        legacy = image_uris.retrieve("pytorch", args.region, version="2.8.0", py_version="py312",
                                     instance_type="ml.m5.xlarge", image_scope="training")
        self.registry = legacy.split("/")[0]

    def save(self, **kv) -> None:
        self.state.update(kv)
        self.state_path.write_text(json.dumps(self.state, indent=2, default=str))

    def image(self) -> str:
        return f"{self.registry}/pytorch:{self.state.get('image_tag', IMAGE_TAGS[0])}"

    def estimator(self, hyperparameters: dict, max_run: int, job_name: str) -> PyTorch:
        return PyTorch(
            entry_point="train.py", source_dir=str(ROOT / "src"), image_uri=self.image(), role=self.args.role,
            instance_count=1, instance_type=self.args.train_instance, hyperparameters=hyperparameters,
            metric_definitions=METRICS, base_job_name=job_name, max_run=max_run,
            output_path=f"s3://{self.args.bucket}/{PREFIX}/output", code_location=f"s3://{self.args.bucket}/{PREFIX}/code",
            environment={"PYTHONUNBUFFERED": "1"}, disable_profiler=True, debugger_hook_config=False,
            sagemaker_session=self.sess, tags=TAGS,
        )

    def describe(self, job: str) -> dict:
        return self.sm.describe_training_job(TrainingJobName=job)

    # ------------------------------------------------------------------ stages
    def smoke(self):
        for tag in IMAGE_TAGS:
            self.save(image_tag=tag)
            est = self.estimator({"total-timesteps": 4096, "eval-episodes": 10, "log-every": 10}, 900, "ppo-surge-smoke")
            log(f"Smoke test with image {self.image()}")
            try:
                est.fit({"train": self.train_s3}, wait=True, logs="None")
            except Exception as e:  # noqa: BLE001
                job = est.latest_training_job.name if est.latest_training_job else None
                reason = self.describe(job).get("FailureReason", str(e)) if job else str(e)
                log(f"Smoke job failed: {reason}")
                if "image" in reason.lower() or "manifest" in reason.lower() or "pull" in reason.lower():
                    continue
                raise
            d = self.describe(est.latest_training_job.name)
            self.save(smoke_job=d["TrainingJobName"])
            log(f"Smoke OK: {d['TrainingJobName']} billable {d.get('BillableTimeInSeconds')} s; "
                f"final metrics {[(m['MetricName'], round(m['Value'], 2)) for m in d.get('FinalMetricDataList', [])]}")
            return
        raise RuntimeError("No training image tag worked")

    def train(self):
        est = self.estimator({"total-timesteps": 300_000, "eval-episodes": 200, "log-every": 100}, self.args.max_run, "ppo-surge")
        log("Full training job starting")
        est.fit({"train": self.train_s3}, wait=True, logs="None")
        d = self.describe(est.latest_training_job.name)
        self.save(train_job=d["TrainingJobName"], train_model=d["ModelArtifacts"]["S3ModelArtifacts"])
        log(f"Training done: {d['TrainingJobName']} billable {d.get('BillableTimeInSeconds')} s")

    def tune(self):
        est = self.estimator({"total-timesteps": 300_000, "eval-episodes": 200, "log-every": 100}, self.args.max_run, "ppo-surge-trial")
        tuner = HyperparameterTuner(
            estimator=est, objective_metric_name="val:reward", objective_type="Maximize", metric_definitions=METRICS,
            hyperparameter_ranges={
                "learning-rate": ContinuousParameter(1e-4, 1e-3, scaling_type="Logarithmic"),
                "ent-coef": ContinuousParameter(0.0, 0.05, scaling_type="Linear"),
                "gamma": ContinuousParameter(0.95, 0.999, scaling_type="ReverseLogarithmic"),
            },
            strategy="Bayesian", max_jobs=6, max_parallel_jobs=self.args.max_parallel, early_stopping_type="Off", random_seed=42,
            base_tuning_job_name="ppo-surge-tune", tags=TAGS,
        )
        tuner.fit({"train": self.train_s3}, wait=False)
        name = tuner.latest_tuning_job.name
        self.save(tuning_job=name)
        log(f"Tuning job {name} started (6 jobs, {self.args.max_parallel} parallel, {self.args.train_instance})")
        tuner.wait()
        best = tuner.best_training_job()
        self.save(best_job=best, best_model=self.describe(best)["ModelArtifacts"]["S3ModelArtifacts"])
        log(f"Tuning done; best trial {best}")

    def _download(self, s3_uri: str, dest: Path) -> Path:
        bucket, key = s3_uri.replace("s3://", "").split("/", 1)
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / Path(key).name
        self.s3.download_file(bucket, key, str(path))
        return path

    def eval(self):
        for label, key in (("full", "train_model"), ("best", "best_model")):
            if key not in self.state:
                log(f"Skipping eval for {label}: no model recorded")
                continue
            tar = self._download(self.state[key], OUT / f"model_{label}")
            with tarfile.open(tar) as t:
                t.extractall(OUT / f"model_{label}", filter="data")
            log(f"Evaluating {label} model on 500 held-out shifts")
            subprocess.run([sys.executable, str(ROOT / "src" / "evaluate.py"), "--model", str(tar),
                            "--data", str(ROOT / "data" / "dynamic_pricing.csv"), "--episodes", "500",
                            "--out", str(OUT / f"eval_{label}")], check=True)

    def metrics(self):
        jobs = [self.state[k] for k in ("smoke_job", "train_job") if k in self.state]
        if "tuning_job" in self.state:
            trials = HyperparameterTuningJobAnalytics(self.state["tuning_job"], sagemaker_session=self.sess).dataframe()
            trials["BillableTimeInSeconds"] = [self.describe(n).get("BillableTimeInSeconds") for n in trials.TrainingJobName]
            trials.sort_values("FinalObjectiveValue", ascending=False).to_csv(OUT / "tuning_trials.csv", index=False)
            jobs += list(trials.TrainingJobName)
        frames, summary = [], []
        for job in jobs:
            d = self.describe(job)
            summary.append({"job": job, "status": d["TrainingJobStatus"], "billable_s": d.get("BillableTimeInSeconds"),
                            "training_s": d.get("TrainingTimeInSeconds"),
                            **{m["MetricName"]: m["Value"] for m in d.get("FinalMetricDataList", [])},
                            **{k: v for k, v in d.get("HyperParameters", {}).items() if not k.startswith("sagemaker_")}})
            try:
                df = TrainingJobAnalytics(job, metric_names=[m["Name"] for m in METRICS], sagemaker_session=self.sess).dataframe()
                df.insert(0, "job", job)
                frames.append(df)
            except Exception as e:  # noqa: BLE001
                log(f"CloudWatch metrics not available for {job}: {e}")
        pd.DataFrame(summary).to_csv(OUT / "training_jobs.csv", index=False)
        if frames:
            pd.concat(frames).to_csv(OUT / "cloudwatch_metrics.csv", index=False)
        for label, key in (("full", "train_job"), ("best", "best_job")):
            if key in self.state:
                out_uri = self.describe(self.state[key])["ModelArtifacts"]["S3ModelArtifacts"].replace("model.tar.gz", "output.tar.gz")
                try:
                    tar = self._download(out_uri, OUT / f"output_{label}")
                    with tarfile.open(tar) as t:
                        t.extractall(OUT / f"output_{label}", filter="data")
                except Exception as e:  # noqa: BLE001
                    log(f"No output.tar.gz for {label}: {e}")
        total = sum((r["billable_s"] or 0) for r in summary)
        self.save(billable_training_hours=round(total / 3600, 3))
        log(f"Metrics saved; billable training time {total / 3600:.2f} h across {len(summary)} jobs")

    def _model(self, name: str) -> PyTorchModel:
        model_uri = self.state.get("best_model") or self.state["train_model"]
        return PyTorchModel(model_data=model_uri, role=self.args.role, entry_point=str(ROOT / "src" / "inference.py"),
                            framework_version="2.6.0", py_version="py312", name=name,
                            code_location=f"s3://{self.args.bucket}/{PREFIX}/inference-code", sagemaker_session=self.sess)

    def deploy(self):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        endpoint, sl_endpoint = f"ppo-surge-pricing-{stamp}", f"ppo-surge-serverless-{stamp}"
        self.save(endpoint=endpoint, serverless_endpoint=sl_endpoint,
                  deployed_model=self.state.get("best_job") or self.state.get("train_job"))
        predictor = sl_predictor = None
        try:
            log(f"Deploying real-time endpoint {endpoint} with data capture")
            predictor = self._model(f"ppo-surge-model-{stamp}").deploy(
                initial_instance_count=1, instance_type="ml.m5.xlarge", endpoint_name=endpoint, tags=TAGS,
                data_capture_config=DataCaptureConfig(
                    enable_capture=True, sampling_percentage=100, capture_options=["REQUEST", "RESPONSE"],
                    destination_s3_uri=f"s3://{self.args.bucket}/{PREFIX}/datacapture", json_content_types=["application/json"]),
                serializer=JSONSerializer(), deserializer=JSONDeserializer())

            df = pd.read_csv(ROOT / "data" / "dynamic_pricing.csv")
            states = {"start of shift": {"drivers_available_share": 1.0, "requests_remaining_share": 1.0},
                      "drivers scarce": {"drivers_available_share": 0.3, "requests_remaining_share": 0.5, "demand_supply_ratio": 2.5}}
            rows = []
            for idx, r in df.sample(5, random_state=7).iterrows():
                req = {f: (r[f].item() if hasattr(r[f], "item") else r[f]) for f in FIELDS}
                for state_name, st in states.items():
                    resp = predictor.predict({**req, **st})
                    rows.append({"row": idx, "state": state_name, **req, "historical_price": round(r.Historical_Cost_of_Ride, 2),
                                 "multiplier": resp["multiplier"], "base_fare": resp["base_fare"], "price": resp["price"]})
            pd.DataFrame(rows).to_csv(OUT / "endpoint_test_requests.csv", index=False)
            log(f"5 test requests sent ({len(rows)} calls)")

            lat = []
            for _ in range(50):
                t0 = time.perf_counter()
                predictor.predict({f: rows[0][f] for f in FIELDS})
                lat.append((time.perf_counter() - t0) * 1000)
            latency = {"p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)), "max_ms": max(lat)}
            (OUT / "endpoint_latency.json").write_text(json.dumps(latency, indent=2))
            log(f"Latency p50 {latency['p50_ms']:.1f} ms, p95 {latency['p95_ms']:.1f} ms (from this machine)")

            prefix = f"{PREFIX}/datacapture/{endpoint}/AllTraffic/"
            keys = []
            for _ in range(20):
                keys = [o["Key"] for p in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.args.bucket, Prefix=prefix)
                        for o in p.get("Contents", [])]
                if keys:
                    time.sleep(60)  # let the buffer flush the remaining records
                    keys = [o["Key"] for p in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.args.bucket, Prefix=prefix)
                            for o in p.get("Contents", [])]
                    break
                time.sleep(30)
            captured = []
            cap_dir = OUT / "datacapture"
            cap_dir.mkdir(exist_ok=True)
            for key in keys:
                body = self.s3.get_object(Bucket=self.args.bucket, Key=key)["Body"].read().decode()
                (cap_dir / key.replace("/", "_")).write_text(body)
                for line in body.splitlines():
                    rec = json.loads(line)
                    dec = lambda part: json.loads(base64.b64decode(part["data"]).decode() if part.get("encoding") == "BASE64" else part["data"])  # noqa: E731
                    req, resp = dec(rec["captureData"]["endpointInput"]), dec(rec["captureData"]["endpointOutput"])
                    captured.append({"time": rec["eventMetadata"]["inferenceTime"], **{f: req.get(f) for f in FIELDS},
                                     "drivers_available_share": req.get("drivers_available_share"),
                                     "multiplier": resp.get("multiplier"), "price": resp.get("price")})
            pd.DataFrame(captured).to_csv(OUT / "captured_records.csv", index=False)
            log(f"Read {len(captured)} captured records from {len(keys)} file(s)")

            log(f"Deploying serverless endpoint {sl_endpoint}")
            sl_predictor = self._model(f"ppo-surge-model-sl-{stamp}").deploy(
                serverless_inference_config=ServerlessInferenceConfig(memory_size_in_mb=2048, max_concurrency=2),
                endpoint_name=sl_endpoint, tags=TAGS, serializer=JSONSerializer(), deserializer=JSONDeserializer())
            sl = []
            for label in ("cold", "warm", "warm"):
                t0 = time.perf_counter()
                out = sl_predictor.predict({f: rows[0][f] for f in FIELDS})
                sl.append({"call": label, "ms": (time.perf_counter() - t0) * 1000, "multiplier": out["multiplier"], "price": out["price"]})
            (OUT / "serverless_test.json").write_text(json.dumps(sl, indent=2))
            log(f"Serverless calls: {[(s['call'], round(s['ms'])) for s in sl]}")
        finally:
            for p in (predictor, sl_predictor):
                if p is None:
                    continue
                for action in (p.delete_model, lambda: p.delete_endpoint(delete_endpoint_config=True)):
                    try:
                        action()
                    except Exception as e:  # noqa: BLE001
                        log(f"Cleanup warning for {p.endpoint_name}: {e}")
                log(f"Deleted endpoint, endpoint config and model for {p.endpoint_name}")

    def run(self, stages):
        for stage in stages:
            if stage in self.state.get("done", []) and not self.args.force:
                log(f"Stage {stage} already done; skipping")
                continue
            log(f"=== {stage} ===")
            getattr(self, stage)()
            self.save(done=sorted(set(self.state.get("done", [])) | {stage}, key=STAGES.index))
        log("Pipeline finished")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", required=True)
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--bucket", required=True)
    p.add_argument("--role", required=True)
    p.add_argument("--stages", default=",".join(STAGES))
    p.add_argument("--train-instance", default="ml.m5.xlarge", help="training/tuning instance type")
    p.add_argument("--max-parallel", type=int, default=2, help="parallel tuning jobs (limited by the instance quota)")
    p.add_argument("--max-run", type=int, default=3600, help="hard time limit per full/trial job, seconds")
    p.add_argument("--force", action="store_true", help="re-run stages already marked done")
    a = p.parse_args()
    Pipeline(a).run([s for s in a.stages.split(",") if s])
