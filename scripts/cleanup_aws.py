"""Delete every billable resource the pipeline created, then report what is left.

    python scripts/cleanup_aws.py --profile cst675 --bucket sagemaker-surge-pricing-<account> \
        --role-name SageMakerSurgePricingExecutionRole            # dry run: lists what would be deleted
    python scripts/cleanup_aws.py ... --yes                       # actually delete

Removes: running ppo-surge training/tuning jobs (stopped), ppo-surge endpoints, endpoint configs and
models, their CloudWatch log streams/groups, the S3 bucket and everything in it, the SDK default bucket
(sagemaker-<region>-<account>) if it exists, and the IAM role.
Training and tuning job *records* cannot be deleted in SageMaker; they cost nothing.
"""

from __future__ import annotations

import argparse

import boto3

PREFIX = "ppo-surge"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", required=True)
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--bucket", required=True)
    p.add_argument("--role-name", required=True)
    p.add_argument("--yes", action="store_true", help="perform the deletions (default is a dry run)")
    a = p.parse_args()

    s = boto3.Session(profile_name=a.profile, region_name=a.region)
    sm, s3, logs, iam = s.client("sagemaker"), s.resource("s3"), s.client("logs"), s.client("iam")
    account = s.client("sts").get_caller_identity()["Account"]
    act = (lambda what, fn: (print(f"DELETE {what}"), fn())) if a.yes else (lambda what, fn: print(f"would delete {what}"))

    # 1. Stop anything still running
    for t in sm.list_hyper_parameter_tuning_jobs(NameContains=PREFIX, StatusEquals="InProgress")["HyperParameterTuningJobSummaries"]:
        act(f"(stop) tuning job {t['HyperParameterTuningJobName']}",
            lambda n=t["HyperParameterTuningJobName"]: sm.stop_hyper_parameter_tuning_job(HyperParameterTuningJobName=n))
    for j in sm.list_training_jobs(NameContains=PREFIX, StatusEquals="InProgress")["TrainingJobSummaries"]:
        act(f"(stop) training job {j['TrainingJobName']}", lambda n=j["TrainingJobName"]: sm.stop_training_job(TrainingJobName=n))

    # 2. Endpoints, endpoint configs, models
    for e in sm.list_endpoints(NameContains=PREFIX, MaxResults=100)["Endpoints"]:
        act(f"endpoint {e['EndpointName']}", lambda n=e["EndpointName"]: sm.delete_endpoint(EndpointName=n))
    for c in sm.list_endpoint_configs(NameContains=PREFIX, MaxResults=100)["EndpointConfigs"]:
        act(f"endpoint config {c['EndpointConfigName']}", lambda n=c["EndpointConfigName"]: sm.delete_endpoint_config(EndpointConfigName=n))
    for m in sm.list_models(NameContains=PREFIX, MaxResults=100)["Models"]:
        act(f"model {m['ModelName']}", lambda n=m["ModelName"]: sm.delete_model(ModelName=n))

    # 3. CloudWatch logs
    group = "/aws/sagemaker/TrainingJobs"
    try:
        streams = [st["logStreamName"] for page in logs.get_paginator("describe_log_streams").paginate(logGroupName=group)
                   for st in page["logStreams"]]
        ours = [n for n in streams if n.startswith(PREFIX)]
        for n in ours:
            act(f"log stream {group}/{n}", lambda n=n: logs.delete_log_stream(logGroupName=group, logStreamName=n))
        if streams and len(ours) == len(streams):
            act(f"log group {group} (only held this project's streams)", lambda: logs.delete_log_group(logGroupName=group))
    except logs.exceptions.ResourceNotFoundException:
        pass
    for page in logs.get_paginator("describe_log_groups").paginate(logGroupNamePrefix=f"/aws/sagemaker/Endpoints/{PREFIX}"):
        for g in page["logGroups"]:
            act(f"log group {g['logGroupName']}", lambda n=g["logGroupName"]: logs.delete_log_group(logGroupName=n))

    # 4. S3 buckets
    for name in (a.bucket, f"sagemaker-{a.region}-{account}"):
        b = s3.Bucket(name)
        if b.creation_date is None:
            continue
        n = sum(1 for _ in b.object_versions.all())
        act(f"bucket {name} and its {n} object version(s)", lambda b=b: (b.object_versions.delete(), b.delete()))

    # 5. IAM role
    try:
        iam.get_role(RoleName=a.role_name)
        def drop_role():
            for pol in iam.list_attached_role_policies(RoleName=a.role_name)["AttachedPolicies"]:
                iam.detach_role_policy(RoleName=a.role_name, PolicyArn=pol["PolicyArn"])
            for pol in iam.list_role_policies(RoleName=a.role_name)["PolicyNames"]:
                iam.delete_role_policy(RoleName=a.role_name, PolicyName=pol)
            iam.delete_role(RoleName=a.role_name)
        act(f"IAM role {a.role_name}", drop_role)
    except iam.exceptions.NoSuchEntityException:
        pass

    # 6. Report what remains
    if a.yes:
        left = {
            "endpoints": [e["EndpointName"] for e in sm.list_endpoints(NameContains=PREFIX)["Endpoints"]],
            "running training jobs": [j["TrainingJobName"] for j in sm.list_training_jobs(NameContains=PREFIX, StatusEquals="InProgress")["TrainingJobSummaries"]],
            "notebook instances": [n["NotebookInstanceName"] for n in sm.list_notebook_instances()["NotebookInstances"]
                                   if n["NotebookInstanceStatus"] not in ("Stopped", "Deleting")],
        }
        print("Remaining billable resources:", left)


if __name__ == "__main__":
    main()
