[← Back to README](../README.md)

# Deployment

Run [`notebooks/04_deploy_endpoint.ipynb`](../notebooks/04_deploy_endpoint.ipynb), which serves the policy with [`src/inference.py`](../src/inference.py):

1. Set `BUCKET` and `TRAINING_JOB` (or the best tuning trial) and run the setup cells.
2. **Deploy** with `PyTorchModel` on **ml.m5.xlarge** (about 6–10 minutes), with data capture of 100% of requests and responses as JSON to `s3://<bucket>/surge-pricing/datacapture/`.
3. **Test** with 5 dataset rows, at the start of a shift and with drivers scarce, and check p95 latency against the 100 ms target. A request carries the ride fields plus optional shift state (`drivers_available_share`, `requests_remaining_share`, `demand_supply_ratio`); the response gives the multiplier, base fare, final price, and each multiplier's probability.
4. **Read the captured records** from `datacapture/<endpoint>/AllTraffic/`; files appear after a few minutes.
5. *Optional:* deploy a **serverless** endpoint (2 GB, max concurrency 2). It scales to zero but has cold starts and does not support data capture or Model Monitor (Amazon Web Services, n.d.-a).
6. **Clean up:** delete the model, endpoint, and endpoint config. A real-time endpoint bills every hour it is up.

**Serving image.** AWS currently has no supported PyTorch inference container: the newest SageMaker PyTorch inference image (2.6) reached end of patch on 2026-06-30, and the Amazon Linux 2023 images are training-only (Amazon Web Services, n.d.-b, n.d.-c). We serve on `pytorch-inference:2.6.0-cpu-py312` and limit the exposure: `inference.py` rebuilds the policy from the weights in `model.zip` using only PyTorch, so Stable-Baselines3 and gymnasium are not installed. A production deployment would use a patched custom container.

## References

Amazon Web Services. (n.d.-a). *Deploy models with Amazon SageMaker Serverless Inference*. Amazon SageMaker AI Developer Guide. https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html

Amazon Web Services. (n.d.-b). *Framework support policy*. AWS Deep Learning Containers. https://aws.github.io/deep-learning-containers/reference/support_policy/

Amazon Web Services. (n.d.-c). *PyTorch on Amazon SageMaker*. AWS Deep Learning Containers. https://aws.github.io/deep-learning-containers/pytorch/deployment/sagemaker/
