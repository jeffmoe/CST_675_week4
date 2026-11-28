[← Back to README](../README.md)

# AWS Setup (console)

Create everything in **one region** (e.g., us-east-1).

**1. Billing alert (do this first).** Billing and Cost Management → **Budgets** → **Create budget** → **Use a template** → *Zero spend budget* or a *Monthly cost budget* (e.g., $10) → add your email → **Create budget**. Then turn on **Billing preferences → Receive AWS Free Tier alerts**. Accounts created after July 15, 2025 receive Free Tier credits on a 6-month free plan rather than fixed SageMaker hours; check **Billing → Free Tier** for your account (Amazon Web Services, n.d.-c, 2025).

**2. S3 bucket and data.** S3 → **Create bucket** → *General purpose* → name `sagemaker-surge-pricing-<account-id>` (including "sagemaker" also matches SageMaker's default S3 permissions) → keep **Block all public access** and SSE-S3 encryption → **Create bucket**. In the bucket, create the folder `surge-pricing/data/` and upload `dynamic_pricing.csv`, giving the key `surge-pricing/data/dynamic_pricing.csv`. Training outputs go under `surge-pricing/output/`.

**3. Notebook instance and IAM role.** SageMaker AI → **Notebooks → Notebook instances → Create notebook instance**:

- Instance type **ml.t3.medium**; platform identifier **Amazon Linux 2023, JupyterLab 4 (`notebook-al2023-v1`)**. Amazon Linux 2 notebook instances can no longer be created or restarted after June 30, 2026 (Amazon Web Services, n.d.-a, n.d.-e).
- **Permissions → IAM role → Create a new role → Specific S3 buckets** → enter the bucket name → **Create role**. The role gets `AmazonSageMakerFullAccess` plus access to that bucket; training jobs reuse it through `get_execution_role()`.
- Optional: **Git repositories** → clone this repository.
- **Create notebook instance**, wait for *InService*, then **Open JupyterLab**. **Stop the instance when not in use**; it bills while running.

**Training image.** The SageMaker Python SDK v2 (needed for `sagemaker.pytorch.PyTorch`) only resolves PyTorch images up to 2.8, which reached end of patch on 2026-08-06. Training therefore uses the supported Amazon Linux 2023 image `pytorch:2.14-cpu-amzn2023-sagemaker` (PyTorch 2.14, Python 3.12) via `image_uri`; its SageMaker variant bundles the training toolkit for script mode, but it is not configured for serving (Amazon Web Services, n.d.-b, n.d.-d, n.d.-f, n.d.-g, n.d.-h).

## References

Amazon Web Services. (n.d.-a). *Amazon Linux 2 notebook instances*. Amazon SageMaker AI Developer Guide. https://docs.aws.amazon.com/sagemaker/latest/dg/nbi-al2.html

Amazon Web Services. (n.d.-b). *Available images*. AWS Deep Learning Containers. https://aws.github.io/deep-learning-containers/reference/available_images/

Amazon Web Services. (n.d.-c). *Explore AWS services with AWS Free Tier*. AWS Billing User Guide. https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier.html

Amazon Web Services. (n.d.-d). *Framework support policy*. AWS Deep Learning Containers. https://aws.github.io/deep-learning-containers/reference/support_policy/

Amazon Web Services. (n.d.-e). *JupyterLab versioning*. Amazon SageMaker AI Developer Guide. https://docs.aws.amazon.com/sagemaker/latest/dg/nbi-jl.html

Amazon Web Services. (n.d.-f). *PyTorch*. AWS Deep Learning Containers. https://aws.github.io/deep-learning-containers/pytorch/

Amazon Web Services. (n.d.-g). *PyTorch changelog*. AWS Deep Learning Containers. https://aws.github.io/deep-learning-containers/pytorch/changelog/

Amazon Web Services. (n.d.-h). *PyTorch on Amazon SageMaker*. AWS Deep Learning Containers. https://aws.github.io/deep-learning-containers/pytorch/deployment/sagemaker/

Amazon Web Services. (2025, July). *AWS Free Tier now offers $200 in credits and 6-month free plan to explore AWS at no cost*. https://aws.amazon.com/about-aws/whats-new/2025/07/aws-free-tier-credits-month-free-plan
