# CST_675_week4
Deploy and Optimize a Reinforcement Learning Model on AWS SageMaker

## Business Problem

A ride-hailing company has to quote a price for every ride request during a shift, and it has a limited pool of drivers to serve those requests. Each quote is the historical (duration-based) fare multiplied by a surge multiplier. If the price is too low, a driver gets tied up on a low-value trip and is unavailable for the next requests. If the price is too high, the rider declines and the revenue is lost. The goal is a pricing policy that earns the most revenue over the whole shift without pricing riders out unfairly.

### Why this is sequential: RL rather than a contextual bandit

A contextual bandit picks the best action for each request on its own, because no action changes what happens next (Sutton & Barto, 2018, ch. 2). Here, each action does change what happens next. An accepted ride keeps a driver busy for its expected duration, so every price quoted now changes how many drivers are free for later requests. A cheap 90-minute ride accepted early in the shift can leave no one available for higher-value requests later. Research on Uber's surge pricing describes the same mechanism: when supply runs thin, prices that are too low send drivers on long trips and the whole system loses capacity (Castillo et al., 2017). Because each decision shapes the states that follow, the problem is a Markov decision process. Reinforcement learning is built for exactly this kind of series of decisions with delayed consequences (Mailchimp, n.d.; Amazon Web Services, n.d.-i). We use Proximal Policy Optimization (PPO; Schulman et al., 2017), implemented in Stable-Baselines3 (Raffin et al., 2021).

**When a bandit would be enough:** if drivers came back faster than new requests arrived, or supply were effectively unlimited, one price would have no effect on later requests. Each request could then be priced on its own, and a contextual bandit would be simpler, quicker to train, and easier to explain (Lattimore & Szepesvári, 2020). We include a single-request baseline so we can test whether the sequential setup actually adds value.

> **Data caveat:** the dataset has no timestamps or acceptance outcomes. Shifts are built by sampling rides from the data, and rider acceptance comes from an assumed logistic curve on the surge multiplier, with price sensitivity varying by loyalty tier and vehicle type. The curve is calibrated so the historical price maximizes revenue for Regular Economy riders when drivers are unlimited; any gain from surging therefore comes from driver scarcity or rider segment. Results describe this simulator, not observed market behavior.

### Objective

| Option | Reward per request | Trade-off |
|---|---|---|
| Revenue only | fare if accepted, else 0 | Simple, but it learns to price out riders whenever drivers are scarce |
| **Revenue − penalty (chosen)** | fare if accepted, else −λ × base fare | λ approximates the long-term cost of a rider left unserved (churn, reputation), which the data cannot measure directly |

The default is **λ = 0.3**: a lost rider costs 30% of the fare they would have paid. Scaling the penalty by the fare keeps it meaningful on both $30 and $800 rides. It applies both when a rider declines the price and when no driver is free. The value is an assumption, not an estimate, so results are reported for λ = 0, 0.15, 0.3 and 0.6.

### Constraints

- **Surge cap:** the policy chooses from a discrete set of multipliers, from 0.8× up to a hard cap of 2.0×. A cap stops the policy from earning revenue by gouging riders during demand spikes.
- **Fairness across locations:** under the same supply and demand conditions, the average multiplier should not differ much between Urban, Suburban, and Rural riders. Pricing algorithms in ride-hailing have been shown to produce systematically different prices across neighborhoods (Pandey & Caliskan, 2021).

### Success metrics

All metrics are measured on held-out rides and compared with two baselines: the historical price (1.0×) and a rule-based surge that raises the multiplier as remaining requests outrun the drivers' remaining capacity.

| Metric | Target |
|---|---|
| Revenue per shift | Higher than both baselines |
| Service rate (accepted ÷ requests) | No worse than the rule-based baseline |
| Location fairness gap (largest difference in average multiplier across locations) | ≤ 0.10 |
| Share of rides priced at the 2.0× cap | Reported; a high share flags gouging |
| Endpoint latency (p95, real-time endpoint) | < 100 ms |

## AWS Setup (console)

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

Amazon Web Services. (n.d.-i). *Use reinforcement learning with Amazon SageMaker*. Amazon SageMaker AI Developer Guide. https://docs.aws.amazon.com/sagemaker/latest/dg/reinforcement-learning.html

Amazon Web Services. (2025, July). *AWS Free Tier now offers $200 in credits and 6-month free plan to explore AWS at no cost*. https://aws.amazon.com/about-aws/whats-new/2025/07/aws-free-tier-credits-month-free-plan

Castillo, J. C., Knoepfle, D., & Weyl, G. (2017). Surge pricing solves the wild goose chase. *Proceedings of the 2017 ACM Conference on Economics and Computation*, 241–242. https://doi.org/10.1145/3033274.3085098

Lattimore, T., & Szepesvári, C. (2020). *Bandit algorithms*. Cambridge University Press. https://tor-lattimore.com/downloads/book/book.pdf

Mailchimp. (n.d.). *What is reinforcement learning? A complete overview*. https://mailchimp.com/resources/what-is-reinforcement-learning/

Pandey, A., & Caliskan, A. (2021). Disparate impact of artificial intelligence bias in ridehailing economy's price discrimination algorithms. *Proceedings of the 2021 AAAI/ACM Conference on AI, Ethics, and Society*, 822–833. https://doi.org/10.1145/3461702.3462561

Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021). Stable-Baselines3: Reliable reinforcement learning implementations. *Journal of Machine Learning Research, 22*(268), 1–8. https://stable-baselines3.readthedocs.io/

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal policy optimization algorithms*. arXiv. https://arxiv.org/abs/1707.06347

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press. http://incompleteideas.net/book/the-book-2nd.html
