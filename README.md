# CST_675_week4
Deploy and Optimize a Reinforcement Learning Model on AWS SageMaker

## Business Problem

A ride-hailing company has to quote a price for every ride request during a shift, and it has a limited pool of drivers to serve those requests. Each quote is the historical (duration-based) fare multiplied by a surge multiplier. If the price is too low, a driver gets tied up on a low-value trip and is unavailable for the next requests. If the price is too high, the rider declines and the revenue is lost. The goal is a pricing policy that earns the most revenue over the whole shift without pricing riders out unfairly.

### Why this is sequential: RL rather than a contextual bandit

A contextual bandit picks the best action for each request on its own, because no action changes what happens next (Sutton & Barto, 2018, ch. 2). Here, each action does change what happens next. An accepted ride keeps a driver busy for its expected duration, so every price quoted now changes how many drivers are free for later requests. A cheap 90-minute ride accepted early in the shift can leave no one available for higher-value requests later. Research on Uber's surge pricing describes the same mechanism: when supply runs thin, prices that are too low send drivers on long trips and the whole system loses capacity (Castillo et al., 2017). Because each decision shapes the states that follow, the problem is a Markov decision process. Reinforcement learning is built for exactly this kind of series of decisions with delayed consequences (Mailchimp, n.d.; Amazon Web Services, n.d.-h). We use Proximal Policy Optimization (PPO; Schulman et al., 2017), implemented in Stable-Baselines3 (Raffin et al., 2021).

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

## Training

`src/train.py` trains PPO (Schulman et al., 2017) from Stable-Baselines3 (Raffin et al., 2021) on the shift simulator in `src/pricing_env.py`: 20 drivers, 150 requests per 480-minute shift, and eight multipliers from 0.8× to 2.0×. It runs as a SageMaker training job with the `sagemaker.pytorch.PyTorch` estimator (SDK v2), from `notebooks/02_train_sagemaker.ipynb` or end to end with `scripts/run_aws_pipeline.py`. Defaults: 300,000 timesteps (about 2,400 shifts), learning rate 3e-4, γ = 0.99, entropy coefficient 0.01, and a 64 × 64 network.

The script logs `episode_reward=` during training and `val_*` and `test_*` metrics at the end; `metric_definitions` use regular expressions to turn them into CloudWatch metrics (Amazon Web Services, n.d.-d). Validation uses new shifts built from training rows; test uses the held-out rows and is only reported. A healthy run rises for about 150,000 steps, then plateaus above the rule-based baseline ([reference curve](docs/figures/reward_curve_reference.png)).

**AWS run (November 28, 2026).** The account's ml.m5.xlarge training quota was 0, so training ran on ml.g6.xlarge; the workload is CPU-only, so the GPU went unused. The full job took 179 billable seconds and reached $29,410 validation reward per shift.

## Tuning

Automatic Model Tuning runs several training jobs and keeps the one with the best objective (Amazon Web Services, n.d.-a). `notebooks/03_evaluate_and_tune.ipynb` maximizes `val:reward` with Bayesian search (Amazon Web Services, n.d.-g) over 6 trials: learning rate 1e-4 to 1e-3 (logarithmic), entropy coefficient 0 to 0.05, and γ 0.95 to 0.999 on a reverse-logarithmic scale, which suits values just below 1 (Amazon Web Services, n.d.-c). Trials ran one at a time because of the GPU quota; Bayesian search is sequential in any case (Amazon Web Services, n.d.-b).

**No trial beat the defaults:** the best scored $29,203 against $29,410 untuned. The three trials with γ below 0.985 scored lowest ($27,823–$28,654), consistent with the agent needing to plan across the shift. Next round: γ ≥ 0.98 and several seeds per setting. Compare trials on the tuning job's **Training jobs** tab in the console, or with `tuner.analytics().dataframe()`.

## Results

500 held-out shifts, identical for every policy (`results/aws_run/eval_full/`). These are simulated: rider behavior is assumed.

| Policy | Revenue per shift | Served | Fairness gap |
|---|---|---|---|
| **PPO (default)** | **$37,005** | 54.5% | 0.058 |
| PPO (best tuning trial, deployed) | $36,814 | 53.8% | 0.019 |
| Rule-based | $36,429 | 51.3% | 0.002 |
| Fixed 1.0× | $32,676 | 58.4% | 0 |
| Historical prices | $31,788 | 58.6% | 0.042 |

PPO earns $4,329 ± 128 more per shift than fixed 1.0× (+13%) and $576 ± 159 more than the rule (+1.6%), never prices at the 2.0× cap, and meets the fairness and service targets, though it serves fewer riders than static pricing. The endpoint answered in 70 ms at p95, data capture logged all 60 requests, and the whole AWS run cost about $0.40.

**Caveats:** one training seed; the deployed model was the tuned trial, not the stronger default; the policy charges Gold riders more than Regular riders (1.25× vs. 1.17× on average); and in the 5-request endpoint test, prices did not change when drivers were scarce. Slides with speaker notes: [presentation/surge_pricing_rl_sagemaker.pptx](presentation/surge_pricing_rl_sagemaker.pptx).

## AWS Setup and Deployment

Everything runs in one region: S3, training and tuning jobs, and a real-time endpoint on ml.m5.xlarge. Training uses the supported PyTorch 2.14 image; no supported PyTorch inference image exists, so the endpoint runs on the end-of-patch 2.6 image with a PyTorch-only handler (Amazon Web Services, n.d.-e, n.d.-f). `scripts/run_aws_pipeline.py` runs every stage from a local machine, and `scripts/cleanup_aws.py` deletes everything billable afterwards.

- [AWS setup](docs/aws_setup.md): billing alert, S3 bucket, notebook instance and IAM role, training image.
- [Deployment](docs/deployment.md): real-time endpoint with data capture, test requests, reading captured records, serverless option, cleanup.

## References

Amazon Web Services. (n.d.-a). *Automatic model tuning with SageMaker AI*. Amazon SageMaker AI Developer Guide. https://docs.aws.amazon.com/sagemaker/latest/dg/automatic-model-tuning.html

Amazon Web Services. (n.d.-b). *Best practices for hyperparameter tuning*. Amazon SageMaker AI Developer Guide. https://docs.aws.amazon.com/sagemaker/latest/dg/automatic-model-tuning-considerations.html

Amazon Web Services. (n.d.-c). *Define hyperparameter ranges*. Amazon SageMaker AI Developer Guide. https://docs.aws.amazon.com/sagemaker/latest/dg/automatic-model-tuning-define-ranges.html

Amazon Web Services. (n.d.-d). *Define training metrics*. Amazon SageMaker AI Developer Guide. https://docs.aws.amazon.com/sagemaker/latest/dg/define-train-metrics.html

Amazon Web Services. (n.d.-e). *Framework support policy*. AWS Deep Learning Containers. https://aws.github.io/deep-learning-containers/reference/support_policy/

Amazon Web Services. (n.d.-f). *PyTorch on Amazon SageMaker*. AWS Deep Learning Containers. https://aws.github.io/deep-learning-containers/pytorch/deployment/sagemaker/

Amazon Web Services. (n.d.-g). *Understand the hyperparameter tuning strategies available in Amazon SageMaker AI*. Amazon SageMaker AI Developer Guide. https://docs.aws.amazon.com/sagemaker/latest/dg/automatic-model-tuning-how-it-works.html

Amazon Web Services. (n.d.-h). *Use reinforcement learning with Amazon SageMaker*. Amazon SageMaker AI Developer Guide. https://docs.aws.amazon.com/sagemaker/latest/dg/reinforcement-learning.html

Castillo, J. C., Knoepfle, D., & Weyl, G. (2017). Surge pricing solves the wild goose chase. *Proceedings of the 2017 ACM Conference on Economics and Computation*, 241–242. https://doi.org/10.1145/3033274.3085098

Lattimore, T., & Szepesvári, C. (2020). *Bandit algorithms*. Cambridge University Press. https://tor-lattimore.com/downloads/book/book.pdf

Mailchimp. (n.d.). *What is reinforcement learning? A complete overview*. https://mailchimp.com/resources/what-is-reinforcement-learning/

Pandey, A., & Caliskan, A. (2021). Disparate impact of artificial intelligence bias in ridehailing economy's price discrimination algorithms. *Proceedings of the 2021 AAAI/ACM Conference on AI, Ethics, and Society*, 822–833. https://doi.org/10.1145/3461702.3462561

Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021). Stable-Baselines3: Reliable reinforcement learning implementations. *Journal of Machine Learning Research, 22*(268), 1–8. https://stable-baselines3.readthedocs.io/

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal policy optimization algorithms*. arXiv. https://arxiv.org/abs/1707.06347

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press. http://incompleteideas.net/book/the-book-2nd.html
