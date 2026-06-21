# Global South Federated LLM

A proof-of-concept federated fine-tuning framework for collaborative LLM development in the Global South.

This project investigates whether multiple institutions can collaboratively improve a shared language model while keeping their raw data local. As a case study, we simulate a federation of African-language nodes using AfriSenti sentiment data and compare standard Federated Averaging with a fairness-aware q-FFL aggregation method.

## Project Overview

Advanced AI systems are increasingly important for education, research, governance, and economic development. However, AI development remains highly centralized, creating dependency risks for Global South institutions that may lack direct control over data pipelines, compute infrastructure, and model development.

This project explores federated fine-tuning as a pathway toward AI sovereignty. Instead of pooling all data into one central location, each node trains locally and shares only model updates. This supports collaborative model improvement while preserving local control over data.

## Main Features

* Federated fine-tuning across multiple African-language nodes
* FedAvg and q-FFL aggregation baselines
* Parameter-efficient model updates to reduce communication cost
* Multi-seed evaluation for robustness
* Node-scaling experiment to test whether adding participants improves the shared model
* Paper-ready figures and result summaries

## Dataset

The experiments use the AfriSenti-Twitter dataset from Hugging Face:

* Dataset: `HausaNLP/AfriSenti-Twitter`
* Languages used:

  * Swahili
  * Hausa
  * Yoruba
  * Igbo
  * Xitsonga

Each language is treated as a separate federated node. The setup simulates resource imbalance by assigning different training sizes to high-resource, medium-resource, and low-resource nodes.

## Experimental Setup

The main federation contains five nodes:

| Node     | Resource level | Training samples | Validation samples |
| -------- | -------------: | ---------------: | -----------------: |
| Swahili  |           High |              500 |                150 |
| Hausa    |           High |              500 |                150 |
| Yoruba   |         Medium |              125 |                150 |
| Igbo     |         Medium |              125 |                150 |
| Xitsonga |            Low |               25 |                150 |

The model is trained for sentiment classification using local node data. Raw text data remains local to each node. Only trainable model updates are aggregated.

## Key Results

The experiments show:

* Parameter-efficient updates reduce communication cost from approximately 544 MB to 2.96 MB per client update, about a 184× reduction.
* q-FFL gives small average gains over FedAvg but does not meaningfully protect the lowest-resource node.
* Adding more participating nodes improves mean validation accuracy up to a plateau.
* Worst-language accuracy improves only modestly, showing that low-resource language protection remains an open challenge.

## Repository Structure

```text
global-south-federated-llm/
│
├── data.py
├── model.py
├── aggregate.py
├── run_experiment.py
├── run_multiseed.py
├── run_node_scaling.py
├── plot_results.py
├── diagnose_node.py
│
├── results/
│   ├── metrics_fedavg_seed0.json
│   ├── metrics_qffl_seed0.json
│   ├── multiseed_summary.json
│   └── node_scaling/
│
├── figures/
│   ├── Figure1_node_scaling_mean_accuracy.png
│   ├── Figure2_node_scaling_worst_accuracy.png
│   └── Figure3_seen_vs_heldout_accuracy.png
│
└── README.md
```

Some folders may be created only after running the experiments.

## Setup

Create and activate a virtual environment:

```bash
python -m venv venv
```

On Windows PowerShell:

```powershell
.\venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install torch transformers datasets==3.6.0 peft scikit-learn pandas matplotlib accelerate
```

For GPU support, install the PyTorch build that matches your CUDA version from the official PyTorch installation instructions.

## Running the Main Experiments

Run FedAvg:

```bash
python run_experiment.py --mode fedavg --rounds 8 --local-epochs 1 --n-train 500 --n-val 150 --seed 0 --batch-size 8
```

Run q-FFL:

```bash
python run_experiment.py --mode qffl --rounds 8 --local-epochs 1 --n-train 500 --n-val 150 --seed 0 --q 2.0 --batch-size 8
```

Generate plots:

```bash
python plot_results.py
```

## Running Multi-seed Evaluation

```bash
python run_multiseed.py --rounds 8 --local-epochs 1 --q 2.0 --seeds 0 1 2
```

This produces a multi-seed comparison between FedAvg and q-FFL.

## Running the Node-scaling Experiment

The node-scaling experiment tests whether adding more participating nodes improves the shared model.

```bash
python run_node_scaling.py --mode fedavg --rounds 8 --local-epochs 1 --n-train 500 --n-val 150 --seeds 0 1 2 --batch-size 8
```

Optional q-FFL node-scaling run:

```bash
python run_node_scaling.py --mode qffl --rounds 8 --local-epochs 1 --n-train 500 --n-val 150 --seeds 0 1 2 --q 2.0 --batch-size 8
```

Outputs are saved in:

```text
results/node_scaling/
```

## Generated Figures

The main paper figures are:

* `Figure1_node_scaling_mean_accuracy.png`
* `Figure2_node_scaling_worst_accuracy.png`
* `Figure3_seen_vs_heldout_accuracy.png`

These correspond to:

1. Mean validation accuracy as federation size increases.
2. Worst-language validation accuracy as federation size increases.
3. Seen versus held-out language performance.

## Limitations

This project is a proof of concept. It does not claim to provide full cryptographic privacy. Although raw text data is not centralized, model updates can still leak information under certain attacks. Future work should add secure aggregation, differential privacy, and stronger language-aware aggregation methods.

The experiment is also limited to sentiment classification and a small number of African-language nodes. Future work should test larger models, more languages, instruction tuning, and real multi-institutional deployments.

## Citation

If you use or build on this project, please cite the accompanying report:

```text
Towards Global South AI Sovereignty: A Federated Learning Framework for Collaborative LLM Development.
Global South AI Safety Hackathon, 2026.
```

## LLM Usage Statement

ChatGPT and Claude were used to assist with brainstorming the project framing, developing and testing code, debugging implementation issues, interpreting experimental results, improving figure captions, and drafting sections of the report. All experiments were run locally by the authors, and all numerical claims, figures, and conclusions were checked against the generated result files before inclusion in the final submission.
