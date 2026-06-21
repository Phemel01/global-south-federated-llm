# Federated Fine-Tuning POC — African AI Sovereignty

This code simulates African institutions/language communities as federated nodes.
Each node holds local African-language sentiment data and fine-tunes a shared
multilingual model using LoRA. We compare:

- **FedAvg**: standard sample-size weighted aggregation
- **q-FFL**: fairness-aware aggregation that upweights high-loss nodes

## Why this supports the paper

The experiment demonstrates three pillars:

1. **Data sovereignty**: raw language data stays at each node; only trainable model updates are exchanged.
2. **Representation**: q-FFL is tested as a way to protect low-resource language nodes from being dominated by larger nodes.
3. **Compute/communication efficiency**: LoRA sends far fewer parameters than full model fine-tuning.

## Important dependency note

AfriSenti currently uses a Hugging Face dataset loading script. Newer `datasets>=4.0`
does not support those scripts. This project pins:

```bash
datasets==3.6.0
```

and passes `trust_remote_code=True`.

## Setup

```powershell
python -m venv venv
.\venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For NVIDIA GPU, install CUDA PyTorch first if needed:

```powershell
pip uninstall -y torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Check GPU:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU')"
```

## Confirm you have the correct file

```powershell
python run_experiment.py -h
```

You must see:

```text
--n-train
--n-val
--seed
--allow-synthetic-fallback
```

## Quick GPU/CPU run

```powershell
Remove-Item -Recurse -Force results -ErrorAction SilentlyContinue

python run_experiment.py --mode fedavg --rounds 8 --local-epochs 1 --n-train 500 --n-val 150 --seed 0
python run_experiment.py --mode qffl --rounds 8 --local-epochs 1 --n-train 500 --n-val 150 --seed 0 --q 2.0
python plot_results.py
```

## Stronger paper run

```powershell
Remove-Item -Recurse -Force results -ErrorAction SilentlyContinue

python run_experiment.py --mode fedavg --rounds 15 --local-epochs 1 --n-train 800 --n-val 200 --seed 0 --fp16
python run_experiment.py --mode qffl --rounds 15 --local-epochs 1 --n-train 800 --n-val 200 --seed 0 --q 2.0 --fp16
python plot_results.py
```

## Smoke test only

Use this only to verify code if Hugging Face data loading fails:

```powershell
python run_experiment.py --mode fedavg --rounds 2 --n-train 60 --n-val 20 --allow-synthetic-fallback
```

## Outputs

The final outputs are saved in `results/`:

- `fig1_per_language_accuracy.png`
- `fig2_worst_language_accuracy.png`
- `fig3_final_mean_vs_worst.png`
- `fig4_communication_cost.png`
- `per_node_metrics.csv`
- `summary_metrics.csv`
- `metrics_fedavg.json`
- `metrics_qffl.json`
