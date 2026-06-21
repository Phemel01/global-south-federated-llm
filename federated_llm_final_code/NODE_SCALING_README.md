# Node-scaling experiment

Copy `run_node_scaling.py` into your project folder:

`C:\Users\Pheme\Downloads\federated_llm_final_code`

Then run:

```powershell
.\venv\Scripts\activate

python run_node_scaling.py --mode fedavg --rounds 5 --local-epochs 1 --n-train 300 --n-val 100 --seeds 0 --batch-size 8
```

Paper run:

```powershell
python run_node_scaling.py --mode fedavg --rounds 8 --local-epochs 1 --n-train 500 --n-val 150 --seeds 0 1 2 --batch-size 8
```

Optional q-FFL run:

```powershell
python run_node_scaling.py --mode qffl --rounds 8 --local-epochs 1 --n-train 500 --n-val 150 --seeds 0 1 2 --q 2.0 --batch-size 8
```

Outputs go to:

`results/node_scaling/`

Main figures:

- `fig5_node_scaling_mean_accuracy.png`
- `fig6_node_scaling_worst_accuracy.png`
- `fig7_seen_vs_heldout_accuracy.png`
