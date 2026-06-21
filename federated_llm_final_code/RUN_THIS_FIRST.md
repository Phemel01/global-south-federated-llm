# Run this exact sequence

You were seeing `unrecognized arguments` because your folder still had the old
`run_experiment.py`.

After extracting this ZIP, run:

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

Then run:

```powershell
.\venv\Scripts\activate

pip uninstall -y datasets
pip install datasets==3.6.0
pip install -r requirements.txt

Remove-Item -Recurse -Force results -ErrorAction SilentlyContinue

python run_experiment.py --mode fedavg --rounds 8 --local-epochs 1 --n-train 500 --n-val 150 --seed 0
python run_experiment.py --mode qffl --rounds 8 --local-epochs 1 --n-train 500 --n-val 150 --seed 0 --q 2.0
python plot_results.py
```
